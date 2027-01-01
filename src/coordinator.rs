//! Sans-IO repair coordinator: composes [`RepairScheduler`] (which repairs
//! run, and when) with [`FetchRequester`] (how one repair's bytes move) so
//! the integration controller only owns sockets and routing.
//!
//! The caller feeds replica reports in with [`RepairCoordinator::ingest`],
//! calls [`RepairCoordinator::tick`] with caller-supplied logical time, sends
//! the emitted [`FetchRequest`]s over its transport, feeds
//! [`FetchResponse`]s back through [`RepairCoordinator::on_response`],
//! applies each emitted [`FetchInstall`] to the target store, and confirms
//! the result through [`RepairCoordinator::record_install`]. No sockets,
//! disk, threads, or clock access: the same input sequence always yields
//! the same steps.
//!
//! Every terminal outcome — install success, install failure, a typed
//! refusal, and timeout with retries exhausted — is recorded back into the
//! scheduler exactly once by the coordinator itself, so a caller cannot
//! forget (leaving the repair in flight forever) or double-report (starting
//! backoff twice). Outcomes are still surfaced in [`CoordinatorStep`] for
//! observability, already recorded; the caller must not report them again.
//! Duplicate or late responses and duplicate install confirmations produce
//! no second install and no second outcome (inherited from
//! [`FetchRequester`]), and the safety rules of the composed cores are
//! preserved unchanged: a corrupt extent is never a source, the payload CRC
//! is re-verified before an install is emitted, and failures back off in
//! the scheduler before the repair is emitted again.
//!
//! Unrepairable extents are surfaced from the scheduler batch as-is; the
//! scheduler already starts their backoff when it surfaces them, so the
//! coordinator does not record a second result for them.

use crate::chain::NodeId;
use crate::extent::{Error, ExtentId};
use crate::fetch::{
    FetchConfig, FetchInstall, FetchOutcome, FetchRequest, FetchRequester, FetchResponse,
    FetchStats, FetchStep,
};
use crate::scrub::{RepairResult, RepairScheduler, RepairSchedulerConfig, ReplicaReport};
use std::collections::BTreeMap;

/// Configuration for [`RepairCoordinator`]: the composed cores' configs,
/// unchanged. All times are caller-supplied logical ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairCoordinatorConfig {
    pub scheduler: RepairSchedulerConfig,
    pub fetch: FetchConfig,
}

/// Everything one coordinator call produced.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CoordinatorStep {
    /// Fetch requests to send to their sources over the caller's transport.
    pub requests: Vec<FetchRequest>,
    /// CRC-verified payloads to install into their targets; confirm each
    /// through [`RepairCoordinator::record_install`] with its `id`.
    pub installs: Vec<FetchInstall>,
    /// Repairs that finished in this step. Each has already been recorded
    /// into the scheduler exactly once; surfaced for observability only.
    pub outcomes: Vec<FetchOutcome>,
    /// Corrupt extents with no eligible source, surfaced by the scheduler
    /// on `tick` (empty on other calls). Each enters scheduler backoff when
    /// surfaced, so it reappears only after that backoff expires.
    pub unrepairable: Vec<(NodeId, ExtentId)>,
    /// Eligible repairs beyond this tick's scheduler rate limit.
    pub deferred: usize,
    /// (Target, extent) pairs suppressed this tick by unexpired backoff.
    pub backing_off: usize,
    /// Reports dropped this tick for exceeding the configured maximum age.
    pub stale_reports_dropped: usize,
}

/// The coordinator state machine; see the module docs.
#[derive(Debug, Clone)]
pub struct RepairCoordinator {
    scheduler: RepairScheduler,
    requester: FetchRequester,
    /// Latest report per replica, mirrored from `ingest` so a scheduled
    /// repair's expected generation can be resolved from its source's
    /// report at submit time (the scheduler keeps its own copies private).
    reports: BTreeMap<NodeId, ReplicaReport>,
}

impl RepairCoordinator {
    pub fn new(config: RepairCoordinatorConfig) -> Self {
        RepairCoordinator {
            scheduler: RepairScheduler::new(config.scheduler),
            requester: FetchRequester::new(config.fetch),
            reports: BTreeMap::new(),
        }
    }

    /// Records the latest scrub report from a replica at logical time `now`.
    pub fn ingest(&mut self, now: u64, report: ReplicaReport) {
        self.reports.insert(report.node, report.clone());
        self.scheduler.ingest(now, report);
    }

    /// Advances logical time to `now`: expires fetch requests awaiting a
    /// response (re-emitting retries, recording timeout-exhausted failures
    /// into the scheduler), then asks the scheduler for the next batch and
    /// submits each repair to the requester, resolving its expected
    /// generation from the source's latest report. Fetch timeouts are
    /// processed first so their outcomes (and backoff) are already recorded
    /// when the scheduler plans this tick's batch.
    pub fn tick(&mut self, now: u64) -> CoordinatorStep {
        let mut step = CoordinatorStep::default();
        let fetch_step = self.requester.tick(now);
        self.absorb(now, fetch_step, &mut step);

        let batch = self.scheduler.tick(now);
        step.unrepairable = batch.unrepairable;
        step.deferred = batch.deferred;
        step.backing_off = batch.backing_off;
        step.stale_reports_dropped = batch.stale_reports_dropped;
        for repair in batch.repairs {
            match self.reports.get(&repair.source) {
                Some(source_report) => {
                    let expected = source_report.extent_generation(repair.extent);
                    step.requests
                        .extend(self.requester.submit(now, repair, expected));
                }
                None => {
                    // The scheduler only plans from reports it holds, and
                    // every ingested report is mirrored above, so this is
                    // unreachable in practice; fail the repair into backoff
                    // rather than leaving it in flight forever if the two
                    // ever disagree.
                    self.record(
                        now,
                        FetchOutcome {
                            repair,
                            result: RepairResult::Failed,
                        },
                        &mut step,
                    );
                }
            }
        }
        step
    }

    /// Consumes one fetch response at logical time `now`: a verified payload
    /// emits an install, a refusal finishes the repair as failed (recorded
    /// into the scheduler, which backs it off), and duplicate, late, or
    /// rejected responses emit nothing.
    pub fn on_response(&mut self, now: u64, response: FetchResponse) -> CoordinatorStep {
        let mut step = CoordinatorStep::default();
        let fetch_step = self.requester.on_response(now, response);
        self.absorb(now, fetch_step, &mut step);
        step
    }

    /// Confirms the result of applying a [`FetchInstall`] at logical time
    /// `now`, recording the repair's terminal outcome into the scheduler:
    /// success suppresses re-emission until a fresh target report, failure
    /// starts backoff. Confirming an unknown or already-finished id is
    /// ignored, so an outcome is never recorded twice.
    pub fn record_install(
        &mut self,
        now: u64,
        id: u64,
        result: Result<(), Error>,
    ) -> CoordinatorStep {
        let mut step = CoordinatorStep::default();
        let fetch_step = self.requester.record_install(now, id, result);
        self.absorb(now, fetch_step, &mut step);
        step
    }

    /// Fetch requests emitted and awaiting a response.
    pub fn in_flight(&self) -> usize {
        self.requester.in_flight()
    }

    /// Repairs submitted to the requester but queued behind its in-flight
    /// bound.
    pub fn queued(&self) -> usize {
        self.requester.queued()
    }

    /// Counters for responses and timeouts absorbed without installing.
    pub fn stats(&self) -> FetchStats {
        self.requester.stats()
    }

    /// Moves one requester step into `step`, recording each of its outcomes
    /// into the scheduler exactly once. The requester produces each outcome
    /// at most once per repair, so absorbing is the single recording point
    /// for every terminal path (refusal, timeout, install result).
    fn absorb(&mut self, now: u64, fetch_step: FetchStep, step: &mut CoordinatorStep) {
        step.requests.extend(fetch_step.requests);
        step.installs.extend(fetch_step.installs);
        for outcome in fetch_step.outcomes {
            self.record(now, outcome, step);
        }
    }

    fn record(&mut self, now: u64, outcome: FetchOutcome, step: &mut CoordinatorStep) {
        self.scheduler
            .record_result(now, outcome.repair, outcome.result);
        step.outcomes.push(outcome);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extent::{ExtentStore, MemBackend};
    use crate::fetch::{respond, FetchRefusal};
    use std::collections::BTreeSet;

    fn store_with(extents: u64) -> ExtentStore<MemBackend> {
        let mut s = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
        for i in 0..extents {
            s.write(i * 8, &[(i as u8).wrapping_add(1); 8]).unwrap();
        }
        s
    }

    fn report(
        node: u64,
        generation: u64,
        corrupt: &[u64],
        extent_generations: &[(u64, u64)],
    ) -> ReplicaReport {
        ReplicaReport {
            node: NodeId(node),
            generation,
            extent_generations: extent_generations
                .iter()
                .map(|&(extent, generation)| (ExtentId(extent), generation))
                .collect(),
            corrupt: corrupt
                .iter()
                .map(|&i| ExtentId(i))
                .collect::<BTreeSet<_>>(),
        }
    }

    fn coordinator(rate_limit: usize, timeout: u64, max_retries: u32) -> RepairCoordinator {
        RepairCoordinator::new(RepairCoordinatorConfig {
            scheduler: RepairSchedulerConfig {
                rate_limit,
                max_report_age: 1_000,
                base_backoff: 10,
                max_backoff: 100,
            },
            fetch: FetchConfig {
                max_in_flight: 4,
                timeout,
                max_retries,
            },
        })
    }

    /// Target node 2 corrupt on extent 1 (generation 2), source node 1
    /// healthy at the same extent generation.
    fn ingest_pair(c: &mut RepairCoordinator, now: u64) {
        c.ingest(now, report(1, 3, &[], &[(0, 1), (1, 2), (2, 3)]));
        c.ingest(now, report(2, 3, &[1], &[(0, 1), (1, 2), (2, 3)]));
    }

    #[test]
    fn end_to_end_success_is_recorded_exactly_once_and_not_reemitted() {
        let source = store_with(3);
        let mut target = store_with(3);
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;

        let mut c = coordinator(4, 10, 1);
        ingest_pair(&mut c, 0);
        let step = c.tick(0);
        assert_eq!(step.requests.len(), 1);
        assert_eq!(step.requests[0].source, NodeId(1));
        assert_eq!(step.requests[0].target, NodeId(2));
        assert_eq!(step.requests[0].extent, ExtentId(1));
        // Expected generation resolved from the source's report.
        assert_eq!(step.requests[0].expected_generation, 2);
        assert!(step.outcomes.is_empty());

        let response = respond(NodeId(1), &source, &step.requests[0]);
        let step = c.on_response(1, response.clone());
        assert_eq!(step.installs.len(), 1);
        assert!(step.outcomes.is_empty());
        let install = step.installs[0].clone();
        assert_eq!(install.payload, source.read_extent(ExtentId(1)).unwrap());

        // A duplicate response installs nothing twice.
        let step = c.on_response(1, response);
        assert!(step.installs.is_empty());
        assert!(step.outcomes.is_empty());
        assert_eq!(c.stats().duplicates_ignored, 1);

        let installed =
            target.install_repaired(vec![(install.repair.extent, install.payload.clone())]);
        let step = c.record_install(2, install.id, installed);
        assert_eq!(step.outcomes.len(), 1);
        assert_eq!(step.outcomes[0].result, RepairResult::Succeeded);
        assert_eq!(
            target.read_extent(ExtentId(1)).unwrap(),
            source.read_extent(ExtentId(1)).unwrap()
        );

        // A duplicate confirmation records no second outcome.
        let step = c.record_install(2, install.id, Ok(()));
        assert!(step.outcomes.is_empty());

        // Success was recorded into the scheduler: the same reports do not
        // re-emit the repair on later ticks.
        let step = c.tick(3);
        assert!(step.requests.is_empty());
        assert!(step.outcomes.is_empty());
    }

    #[test]
    fn refusal_is_recorded_and_backs_off_before_reemitting() {
        let mut c = coordinator(4, 10, 1);
        ingest_pair(&mut c, 0);
        let step = c.tick(0);
        let request = step.requests[0];

        let step = c.on_response(
            1,
            FetchResponse::Refused {
                id: request.id,
                source: NodeId(1),
                extent: ExtentId(1),
                reason: FetchRefusal::Corrupt,
            },
        );
        assert_eq!(step.outcomes.len(), 1);
        assert_eq!(step.outcomes[0].result, RepairResult::Failed);
        assert!(step.installs.is_empty());

        // The failure reached the scheduler: the repair backs off instead of
        // being re-emitted (or stuck in flight) on the next tick.
        let step = c.tick(2);
        assert!(step.requests.is_empty());
        assert_eq!(step.backing_off, 1);

        // After the backoff expires it is emitted again as a fresh request.
        let step = c.tick(11);
        assert_eq!(step.requests.len(), 1);
        assert_ne!(step.requests[0].id, request.id);
        assert_eq!(step.requests[0].attempt, 1);
    }

    #[test]
    fn timeout_exhausted_is_recorded_and_backs_off() {
        // No retries: the first timeout fails the repair.
        let mut c = coordinator(4, 5, 0);
        ingest_pair(&mut c, 0);
        let step = c.tick(0);
        assert_eq!(step.requests.len(), 1);

        // Before the deadline nothing happens.
        let step = c.tick(4);
        assert!(step.requests.is_empty());
        assert!(step.outcomes.is_empty());

        let step = c.tick(5);
        assert!(step.requests.is_empty());
        assert_eq!(step.outcomes.len(), 1);
        assert_eq!(step.outcomes[0].result, RepairResult::Failed);
        // Recorded in the same tick, so the scheduler already backs it off
        // rather than re-emitting it immediately.
        assert_eq!(step.backing_off, 1);
        assert_eq!(c.stats().timeouts, 1);

        let step = c.tick(15);
        assert_eq!(step.requests.len(), 1);
    }

    #[test]
    fn install_failure_is_recorded_and_backs_off() {
        let source = store_with(3);
        let mut c = coordinator(4, 10, 1);
        ingest_pair(&mut c, 0);
        let step = c.tick(0);
        let response = respond(NodeId(1), &source, &step.requests[0]);
        let step = c.on_response(1, response);
        let install = step.installs[0].clone();

        let step = c.record_install(2, install.id, Err(Error::Corrupt(ExtentId(1))));
        assert_eq!(step.outcomes.len(), 1);
        assert_eq!(step.outcomes[0].result, RepairResult::Failed);

        let step = c.tick(3);
        assert!(step.requests.is_empty());
        assert_eq!(step.backing_off, 1);
        let step = c.tick(12);
        assert_eq!(step.requests.len(), 1);
    }

    #[test]
    fn corrupt_source_is_never_chosen_and_bad_crc_never_installs() {
        let source = store_with(3);
        let mut c = coordinator(4, 10, 1);
        // Node 1 is also corrupt on extent 1, node 3 is healthy: the repair
        // must source from node 3 even though node 1 has the lower id.
        c.ingest(0, report(1, 3, &[1], &[(1, 2)]));
        c.ingest(0, report(2, 3, &[1], &[(1, 2)]));
        c.ingest(0, report(3, 3, &[], &[(1, 2)]));
        let step = c.tick(0);
        // Both corrupt targets repair from node 3.
        assert_eq!(step.requests.len(), 2);
        assert!(step.requests.iter().all(|r| r.source == NodeId(3)));

        // A payload whose CRC does not verify is rejected, not installed,
        // and the repair stays outstanding for a good response.
        let request = step.requests[0];
        let mut bad = respond(NodeId(3), &source, &request);
        if let FetchResponse::Payload { payload, .. } = &mut bad {
            payload[0] ^= 0xFF;
        }
        let step = c.on_response(1, bad);
        assert!(step.installs.is_empty());
        assert!(step.outcomes.is_empty());
        assert_eq!(c.stats().rejected_responses, 1);

        let good = respond(NodeId(3), &source, &request);
        let step = c.on_response(2, good);
        assert_eq!(step.installs.len(), 1);
    }

    #[test]
    fn unrepairable_is_surfaced_once_then_backs_off() {
        let mut c = coordinator(4, 10, 1);
        // Every replica corrupt on extent 1: no eligible source.
        c.ingest(0, report(1, 3, &[1], &[(1, 2)]));
        c.ingest(0, report(2, 3, &[1], &[(1, 2)]));
        let step = c.tick(0);
        assert!(step.requests.is_empty());
        assert_eq!(
            step.unrepairable,
            vec![(NodeId(1), ExtentId(1)), (NodeId(2), ExtentId(1))]
        );
        // Not re-surfaced every tick; it backs off in the scheduler.
        let step = c.tick(1);
        assert!(step.unrepairable.is_empty());
        assert_eq!(step.backing_off, 2);
    }

    #[test]
    fn rate_limit_defers_and_next_tick_emits_the_rest() {
        let source = store_with(3);
        let mut c = coordinator(1, 10, 1);
        c.ingest(0, report(1, 3, &[], &[(1, 2), (2, 3)]));
        c.ingest(0, report(2, 3, &[1, 2], &[(1, 2), (2, 3)]));
        let step = c.tick(0);
        assert_eq!(step.requests.len(), 1);
        assert_eq!(step.requests[0].extent, ExtentId(1));
        assert_eq!(step.deferred, 1);

        // Finish the first repair; the deferred one is emitted next tick.
        let response = respond(NodeId(1), &source, &step.requests[0]);
        let step = c.on_response(1, response);
        let install = step.installs[0].clone();
        let step = c.record_install(1, install.id, Ok(()));
        assert_eq!(step.outcomes[0].result, RepairResult::Succeeded);

        let step = c.tick(2);
        assert_eq!(step.requests.len(), 1);
        assert_eq!(step.requests[0].extent, ExtentId(2));
        assert_eq!(step.deferred, 0);
    }
}
