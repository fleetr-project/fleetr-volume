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
//!
//! Cumulative outcome counters ([`CoordinatorStats`], via
//! [`RepairCoordinator::stats`]) are incremented at that same recording
//! point, so they inherit the exactly-once property: inspecting a step
//! repeatedly or feeding duplicate responses never double-counts. The
//! counters survive a restart only if the shell persists the
//! [`RepairCoordinator::stats`] snapshot and seeds the next coordinator
//! with [`RepairCoordinator::with_stats`]; the coordinator itself
//! does no I/O, and [`crate::coordinator_stats_store`] is the durable
//! file store a shell persists through. [`encode_coordinator_stats`] /
//! [`decode_coordinator_stats`] give that snapshot one versioned,
//! checksummed byte format so shells do not invent their own. Seeding
//! restores counters only, not scheduler or in-flight state.

use crate::chain::NodeId;
use crate::extent::{crc32, Error, ExtentId};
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

/// Cumulative, saturating counters for every terminal repair outcome the
/// coordinator recorded, plus the composed requester's counters. Plain
/// data, copied out by [`RepairCoordinator::stats`] and accepted back by
/// [`RepairCoordinator::with_stats`], so a shell that persists the
/// snapshot can carry the counters across a restart. A fresh coordinator
/// ([`RepairCoordinator::new`]) starts at zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoordinatorStats {
    /// Repairs whose install the caller confirmed successful.
    pub installs: u64,
    /// Repairs recorded as failed, for any reason: refusals, exhausted
    /// timeouts, failed installs, and internal failures. `refusals` and
    /// `timeouts` below are subsets of this count, so terminal outcomes
    /// total `installs + failures`.
    pub failures: u64,
    /// Failures caused by a typed refusal from the source.
    pub refusals: u64,
    /// Failures caused by a fetch timeout with retries exhausted. (Every
    /// expired attempt, including retried ones, is in `fetch.timeouts`.)
    pub timeouts: u64,
    /// Unrepairable (target, extent) surfacings: one per entry surfaced on
    /// a tick, matching the scheduler backoff semantics, so an extent that
    /// stays unrepairable is counted again only when it is re-surfaced
    /// after its backoff expires.
    pub unrepairable: u64,
    /// The composed requester's counters (duplicates, rejections, expired
    /// attempts, retries) at snapshot time.
    pub fetch: FetchStats,
}

/// Why decoding a [`CoordinatorStats`] snapshot failed. Every variant is
/// a rejection of the bytes, never a partially decoded snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordinatorStatsCodecError {
    /// The first four bytes are not the stats snapshot magic.
    BadMagic,
    /// A snapshot of a version this codec does not speak.
    UnsupportedVersion(u8),
    /// The input ends before the fixed-size snapshot is complete.
    Truncated,
    /// Bytes follow the end of the snapshot. The codec carries exactly
    /// one snapshot; framing is the caller's job.
    TrailingBytes,
    /// The trailing CRC does not match the snapshot bytes, so a counter
    /// (or the header) was corrupted in storage or transit.
    BadChecksum,
}

impl std::fmt::Display for CoordinatorStatsCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CoordinatorStatsCodecError::BadMagic => {
                write!(f, "not a coordinator stats snapshot (bad magic)")
            }
            CoordinatorStatsCodecError::UnsupportedVersion(v) => {
                write!(f, "unsupported coordinator stats snapshot version {v}")
            }
            CoordinatorStatsCodecError::Truncated => {
                write!(f, "truncated coordinator stats snapshot")
            }
            CoordinatorStatsCodecError::TrailingBytes => {
                write!(f, "trailing bytes after coordinator stats snapshot")
            }
            CoordinatorStatsCodecError::BadChecksum => {
                write!(f, "coordinator stats snapshot checksum mismatch")
            }
        }
    }
}

impl std::error::Error for CoordinatorStatsCodecError {}

// Snapshot format, version 1, following the fetch wire codec
// (`crate::fetch`). All integers little-endian, fixed width, no length
// fields, so decoding allocates nothing sized by untrusted input:
//
//   magic "FXCS" (4) | version u8 = 1 | counters (u64 each, in order):
//   installs, failures, refusals, timeouts, unrepairable,
//   fetch.duplicates_ignored, fetch.rejected_responses,
//   fetch.unknown_responses, fetch.timeouts, fetch.retries |
//   crc32 u32 over every preceding byte
//
// The CRC trailer is what makes a corrupted counter a typed rejection
// instead of a silently wrong seed: counters are persisted across
// restarts, so a bit flip must not restore as a plausible value.
const STATS_MAGIC: &[u8; 4] = b"FXCS";
const STATS_VERSION: u8 = 1;
pub(crate) const STATS_LEN: usize = 4 + 1 + 10 * 8 + 4;

/// Encodes one stats snapshot for the shell to persist. Infallible:
/// every field is fixed-size. Decode with
/// [`decode_coordinator_stats`] and seed the next coordinator with
/// [`RepairCoordinator::with_stats`].
pub fn encode_coordinator_stats(stats: &CoordinatorStats) -> Vec<u8> {
    let mut v = Vec::with_capacity(STATS_LEN);
    v.extend_from_slice(STATS_MAGIC);
    v.push(STATS_VERSION);
    for n in [
        stats.installs,
        stats.failures,
        stats.refusals,
        stats.timeouts,
        stats.unrepairable,
        stats.fetch.duplicates_ignored,
        stats.fetch.rejected_responses,
        stats.fetch.unknown_responses,
        stats.fetch.timeouts,
        stats.fetch.retries,
    ] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    let crc = crc32(&v);
    v.extend_from_slice(&crc.to_le_bytes());
    v
}

/// Decodes one stats snapshot. Bad magic, an unsupported version,
/// truncation, trailing bytes, and a checksum mismatch are all typed
/// errors; no input panics or drives an allocation.
pub fn decode_coordinator_stats(
    bytes: &[u8],
) -> Result<CoordinatorStats, CoordinatorStatsCodecError> {
    if bytes.len() < STATS_LEN {
        // Still name a wrong magic/version when enough header is present,
        // so a foreign buffer is not misreported as a short snapshot.
        if bytes.len() >= 4 && &bytes[..4] != STATS_MAGIC {
            return Err(CoordinatorStatsCodecError::BadMagic);
        }
        if bytes.len() >= 5 && bytes[4] != STATS_VERSION {
            return Err(CoordinatorStatsCodecError::UnsupportedVersion(bytes[4]));
        }
        return Err(CoordinatorStatsCodecError::Truncated);
    }
    if &bytes[..4] != STATS_MAGIC {
        return Err(CoordinatorStatsCodecError::BadMagic);
    }
    if bytes[4] != STATS_VERSION {
        return Err(CoordinatorStatsCodecError::UnsupportedVersion(bytes[4]));
    }
    if bytes.len() > STATS_LEN {
        return Err(CoordinatorStatsCodecError::TrailingBytes);
    }
    let (body, crc_bytes) = bytes.split_at(STATS_LEN - 4);
    let stored = u32::from_le_bytes(crc_bytes.try_into().expect("4 bytes"));
    if crc32(body) != stored {
        return Err(CoordinatorStatsCodecError::BadChecksum);
    }
    let mut counters = [0u64; 10];
    for (i, counter) in counters.iter_mut().enumerate() {
        let at = 5 + i * 8;
        *counter = u64::from_le_bytes(body[at..at + 8].try_into().expect("8 bytes"));
    }
    Ok(CoordinatorStats {
        installs: counters[0],
        failures: counters[1],
        refusals: counters[2],
        timeouts: counters[3],
        unrepairable: counters[4],
        fetch: FetchStats {
            duplicates_ignored: counters[5],
            rejected_responses: counters[6],
            unknown_responses: counters[7],
            timeouts: counters[8],
            retries: counters[9],
        },
    })
}

/// Which terminal path produced an outcome, so `record` can attribute the
/// failure counters. The outcome itself only carries success/failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutcomeKind {
    /// A typed refusal answered the fetch request.
    Refusal,
    /// A fetch timeout with retries exhausted.
    Timeout,
    /// The caller confirmed the install result (success or failure).
    Install,
    /// A failure with no fetch outcome behind it (see `tick`).
    Internal,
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
    /// Outcome counters; the `fetch` field is filled in by `stats()` from
    /// the requester and stays default here.
    counters: CoordinatorStats,
}

impl RepairCoordinator {
    pub fn new(config: RepairCoordinatorConfig) -> Self {
        RepairCoordinator::with_stats(config, CoordinatorStats::default())
    }

    /// A coordinator seeded with prior outcome counters, for example a
    /// [`RepairCoordinator::stats`] snapshot the shell persisted before a
    /// restart. Seeding affects counters only: scheduling and fetch
    /// behaviour are identical to [`RepairCoordinator::new`], and no
    /// in-flight or finished repair is remembered, so a duplicate or
    /// late response from before the restart installs nothing and
    /// records no second terminal outcome (the requester counts it as
    /// unknown). Counters only move up from the seed, saturating at
    /// `u64::MAX` instead of wrapping.
    pub fn with_stats(config: RepairCoordinatorConfig, stats: CoordinatorStats) -> Self {
        RepairCoordinator {
            scheduler: RepairScheduler::new(config.scheduler),
            requester: FetchRequester::with_stats(config.fetch, stats.fetch),
            reports: BTreeMap::new(),
            counters: CoordinatorStats {
                fetch: FetchStats::default(),
                ..stats
            },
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
        self.absorb(now, fetch_step, OutcomeKind::Timeout, &mut step);

        let batch = self.scheduler.tick(now);
        self.counters.unrepairable = self
            .counters
            .unrepairable
            .saturating_add(batch.unrepairable.len() as u64);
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
                        OutcomeKind::Internal,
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
        self.absorb(now, fetch_step, OutcomeKind::Refusal, &mut step);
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
        self.absorb(now, fetch_step, OutcomeKind::Install, &mut step);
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

    /// Cumulative outcome counters (see [`CoordinatorStats`]), including
    /// the requester's counters for responses and timeouts absorbed
    /// without installing. Persist this snapshot and seed the next
    /// coordinator with [`RepairCoordinator::with_stats`] to carry the
    /// counters across a restart.
    pub fn stats(&self) -> CoordinatorStats {
        CoordinatorStats {
            fetch: self.requester.stats(),
            ..self.counters
        }
    }

    /// Moves one requester step into `step`, recording each of its outcomes
    /// into the scheduler exactly once. The requester produces each outcome
    /// at most once per repair, so absorbing is the single recording point
    /// for every terminal path (refusal, timeout, install result).
    fn absorb(
        &mut self,
        now: u64,
        fetch_step: FetchStep,
        kind: OutcomeKind,
        step: &mut CoordinatorStep,
    ) {
        step.requests.extend(fetch_step.requests);
        step.installs.extend(fetch_step.installs);
        for outcome in fetch_step.outcomes {
            self.record(now, outcome, kind, step);
        }
    }

    fn record(
        &mut self,
        now: u64,
        outcome: FetchOutcome,
        kind: OutcomeKind,
        step: &mut CoordinatorStep,
    ) {
        self.scheduler
            .record_result(now, outcome.repair, outcome.result);
        // Counted here, at the single recording point, so the counters are
        // exactly-once like the scheduler recording itself.
        match outcome.result {
            RepairResult::Succeeded => {
                self.counters.installs = self.counters.installs.saturating_add(1);
            }
            RepairResult::Failed | RepairResult::Unrepairable => {
                self.counters.failures = self.counters.failures.saturating_add(1);
                match kind {
                    OutcomeKind::Refusal => {
                        self.counters.refusals = self.counters.refusals.saturating_add(1);
                    }
                    OutcomeKind::Timeout => {
                        self.counters.timeouts = self.counters.timeouts.saturating_add(1);
                    }
                    OutcomeKind::Install | OutcomeKind::Internal => {}
                }
            }
        }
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

    fn config(rate_limit: usize, timeout: u64, max_retries: u32) -> RepairCoordinatorConfig {
        RepairCoordinatorConfig {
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
        }
    }

    fn coordinator(rate_limit: usize, timeout: u64, max_retries: u32) -> RepairCoordinator {
        RepairCoordinator::new(config(rate_limit, timeout, max_retries))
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
        assert_eq!(c.stats().fetch.duplicates_ignored, 1);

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
        assert_eq!(c.stats().fetch.timeouts, 1);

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
        assert_eq!(c.stats().fetch.rejected_responses, 1);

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

    #[test]
    fn stats_count_a_success_exactly_once() {
        let source = store_with(3);
        let mut c = coordinator(4, 10, 1);
        assert_eq!(c.stats(), CoordinatorStats::default());
        ingest_pair(&mut c, 0);
        let step = c.tick(0);
        let response = respond(NodeId(1), &source, &step.requests[0]);
        let step = c.on_response(1, response.clone());
        let install = step.installs[0].clone();
        // Nothing terminal yet: no counter moves before confirmation.
        assert_eq!(c.stats().installs, 0);
        assert_eq!(c.stats().failures, 0);

        let step = c.record_install(2, install.id, Ok(()));
        assert_eq!(step.outcomes.len(), 1);
        // Inspecting the step and the snapshot repeatedly counts nothing.
        for _ in 0..3 {
            assert_eq!(step.outcomes[0].result, RepairResult::Succeeded);
            assert_eq!(c.stats().installs, 1);
            assert_eq!(c.stats().failures, 0);
        }
        // Duplicate/late response and duplicate confirmation count nothing.
        let step = c.on_response(3, response);
        assert!(step.outcomes.is_empty());
        let step = c.record_install(3, install.id, Ok(()));
        assert!(step.outcomes.is_empty());
        let stats = c.stats();
        assert_eq!(stats.installs, 1);
        assert_eq!(stats.failures, 0);
        assert_eq!(stats.refusals, 0);
        assert_eq!(stats.timeouts, 0);
        assert_eq!(stats.unrepairable, 0);
    }

    #[test]
    fn stats_attribute_refusal_install_failure_and_timeout() {
        let source = store_with(3);

        // Refusal: a failure, attributed to refusals only.
        let mut c = coordinator(4, 10, 1);
        ingest_pair(&mut c, 0);
        let request = c.tick(0).requests[0];
        let refused = FetchResponse::Refused {
            id: request.id,
            source: NodeId(1),
            extent: ExtentId(1),
            reason: FetchRefusal::Corrupt,
        };
        c.on_response(1, refused.clone());
        // A duplicate refusal counts nothing more.
        c.on_response(1, refused);
        let stats = c.stats();
        assert_eq!(stats.failures, 1);
        assert_eq!(stats.refusals, 1);
        assert_eq!(stats.timeouts, 0);
        assert_eq!(stats.installs, 0);

        // Failed install: a failure, attributed to neither refusals nor
        // timeouts.
        let mut c = coordinator(4, 10, 1);
        ingest_pair(&mut c, 0);
        let step = c.tick(0);
        let response = respond(NodeId(1), &source, &step.requests[0]);
        let install = c.on_response(1, response).installs[0].clone();
        c.record_install(2, install.id, Err(Error::Corrupt(ExtentId(1))));
        let stats = c.stats();
        assert_eq!(stats.failures, 1);
        assert_eq!(stats.refusals, 0);
        assert_eq!(stats.timeouts, 0);
        assert_eq!(stats.installs, 0);

        // Exhausted timeout: a failure, attributed to timeouts only.
        let mut c = coordinator(4, 5, 0);
        ingest_pair(&mut c, 0);
        c.tick(0);
        c.tick(5);
        let stats = c.stats();
        assert_eq!(stats.failures, 1);
        assert_eq!(stats.timeouts, 1);
        assert_eq!(stats.refusals, 0);
        assert_eq!(stats.installs, 0);
        // The requester's per-attempt timeout count rides along.
        assert_eq!(stats.fetch.timeouts, 1);
    }

    #[test]
    fn stats_count_unrepairable_once_per_surfacing() {
        let mut c = coordinator(4, 10, 1);
        c.ingest(0, report(1, 3, &[1], &[(1, 2)]));
        c.ingest(0, report(2, 3, &[1], &[(1, 2)]));
        let step = c.tick(0);
        assert_eq!(step.unrepairable.len(), 2);
        assert_eq!(c.stats().unrepairable, 2);
        // Backing off: not re-surfaced, not re-counted.
        let step = c.tick(1);
        assert!(step.unrepairable.is_empty());
        assert_eq!(c.stats().unrepairable, 2);
        // After backoff expires it is surfaced (and counted) again.
        let step = c.tick(11);
        assert_eq!(step.unrepairable.len(), 2);
        assert_eq!(c.stats().unrepairable, 4);
        assert_eq!(c.stats().failures, 0);
    }

    #[test]
    fn stats_snapshot_restores_into_a_new_coordinator_without_double_counting() {
        let source = store_with(3);
        let mut c = coordinator(4, 10, 1);
        ingest_pair(&mut c, 0);
        let request = c.tick(0).requests[0];
        let response = respond(NodeId(1), &source, &request);
        let install = c.on_response(1, response.clone()).installs[0].clone();
        // A duplicate response before the snapshot: counted once, in the
        // fetch counters the snapshot must also carry.
        c.on_response(1, response.clone());
        c.record_install(2, install.id, Ok(()));
        let snapshot = c.stats();
        assert_eq!(snapshot.installs, 1);
        assert_eq!(snapshot.fetch.duplicates_ignored, 1);

        // Restore into a new coordinator (the restart seam): counters
        // match the snapshot exactly, fetch counters included.
        let mut restored = RepairCoordinator::with_stats(config(4, 10, 1), snapshot);
        assert_eq!(restored.stats(), snapshot);

        // The pre-restart response fed again installs nothing and records
        // no second terminal outcome; only the requester's unknown count
        // moves, since finished ids are not part of the snapshot.
        let step = restored.on_response(3, response);
        assert!(step.installs.is_empty());
        assert!(step.outcomes.is_empty());
        let stats = restored.stats();
        assert_eq!(stats.installs, snapshot.installs);
        assert_eq!(stats.failures, snapshot.failures);
        assert_eq!(stats.fetch.duplicates_ignored, 1);
        assert_eq!(stats.fetch.unknown_responses, 1);

        // Scheduling/fetch behaviour is unaffected by the seed: a fresh
        // repair runs end to end and increments from the seeded values,
        // exactly once despite a duplicate response and confirmation.
        ingest_pair(&mut restored, 4);
        let request = restored.tick(4).requests[0];
        let response = respond(NodeId(1), &source, &request);
        let install = restored.on_response(5, response.clone()).installs[0].clone();
        restored.on_response(5, response);
        restored.record_install(6, install.id, Ok(()));
        restored.record_install(6, install.id, Ok(()));
        let stats = restored.stats();
        assert_eq!(stats.installs, 2);
        assert_eq!(stats.failures, 0);
        assert_eq!(stats.fetch.duplicates_ignored, 2);
    }

    /// Distinct non-zero value in every counter, so a codec that swaps,
    /// drops, or zeroes a field cannot round-trip.
    fn distinct_stats() -> CoordinatorStats {
        CoordinatorStats {
            installs: 11,
            failures: 22,
            refusals: 33,
            timeouts: 44,
            unrepairable: 55,
            fetch: FetchStats {
                duplicates_ignored: 66,
                rejected_responses: 77,
                unknown_responses: 88,
                timeouts: 99,
                retries: 111,
            },
        }
    }

    #[test]
    fn stats_codec_round_trips_every_counter() {
        let stats = distinct_stats();
        let bytes = encode_coordinator_stats(&stats);
        // Fixed size: magic, version, ten u64 counters, CRC trailer.
        assert_eq!(bytes.len(), 89);
        assert_eq!(&bytes[..4], b"FXCS");
        assert_eq!(bytes[4], 1);
        assert_eq!(decode_coordinator_stats(&bytes), Ok(stats));
        // The all-zero snapshot round-trips too.
        let zero = CoordinatorStats::default();
        assert_eq!(
            decode_coordinator_stats(&encode_coordinator_stats(&zero)),
            Ok(zero)
        );
        // Saturating extremes survive exactly, not clamped or wrapped.
        let maxed = CoordinatorStats {
            installs: u64::MAX,
            fetch: FetchStats {
                retries: u64::MAX - 1,
                ..FetchStats::default()
            },
            ..CoordinatorStats::default()
        };
        assert_eq!(
            decode_coordinator_stats(&encode_coordinator_stats(&maxed)),
            Ok(maxed)
        );
    }

    #[test]
    fn decoded_snapshot_seeds_a_coordinator_that_keeps_counting() {
        let source = store_with(3);
        let seed = distinct_stats();
        let restored = decode_coordinator_stats(&encode_coordinator_stats(&seed)).unwrap();
        let mut c = RepairCoordinator::with_stats(config(4, 10, 1), restored);
        // Seeding reproduces the exact counters, fetch counters included.
        assert_eq!(c.stats(), seed);

        // One successful repair increments installs from the seeded
        // value; a duplicate response increments only its own counter,
        // exactly once despite a duplicate confirmation.
        ingest_pair(&mut c, 0);
        let request = c.tick(0).requests[0];
        let response = respond(NodeId(1), &source, &request);
        let install = c.on_response(1, response.clone()).installs[0].clone();
        c.on_response(1, response);
        c.record_install(2, install.id, Ok(()));
        c.record_install(2, install.id, Ok(()));
        let stats = c.stats();
        assert_eq!(stats.installs, seed.installs + 1);
        assert_eq!(stats.fetch.duplicates_ignored, 67);
        // Untouched counters keep their seeded values.
        assert_eq!(stats.failures, seed.failures);
        assert_eq!(stats.refusals, seed.refusals);
        assert_eq!(stats.timeouts, seed.timeouts);
        assert_eq!(stats.unrepairable, seed.unrepairable);
        assert_eq!(stats.fetch.rejected_responses, 77);
        assert_eq!(stats.fetch.unknown_responses, 88);
        assert_eq!(stats.fetch.timeouts, 99);
        assert_eq!(stats.fetch.retries, 111);
    }

    #[test]
    fn stats_codec_rejects_corrupt_truncated_and_unknown_version() {
        let bytes = encode_coordinator_stats(&distinct_stats());

        // Every proper prefix is truncated, never a partial snapshot.
        for len in 0..bytes.len() {
            assert_eq!(
                decode_coordinator_stats(&bytes[..len]),
                Err(CoordinatorStatsCodecError::Truncated),
                "prefix of {len} bytes"
            );
        }
        // Trailing bytes are rejected, not ignored.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert_eq!(
            decode_coordinator_stats(&trailing),
            Err(CoordinatorStatsCodecError::TrailingBytes)
        );
        // Unknown version is named, even with an otherwise valid body.
        let mut unknown = bytes.clone();
        unknown[4] = 2;
        assert_eq!(
            decode_coordinator_stats(&unknown),
            Err(CoordinatorStatsCodecError::UnsupportedVersion(2))
        );
        // Foreign magic is named, including in a short buffer.
        let mut foreign = bytes.clone();
        foreign[0] ^= 0xFF;
        assert_eq!(
            decode_coordinator_stats(&foreign),
            Err(CoordinatorStatsCodecError::BadMagic)
        );
        assert_eq!(
            decode_coordinator_stats(b"XXXX"),
            Err(CoordinatorStatsCodecError::BadMagic)
        );
        // A flipped bit anywhere in the counters or the CRC trailer is
        // caught by the checksum, never restored as a wrong counter.
        for at in [5, 20, 44, 84, 88] {
            let mut corrupt = bytes.clone();
            corrupt[at] ^= 0x01;
            assert_eq!(
                decode_coordinator_stats(&corrupt),
                Err(CoordinatorStatsCodecError::BadChecksum),
                "flip at byte {at}"
            );
        }
    }

    #[test]
    fn seeded_counters_saturate_instead_of_wrapping() {
        let source = store_with(3);
        let seed = CoordinatorStats {
            installs: u64::MAX,
            fetch: FetchStats {
                duplicates_ignored: u64::MAX,
                ..FetchStats::default()
            },
            ..CoordinatorStats::default()
        };
        let mut c = RepairCoordinator::with_stats(config(4, 10, 1), seed);
        assert_eq!(c.stats(), seed);
        ingest_pair(&mut c, 0);
        let request = c.tick(0).requests[0];
        let response = respond(NodeId(1), &source, &request);
        let install = c.on_response(1, response.clone()).installs[0].clone();
        c.on_response(1, response);
        c.record_install(2, install.id, Ok(()));
        // Monotonic: pinned at the maximum, never wrapped to a small
        // value (and no overflow panic).
        assert_eq!(c.stats().installs, u64::MAX);
        assert_eq!(c.stats().fetch.duplicates_ignored, u64::MAX);
    }
}
