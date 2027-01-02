//! Background scrubbing, replica repair planning, and locality hints (sans-IO).
//!
//! Scrubbing re-verifies the CRC of every stored extent so bit rot is found by a background
//! pass instead of by a client read. [`scan_batch`] checks a bounded slice of a replica's
//! extents per call (the caller owns cadence and I/O scheduling); each replica reports a
//! [`ReplicaReport`], [`plan_repairs`] turns a set of reports into a deterministic,
//! rate-limited list of [`Repair`] actions plus the extents nobody can repair, and
//! [`drive_repairs`] executes a plan: it fetches each chosen source extent through a
//! caller-supplied transport and installs it into the target store.
//! [`RepairScheduler`] adds cadence on top: it holds the latest report per replica,
//! drops stale ones, emits rate-limited batches per caller tick, and backs off
//! failed or unrepairable repairs exponentially. Its full state round-trips
//! through [`RepairSchedulerSnapshot`] and its versioned codec, so a restart
//! keeps ingested reports, in-flight repairs, and attempt history instead of
//! starting empty. [`crate::fetch`] is the
//! sans-IO extent-fetch protocol that executes a batch, and
//! [`crate::coordinator::RepairCoordinator`] composes scheduler and
//! requester; the transport and the volume controller routing its messages
//! live in the integration repo.
//!
//! Repair safety rules, in order:
//! * a corrupt extent is never served and never used as a repair source;
//! * a source's generation for the corrupt extent itself must be at least as new as the
//!   target's generation for that extent, so repair can never overwrite newer data with
//!   a stale copy. The comparison is per extent, not per volume: a replica that lags
//!   overall but is current for this extent is a usable source, and a replica ahead
//!   overall but behind on this extent is not;
//! * among eligible sources the newest extent generation wins, ties break on the lowest
//!   node id, so every coordinator computing the plan from the same reports gets the
//!   same plan.
//!
//! [`LocalityHint`] is the plain-data signal this crate exposes for scheduler scoring:
//! where healthy, current replicas live. It carries no scheduler dependency.

use crate::chain::NodeId;
use crate::extent::{crc32, Backend, Error, ExtentId, ExtentStore};
use std::collections::{BTreeMap, BTreeSet};

/// Verifies stored extents with id greater than `after` (or from the start when `None`),
/// at most `limit` of them, in ascending order. Returns the corrupt extents found and the
/// cursor for the next batch (the last extent checked; `None` when nothing was checked,
/// which is how the caller knows the scan is complete and can restart from `None`). A
/// `limit` of 0 checks
/// nothing and returns `after` unchanged, so a paused scrubber resumes where it stopped.
/// Never-written extents are not stored and are not checked: they read as zeros and have
/// no bytes to rot.
pub fn scan_batch<B: Backend>(
    store: &ExtentStore<B>,
    after: Option<ExtentId>,
    limit: usize,
) -> (Vec<ExtentId>, Option<ExtentId>) {
    if limit == 0 {
        return (Vec::new(), after);
    }
    let mut corrupt = Vec::new();
    let mut cursor = None;
    let mut checked = 0;
    for id in store.backend().list() {
        if after.is_some_and(|a| id <= a) {
            continue;
        }
        if store.read_extent(id).is_err() {
            corrupt.push(id);
        }
        cursor = Some(id);
        checked += 1;
        if checked >= limit {
            break;
        }
    }
    (corrupt, cursor)
}

/// What one replica reports about itself after a scrub pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaReport {
    pub node: NodeId,
    /// Store generation (write sequence number) at scrub time.
    pub generation: u64,
    /// Generation of the last write that touched each stored extent (the store's
    /// dirty map, restricted to stored extents). A never-written extent is absent
    /// and has generation 0 (see [`ReplicaReport::extent_generation`]).
    ///
    /// Size bound: one entry per stored extent, so a report grows with the volume's
    /// stored extent count. It cannot be trimmed to the corrupt extents alone: a
    /// healthy replica emits its report without knowing which extents are corrupt
    /// on other replicas, and repair planning needs this replica's generation for
    /// exactly those extents. Hypothesis: this is acceptable while the report stays
    /// controller-local plain data (the chain replica hands it to the controller in
    /// process, like [`JoinReport`]'s per-extent CRCs); if a report ever crosses the
    /// network it needs batching like [`JoinReportBatch`]. Verify by checking where
    /// `Output::ScrubReport` is consumed before adding a wire format for it.
    pub extent_generations: BTreeMap<ExtentId, u64>,
    /// Extents whose CRC failed verification.
    pub corrupt: BTreeSet<ExtentId>,
}

impl ReplicaReport {
    pub fn is_healthy(&self) -> bool {
        self.corrupt.is_empty()
    }

    /// Generation of the last write that touched `extent` on this replica; 0 for a
    /// never-written extent (absent from [`Self::extent_generations`]).
    pub fn extent_generation(&self, extent: ExtentId) -> u64 {
        self.extent_generations.get(&extent).copied().unwrap_or(0)
    }
}

/// Builds the [`ReplicaReport`] for a replica's store after a scrub pass found
/// `corrupt` extents corrupt. Pure: it only reads the store.
pub fn scrub_report<B: Backend>(
    node: NodeId,
    store: &ExtentStore<B>,
    corrupt: BTreeSet<ExtentId>,
) -> ReplicaReport {
    ReplicaReport {
        node,
        generation: store.generation(),
        extent_generations: store.extent_generations(),
        corrupt,
    }
}

/// What a replica reports about itself when it wants to join (or rejoin) a chain: its
/// generation, logical size, extent size, and the CRC of every stored extent's payload
/// (`None` for an extent whose stored CRC does not verify). A never-written extent is
/// absent from the list and reads as zeros.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinReport {
    pub node: NodeId,
    pub generation: u64,
    pub size: u64,
    pub extent_size: u32,
    pub extents: Vec<(ExtentId, Option<u32>)>,
}

/// Maximum number of extent CRCs in one [`JoinReportBatch`], so a join-verification
/// message stays bounded no matter how many extents the volume holds. At roughly
/// 16 bytes per entry on the wire this keeps a batch near 2 KiB.
pub const JOIN_REPORT_BATCH_MAX_EXTENTS: usize = 128;

/// One bounded slice of a [`JoinReport`], as sent in-band during chain join
/// verification: the report header (repeated in every batch, so batches can arrive in
/// any order) plus at most [`JOIN_REPORT_BATCH_MAX_EXTENTS`] extent CRCs. `attempt`
/// identifies one report burst from the candidate: batches from different attempts
/// must never be combined, because they may describe different store states. `index`
/// is this batch's position in `0..batches`; every batch except the last carries
/// exactly [`JOIN_REPORT_BATCH_MAX_EXTENTS`] extents, and the batches together carry
/// `total_extents` extents (an empty store sends one empty batch).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinReportBatch {
    pub node: NodeId,
    pub generation: u64,
    pub size: u64,
    pub extent_size: u32,
    pub attempt: u64,
    pub index: u64,
    pub batches: u64,
    pub total_extents: u64,
    pub extents: Vec<(ExtentId, Option<u32>)>,
}

impl JoinReportBatch {
    /// Number of batches a report of `total_extents` extents is split into.
    pub fn batch_count(total_extents: u64) -> u64 {
        total_extents
            .div_ceil(JOIN_REPORT_BATCH_MAX_EXTENTS as u64)
            .max(1)
    }

    /// Number of extents batch `index` of a `total_extents` report must carry, or
    /// `None` when `index` is out of range.
    pub fn expected_extents(total_extents: u64, index: u64) -> Option<usize> {
        if index >= Self::batch_count(total_extents) {
            return None;
        }
        let start = index * JOIN_REPORT_BATCH_MAX_EXTENTS as u64;
        let remaining = total_extents.saturating_sub(start);
        Some(remaining.min(JOIN_REPORT_BATCH_MAX_EXTENTS as u64) as usize)
    }
}

/// Builds the [`JoinReport`] for a replica's store. Pure: it only reads the store.
pub fn join_report<B: Backend>(node: NodeId, store: &ExtentStore<B>) -> JoinReport {
    let extents = store
        .backend()
        .list()
        .into_iter()
        .map(|id| {
            let crc = store.read_extent(id).ok().map(|payload| crc32(&payload));
            (id, crc)
        })
        .collect();
    JoinReport {
        node,
        generation: store.generation(),
        size: store.size(),
        extent_size: store.extent_size(),
        extents,
    }
}

/// Splits a replica's join report into bounded [`JoinReportBatch`]es for one
/// verification `attempt`, in ascending extent order. Every batch describes the same
/// store state (this call reads the store once), so the receiver may accumulate them
/// in any arrival order and reassemble the equivalent [`JoinReport`]. Pure: it only
/// reads the store.
pub fn join_report_batches<B: Backend>(
    node: NodeId,
    store: &ExtentStore<B>,
    attempt: u64,
) -> Vec<JoinReportBatch> {
    let ids = store.backend().list();
    let total_extents = ids.len() as u64;
    let batches = JoinReportBatch::batch_count(total_extents);
    (0..batches)
        .map(|index| {
            let start = index as usize * JOIN_REPORT_BATCH_MAX_EXTENTS;
            let end = (start + JOIN_REPORT_BATCH_MAX_EXTENTS).min(ids.len());
            JoinReportBatch {
                node,
                generation: store.generation(),
                size: store.size(),
                extent_size: store.extent_size(),
                attempt,
                index,
                batches,
                total_extents,
                extents: ids[start..end]
                    .iter()
                    .map(|&id| {
                        let crc = store.read_extent(id).ok().map(|payload| crc32(&payload));
                        (id, crc)
                    })
                    .collect(),
            }
        })
        .collect()
}

/// Verifies that `candidate` is empty or a prefix of the history `reference` holds, so it
/// may join the chain behind (or, when a caller checks before promotion, ahead of) the
/// reference. `reference_dirty_since_candidate` must list the extents the reference
/// changed after the candidate's generation (its store's `dirty_since`): those extents
/// legitimately differ and are exempt from comparison, on the condition that joining
/// replaces them wholesale (the chain snapshot does) rather than merging into them.
///
/// Returns [`Error::Diverged`] when the candidate is ahead of the reference (generation
/// or size), when its size disagrees at equal generation, when the extent sizes differ,
/// when a non-exempt extent's CRC differs from the reference's, or when a non-exempt
/// candidate extent is corrupt and so cannot be verified. A corrupt non-exempt extent
/// on the reference side returns [`Error::Corrupt`] instead: the reference cannot vouch
/// for the candidate, which is the reference's fault, not the candidate's divergence.
///
/// This is a pure function of the two reports; a caller that wants to promote a replica
/// to head (where no predecessor exists to verify it in-band) must supply the current
/// tail's report as `reference` and check the candidate before reconfiguring.
pub fn verify_join(
    candidate: &JoinReport,
    reference: &JoinReport,
    reference_dirty_since_candidate: &[ExtentId],
) -> Result<(), Error> {
    if candidate.extent_size != reference.extent_size
        || candidate.generation > reference.generation
        || candidate.size > reference.size
        || (candidate.generation == reference.generation && candidate.size != reference.size)
    {
        return Err(Error::Diverged);
    }
    let dirty: BTreeSet<ExtentId> = reference_dirty_since_candidate.iter().copied().collect();
    let cand: BTreeMap<ExtentId, Option<u32>> = candidate.extents.iter().copied().collect();
    let refr: BTreeMap<ExtentId, Option<u32>> = reference.extents.iter().copied().collect();
    // A never-written extent reads as zeros on either side.
    let zero_crc = crc32(&vec![0u8; candidate.extent_size as usize]);
    let ids: BTreeSet<ExtentId> = cand.keys().chain(refr.keys()).copied().collect();
    for id in ids {
        if dirty.contains(&id) {
            continue;
        }
        let cand_crc = match cand.get(&id) {
            Some(Some(crc)) => *crc,
            // Corrupt and not about to be replaced wholesale: unverifiable, so divergent.
            Some(None) => return Err(Error::Diverged),
            None => zero_crc,
        };
        let ref_crc = match refr.get(&id) {
            Some(Some(crc)) => *crc,
            Some(None) => return Err(Error::Corrupt(id)),
            None => zero_crc,
        };
        if cand_crc != ref_crc {
            return Err(Error::Diverged);
        }
    }
    Ok(())
}

/// One planned repair: copy `extent` from `source` to `target`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Repair {
    pub target: NodeId,
    pub source: NodeId,
    pub extent: ExtentId,
}

/// The outcome of [`plan_repairs`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RepairPlan {
    /// Repairs to execute now, at most the caller's limit, ordered by (target, extent).
    pub repairs: Vec<Repair>,
    /// Corrupt extents with no eligible source: every replica holding them is corrupt, or
    /// every healthy copy's generation for that extent is older than the target's. These
    /// need a human or a later re-plan after catch-up; they are never silently dropped
    /// from the plan.
    pub unrepairable: Vec<(NodeId, ExtentId)>,
    /// Repairs that were plannable but exceeded the rate limit; re-plan to get them.
    pub deferred: usize,
}

/// Plans repairs for every corrupt extent in `reports`, emitting at most `limit` repairs.
/// Deterministic: targets and extents are visited in ascending order and source choice
/// breaks ties on node id, independent of the order of `reports`.
///
/// Source eligibility compares generations for the corrupt extent itself, not the
/// replicas' overall generations: a source is eligible iff it is not corrupt on the
/// extent and its extent generation is at least the target's extent generation, so a
/// replica behind overall but current for this extent can repair it, and a replica
/// ahead overall but behind on this extent cannot. Among eligible sources the newest
/// extent generation wins, lowest node id on ties.
pub fn plan_repairs(reports: &[ReplicaReport], limit: usize) -> RepairPlan {
    let mut sorted: Vec<&ReplicaReport> = reports.iter().collect();
    sorted.sort_by_key(|r| r.node);
    let mut plan = RepairPlan::default();
    for target in &sorted {
        for &extent in &target.corrupt {
            let target_generation = target.extent_generation(extent);
            // Eligible source: another replica, not corrupt on this extent, whose
            // generation for this extent is at least the target's. Newest extent
            // generation wins; lowest node id breaks ties (sorted order + strict
            // `>` keeps the first, i.e. lowest id).
            let mut source: Option<&ReplicaReport> = None;
            for cand in &sorted {
                if cand.node == target.node
                    || cand.corrupt.contains(&extent)
                    || cand.extent_generation(extent) < target_generation
                {
                    continue;
                }
                if source
                    .is_none_or(|s| cand.extent_generation(extent) > s.extent_generation(extent))
                {
                    source = Some(cand);
                }
            }
            match source {
                None => plan.unrepairable.push((target.node, extent)),
                Some(s) if plan.repairs.len() < limit => plan.repairs.push(Repair {
                    target: target.node,
                    source: s.node,
                    extent,
                }),
                Some(_) => plan.deferred += 1,
            }
        }
    }
    plan
}

/// The outcome of [`drive_repairs`]: every corrupt extent in the reports is accounted
/// for as repaired, unrepairable, failed, or deferred; none is silently dropped.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RepairOutcome {
    /// Repairs fetched and installed into their target store.
    pub repaired: Vec<Repair>,
    /// Corrupt extents with no eligible source (see [`RepairPlan::unrepairable`]), plus
    /// planned repairs whose target store was not supplied to the driver.
    pub unrepairable: Vec<(NodeId, ExtentId)>,
    /// Planned repairs that were attempted but failed (fetch error, or a payload the
    /// target store rejected); the target extent is unchanged and still corrupt.
    pub failed: Vec<(Repair, Error)>,
    /// Repairs not attempted in this call: those beyond the rate limit, and those whose
    /// target extent's generation in its store has advanced past the chosen source's
    /// reported generation for that extent since the reports were taken, so applying
    /// them could overwrite newer data with a stale copy. Re-plan from fresh reports
    /// to get them.
    pub deferred: usize,
}

/// Sans-IO repair driver: plans with [`plan_repairs`] (at most `limit` repairs, so the
/// planner's rate limit and safety rules apply unchanged), fetches each chosen source
/// extent through `fetch`, and installs it into the target's store in `stores` via
/// [`ExtentStore::install_repaired`], the same repair path as [`apply_repair`], so
/// repair never moves a target's write sequence or dirty set.
///
/// `fetch(source, extent)` is the caller's transport: it must return the source's
/// verified payload for that extent (for example `ExtentStore::read_extent` on the
/// source, locally or over the network), or an [`Error`] if it cannot. A fetch error or
/// a payload the target rejects (wrong length) is reported in
/// [`RepairOutcome::failed`] and leaves the target unchanged; the remaining repairs
/// still run. A planned repair whose target is absent from `stores` is reported
/// unrepairable for this call rather than dropped.
///
/// Staleness is re-checked at apply time, not only at plan time, with the same
/// per-extent comparison the planner used: if the target store's generation for the
/// corrupt extent has moved past the chosen source's reported generation for that
/// extent since the reports were taken, that repair is deferred instead of applied,
/// so a stale copy can never overwrite newer data. Writes to other extents advancing
/// the target's overall generation do not defer the repair.
pub fn drive_repairs<B: Backend, F>(
    reports: &[ReplicaReport],
    limit: usize,
    stores: &mut BTreeMap<NodeId, ExtentStore<B>>,
    mut fetch: F,
) -> RepairOutcome
where
    F: FnMut(NodeId, ExtentId) -> Result<Vec<u8>, Error>,
{
    let plan = plan_repairs(reports, limit);
    let reports_by_node: BTreeMap<NodeId, &ReplicaReport> =
        reports.iter().map(|r| (r.node, r)).collect();
    let mut outcome = RepairOutcome {
        unrepairable: plan.unrepairable,
        deferred: plan.deferred,
        ..RepairOutcome::default()
    };
    for repair in plan.repairs {
        let Some(target) = stores.get_mut(&repair.target) else {
            outcome.unrepairable.push((repair.target, repair.extent));
            continue;
        };
        // The planner already required the source's extent generation to be at least
        // the target report's; re-check against the target store as it is now, in
        // case that extent was rewritten since the report.
        if reports_by_node.get(&repair.source).is_some_and(|source| {
            target.extent_generation(repair.extent) > source.extent_generation(repair.extent)
        }) {
            outcome.deferred += 1;
            continue;
        }
        let installed = fetch(repair.source, repair.extent)
            .and_then(|payload| target.install_repaired(vec![(repair.extent, payload)]));
        match installed {
            Ok(()) => outcome.repaired.push(repair),
            Err(error) => outcome.failed.push((repair, error)),
        }
    }
    outcome
}

/// Executes one repair between two stores: reads the verified payload from `source` and
/// installs it into `target` via [`ExtentStore::install_repaired`], so repair moves
/// neither the target's write sequence nor its dirty set: the repaired extent keeps the
/// generation of the write that produced it and is not re-shipped to peers as if newly
/// written. If the source extent is itself corrupt the error is returned and the target
/// is left unchanged.
pub fn apply_repair<S: Backend, T: Backend>(
    source: &ExtentStore<S>,
    target: &mut ExtentStore<T>,
    extent: ExtentId,
) -> Result<(), Error> {
    let payload = source.read_extent(extent)?;
    target.install_repaired(vec![(extent, payload)])
}

/// Configuration for [`RepairScheduler`]. All times are caller-supplied logical
/// ticks in whatever unit the caller ticks in (seconds, controller loops, ...);
/// the scheduler never reads a clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairSchedulerConfig {
    /// Maximum repairs emitted per [`RepairScheduler::tick`]. Zero pauses
    /// emission (eligible repairs are counted as deferred, not dropped).
    pub rate_limit: usize,
    /// A report whose age at tick time exceeds this is dropped before planning
    /// and counted in [`RepairBatch::stale_reports_dropped`], so repairs are
    /// never planned from stale reports.
    pub max_report_age: u64,
    /// Backoff after the first failure of a (target, extent) repair; each
    /// further consecutive failure doubles it.
    pub base_backoff: u64,
    /// Cap on the per-(target, extent) backoff delay.
    pub max_backoff: u64,
}

/// The outcome a caller reports for an emitted repair, via
/// [`RepairScheduler::record_result`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairResult {
    /// The repair landed. The (target, extent) is not re-emitted from the
    /// reports already held; a fresh report from the target supersedes this
    /// (still corrupt there means plan it again, healthy means done).
    Succeeded,
    /// The repair was attempted and failed (fetch error, rejected payload).
    /// The (target, extent) backs off before it is emitted again.
    Failed,
    /// The caller found the repair impossible for now (for example the target
    /// store is unavailable). Backs off exactly like [`Self::Failed`].
    Unrepairable,
}

/// One tick's output from [`RepairScheduler::tick`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RepairBatch {
    /// Repairs to execute now, at most the configured rate limit, in
    /// [`plan_repairs`] order. The caller must report every one back through
    /// [`RepairScheduler::record_result`]; until it does, the repair counts as
    /// in flight and is not re-emitted.
    pub repairs: Vec<Repair>,
    /// Corrupt extents with no eligible source in the fresh reports (see
    /// [`RepairPlan::unrepairable`]), excluding any still backing off. Each
    /// surfaced entry enters backoff, so it is re-surfaced only after its
    /// backoff expires instead of on every tick.
    pub unrepairable: Vec<(NodeId, ExtentId)>,
    /// Eligible repairs beyond this tick's rate limit; the next tick emits
    /// them (they are not dropped).
    pub deferred: usize,
    /// (Target, extent) pairs suppressed this tick because their backoff has
    /// not expired yet, counting both would-be repairs and unrepairable
    /// extents.
    pub backing_off: usize,
    /// Reports dropped this tick for exceeding the configured maximum age.
    pub stale_reports_dropped: usize,
}

#[derive(Debug, Clone, Copy)]
struct Backoff {
    failures: u32,
    next_eligible: u64,
}

/// Sans-IO cross-replica repair scheduler: the caller feeds scrub reports in
/// with [`Self::ingest`] and a logical time, calls [`Self::tick`] for a
/// rate-limited batch of repairs, executes them through its own transport
/// (for example [`drive_repairs`] semantics), and reports each outcome back
/// with [`Self::record_result`]. No clock, no I/O: the same input sequence
/// always yields the same batches.
///
/// Safety is inherited from [`plan_repairs`]: planning runs over the latest
/// report per replica after dropping reports older than the configured age,
/// so a corrupt or stale-generation source is never chosen and a stale
/// report is never planned from. On top of that the scheduler adds cadence:
///
/// * at most `rate_limit` repairs per tick, excess deferred to later ticks;
/// * an emitted repair is in flight until its result is recorded, and a
///   succeeded repair is not re-emitted from the same reports, so the rate
///   limit spreads distinct repairs across ticks instead of repeating the
///   head of the plan;
/// * a failed or unrepairable (target, extent) backs off exponentially
///   (`base_backoff`, doubling per consecutive failure, capped at
///   `max_backoff`) before it is emitted or surfaced again;
/// * a fresh report from a replica clears the backoff of every extent it no
///   longer lists corrupt, so a healed extent is immediately eligible again
///   if it later rots.
///
/// Logical time is expected to be non-decreasing across calls; a backwards
/// step is treated as age zero rather than an error, keeping the scheduler
/// total and deterministic.
#[derive(Debug, Clone)]
pub struct RepairScheduler {
    config: RepairSchedulerConfig,
    /// Latest report per replica and the logical time it was ingested.
    reports: BTreeMap<NodeId, (ReplicaReport, u64)>,
    backoff: BTreeMap<(NodeId, ExtentId), Backoff>,
    /// Emitted repairs whose result has not been recorded yet.
    in_flight: BTreeSet<(NodeId, ExtentId)>,
    /// Succeeded (target, extent) pairs suppressed until a fresh report from
    /// the target arrives.
    done: BTreeSet<(NodeId, ExtentId)>,
}

impl RepairScheduler {
    pub fn new(config: RepairSchedulerConfig) -> Self {
        RepairScheduler {
            config,
            reports: BTreeMap::new(),
            backoff: BTreeMap::new(),
            in_flight: BTreeSet::new(),
            done: BTreeSet::new(),
        }
    }

    /// Records the latest scrub report from a replica at logical time `now`,
    /// replacing any earlier report from the same replica. Extents the report
    /// no longer lists corrupt are healthy again: their backoff (and any
    /// succeeded-suppression for this replica, which the fresh report
    /// supersedes either way) is cleared.
    pub fn ingest(&mut self, now: u64, report: ReplicaReport) {
        let node = report.node;
        self.backoff
            .retain(|&(target, extent), _| target != node || report.corrupt.contains(&extent));
        self.done.retain(|&(target, _)| target != node);
        self.reports.insert(node, (report, now));
    }

    /// Reports the outcome of an emitted repair at logical time `now`.
    /// Failure and unrepairable start (or extend) the (target, extent)
    /// backoff; success suppresses re-emission until a fresh report from the
    /// target. Recording a result for a repair that was never emitted is
    /// accepted the same way, so a caller that executed a plan itself can
    /// still feed outcomes in.
    pub fn record_result(&mut self, now: u64, repair: Repair, result: RepairResult) {
        let key = (repair.target, repair.extent);
        self.in_flight.remove(&key);
        match result {
            RepairResult::Succeeded => {
                self.backoff.remove(&key);
                self.done.insert(key);
            }
            RepairResult::Failed | RepairResult::Unrepairable => {
                self.done.remove(&key);
                self.start_backoff(now, key);
            }
        }
    }

    /// Drops stale reports, plans from the fresh ones with [`plan_repairs`]
    /// safety rules, and emits at most the configured rate limit of repairs
    /// that are neither in flight, already succeeded, nor backing off.
    pub fn tick(&mut self, now: u64) -> RepairBatch {
        let max_age = self.config.max_report_age;
        let before = self.reports.len();
        self.reports
            .retain(|_, (_, received)| now.saturating_sub(*received) <= max_age);
        let stale_reports_dropped = before - self.reports.len();
        // An in-flight repair whose target report just went stale can no
        // longer be re-planned from held state; release it so a fresh report
        // plans it again instead of it being suppressed forever.
        let held: BTreeSet<NodeId> = self.reports.keys().copied().collect();
        self.in_flight.retain(|&(target, _)| held.contains(&target));

        let reports: Vec<ReplicaReport> = self
            .reports
            .values()
            .map(|(report, _)| report.clone())
            .collect();
        let plan = plan_repairs(&reports, usize::MAX);

        let mut batch = RepairBatch {
            stale_reports_dropped,
            ..RepairBatch::default()
        };
        for repair in plan.repairs {
            let key = (repair.target, repair.extent);
            if self.in_flight.contains(&key) || self.done.contains(&key) {
                continue;
            }
            if self.is_backing_off(now, key) {
                batch.backing_off += 1;
                continue;
            }
            if batch.repairs.len() < self.config.rate_limit {
                self.in_flight.insert(key);
                batch.repairs.push(repair);
            } else {
                batch.deferred += 1;
            }
        }
        for key in plan.unrepairable {
            if self.is_backing_off(now, key) {
                batch.backing_off += 1;
                continue;
            }
            // Surface it once, then back off: re-surfacing every tick would
            // drown the caller, never re-surfacing would hide lost data.
            self.start_backoff(now, key);
            batch.unrepairable.push(key);
        }
        batch
    }

    /// Copies the scheduler's full state out as plain data, so the shell
    /// can persist it (see [`encode_repair_scheduler_snapshot`]) and seed
    /// the next scheduler with [`Self::restore`] after a restart.
    pub fn snapshot(&self) -> RepairSchedulerSnapshot {
        RepairSchedulerSnapshot {
            config: self.config,
            reports: self
                .reports
                .values()
                .map(|(report, received)| (report.clone(), *received))
                .collect(),
            backoff: self
                .backoff
                .iter()
                .map(|(&(target, extent), backoff)| SchedulerBackoffSnapshot {
                    target,
                    extent,
                    failures: backoff.failures,
                    next_eligible: backoff.next_eligible,
                })
                .collect(),
            in_flight: self.in_flight.iter().copied().collect(),
            done: self.done.iter().copied().collect(),
        }
    }

    /// Rebuilds a scheduler from a [`Self::snapshot`] taken before a
    /// restart: ingested reports, in-flight repairs, backoff, and
    /// succeeded-suppression all carry over, so the next [`Self::tick`]
    /// matches what the original scheduler would have emitted.
    /// Internally inconsistent state is rejected, never guessed at.
    pub fn restore(
        snapshot: RepairSchedulerSnapshot,
    ) -> Result<Self, RepairSchedulerSnapshotError> {
        snapshot.validate()?;
        Ok(RepairScheduler {
            config: snapshot.config,
            reports: snapshot
                .reports
                .into_iter()
                .map(|(report, received)| (report.node, (report, received)))
                .collect(),
            backoff: snapshot
                .backoff
                .into_iter()
                .map(|entry| {
                    (
                        (entry.target, entry.extent),
                        Backoff {
                            failures: entry.failures,
                            next_eligible: entry.next_eligible,
                        },
                    )
                })
                .collect(),
            in_flight: snapshot.in_flight.into_iter().collect(),
            done: snapshot.done.into_iter().collect(),
        })
    }

    fn is_backing_off(&self, now: u64, key: (NodeId, ExtentId)) -> bool {
        self.backoff
            .get(&key)
            .is_some_and(|backoff| now < backoff.next_eligible)
    }

    fn start_backoff(&mut self, now: u64, key: (NodeId, ExtentId)) {
        let failures = self.backoff.get(&key).map_or(1, |b| b.failures + 1);
        // base * 2^(failures-1), capped; checked shifts keep huge failure
        // counts from overflowing before the cap applies.
        let shift = failures - 1;
        let delay = 1u64
            .checked_shl(shift)
            .and_then(|factor| self.config.base_backoff.checked_mul(factor))
            .unwrap_or(u64::MAX)
            .min(self.config.max_backoff);
        self.backoff.insert(
            key,
            Backoff {
                failures,
                next_eligible: now.saturating_add(delay),
            },
        );
    }
}

/// One (target, extent) backoff entry in a [`RepairSchedulerSnapshot`]:
/// how many consecutive failures it has seen and the logical time it
/// becomes eligible again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerBackoffSnapshot {
    pub target: NodeId,
    pub extent: ExtentId,
    pub failures: u32,
    pub next_eligible: u64,
}

/// Plain-data snapshot of a [`RepairScheduler`]'s full state: its config,
/// the latest report per replica with the logical time each was ingested,
/// per-(target, extent) backoff, in-flight repairs, and succeeded pairs
/// still suppressed until a fresh report. [`RepairScheduler::snapshot`]
/// copies it out and [`RepairScheduler::restore`] accepts it back, so a
/// shell that persists it (via [`encode_repair_scheduler_snapshot`])
/// carries the scheduler across a restart instead of forgetting ingested
/// reports, re-issuing in-flight repairs, and losing attempt history.
///
/// Entries are in ascending key order (reports by node, backoff /
/// in-flight / done by (target, extent)), the order the scheduler's maps
/// iterate in; restore rejects any other order rather than guessing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepairSchedulerSnapshot {
    pub config: RepairSchedulerConfig,
    /// Latest report per replica and the logical time it was ingested.
    pub reports: Vec<(ReplicaReport, u64)>,
    pub backoff: Vec<SchedulerBackoffSnapshot>,
    /// Emitted repairs whose result has not been recorded yet, as
    /// (target, extent) pairs.
    pub in_flight: Vec<(NodeId, ExtentId)>,
    /// Succeeded (target, extent) pairs suppressed until a fresh report
    /// from the target arrives.
    pub done: Vec<(NodeId, ExtentId)>,
}

impl RepairSchedulerSnapshot {
    /// Internal consistency every scheduler state satisfies, checked on
    /// restore and decode so contradictory bytes are rejected instead of
    /// guessed at. Deliberately not checked, because live states violate
    /// them: backoff and done entries may name a target whose report has
    /// gone stale and been dropped, and an in-flight extent may no longer
    /// be corrupt in the target's latest report (a fresh report does not
    /// cancel an in-flight repair).
    fn validate(&self) -> Result<(), RepairSchedulerSnapshotError> {
        use RepairSchedulerSnapshotError::Inconsistent;
        if self.reports.len() > MAX_SCHEDULER_SNAPSHOT_REPORTS
            || self.backoff.len() > MAX_SCHEDULER_SNAPSHOT_ENTRIES
            || self.in_flight.len() > MAX_SCHEDULER_SNAPSHOT_ENTRIES
            || self.done.len() > MAX_SCHEDULER_SNAPSHOT_ENTRIES
            || self.reports.iter().any(|(report, _)| {
                report.extent_generations.len() > MAX_SCHEDULER_SNAPSHOT_EXTENTS_PER_REPORT
                    || report.corrupt.len() > MAX_SCHEDULER_SNAPSHOT_EXTENTS_PER_REPORT
            })
        {
            return Err(RepairSchedulerSnapshotError::CountTooLarge);
        }
        if self
            .reports
            .windows(2)
            .any(|pair| pair[0].0.node >= pair[1].0.node)
        {
            return Err(Inconsistent("reports not in ascending node order"));
        }
        if self
            .backoff
            .windows(2)
            .any(|pair| (pair[0].target, pair[0].extent) >= (pair[1].target, pair[1].extent))
        {
            return Err(Inconsistent("backoff not in ascending key order"));
        }
        if self.backoff.iter().any(|entry| entry.failures == 0) {
            return Err(Inconsistent("backoff entry with zero failures"));
        }
        for (name, entries) in [("in-flight", &self.in_flight), ("done", &self.done)] {
            if entries.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(Inconsistent(match name {
                    "in-flight" => "in-flight not in ascending key order",
                    _ => "done not in ascending key order",
                }));
            }
        }
        // An in-flight repair is pruned when its target's report goes
        // stale, so its target always has a held report; and a pair is
        // never both in flight and done (recording the result moves it).
        let held: BTreeSet<NodeId> = self.reports.iter().map(|(report, _)| report.node).collect();
        if self
            .in_flight
            .iter()
            .any(|(target, _)| !held.contains(target))
        {
            return Err(Inconsistent(
                "in-flight repair for a replica with no report",
            ));
        }
        if self
            .in_flight
            .iter()
            .any(|key| self.done.binary_search(key).is_ok())
        {
            return Err(Inconsistent("pair both in flight and done"));
        }
        Ok(())
    }
}

/// Why decoding or restoring a [`RepairSchedulerSnapshot`] failed. Every
/// variant is a rejection of the input, never a partially restored
/// scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairSchedulerSnapshotError {
    /// The first four bytes are not the scheduler snapshot magic.
    BadMagic,
    /// A snapshot of a version this codec does not speak.
    UnsupportedVersion(u8),
    /// The input ends before the snapshot is complete.
    Truncated,
    /// Bytes follow the end of the snapshot. The codec carries exactly
    /// one snapshot; framing is the caller's job.
    TrailingBytes,
    /// The trailing CRC does not match the snapshot bytes, so the state
    /// was corrupted in storage or transit.
    BadChecksum,
    /// A declared count exceeds its bound, or cannot fit in the bytes
    /// remaining. Rejected before any allocation sized by the count.
    CountTooLarge,
    /// The state contradicts itself (see
    /// [`RepairSchedulerSnapshot::validate`]); the message names how.
    Inconsistent(&'static str),
}

impl std::fmt::Display for RepairSchedulerSnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RepairSchedulerSnapshotError::BadMagic => {
                write!(f, "not a repair scheduler snapshot (bad magic)")
            }
            RepairSchedulerSnapshotError::UnsupportedVersion(v) => {
                write!(f, "unsupported repair scheduler snapshot version {v}")
            }
            RepairSchedulerSnapshotError::Truncated => {
                write!(f, "truncated repair scheduler snapshot")
            }
            RepairSchedulerSnapshotError::TrailingBytes => {
                write!(f, "trailing bytes after repair scheduler snapshot")
            }
            RepairSchedulerSnapshotError::BadChecksum => {
                write!(f, "repair scheduler snapshot checksum mismatch")
            }
            RepairSchedulerSnapshotError::CountTooLarge => {
                write!(f, "repair scheduler snapshot count too large")
            }
            RepairSchedulerSnapshotError::Inconsistent(why) => {
                write!(f, "inconsistent repair scheduler snapshot: {why}")
            }
        }
    }
}

impl std::error::Error for RepairSchedulerSnapshotError {}

/// Maximum replica reports in one scheduler snapshot. Far above any real
/// replica count; the bound exists so a corrupt count is rejected before
/// it sizes an allocation.
pub const MAX_SCHEDULER_SNAPSHOT_REPORTS: usize = 65_536;
/// Maximum per-report extent entries (generations or corrupt) in one
/// scheduler snapshot, bounded for the same reason.
pub const MAX_SCHEDULER_SNAPSHOT_EXTENTS_PER_REPORT: usize = 4_194_304;
/// Maximum backoff, in-flight, or done entries in one scheduler snapshot,
/// bounded for the same reason.
pub const MAX_SCHEDULER_SNAPSHOT_ENTRIES: usize = 1_048_576;

// Snapshot format, version 1, following the coordinator stats codec
// (`crate::coordinator`). All integers little-endian, fixed width; every
// count is a u32 checked against its bound and against the bytes
// remaining before it sizes an allocation:
//
//   magic "FXRS" (4) | version u8 = 1 |
//   config: rate_limit u64, max_report_age u64, base_backoff u64,
//     max_backoff u64 |
//   reports: count u32, each: node u64, generation u64, received u64,
//     extent_generations count u32 + (extent u64, generation u64)*,
//     corrupt count u32 + extent u64* |
//   backoff: count u32 + (target u64, extent u64, failures u32,
//     next_eligible u64)* |
//   in_flight: count u32 + (target u64, extent u64)* |
//   done: count u32 + (target u64, extent u64)* |
//   crc32 u32 over every preceding byte
//
// The CRC trailer makes a corrupted field a typed rejection instead of
// a silently wrong restored scheduler, exactly as in the stats codec.
const SCHEDULER_MAGIC: &[u8; 4] = b"FXRS";
const SCHEDULER_VERSION: u8 = 1;

/// Encodes one scheduler snapshot for the shell to persist. Decode with
/// [`decode_repair_scheduler_snapshot`] and restore with
/// [`RepairScheduler::restore`].
pub fn encode_repair_scheduler_snapshot(snapshot: &RepairSchedulerSnapshot) -> Vec<u8> {
    fn count(v: &mut Vec<u8>, n: usize) {
        // A snapshot built from a live scheduler holds its state in
        // memory already, so no count approaches u32::MAX entries.
        v.extend_from_slice(&u32::try_from(n).expect("count fits u32").to_le_bytes());
    }
    let mut v = Vec::new();
    v.extend_from_slice(SCHEDULER_MAGIC);
    v.push(SCHEDULER_VERSION);
    for n in [
        snapshot.config.rate_limit as u64,
        snapshot.config.max_report_age,
        snapshot.config.base_backoff,
        snapshot.config.max_backoff,
    ] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    count(&mut v, snapshot.reports.len());
    for (report, received) in &snapshot.reports {
        v.extend_from_slice(&report.node.0.to_le_bytes());
        v.extend_from_slice(&report.generation.to_le_bytes());
        v.extend_from_slice(&received.to_le_bytes());
        count(&mut v, report.extent_generations.len());
        for (extent, generation) in &report.extent_generations {
            v.extend_from_slice(&extent.0.to_le_bytes());
            v.extend_from_slice(&generation.to_le_bytes());
        }
        count(&mut v, report.corrupt.len());
        for extent in &report.corrupt {
            v.extend_from_slice(&extent.0.to_le_bytes());
        }
    }
    count(&mut v, snapshot.backoff.len());
    for entry in &snapshot.backoff {
        v.extend_from_slice(&entry.target.0.to_le_bytes());
        v.extend_from_slice(&entry.extent.0.to_le_bytes());
        v.extend_from_slice(&entry.failures.to_le_bytes());
        v.extend_from_slice(&entry.next_eligible.to_le_bytes());
    }
    for entries in [&snapshot.in_flight, &snapshot.done] {
        count(&mut v, entries.len());
        for (target, extent) in entries {
            v.extend_from_slice(&target.0.to_le_bytes());
            v.extend_from_slice(&extent.0.to_le_bytes());
        }
    }
    let crc = crc32(&v);
    v.extend_from_slice(&crc.to_le_bytes());
    v
}

/// Bounds-checked cursor over snapshot bytes. Every read is checked
/// against the bytes remaining, and every count against its bound and
/// the minimum entry size, before any allocation it could size.
struct SnapshotReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl SnapshotReader<'_> {
    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&[u8], RepairSchedulerSnapshotError> {
        if self.remaining() < n {
            return Err(RepairSchedulerSnapshotError::Truncated);
        }
        let taken = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(taken)
    }

    fn u32(&mut self) -> Result<u32, RepairSchedulerSnapshotError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64, RepairSchedulerSnapshotError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    /// Reads a count and rejects it, before allocation, when it exceeds
    /// `max` or when `count` minimum-size entries cannot fit in the
    /// bytes remaining.
    fn count(
        &mut self,
        max: usize,
        min_entry_bytes: usize,
    ) -> Result<usize, RepairSchedulerSnapshotError> {
        let count = self.u32()? as usize;
        let fits = count
            .checked_mul(min_entry_bytes)
            .is_some_and(|needed| needed <= self.remaining());
        if count > max || !fits {
            return Err(RepairSchedulerSnapshotError::CountTooLarge);
        }
        Ok(count)
    }
}

/// Decodes one scheduler snapshot. Bad magic, an unsupported version,
/// truncation, trailing bytes, a checksum mismatch, an oversized count,
/// and internally inconsistent state are all typed errors; no input
/// panics or drives an allocation beyond its own size.
pub fn decode_repair_scheduler_snapshot(
    bytes: &[u8],
) -> Result<RepairSchedulerSnapshot, RepairSchedulerSnapshotError> {
    use RepairSchedulerSnapshotError as Error;
    // Name a wrong magic/version when enough header is present, so a
    // foreign buffer is not misreported as a short snapshot.
    if bytes.len() >= 4 && &bytes[..4] != SCHEDULER_MAGIC {
        return Err(Error::BadMagic);
    }
    if bytes.len() >= 5 && bytes[4] != SCHEDULER_VERSION {
        return Err(Error::UnsupportedVersion(bytes[4]));
    }
    if bytes.len() < 5 {
        return Err(Error::Truncated);
    }
    let mut reader = SnapshotReader { bytes, pos: 5 };
    let rate_limit = usize::try_from(reader.u64()?)
        .map_err(|_| Error::Inconsistent("rate limit does not fit usize"))?;
    let config = RepairSchedulerConfig {
        rate_limit,
        max_report_age: reader.u64()?,
        base_backoff: reader.u64()?,
        max_backoff: reader.u64()?,
    };
    // Minimum report entry: node, generation, received, two counts.
    let report_count = reader.count(MAX_SCHEDULER_SNAPSHOT_REPORTS, 8 + 8 + 8 + 4 + 4)?;
    let mut reports = Vec::with_capacity(report_count);
    for _ in 0..report_count {
        let node = NodeId(reader.u64()?);
        let generation = reader.u64()?;
        let received = reader.u64()?;
        let generation_count = reader.count(MAX_SCHEDULER_SNAPSHOT_EXTENTS_PER_REPORT, 8 + 8)?;
        let mut extent_generations = BTreeMap::new();
        let mut previous = None;
        for _ in 0..generation_count {
            let extent = ExtentId(reader.u64()?);
            let extent_generation = reader.u64()?;
            if previous.is_some_and(|p| p >= extent) {
                return Err(Error::Inconsistent(
                    "extent generations not in ascending order",
                ));
            }
            previous = Some(extent);
            extent_generations.insert(extent, extent_generation);
        }
        let corrupt_count = reader.count(MAX_SCHEDULER_SNAPSHOT_EXTENTS_PER_REPORT, 8)?;
        let mut corrupt = BTreeSet::new();
        let mut previous = None;
        for _ in 0..corrupt_count {
            let extent = ExtentId(reader.u64()?);
            if previous.is_some_and(|p| p >= extent) {
                return Err(Error::Inconsistent(
                    "corrupt extents not in ascending order",
                ));
            }
            previous = Some(extent);
            corrupt.insert(extent);
        }
        reports.push((
            ReplicaReport {
                node,
                generation,
                extent_generations,
                corrupt,
            },
            received,
        ));
    }
    let backoff_count = reader.count(MAX_SCHEDULER_SNAPSHOT_ENTRIES, 8 + 8 + 4 + 8)?;
    let mut backoff = Vec::with_capacity(backoff_count);
    for _ in 0..backoff_count {
        backoff.push(SchedulerBackoffSnapshot {
            target: NodeId(reader.u64()?),
            extent: ExtentId(reader.u64()?),
            failures: reader.u32()?,
            next_eligible: reader.u64()?,
        });
    }
    let mut key_sets = Vec::new();
    for _ in 0..2 {
        let entry_count = reader.count(MAX_SCHEDULER_SNAPSHOT_ENTRIES, 8 + 8)?;
        let mut entries = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            entries.push((NodeId(reader.u64()?), ExtentId(reader.u64()?)));
        }
        key_sets.push(entries);
    }
    let done = key_sets.pop().expect("two key sets");
    let in_flight = key_sets.pop().expect("two key sets");
    // Exactly the CRC trailer may remain.
    if reader.remaining() < 4 {
        return Err(Error::Truncated);
    }
    if reader.remaining() > 4 {
        return Err(Error::TrailingBytes);
    }
    let stored = reader.u32()?;
    if crc32(&bytes[..bytes.len() - 4]) != stored {
        return Err(Error::BadChecksum);
    }
    let snapshot = RepairSchedulerSnapshot {
        config,
        reports,
        backoff,
        in_flight,
        done,
    };
    snapshot.validate()?;
    Ok(snapshot)
}

/// Plain-data locality signal for one replica, for scheduler scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalityHint {
    pub node: NodeId,
    /// Writes the replica is behind the newest report (0 = current).
    pub lag: u64,
    /// False when scrubbing found any corrupt extent on this replica.
    pub healthy: bool,
}

impl LocalityHint {
    /// Deterministic score in `0..=100`: a healthy, current replica scores 100, each
    /// write of lag costs one point down to a floor of 1, and a corrupt replica scores 0
    /// so it is never preferred over any healthy one.
    pub fn score(&self) -> u32 {
        if !self.healthy {
            return 0;
        }
        100u32.saturating_sub(self.lag.min(99) as u32)
    }
}

/// Builds locality hints from replica reports, best first (score descending, then lowest
/// node id), so a scheduler can take the head of the list or fold scores into its own.
pub fn locality_hints(reports: &[ReplicaReport]) -> Vec<LocalityHint> {
    let newest = reports.iter().map(|r| r.generation).max().unwrap_or(0);
    let mut hints: Vec<LocalityHint> = reports
        .iter()
        .map(|r| LocalityHint {
            node: r.node,
            lag: newest - r.generation,
            healthy: r.is_healthy(),
        })
        .collect();
    hints.sort_by(|a, b| b.score().cmp(&a.score()).then(a.node.cmp(&b.node)));
    hints
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extent::MemBackend;

    fn store_with(extents: u64) -> ExtentStore<MemBackend> {
        let mut s = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
        for i in 0..extents {
            s.write(i * 8, &[(i as u8).wrapping_add(1); 8]).unwrap();
        }
        s
    }

    /// Synthetic report: overall `generation`, `corrupt` extents, and per-extent
    /// generations as `(extent, generation)` pairs (absent extents are generation 0).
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
            corrupt: corrupt.iter().map(|&i| ExtentId(i)).collect(),
        }
    }

    #[test]
    fn scan_batch_finds_bit_rot_and_resumes_by_cursor() {
        let mut s = store_with(5);
        s.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        s.backend_mut().blob_mut(ExtentId(4)).unwrap()[7] ^= 0xFF;
        // Batches of 2 cover every extent exactly once, in order.
        let (c1, cur) = scan_batch(&s, None, 2);
        assert_eq!((c1, cur), (vec![ExtentId(1)], Some(ExtentId(1))));
        let (c2, cur) = scan_batch(&s, cur, 2);
        assert_eq!((c2, cur), (vec![], Some(ExtentId(3))));
        let (c3, cur) = scan_batch(&s, cur, 2);
        assert_eq!((c3, cur), (vec![ExtentId(4)], Some(ExtentId(4))));
        let (all, _) = scan_batch(&s, None, 100);
        assert_eq!(all, vec![ExtentId(1), ExtentId(4)]);
        // Healthy store and zero limit.
        let h = store_with(3);
        assert_eq!(scan_batch(&h, None, 100).0, vec![]);
        assert_eq!(
            scan_batch(&s, Some(ExtentId(2)), 0),
            (vec![], Some(ExtentId(2)))
        );
    }

    #[test]
    fn bit_rot_is_detected_and_repaired_from_a_healthy_replica() {
        let source = store_with(3);
        let mut target = store_with(3);
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[3] ^= 0xFF;
        assert_eq!(target.read(8, 8), Err(Error::Corrupt(ExtentId(1))));

        let (corrupt, _) = scan_batch(&target, None, 100);
        let reports = vec![
            scrub_report(NodeId(1), &source, BTreeSet::new()),
            scrub_report(NodeId(2), &target, corrupt.into_iter().collect()),
        ];
        let plan = plan_repairs(&reports, 10);
        assert_eq!(
            plan.repairs,
            vec![Repair {
                target: NodeId(2),
                source: NodeId(1),
                extent: ExtentId(1)
            }]
        );
        assert!(plan.unrepairable.is_empty() && plan.deferred == 0);

        let gen = target.generation();
        apply_repair(&source, &mut target, ExtentId(1)).unwrap();
        assert_eq!(target.read(8, 8).unwrap(), vec![2; 8]);
        assert_eq!(
            target.generation(),
            gen,
            "repair must not move the sequence"
        );
        assert_eq!(scan_batch(&target, None, 100).0, vec![]);
    }

    #[test]
    fn repair_from_a_corrupt_source_fails_and_changes_nothing() {
        let mut source = store_with(2);
        let mut target = store_with(2);
        source.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 1;
        target.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 2;
        assert_eq!(
            apply_repair(&source, &mut target, ExtentId(0)),
            Err(Error::Corrupt(ExtentId(0)))
        );
        assert_eq!(target.read(0, 8), Err(Error::Corrupt(ExtentId(0))));
    }

    #[test]
    fn repair_does_not_mark_the_repaired_extent_dirty() {
        // Extents 0, 1, 2 were written at generations 1, 2, 3; then extent 2 is
        // genuinely rewritten at generation 4 and extent 1 rots. Repairing extent 1
        // must not make it look written at generation 4: dirty_since(3) lists the
        // genuinely written extent 2 only, so the repaired extent is not re-shipped
        // to peers as if it were a write.
        let source = store_with(3);
        let mut target = store_with(3);
        target.write(16, &[9; 8]).unwrap(); // generation 4, extent 2
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[3] ^= 0xFF;
        assert_eq!(target.dirty_since(3), vec![ExtentId(2)]);

        apply_repair(&source, &mut target, ExtentId(1)).unwrap();
        assert_eq!(
            target.dirty_since(3),
            vec![ExtentId(2)],
            "a repaired extent must not appear dirty; a written one still does"
        );
        // Byte-identical to the source, scrub-clean, and neither the store
        // generation/size nor the extent's own generation moved.
        assert_eq!(target.read(8, 8).unwrap(), source.read(8, 8).unwrap());
        assert_eq!(scan_batch(&target, None, 100).0, vec![]);
        assert_eq!(target.generation(), 4);
        assert_eq!(target.size(), 24);
        assert_eq!(target.extent_generation(ExtentId(1)), 2);

        // The batch driver takes the same repair path: repairing extent 0 (written
        // at generation 1) does not add it to dirty_since(3) either.
        target.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
        let reports = vec![
            scrub_report(NodeId(1), &source, BTreeSet::new()),
            scrub_report(NodeId(2), &target, BTreeSet::from([ExtentId(0)])),
        ];
        let fetched = payloads(&source, &[0]);
        let mut stores = BTreeMap::from([(NodeId(2), target)]);
        let outcome = drive_repairs(&reports, 10, &mut stores, |_, extent| {
            fetched.get(&extent).cloned().ok_or(Error::Corrupt(extent))
        });
        assert_eq!(outcome.repaired.len(), 1);
        let target = &stores[&NodeId(2)];
        assert_eq!(target.dirty_since(3), vec![ExtentId(2)]);
        assert_eq!(target.read(0, 8).unwrap(), vec![1; 8]);
        assert_eq!(target.extent_generation(ExtentId(0)), 1);

        // The repair appended no metadata delta, so a reopen sees the same dirty
        // set and the repaired bytes.
        let reopened = ExtentStore::with_extent_size(target.backend().clone(), 8).unwrap();
        assert_eq!(reopened.dirty_since(3), vec![ExtentId(2)]);
        assert_eq!(reopened.generation(), 4);
        assert_eq!(reopened.read(0, 24).unwrap(), target.read(0, 24).unwrap());
    }

    #[test]
    fn failed_repair_leaves_payload_and_dirty_set_unchanged() {
        // Corrupt source: apply_repair errors before touching the target.
        let mut source = store_with(3);
        let mut target = store_with(3);
        target.write(16, &[9; 8]).unwrap(); // generation 4, extent 2
        source.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 1;
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 2;
        let dirty_before = target.dirty_since(0);
        assert_eq!(
            apply_repair(&source, &mut target, ExtentId(1)),
            Err(Error::Corrupt(ExtentId(1)))
        );
        assert_eq!(target.read(8, 8), Err(Error::Corrupt(ExtentId(1))));
        assert_eq!(target.dirty_since(0), dirty_before);
        assert_eq!(target.generation(), 4);

        // Wrong-length payload from the transport: the driver reports the repair
        // failed and the target's payload and dirty set are unchanged.
        let reports = vec![
            report(1, 4, &[], &[(0, 1), (1, 2), (2, 4)]),
            report(2, 4, &[1], &[(0, 1), (1, 2), (2, 4)]),
        ];
        let mut stores = BTreeMap::from([(NodeId(2), target)]);
        let outcome = drive_repairs(&reports, 10, &mut stores, |_, _| Ok(vec![0; 3]));
        assert_eq!(outcome.failed.len(), 1);
        assert_eq!(outcome.failed[0].1, Error::Corrupt(ExtentId(1)));
        let target = &stores[&NodeId(2)];
        assert_eq!(target.read(8, 8), Err(Error::Corrupt(ExtentId(1))));
        assert_eq!(target.dirty_since(0), dirty_before);
        assert_eq!(target.generation(), 4);
    }

    #[test]
    fn planner_never_uses_a_stale_or_corrupt_source() {
        // Node 2 is corrupt on extent 0, last written at generation 10; node 1 is
        // healthy but its extent 0 is stale (generation 9), node 3 is current on
        // extent 0 but also corrupt on it.
        let reports = vec![
            report(1, 9, &[], &[(0, 9)]),
            report(2, 10, &[0], &[(0, 10)]),
            report(3, 10, &[0], &[(0, 10)]),
        ];
        let plan = plan_repairs(&reports, 10);
        assert!(
            plan.repairs.is_empty(),
            "stale/corrupt sources must not be used"
        );
        assert_eq!(
            plan.unrepairable,
            vec![(NodeId(2), ExtentId(0)), (NodeId(3), ExtentId(0))]
        );
        // Once node 1 catches up on extent 0 it becomes the source for both.
        let reports = vec![
            report(1, 10, &[], &[(0, 10)]),
            report(2, 10, &[0], &[(0, 10)]),
            report(3, 10, &[0], &[(0, 10)]),
        ];
        let plan = plan_repairs(&reports, 10);
        assert_eq!(plan.repairs.len(), 2);
        assert!(plan.repairs.iter().all(|r| r.source == NodeId(1)));
    }

    #[test]
    fn planner_is_deterministic_and_rate_limited() {
        // Report order must not change the plan; newest source wins, ties by node id.
        let a = vec![
            report(3, 7, &[1, 0], &[(0, 7), (1, 6)]),
            report(1, 7, &[], &[(0, 7), (1, 7)]),
            report(2, 8, &[], &[(0, 8), (1, 8)]),
        ];
        let b = vec![
            report(2, 8, &[], &[(0, 8), (1, 8)]),
            report(3, 7, &[0, 1], &[(0, 7), (1, 6)]),
            report(1, 7, &[], &[(0, 7), (1, 7)]),
        ];
        assert_eq!(plan_repairs(&a, 10), plan_repairs(&b, 10));
        let plan = plan_repairs(&a, 10);
        assert!(plan.repairs.iter().all(|r| r.source == NodeId(2)));
        assert_eq!(
            plan.repairs.iter().map(|r| r.extent).collect::<Vec<_>>(),
            vec![ExtentId(0), ExtentId(1)]
        );
        // Rate limit defers the rest instead of dropping them.
        let limited = plan_repairs(&a, 1);
        assert_eq!(limited.repairs.len(), 1);
        assert_eq!(limited.deferred, 1);
        assert!(limited.unrepairable.is_empty());
    }

    #[test]
    fn planner_compares_per_extent_generations_not_overall() {
        // Behind overall but current for the corrupt extent: node 2 (overall 10) is
        // corrupt on extent 0, last written at generation 4; node 1 lags overall (6)
        // because it missed later writes to other extents, but its extent 0 is at
        // generation 4, so it can repair node 2. Node 3 is ahead of node 1 overall
        // (9) yet behind on extent 0 (3), so it must not be chosen. Comparing overall
        // generations (the old implementation) would defer this as unrepairable.
        let reports = vec![
            report(1, 6, &[], &[(0, 4)]),
            report(2, 10, &[0], &[(0, 4)]),
            report(3, 9, &[], &[(0, 3)]),
        ];
        let plan = plan_repairs(&reports, 10);
        assert_eq!(
            plan.repairs,
            vec![Repair {
                target: NodeId(2),
                source: NodeId(1),
                extent: ExtentId(0)
            }]
        );
        assert!(plan.unrepairable.is_empty() && plan.deferred == 0);

        // Ahead overall but behind on the extent: node 1 (overall 10) never received
        // the generation-5 write to extent 0 that node 2 (overall 5, corrupt on
        // extent 0) holds, so its copy is stale for this extent and must never be
        // used, even though it is the only healthy copy. Comparing overall
        // generations would wrongly repair from it.
        let reports = vec![report(1, 10, &[], &[(0, 3)]), report(2, 5, &[0], &[(0, 5)])];
        let plan = plan_repairs(&reports, 10);
        assert!(
            plan.repairs.is_empty(),
            "a source stale on the extent must not be used: {plan:?}"
        );
        assert_eq!(plan.unrepairable, vec![(NodeId(2), ExtentId(0))]);
        assert_eq!(plan.deferred, 0);

        // A never-written extent is generation 0: a healthy replica that never wrote
        // extent 0 cannot repair a target whose extent 0 was written, however far
        // ahead overall it is.
        let reports = vec![report(1, 10, &[], &[]), report(2, 5, &[0], &[(0, 5)])];
        let plan = plan_repairs(&reports, 10);
        assert!(plan.repairs.is_empty());
        assert_eq!(plan.unrepairable, vec![(NodeId(2), ExtentId(0))]);

        // Tie-breaking is by extent generation, then lowest node id, not by overall
        // generation: nodes 1 and 2 both hold extents 0 and 1 at generation 5, node 2
        // is far ahead overall, but node 1 (lowest id) wins both repairs. The rate
        // limit still defers the excess instead of dropping it.
        let reports = vec![
            report(1, 6, &[], &[(0, 5), (1, 5)]),
            report(2, 20, &[], &[(0, 5), (1, 5)]),
            report(9, 10, &[0, 1], &[(0, 4), (1, 4)]),
        ];
        let plan = plan_repairs(&reports, 10);
        assert_eq!(plan.repairs.len(), 2);
        assert!(plan.repairs.iter().all(|r| r.source == NodeId(1)));
        assert!(plan.unrepairable.is_empty() && plan.deferred == 0);
        let limited = plan_repairs(&reports, 1);
        assert_eq!(limited.repairs.len(), 1);
        assert_eq!(limited.deferred, 1);
        assert!(limited.unrepairable.is_empty());
    }

    #[test]
    fn verify_join_accepts_empty_and_prefix_replicas() {
        // Reference history: extent 0 at generation 1, extent 1 at generation 2.
        let mut reference = store_with(2);
        let reference_report = join_report(NodeId(1), &reference);
        assert_eq!(reference_report.generation, 2);
        assert_eq!(reference_report.extents.len(), 2);
        assert!(reference_report
            .extents
            .iter()
            .all(|(_, crc)| crc.is_some()));

        // Empty candidate: everything the reference changed is exempt (dirty since 0).
        let empty = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
        let empty_report = join_report(NodeId(2), &empty);
        assert_eq!(
            verify_join(&empty_report, &reference_report, &reference.dirty_since(0)),
            Ok(())
        );

        // Prefix candidate at generation 1: extent 1 is exempt, extent 0 must match.
        let mut prefix = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
        prefix.write(0, &[1; 8]).unwrap();
        let prefix_report = join_report(NodeId(3), &prefix);
        assert_eq!(
            verify_join(&prefix_report, &reference_report, &reference.dirty_since(1)),
            Ok(())
        );
        // Without the dirty exemption the same pair is (correctly) not a prefix proof:
        // extent 1 differs and nothing would replace it wholesale.
        assert_eq!(
            verify_join(&prefix_report, &reference_report, &[]),
            Err(Error::Diverged)
        );
        // A later partial overwrite of a prefix extent is exempt only via dirty_since.
        reference.write(4, &[0xEE; 4]).unwrap(); // generation 3, extent 0
        let reference_report = join_report(NodeId(1), &reference);
        assert_eq!(
            verify_join(&prefix_report, &reference_report, &reference.dirty_since(1)),
            Ok(())
        );
    }

    #[test]
    fn verify_join_rejects_divergent_replicas() {
        let reference = store_with(2); // generation 2, size 16
        let reference_report = join_report(NodeId(1), &reference);
        let dirty = reference.dirty_since(2);
        assert!(dirty.is_empty());

        // Same generation and size, different bytes: CRC mismatch.
        let mut divergent = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
        divergent.write(0, &[9; 8]).unwrap();
        divergent.write(8, &[2; 8]).unwrap();
        assert_eq!(
            verify_join(
                &join_report(NodeId(2), &divergent),
                &reference_report,
                &dirty
            ),
            Err(Error::Diverged)
        );

        // An extra write the chain never saw, on an extent the chain never touched.
        let mut extra = store_with(2);
        extra.write(16, &[7; 8]).unwrap(); // generation 3, ahead of the reference
        assert_eq!(
            verify_join(&join_report(NodeId(3), &extra), &reference_report, &dirty),
            Err(Error::Diverged)
        );

        // Ahead in size at equal generation (a divergent write extended the volume).
        let mut extended = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
        extended.write(0, &[1; 8]).unwrap();
        extended.write(16, &[0; 8]).unwrap();
        assert_eq!(
            verify_join(
                &join_report(NodeId(4), &extended),
                &reference_report,
                &dirty
            ),
            Err(Error::Diverged)
        );

        // Corrupt candidate extent that no snapshot would replace: unverifiable.
        let mut corrupt = store_with(2);
        corrupt.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
        let corrupt_report = join_report(NodeId(5), &corrupt);
        assert_eq!(corrupt_report.extents[0], (ExtentId(0), None));
        assert_eq!(
            verify_join(&corrupt_report, &reference_report, &dirty),
            Err(Error::Diverged)
        );
        // The same corrupt extent is fine when it is dirty since the candidate's
        // generation on the reference, because the snapshot replaces it wholesale.
        let mut newer = store_with(2);
        newer.write(0, &[5; 8]).unwrap(); // generation 3, extent 0 dirty since 2
        assert_eq!(
            verify_join(
                &corrupt_report,
                &join_report(NodeId(1), &newer),
                &newer.dirty_since(2)
            ),
            Ok(())
        );

        // Corrupt reference extent: the reference cannot vouch, which is its fault.
        let mut bad_reference = store_with(2);
        bad_reference.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        assert_eq!(
            verify_join(
                &join_report(NodeId(6), &store_with(2)),
                &join_report(NodeId(1), &bad_reference),
                &dirty
            ),
            Err(Error::Corrupt(ExtentId(1)))
        );

        // Different extent size: CRCs are not comparable.
        let mut other_size = ExtentStore::with_extent_size(MemBackend::new(), 16).unwrap();
        other_size.write(0, &[1; 16]).unwrap();
        assert_eq!(
            verify_join(
                &join_report(NodeId(7), &other_size),
                &reference_report,
                &dirty
            ),
            Err(Error::Diverged)
        );
    }

    /// Payloads a fetch closure can serve, extracted from a healthy source store
    /// before it is moved into the driver's store map.
    fn payloads(store: &ExtentStore<MemBackend>, ids: &[u64]) -> BTreeMap<ExtentId, Vec<u8>> {
        ids.iter()
            .map(|&i| (ExtentId(i), store.read_extent(ExtentId(i)).unwrap()))
            .collect()
    }

    #[test]
    fn driver_repairs_a_corrupt_extent_byte_identically_from_a_healthy_replica() {
        let source = store_with(3);
        let expect = source.read(0, 24).unwrap();
        let fetched = payloads(&source, &[0, 1, 2]);
        let mut target = store_with(3);
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[3] ^= 0xFF;
        let generation = target.generation();
        let reports = vec![
            scrub_report(NodeId(1), &source, BTreeSet::new()),
            scrub_report(NodeId(2), &target, BTreeSet::from([ExtentId(1)])),
        ];
        let mut stores = BTreeMap::from([(NodeId(1), source), (NodeId(2), target)]);
        let mut calls = Vec::new();
        let outcome = drive_repairs(&reports, 10, &mut stores, |node, extent| {
            calls.push((node, extent));
            fetched.get(&extent).cloned().ok_or(Error::Corrupt(extent))
        });
        assert_eq!(
            outcome.repaired,
            vec![Repair {
                target: NodeId(2),
                source: NodeId(1),
                extent: ExtentId(1)
            }]
        );
        assert_eq!(calls, vec![(NodeId(1), ExtentId(1))]);
        assert!(outcome.unrepairable.is_empty());
        assert!(outcome.failed.is_empty() && outcome.deferred == 0);
        let target = &stores[&NodeId(2)];
        // Byte-identical to the healthy replica, sequence unmoved, scrub now clean.
        // This fails if repair is stubbed out: the extent would still be corrupt.
        assert_eq!(target.read(0, 24).unwrap(), expect);
        assert_eq!(target.generation(), generation);
        assert_eq!(scan_batch(target, None, 100).0, vec![]);
    }

    #[test]
    fn driver_defers_a_stale_source_and_reports_the_extent_unrepairable() {
        // The only healthy copy is behind on the corrupt extent itself: the source's
        // extent 0 is at generation 1, the target rewrote extent 0 at generation 3
        // before it rotted. Using the stale copy could overwrite newer data, so
        // nothing is fetched or applied.
        let source = store_with(2);
        let mut target = store_with(2);
        target.write(0, &[9; 8]).unwrap(); // generation 3, extent 0
        target.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
        let reports = vec![
            scrub_report(NodeId(1), &source, BTreeSet::new()),
            scrub_report(NodeId(2), &target, BTreeSet::from([ExtentId(0)])),
        ];
        let mut stores = BTreeMap::from([(NodeId(2), target)]);
        let outcome = drive_repairs(&reports, 10, &mut stores, |_, _| {
            panic!("a stale source must never be fetched")
        });
        assert!(outcome.repaired.is_empty() && outcome.failed.is_empty());
        assert_eq!(outcome.unrepairable, vec![(NodeId(2), ExtentId(0))]);
        assert_eq!(
            stores[&NodeId(2)].read(0, 8),
            Err(Error::Corrupt(ExtentId(0)))
        );

        // Apply-time guard is per extent too: the reports were current, then the
        // target wrote a different extent, advancing its overall generation past the
        // source's. The corrupt extent itself is unchanged, so the repair still
        // proceeds; the old overall-generation guard would have deferred it.
        let source = store_with(3);
        let fetched = payloads(&source, &[0, 1, 2]);
        let mut target = store_with(3);
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        let reports = vec![
            scrub_report(NodeId(1), &source, BTreeSet::new()),
            scrub_report(NodeId(2), &target, BTreeSet::from([ExtentId(1)])),
        ];
        target.write(16, &[9; 8]).unwrap(); // generation 4, extent 2 only
        let mut stores = BTreeMap::from([(NodeId(2), target)]);
        let outcome = drive_repairs(&reports, 10, &mut stores, |_, extent| {
            fetched.get(&extent).cloned().ok_or(Error::Corrupt(extent))
        });
        assert_eq!(
            outcome.repaired,
            vec![Repair {
                target: NodeId(2),
                source: NodeId(1),
                extent: ExtentId(1)
            }]
        );
        assert_eq!(outcome.deferred, 0);
        assert_eq!(stores[&NodeId(2)].read(8, 8).unwrap(), vec![2; 8]);

        // But if the corrupt extent itself advanced past the source's reported
        // extent generation since the reports (a newer copy was installed, then
        // rotted again), the planned repair is deferred and never fetched.
        let source = store_with(3);
        let mut target = store_with(3);
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        let reports = vec![
            scrub_report(NodeId(1), &source, BTreeSet::new()),
            scrub_report(NodeId(2), &target, BTreeSet::from([ExtentId(1)])),
        ];
        target
            .install(4, 24, vec![(ExtentId(1), vec![7; 8])])
            .unwrap(); // extent 1 now at generation 4
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        let mut stores = BTreeMap::from([(NodeId(2), target)]);
        let outcome = drive_repairs(&reports, 10, &mut stores, |_, _| {
            panic!("a source the target extent has outrun must never be fetched")
        });
        assert!(outcome.repaired.is_empty() && outcome.unrepairable.is_empty());
        assert_eq!(outcome.deferred, 1);
        assert_eq!(
            stores[&NodeId(2)].read(8, 8),
            Err(Error::Corrupt(ExtentId(1)))
        );
    }

    #[test]
    fn driver_never_fetches_from_a_corrupt_replica() {
        // Nodes 1 and 2 are both corrupt on extent 0, node 3 is healthy and current:
        // only node 3 may be fetched from, for both targets.
        let source = store_with(2);
        let fetched = payloads(&source, &[0, 1]);
        let mut stores = BTreeMap::new();
        for id in [1, 2] {
            let mut s = store_with(2);
            s.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
            stores.insert(NodeId(id), s);
        }
        stores.insert(NodeId(3), source);
        let reports = vec![
            report(1, 2, &[0], &[(0, 1), (1, 2)]),
            report(2, 2, &[0], &[(0, 1), (1, 2)]),
            report(3, 2, &[], &[(0, 1), (1, 2)]),
        ];
        let mut calls = Vec::new();
        let outcome = drive_repairs(&reports, 10, &mut stores, |node, extent| {
            calls.push(node);
            fetched.get(&extent).cloned().ok_or(Error::Corrupt(extent))
        });
        assert_eq!(outcome.repaired.len(), 2);
        assert!(outcome.repaired.iter().all(|r| r.source == NodeId(3)));
        assert_eq!(calls, vec![NodeId(3), NodeId(3)]);
        for id in [1, 2] {
            assert_eq!(stores[&NodeId(id)].read(0, 8).unwrap(), vec![1; 8]);
        }

        // With no healthy copy at all, nothing is fetched and both extents are
        // reported unrepairable instead of being silently dropped.
        let reports = vec![
            report(1, 2, &[0], &[(0, 1), (1, 2)]),
            report(2, 2, &[0], &[(0, 1), (1, 2)]),
        ];
        let outcome = drive_repairs(&reports, 10, &mut stores, |_, _| {
            panic!("a corrupt extent must never be a repair source")
        });
        assert!(outcome.repaired.is_empty());
        assert_eq!(
            outcome.unrepairable,
            vec![(NodeId(1), ExtentId(0)), (NodeId(2), ExtentId(0))]
        );
    }

    #[test]
    fn driver_respects_the_rate_limit_and_surfaces_fetch_failures() {
        let source = store_with(3);
        let fetched = payloads(&source, &[0, 1, 2]);
        let mut target = store_with(3);
        for id in [0, 2] {
            target.backend_mut().blob_mut(ExtentId(id)).unwrap()[0] ^= 0xFF;
        }
        let reports = vec![
            report(1, 3, &[], &[(0, 1), (1, 2), (2, 3)]),
            report(2, 3, &[0, 2], &[(0, 1), (1, 2), (2, 3)]),
        ];
        let mut stores = BTreeMap::from([(NodeId(2), target)]);

        // Limit 1: one repair lands, the other is deferred, not dropped.
        let outcome = drive_repairs(&reports, 1, &mut stores, |_, extent| {
            fetched.get(&extent).cloned().ok_or(Error::Corrupt(extent))
        });
        assert_eq!(outcome.repaired.len(), 1);
        assert_eq!(outcome.deferred, 1);
        assert_eq!(
            scan_batch(&stores[&NodeId(2)], None, 100).0,
            vec![ExtentId(2)]
        );

        // A fetch failure is surfaced with its repair and changes nothing.
        let reports = vec![
            report(1, 3, &[], &[(0, 1), (1, 2), (2, 3)]),
            report(2, 3, &[2], &[(0, 1), (1, 2), (2, 3)]),
        ];
        let outcome = drive_repairs(&reports, 10, &mut stores, |_, extent| {
            Err(Error::Corrupt(extent))
        });
        assert!(outcome.repaired.is_empty() && outcome.unrepairable.is_empty());
        assert_eq!(
            outcome.failed,
            vec![(
                Repair {
                    target: NodeId(2),
                    source: NodeId(1),
                    extent: ExtentId(2)
                },
                Error::Corrupt(ExtentId(2))
            )]
        );
        assert_eq!(
            scan_batch(&stores[&NodeId(2)], None, 100).0,
            vec![ExtentId(2)]
        );

        // A target store the driver was not given is unrepairable for this call.
        let mut empty: BTreeMap<NodeId, ExtentStore<MemBackend>> = BTreeMap::new();
        let outcome = drive_repairs(&reports, 10, &mut empty, |_, _| {
            panic!("nothing to install into, so nothing to fetch")
        });
        assert_eq!(outcome.unrepairable, vec![(NodeId(2), ExtentId(2))]);
    }

    #[test]
    fn join_report_batches_are_bounded_and_reassemble_to_the_full_report() {
        // More extents than one batch may carry, plus a partial last batch.
        let count = JOIN_REPORT_BATCH_MAX_EXTENTS as u64 * 2 + 7;
        let store = store_with(count);
        let batches = join_report_batches(NodeId(2), &store, 42);
        assert_eq!(batches.len(), 3);
        for (i, batch) in batches.iter().enumerate() {
            assert!(
                batch.extents.len() <= JOIN_REPORT_BATCH_MAX_EXTENTS,
                "batch {i} exceeds the cap"
            );
            assert_eq!(batch.attempt, 42);
            assert_eq!(batch.index, i as u64);
            assert_eq!(batch.batches, 3);
            assert_eq!(batch.total_extents, count);
            assert_eq!(
                JoinReportBatch::expected_extents(count, i as u64),
                Some(batch.extents.len())
            );
        }
        assert_eq!(JoinReportBatch::expected_extents(count, 3), None);
        // Reassembled in any order, the batches are exactly the full report: this
        // fails if batching drops, duplicates, or reorders an extent's CRC.
        let full = join_report(NodeId(2), &store);
        let mut reassembled: Vec<(ExtentId, Option<u32>)> = batches
            .iter()
            .rev()
            .flat_map(|b| b.extents.iter().copied())
            .collect();
        reassembled.sort_by_key(|(id, _)| *id);
        assert_eq!(reassembled, full.extents);
        assert!(batches
            .iter()
            .all(|b| b.generation == full.generation && b.size == full.size));

        // An empty store still sends exactly one (empty) batch, so the receiver can
        // tell a complete empty report from a lost one.
        let empty = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
        let batches = join_report_batches(NodeId(2), &empty, 1);
        assert_eq!(batches.len(), 1);
        assert!(batches[0].extents.is_empty());
        assert_eq!(batches[0].total_extents, 0);
    }

    #[test]
    fn locality_hints_rank_healthy_current_first_and_corrupt_last() {
        let reports = vec![
            report(1, 10, &[0], &[(0, 10)]), // corrupt
            report(2, 8, &[], &[]),          // healthy, lag 2
            report(3, 10, &[], &[]),         // healthy, current
            report(4, 10, &[], &[]),         // healthy, current, higher id
        ];
        let hints = locality_hints(&reports);
        assert_eq!(
            hints.iter().map(|h| h.node).collect::<Vec<_>>(),
            vec![NodeId(3), NodeId(4), NodeId(2), NodeId(1)]
        );
        assert_eq!(hints[0].score(), 100);
        assert_eq!(hints[2].score(), 98);
        assert_eq!(hints[3].score(), 0);
        assert_eq!(hints[2].lag, 2);
        // No reports, no hints; extreme lag floors at 1, still above corrupt.
        assert!(locality_hints(&[]).is_empty());
        let far = locality_hints(&[report(1, 0, &[], &[]), report(2, 10_000, &[], &[])]);
        assert_eq!(far[1].score(), 1);
    }
    fn scheduler(rate_limit: usize, max_report_age: u64) -> RepairScheduler {
        RepairScheduler::new(RepairSchedulerConfig {
            rate_limit,
            max_report_age,
            base_backoff: 10,
            max_backoff: 25,
        })
    }

    /// Node 1 healthy and current on extents 0..5; node 2 corrupt on `corrupt`.
    fn ingest_pair(sched: &mut RepairScheduler, now: u64, corrupt: &[u64]) {
        let gens: Vec<(u64, u64)> = (0..5).map(|e| (e, 5)).collect();
        sched.ingest(now, report(1, 5, &[], &gens));
        sched.ingest(now, report(2, 5, corrupt, &gens));
    }

    #[test]
    fn scheduler_rate_limit_spreads_distinct_repairs_across_ticks() {
        let mut sched = scheduler(2, 1_000);
        ingest_pair(&mut sched, 0, &[0, 1, 2, 3, 4]);
        let mut seen = Vec::new();
        // Tick 1 emits 2 and defers 3; without recording results the next tick
        // must emit the *next* repairs, not repeat the in-flight head.
        let batch = sched.tick(0);
        assert_eq!(batch.repairs.len(), 2);
        assert_eq!(batch.deferred, 3);
        seen.extend(batch.repairs.iter().map(|r| r.extent));
        let batch = sched.tick(1);
        assert_eq!(batch.repairs.len(), 2);
        assert_eq!(batch.deferred, 1);
        seen.extend(batch.repairs.iter().map(|r| r.extent));
        // Recording success does not resurrect a repair from the same reports:
        // the last tick emits only the one remaining extent, then nothing.
        for repair in batch.repairs.clone() {
            sched.record_result(1, repair, RepairResult::Succeeded);
        }
        let batch = sched.tick(2);
        assert_eq!(batch.repairs.len(), 1);
        assert_eq!(batch.deferred, 0);
        seen.extend(batch.repairs.iter().map(|r| r.extent));
        assert_eq!(
            seen,
            vec![
                ExtentId(0),
                ExtentId(1),
                ExtentId(2),
                ExtentId(3),
                ExtentId(4)
            ],
            "every corrupt extent exactly once, in plan order"
        );
        assert!(batch.repairs.iter().all(|r| r.source == NodeId(1)));
        // A zero rate limit pauses emission without dropping the work.
        let mut paused = scheduler(0, 1_000);
        ingest_pair(&mut paused, 0, &[0, 1]);
        let batch = paused.tick(0);
        assert!(batch.repairs.is_empty());
        assert_eq!(batch.deferred, 2);
    }

    #[test]
    fn scheduler_never_plans_from_stale_reports() {
        let mut sched = scheduler(10, 100);
        ingest_pair(&mut sched, 0, &[0]);
        // Age exactly at the limit is still fresh; one tick past it both
        // reports are dropped, counted, and nothing is planned from them.
        assert_eq!(sched.tick(100).repairs.len(), 1);
        let batch = sched.tick(101);
        assert!(batch.repairs.is_empty() && batch.unrepairable.is_empty());
        assert_eq!(batch.stale_reports_dropped, 2);
        // The drop is not repeated, and a fresh report plans again (the
        // in-flight repair from the stale era does not suppress it forever).
        assert_eq!(sched.tick(102).stale_reports_dropped, 0);
        ingest_pair(&mut sched, 200, &[0]);
        let batch = sched.tick(200);
        assert_eq!(batch.repairs.len(), 1);
        assert_eq!(batch.repairs[0].extent, ExtentId(0));
        // A stale *source* report alone also blocks planning: only the target
        // re-reports, so the extent surfaces unrepairable instead of being
        // repaired from the dropped source.
        let mut sched = scheduler(10, 100);
        let gens: Vec<(u64, u64)> = (0..5).map(|e| (e, 5)).collect();
        sched.ingest(0, report(1, 5, &[], &gens));
        sched.ingest(150, report(2, 5, &[0], &gens));
        let batch = sched.tick(150);
        assert!(batch.repairs.is_empty());
        assert_eq!(batch.stale_reports_dropped, 1);
        assert_eq!(batch.unrepairable, vec![(NodeId(2), ExtentId(0))]);
    }

    #[test]
    fn scheduler_backs_off_failed_repairs_exponentially_with_a_cap() {
        let mut sched = scheduler(10, 100_000);
        ingest_pair(&mut sched, 0, &[0]);
        let repair = sched.tick(0).repairs[0];
        // Failure at t=0: base backoff 10, so t=9 is suppressed (counted as
        // backing off, not deferred) and t=10 re-emits.
        sched.record_result(0, repair, RepairResult::Failed);
        let batch = sched.tick(9);
        assert!(batch.repairs.is_empty());
        assert_eq!((batch.backing_off, batch.deferred), (1, 0));
        assert_eq!(sched.tick(10).repairs, vec![repair]);
        // Second failure doubles to 20: eligible at 10+20=30, not before.
        sched.record_result(10, repair, RepairResult::Failed);
        assert!(sched.tick(29).repairs.is_empty());
        assert_eq!(sched.tick(30).repairs, vec![repair]);
        // Third failure would be 40 but caps at 25: eligible at 30+25=55.
        // Unrepairable backs off the same way and keeps the cap.
        sched.record_result(30, repair, RepairResult::Unrepairable);
        assert!(sched.tick(54).repairs.is_empty());
        assert_eq!(sched.tick(55).repairs, vec![repair]);
        sched.record_result(55, repair, RepairResult::Failed);
        assert!(sched.tick(79).repairs.is_empty());
        assert_eq!(sched.tick(80).repairs, vec![repair]);
    }

    #[test]
    fn scheduler_surfaces_unrepairable_once_then_backs_it_off() {
        // No healthy source: node 2's extent 0 is corrupt everywhere it exists.
        let mut sched = scheduler(10, 100_000);
        let gens: Vec<(u64, u64)> = (0..5).map(|e| (e, 5)).collect();
        sched.ingest(0, report(1, 5, &[0], &gens));
        sched.ingest(0, report(2, 5, &[0], &gens));
        let batch = sched.tick(0);
        assert_eq!(
            batch.unrepairable,
            vec![(NodeId(1), ExtentId(0)), (NodeId(2), ExtentId(0))]
        );
        // Not re-surfaced every tick; counted as backing off instead.
        let batch = sched.tick(1);
        assert!(batch.unrepairable.is_empty());
        assert_eq!(batch.backing_off, 2);
        // After the base backoff it surfaces again (lost data stays visible).
        let batch = sched.tick(10);
        assert_eq!(batch.unrepairable.len(), 2);
    }

    #[test]
    fn scheduler_healthy_report_clears_backoff() {
        let mut sched = scheduler(10, 100_000);
        ingest_pair(&mut sched, 0, &[0]);
        let repair = sched.tick(0).repairs[0];
        sched.record_result(0, repair, RepairResult::Failed);
        assert!(sched.tick(5).repairs.is_empty(), "still backing off");
        // A fresh report showing the extent healthy clears the backoff: when
        // the extent rots again it is planned immediately, not after the old
        // backoff, and its failure count restarts at the base delay.
        ingest_pair(&mut sched, 6, &[]);
        assert!(sched.tick(6).repairs.is_empty());
        ingest_pair(&mut sched, 7, &[0]);
        let batch = sched.tick(7);
        assert_eq!(batch.repairs, vec![repair]);
        sched.record_result(7, repair, RepairResult::Failed);
        assert!(sched.tick(16).repairs.is_empty());
        assert_eq!(sched.tick(17).repairs, vec![repair]);
        // A fresh report still showing corruption after a success re-plans it
        // (the success suppression is superseded), rather than hiding it.
        sched.record_result(17, repair, RepairResult::Succeeded);
        assert!(sched.tick(18).repairs.is_empty());
        ingest_pair(&mut sched, 19, &[0]);
        assert_eq!(sched.tick(19).repairs, vec![repair]);
    }

    #[test]
    fn scheduler_is_deterministic_for_the_same_input_sequence() {
        fn run() -> Vec<RepairBatch> {
            let mut sched = scheduler(2, 50);
            let mut batches = Vec::new();
            ingest_pair(&mut sched, 0, &[2, 0, 1]);
            for now in [0, 1, 2, 12, 40, 100] {
                let batch = sched.tick(now);
                for (i, repair) in batch.repairs.iter().enumerate() {
                    let result = if i == 0 {
                        RepairResult::Failed
                    } else {
                        RepairResult::Succeeded
                    };
                    sched.record_result(now, *repair, result);
                }
                batches.push(batch);
                if now == 40 {
                    ingest_pair(&mut sched, 41, &[1]);
                }
            }
            batches
        }
        let first = run();
        assert_eq!(first, run());
        // The sequence actually exercised emission, backoff and staleness, so
        // the equality above is not vacuous.
        assert!(first.iter().any(|b| !b.repairs.is_empty()));
        assert!(first.iter().any(|b| b.backing_off > 0));
        assert!(first.iter().any(|b| b.stale_reports_dropped > 0));
    }

    /// A scheduler holding every kind of state at once: reports for nodes
    /// 1 and 2, extent 0 backing off after a failure, extent 1 done after
    /// a success, extents 2 and 3 in flight, extent 4 not yet emitted.
    fn scheduler_with_all_state() -> RepairScheduler {
        let mut sched = scheduler(2, 1_000);
        ingest_pair(&mut sched, 0, &[0, 1, 2, 3, 4]);
        let batch = sched.tick(0);
        assert_eq!(batch.repairs.len(), 2);
        sched.record_result(0, batch.repairs[0], RepairResult::Failed);
        sched.record_result(0, batch.repairs[1], RepairResult::Succeeded);
        let batch = sched.tick(1);
        assert_eq!(
            batch.repairs.iter().map(|r| r.extent).collect::<Vec<_>>(),
            vec![ExtentId(2), ExtentId(3)]
        );
        assert_eq!((batch.deferred, batch.backing_off), (1, 1));
        sched
    }

    #[test]
    fn scheduler_snapshot_round_trips_and_ticks_identically() {
        let mut original = scheduler_with_all_state();
        let snapshot = original.snapshot();
        // The snapshot really carries every state kind, so the equality
        // below cannot pass vacuously on an empty scheduler.
        assert_eq!(snapshot.reports.len(), 2);
        assert_eq!(
            snapshot.backoff,
            vec![SchedulerBackoffSnapshot {
                target: NodeId(2),
                extent: ExtentId(0),
                failures: 1,
                next_eligible: 10,
            }]
        );
        assert_eq!(
            snapshot.in_flight,
            vec![(NodeId(2), ExtentId(2)), (NodeId(2), ExtentId(3))]
        );
        assert_eq!(snapshot.done, vec![(NodeId(2), ExtentId(1))]);

        let bytes = encode_repair_scheduler_snapshot(&snapshot);
        let decoded = decode_repair_scheduler_snapshot(&bytes).unwrap();
        assert_eq!(decoded, snapshot);
        let mut restored = RepairScheduler::restore(decoded).unwrap();
        assert_eq!(restored.snapshot(), snapshot);

        // Tick equivalence across the backoff boundary: extent 4 emits
        // next, extent 0 stays suppressed until t=10, and the in-flight
        // and done extents are never re-emitted. A restore that dropped
        // any state kind would diverge on at least one of these ticks.
        for now in [2, 9, 10, 11] {
            assert_eq!(
                restored.tick(now),
                original.tick(now),
                "tick at {now} diverged after restore"
            );
        }
        assert_eq!(restored.snapshot(), original.snapshot());

        // An empty scheduler round-trips too, config included.
        let empty = scheduler(3, 42);
        let bytes = encode_repair_scheduler_snapshot(&empty.snapshot());
        let restored =
            RepairScheduler::restore(decode_repair_scheduler_snapshot(&bytes).unwrap()).unwrap();
        assert_eq!(restored.snapshot(), empty.snapshot());
        assert_eq!(restored.snapshot().config.rate_limit, 3);
    }

    #[test]
    fn scheduler_snapshot_codec_rejects_corrupt_input() {
        let snapshot = scheduler_with_all_state().snapshot();
        let bytes = encode_repair_scheduler_snapshot(&snapshot);
        use RepairSchedulerSnapshotError as Error;

        // Every proper prefix is rejected, never a partial snapshot.
        for len in 0..bytes.len() {
            assert!(
                decode_repair_scheduler_snapshot(&bytes[..len]).is_err(),
                "prefix of {len} bytes decoded"
            );
        }
        // Trailing bytes: the codec carries exactly one snapshot.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert_eq!(
            decode_repair_scheduler_snapshot(&trailing),
            Err(Error::TrailingBytes)
        );
        // Bad magic and unknown version are named, not misreported.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            decode_repair_scheduler_snapshot(&bad_magic),
            Err(Error::BadMagic)
        );
        let mut bad_version = bytes.clone();
        bad_version[4] = SCHEDULER_VERSION + 1;
        assert_eq!(
            decode_repair_scheduler_snapshot(&bad_version),
            Err(Error::UnsupportedVersion(SCHEDULER_VERSION + 1))
        );
        // A flipped payload byte (inside the first report's generation)
        // is caught by the checksum, not restored as plausible state.
        let mut flipped = bytes.clone();
        flipped[5 + 32 + 4 + 8] ^= 0xFF;
        assert_eq!(
            decode_repair_scheduler_snapshot(&flipped),
            Err(Error::BadChecksum)
        );
        // No single-byte flip anywhere decodes: header, counts, payload,
        // and CRC alike are all covered.
        for at in 0..bytes.len() {
            let mut mutated = bytes.clone();
            mutated[at] ^= 0xFF;
            assert!(
                decode_repair_scheduler_snapshot(&mutated).is_err(),
                "flip at byte {at} decoded"
            );
        }
        // Oversized counts are rejected before allocation: the reports
        // count (after magic, version, and the 32 config bytes) set past
        // its bound, and to u32::MAX, both fail as CountTooLarge even
        // though the rest of the buffer is a valid snapshot.
        for count in [MAX_SCHEDULER_SNAPSHOT_REPORTS as u32 + 1, u32::MAX] {
            let mut oversized = bytes.clone();
            oversized[5 + 32..5 + 32 + 4].copy_from_slice(&count.to_le_bytes());
            assert_eq!(
                decode_repair_scheduler_snapshot(&oversized),
                Err(Error::CountTooLarge),
                "count {count} not rejected as too large"
            );
        }
    }

    #[test]
    fn scheduler_restore_rejects_inconsistent_state() {
        use RepairSchedulerSnapshotError as Error;
        let snapshot = scheduler_with_all_state().snapshot();

        // In-flight repair for a replica with no held report.
        let mut bad = snapshot.clone();
        bad.in_flight.push((NodeId(99), ExtentId(0)));
        assert!(matches!(
            RepairScheduler::restore(bad.clone()),
            Err(Error::Inconsistent(_))
        ));
        // The same contradiction arriving as bytes is rejected on decode,
        // checksum notwithstanding (the encoder wrote a valid CRC).
        assert!(matches!(
            decode_repair_scheduler_snapshot(&encode_repair_scheduler_snapshot(&bad)),
            Err(Error::Inconsistent(_))
        ));
        // A pair both in flight and done.
        let mut bad = snapshot.clone();
        bad.done.push((NodeId(2), ExtentId(2)));
        bad.done.sort();
        assert!(matches!(
            RepairScheduler::restore(bad),
            Err(Error::Inconsistent(_))
        ));
        // Backoff with zero failures never occurs in a live scheduler.
        let mut bad = snapshot.clone();
        bad.backoff[0].failures = 0;
        assert!(matches!(
            RepairScheduler::restore(bad),
            Err(Error::Inconsistent(_))
        ));
        // Duplicate / out-of-order entries are not guessed at.
        let mut bad = snapshot.clone();
        bad.in_flight.reverse();
        assert!(matches!(
            RepairScheduler::restore(bad),
            Err(Error::Inconsistent(_))
        ));
        let mut bad = snapshot;
        let duplicate = bad.reports[0].clone();
        bad.reports.push(duplicate);
        assert!(matches!(
            RepairScheduler::restore(bad),
            Err(Error::Inconsistent(_))
        ));
    }
}
