//! Background scrubbing, replica repair planning, and locality hints (sans-IO).
//!
//! Scrubbing re-verifies the CRC of every stored extent so bit rot is found by a background
//! pass instead of by a client read. [`scan_batch`] checks a bounded slice of a replica's
//! extents per call (the caller owns cadence and I/O scheduling); each replica reports a
//! [`ReplicaReport`], and [`plan_repairs`] turns a set of reports into a deterministic,
//! rate-limited list of [`Repair`] actions plus the extents nobody can repair.
//!
//! Repair safety rules, in order:
//! * a corrupt extent is never served and never used as a repair source;
//! * a source must be at a generation at least as new as the target, so repair can never
//!   overwrite newer data with a stale copy (a lagging source is deferred, not used);
//! * among eligible sources the newest generation wins, ties break on the lowest node id,
//!   so every coordinator computing the plan from the same reports gets the same plan.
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
    /// Extents whose CRC failed verification.
    pub corrupt: BTreeSet<ExtentId>,
}

impl ReplicaReport {
    pub fn is_healthy(&self) -> bool {
        self.corrupt.is_empty()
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
    /// every healthy copy is older than the target. These need a human or a later re-plan
    /// after catch-up; they are never silently dropped from the plan.
    pub unrepairable: Vec<(NodeId, ExtentId)>,
    /// Repairs that were plannable but exceeded the rate limit; re-plan to get them.
    pub deferred: usize,
}

/// Plans repairs for every corrupt extent in `reports`, emitting at most `limit` repairs.
/// Deterministic: targets and extents are visited in ascending order and source choice
/// breaks ties on node id, independent of the order of `reports`.
pub fn plan_repairs(reports: &[ReplicaReport], limit: usize) -> RepairPlan {
    let mut sorted: Vec<&ReplicaReport> = reports.iter().collect();
    sorted.sort_by_key(|r| r.node);
    let mut plan = RepairPlan::default();
    for target in &sorted {
        for &extent in &target.corrupt {
            // Eligible source: another replica, not corrupt on this extent, at a
            // generation at least as new as the target. Newest wins; lowest node id
            // breaks ties (sorted order + strict `>` keeps the first, i.e. lowest id).
            let mut source: Option<&ReplicaReport> = None;
            for cand in &sorted {
                if cand.node == target.node
                    || cand.corrupt.contains(&extent)
                    || cand.generation < target.generation
                {
                    continue;
                }
                if source.is_none_or(|s| cand.generation > s.generation) {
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

/// Executes one repair between two stores: reads the verified payload from `source` and
/// installs it into `target` at the target's own generation and size, so repair never
/// moves the target's write sequence. If the source extent is itself corrupt the error is
/// returned and the target is left unchanged.
// shortcut: install() marks the repaired extent dirty at the target generation, so a later
// dirty_since(generation - 1) re-ships it to peers; that is harmless over-reporting, revisit
// if repair traffic ever needs to be distinguished from writes.
pub fn apply_repair<S: Backend, T: Backend>(
    source: &ExtentStore<S>,
    target: &mut ExtentStore<T>,
    extent: ExtentId,
) -> Result<(), Error> {
    let payload = source.read_extent(extent)?;
    target.install(target.generation(), target.size(), vec![(extent, payload)])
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
            s.write(i * 8, &[i as u8 + 1; 8]).unwrap();
        }
        s
    }

    fn report(node: u64, generation: u64, corrupt: &[u64]) -> ReplicaReport {
        ReplicaReport {
            node: NodeId(node),
            generation,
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
            report(1, source.generation(), &[]),
            ReplicaReport {
                node: NodeId(2),
                generation: target.generation(),
                corrupt: corrupt.into_iter().collect(),
            },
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
    fn planner_never_uses_a_stale_or_corrupt_source() {
        // Node 2 is corrupt on extent 0 at generation 10; node 1 is healthy but stale
        // (generation 9), node 3 is current but also corrupt on extent 0.
        let reports = vec![report(1, 9, &[]), report(2, 10, &[0]), report(3, 10, &[0])];
        let plan = plan_repairs(&reports, 10);
        assert!(
            plan.repairs.is_empty(),
            "stale/corrupt sources must not be used"
        );
        assert_eq!(
            plan.unrepairable,
            vec![(NodeId(2), ExtentId(0)), (NodeId(3), ExtentId(0))]
        );
        // Once node 1 catches up it becomes the source for both.
        let reports = vec![report(1, 10, &[]), report(2, 10, &[0]), report(3, 10, &[0])];
        let plan = plan_repairs(&reports, 10);
        assert_eq!(plan.repairs.len(), 2);
        assert!(plan.repairs.iter().all(|r| r.source == NodeId(1)));
    }

    #[test]
    fn planner_is_deterministic_and_rate_limited() {
        // Report order must not change the plan; newest source wins, ties by node id.
        let a = vec![report(3, 7, &[1, 0]), report(1, 7, &[]), report(2, 8, &[])];
        let b = vec![report(2, 8, &[]), report(3, 7, &[0, 1]), report(1, 7, &[])];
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

    #[test]
    fn locality_hints_rank_healthy_current_first_and_corrupt_last() {
        let reports = vec![
            report(1, 10, &[0]), // corrupt
            report(2, 8, &[]),   // healthy, lag 2
            report(3, 10, &[]),  // healthy, current
            report(4, 10, &[]),  // healthy, current, higher id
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
        let far = locality_hints(&[report(1, 0, &[]), report(2, 10_000, &[])]);
        assert_eq!(far[1].score(), 1);
    }
}
