//! Chain replication of one volume (sans-IO).
//!
//! Replicas form an ordered chain `head -> ... -> tail`. A client write enters at the head, is
//! applied there and forwarded down the chain; the tail applies it and sends a cumulative
//! [`Message::Ack`] back up. The head completes the client write only after that ack, and reads
//! are served by the tail, so a completed write is always readable.
//!
//! Every replica applies the same writes in the same order and every applied write bumps the
//! [`ExtentStore`] generation by exactly one, so the generation doubles as the write sequence
//! number. Messages carry the chain epoch; a message from another epoch is rejected.
//!
//! Failure handling: a coordinator (outside this crate) decides that a node failed and delivers
//! [`Input::Reconfigure`] with a higher epoch to the survivors. Each survivor resends its
//! unacked writes to its new successor and asks its new predecessor to catch it up; the
//! predecessor resends writes if it still has them and otherwise ships the extents returned by
//! `dirty_since` ([`Message::Snapshot`]).
//!
//! Join verification: a replica that gains a predecessor through [`Input::Reconfigure`] (or is
//! created with a non-empty store and a predecessor, as after a crash) does not serve reads,
//! ack, or forward pending writes until its predecessor verifies it. Its [`Message::CatchUp`]
//! messages carry the join report (generation, size, per-extent CRCs) in bounded batches
//! ([`JoinReportBatch`], at most [`JOIN_REPORT_BATCH_MAX_EXTENTS`] CRCs per message, so one
//! message never grows with the volume); the predecessor accumulates one attempt's batches,
//! checks the reassembled report with [`verify_join`] and answers [`Message::Verified`] plus
//! any snapshot needed, or
//! [`Message::Diverged`] when the replica holds writes the chain never saw. A diverged replica
//! faults ([`Output::Fault`] with [`Error::Diverged`]) and serves nothing as a member until an
//! operator wipes it and rejoins it empty; divergent writes are never merged, because chain
//! replication has a single write order. The head has no predecessor and is the root of this
//! trust: a caller promoting a replica to head must verify it against the current tail's report
//! first (see [`verify_join`]). A reconfigure must likewise not move a replica behind one that
//! has applied fewer writes: ahead of its predecessor, it faults as diverged, losing at most
//! writes that were never tail-acked.
//!
//! The state machine never touches sockets, files or clocks: the caller feeds [`Input`]s,
//! delivers the returned [`Output::Send`]s, and calls [`Input::Tick`] to drive retransmission.
//!
//! Scrubbing: a serving member (in the chain, not verifying, not faulted) also advances a
//! bounded background scrub pass on each [`Input::Tick`] (see
//! [`DEFAULT_SCRUB_BUDGET_BYTES`]) and emits [`Output::ScrubReport`] when a pass completes,
//! so bit rot is found by the replica itself instead of waiting for an external controller
//! to drive [`crate::scrub::scan_batch`]. The report feeds
//! [`crate::scrub::plan_repairs`] directly; cross-replica repair scheduling and the
//! extent-fetch protocol core live in this crate (`crate::scrub::RepairScheduler`,
//! `crate::fetch`), and driving them over a transport remains the controller's job.

use crate::extent::{Backend, Error, ExtentId, ExtentStore};
use crate::scrub::{
    join_report, join_report_batches, scan_batch, scrub_report, verify_join, JoinReport,
    JoinReportBatch, ReplicaReport, JOIN_REPORT_BATCH_MAX_EXTENTS,
};
use std::collections::{BTreeMap, BTreeSet};

/// Identifier of a replica node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u64);

/// An ordered replica list (head first, tail last) and its epoch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chain {
    pub nodes: Vec<NodeId>,
    pub epoch: u64,
}

impl Chain {
    pub fn new(nodes: Vec<NodeId>, epoch: u64) -> Self {
        Self { nodes, epoch }
    }

    pub fn head(&self) -> Option<NodeId> {
        self.nodes.first().copied()
    }

    pub fn tail(&self) -> Option<NodeId> {
        self.nodes.last().copied()
    }

    fn position(&self, id: NodeId) -> Option<usize> {
        self.nodes.iter().position(|&n| n == id)
    }

    pub fn predecessor(&self, id: NodeId) -> Option<NodeId> {
        let i = self.position(id)?;
        i.checked_sub(1).map(|j| self.nodes[j])
    }

    pub fn successor(&self, id: NodeId) -> Option<NodeId> {
        let i = self.position(id)?;
        self.nodes.get(i + 1).copied()
    }
}

/// A message exchanged between replicas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// Predecessor -> successor: apply write number `seq`.
    Forward {
        epoch: u64,
        seq: u64,
        offset: u64,
        data: Vec<u8>,
    },
    /// Successor -> predecessor: the tail has applied every write up to and including `seq`.
    Ack { epoch: u64, seq: u64 },
    /// Successor -> predecessor: one bounded batch of "here is my state; verify me and
    /// bring me up to date". A report is a burst of these sharing one attempt id; the
    /// predecessor answers only once every batch of an attempt has arrived.
    CatchUp { epoch: u64, report: JoinReportBatch },
    /// Predecessor -> successor: the successor's state is a prefix of the chain history
    /// up to `generation`; it may serve as a member once its store reaches `generation`
    /// (a snapshot for the gap may still be in flight).
    Verified { epoch: u64, generation: u64 },
    /// Predecessor -> successor: the successor's state diverged from the chain history
    /// (the predecessor is at `generation`); it must fault and be wiped before rejoining.
    Diverged { epoch: u64, generation: u64 },
    /// Predecessor -> successor: whole extents changed since the requester's generation.
    Snapshot {
        epoch: u64,
        generation: u64,
        acked: u64,
        size: u64,
        extents: Vec<(ExtentId, Vec<u8>)>,
    },
}

/// Input event of a [`Replica`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A client write; only the head accepts it. `token` is echoed in [`Output::WriteComplete`].
    ClientWrite {
        token: u64,
        offset: u64,
        data: Vec<u8>,
    },
    /// A client read; only the tail serves it.
    Read { offset: u64, len: usize },
    /// A message from another replica.
    Recv { from: NodeId, msg: Message },
    /// Install a new chain; ignored unless its epoch is higher than the current one.
    Reconfigure(Chain),
    /// Timer fired: resend unacked writes to the successor.
    Tick,
}

/// Output effect of a [`Replica`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Output {
    Send {
        to: NodeId,
        msg: Message,
    },
    /// The tail acked write `seq`. `token` is `None` if the write entered at a previous head.
    WriteComplete {
        seq: u64,
        token: Option<u64>,
    },
    /// The head could not apply a client write; nothing was replicated.
    WriteFailed {
        token: u64,
        error: Error,
    },
    /// The head refused an empty client write; nothing was applied or replicated.
    WriteRejected {
        token: u64,
    },
    /// Result of a [`Input::Read`] served by the tail.
    ReadDone(Result<Vec<u8>, Error>),
    /// The request must go to `head` (writes) or `tail` (reads) instead. `token` is the
    /// originating client write's token; it is `None` for a read, whose input carries no
    /// token (read callers correlate by order, as reads are answered in order).
    Redirect {
        to: Option<NodeId>,
        token: Option<u64>,
    },
    /// A message or reconfiguration was rejected because of its epoch or sender.
    Rejected {
        epoch: u64,
        current: u64,
    },
    /// Applying a replicated write or snapshot failed locally, or this replica was found
    /// diverged from the chain history ([`Error::Diverged`]); it stops making progress
    /// until an operator replaces it (a diverged replica must be wiped and rejoined
    /// empty, and serves no reads or writes as a member meanwhile).
    Fault {
        error: Error,
    },
    /// A background scrub pass over every stored extent completed; the report lists
    /// exactly the extents whose CRC failed during the pass (never silently repaired or
    /// hidden) at the store generation when the pass completed, with each stored
    /// extent's own last-write generation for per-extent repair planning. Feed it to
    /// [`crate::scrub::plan_repairs`] together with the other replicas' reports.
    // shortcut: the replica drives its own scrub cadence now, and cross-replica repair
    // scheduling plus the extent-fetch protocol core exist in this crate
    // (`crate::scrub::RepairScheduler`, `crate::fetch`), but the transport and volume
    // controller in the integration repo remain unwired (docs/volume-integration.md),
    // revisit when the controller drives them.
    ScrubReport(ReplicaReport),
}

/// Default per-[`Input::Tick`] scrub budget in bytes: one default-sized (1 MiB) extent
/// per tick. Hypothesis (docs/volume-integration.md): one full pass per replica per day
/// at 1 MiB extents is cheap enough; a caller ticking once per second covers ~86 GiB per
/// day at this budget, so volumes up to that size get at least one pass a day. Verify
/// against real disk throughput once an on-disk backend exists, and tune per replica
/// with [`Replica::set_scrub_budget_bytes`].
pub const DEFAULT_SCRUB_BUDGET_BYTES: u64 = 1 << 20;

#[derive(Debug, Clone)]
struct Pending {
    offset: u64,
    data: Vec<u8>,
    token: Option<u64>,
}

/// One replica of a volume.
#[derive(Debug)]
pub struct Replica<B: Backend> {
    id: NodeId,
    chain: Chain,
    store: ExtentStore<B>,
    /// Applied but not yet tail-acked writes, by sequence number.
    pending: BTreeMap<u64, Pending>,
    /// Highest sequence number known to be applied by the tail.
    acked: u64,
    /// A gap-triggered `CatchUp` was sent since the last `Tick`; bounds the retry to one per tick.
    catch_up_sent: bool,
    /// Found diverged from the chain history: terminal until wiped and recreated.
    faulted: bool,
    /// Has a predecessor but has not been verified by it yet: serves no reads, acks
    /// nothing, and forwards no pending writes.
    verifying: bool,
    /// The store was empty when verification started, so forwarded chain writes applied
    /// in sequence order reconstruct the history exactly and may be applied before the
    /// `Verified` reply lands. A non-empty unverified store must wait for the snapshot,
    /// because a forwarded partial write would merge into possibly divergent bytes.
    joining_empty: bool,
    /// Generation the predecessor verified us up to; verification completes once the
    /// store reaches it (the snapshot may arrive after the `Verified` reply).
    verified_generation: Option<u64>,
    /// Attempt id of the last `CatchUp` burst we sent; bumped per burst so the
    /// predecessor never combines batches describing different store states.
    catch_up_attempt: u64,
    /// A successor's partially accumulated join report, if a burst is in flight.
    pending_join: Option<PendingJoin>,
    /// Last extent the current scrub pass checked; `None` at the start of a pass.
    scrub_cursor: Option<ExtentId>,
    /// Corrupt extents found so far in the current scrub pass.
    scrub_corrupt: BTreeSet<ExtentId>,
    /// Bytes of extents one `Tick` may scrub; 0 pauses scrubbing in place.
    scrub_budget_bytes: u64,
}

/// A successor's join report being accumulated batch by batch. Only batches of this
/// one attempt (and header) may join it; a newer attempt replaces it wholesale, so
/// stale partial batches can never complete a later verification.
#[derive(Debug)]
struct PendingJoin {
    attempt: u64,
    node: NodeId,
    generation: u64,
    size: u64,
    extent_size: u32,
    batches: u64,
    total_extents: u64,
    received: BTreeSet<u64>,
    extents: BTreeMap<ExtentId, Option<u32>>,
}

impl<B: Backend> Replica<B> {
    /// Creates a replica. `chain` may not contain `id` yet: such a replica is a standby that
    /// joins when a [`Input::Reconfigure`] adds it. A replica created with a non-empty
    /// store and a predecessor (the crash-recovery case) starts unverified and must be
    /// verified by its predecessor before it serves as a member; drive [`Input::Tick`] to
    /// make it ask. An empty store is a fresh replica and starts verified, so a caller
    /// recovering a wiped replica into a chain with data must join it through
    /// [`Input::Reconfigure`] instead of placing it directly.
    pub fn new(id: NodeId, chain: Chain, store: ExtentStore<B>) -> Self {
        let non_empty =
            store.generation() > 0 || store.size() > 0 || !store.backend().list().is_empty();
        let verifying = non_empty && chain.predecessor(id).is_some();
        Self {
            id,
            chain,
            store,
            pending: BTreeMap::new(),
            acked: 0,
            catch_up_sent: false,
            faulted: false,
            verifying,
            joining_empty: false,
            verified_generation: None,
            catch_up_attempt: 0,
            pending_join: None,
            scrub_cursor: None,
            scrub_corrupt: BTreeSet::new(),
            scrub_budget_bytes: DEFAULT_SCRUB_BUDGET_BYTES,
        }
    }

    /// Sets the per-[`Input::Tick`] scrub budget in bytes (default
    /// [`DEFAULT_SCRUB_BUDGET_BYTES`]). A tick checks at most
    /// `budget / extent_size` extents, but always at least one when the budget is
    /// non-zero, so a budget below one extent still makes progress; a budget of 0
    /// pauses scrubbing without losing the pass position.
    pub fn set_scrub_budget_bytes(&mut self, budget_bytes: u64) {
        self.scrub_budget_bytes = budget_bytes;
    }

    pub fn scrub_budget_bytes(&self) -> u64 {
        self.scrub_budget_bytes
    }

    /// Last extent the current scrub pass checked, or `None` when the next serving
    /// tick starts a fresh pass (initially, and after each completed pass).
    pub fn scrub_cursor(&self) -> Option<ExtentId> {
        self.scrub_cursor
    }

    /// Advances the background scrub pass by one tick's budget and emits
    /// [`Output::ScrubReport`] when the pass completes. Only a serving member scrubs:
    /// a standby outside the chain, a verifying replica (its store may still be
    /// replaced wholesale by the join snapshot), and a faulted replica (terminal)
    /// neither scan nor report, and keep their pass position for when they serve.
    ///
    /// Findings accumulate across the pass and are reported whole, never repaired or
    /// hidden here. Writes landing mid-pass are covered as they come: an extent
    /// written ahead of the cursor is checked in this pass, one rewritten behind it
    /// waits for the next; an extent repaired mid-pass stays in this pass's report,
    /// which is harmless because repair planning re-verifies before copying.
    fn scrub_tick(&mut self, out: &mut Vec<Output>) {
        if self.faulted || self.verifying || self.chain.position(self.id).is_none() {
            return;
        }
        if self.scrub_budget_bytes == 0 {
            return;
        }
        let limit = (self.scrub_budget_bytes / u64::from(self.store.extent_size())).max(1);
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        let (corrupt, cursor) = scan_batch(&self.store, self.scrub_cursor, limit);
        self.scrub_corrupt.extend(corrupt);
        // The pass is complete when nothing stored remains beyond the cursor (an
        // empty store completes trivially). Wrap to a fresh pass and report the
        // whole pass's findings on this same tick.
        let complete =
            cursor.is_none_or(|c| !self.store.backend().list().into_iter().any(|id| id > c));
        if complete {
            self.scrub_cursor = None;
            out.push(Output::ScrubReport(scrub_report(
                self.id,
                &self.store,
                std::mem::take(&mut self.scrub_corrupt),
            )));
        } else {
            self.scrub_cursor = cursor;
        }
    }

    /// True once this replica was found diverged from the chain history. It then serves
    /// nothing as a member; wipe its store and create a fresh replica to rejoin.
    pub fn is_faulted(&self) -> bool {
        self.faulted
    }

    /// True while this replica waits for its predecessor to verify its join; it serves
    /// no reads as a member meanwhile. Drive [`Input::Tick`] to make it re-ask.
    pub fn is_verifying(&self) -> bool {
        self.verifying
    }

    pub fn id(&self) -> NodeId {
        self.id
    }

    pub fn chain(&self) -> &Chain {
        &self.chain
    }

    pub fn store(&self) -> &ExtentStore<B> {
        &self.store
    }

    /// Number of writes applied here but not yet acked by the tail.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    fn is_head(&self) -> bool {
        self.chain.head() == Some(self.id)
    }

    fn is_tail(&self) -> bool {
        self.chain.tail() == Some(self.id)
    }

    fn send(&self, to: NodeId, msg: Message) -> Output {
        Output::Send { to, msg }
    }

    fn forward(&self, to: NodeId, seq: u64, p: &Pending) -> Output {
        self.send(
            to,
            Message::Forward {
                epoch: self.chain.epoch,
                seq,
                offset: p.offset,
                data: p.data.clone(),
            },
        )
    }

    /// Processes one input and returns the effects to perform.
    pub fn step(&mut self, input: Input) -> Vec<Output> {
        let mut out = Vec::new();
        match input {
            Input::ClientWrite {
                token,
                offset,
                data,
            } => self.client_write(token, offset, data, &mut out),
            Input::Read { offset, len } => {
                if self.is_tail() && self.faulted {
                    out.push(Output::ReadDone(Err(Error::Diverged)));
                } else if self.is_tail() && self.verifying {
                    out.push(Output::ReadDone(Err(Error::Unverified)));
                } else if self.is_tail() {
                    out.push(Output::ReadDone(self.store.read(offset, len)));
                } else {
                    out.push(Output::Redirect {
                        to: self.chain.tail(),
                        token: None,
                    });
                }
            }
            Input::Recv { from, msg } => self.recv(from, msg, &mut out),
            Input::Reconfigure(chain) => self.reconfigure(chain, &mut out),
            Input::Tick => {
                self.catch_up_sent = false;
                if self.faulted {
                    // Terminal: nothing to resend or re-ask until wiped and recreated.
                } else if self.verifying {
                    // Re-ask the predecessor to verify us (the first CatchUp, the
                    // snapshot, or the Verified reply may have been lost), and hold
                    // pending writes back until verification completes.
                    if let Some(prev) = self.chain.predecessor(self.id) {
                        for msg in self.catch_up_msgs() {
                            out.push(self.send(prev, msg));
                        }
                    }
                } else {
                    self.resend_pending(0, &mut out);
                }
                self.scrub_tick(&mut out);
            }
        }
        out
    }

    fn client_write(&mut self, token: u64, offset: u64, data: Vec<u8>, out: &mut Vec<Output>) {
        if !self.is_head() {
            out.push(Output::Redirect {
                to: self.chain.head(),
                token: Some(token),
            });
            return;
        }
        if self.faulted {
            out.push(Output::WriteFailed {
                token,
                error: Error::Diverged,
            });
            return;
        }
        if self.verifying {
            out.push(Output::WriteFailed {
                token,
                error: Error::Unverified,
            });
            return;
        }
        if data.is_empty() {
            // An empty write has no sequence number of its own, so it cannot follow the ack path.
            out.push(Output::WriteRejected { token });
            return;
        }
        if let Err(error) = self.store.write(offset, &data) {
            out.push(Output::WriteFailed { token, error });
            return;
        }
        let seq = self.store.generation();
        let p = Pending {
            offset,
            data,
            token: Some(token),
        };
        match self.chain.successor(self.id) {
            None => {
                self.acked = seq;
                out.push(Output::WriteComplete {
                    seq,
                    token: Some(token),
                });
            }
            Some(next) => {
                out.push(self.forward(next, seq, &p));
                self.pending.insert(seq, p);
            }
        }
    }

    fn reject(&self, epoch: u64, out: &mut Vec<Output>) {
        out.push(Output::Rejected {
            epoch,
            current: self.chain.epoch,
        });
    }

    /// One `CatchUp` burst: the join report split into bounded batches under a fresh
    /// attempt id. Sequential batches the predecessor accumulates were chosen over a
    /// digest-first round because they preserve the exact `verify_join` semantics
    /// (dirty exemptions, corrupt-extent verdicts) with no new comparison logic; the
    /// cost is total traffic proportional to the extent count, spread over bounded
    /// messages, and a burst that loses a batch is retried whole on the next `Tick`.
    fn catch_up_msgs(&mut self) -> Vec<Message> {
        self.catch_up_attempt = self.catch_up_attempt.wrapping_add(1);
        join_report_batches(self.id, &self.store, self.catch_up_attempt)
            .into_iter()
            .map(|report| Message::CatchUp {
                epoch: self.chain.epoch,
                report,
            })
            .collect()
    }

    /// Completes verification once the store has reached the verified generation.
    /// `announce` is set when completion comes from the `Verified` reply itself, so the
    /// predecessor and successor learn we are a member now; snapshot/forward completion
    /// already acks or forwards on its own path.
    fn clear_verification_if_reached(&mut self, announce: bool, out: &mut Vec<Output>) {
        if !self.verifying {
            return;
        }
        let Some(verified) = self.verified_generation else {
            return;
        };
        if self.store.generation() < verified {
            return;
        }
        self.verifying = false;
        self.joining_empty = false;
        self.verified_generation = None;
        if self.is_tail() {
            let generation = self.store.generation();
            self.complete_up_to(generation, out);
            self.acked = generation;
            if announce {
                if let Some(prev) = self.chain.predecessor(self.id) {
                    out.push(self.send(
                        prev,
                        Message::Ack {
                            epoch: self.chain.epoch,
                            seq: generation,
                        },
                    ));
                }
            }
        } else if announce {
            self.resend_pending(0, out);
        }
    }

    fn recv(&mut self, from: NodeId, msg: Message, out: &mut Vec<Output>) {
        if self.faulted {
            return;
        }
        let (epoch, from_pred) = match &msg {
            Message::Forward { epoch, .. }
            | Message::Snapshot { epoch, .. }
            | Message::Verified { epoch, .. }
            | Message::Diverged { epoch, .. } => (*epoch, true),
            Message::Ack { epoch, .. } | Message::CatchUp { epoch, .. } => (*epoch, false),
        };
        let expected = if from_pred {
            self.chain.predecessor(self.id)
        } else {
            self.chain.successor(self.id)
        };
        if epoch != self.chain.epoch || expected != Some(from) {
            self.reject(epoch, out);
            return;
        }
        match msg {
            Message::Forward {
                seq, offset, data, ..
            } => self.on_forward(from, seq, offset, data, out),
            Message::Ack { seq, .. } => self.on_ack(seq, out),
            Message::CatchUp { report, .. } => self.on_catch_up(from, report, out),
            Message::Verified { generation, .. } => {
                if self.verifying {
                    self.verified_generation = Some(
                        self.verified_generation
                            .map_or(generation, |v| v.max(generation)),
                    );
                    self.clear_verification_if_reached(true, out);
                }
            }
            Message::Diverged { .. } => {
                self.pending_join = None;
                self.faulted = true;
                self.verifying = false;
                self.joining_empty = false;
                self.verified_generation = None;
                self.pending.clear();
                out.push(Output::Fault {
                    error: Error::Diverged,
                });
            }
            Message::Snapshot {
                generation,
                acked,
                size,
                extents,
                ..
            } => self.on_snapshot(from, generation, acked, size, extents, out),
        }
    }

    fn on_forward(
        &mut self,
        from: NodeId,
        seq: u64,
        offset: u64,
        data: Vec<u8>,
        out: &mut Vec<Output>,
    ) {
        let generation = self.store.generation();
        let epoch = self.chain.epoch;
        if self.verifying && !self.joining_empty {
            // Do not merge a forwarded partial write into a store that has not been
            // verified yet: the snapshot that completes verification replaces whole
            // extents, and the predecessor resends anything dropped here (its pending
            // map holds unacked writes, and our Tick re-asks for catch-up).
            if !self.catch_up_sent {
                self.catch_up_sent = true;
                for msg in self.catch_up_msgs() {
                    out.push(self.send(from, msg));
                }
            }
            return;
        }
        if seq > generation + 1 {
            // A gap: a lost or reordered message, or a lost `CatchUp`/`Snapshot`. Drop it and ask
            // the sender to catch us up, at most once per Tick so a burst of gap forwards cannot
            // trigger a burst of snapshots. The next Tick re-arms the request if it was lost.
            if !self.catch_up_sent {
                self.catch_up_sent = true;
                for msg in self.catch_up_msgs() {
                    out.push(self.send(from, msg));
                }
            }
            return;
        }
        if seq <= generation {
            // Duplicate. Everything up to `acked` is known to be at the tail already.
            if self.is_tail() {
                out.push(self.send(
                    from,
                    Message::Ack {
                        epoch,
                        seq: generation,
                    },
                ));
            } else if seq <= self.acked {
                out.push(self.send(
                    from,
                    Message::Ack {
                        epoch,
                        seq: self.acked,
                    },
                ));
            } else if let Some(next) = self.chain.successor(self.id) {
                let p = self
                    .pending
                    .entry(seq)
                    .or_insert(Pending {
                        offset,
                        data,
                        token: None,
                    })
                    .clone();
                out.push(self.forward(next, seq, &p));
            }
            return;
        }
        if let Err(error) = self.store.write(offset, &data) {
            out.push(Output::Fault { error });
            return;
        }
        match self.chain.successor(self.id) {
            None => {
                self.acked = seq;
                out.push(self.send(from, Message::Ack { epoch, seq }));
            }
            Some(next) => {
                let p = Pending {
                    offset,
                    data,
                    token: None,
                };
                out.push(self.forward(next, seq, &p));
                self.pending.insert(seq, p);
            }
        }
        self.clear_verification_if_reached(false, out);
    }

    /// Drops pending writes up to `seq`; the head reports them as complete.
    fn complete_up_to(&mut self, seq: u64, out: &mut Vec<Output>) {
        self.acked = self.acked.max(seq);
        let rest = self.pending.split_off(&(seq + 1));
        let done = std::mem::replace(&mut self.pending, rest);
        if self.is_head() {
            for (seq, p) in done {
                out.push(Output::WriteComplete {
                    seq,
                    token: p.token,
                });
            }
        }
    }

    fn on_ack(&mut self, seq: u64, out: &mut Vec<Output>) {
        if seq <= self.acked {
            return;
        }
        self.complete_up_to(seq, out);
        if let Some(prev) = self.chain.predecessor(self.id) {
            out.push(self.send(
                prev,
                Message::Ack {
                    epoch: self.chain.epoch,
                    seq,
                },
            ));
        }
    }

    /// Resends pending writes with `seq > after` to the successor.
    fn resend_pending(&self, after: u64, out: &mut Vec<Output>) {
        if let Some(next) = self.chain.successor(self.id) {
            for (&seq, p) in self.pending.range(after + 1..) {
                out.push(self.forward(next, seq, p));
            }
        }
    }

    fn on_catch_up(&mut self, from: NodeId, batch: JoinReportBatch, out: &mut Vec<Output>) {
        if self.verifying {
            // Our own state is not verified yet, so we cannot vouch for a successor.
            // Drop the batch; the successor re-asks on its Tick with a fresh attempt.
            return;
        }
        if batch.node != from {
            self.reject(self.chain.epoch, out);
            return;
        }
        // Accumulate one attempt's batches; no verdict (and no serving, acking, or
        // forwarding on the successor's behalf) until the report is complete. A
        // malformed batch (oversized, wrong batch count or length for its header,
        // header disagreeing with the attempt in flight, an extent reported twice)
        // discards the whole attempt: the successor's next Tick retries with a fresh
        // attempt, and nothing partial can verify it meanwhile.
        let well_formed = batch.batches == JoinReportBatch::batch_count(batch.total_extents)
            && batch.extents.len() <= JOIN_REPORT_BATCH_MAX_EXTENTS
            && JoinReportBatch::expected_extents(batch.total_extents, batch.index)
                == Some(batch.extents.len());
        if !well_formed {
            self.pending_join = None;
            self.reject(self.chain.epoch, out);
            return;
        }
        if let Some(pending) = &self.pending_join {
            if batch.attempt < pending.attempt {
                // Stale batch from a superseded attempt: never let it join (or
                // complete) the attempt now in flight.
                return;
            }
            if batch.attempt == pending.attempt
                && (batch.node != pending.node
                    || batch.generation != pending.generation
                    || batch.size != pending.size
                    || batch.extent_size != pending.extent_size
                    || batch.batches != pending.batches
                    || batch.total_extents != pending.total_extents)
            {
                self.pending_join = None;
                self.reject(self.chain.epoch, out);
                return;
            }
        }
        if self
            .pending_join
            .as_ref()
            .is_none_or(|pending| batch.attempt > pending.attempt)
        {
            // A fresh attempt supersedes any partial one.
            self.pending_join = Some(PendingJoin {
                attempt: batch.attempt,
                node: batch.node,
                generation: batch.generation,
                size: batch.size,
                extent_size: batch.extent_size,
                batches: batch.batches,
                total_extents: batch.total_extents,
                received: BTreeSet::new(),
                extents: BTreeMap::new(),
            });
        }
        let pending = self.pending_join.as_mut().expect("attempt just ensured");
        if pending.received.contains(&batch.index) {
            // Duplicate delivery of a batch already counted: harmless only if it
            // repeats the same extents; a conflicting repeat discards the attempt.
            let repeats = batch
                .extents
                .iter()
                .all(|(id, crc)| pending.extents.get(id) == Some(crc));
            if !repeats {
                self.pending_join = None;
                self.reject(self.chain.epoch, out);
            }
            return;
        }
        for (id, crc) in batch.extents {
            if pending.extents.insert(id, crc).is_some() {
                self.pending_join = None;
                self.reject(self.chain.epoch, out);
                return;
            }
        }
        pending.received.insert(batch.index);
        if (pending.received.len() as u64) < pending.batches {
            return;
        }
        let pending = self.pending_join.take().expect("complete attempt");
        debug_assert_eq!(pending.extents.len() as u64, pending.total_extents);
        let report = JoinReport {
            node: pending.node,
            generation: pending.generation,
            size: pending.size,
            extent_size: pending.extent_size,
            extents: pending.extents.into_iter().collect(),
        };
        let ours = self.store.generation();
        let theirs = report.generation;
        let reference = join_report(self.id, &self.store);
        let dirty = self.store.dirty_since(theirs);
        match verify_join(&report, &reference, &dirty) {
            Ok(()) => {}
            Err(Error::Diverged) => {
                // The requester holds writes this chain never saw (or is ahead of it):
                // tell it to fault instead of silently keeping it divergent. Send no
                // snapshot and resend nothing, so its writes are never adopted.
                out.push(self.send(
                    from,
                    Message::Diverged {
                        epoch: self.chain.epoch,
                        generation: ours,
                    },
                ));
                return;
            }
            Err(error) => {
                // Our own store cannot vouch for the requester (e.g. a corrupt extent).
                out.push(Output::Fault { error });
                return;
            }
        }
        let covered = (theirs + 1..=ours).all(|seq| self.pending.contains_key(&seq));
        // Extents changed since the requester's generation were exempt from the CRC
        // comparison, so they must be replaced wholesale by a snapshot, not merged into
        // by forwarded partial writes -- unless the requester is empty, in which case
        // applying the forwarded writes in sequence order reconstructs them exactly.
        let requester_empty = theirs == 0 && report.size == 0 && report.extents.is_empty();
        if !covered || (!dirty.is_empty() && !requester_empty) {
            let mut extents = Vec::new();
            for id in &dirty {
                match self.store.read_extent(*id) {
                    Ok(payload) => extents.push((*id, payload)),
                    Err(error) => {
                        out.push(Output::Fault { error });
                        return;
                    }
                }
            }
            out.push(self.send(
                from,
                Message::Snapshot {
                    epoch: self.chain.epoch,
                    generation: ours,
                    acked: self.acked,
                    size: self.store.size(),
                    extents,
                },
            ));
        }
        out.push(self.send(
            from,
            Message::Verified {
                epoch: self.chain.epoch,
                generation: ours,
            },
        ));
        self.resend_pending(theirs, out);
    }

    fn on_snapshot(
        &mut self,
        from: NodeId,
        generation: u64,
        acked: u64,
        size: u64,
        extents: Vec<(ExtentId, Vec<u8>)>,
        out: &mut Vec<Output>,
    ) {
        if generation <= self.store.generation() {
            return;
        }
        if let Err(error) = self.store.install(generation, size, extents) {
            out.push(Output::Fault { error });
            return;
        }
        self.acked = self.acked.max(acked);
        if self.is_tail() {
            self.acked = generation;
            out.push(self.send(
                from,
                Message::Ack {
                    epoch: self.chain.epoch,
                    seq: generation,
                },
            ));
        }
        // A non-tail replica learns the snapshot's own unacked writes through the sender's
        // resend, which reaches `on_forward` as duplicates and is forwarded onwards.
        self.clear_verification_if_reached(false, out);
    }

    fn reconfigure(&mut self, chain: Chain, out: &mut Vec<Output>) {
        if self.faulted {
            // Terminal until wiped and recreated; a new epoch does not clear divergence.
            return;
        }
        if chain.epoch <= self.chain.epoch {
            self.reject(chain.epoch, out);
            return;
        }
        self.chain = chain;
        // A new epoch supersedes any partially accumulated join report: batches from
        // the old epoch are rejected by epoch anyway, and dropping the partial state
        // also frees a recreated successor (whose attempt ids restart) from being
        // mistaken for a stale attempt.
        self.pending_join = None;
        if self.chain.position(self.id).is_none() {
            self.pending.clear();
            self.verifying = false;
            self.joining_empty = false;
            self.verified_generation = None;
            return;
        }
        // With a predecessor we must be (re)verified by it before serving as a member:
        // hold reads, acks and pending forwards until it answers. The head (including a
        // single-node chain) has no predecessor to verify it and serves immediately.
        self.verifying = self.chain.predecessor(self.id).is_some();
        self.joining_empty = self.verifying
            && self.store.generation() == 0
            && self.store.size() == 0
            && self.store.backend().list().is_empty();
        self.verified_generation = None;
        if !self.verifying {
            if self.is_tail() {
                // Everything this replica applied is now, by definition, applied by the tail.
                let generation = self.store.generation();
                self.complete_up_to(generation, out);
                self.acked = generation;
            } else {
                self.resend_pending(0, out);
            }
        }
        if let Some(prev) = self.chain.predecessor(self.id) {
            for msg in self.catch_up_msgs() {
                out.push(self.send(prev, msg));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extent::MemBackend;

    const ES: u32 = 8;

    /// Small deterministic xorshift PRNG for the message pump.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    struct Cluster {
        replicas: BTreeMap<NodeId, Replica<MemBackend>>,
        alive: Vec<NodeId>,
        queue: Vec<(NodeId, NodeId, Message)>,
        completed: Vec<(u64, Option<u64>)>,
        rng: Rng,
        drop_pct: usize,
        snapshots_sent: usize,
    }

    fn n(i: u64) -> NodeId {
        NodeId(i)
    }

    fn replica(id: u64, chain: &Chain) -> Replica<MemBackend> {
        let store = ExtentStore::with_extent_size(MemBackend::new(), ES).unwrap();
        Replica::new(n(id), chain.clone(), store)
    }

    impl Cluster {
        fn new(ids: &[u64], seed: u64, drop_pct: usize) -> Self {
            let chain = Chain::new(ids.iter().map(|&i| n(i)).collect(), 1);
            Self {
                replicas: ids.iter().map(|&i| (n(i), replica(i, &chain))).collect(),
                alive: chain.nodes.clone(),
                queue: Vec::new(),
                completed: Vec::new(),
                rng: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
                drop_pct,
                snapshots_sent: 0,
            }
        }

        fn add_standby(&mut self, id: u64) {
            let chain = Chain::new(vec![], 0);
            self.replicas.insert(n(id), replica(id, &chain));
            self.alive.push(n(id));
        }

        fn kill(&mut self, id: u64) {
            self.alive.retain(|&x| x != n(id));
        }

        fn apply(&mut self, id: NodeId, input: Input) -> Vec<Output> {
            let outs = self.replicas.get_mut(&id).unwrap().step(input);
            for o in &outs {
                match o {
                    Output::Send { to, msg } => {
                        if matches!(msg, Message::Snapshot { .. }) {
                            self.snapshots_sent += 1;
                        }
                        self.queue.push((id, *to, msg.clone()));
                    }
                    Output::WriteComplete { seq, token } => self.completed.push((*seq, *token)),
                    Output::Fault { error } => panic!("fault on {id:?}: {error}"),
                    _ => {}
                }
            }
            outs
        }

        fn reconfigure(&mut self, nodes: &[u64], epoch: u64) {
            let chain = Chain::new(nodes.iter().map(|&i| n(i)).collect(), epoch);
            for id in self.alive.clone() {
                self.apply(id, Input::Reconfigure(chain.clone()));
            }
        }

        /// Delivers up to `max` queued messages in random order, dropping some.
        fn pump(&mut self, max: usize) {
            for _ in 0..max {
                if self.queue.is_empty() {
                    return;
                }
                let i = self.rng.below(self.queue.len());
                let (from, to, msg) = self.queue.swap_remove(i);
                if !self.alive.contains(&to) || self.rng.below(100) < self.drop_pct {
                    continue;
                }
                self.apply(to, Input::Recv { from, msg });
            }
        }

        /// Pumps and ticks until the head has nothing pending (or gives up).
        fn settle(&mut self, head: u64) {
            for _ in 0..2000 {
                self.pump(10_000);
                if self.replicas[&n(head)].pending_len() == 0 && self.queue.is_empty() {
                    // A verifying replica whose snapshot was dropped has nothing in
                    // flight; one Tick round makes it re-ask. If that produces no
                    // traffic, the cluster really is settled.
                    for id in self.alive.clone() {
                        self.apply(id, Input::Tick);
                    }
                    if self.queue.is_empty() {
                        return;
                    }
                    continue;
                }
                for id in self.alive.clone() {
                    self.apply(id, Input::Tick);
                }
            }
            panic!("cluster did not settle");
        }

        fn contents(&self, id: u64) -> Vec<u8> {
            let s = self.replicas[&n(id)].store();
            s.read(0, s.size() as usize).unwrap()
        }
    }

    /// Reference model of the volume: applies the same writes in order.
    struct Model(Vec<u8>);
    impl Model {
        fn write(&mut self, offset: usize, data: &[u8]) {
            if self.0.len() < offset + data.len() {
                self.0.resize(offset + data.len(), 0);
            }
            self.0[offset..offset + data.len()].copy_from_slice(data);
        }
    }

    fn random_write(rng: &mut Rng, i: u64) -> (u64, Vec<u8>) {
        let offset = rng.below(40) as u64;
        let len = 1 + rng.below(12);
        (
            offset,
            (0..len).map(|k| (i as u8).wrapping_add(k as u8)).collect(),
        )
    }

    #[test]
    fn three_replicas_converge_under_drop_and_reorder() {
        for seed in 1..=20 {
            let mut c = Cluster::new(&[1, 2, 3], seed, 25);
            let mut model = Model(Vec::new());
            let mut wr = Rng(seed + 100);
            for i in 0..40 {
                let (offset, data) = random_write(&mut wr, i);
                model.write(offset as usize, &data);
                c.apply(
                    n(1),
                    Input::ClientWrite {
                        token: i,
                        offset,
                        data,
                    },
                );
                c.pump(3); // interleave delivery with new writes
            }
            c.settle(1);
            assert_eq!(c.completed.len(), 40, "seed {seed}");
            let mut tokens: Vec<u64> = c.completed.iter().map(|(_, t)| t.unwrap()).collect();
            tokens.sort_unstable();
            assert_eq!(tokens, (0..40).collect::<Vec<_>>(), "seed {seed}");
            for id in [1, 2, 3] {
                assert_eq!(c.contents(id), model.0, "seed {seed} replica {id}");
                assert_eq!(c.replicas[&n(id)].store().generation(), 40);
            }
        }
    }

    #[test]
    fn completion_requires_the_tail_ack() {
        let mut c = Cluster::new(&[1, 2, 3], 7, 0);
        let outs = c.apply(
            n(1),
            Input::ClientWrite {
                token: 9,
                offset: 0,
                data: vec![1; 4],
            },
        );
        assert!(!outs
            .iter()
            .any(|o| matches!(o, Output::WriteComplete { .. })));
        c.pump(1); // head -> middle
        c.pump(1); // middle -> tail
        assert!(c.completed.is_empty(), "tail has not acked yet");
        c.settle(1);
        assert_eq!(c.completed, vec![(1, Some(9))]);
    }

    fn kill_mid_stream(victim: u64, survivors: &[u64]) {
        for seed in 1..=15 {
            let mut c = Cluster::new(&[1, 2, 3], seed, 15);
            let mut model = Model(Vec::new());
            let mut wr = Rng(seed + 500);
            let head = survivors[0];
            let mut next_token = 0;
            let mut write = |c: &mut Cluster, model: &mut Model, head: u64, count: u64| {
                for _ in 0..count {
                    let (offset, data) = random_write(&mut wr, next_token);
                    model.write(offset as usize, &data);
                    c.apply(
                        n(head),
                        Input::ClientWrite {
                            token: next_token,
                            offset,
                            data,
                        },
                    );
                    next_token += 1;
                    c.pump(2);
                }
            };
            write(&mut c, &mut model, 1, 20);
            // Writes are in flight: the old head still has unacked writes.
            let acked_before = c.completed.iter().map(|(s, _)| *s).max().unwrap_or(0);
            c.kill(victim);
            c.queue.retain(|(_, to, _)| *to != n(victim));
            c.reconfigure(survivors, 2);
            if head != 1 {
                // The old head's unreplicated writes may be lost; rebuild the model from the
                // new head's applied state instead of the submitted history.
                model = Model(c.contents(head));
            }
            let before = c.completed.len();
            write(&mut c, &mut model, head, 20);
            c.settle(head);
            // Every write that was acknowledged to a client is readable from the tail.
            let tail = *survivors.last().unwrap();
            assert_eq!(c.contents(tail), model.0, "victim {victim} seed {seed}");
            // Independent of the model: writes acked before the kill are still on the tail.
            assert!(
                c.replicas[&n(tail)].store().generation() >= acked_before,
                "victim {victim} seed {seed}: acked {acked_before} lost"
            );
            assert!(c.completed.len() > before, "seed {seed}");
            let s = c.replicas[&n(tail)].store();
            let read = c.apply(
                n(tail),
                Input::Read {
                    offset: 0,
                    len: s.size() as usize,
                },
            );
            assert_eq!(read, vec![Output::ReadDone(Ok(model.0.clone()))]);
        }
    }

    #[test]
    fn killing_the_middle_replica_keeps_acked_writes() {
        kill_mid_stream(2, &[1, 3]);
    }

    #[test]
    fn killing_the_tail_keeps_acked_writes() {
        kill_mid_stream(3, &[1, 2]);
    }

    #[test]
    fn killing_the_head_keeps_acked_writes() {
        kill_mid_stream(1, &[2, 3]);
    }

    #[test]
    fn acked_writes_survive_middle_failure_exactly() {
        // Stronger check for the middle failure: the set of writes acked before the kill must be
        // present on the tail afterwards, even if later writes are lost with a dead head.
        let mut c = Cluster::new(&[1, 2, 3], 3, 0);
        for i in 0..5u64 {
            c.apply(
                n(1),
                Input::ClientWrite {
                    token: i,
                    offset: i * 8,
                    data: vec![i as u8 + 1; 8],
                },
            );
        }
        c.settle(1);
        assert_eq!(c.completed.len(), 5);
        // Two more writes reach only the head and the middle replica, then the middle dies.
        for i in 5..7u64 {
            c.apply(
                n(1),
                Input::ClientWrite {
                    token: i,
                    offset: i * 8,
                    data: vec![i as u8 + 1; 8],
                },
            );
        }
        c.pump(0);
        c.kill(2);
        c.queue.clear();
        c.reconfigure(&[1, 3], 2);
        c.settle(1);
        assert_eq!(c.completed.len(), 7);
        let expect: Vec<u8> = (0..7u8).flat_map(|i| vec![i + 1; 8]).collect();
        assert_eq!(c.contents(3), expect);
    }

    #[test]
    fn new_replica_catches_up_with_dirty_extents() {
        let mut c = Cluster::new(&[1, 2], 11, 0);
        let mut model = Model(Vec::new());
        let mut wr = Rng(77);
        for i in 0..30 {
            let (offset, data) = random_write(&mut wr, i);
            model.write(offset as usize, &data);
            c.apply(
                n(1),
                Input::ClientWrite {
                    token: i,
                    offset,
                    data,
                },
            );
            c.pump(10);
        }
        c.settle(1);
        assert_eq!(c.replicas[&n(1)].pending_len(), 0);
        c.add_standby(3);
        c.reconfigure(&[1, 2, 3], 2);
        c.settle(1);
        assert!(
            c.snapshots_sent >= 1,
            "pending was empty so a snapshot is needed"
        );
        assert_eq!(c.contents(3), model.0);
        assert_eq!(c.replicas[&n(3)].store().generation(), 30);
        // The new tail keeps replicating normally afterwards.
        c.apply(
            n(1),
            Input::ClientWrite {
                token: 99,
                offset: 0,
                data: vec![0xEE; 3],
            },
        );
        model.write(0, &[0xEE; 3]);
        c.settle(1);
        for id in [1, 2, 3] {
            assert_eq!(c.contents(id), model.0);
        }
    }

    #[test]
    fn lagging_replica_catches_up_from_pending_without_a_snapshot() {
        let mut c = Cluster::new(&[1, 2], 5, 0);
        c.apply(
            n(1),
            Input::ClientWrite {
                token: 1,
                offset: 0,
                data: vec![4; 4],
            },
        );
        c.queue.clear(); // the forward is lost; head still has it pending
        c.reconfigure(&[1, 2], 2);
        c.settle(1);
        assert_eq!(c.snapshots_sent, 0);
        assert_eq!(c.completed, vec![(1, Some(1))]);
        assert_eq!(c.contents(2), vec![4, 4, 4, 4]);
    }

    #[test]
    fn stale_epoch_messages_are_rejected() {
        let mut c = Cluster::new(&[1, 2, 3], 1, 0);
        c.reconfigure(&[1, 2, 3], 2);
        let before = c.replicas[&n(2)].store().generation();
        let stale = Input::Recv {
            from: n(1),
            msg: Message::Forward {
                epoch: 1,
                seq: 1,
                offset: 0,
                data: vec![9; 4],
            },
        };
        let outs = c.replicas.get_mut(&n(2)).unwrap().step(stale);
        assert_eq!(
            outs,
            vec![Output::Rejected {
                epoch: 1,
                current: 2
            }]
        );
        assert_eq!(c.replicas[&n(2)].store().generation(), before);
        // A stale ack must not complete a write.
        c.apply(
            n(1),
            Input::ClientWrite {
                token: 1,
                offset: 0,
                data: vec![1],
            },
        );
        let outs = c.replicas.get_mut(&n(1)).unwrap().step(Input::Recv {
            from: n(2),
            msg: Message::Ack { epoch: 1, seq: 1 },
        });
        assert_eq!(
            outs,
            vec![Output::Rejected {
                epoch: 1,
                current: 2
            }]
        );
        assert_eq!(c.replicas[&n(1)].pending_len(), 1);
        // Equal or lower epoch reconfigurations are rejected too.
        let outs = c
            .replicas
            .get_mut(&n(1))
            .unwrap()
            .step(Input::Reconfigure(Chain::new(vec![n(1)], 2)));
        assert!(matches!(outs[0], Output::Rejected { .. }));
        assert_eq!(c.replicas[&n(1)].chain().nodes.len(), 3);
    }

    #[test]
    fn removed_node_is_fenced_off() {
        let mut c = Cluster::new(&[1, 2, 3], 1, 0);
        c.reconfigure(&[1, 3], 2);
        // Node 2 was removed; a Forward from it to node 3 is rejected (wrong sender and epoch).
        let outs = c.replicas.get_mut(&n(3)).unwrap().step(Input::Recv {
            from: n(2),
            msg: Message::Forward {
                epoch: 2,
                seq: 1,
                offset: 0,
                data: vec![1],
            },
        });
        assert!(matches!(outs[0], Output::Rejected { .. }));
        assert_eq!(c.replicas[&n(3)].store().generation(), 0);
        // Writes and reads are redirected to the right ends.
        let outs = c.apply(
            n(3),
            Input::ClientWrite {
                token: 1,
                offset: 0,
                data: vec![1],
            },
        );
        assert_eq!(
            outs,
            vec![Output::Redirect {
                to: Some(n(1)),
                token: Some(1)
            }]
        );
        let outs = c.apply(n(1), Input::Read { offset: 0, len: 0 });
        assert_eq!(
            outs,
            vec![Output::Redirect {
                to: Some(n(3)),
                token: None
            }]
        );
    }

    #[test]
    fn ack_travels_up_the_chain_without_any_tick() {
        let mut c = Cluster::new(&[1, 2, 3], 1, 0);
        c.apply(
            n(1),
            Input::ClientWrite {
                token: 7,
                offset: 0,
                data: vec![1; 4],
            },
        );
        // Deliver strictly FIFO and never tick: completion must come from the relayed ack.
        while !c.queue.is_empty() {
            let (from, to, msg) = c.queue.remove(0);
            c.apply(to, Input::Recv { from, msg });
        }
        assert_eq!(c.completed, vec![(1, Some(7))]);
        for id in [1, 2, 3] {
            assert_eq!(c.replicas[&n(id)].pending_len(), 0);
        }
    }

    #[test]
    fn empty_write_is_rejected_and_never_completes_early() {
        let mut c = Cluster::new(&[1, 2, 3], 1, 0);
        c.apply(
            n(1),
            Input::ClientWrite {
                token: 1,
                offset: 0,
                data: vec![1; 4],
            },
        );
        let outs = c.apply(
            n(1),
            Input::ClientWrite {
                token: 2,
                offset: 0,
                data: vec![],
            },
        );
        assert_eq!(outs, vec![Output::WriteRejected { token: 2 }]);
        assert!(c.completed.is_empty(), "no completion before the tail ack");
        c.settle(1);
        assert_eq!(c.completed, vec![(1, Some(1))]);
    }

    #[test]
    fn single_node_chain_completes_immediately() {
        let mut c = Cluster::new(&[1], 1, 0);
        let outs = c.apply(
            n(1),
            Input::ClientWrite {
                token: 4,
                offset: 2,
                data: vec![5; 3],
            },
        );
        assert_eq!(
            outs,
            vec![Output::WriteComplete {
                seq: 1,
                token: Some(4)
            }]
        );
    }

    #[test]
    fn lost_catch_up_is_retried_without_an_epoch_bump() {
        // The new tail's CatchUp is lost. The predecessors' pending maps are empty (everything
        // was acked), so their Tick resend cannot fill the gap: only a gap-triggered CatchUp can.
        let mut c = Cluster::new(&[1, 2], 5, 0);
        for i in 0..5u64 {
            c.apply(
                n(1),
                Input::ClientWrite {
                    token: i,
                    offset: i * 8,
                    data: vec![i as u8 + 1; 8],
                },
            );
        }
        c.settle(1);
        assert_eq!(c.replicas[&n(1)].pending_len(), 0);
        c.add_standby(3);
        c.reconfigure(&[1, 2, 3], 2);
        c.queue
            .retain(|(_, _, m)| !matches!(m, Message::CatchUp { .. }));
        c.apply(
            n(1),
            Input::ClientWrite {
                token: 99,
                offset: 40,
                data: vec![9; 8],
            },
        );
        c.settle(1);
        assert!(c.completed.contains(&(6, Some(99))));
        assert_eq!(c.replicas[&n(3)].store().generation(), 6);
        assert_eq!(c.contents(3), c.contents(1));
    }

    #[test]
    fn divergent_joining_replica_is_faulted_and_serves_no_reads() {
        // Chain [1, 2] with one acked write.
        let chain = Chain::new(vec![n(1), n(2)], 1);
        let mut r1 = replica(1, &chain);
        let mut r2 = replica(2, &chain);
        let outs = r1.step(Input::ClientWrite {
            token: 1,
            offset: 0,
            data: vec![1; 8],
        });
        let Output::Send { msg, .. } = outs.into_iter().next().unwrap() else {
            panic!("head must forward");
        };
        let outs = r2.step(Input::Recv { from: n(1), msg });
        let Output::Send { msg, .. } = outs.into_iter().next().unwrap() else {
            panic!("tail must ack");
        };
        let outs = r1.step(Input::Recv { from: n(2), msg });
        assert!(matches!(outs[0], Output::WriteComplete { .. }));

        // Replica 3 applied a write the chain never saw (e.g. as a partitioned head).
        let mut store = ExtentStore::with_extent_size(MemBackend::new(), ES).unwrap();
        store.write(16, &[0xDD; 8]).unwrap();
        let mut r3 = Replica::new(n(3), Chain::new(vec![], 0), store);

        // It joins as the new tail. Until verified it serves no reads.
        let joined = Chain::new(vec![n(1), n(2), n(3)], 2);
        r1.step(Input::Reconfigure(joined.clone()));
        let outs2 = r2.step(Input::Reconfigure(joined.clone()));
        let outs3 = r3.step(Input::Reconfigure(joined));
        assert!(r3.is_verifying());
        assert_eq!(
            r3.step(Input::Read { offset: 0, len: 8 }),
            vec![Output::ReadDone(Err(Error::Unverified))]
        );

        // Node 2 is verified by the head first, so it can vouch for (or reject) node 3.
        let Output::Send { msg, .. } = outs2.into_iter().next().unwrap() else {
            panic!("middle must ask the head to verify it");
        };
        let outs = r1.step(Input::Recv { from: n(2), msg });
        for o in outs {
            if let Output::Send { msg, .. } = o {
                r2.step(Input::Recv { from: n(1), msg });
            }
        }
        assert!(!r2.is_verifying());

        // Node 2 detects the divergence: it sends Diverged, no snapshot, no resend, so
        // the divergent write is never adopted by the chain.
        let Output::Send { msg, .. } = outs3.into_iter().next().unwrap() else {
            panic!("joining tail must ask its predecessor to verify it");
        };
        let outs = r2.step(Input::Recv { from: n(3), msg });
        assert_eq!(outs.len(), 1, "only the Diverged verdict: {outs:?}");
        let Output::Send {
            to,
            msg: msg @ Message::Diverged { .. },
        } = outs.into_iter().next().unwrap()
        else {
            panic!("predecessor must send Diverged");
        };
        assert_eq!(to, n(3));

        // Node 3 faults and serves nothing as a member afterwards.
        let outs = r3.step(Input::Recv { from: n(2), msg });
        assert_eq!(
            outs,
            vec![Output::Fault {
                error: Error::Diverged
            }]
        );
        assert!(r3.is_faulted());
        assert_eq!(
            r3.step(Input::Read { offset: 16, len: 8 }),
            vec![Output::ReadDone(Err(Error::Diverged))],
            "divergent bytes must not be served"
        );
        assert!(r3.step(Input::Tick).is_empty());
        assert!(r3
            .step(Input::Recv {
                from: n(2),
                msg: Message::Forward {
                    epoch: 2,
                    seq: 2,
                    offset: 0,
                    data: vec![9; 8],
                },
            })
            .is_empty());
        // The chain's own state is untouched by the divergent write.
        assert_eq!(r2.store().read(0, 8).unwrap(), vec![1; 8]);
        assert_eq!(r2.store().generation(), 1);
    }

    #[test]
    fn prefix_replica_joins_catches_up_and_then_serves_reads() {
        let mut c = Cluster::new(&[1, 2], 11, 0);
        for i in 0..3u64 {
            c.apply(
                n(1),
                Input::ClientWrite {
                    token: i,
                    offset: i * 8,
                    data: vec![i as u8 + 1; 8],
                },
            );
        }
        c.settle(1);
        // Replica 3 holds an exact prefix: a copy of the tail at generation 3.
        let backend = c.replicas[&n(2)].store().backend().clone();
        let store = ExtentStore::with_extent_size(backend, ES).unwrap();
        c.replicas
            .insert(n(3), Replica::new(n(3), Chain::new(vec![], 0), store));
        c.alive.push(n(3));
        // The chain advances past the prefix, partially overwriting an extent the
        // prefix already holds: catch-up must replace that extent wholesale.
        c.apply(
            n(1),
            Input::ClientWrite {
                token: 3,
                offset: 4,
                data: vec![0xEE; 4],
            },
        );
        c.settle(1);
        c.reconfigure(&[1, 2, 3], 2);
        // Before verification completes the new tail serves no reads.
        let outs = c
            .replicas
            .get_mut(&n(3))
            .unwrap()
            .step(Input::Read { offset: 0, len: 8 });
        assert_eq!(outs, vec![Output::ReadDone(Err(Error::Unverified))]);
        c.settle(1);
        assert!(!c.replicas[&n(3)].is_verifying());
        assert!(!c.replicas[&n(3)].is_faulted());
        assert_eq!(c.contents(3), c.contents(1));
        assert_eq!(c.replicas[&n(3)].store().generation(), 4);
        // And it serves reads as the tail now.
        let size = c.replicas[&n(3)].store().size() as usize;
        let read = c.apply(
            n(3),
            Input::Read {
                offset: 0,
                len: size,
            },
        );
        assert_eq!(read, vec![Output::ReadDone(Ok(c.contents(1)))]);
    }

    /// A store holding `count` extents (generation `count`), extent `i` filled with
    /// one repeated byte derived from `i`.
    fn big_store(count: u64) -> ExtentStore<MemBackend> {
        let mut store = ExtentStore::with_extent_size(MemBackend::new(), ES).unwrap();
        for i in 0..count {
            store
                .write(i * ES as u64, &[(i % 251) as u8 + 1; ES as usize])
                .unwrap();
        }
        store
    }

    /// Head (node 1, holding `head_store`) and joining tail (node 2, holding
    /// `candidate_store`) reconfigured into `[1, 2]` at epoch 2, plus the candidate's
    /// `CatchUp` burst.
    fn join_pair(
        head_store: ExtentStore<MemBackend>,
        candidate_store: ExtentStore<MemBackend>,
    ) -> (Replica<MemBackend>, Replica<MemBackend>, Vec<Message>) {
        let chain = Chain::new(vec![n(1), n(2)], 1);
        let mut head = Replica::new(n(1), chain, head_store);
        let mut candidate = Replica::new(n(2), Chain::new(vec![], 0), candidate_store);
        let joined = Chain::new(vec![n(1), n(2)], 2);
        head.step(Input::Reconfigure(joined.clone()));
        let outs = candidate.step(Input::Reconfigure(joined));
        assert!(candidate.is_verifying());
        let burst = outs
            .into_iter()
            .map(|o| match o {
                Output::Send { to, msg } => {
                    assert_eq!(to, n(1));
                    msg
                }
                other => panic!("candidate must only send CatchUp batches, got {other:?}"),
            })
            .collect();
        (head, candidate, burst)
    }

    fn deliver(head: &mut Replica<MemBackend>, msgs: &[Message]) -> Vec<Output> {
        msgs.iter()
            .flat_map(|msg| {
                head.step(Input::Recv {
                    from: n(2),
                    msg: msg.clone(),
                })
            })
            .collect()
    }

    #[test]
    fn large_join_verifies_through_bounded_batches() {
        // More stored extents than one CatchUp message may carry.
        let count = JOIN_REPORT_BATCH_MAX_EXTENTS as u64 + 40;
        let (mut head, mut candidate, burst) = join_pair(big_store(count), big_store(count));
        assert!(
            burst.len() > 1,
            "report must be split: {} message(s)",
            burst.len()
        );
        for msg in &burst {
            let Message::CatchUp { report, .. } = msg else {
                panic!("burst must be CatchUp batches: {msg:?}");
            };
            assert!(
                report.extents.len() <= JOIN_REPORT_BATCH_MAX_EXTENTS,
                "batch {} exceeds the cap",
                report.index
            );
        }
        // No verdict from a partial report, in any arrival order; the last batch
        // completes verification exactly once.
        let mut reversed = burst.clone();
        reversed.reverse();
        let (last, rest) = reversed.split_last().unwrap();
        assert!(
            deliver(&mut head, rest).is_empty(),
            "partial report must not verify"
        );
        assert!(candidate.is_verifying(), "no serving before verification");
        let outs = deliver(&mut head, std::slice::from_ref(last));
        assert_eq!(
            outs,
            vec![Output::Send {
                to: n(2),
                msg: Message::Verified {
                    epoch: 2,
                    generation: count,
                },
            }]
        );
        // A duplicate batch after completion starts no second verdict on its own.
        assert!(deliver(&mut head, &burst[..1]).is_empty());
        let Output::Send { msg, .. } = outs.into_iter().next().unwrap() else {
            unreachable!()
        };
        candidate.step(Input::Recv { from: n(1), msg });
        assert!(!candidate.is_verifying());
        assert_eq!(
            candidate.step(Input::Read {
                offset: 0,
                len: ES as usize
            }),
            vec![Output::ReadDone(Ok(vec![1; ES as usize]))]
        );
    }

    #[test]
    fn divergence_and_corruption_beyond_the_first_batch_are_detected() {
        let count = JOIN_REPORT_BATCH_MAX_EXTENTS as u64 + 40;
        let beyond = JOIN_REPORT_BATCH_MAX_EXTENTS as u64 + 10;

        // Same generation and size, different bytes in an extent past the first
        // batch: only the complete report may answer, and it must be Diverged.
        // Write the divergent byte as that extent's original write, so generation
        // and size still match the reference exactly.
        let mut divergent = ExtentStore::with_extent_size(MemBackend::new(), ES).unwrap();
        for i in 0..count {
            let byte = if i == beyond {
                0xDD
            } else {
                (i % 251) as u8 + 1
            };
            divergent
                .write(i * ES as u64, &[byte; ES as usize])
                .unwrap();
        }
        let (mut head, _candidate, burst) = join_pair(big_store(count), divergent);
        let (last, rest) = burst.split_last().unwrap();
        assert!(deliver(&mut head, rest).is_empty());
        assert_eq!(
            deliver(&mut head, std::slice::from_ref(last)),
            vec![Output::Send {
                to: n(2),
                msg: Message::Diverged {
                    epoch: 2,
                    generation: count,
                },
            }],
            "divergent extent beyond the first batch must be caught"
        );

        // A corrupt candidate extent beyond the first batch is unverifiable, so it
        // is Diverged too.
        let mut corrupt = big_store(count);
        corrupt.backend_mut().blob_mut(ExtentId(beyond)).unwrap()[0] ^= 0xFF;
        let (mut head, _candidate, burst) = join_pair(big_store(count), corrupt);
        let outs = deliver(&mut head, &burst);
        assert!(
            matches!(
                outs.as_slice(),
                [Output::Send {
                    msg: Message::Diverged { .. },
                    ..
                }]
            ),
            "corrupt candidate extent beyond the first batch: {outs:?}"
        );

        // A corrupt reference extent beyond the first batch is the reference's
        // fault, not the candidate's divergence.
        let mut bad_head = big_store(count);
        bad_head.backend_mut().blob_mut(ExtentId(beyond)).unwrap()[0] ^= 0xFF;
        let (mut head, _candidate, burst) = join_pair(bad_head, big_store(count));
        assert_eq!(
            deliver(&mut head, &burst),
            vec![Output::Fault {
                error: Error::Corrupt(ExtentId(beyond)),
            }]
        );
    }

    #[test]
    fn stale_attempt_and_epoch_batches_never_complete_a_verification() {
        let count = JOIN_REPORT_BATCH_MAX_EXTENTS as u64 + 40;

        // Fresh attempt, same epoch: the first attempt's second batch must not
        // complete the second attempt.
        let (mut head, mut candidate, first) = join_pair(big_store(count), big_store(count));
        assert_eq!(first.len(), 2);
        assert!(deliver(&mut head, &first[..1]).is_empty());
        let second: Vec<Message> = candidate
            .step(Input::Tick)
            .into_iter()
            .map(|o| match o {
                Output::Send { msg, .. } => msg,
                other => panic!("Tick while verifying must re-ask: {other:?}"),
            })
            .collect();
        assert_eq!(second.len(), 2);
        assert!(
            deliver(&mut head, &second[1..]).is_empty(),
            "second batch of the fresh attempt alone must not verify"
        );
        assert!(
            deliver(&mut head, &first[1..]).is_empty(),
            "stale attempt batch must not complete the fresh attempt"
        );
        let outs = deliver(&mut head, &second[..1]);
        assert!(
            matches!(
                outs.as_slice(),
                [Output::Send {
                    msg: Message::Verified { .. },
                    ..
                }]
            ),
            "the fresh attempt's own batches verify: {outs:?}"
        );

        // Superseded epoch: a partial epoch-2 report plus the epoch-3 report's
        // second batch must not verify; the stale batch is rejected by epoch and
        // only the epoch-3 first batch completes it.
        let (mut head, mut candidate, epoch2) = join_pair(big_store(count), big_store(count));
        assert!(deliver(&mut head, &epoch2[..1]).is_empty());
        let joined = Chain::new(vec![n(1), n(2)], 3);
        head.step(Input::Reconfigure(joined.clone()));
        let epoch3: Vec<Message> = candidate
            .step(Input::Reconfigure(joined))
            .into_iter()
            .map(|o| match o {
                Output::Send { msg, .. } => msg,
                other => panic!("reconfigure must re-ask: {other:?}"),
            })
            .collect();
        assert_eq!(epoch3.len(), 2);
        assert!(deliver(&mut head, &epoch3[1..]).is_empty());
        assert_eq!(
            deliver(&mut head, &epoch2[..1]),
            vec![Output::Rejected {
                epoch: 2,
                current: 3,
            }],
            "partial batches from the superseded epoch must not verify"
        );
        let outs = deliver(&mut head, &epoch3[..1]);
        assert!(
            matches!(
                outs.as_slice(),
                [Output::Send {
                    msg: Message::Verified { epoch: 3, .. },
                    ..
                }]
            ),
            "the current epoch's own batches verify: {outs:?}"
        );
    }

    #[test]
    fn gap_forward_requests_catch_up_once_per_tick() {
        let chain = Chain::new(vec![n(1), n(2)], 1);
        let mut r = replica(2, &chain);
        let gap = |seq| Input::Recv {
            from: n(1),
            msg: Message::Forward {
                epoch: 1,
                seq,
                offset: 0,
                data: vec![1],
            },
        };
        let catch_ups = |outs: &[Output]| {
            outs.iter()
                .filter(|o| {
                    matches!(
                        o,
                        Output::Send {
                            msg: Message::CatchUp { .. },
                            ..
                        }
                    )
                })
                .count()
        };
        // Two gap forwards in a row: only the first asks for catch-up.
        assert_eq!(catch_ups(&r.step(gap(5))), 1);
        assert_eq!(catch_ups(&r.step(gap(6))), 0);
        // A Tick re-arms the request, so a lost CatchUp is retried.
        r.step(Input::Tick);
        let outs = r.step(gap(7));
        assert_eq!(catch_ups(&outs), 1);
        assert!(outs.iter().any(|o| matches!(
            o,
            Output::Send { to, msg: Message::CatchUp { epoch: 1, report } } if *to == n(1) && report.generation == 0
        )));
    }

    /// A store holding `count` extents (extent `i` filled with byte `i + 1`), so its
    /// generation is `count`.
    fn filled_store(count: u64) -> ExtentStore<MemBackend> {
        let mut store = ExtentStore::with_extent_size(MemBackend::new(), ES).unwrap();
        for i in 0..count {
            store
                .write(i * u64::from(ES), &[(i as u8).wrapping_add(1); ES as usize])
                .unwrap();
        }
        store
    }

    #[test]
    fn tick_scrub_advances_by_budget_and_reports_the_corrupt_extent() {
        let chain = Chain::new(vec![n(1)], 1);
        let mut r = Replica::new(n(1), chain, filled_store(5));
        r.store.backend_mut().blob_mut(ExtentId(3)).unwrap()[0] ^= 0xFF;
        // Two extents per tick: the budget bounds each tick's scan exactly.
        r.set_scrub_budget_bytes(2 * u64::from(ES));
        assert!(r.step(Input::Tick).is_empty());
        assert_eq!(r.scrub_cursor(), Some(ExtentId(1)));
        assert!(r.step(Input::Tick).is_empty());
        assert_eq!(r.scrub_cursor(), Some(ExtentId(3)));
        // The third tick checks the last extent and completes the pass: exactly the
        // corrupted extent is reported, at the store generation, repair-ready.
        assert_eq!(
            r.step(Input::Tick),
            vec![Output::ScrubReport(ReplicaReport {
                node: n(1),
                generation: 5,
                // Extent i was written at generation i + 1 (filled_store).
                extent_generations: BTreeMap::from([
                    (ExtentId(0), 1),
                    (ExtentId(1), 2),
                    (ExtentId(2), 3),
                    (ExtentId(3), 4),
                    (ExtentId(4), 5),
                ]),
                corrupt: BTreeSet::from([ExtentId(3)]),
            })]
        );
        assert_eq!(r.scrub_cursor(), None, "a completed pass wraps the cursor");
        // The next tick starts a fresh pass from the beginning.
        assert!(r.step(Input::Tick).is_empty());
        assert_eq!(r.scrub_cursor(), Some(ExtentId(1)));
    }

    #[test]
    fn scrub_report_carries_per_extent_generations() {
        // Extent 0 written at generation 1, extent 1 at 2, extent 0 rewritten at 3:
        // the emitted report must carry each extent's own last-write generation, not
        // the store's overall generation (3) for both, so repair planning can compare
        // per extent. This fails if the report drops or flattens the generations.
        let chain = Chain::new(vec![n(1)], 1);
        let mut store = filled_store(2);
        store.write(0, &[9; ES as usize]).unwrap();
        store.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        let mut r = Replica::new(n(1), chain, store);
        r.set_scrub_budget_bytes(u64::MAX);
        assert_eq!(
            r.step(Input::Tick),
            vec![Output::ScrubReport(ReplicaReport {
                node: n(1),
                generation: 3,
                extent_generations: BTreeMap::from([(ExtentId(0), 3), (ExtentId(1), 2)]),
                corrupt: BTreeSet::from([ExtentId(1)]),
            })]
        );
    }

    #[test]
    fn verifying_faulted_and_standby_replicas_do_not_scrub() {
        let chain = Chain::new(vec![n(1), n(2)], 1);
        let mut store = filled_store(3);
        store.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
        // Non-empty store with a predecessor: starts verifying.
        let mut r = Replica::new(n(2), chain.clone(), store);
        assert!(r.is_verifying());
        r.set_scrub_budget_bytes(u64::MAX);
        let outs = r.step(Input::Tick);
        assert!(
            outs.iter().all(|o| matches!(
                o,
                Output::Send {
                    msg: Message::CatchUp { .. },
                    ..
                }
            )),
            "a verifying replica re-asks for verification instead of scrubbing: {outs:?}"
        );
        assert_eq!(r.scrub_cursor(), None);

        // Faulted by a Diverged verdict: terminal, no scrub, no report.
        r.step(Input::Recv {
            from: n(1),
            msg: Message::Diverged {
                epoch: 1,
                generation: 3,
            },
        });
        assert!(r.is_faulted());
        assert!(r.step(Input::Tick).is_empty());
        assert_eq!(r.scrub_cursor(), None);

        // A standby outside the chain is not a serving member either.
        let mut store = filled_store(3);
        store.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
        let mut standby = Replica::new(n(9), chain, store);
        standby.set_scrub_budget_bytes(u64::MAX);
        assert!(standby.step(Input::Tick).is_empty());
        assert_eq!(standby.scrub_cursor(), None);
    }

    #[test]
    fn scrub_budget_zero_pauses_and_sub_extent_budget_still_progresses() {
        let chain = Chain::new(vec![n(1)], 1);
        let mut r = Replica::new(n(1), chain, filled_store(3));
        r.store.backend_mut().blob_mut(ExtentId(2)).unwrap()[0] ^= 0xFF;
        // Zero budget pauses in place: no scan, no report.
        r.set_scrub_budget_bytes(0);
        assert!(r.step(Input::Tick).is_empty());
        assert_eq!(r.scrub_cursor(), None);
        // A budget below one extent still checks one extent per tick.
        r.set_scrub_budget_bytes(1);
        assert!(r.step(Input::Tick).is_empty());
        assert_eq!(r.scrub_cursor(), Some(ExtentId(0)));
        assert!(r.step(Input::Tick).is_empty());
        assert_eq!(r.scrub_cursor(), Some(ExtentId(1)));
        assert_eq!(
            r.step(Input::Tick),
            vec![Output::ScrubReport(ReplicaReport {
                node: n(1),
                generation: 3,
                extent_generations: BTreeMap::from([
                    (ExtentId(0), 1),
                    (ExtentId(1), 2),
                    (ExtentId(2), 3),
                ]),
                corrupt: BTreeSet::from([ExtentId(2)]),
            })]
        );
    }
}
