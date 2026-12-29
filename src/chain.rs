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
//! The state machine never touches sockets, files or clocks: the caller feeds [`Input`]s,
//! delivers the returned [`Output::Send`]s, and calls [`Input::Tick`] to drive retransmission.

use crate::extent::{Backend, Error, ExtentId, ExtentStore};
use std::collections::BTreeMap;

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
    /// Successor -> predecessor: "my generation is `generation`; bring me up to date".
    CatchUp { epoch: u64, generation: u64 },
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
    /// Applying a replicated write or snapshot failed locally; this replica stops making
    /// progress until an operator replaces it.
    // shortcut: no automatic replica repair is wired into the replica yet; the scrub/repair
    // planner lives in crate::scrub (docs/volume-integration.md), revisit when the volume
    // controller drives it.
    Fault {
        error: Error,
    },
}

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
}

impl<B: Backend> Replica<B> {
    /// Creates a replica. `chain` may not contain `id` yet: such a replica is a standby that
    /// joins when a [`Input::Reconfigure`] adds it.
    // shortcut: a joining replica must be empty or a prefix of the chain's history; a replica
    // that applied writes the chain never saw would be silently kept divergent. Revisit with
    // scrubbing (compare extent CRCs) when replicas can rejoin after a crash.
    pub fn new(id: NodeId, chain: Chain, store: ExtentStore<B>) -> Self {
        Self {
            id,
            chain,
            store,
            pending: BTreeMap::new(),
            acked: 0,
            catch_up_sent: false,
        }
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
                if self.is_tail() {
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
                self.resend_pending(0, &mut out);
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

    fn recv(&mut self, from: NodeId, msg: Message, out: &mut Vec<Output>) {
        let (epoch, from_pred) = match &msg {
            Message::Forward { epoch, .. } | Message::Snapshot { epoch, .. } => (*epoch, true),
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
            Message::CatchUp { generation, .. } => self.on_catch_up(from, generation, out),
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
        if seq > generation + 1 {
            // A gap: a lost or reordered message, or a lost `CatchUp`/`Snapshot`. Drop it and ask
            // the sender to catch us up, at most once per Tick so a burst of gap forwards cannot
            // trigger a burst of snapshots. The next Tick re-arms the request if it was lost.
            if !self.catch_up_sent {
                self.catch_up_sent = true;
                out.push(self.send(from, Message::CatchUp { epoch, generation }));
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

    fn on_catch_up(&mut self, from: NodeId, theirs: u64, out: &mut Vec<Output>) {
        let ours = self.store.generation();
        if theirs > ours {
            // The requester is ahead of us: divergent history, nothing safe to send.
            self.reject(self.chain.epoch, out);
            return;
        }
        let covered = (theirs + 1..=ours).all(|s| self.pending.contains_key(&s));
        if !covered {
            let mut extents = Vec::new();
            for id in self.store.dirty_since(theirs) {
                match self.store.read_extent(id) {
                    Ok(payload) => extents.push((id, payload)),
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
    }

    fn reconfigure(&mut self, chain: Chain, out: &mut Vec<Output>) {
        if chain.epoch <= self.chain.epoch {
            self.reject(chain.epoch, out);
            return;
        }
        self.chain = chain;
        if self.chain.position(self.id).is_none() {
            self.pending.clear();
            return;
        }
        if self.is_tail() {
            // Everything this replica applied is now, by definition, applied by the tail.
            let generation = self.store.generation();
            self.complete_up_to(generation, out);
            self.acked = generation;
            if let Some(prev) = self.chain.predecessor(self.id) {
                out.push(self.send(
                    prev,
                    Message::Ack {
                        epoch: self.chain.epoch,
                        seq: generation,
                    },
                ));
            }
        } else {
            self.resend_pending(0, out);
        }
        if let Some(prev) = self.chain.predecessor(self.id) {
            out.push(self.send(
                prev,
                Message::CatchUp {
                    epoch: self.chain.epoch,
                    generation: self.store.generation(),
                },
            ));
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
                    return;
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
            Output::Send { to, msg: Message::CatchUp { generation: 0, epoch: 1 } } if *to == n(1)
        )));
    }
}
