//! Chain replication of one volume on the `fleetr_sim::Sim` harness: three replicas behind a
//! lossy, duplicating, reordering network, one crash + restart of a non-head replica, and a
//! `Reconfigure` that drops a replica which stays down. Every write acked to the client must be
//! readable from the final tail, and a replayed seed must produce an identical trace.

use fleetr_sim::{Event, Faults, Input, Node, NodeId, Sim, Time};
use fleetr_volume::chain::{
    Chain, Input as ChainInput, Message, NodeId as ReplicaId, Output, Replica,
};
use fleetr_volume::extent::{Backend, ExtentId, ExtentStore, MemBackend};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

const N: usize = 3;
const SEEDS: u64 = 250;
/// Small extents so that most writes straddle an extent boundary.
const EXTENT_SIZE: u32 = 16;
/// Address space the workload writes into: a few extents, so writes overlap often.
const SPACE: u64 = 64;
const WORKLOAD_TICKS: u64 = 320;
const SETTLE_TICKS: u64 = 400;

/// The persisted extent blobs of one replica; shared with the host so that they survive a crash.
#[derive(Clone, Default)]
struct Disk(Rc<RefCell<MemBackend>>);

impl Backend for Disk {
    fn read(&self, id: ExtentId) -> Option<Vec<u8>> {
        self.0.borrow().read(id)
    }
    fn write(&mut self, id: ExtentId, bytes: Vec<u8>) {
        self.0.borrow_mut().write(id, bytes)
    }
    fn list(&self) -> Vec<ExtentId> {
        self.0.borrow().list()
    }
    fn read_meta(&self) -> Option<Vec<u8>> {
        self.0.borrow().read_meta()
    }
    fn write_meta(&mut self, bytes: Vec<u8>) {
        self.0.borrow_mut().write_meta(bytes)
    }
    fn read_meta_deltas(&self) -> Vec<u8> {
        self.0.borrow().read_meta_deltas()
    }
    fn append_meta_delta(&mut self, bytes: Vec<u8>) {
        self.0.borrow_mut().append_meta_delta(bytes)
    }
    fn truncate_meta_deltas(&mut self, len: usize) {
        self.0.borrow_mut().truncate_meta_deltas(len)
    }
}

/// What the client observes, shared by all wrappers (outputs other than `Send`).
#[derive(Default)]
struct ClientLog {
    /// `(token, seq)` of every `WriteComplete` carrying a token, in arrival order.
    acks: Vec<(u64, u64)>,
    /// `(seq)` of completions that lost their token (write entered at a previous head).
    tokenless: Vec<u64>,
    /// Every other non-send output, formatted, for fault reporting.
    other: Vec<String>,
    reads: Vec<Result<Vec<u8>, String>>,
}

/// Test-local wrapper that lets the simulator drive a [`Replica`].
struct VolNode {
    replica: Replica<Disk>,
    disk: Disk,
    /// The membership the coordinator last installed here; persisted by the host like a config
    /// file, so a restarted replica starts from it and learns newer chains via `Reconfigure`.
    chain: Rc<RefCell<Chain>>,
    log: Rc<RefCell<ClientLog>>,
}

impl VolNode {
    fn new(id: usize, chain: Chain, log: Rc<RefCell<ClientLog>>) -> Self {
        let disk = Disk::default();
        let store = ExtentStore::with_extent_size(disk.clone(), EXTENT_SIZE).unwrap();
        VolNode {
            replica: Replica::new(ReplicaId(id as u64), chain.clone(), store),
            disk,
            chain: Rc::new(RefCell::new(chain)),
            log,
        }
    }

    fn apply(&mut self, input: ChainInput) -> Vec<(NodeId, Message)> {
        if let ChainInput::Reconfigure(c) = &input {
            if c.epoch > self.chain.borrow().epoch {
                *self.chain.borrow_mut() = c.clone();
            }
        }
        let mut sends = Vec::new();
        for o in self.replica.step(input) {
            match o {
                Output::Send { to, msg } => sends.push((to.0 as NodeId, msg)),
                Output::WriteComplete {
                    seq,
                    token: Some(t),
                } => self.log.borrow_mut().acks.push((t, seq)),
                Output::WriteComplete { seq, token: None } => {
                    self.log.borrow_mut().tokenless.push(seq)
                }
                Output::ReadDone(r) => self
                    .log
                    .borrow_mut()
                    .reads
                    .push(r.map_err(|e| format!("{e:?}"))),
                // Stale-epoch traffic after a reconfiguration is rejected by design.
                Output::Rejected { .. } => {}
                // Serving replicas scrub on Tick; this harness injects no bit rot, so
                // every completed pass must report healthy. A corrupt finding here
                // would mean replication itself damaged an extent.
                Output::ScrubReport(report) => {
                    assert!(
                        report.is_healthy(),
                        "scrub found corruption without injected bit rot: {report:?}"
                    );
                }
                other => self.log.borrow_mut().other.push(format!("{other:?}")),
            }
        }
        sends
    }
}

impl Node for VolNode {
    type Msg = Message;
    type Cmd = ChainInput;

    fn handle(&mut self, _now: Time, input: Input<Message, ChainInput>) -> Vec<(NodeId, Message)> {
        match input {
            Input::Message { from, msg } => self.apply(ChainInput::Recv {
                from: ReplicaId(from as u64),
                msg,
            }),
            Input::Tick => self.apply(ChainInput::Tick),
            Input::Command(c) => self.apply(c),
        }
    }

    /// A crash keeps the extent blobs and the installed membership, nothing else.
    fn recover(&self) -> Self {
        let chain = self.chain.borrow().clone();
        let store = ExtentStore::with_extent_size(self.disk.clone(), EXTENT_SIZE).unwrap();
        VolNode {
            replica: Replica::new(self.replica.id(), chain, store),
            disk: self.disk.clone(),
            chain: self.chain.clone(),
            log: self.log.clone(),
        }
    }
}

fn chain(nodes: &[usize], epoch: u64) -> Chain {
    Chain::new(nodes.iter().map(|&n| ReplicaId(n as u64)).collect(), epoch)
}

/// Delivers the coordinator's new chain to every live member.
fn reconfigure(sim: &mut Sim<VolNode>, c: &Chain) {
    for n in &c.nodes {
        sim.command(n.0 as usize, ChainInput::Reconfigure(c.clone()));
    }
}

/// Checks, at the moment write `token` is acked, that the tail serves it. The head applies
/// writes in token order, so the tail may already have applied later writes too: each byte must
/// equal the byte of the latest write with a token >= `token` that covers it, for some prefix of
/// those writes. Stale bytes (an older write, or zeros) are always a violation.
fn assert_tail_holds(
    seed: u64,
    sim: &Sim<VolNode>,
    tail: usize,
    token: u64,
    issued: &BTreeMap<u64, (u64, Vec<u8>)>,
) {
    let (offset, data) = &issued[&token];
    let got = sim
        .node(tail)
        .replica
        .store()
        .read(*offset, data.len())
        .unwrap_or_else(|e| panic!("seed {seed}: tail cannot read acked write {token}: {e:?}"));
    for (i, byte) in got.iter().enumerate() {
        let pos = offset + i as u64;
        let allowed = issued.range(token..).any(|(_, (o, d))| {
            pos >= *o && pos < *o + d.len() as u64 && d[(pos - *o) as usize] == *byte
        });
        assert!(
            allowed,
            "seed {seed}: acked write {token} is not readable from tail {tail} at byte {pos}"
        );
    }
}

/// Everything a run produces that a replay must reproduce.
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    trace: Vec<(Time, Event)>,
    acks: Vec<(u64, u64)>,
    image: Vec<u8>,
}

struct RunReport {
    outcome: Outcome,
    issued: usize,
    snapshots: usize,
    stats: fleetr_sim::Stats,
}

/// Runs one seed and asserts the safety properties; returns what a replay must reproduce.
fn run(seed: u64) -> RunReport {
    let log = Rc::new(RefCell::new(ClientLog::default()));
    let initial = chain(&[0, 1, 2], 1);
    let nodes = (0..N)
        .map(|i| VolNode::new(i, initial.clone(), log.clone()))
        .collect();
    let faults = Faults {
        drop: 120,
        duplicate: 60,
        max_delay: 4,
        ..Faults::NONE
    };
    let mut sim = Sim::new(nodes, seed, faults);

    // Fault schedule, drawn from the run's own RNG so a seed replays it.
    let v1 = 1 + sim.rng().below(2) as usize;
    let crash1 = 20 + sim.rng().below(80);
    let down1 = 3 + sim.rng().below(30);
    let v2 = 1 + sim.rng().below(2) as usize;
    let crash2 = 160 + sim.rng().below(80);
    let reconf_lag = sim.rng().below(6);
    let survivors: Vec<usize> = (0..N).filter(|&i| i != v2).collect();
    let mut epoch = 1;
    // Members the coordinator currently believes in.
    let mut members: Vec<usize> = (0..N).collect();

    // The client writes through the head; the head is never the replica that is lost.
    let mut issued: BTreeMap<u64, (u64, Vec<u8>)> = BTreeMap::new();
    let mut next_token = 0u64;
    let mut checked = 0;
    let mut pending_reconf: Option<(u64, Chain)> = None;
    for t in 0..WORKLOAD_TICKS {
        if t == crash1 {
            sim.crash(v1);
        }
        if t == crash1 + down1 {
            sim.restart(v1);
            // The coordinator notices the rejoin and bumps the epoch with the same members.
            epoch += 1;
            reconfigure(&mut sim, &chain(&members, epoch));
        }
        if t == crash2 {
            sim.crash(v2);
            epoch += 1;
            members = survivors.clone();
            pending_reconf = Some((t + reconf_lag, chain(&members, epoch)));
        }
        if let Some((at, c)) = &pending_reconf {
            if t >= *at {
                reconfigure(&mut sim, &c.clone());
                pending_reconf = None;
            }
        }
        if sim.rng().chance(400) {
            let offset = sim.rng().below(SPACE - 1);
            let len = 1 + sim.rng().below((SPACE - offset).min(24));
            let data: Vec<u8> = (0..len).map(|_| sim.rng().below(256) as u8).collect();
            let token = next_token;
            if sim.command(
                0,
                ChainInput::ClientWrite {
                    token,
                    offset,
                    data: data.clone(),
                },
            ) {
                issued.insert(token, (offset, data));
                next_token += 1;
            }
        }
        sim.step();
        // The moment the client learns of an ack, the tail must already hold the write.
        let fresh: Vec<(u64, u64)> = log.borrow().acks[checked..].to_vec();
        checked += fresh.len();
        let tail_now = *members.last().unwrap();
        if sim.is_up(tail_now) {
            for (token, _) in fresh {
                assert_tail_holds(seed, &sim, tail_now, token, &issued);
            }
        }
    }
    // The coordinator's final chain may not have been delivered if v2 == v1's window; ensure it.
    if let Some((_, c)) = pending_reconf.take() {
        reconfigure(&mut sim, &c);
    }

    // Settle on a reliable network so that every accepted write can finish. One last epoch bump
    // starts a catch-up that cannot be lost.
    sim.faults = Faults::NONE;
    epoch += 1;
    reconfigure(&mut sim, &chain(&members, epoch));
    sim.run(SETTLE_TICKS);

    let tail = *survivors.last().unwrap();
    let high = issued
        .values()
        .map(|(o, d)| *o as usize + d.len())
        .max()
        .unwrap_or(0);
    // The volume's size is the high-water mark of everything applied, so read exactly that.
    sim.command(
        tail,
        ChainInput::Read {
            offset: 0,
            len: high,
        },
    );

    let log = log.borrow();
    assert!(
        log.other.is_empty(),
        "seed {seed}: unexpected outputs {:?}",
        log.other
    );
    assert!(
        log.tokenless.is_empty(),
        "seed {seed}: head never changes, so every ack carries its token: {:?}",
        log.tokenless
    );

    // No write is acked with two different outcomes, and no two writes share a sequence number.
    let mut seq_of: BTreeMap<u64, u64> = BTreeMap::new();
    let mut token_of: BTreeMap<u64, u64> = BTreeMap::new();
    for &(token, seq) in &log.acks {
        assert!(
            issued.contains_key(&token),
            "seed {seed}: ack for unknown token {token}"
        );
        assert_eq!(
            *seq_of.entry(token).or_insert(seq),
            seq,
            "seed {seed}: token {token} acked with two sequence numbers"
        );
        assert_eq!(
            *token_of.entry(seq).or_insert(token),
            token,
            "seed {seed}: sequence {seq} acked for two tokens"
        );
    }

    // Every accepted write finishes once the network is reliable.
    assert_eq!(
        seq_of.len(),
        issued.len(),
        "seed {seed}: unacked writes after settling: {:?}",
        issued
            .keys()
            .filter(|t| !seq_of.contains_key(t))
            .collect::<Vec<_>>()
    );

    // Replay the acked writes in chain order: later acked writes to the same range win.
    let mut by_seq: Vec<(u64, u64)> = seq_of.iter().map(|(&t, &s)| (s, t)).collect();
    by_seq.sort();
    let mut expect = vec![0u8; high];
    for (_, token) in by_seq {
        let (offset, data) = &issued[&token];
        expect[*offset as usize..*offset as usize + data.len()].copy_from_slice(data);
    }

    // The final tail serves the acked values, both through the replica and straight off its store.
    let image = match log.reads.last() {
        Some(Ok(bytes)) => bytes.clone(),
        other => panic!("seed {seed}: tail read failed: {other:?}"),
    };
    assert_eq!(
        image, expect,
        "seed {seed}: tail image differs from the acked writes"
    );
    let direct = sim.node(tail).replica.store().read(0, high).unwrap();
    assert_eq!(direct, expect, "seed {seed}: tail store differs");

    let snapshots = sim
        .trace()
        .iter()
        .filter(|(_, e)| matches!(e, Event::Send { msg, .. } if msg.starts_with("Snapshot")))
        .count();
    RunReport {
        outcome: Outcome {
            trace: sim.trace().to_vec(),
            acks: log.acks.clone(),
            image,
        },
        issued: issued.len(),
        snapshots,
        stats: sim.stats(),
    }
}

#[test]
fn acked_writes_survive_a_replica_loss_across_seeds() {
    let (mut crashes, mut restarts, mut dropped, mut duplicated, mut reordered) = (0, 0, 0, 0, 0);
    let (mut snapshots, mut writes) = (0, 0);
    for seed in 0..SEEDS {
        let r = run(seed);
        assert!(
            r.issued > 20,
            "seed {seed}: workload too small ({})",
            r.issued
        );
        crashes += r.stats.crashes;
        restarts += r.stats.restarts;
        dropped += r.stats.dropped;
        duplicated += r.stats.duplicated;
        reordered += r.stats.reordered;
        snapshots += r.snapshots;
        writes += r.issued;
    }
    // Guard against a vacuous pass: every fault kind and the snapshot catch-up path ran.
    assert!(
        crashes >= 2 * SEEDS && restarts >= SEEDS,
        "{crashes} {restarts}"
    );
    assert!(dropped > 0 && duplicated > 0 && reordered > 0);
    assert!(snapshots > 0, "no seed exercised snapshot catch-up");
    assert!(writes > 0);
}

#[test]
fn a_replayed_seed_reproduces_the_trace() {
    for seed in [0, 1, 7, 42, 199] {
        let a = run(seed).outcome;
        let b = run(seed).outcome;
        assert_eq!(a, b, "seed {seed} did not replay identically");
    }
    assert_ne!(
        run(1).outcome.trace,
        run(2).outcome.trace,
        "seeds must differ"
    );
}
