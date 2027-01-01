# Volume integration design

Status: design plus first slice (scrubbing / repair planning / locality hints in
`src/scrub.rs`), from fleetr-project/fleetr-volume#12. PLAN.md (integration repo) asks for:
Volume/VolumeClaim as API resources, a node-local extent block store with asynchronous
per-volume chain replication separate from Raft, ReadWriteMany through our own share
protocol, and a scheduler locality score. The verification bar is: killing one volume
replica node keeps the data.

What exists today: `extent.rs` (CRC-protected extents, durable metadata with dirty
tracking and crash intent records), `chain.rs` (head-to-tail chain replication, epoch
reconfiguration, catch-up by write resend or extent snapshot), `share.rs` (RWX frame
codec and server state machine). What this document adds: how a controller drives those
pieces, and the scrub/repair/locality core in `scrub.rs`. API kinds, scheduler scoring,
agent attach/mount, and on-disk backends are child Issues (below), not this slice.

## Volume lifecycle

A volume moves through `Provisioning -> Available -> Attached -> Detaching -> Available`,
with `Deleting -> Deleted` reachable from `Available`, driven by a volume controller
(fleetr-ctrl child Issue) reconciling Volume/VolumeClaim resources (fleetr-api child
Issue) against replica reports:

- **Provisioning**: the controller picks replica nodes (placement below), creates an
  empty chain at epoch 1, and waits until every replica reports generation 0 and healthy.
  A claim binds to a volume only in `Available`; binding is a CAS on the claim's
  resourceVersion so two claims never bind one volume.
- **Available**: data is durable on the chain; no Pod has it mounted. Scrubbing and
  repair run in this state too — bit rot does not wait for attachment.
- **Attached**: exactly one Pod (RWO) or several Pods through the share (RWX) may write.
  Attachment records the Pod identity and a fencing epoch; a second attach of an RWO
  volume is refused until detach completes or the old Pod's lease expires and fencing
  increments, so a partitioned old writer cannot write after a new one attaches.
- **Detaching**: writes are fenced first, then the share/head drains in-flight writes
  (a write is complete only after the tail ack, as today), then the volume returns to
  `Available`. Detach never waits for scrub/repair; those continue in `Available`.
- **Deleting**: only from `Available` with no bound claim. The controller removes the
  chain (epoch bump so stragglers reject messages), then each node drops its extents,
  then the resource is deleted. A node that is down keeps orphaned extents until it
  rejoins and sees the tombstone; deletion is not blocked on it.

## Replica placement and chain membership

Placement is the controller's decision, expressed to replicas as `Input::Reconfigure`
with a strictly higher epoch (already implemented in `chain.rs`). Rules:

- Desired replica count comes from the Volume spec (default 3, minimum 1; hypothesis:
  3 is enough for the one-node-loss bar with margin, verify by the kill-one-replica E2E
  in the controller child Issue).
- Replicas go on distinct nodes, preferring nodes that already hold a healthy current
  copy (locality, below) and otherwise the least loaded; anti-affinity beats locality.
- **Join**: a new replica starts empty (or as a prefix of the chain's history) and
  catches up from its predecessor via `CatchUp`/`Snapshot` before the epoch that
  includes it serves writes it must ack. Order matters: add as tail first so reads stay
  on a caught-up replica until the new tail is current.
- **Leave/replace**: reconfigure without the node at a higher epoch; survivors resend
  unacked writes to their new successor (implemented). Replacement is join-then-leave,
  never leave-then-join, so the replica count never dips below desired during a planned
  move. Unplanned loss is the same reconfigure driven by node-lease expiry.
- **Non-prefix joining replica**: implemented in `chain.rs` / `scrub.rs`
  (fleetr-project/fleetr-volume#19). A replica that gains a predecessor through a
  reconfigure (or recovers with a non-empty store) serves no reads, acks nothing, and
  forwards no pending writes until its predecessor verifies its join report
  (generation, size, per-extent CRCs), sent as a burst of bounded `CatchUp` batches
  (`scrub::JoinReportBatch`, at most `JOIN_REPORT_BATCH_MAX_EXTENTS` CRCs per message,
  one attempt id per burst; the predecessor accumulates a single attempt and answers
  only on the complete report), with `scrub::verify_join`: extents the
  chain changed after the candidate's generation are exempt only because the catch-up
  snapshot replaces them wholesale. A candidate ahead of the chain, or with a differing
  or corrupt non-exempt extent, is told `Diverged`, faults with `Error::Diverged`, and
  serves nothing as a member; it must be wiped and rejoined empty — never merged,
  because chain replication has a single write order and there is no merge rule for
  divergent writes. Wiping is safe only after the controller confirms the chain's tail
  holds every acked write, which the tail-ack rule already guarantees. The head has no
  predecessor to verify it in-band, so before promoting a replica to head the
  controller must run `verify_join` itself against the current tail's report.

## Scrubbing

Every replica continuously re-verifies its stored extents (`scrub::scan_batch`):

- Cadence: each serving replica drives its own pass from `Input::Tick`
  (fleetr-project/fleetr-volume#29): a per-tick byte budget
  (`chain::DEFAULT_SCRUB_BUDGET_BYTES`, one 1 MiB extent per tick by default,
  configurable per replica, zero pauses without losing position) bounds each tick's
  scan, and a completed pass emits `chain::Output::ScrubReport` for the controller to
  feed to `plan_repairs`. Verifying, faulted, and standby replicas do not scrub.
  Hypothesis: one full pass per replica per day at 1 MiB extents is cheap enough — a
  once-per-second tick at the default budget covers ~86 GiB/day; verify against real
  disk throughput once an on-disk backend exists. Cross-replica repair scheduling
  exists in this crate (`scrub::RepairScheduler`, below), as does the
  extent-fetch protocol core (`fetch::FetchRequester` / `fetch::respond`)
  and the sans-IO `coordinator::RepairCoordinator` composing both; only
  the transport carrying its messages and the volume controller routing
  them remain controller wiring.
- Only stored extents are checked; never-written extents read as zeros and have no bytes
  to rot. The metadata record is CRC-checked on open already (`Error::CorruptMeta`).
- On CRC mismatch the extent is reported corrupt in the replica's `ReplicaReport` and
  is never served: reads already fail with `Error::Corrupt` instead of returning wrong
  bytes. A corrupt tail must be reconfigured out of the read path (or reads redirected)
  until repaired — that wiring is a controller child Issue; the planner below is the
  decision core it will call.

## Repair

`scrub::plan_repairs` turns replica reports into actions; `scrub::apply_repair` executes
one copy between stores. Triggers: a scrub report with corrupt extents, a replica
rejoining behind, or an operator request. Safety rules (implemented and tested):

- A corrupt extent is never a repair source, and the source payload is CRC-verified on
  read, so a source that rots between planning and copying fails the repair and leaves
  the target unchanged.
- A source's generation for the corrupt extent itself must be at least as new as the
  target's generation for that extent. Each `ReplicaReport` carries the per-extent
  generations from the store's dirty map (one entry per stored extent; a never-written
  extent is generation 0), so a replica that lags overall but is current for the
  corrupt extent is a usable source, while a replica ahead overall but behind on that
  extent is not: repairing from a stale copy could overwrite newer data, so the extent
  is reported `unrepairable` for now and becomes repairable after catch-up. The report
  cannot be trimmed to the corrupt extents alone, because a healthy replica reports
  without knowing which extents are corrupt elsewhere; hypothesis: one entry per
  stored extent is acceptable while the report stays controller-local plain data, and
  a wire format for it would need batching like the join report.
- Source choice is deterministic (newest extent generation, lowest node id on ties), so
  any coordinator recomputing from the same reports plans the same repairs — no
  split-brain double repair beyond harmless duplicate copies of identical bytes.
- Rate limiting is the caller's `limit` per plan; excess repairs are counted as
  `deferred`, never dropped silently, and unrepairable extents are always listed so a
  human sees data that exists on no healthy replica.
- Cadence is `scrub::RepairScheduler` (sans-IO, caller-supplied logical time): it
  holds the latest report per replica, drops and counts reports older than a
  configured age so nothing is ever planned from stale reports, emits at most a
  configured number of repairs per tick (excess deferred to later ticks, in-flight
  and succeeded repairs not repeated), and backs a failed or unrepairable
  (target, extent) off exponentially with a cap before re-emitting or re-surfacing
  it. A fresh report showing an extent healthy clears its backoff. Executing a
  batch is the extent-fetch protocol below; feeding reports in and reporting
  outcomes back is the coordinator's job, and wiring it to a transport is the
  remaining controller work.
- Executing a batch is `fetch::FetchRequester` (sans-IO, caller-supplied
  logical time): it takes a `RepairBatch` with each source's planned extent
  generation, emits `FetchRequest`s (source, extent, expected generation)
  with a bounded number in flight, and consumes `FetchResponse`s. The
  source answers with `fetch::respond` from its local store: a
  CRC-verified payload, or a typed refusal (wrong node, extent absent,
  generation mismatch, corrupt — a corrupt extent is never served). The
  requester re-verifies the payload CRC before emitting a `FetchInstall`,
  rejects a response naming the wrong source/extent/generation (the repair
  stays outstanding for its timeout retry, bounded, then fails), and
  ignores and counts duplicate or late responses so nothing installs
  twice. A refusal fails the repair at once so the scheduler backs it off
  and a later plan can pick another source.
- Driving both is `coordinator::RepairCoordinator` (sans-IO,
  caller-supplied logical time): feed replica reports in, tick it, send
  the emitted fetch requests over the transport, feed responses back,
  apply each install to its target with `install_repaired`, and confirm
  the install result. The coordinator resolves each repair's expected
  generation from the source's latest report and records every terminal
  outcome back into the scheduler exactly once — install success, install
  failure, refusal, and timeout-exhausted — so the controller cannot
  forget or double-report one; outcomes are surfaced in its step for
  observability, already recorded. Unrepairable extents are surfaced from
  the scheduler batch (which already starts their backoff). What the
  controller still owns: the sockets/serialisation, routing requests to
  sources and installs to targets, and ticking the coordinator.
- Repair installs at the target's own generation and size: it restores bytes without
  moving the write sequence, so chain ordering and ack accounting are unaffected.

## Locality hints

`scrub::locality_hints` is what this crate exposes to the scheduler: per replica, its
node, lag behind the newest replica, and health, with a deterministic score (healthy
current = 100, minus one per write of lag to a floor of 1, corrupt = 0). It is plain
data with no scheduler dependency; fleetr-sched decides how much the score weighs
against CPU/memory pressure (child Issue there). A corrupt replica scoring 0 means it
is never preferred, but a Pod may still be placed there if nothing else fits — the
volume remains readable from the other replicas through the share.

## RWX share hardening

`chain::Output::Redirect` carries the originating write's token (`None` for a read,
whose input has no token and which the tail answers in order), so `share.rs` fails
exactly the redirected write and leaves other pipelined writes in flight. A test
covers a redirect naming the older of two in-flight writes while the later one still
completes. `WriteFailed` and `WriteRejected` already carry their write's token.

## Failure semantics

- **One replica node killed**: the chain reconfigures at a higher epoch without it;
  every acked write is on the tail and therefore on at least one survivor (writes ack
  only after the tail applies them), reads continue from the new tail, and a replacement
  replica joins and catches up. This is the PLAN.md verification bar; the controller
  child Issue must demonstrate it end to end, not just in the simulator.
- **Bit rot on one replica**: scrub detects it, reads of that extent fail loudly rather
  than serving wrong bytes, repair copies from a healthy current replica.
- **Bit rot on all replicas of an extent**: reported `unrepairable`; the volume is
  degraded and a human decides (restore from backup/snapshot). Never fabricate zeros.
- **Partition**: epoch fencing rejects stale-epoch messages; a partitioned head cannot
  ack writes (no tail ack), so no write is ever acked on both sides.
- **Controller down**: existing chains keep serving; only placement, repair scheduling,
  and lifecycle transitions pause. Scrubbing continues locally and reports queue up.

## Child issues

Proposed, in dependency order. Cross-repo children are listed for the planner; this
slice implements none of them.

1. fleetr-volume: correlate `chain::Output::Redirect` with a request token and fix
   pipelined share writes. Depends on: none.
2. fleetr-api: Volume/VolumeClaim kinds, validation, claim binding CAS. Depends on: none.
3. fleetr-ctrl: volume controller — lifecycle, placement, join/leave/replace,
   scrub-report intake, repair scheduling with rate limits, kill-one-replica E2E.
   Depends on: 2. (The wipe-and-rejoin guard it relies on is implemented, see
   "Non-prefix joining replica" above.)
4. fleetr-sched: fold locality hint scores into Pod scoring. Depends on: this Issue
   (hint types), 3 (reports reach the scheduler).
5. fleetr-agent: on-disk extent backend, attach/mount, scrub batch driving with a byte
   budget, replica report publication. Depends on: 2, 3.
6. fleetr (integration): wire volume controller + agent + share into the binary;
   examples/shop.k on a real volume. Depends on: 3, 5.
