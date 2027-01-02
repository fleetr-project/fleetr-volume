//! Sans-IO extent-fetch protocol for cross-replica repair: the state machines
//! on both ends of the copy [`crate::scrub::RepairScheduler`] schedules.
//!
//! The scheduler decides *which* repairs run; this module decides how one
//! repair's bytes move. [`FetchRequester`] takes repairs (one at a time or a
//! whole [`RepairBatch`]), emits [`FetchRequest`]s with a bounded number in
//! flight, and consumes [`FetchResponse`]s; [`respond`] is the source-side
//! helper that answers a request from a local [`ExtentStore`]. No sockets,
//! threads, or clocks: messages are plain data the caller's shell carries
//! over any transport — [`encode_request`]/[`decode_request`] and
//! [`encode_response`]/[`decode_response`] are the checked, versioned wire
//! codec for them — and caller-supplied logical time drives timeouts.
//!
//! Safety, mirroring the repair rules in [`crate::scrub`]:
//!
//! * a corrupt extent is never served: [`respond`] refuses it, and the
//!   requester only emits a [`FetchInstall`] after re-verifying the payload
//!   CRC itself, so bytes corrupted in transit are never installed either;
//! * a response naming the wrong source, extent, or generation is rejected
//!   and the repair stays outstanding until its timeout retry (or fails when
//!   retries run out) — it is never installed;
//! * a duplicate or late response for a repair that already produced its
//!   install (or already finished) is ignored and counted, never installed
//!   twice;
//! * a typed refusal (extent absent, generation mismatch, corrupt, wrong
//!   node) fails the repair at once instead of retrying the same source:
//!   the outcome maps onto [`RepairResult::Failed`], so the scheduler backs
//!   the repair off and a later plan can pick another source.
//!
//! The caller owns the actual install: a [`FetchInstall`] is applied to the
//! target store with [`ExtentStore::install_repaired`] (restoring bytes
//! without moving the write sequence) and the result reported back through
//! [`FetchRequester::record_install`], which produces the per-repair
//! [`FetchOutcome`] to feed to `RepairScheduler::record_result`.

use crate::chain::NodeId;
use crate::extent::{crc32, Backend, Error, ExtentId, ExtentStore, MAX_READ_LEN};
use crate::scrub::{Repair, RepairBatch, RepairResult};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// How many finished request ids the requester remembers so a duplicate
/// response is counted as a duplicate rather than unknown. Older ids are
/// forgotten; a response naming one is then counted unknown and still never
/// installed, because no outstanding repair matches it.
const REMEMBERED_FINISHED: usize = 1024;

/// Configuration for [`FetchRequester`]. Times are caller-supplied logical
/// ticks in whatever unit the caller ticks in; the requester never reads a
/// clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchConfig {
    /// Maximum fetch requests awaiting a response at once. Further submitted
    /// repairs queue in submission order and are emitted as slots free.
    /// Zero is clamped to one, so a misconfiguration slows repair instead
    /// of stalling it forever.
    pub max_in_flight: usize,
    /// Logical ticks a request may await its response before
    /// [`FetchRequester::tick`] re-emits it. A request sent at `t` expires
    /// on the first tick at or after `t + timeout`.
    pub timeout: u64,
    /// Re-emissions after a timeout before the repair is reported failed.
    /// Zero means a single attempt: the first timeout fails the repair.
    pub max_retries: u32,
}

/// One fetch request, as plain data for the caller's transport. `id`
/// identifies the repair across retries (a retry reuses the id, so a late
/// response to an earlier attempt is still acceptable); `attempt` counts
/// emissions of this request, starting at 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchRequest {
    pub id: u64,
    /// Node that must answer (the repair's source).
    pub source: NodeId,
    /// Node the extent will be installed into (the repair's target).
    pub target: NodeId,
    pub extent: ExtentId,
    /// The source's generation for this extent when the repair was planned.
    /// The responder serves the extent only at exactly this generation, so
    /// a source rewritten since planning is refused and re-planned rather
    /// than silently installing different bytes than were planned.
    pub expected_generation: u64,
    pub attempt: u32,
}

/// Why a responder refused to serve an extent. Every refusal fails the
/// repair immediately (see the module docs); none of them carries a payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchRefusal {
    /// The request reached a node other than the repair's source.
    WrongNode { expected: NodeId, actual: NodeId },
    /// The source does not store this extent. A never-written extent is
    /// refused rather than served as zeros: repair restores bytes the
    /// target already accounts for, and a source with no stored copy
    /// cannot vouch for them.
    Absent,
    /// The source's generation for the extent is not the planned one.
    GenerationMismatch { expected: u64, actual: u64 },
    /// The stored extent's CRC does not verify. A corrupt extent is never
    /// served.
    Corrupt,
}

/// A responder's answer to a [`FetchRequest`], as plain data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchResponse {
    /// The verified payload. `crc` is `crc32(payload)` as computed by the
    /// responder; the requester re-verifies it before emitting an install,
    /// so corruption in transit is caught at the receiving end too.
    Payload {
        id: u64,
        source: NodeId,
        extent: ExtentId,
        generation: u64,
        payload: Vec<u8>,
        crc: u32,
    },
    /// The source would not serve the extent; see [`FetchRefusal`].
    Refused {
        id: u64,
        source: NodeId,
        extent: ExtentId,
        reason: FetchRefusal,
    },
}

impl FetchResponse {
    fn id(&self) -> u64 {
        match self {
            FetchResponse::Payload { id, .. } | FetchResponse::Refused { id, .. } => *id,
        }
    }

    fn source(&self) -> NodeId {
        match self {
            FetchResponse::Payload { source, .. } | FetchResponse::Refused { source, .. } => {
                *source
            }
        }
    }

    fn extent(&self) -> ExtentId {
        match self {
            FetchResponse::Payload { extent, .. } | FetchResponse::Refused { extent, .. } => {
                *extent
            }
        }
    }
}

/// Largest payload [`encode_response`] will carry and [`decode_response`]
/// will accept: one extent, bounded by the store's single-read ceiling
/// ([`MAX_READ_LEN`]) so a decoded payload never materialises more than the
/// store itself would hand out in one read. A store configured with a
/// larger extent size cannot ship that extent through this codec; encoding
/// such a response is [`FetchCodecError::PayloadTooLarge`], never a
/// truncation.
pub const MAX_FETCH_PAYLOAD: usize = MAX_READ_LEN;

/// Why encoding or decoding a fetch message failed. Every variant is a
/// rejection of the bytes (or, for encoding, of the message), never a
/// partially decoded message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchCodecError {
    /// The first four bytes are not the fetch magic.
    BadMagic,
    /// A fetch message of a version this codec does not speak.
    UnsupportedVersion(u8),
    /// The kind byte names no fetch message.
    UnknownKind(u8),
    /// A well-formed fetch message of the other kind: a response fed to
    /// [`decode_request`] or a request fed to [`decode_response`].
    UnexpectedKind { expected: u8, actual: u8 },
    /// The input ends before the message its header declares.
    Truncated,
    /// Bytes follow the end of the message. The codec carries exactly one
    /// message; framing a stream into messages is the caller's job.
    TrailingBytes,
    /// A payload (declared on decode, actual on encode) longer than
    /// [`MAX_FETCH_PAYLOAD`]. Checked before any allocation sized by the
    /// declared length.
    PayloadTooLarge { len: u64, max: u64 },
    /// The refusal tag names no [`FetchRefusal`] variant.
    UnknownRefusalTag(u8),
}

impl std::fmt::Display for FetchCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FetchCodecError::BadMagic => write!(f, "not a fetch message (bad magic)"),
            FetchCodecError::UnsupportedVersion(v) => {
                write!(f, "unsupported fetch message version {v}")
            }
            FetchCodecError::UnknownKind(k) => write!(f, "unknown fetch message kind {k}"),
            FetchCodecError::UnexpectedKind { expected, actual } => {
                write!(f, "expected fetch kind {expected}, got kind {actual}")
            }
            FetchCodecError::Truncated => write!(f, "truncated fetch message"),
            FetchCodecError::TrailingBytes => write!(f, "trailing bytes after fetch message"),
            FetchCodecError::PayloadTooLarge { len, max } => {
                write!(f, "fetch payload of {len} bytes exceeds the {max}-byte cap")
            }
            FetchCodecError::UnknownRefusalTag(t) => write!(f, "unknown fetch refusal tag {t}"),
        }
    }
}

impl std::error::Error for FetchCodecError {}

// Wire format, version 1. All integers little-endian, following the
// hand-rolled records in `crate::extent`:
//
//   magic "FXFT" (4) | version u8 = 1 | kind u8 | fixed fields...
//   kind 1 (request):  id, source, target, extent, expected_generation
//                      (u64 each), attempt u32
//   kind 2 (payload):  id, source, extent, generation (u64 each),
//                      crc u32, payload_len u32, payload bytes
//   kind 3 (refused):  id, source, extent (u64 each), refusal tag u8,
//                      then per tag: 1 WrongNode { expected, actual }
//                      (u64 each), 2 Absent, 3 GenerationMismatch
//                      { expected, actual } (u64 each), 4 Corrupt
//
// Exactly one message per buffer: no stream framing (the caller frames),
// and trailing bytes are an error. The payload CRC is carried as-is; the
// codec does not verify it, so [`FetchRequester`]'s re-verification stays
// the check that catches corruption in transit.
const FETCH_MAGIC: &[u8; 4] = b"FXFT";
const FETCH_VERSION: u8 = 1;
const KIND_REQUEST: u8 = 1;
const KIND_PAYLOAD: u8 = 2;
const KIND_REFUSED: u8 = 3;
const TAG_WRONG_NODE: u8 = 1;
const TAG_ABSENT: u8 = 2;
const TAG_GENERATION_MISMATCH: u8 = 3;
const TAG_CORRUPT: u8 = 4;

fn header(kind: u8) -> Vec<u8> {
    let mut v = Vec::with_capacity(6);
    v.extend_from_slice(FETCH_MAGIC);
    v.push(FETCH_VERSION);
    v.push(kind);
    v
}

/// Encodes one request as checked bytes for the caller's transport.
/// Infallible: every field is fixed-size.
pub fn encode_request(request: &FetchRequest) -> Vec<u8> {
    let mut v = header(KIND_REQUEST);
    for n in [
        request.id,
        request.source.0,
        request.target.0,
        request.extent.0,
        request.expected_generation,
    ] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    v.extend_from_slice(&request.attempt.to_le_bytes());
    v
}

/// Encodes one response. A `Payload` longer than [`MAX_FETCH_PAYLOAD`] is
/// [`FetchCodecError::PayloadTooLarge`], never truncated.
pub fn encode_response(response: &FetchResponse) -> Result<Vec<u8>, FetchCodecError> {
    match response {
        FetchResponse::Payload {
            id,
            source,
            extent,
            generation,
            payload,
            crc,
        } => {
            if payload.len() > MAX_FETCH_PAYLOAD {
                return Err(FetchCodecError::PayloadTooLarge {
                    len: payload.len() as u64,
                    max: MAX_FETCH_PAYLOAD as u64,
                });
            }
            let mut v = header(KIND_PAYLOAD);
            for n in [*id, source.0, extent.0, *generation] {
                v.extend_from_slice(&n.to_le_bytes());
            }
            v.extend_from_slice(&crc.to_le_bytes());
            // payload.len() <= MAX_FETCH_PAYLOAD (64 MiB) fits a u32.
            v.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            v.extend_from_slice(payload);
            Ok(v)
        }
        FetchResponse::Refused {
            id,
            source,
            extent,
            reason,
        } => {
            let mut v = header(KIND_REFUSED);
            for n in [*id, source.0, extent.0] {
                v.extend_from_slice(&n.to_le_bytes());
            }
            match reason {
                FetchRefusal::WrongNode { expected, actual } => {
                    v.push(TAG_WRONG_NODE);
                    v.extend_from_slice(&expected.0.to_le_bytes());
                    v.extend_from_slice(&actual.0.to_le_bytes());
                }
                FetchRefusal::Absent => v.push(TAG_ABSENT),
                FetchRefusal::GenerationMismatch { expected, actual } => {
                    v.push(TAG_GENERATION_MISMATCH);
                    v.extend_from_slice(&expected.to_le_bytes());
                    v.extend_from_slice(&actual.to_le_bytes());
                }
                FetchRefusal::Corrupt => v.push(TAG_CORRUPT),
            }
            Ok(v)
        }
    }
}

/// Bounds-checked cursor over one encoded message. Every read is checked
/// against the bytes actually present; nothing is allocated from a
/// declared length before it is capped and matched against the input.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], FetchCodecError> {
        let end = self.at.checked_add(n).ok_or(FetchCodecError::Truncated)?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or(FetchCodecError::Truncated)?;
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, FetchCodecError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, FetchCodecError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64, FetchCodecError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    /// Validates magic and version and returns the kind byte, checked
    /// against the kinds this codec knows.
    fn header(&mut self) -> Result<u8, FetchCodecError> {
        if self.take(4)? != FETCH_MAGIC {
            return Err(FetchCodecError::BadMagic);
        }
        let version = self.u8()?;
        if version != FETCH_VERSION {
            return Err(FetchCodecError::UnsupportedVersion(version));
        }
        let kind = self.u8()?;
        if !matches!(kind, KIND_REQUEST | KIND_PAYLOAD | KIND_REFUSED) {
            return Err(FetchCodecError::UnknownKind(kind));
        }
        Ok(kind)
    }

    fn finish(self) -> Result<(), FetchCodecError> {
        if self.at != self.bytes.len() {
            return Err(FetchCodecError::TrailingBytes);
        }
        Ok(())
    }
}

/// Decodes one request. Bad magic, an unsupported version, an unknown or
/// unexpected kind, truncation, and trailing bytes are all typed errors;
/// the result feeds [`respond`] unchanged.
pub fn decode_request(bytes: &[u8]) -> Result<FetchRequest, FetchCodecError> {
    let mut r = Reader { bytes, at: 0 };
    let kind = r.header()?;
    if kind != KIND_REQUEST {
        return Err(FetchCodecError::UnexpectedKind {
            expected: KIND_REQUEST,
            actual: kind,
        });
    }
    let request = FetchRequest {
        id: r.u64()?,
        source: NodeId(r.u64()?),
        target: NodeId(r.u64()?),
        extent: ExtentId(r.u64()?),
        expected_generation: r.u64()?,
        attempt: r.u32()?,
    };
    r.finish()?;
    Ok(request)
}

/// Decodes one response. The declared payload length is capped at
/// [`MAX_FETCH_PAYLOAD`] before the payload bytes are even looked at, so a
/// hostile length cannot size an allocation; the payload CRC is carried
/// as-is for [`FetchRequester`]'s re-verification.
pub fn decode_response(bytes: &[u8]) -> Result<FetchResponse, FetchCodecError> {
    let mut r = Reader { bytes, at: 0 };
    let kind = r.header()?;
    match kind {
        KIND_PAYLOAD => {
            let id = r.u64()?;
            let source = NodeId(r.u64()?);
            let extent = ExtentId(r.u64()?);
            let generation = r.u64()?;
            let crc = r.u32()?;
            let len = r.u32()?;
            if u64::from(len) > MAX_FETCH_PAYLOAD as u64 {
                return Err(FetchCodecError::PayloadTooLarge {
                    len: u64::from(len),
                    max: MAX_FETCH_PAYLOAD as u64,
                });
            }
            let payload = r.take(len as usize)?.to_vec();
            r.finish()?;
            Ok(FetchResponse::Payload {
                id,
                source,
                extent,
                generation,
                payload,
                crc,
            })
        }
        KIND_REFUSED => {
            let id = r.u64()?;
            let source = NodeId(r.u64()?);
            let extent = ExtentId(r.u64()?);
            let reason = match r.u8()? {
                TAG_WRONG_NODE => FetchRefusal::WrongNode {
                    expected: NodeId(r.u64()?),
                    actual: NodeId(r.u64()?),
                },
                TAG_ABSENT => FetchRefusal::Absent,
                TAG_GENERATION_MISMATCH => FetchRefusal::GenerationMismatch {
                    expected: r.u64()?,
                    actual: r.u64()?,
                },
                TAG_CORRUPT => FetchRefusal::Corrupt,
                tag => return Err(FetchCodecError::UnknownRefusalTag(tag)),
            };
            r.finish()?;
            Ok(FetchResponse::Refused {
                id,
                source,
                extent,
                reason,
            })
        }
        _ => Err(FetchCodecError::UnexpectedKind {
            expected: KIND_PAYLOAD,
            actual: kind,
        }),
    }
}

/// Answers `request` from the local store of node `source`. Pure: it only
/// reads the store. Checks run cheapest first — wrong node, absent extent,
/// generation mismatch — and the payload is read (CRC-verifying it) only
/// once all three pass, so a corrupt extent is refused, never served.
pub fn respond<B: Backend>(
    source: NodeId,
    store: &ExtentStore<B>,
    request: &FetchRequest,
) -> FetchResponse {
    let refused = |reason| FetchResponse::Refused {
        id: request.id,
        source,
        extent: request.extent,
        reason,
    };
    if source != request.source {
        return refused(FetchRefusal::WrongNode {
            expected: request.source,
            actual: source,
        });
    }
    if store
        .backend()
        .list()
        .binary_search(&request.extent)
        .is_err()
    {
        return refused(FetchRefusal::Absent);
    }
    let actual = store.extent_generation(request.extent);
    if actual != request.expected_generation {
        return refused(FetchRefusal::GenerationMismatch {
            expected: request.expected_generation,
            actual,
        });
    }
    match store.read_extent(request.extent) {
        Ok(payload) => FetchResponse::Payload {
            id: request.id,
            source,
            extent: request.extent,
            generation: actual,
            crc: crc32(&payload),
            payload,
        },
        Err(_) => refused(FetchRefusal::Corrupt),
    }
}

/// A CRC-verified payload ready to install into the repair's target store
/// via [`ExtentStore::install_repaired`]. Report the install result back
/// through [`FetchRequester::record_install`] with this `id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchInstall {
    pub id: u64,
    pub repair: Repair,
    pub expected_generation: u64,
    pub payload: Vec<u8>,
}

/// One finished repair, ready to feed to `RepairScheduler::record_result`
/// as `(repair, result)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchOutcome {
    pub repair: Repair,
    pub result: RepairResult,
}

/// Everything one requester call produced: requests to send, installs to
/// apply, and finished repairs to report to the scheduler.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FetchStep {
    pub requests: Vec<FetchRequest>,
    pub installs: Vec<FetchInstall>,
    pub outcomes: Vec<FetchOutcome>,
}

/// Counters for responses and timeouts the requester absorbed without
/// installing anything, so a caller can tell a lossy or duplicating
/// transport from a quiet one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FetchStats {
    /// Responses for a repair that already produced its install or already
    /// finished: ignored, never installed twice.
    pub duplicates_ignored: u64,
    /// Responses naming the wrong source, extent, or generation, carrying
    /// a payload whose CRC does not verify, or answering a request not yet
    /// sent: rejected, the repair stays outstanding.
    pub rejected_responses: u64,
    /// Responses naming no outstanding or remembered repair.
    pub unknown_responses: u64,
    /// Requests that expired awaiting a response.
    pub timeouts: u64,
    /// Timeout re-emissions (timeouts that did not exhaust retries).
    pub retries: u64,
}

#[derive(Debug, Clone, Copy)]
struct Pending {
    repair: Repair,
    expected_generation: u64,
    /// Emissions so far; 0 while queued behind the in-flight bound.
    attempts: u32,
    /// Expiry of the current attempt; `None` while queued or awaiting the
    /// caller's install confirmation.
    deadline: Option<u64>,
    awaiting_install: bool,
}

/// The requester state machine. Submit repairs, send the emitted requests,
/// feed responses and logical-time ticks back in, apply installs, and
/// report outcomes to the scheduler. The same input sequence always yields
/// the same steps: no clock, no I/O, deterministic ordering throughout.
#[derive(Debug, Clone)]
pub struct FetchRequester {
    config: FetchConfig,
    next_id: u64,
    pending: BTreeMap<u64, Pending>,
    /// Ids submitted but not yet emitted, in submission order.
    queue: VecDeque<u64>,
    /// Requests emitted and awaiting a response (the bounded count).
    in_flight: usize,
    finished: BTreeSet<u64>,
    finished_order: VecDeque<u64>,
    stats: FetchStats,
}

impl FetchRequester {
    pub fn new(config: FetchConfig) -> Self {
        FetchRequester {
            config: FetchConfig {
                max_in_flight: config.max_in_flight.max(1),
                ..config
            },
            next_id: 1,
            pending: BTreeMap::new(),
            queue: VecDeque::new(),
            in_flight: 0,
            finished: BTreeSet::new(),
            finished_order: VecDeque::new(),
            stats: FetchStats::default(),
        }
    }

    /// A requester seeded with prior counters (for example restored by
    /// the shell after a restart), otherwise identical to
    /// [`FetchRequester::new`]: no pending or finished repair is
    /// remembered, so a pre-restart response counts as unknown, never
    /// as a second install. Counters only move up from the seed,
    /// saturating at `u64::MAX` instead of wrapping.
    pub(crate) fn with_stats(config: FetchConfig, stats: FetchStats) -> Self {
        FetchRequester {
            stats,
            ..FetchRequester::new(config)
        }
    }

    /// Queues one repair for fetching at logical time `now`, returning the
    /// requests to send now (this repair's, if a slot is free). Submitting
    /// a repair whose (target, extent) is already tracked — queued, in
    /// flight, or awaiting install — is ignored, so a scheduler re-emitting
    /// a batch cannot double-fetch an extent. `expected_generation` is the
    /// source's generation for the extent at plan time (its report's
    /// `extent_generation`).
    pub fn submit(
        &mut self,
        now: u64,
        repair: Repair,
        expected_generation: u64,
    ) -> Vec<FetchRequest> {
        if self
            .pending
            .values()
            .any(|p| p.repair.target == repair.target && p.repair.extent == repair.extent)
        {
            return Vec::new();
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.pending.insert(
            id,
            Pending {
                repair,
                expected_generation,
                attempts: 0,
                deadline: None,
                awaiting_install: false,
            },
        );
        self.queue.push_back(id);
        let mut step = FetchStep::default();
        self.emit_ready(now, &mut step);
        step.requests
    }

    /// Queues every repair in a scheduler `batch`, resolving each one's
    /// expected generation with `expected_generation` (typically the
    /// source report's `extent_generation` for the repair's extent).
    /// Returns the requests to send now; the rest queue behind the
    /// in-flight bound.
    pub fn submit_batch(
        &mut self,
        now: u64,
        batch: &RepairBatch,
        expected_generation: impl Fn(&Repair) -> u64,
    ) -> Vec<FetchRequest> {
        let mut requests = Vec::new();
        for repair in &batch.repairs {
            requests.extend(self.submit(now, *repair, expected_generation(repair)));
        }
        requests
    }

    /// Consumes one response at logical time `now`. A verified payload
    /// produces a [`FetchInstall`] and frees its in-flight slot at once
    /// (the next queued repair is emitted in the same step); a refusal
    /// finishes the repair as [`RepairResult::Failed`]. Rejected, duplicate,
    /// and unknown responses produce nothing and are counted in
    /// [`Self::stats`].
    pub fn on_response(&mut self, now: u64, response: FetchResponse) -> FetchStep {
        let mut step = FetchStep::default();
        let id = response.id();
        let Some(pending) = self.pending.get(&id).copied() else {
            if self.finished.contains(&id) {
                self.stats.duplicates_ignored = self.stats.duplicates_ignored.saturating_add(1);
            } else {
                self.stats.unknown_responses = self.stats.unknown_responses.saturating_add(1);
            }
            return step;
        };
        if pending.awaiting_install {
            self.stats.duplicates_ignored = self.stats.duplicates_ignored.saturating_add(1);
            return step;
        }
        // A response to a request not yet sent, or naming another source or
        // extent than the outstanding repair, cannot be trusted with an
        // install; the repair stays outstanding for its timeout retry.
        if pending.deadline.is_none()
            || response.source() != pending.repair.source
            || response.extent() != pending.repair.extent
        {
            self.stats.rejected_responses = self.stats.rejected_responses.saturating_add(1);
            return step;
        }
        match response {
            FetchResponse::Refused { .. } => {
                self.finish(id, RepairResult::Failed, &mut step);
                self.emit_ready(now, &mut step);
            }
            FetchResponse::Payload {
                generation,
                payload,
                crc,
                ..
            } => {
                if generation != pending.expected_generation || crc32(&payload) != crc {
                    self.stats.rejected_responses = self.stats.rejected_responses.saturating_add(1);
                    return step;
                }
                let entry = self.pending.get_mut(&id).expect("pending checked above");
                entry.awaiting_install = true;
                entry.deadline = None;
                self.in_flight -= 1;
                step.installs.push(FetchInstall {
                    id,
                    repair: pending.repair,
                    expected_generation: pending.expected_generation,
                    payload,
                });
                self.emit_ready(now, &mut step);
            }
        }
        step
    }

    /// Reports the result of applying a [`FetchInstall`] (typically
    /// `target.install_repaired(...)`) at logical time `now`, producing the
    /// repair's outcome: [`RepairResult::Succeeded`] on `Ok`,
    /// [`RepairResult::Failed`] on `Err`. Confirming an unknown or
    /// already-finished id is ignored.
    pub fn record_install(&mut self, now: u64, id: u64, result: Result<(), Error>) -> FetchStep {
        let mut step = FetchStep::default();
        if !self
            .pending
            .get(&id)
            .is_some_and(|pending| pending.awaiting_install)
        {
            return step;
        }
        let result = if result.is_ok() {
            RepairResult::Succeeded
        } else {
            RepairResult::Failed
        };
        // The in-flight slot was already freed when the install was
        // emitted; finish() must not free it again.
        let pending = self.pending.remove(&id).expect("pending checked above");
        self.remember_finished(id);
        step.outcomes.push(FetchOutcome {
            repair: pending.repair,
            result,
        });
        self.emit_ready(now, &mut step);
        step
    }

    /// Advances logical time to `now`: every in-flight request at or past
    /// its deadline is re-emitted (same id, next attempt, fresh deadline)
    /// while retries remain, or finished as [`RepairResult::Failed`] when
    /// they run out, freeing its slot for a queued repair. Requests not
    /// yet expired are untouched, so one slow source never loses the other
    /// repairs in flight. A backwards `now` expires nothing.
    pub fn tick(&mut self, now: u64) -> FetchStep {
        let mut step = FetchStep::default();
        let mut expired: Vec<(u64, u64)> = self
            .pending
            .iter()
            .filter_map(|(&id, pending)| {
                pending
                    .deadline
                    .filter(|&deadline| deadline <= now)
                    .map(|deadline| (deadline, id))
            })
            .collect();
        expired.sort_unstable();
        for (_, id) in expired {
            let Some(pending) = self.pending.get_mut(&id) else {
                continue;
            };
            self.stats.timeouts = self.stats.timeouts.saturating_add(1);
            if pending.attempts <= self.config.max_retries {
                self.stats.retries = self.stats.retries.saturating_add(1);
                pending.attempts += 1;
                pending.deadline = Some(now.saturating_add(self.config.timeout));
                let request = Self::request(id, pending);
                step.requests.push(request);
            } else {
                self.finish(id, RepairResult::Failed, &mut step);
            }
        }
        self.emit_ready(now, &mut step);
        step
    }

    /// Requests emitted and awaiting a response; never exceeds the
    /// configured bound.
    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Repairs submitted but not yet emitted, behind the in-flight bound.
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    pub fn stats(&self) -> FetchStats {
        self.stats
    }

    fn request(id: u64, pending: &Pending) -> FetchRequest {
        FetchRequest {
            id,
            source: pending.repair.source,
            target: pending.repair.target,
            extent: pending.repair.extent,
            expected_generation: pending.expected_generation,
            attempt: pending.attempts,
        }
    }

    /// Emits queued repairs while in-flight slots are free, in submission
    /// order.
    fn emit_ready(&mut self, now: u64, step: &mut FetchStep) {
        while self.in_flight < self.config.max_in_flight {
            let Some(id) = self.queue.pop_front() else {
                break;
            };
            let Some(pending) = self.pending.get_mut(&id) else {
                continue;
            };
            pending.attempts += 1;
            pending.deadline = Some(now.saturating_add(self.config.timeout));
            self.in_flight += 1;
            let request = Self::request(id, pending);
            step.requests.push(request);
        }
    }

    /// Removes an in-flight repair, frees its slot, and records its outcome.
    fn finish(&mut self, id: u64, result: RepairResult, step: &mut FetchStep) {
        if let Some(pending) = self.pending.remove(&id) {
            self.in_flight -= 1;
            self.remember_finished(id);
            step.outcomes.push(FetchOutcome {
                repair: pending.repair,
                result,
            });
        }
    }

    fn remember_finished(&mut self, id: u64) {
        if self.finished.insert(id) {
            self.finished_order.push_back(id);
            while self.finished_order.len() > REMEMBERED_FINISHED {
                if let Some(oldest) = self.finished_order.pop_front() {
                    self.finished.remove(&oldest);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extent::MemBackend;
    use crate::scrub::{scrub_report, RepairScheduler, RepairSchedulerConfig};
    use std::collections::BTreeSet;

    fn store_with(extents: u64) -> ExtentStore<MemBackend> {
        let mut s = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
        for i in 0..extents {
            s.write(i * 8, &[(i as u8).wrapping_add(1); 8]).unwrap();
        }
        s
    }

    fn repair(target: u64, source: u64, extent: u64) -> Repair {
        Repair {
            target: NodeId(target),
            source: NodeId(source),
            extent: ExtentId(extent),
        }
    }

    fn requester(max_in_flight: usize, timeout: u64, max_retries: u32) -> FetchRequester {
        FetchRequester::new(FetchConfig {
            max_in_flight,
            timeout,
            max_retries,
        })
    }

    #[test]
    fn round_trip_between_two_stores_through_protocol_messages_only() {
        let source = store_with(3);
        let mut target = store_with(3);
        target.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        assert!(target.read_extent(ExtentId(1)).is_err());
        let generation_before = target.generation();

        let mut fetcher = requester(2, 10, 1);
        let expected = source.extent_generation(ExtentId(1));
        let requests = fetcher.submit(0, repair(2, 1, 1), expected);
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].source, NodeId(1));
        assert_eq!(requests[0].extent, ExtentId(1));
        assert_eq!(requests[0].expected_generation, expected);
        assert_eq!(requests[0].attempt, 1);

        let response = respond(NodeId(1), &source, &requests[0]);
        let step = fetcher.on_response(1, response);
        assert_eq!(step.installs.len(), 1);
        assert!(step.outcomes.is_empty());
        let install = &step.installs[0];
        assert_eq!(install.payload, source.read_extent(ExtentId(1)).unwrap());

        let installed =
            target.install_repaired(vec![(install.repair.extent, install.payload.clone())]);
        let step = fetcher.record_install(1, install.id, installed);
        assert_eq!(
            step.outcomes,
            vec![FetchOutcome {
                repair: repair(2, 1, 1),
                result: RepairResult::Succeeded,
            }]
        );
        assert_eq!(
            target.read_extent(ExtentId(1)).unwrap(),
            source.read_extent(ExtentId(1)).unwrap()
        );
        // install_repaired semantics: bytes restored, write sequence unmoved.
        assert_eq!(target.generation(), generation_before);
        assert_eq!(fetcher.in_flight(), 0);
    }

    #[test]
    fn batch_submission_outcomes_map_onto_the_scheduler() {
        let source = store_with(2);
        let mut target = store_with(2);
        target.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;

        let mut scheduler = RepairScheduler::new(RepairSchedulerConfig {
            rate_limit: 10,
            max_report_age: 100,
            base_backoff: 5,
            max_backoff: 20,
        });
        let source_report = scrub_report(NodeId(1), &source, BTreeSet::new());
        scheduler.ingest(0, source_report.clone());
        scheduler.ingest(
            0,
            scrub_report(NodeId(2), &target, BTreeSet::from([ExtentId(0)])),
        );
        let batch = scheduler.tick(0);
        assert_eq!(batch.repairs, vec![repair(2, 1, 0)]);

        let mut fetcher = requester(4, 10, 0);
        let requests =
            fetcher.submit_batch(0, &batch, |r| source_report.extent_generation(r.extent));
        assert_eq!(requests.len(), 1);
        let step = fetcher.on_response(1, respond(NodeId(1), &source, &requests[0]));
        let install = step.installs[0].clone();
        let installed =
            target.install_repaired(vec![(install.repair.extent, install.payload.clone())]);
        let step = fetcher.record_install(1, install.id, installed);
        for outcome in step.outcomes {
            scheduler.record_result(1, outcome.repair, outcome.result);
        }
        // Succeeded repairs are not re-emitted from the same reports.
        assert!(scheduler.tick(2).repairs.is_empty());
        assert!(target.read_extent(ExtentId(0)).is_ok());
    }

    #[test]
    fn timeout_reemits_then_fails_without_losing_other_repairs() {
        let source = store_with(2);
        let mut fetcher = requester(2, 10, 1);
        let first = fetcher.submit(0, repair(2, 1, 0), source.extent_generation(ExtentId(0)));
        let second = fetcher.submit(0, repair(2, 1, 1), source.extent_generation(ExtentId(1)));
        assert_eq!((first.len(), second.len()), (1, 1));

        // Nothing expires before the deadline.
        assert_eq!(fetcher.tick(9), FetchStep::default());
        // Both expire and are re-emitted as attempt 2 under the same ids.
        let step = fetcher.tick(10);
        assert_eq!(step.requests.len(), 2);
        assert!(step.requests.iter().all(|r| r.attempt == 2));
        assert_eq!(step.requests[0].id, first[0].id);
        assert_eq!(step.requests[1].id, second[0].id);
        assert!(step.outcomes.is_empty());
        assert_eq!(fetcher.stats().timeouts, 2);
        assert_eq!(fetcher.stats().retries, 2);

        // The first repair completes on its retry; the second is untouched.
        let step = fetcher.on_response(11, respond(NodeId(1), &source, &step.requests[0]));
        assert_eq!(step.installs.len(), 1);
        let id = step.installs[0].id;
        let step = fetcher.record_install(11, id, Ok(()));
        assert_eq!(step.outcomes[0].result, RepairResult::Succeeded);

        // The second exhausts its retries at the next deadline and fails.
        let step = fetcher.tick(20);
        assert!(step.requests.is_empty());
        assert_eq!(
            step.outcomes,
            vec![FetchOutcome {
                repair: repair(2, 1, 1),
                result: RepairResult::Failed,
            }]
        );
        // A late response after failure is a counted duplicate, no install.
        let late = respond(NodeId(1), &source, &second[0]);
        let step = fetcher.on_response(21, late);
        assert!(step.installs.is_empty() && step.outcomes.is_empty());
        assert_eq!(fetcher.stats().duplicates_ignored, 1);
    }

    #[test]
    fn duplicate_response_is_ignored_and_never_installed_twice() {
        let source = store_with(1);
        let mut fetcher = requester(1, 10, 0);
        let requests = fetcher.submit(0, repair(2, 1, 0), source.extent_generation(ExtentId(0)));
        let response = respond(NodeId(1), &source, &requests[0]);

        let step = fetcher.on_response(1, response.clone());
        assert_eq!(step.installs.len(), 1);
        // Duplicate before the install is confirmed.
        let step = fetcher.on_response(1, response.clone());
        assert!(step.installs.is_empty());
        // Duplicate after confirmation.
        let id = requests[0].id;
        assert_eq!(fetcher.record_install(1, id, Ok(())).outcomes.len(), 1);
        let step = fetcher.on_response(2, response);
        assert!(step.installs.is_empty() && step.outcomes.is_empty());
        assert_eq!(fetcher.stats().duplicates_ignored, 2);
    }

    #[test]
    fn corrupt_source_is_refused_and_never_installed() {
        let mut source = store_with(1);
        source.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
        let mut target = store_with(1);
        target.backend_mut().blob_mut(ExtentId(0)).unwrap()[1] ^= 0xFF;

        let mut fetcher = requester(1, 10, 3);
        let requests = fetcher.submit(0, repair(2, 1, 0), source.extent_generation(ExtentId(0)));
        let response = respond(NodeId(1), &source, &requests[0]);
        assert!(matches!(
            response,
            FetchResponse::Refused {
                reason: FetchRefusal::Corrupt,
                ..
            }
        ));
        let step = fetcher.on_response(1, response);
        assert!(step.installs.is_empty());
        assert_eq!(
            step.outcomes,
            vec![FetchOutcome {
                repair: repair(2, 1, 0),
                result: RepairResult::Failed,
            }]
        );
        // Refusal fails at once: no retry is emitted for the same source.
        assert!(fetcher.tick(100).requests.is_empty());
        assert!(target.read_extent(ExtentId(0)).is_err());
    }

    #[test]
    fn wrong_extent_generation_or_crc_is_rejected_and_repair_stays_outstanding() {
        let source = store_with(2);
        let mut fetcher = requester(1, 10, 1);
        let expected = source.extent_generation(ExtentId(0));
        let requests = fetcher.submit(0, repair(2, 1, 0), expected);
        let good = respond(NodeId(1), &source, &requests[0]);
        let FetchResponse::Payload {
            id, payload, crc, ..
        } = good.clone()
        else {
            panic!("source serves a healthy extent");
        };

        let wrong_extent = FetchResponse::Payload {
            id,
            source: NodeId(1),
            extent: ExtentId(1),
            generation: expected,
            payload: payload.clone(),
            crc,
        };
        let wrong_generation = FetchResponse::Payload {
            id,
            source: NodeId(1),
            extent: ExtentId(0),
            generation: expected + 1,
            payload: payload.clone(),
            crc,
        };
        let mut corrupted = payload;
        corrupted[0] ^= 0xFF;
        let wrong_crc = FetchResponse::Payload {
            id,
            source: NodeId(1),
            extent: ExtentId(0),
            generation: expected,
            payload: corrupted,
            crc,
        };
        for bad in [wrong_extent, wrong_generation, wrong_crc] {
            let step = fetcher.on_response(1, bad);
            assert!(step.installs.is_empty() && step.outcomes.is_empty());
            assert_eq!(fetcher.in_flight(), 1);
        }
        assert_eq!(fetcher.stats().rejected_responses, 3);
        // Still outstanding: the genuine response completes it.
        let step = fetcher.on_response(2, good);
        assert_eq!(step.installs.len(), 1);
    }

    #[test]
    fn in_flight_bound_queues_excess_and_frees_slots_as_responses_arrive() {
        let source = store_with(4);
        let mut fetcher = requester(2, 10, 0);
        let mut emitted = Vec::new();
        for extent in 0..4 {
            emitted.extend(fetcher.submit(
                0,
                repair(2, 1, extent),
                source.extent_generation(ExtentId(extent)),
            ));
            assert!(fetcher.in_flight() <= 2);
        }
        assert_eq!(emitted.len(), 2);
        assert_eq!(fetcher.queued(), 2);
        // Duplicate submission of a tracked (target, extent) is ignored.
        assert!(fetcher
            .submit(0, repair(2, 1, 3), source.extent_generation(ExtentId(3)))
            .is_empty());
        assert_eq!(fetcher.queued(), 2);

        // Answering one frees a slot and emits the next queued repair in
        // the same step, before its install is even confirmed.
        let step = fetcher.on_response(1, respond(NodeId(1), &source, &emitted[0]));
        assert_eq!(step.installs.len(), 1);
        assert_eq!(step.requests.len(), 1);
        assert_eq!(step.requests[0].extent, ExtentId(2));
        assert_eq!(fetcher.in_flight(), 2);
        assert_eq!(fetcher.queued(), 1);

        let step = fetcher.on_response(1, respond(NodeId(1), &source, &emitted[1]));
        assert_eq!(step.requests[0].extent, ExtentId(3));
        assert_eq!(fetcher.queued(), 0);
        assert_eq!(fetcher.in_flight(), 2);
    }

    #[test]
    fn responder_refuses_absent_mismatched_and_wrong_node_requests() {
        let source = store_with(1);
        let absent = FetchRequest {
            id: 7,
            source: NodeId(1),
            target: NodeId(2),
            extent: ExtentId(9),
            expected_generation: 0,
            attempt: 1,
        };
        assert!(matches!(
            respond(NodeId(1), &source, &absent),
            FetchResponse::Refused {
                reason: FetchRefusal::Absent,
                ..
            }
        ));
        let mismatched = FetchRequest {
            extent: ExtentId(0),
            expected_generation: source.extent_generation(ExtentId(0)) + 1,
            ..absent
        };
        assert!(matches!(
            respond(NodeId(1), &source, &mismatched),
            FetchResponse::Refused {
                reason: FetchRefusal::GenerationMismatch { .. },
                ..
            }
        ));
        let healthy = FetchRequest {
            expected_generation: source.extent_generation(ExtentId(0)),
            ..mismatched
        };
        assert!(matches!(
            respond(NodeId(3), &source, &healthy),
            FetchResponse::Refused {
                reason: FetchRefusal::WrongNode { .. },
                ..
            }
        ));
    }

    #[test]
    fn failed_install_and_unknown_response_are_accounted() {
        let source = store_with(1);
        let mut fetcher = requester(0, 10, 0); // bound clamps to one
        let requests = fetcher.submit(0, repair(2, 1, 0), source.extent_generation(ExtentId(0)));
        assert_eq!(requests.len(), 1);

        let unknown = FetchResponse::Refused {
            id: 999,
            source: NodeId(1),
            extent: ExtentId(0),
            reason: FetchRefusal::Absent,
        };
        assert_eq!(fetcher.on_response(1, unknown), FetchStep::default());
        assert_eq!(fetcher.stats().unknown_responses, 1);

        let step = fetcher.on_response(1, respond(NodeId(1), &source, &requests[0]));
        let id = step.installs[0].id;
        let step = fetcher.record_install(1, id, Err(Error::Corrupt(ExtentId(0))));
        assert_eq!(step.outcomes[0].result, RepairResult::Failed);
        // Confirming twice produces no second outcome.
        assert_eq!(fetcher.record_install(1, id, Ok(())), FetchStep::default());
    }

    fn sample_request() -> FetchRequest {
        // Every field distinct, so a field-order swap cannot round-trip.
        FetchRequest {
            id: 11,
            source: NodeId(22),
            target: NodeId(33),
            extent: ExtentId(44),
            expected_generation: 55,
            attempt: 66,
        }
    }

    fn sample_payload(payload: Vec<u8>) -> FetchResponse {
        let crc = crc32(&payload);
        FetchResponse::Payload {
            id: 11,
            source: NodeId(22),
            extent: ExtentId(44),
            generation: 55,
            payload,
            crc,
        }
    }

    #[test]
    fn codec_round_trips_request_payloads_and_every_refusal() {
        let request = sample_request();
        assert_eq!(decode_request(&encode_request(&request)), Ok(request));

        for payload in [Vec::new(), vec![7u8; 8]] {
            let response = sample_payload(payload);
            assert_eq!(
                decode_response(&encode_response(&response).unwrap()),
                Ok(response)
            );
        }
        // Full-size payload: exactly at the cap, patterned so a shifted or
        // truncated copy cannot compare equal.
        let full: Vec<u8> = (0..MAX_FETCH_PAYLOAD).map(|i| (i % 251) as u8).collect();
        let response = sample_payload(full);
        assert_eq!(
            decode_response(&encode_response(&response).unwrap()),
            Ok(response)
        );

        for reason in [
            FetchRefusal::WrongNode {
                expected: NodeId(22),
                actual: NodeId(99),
            },
            FetchRefusal::Absent,
            FetchRefusal::GenerationMismatch {
                expected: 55,
                actual: 56,
            },
            FetchRefusal::Corrupt,
        ] {
            let response = FetchResponse::Refused {
                id: 11,
                source: NodeId(22),
                extent: ExtentId(44),
                reason,
            };
            assert_eq!(
                decode_response(&encode_response(&response).unwrap()),
                Ok(response)
            );
        }
    }

    #[test]
    fn codec_rejects_bad_magic_version_kind_and_wrong_direction() {
        let encoded = encode_request(&sample_request());

        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(decode_request(&bad_magic), Err(FetchCodecError::BadMagic));

        let mut bad_version = encoded.clone();
        bad_version[4] ^= 0xFF;
        assert_eq!(
            decode_request(&bad_version),
            Err(FetchCodecError::UnsupportedVersion(1 ^ 0xFF))
        );

        let mut bad_kind = encoded.clone();
        bad_kind[5] = 0x7F;
        assert_eq!(
            decode_request(&bad_kind),
            Err(FetchCodecError::UnknownKind(0x7F))
        );

        // A well-formed message fed to the other direction's decoder.
        assert!(matches!(
            decode_response(&encoded),
            Err(FetchCodecError::UnexpectedKind { actual: 1, .. })
        ));
        let response = encode_response(&sample_payload(vec![1])).unwrap();
        assert!(matches!(
            decode_request(&response),
            Err(FetchCodecError::UnexpectedKind { actual: 2, .. })
        ));
    }

    #[test]
    fn codec_rejects_truncation_at_every_point_and_trailing_bytes() {
        let request = encode_request(&sample_request());
        for cut in 0..request.len() {
            assert!(
                decode_request(&request[..cut]).is_err(),
                "request prefix of {cut} bytes decoded"
            );
        }
        let payload = encode_response(&sample_payload(vec![9u8; 16])).unwrap();
        for cut in [0, 3, 4, 5, 6, 13, 37, 41, 45, payload.len() - 1] {
            assert!(
                decode_response(&payload[..cut]).is_err(),
                "payload prefix of {cut} bytes decoded"
            );
        }
        let refused = encode_response(&FetchResponse::Refused {
            id: 11,
            source: NodeId(22),
            extent: ExtentId(44),
            reason: FetchRefusal::WrongNode {
                expected: NodeId(22),
                actual: NodeId(99),
            },
        })
        .unwrap();
        for cut in [0, 6, 29, 30, refused.len() - 1] {
            assert!(
                decode_response(&refused[..cut]).is_err(),
                "refused prefix of {cut} bytes decoded"
            );
        }

        for (bytes, is_request) in [(request, true), (payload, false), (refused, false)] {
            let mut longer = bytes;
            longer.push(0);
            let result = if is_request {
                decode_request(&longer).map(|_| ())
            } else {
                decode_response(&longer).map(|_| ())
            };
            assert_eq!(result, Err(FetchCodecError::TrailingBytes));
        }
    }

    #[test]
    fn codec_caps_payload_on_encode_and_on_declared_length() {
        // Encoding one byte over the cap is an error, not a truncation.
        let oversized = sample_payload(vec![0u8; MAX_FETCH_PAYLOAD + 1]);
        assert_eq!(
            encode_response(&oversized),
            Err(FetchCodecError::PayloadTooLarge {
                len: (MAX_FETCH_PAYLOAD + 1) as u64,
                max: MAX_FETCH_PAYLOAD as u64,
            })
        );

        // A declared length over the cap is rejected from the header alone,
        // with no payload bytes present to allocate from.
        let mut declared = encode_response(&sample_payload(Vec::new())).unwrap();
        let len_at = declared.len() - 4;
        declared[len_at..].copy_from_slice(&((MAX_FETCH_PAYLOAD as u32) + 1).to_le_bytes());
        assert_eq!(
            decode_response(&declared),
            Err(FetchCodecError::PayloadTooLarge {
                len: (MAX_FETCH_PAYLOAD + 1) as u64,
                max: MAX_FETCH_PAYLOAD as u64,
            })
        );
        declared[len_at..].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_response(&declared),
            Err(FetchCodecError::PayloadTooLarge { .. })
        ));
    }

    #[test]
    fn codec_rejects_unknown_refusal_tag() {
        let mut refused = encode_response(&FetchResponse::Refused {
            id: 11,
            source: NodeId(22),
            extent: ExtentId(44),
            reason: FetchRefusal::Absent,
        })
        .unwrap();
        *refused.last_mut().unwrap() = 0x7F;
        assert_eq!(
            decode_response(&refused),
            Err(FetchCodecError::UnknownRefusalTag(0x7F))
        );
    }

    #[test]
    fn decoded_payload_with_corrupted_byte_is_still_caught_by_crc_reverification() {
        let source = store_with(1);
        let mut fetcher = requester(1, 10, 0);
        let requests = fetcher.submit(0, repair(2, 1, 0), source.extent_generation(ExtentId(0)));

        // The request crosses the codec unchanged and is answered as-is.
        let wire_request = decode_request(&encode_request(&requests[0])).unwrap();
        let response = respond(NodeId(1), &source, &wire_request);
        let mut wire = encode_response(&response).unwrap();
        // Corrupt one payload byte in transit (the payload is the tail);
        // the CRC field still carries the responder's value.
        *wire.last_mut().unwrap() ^= 0xFF;
        let decoded = decode_response(&wire).unwrap();

        let step = fetcher.on_response(1, decoded);
        assert!(step.installs.is_empty() && step.outcomes.is_empty());
        assert_eq!(fetcher.stats().rejected_responses, 1);
        assert_eq!(fetcher.in_flight(), 1);
    }
}
