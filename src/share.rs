//! Read-write-many block share over a chain (sans-IO).
//!
//! Two parts:
//!
//! * a versioned, length-prefixed, CRC32-protected frame codec for [`Request`] and [`Response`];
//! * [`ShareServer`], a state machine that turns client requests into [`chain`] inputs for the
//!   head (writes) and the tail (reads) and answers a client only when the chain says so.
//!
//! Frame layout (little endian): `len: u32` (length of `body`), `body`, `crc32: u32` over `body`.
//! `body` is `version: u8, kind: u8, id: u64, payload`. The request id is chosen by the client
//! and echoed in the response, so clients can pipeline.
//!
//! Ordering: writes enter the chain in the order the server receives them, so the chain applies
//! them in that order. A write is acknowledged only after [`chain::Output::WriteComplete`] (the
//! tail applied it). Reads are served by the tail, so a read issued after a write was acked
//! observes it. `Flush` is answered once every write received before it has completed.
//!
//! In-flight state is bounded (see the `MAX_INFLIGHT_*` constants): a request past a cap is
//! refused at once with [`code::BUSY`], never queued, and already-accepted requests are
//! unaffected. Capacity frees as completions arrive, so a refused client can retry then.
//!
//! The server never touches sockets, files or clocks. The caller delivers
//! [`Output::Head`] to the head replica and [`Output::Tail`] to the tail replica, and feeds the
//! replicas' outputs back as [`Input::HeadOutput`] / [`Input::TailOutput`], in the order the
//! replicas produced them (a tail answers reads synchronously and in order).

use crate::chain;
use crate::extent::{crc32, Error as ExtentError};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Wire protocol version.
pub const VERSION: u8 = 1;
/// Largest accepted frame body, in bytes.
pub const MAX_FRAME_BODY: usize = 16 << 20;
/// Fixed part of a body: version, kind, id.
const BODY_HEADER: usize = 1 + 1 + 8;
/// Largest data payload of a read response or write request.
pub const MAX_DATA: usize = MAX_FRAME_BODY - BODY_HEADER - 8;

// In-flight caps. A waiter itself is tiny, but each accepted write also hands its payload
// (up to MAX_DATA, ~16 MiB) to the chain, which must carry it head to tail before the write
// completes; 256 writes in flight is already far more pipelining than a chain of that frame
// size can drain usefully, and it bounds the token set each flush clones. Reads are answered
// synchronously by the tail, so a deep read queue only exists while the tail is stuck; the
// same 256 bounds it. A flush clones the in-flight write token set, so flushes get a smaller
// cap: 64 flushes x 256 tokens is 16K token copies worst case. The per-client caps are a
// quarter of each total, so one pipelining client cannot starve the others: at least four
// clients can each fill their share before the total binds. Past any cap the request is
// refused with `code::BUSY` instead of being queued.
/// Most writes in flight on one server, across all clients.
pub const MAX_INFLIGHT_WRITES: usize = 256;
/// Most writes in flight for one client.
pub const MAX_INFLIGHT_WRITES_PER_CLIENT: usize = MAX_INFLIGHT_WRITES / 4;
/// Most reads in flight on one server, across all clients.
pub const MAX_INFLIGHT_READS: usize = 256;
/// Most reads in flight for one client.
pub const MAX_INFLIGHT_READS_PER_CLIENT: usize = MAX_INFLIGHT_READS / 4;
/// Most flushes waiting on one server, across all clients.
pub const MAX_INFLIGHT_FLUSHES: usize = 64;
/// Most flushes waiting for one client.
pub const MAX_INFLIGHT_FLUSHES_PER_CLIENT: usize = MAX_INFLIGHT_FLUSHES / 4;

const K_READ: u8 = 1;
const K_WRITE: u8 = 2;
const K_FLUSH: u8 = 3;
const K_DATA: u8 = 0x81;
const K_OK: u8 = 0x82;
const K_ERR: u8 = 0x83;

/// A client request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    Read { offset: u64, len: u32 },
    Write { offset: u64, data: Vec<u8> },
    Flush,
}

/// Error codes carried by [`Response::Err`].
pub mod code {
    /// The range is outside the volume or too large.
    pub const OUT_OF_RANGE: u16 = 1;
    /// A stored extent failed its checksum.
    pub const CORRUPT: u16 = 2;
    /// Empty writes are not allowed.
    pub const EMPTY_WRITE: u16 = 3;
    /// The chain is being reconfigured or has no head/tail; retry later.
    pub const UNAVAILABLE: u16 = 4;
    /// Any other storage error.
    pub const INTERNAL: u16 = 5;
    /// Too many requests of this kind are already in flight (a `MAX_INFLIGHT_*` cap);
    /// the request was not accepted or queued. Retry after earlier requests complete.
    /// Distinct from `UNAVAILABLE`, which means the chain itself cannot serve now.
    pub const BUSY: u16 = 6;
}

/// A server response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Response {
    Data(Vec<u8>),
    Ok,
    Err(u16),
}

/// Why a frame could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// More bytes are needed (or the frame is cut short).
    Truncated,
    /// The declared length exceeds [`MAX_FRAME_BODY`] or is smaller than a body header.
    Oversized,
    /// The CRC does not match the body.
    Corrupt,
    /// Unknown protocol version.
    BadVersion(u8),
    /// Unknown frame kind, or the payload does not match the kind.
    Malformed,
}

fn frame(kind: u8, id: u64, payload: &[u8]) -> Vec<u8> {
    let body_len = BODY_HEADER + payload.len();
    assert!(
        body_len <= MAX_FRAME_BODY,
        "frame body exceeds MAX_FRAME_BODY"
    );
    let mut out = Vec::with_capacity(4 + body_len + 4);
    out.extend_from_slice(&(body_len as u32).to_le_bytes());
    out.push(VERSION);
    out.push(kind);
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(payload);
    let crc = crc32(&out[4..]);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

/// Splits one frame off `buf`: returns `(kind, id, payload, consumed)`.
fn unframe(buf: &[u8]) -> Result<(u8, u64, &[u8], usize), DecodeError> {
    let len_bytes: [u8; 4] = buf
        .get(..4)
        .ok_or(DecodeError::Truncated)?
        .try_into()
        .map_err(|_| DecodeError::Truncated)?;
    let body_len = u32::from_le_bytes(len_bytes) as usize;
    if !(BODY_HEADER..=MAX_FRAME_BODY).contains(&body_len) {
        return Err(DecodeError::Oversized);
    }
    let total = 4 + body_len + 4;
    if buf.len() < total {
        return Err(DecodeError::Truncated);
    }
    let body = &buf[4..4 + body_len];
    let stored = u32::from_le_bytes(buf[4 + body_len..total].try_into().unwrap());
    if crc32(body) != stored {
        return Err(DecodeError::Corrupt);
    }
    if body[0] != VERSION {
        return Err(DecodeError::BadVersion(body[0]));
    }
    let id = u64::from_le_bytes(body[2..10].try_into().unwrap());
    Ok((body[1], id, &body[BODY_HEADER..], total))
}

/// Encodes a request frame.
pub fn encode_request(id: u64, req: &Request) -> Vec<u8> {
    match req {
        Request::Read { offset, len } => {
            let mut p = offset.to_le_bytes().to_vec();
            p.extend_from_slice(&len.to_le_bytes());
            frame(K_READ, id, &p)
        }
        Request::Write { offset, data } => {
            let mut p = offset.to_le_bytes().to_vec();
            p.extend_from_slice(data);
            frame(K_WRITE, id, &p)
        }
        Request::Flush => frame(K_FLUSH, id, &[]),
    }
}

/// Decodes one request frame from the front of `buf`; returns `(id, request, bytes consumed)`.
pub fn decode_request(buf: &[u8]) -> Result<(u64, Request, usize), DecodeError> {
    let (kind, id, p, used) = unframe(buf)?;
    let req = match kind {
        K_READ if p.len() == 12 => {
            let len = u32::from_le_bytes(p[8..12].try_into().unwrap());
            if len as usize > MAX_DATA {
                return Err(DecodeError::Oversized);
            }
            Request::Read {
                offset: u64::from_le_bytes(p[..8].try_into().unwrap()),
                len,
            }
        }
        K_WRITE if p.len() >= 8 => Request::Write {
            offset: u64::from_le_bytes(p[..8].try_into().unwrap()),
            data: p[8..].to_vec(),
        },
        K_FLUSH if p.is_empty() => Request::Flush,
        _ => return Err(DecodeError::Malformed),
    };
    Ok((id, req, used))
}

/// Encodes a response frame. `Response::Data` longer than [`MAX_DATA`] is a caller bug.
pub fn encode_response(id: u64, resp: &Response) -> Vec<u8> {
    match resp {
        Response::Data(d) => frame(K_DATA, id, d),
        Response::Ok => frame(K_OK, id, &[]),
        Response::Err(c) => frame(K_ERR, id, &c.to_le_bytes()),
    }
}

/// Decodes one response frame from the front of `buf`; returns `(id, response, bytes consumed)`.
pub fn decode_response(buf: &[u8]) -> Result<(u64, Response, usize), DecodeError> {
    let (kind, id, p, used) = unframe(buf)?;
    let resp = match kind {
        K_DATA => Response::Data(p.to_vec()),
        K_OK if p.is_empty() => Response::Ok,
        K_ERR if p.len() == 2 => Response::Err(u16::from_le_bytes([p[0], p[1]])),
        _ => return Err(DecodeError::Malformed),
    };
    Ok((id, resp, used))
}

/// Identifier of a connected client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClientId(pub u64);

/// Input event of a [`ShareServer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A decoded request from `client`.
    Request {
        client: ClientId,
        id: u64,
        req: Request,
    },
    /// An output produced by the head replica.
    HeadOutput(chain::Output),
    /// An output produced by the tail replica.
    TailOutput(chain::Output),
}

/// Output effect of a [`ShareServer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Output {
    /// Feed this to the head replica.
    Head(chain::Input),
    /// Feed this to the tail replica.
    Tail(chain::Input),
    /// Send this response to a client (encode it with [`encode_response`]).
    Reply {
        client: ClientId,
        id: u64,
        resp: Response,
    },
}

#[derive(Debug)]
struct Waiter {
    client: ClientId,
    id: u64,
}

#[derive(Debug)]
struct Flush {
    waiter: Waiter,
    /// Write tokens that must complete first.
    waiting_for: BTreeSet<u64>,
}

/// Share server for one volume.
#[derive(Debug, Default)]
pub struct ShareServer {
    next_token: u64,
    /// Writes handed to the head and not yet completed, by token.
    writes: BTreeMap<u64, Waiter>,
    /// Reads handed to the tail, in order; the tail answers them in order.
    reads: VecDeque<Waiter>,
    flushes: Vec<Flush>,
}

fn error_code(e: &ExtentError) -> u16 {
    match e {
        ExtentError::OutOfRange => code::OUT_OF_RANGE,
        ExtentError::Corrupt(_) | ExtentError::CorruptMeta => code::CORRUPT,
        ExtentError::InvalidExtentSize => code::INTERNAL,
        ExtentError::Diverged | ExtentError::Unverified => code::UNAVAILABLE,
    }
}

impl ShareServer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Writes handed to the head that are not yet complete.
    pub fn inflight_writes(&self) -> usize {
        self.writes.len()
    }

    /// Reads handed to the tail that are not yet answered.
    pub fn inflight_reads(&self) -> usize {
        self.reads.len()
    }

    /// Flushes waiting for earlier writes to complete.
    pub fn inflight_flushes(&self) -> usize {
        self.flushes.len()
    }

    fn reply(w: Waiter, resp: Response) -> Output {
        Output::Reply {
            client: w.client,
            id: w.id,
            resp,
        }
    }

    /// Processes one input and returns the effects to perform.
    pub fn step(&mut self, input: Input) -> Vec<Output> {
        let mut out = Vec::new();
        match input {
            Input::Request { client, id, req } => {
                self.request(Waiter { client, id }, req, &mut out)
            }
            Input::HeadOutput(o) => self.head_output(o, &mut out),
            Input::TailOutput(o) => self.tail_output(o, &mut out),
        }
        out
    }

    fn request(&mut self, w: Waiter, req: Request, out: &mut Vec<Output>) {
        match req {
            Request::Read { offset, len } => {
                if len as usize > MAX_DATA {
                    out.push(Self::reply(w, Response::Err(code::OUT_OF_RANGE)));
                    return;
                }
                // Bounded by the caps, so counting this client's waiters is cheap.
                let mine = self.reads.iter().filter(|r| r.client == w.client).count();
                if self.reads.len() >= MAX_INFLIGHT_READS || mine >= MAX_INFLIGHT_READS_PER_CLIENT {
                    out.push(Self::reply(w, Response::Err(code::BUSY)));
                    return;
                }
                self.reads.push_back(w);
                out.push(Output::Tail(chain::Input::Read {
                    offset,
                    len: len as usize,
                }));
            }
            Request::Write { offset, data } => {
                if data.is_empty() {
                    out.push(Self::reply(w, Response::Err(code::EMPTY_WRITE)));
                    return;
                }
                let mine = self
                    .writes
                    .values()
                    .filter(|r| r.client == w.client)
                    .count();
                if self.writes.len() >= MAX_INFLIGHT_WRITES
                    || mine >= MAX_INFLIGHT_WRITES_PER_CLIENT
                {
                    // Refused before a token is spent or anything reaches the head, so the
                    // client can retry the same write later without ambiguity.
                    out.push(Self::reply(w, Response::Err(code::BUSY)));
                    return;
                }
                let token = self.next_token;
                self.next_token += 1;
                self.writes.insert(token, w);
                out.push(Output::Head(chain::Input::ClientWrite {
                    token,
                    offset,
                    data,
                }));
            }
            Request::Flush => {
                if self.writes.is_empty() {
                    out.push(Self::reply(w, Response::Ok));
                    return;
                }
                let mine = self
                    .flushes
                    .iter()
                    .filter(|f| f.waiter.client == w.client)
                    .count();
                if self.flushes.len() >= MAX_INFLIGHT_FLUSHES
                    || mine >= MAX_INFLIGHT_FLUSHES_PER_CLIENT
                {
                    // Only the flush is refused; the writes it would have waited for stay
                    // in flight and still complete, and a retried flush then sees them done.
                    out.push(Self::reply(w, Response::Err(code::BUSY)));
                    return;
                }
                self.flushes.push(Flush {
                    waiter: w,
                    waiting_for: self.writes.keys().copied().collect(),
                });
            }
        }
    }

    fn finish_write(&mut self, token: u64, resp: Response, out: &mut Vec<Output>) {
        let Some(w) = self.writes.remove(&token) else {
            return; // duplicate or stale completion
        };
        out.push(Self::reply(w, resp));
        for f in &mut self.flushes {
            f.waiting_for.remove(&token);
        }
        let (done, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.flushes)
            .into_iter()
            .partition(|f| f.waiting_for.is_empty());
        self.flushes = rest;
        for f in done {
            out.push(Self::reply(f.waiter, Response::Ok));
        }
    }

    fn head_output(&mut self, o: chain::Output, out: &mut Vec<Output>) {
        match o {
            chain::Output::WriteComplete {
                token: Some(token), ..
            } => self.finish_write(token, Response::Ok, out),
            chain::Output::WriteFailed { token, error } => {
                self.finish_write(token, Response::Err(error_code(&error)), out)
            }
            chain::Output::WriteRejected { token } => {
                self.finish_write(token, Response::Err(code::EMPTY_WRITE), out)
            }
            // A redirect is only produced before the write entered the chain, so the client
            // can retry it safely. The token names exactly which write was refused; other
            // in-flight writes are untouched.
            chain::Output::Redirect {
                token: Some(token), ..
            } => self.finish_write(token, Response::Err(code::UNAVAILABLE), out),
            _ => {}
        }
    }

    fn tail_output(&mut self, o: chain::Output, out: &mut Vec<Output>) {
        let resp = match o {
            chain::Output::ReadDone(Ok(d)) => Response::Data(d),
            chain::Output::ReadDone(Err(e)) => Response::Err(error_code(&e)),
            chain::Output::Redirect { .. } => Response::Err(code::UNAVAILABLE),
            _ => return,
        };
        if let Some(w) = self.reads.pop_front() {
            out.push(Self::reply(w, resp));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{Chain, Message, NodeId, Replica};
    use crate::extent::{ExtentStore, MemBackend};

    fn n(i: u64) -> NodeId {
        NodeId(i)
    }

    /// Three replicas, a server, and an in-process message queue between the replicas.
    struct Rig {
        server: ShareServer,
        replicas: BTreeMap<NodeId, Replica<MemBackend>>,
        chain: Chain,
        queue: VecDeque<(NodeId, NodeId, Message)>,
        /// Messages to this node are kept in the queue instead of being delivered.
        held: Option<NodeId>,
        replies: Vec<(ClientId, u64, Response)>,
    }

    impl Rig {
        fn new() -> Self {
            let chain = Chain::new(vec![n(1), n(2), n(3)], 1);
            let replicas = chain
                .nodes
                .iter()
                .map(|&id| {
                    let store = ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap();
                    (id, Replica::new(id, chain.clone(), store))
                })
                .collect();
            Self {
                server: ShareServer::new(),
                replicas,
                chain,
                queue: VecDeque::new(),
                held: None,
                replies: Vec::new(),
            }
        }

        fn submit(&mut self, client: u64, id: u64, req: Request) {
            let outs = self.server.step(Input::Request {
                client: ClientId(client),
                id,
                req,
            });
            self.run(outs);
        }

        fn run(&mut self, outs: Vec<Output>) {
            let mut work: VecDeque<Output> = outs.into();
            while let Some(o) = work.pop_front() {
                let (node, input, head) = match o {
                    Output::Reply { client, id, resp } => {
                        self.replies.push((client, id, resp));
                        continue;
                    }
                    Output::Head(i) => (self.chain.head().unwrap(), i, true),
                    Output::Tail(i) => (self.chain.tail().unwrap(), i, false),
                };
                for r in self.replicas.get_mut(&node).unwrap().step(input) {
                    match r {
                        chain::Output::Send { to, msg } => self.queue.push_back((node, to, msg)),
                        other => {
                            let i = if head {
                                Input::HeadOutput(other)
                            } else {
                                Input::TailOutput(other)
                            };
                            work.extend(self.server.step(i));
                        }
                    }
                }
            }
        }

        /// Delivers queued messages (except those to the held node) until none is deliverable.
        fn pump(&mut self) {
            loop {
                let Some(pos) = self
                    .queue
                    .iter()
                    .position(|(_, to, _)| Some(*to) != self.held)
                else {
                    return;
                };
                let (from, to, msg) = self.queue.remove(pos).unwrap();
                let mut outs = Vec::new();
                for r in self
                    .replicas
                    .get_mut(&to)
                    .unwrap()
                    .step(chain::Input::Recv { from, msg })
                {
                    match r {
                        chain::Output::Send { to: t, msg } => self.queue.push_back((to, t, msg)),
                        other if Some(to) == self.chain.head() => {
                            outs.extend(self.server.step(Input::HeadOutput(other)))
                        }
                        _ => {}
                    }
                }
                self.run(outs);
            }
        }

        fn reply(&self, client: u64, id: u64) -> Option<&Response> {
            self.replies
                .iter()
                .find(|(c, i, _)| *c == ClientId(client) && *i == id)
                .map(|(_, _, r)| r)
        }
    }

    fn write(offset: u64, data: &[u8]) -> Request {
        Request::Write {
            offset,
            data: data.to_vec(),
        }
    }

    #[test]
    fn codec_round_trips() {
        let reqs = [
            Request::Read { offset: 7, len: 99 },
            write(3, b"hello"),
            Request::Flush,
        ];
        for (i, r) in reqs.iter().enumerate() {
            let buf = encode_request(i as u64 + 40, r);
            assert_eq!(
                decode_request(&buf),
                Ok((i as u64 + 40, r.clone(), buf.len()))
            );
        }
        for r in [
            Response::Data(vec![1, 2, 3]),
            Response::Ok,
            Response::Err(4),
        ] {
            let buf = encode_response(5, &r);
            assert_eq!(decode_response(&buf), Ok((5, r, buf.len())));
        }
        // Two frames back to back: the consumed length lets a stream decoder continue.
        let mut two = encode_request(1, &Request::Flush);
        let first = two.len();
        two.extend(encode_request(2, &write(0, b"x")));
        let (id, _, used) = decode_request(&two).unwrap();
        assert_eq!((id, used), (1, first));
        assert_eq!(decode_request(&two[used..]).unwrap().0, 2);
    }

    #[test]
    fn codec_rejects_bad_frames() {
        let good = encode_request(1, &write(0, b"abcdef"));
        // Every strict prefix is truncated, never a panic or a success.
        for cut in 0..good.len() {
            assert_eq!(
                decode_request(&good[..cut]),
                Err(DecodeError::Truncated),
                "cut {cut}"
            );
        }
        // Flipping any bit after the length prefix is detected (CRC or version).
        for i in 4..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 0x01;
            let e = decode_request(&bad).unwrap_err();
            assert!(
                matches!(e, DecodeError::Corrupt | DecodeError::BadVersion(_)),
                "byte {i}"
            );
        }
        // Oversized and undersized length prefixes.
        let mut big = good.clone();
        big[..4].copy_from_slice(&((MAX_FRAME_BODY as u32) + 1).to_le_bytes());
        assert_eq!(decode_request(&big), Err(DecodeError::Oversized));
        let mut small = good.clone();
        small[..4].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(decode_request(&small), Err(DecodeError::Oversized));
        // A valid frame of the wrong kind for the decoder is malformed, not a panic.
        let resp = encode_response(1, &Response::Ok);
        assert_eq!(decode_request(&resp), Err(DecodeError::Malformed));
        // A read longer than any response can carry is refused.
        let huge = encode_request(
            1,
            &Request::Read {
                offset: 0,
                len: u32::MAX,
            },
        );
        assert_eq!(decode_request(&huge), Err(DecodeError::Oversized));
    }

    #[test]
    fn unknown_version_is_rejected() {
        let mut f = encode_request(1, &Request::Flush);
        f[4] = 9;
        let crc = crc32(&f[4..f.len() - 4]);
        let l = f.len();
        f[l - 4..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(decode_request(&f), Err(DecodeError::BadVersion(9)));
    }

    #[test]
    fn two_clients_see_each_others_disjoint_writes() {
        let mut r = Rig::new();
        r.submit(1, 1, write(0, b"AAAA"));
        r.submit(2, 1, write(4, b"BBBB"));
        r.pump();
        assert_eq!(r.reply(1, 1), Some(&Response::Ok));
        assert_eq!(r.reply(2, 1), Some(&Response::Ok));
        r.submit(2, 2, Request::Read { offset: 0, len: 4 });
        r.submit(1, 2, Request::Read { offset: 4, len: 4 });
        assert_eq!(r.reply(2, 2), Some(&Response::Data(b"AAAA".to_vec())));
        assert_eq!(r.reply(1, 2), Some(&Response::Data(b"BBBB".to_vec())));
    }

    #[test]
    fn later_acked_write_wins_for_every_reader() {
        let mut r = Rig::new();
        r.submit(1, 1, write(0, b"old!"));
        r.pump();
        r.submit(2, 1, write(0, b"new!"));
        r.pump();
        assert_eq!(r.reply(2, 1), Some(&Response::Ok));
        for (c, id) in [(1, 2), (2, 2), (3, 1)] {
            r.submit(c, id, Request::Read { offset: 0, len: 4 });
            assert_eq!(
                r.reply(c, id),
                Some(&Response::Data(b"new!".to_vec())),
                "client {c}"
            );
        }
    }

    #[test]
    fn write_is_not_acked_before_the_tail_ack() {
        let mut r = Rig::new();
        r.held = Some(n(3)); // the tail receives nothing
        r.submit(1, 1, write(0, b"data"));
        r.pump();
        assert!(
            r.reply(1, 1).is_none(),
            "acked without the tail: {:?}",
            r.replies
        );
        assert_eq!(r.server.inflight_writes(), 1);
        // A flush issued meanwhile is held back too.
        r.submit(1, 2, Request::Flush);
        assert!(r.reply(1, 2).is_none());
        // The tail still serves reads, but it has not seen the write yet.
        r.submit(2, 1, Request::Read { offset: 0, len: 4 });
        assert_eq!(r.reply(2, 1), Some(&Response::Err(code::OUT_OF_RANGE)));
        r.held = None;
        r.pump();
        assert_eq!(r.reply(1, 1), Some(&Response::Ok));
        assert_eq!(r.reply(1, 2), Some(&Response::Ok));
        r.submit(2, 2, Request::Read { offset: 0, len: 4 });
        assert_eq!(r.reply(2, 2), Some(&Response::Data(b"data".to_vec())));
    }

    #[test]
    fn flush_waits_only_for_earlier_writes_and_replies_carry_request_ids() {
        let mut r = Rig::new();
        r.submit(1, 10, Request::Flush); // nothing in flight: immediate
        assert_eq!(r.reply(1, 10), Some(&Response::Ok));
        r.held = Some(n(3));
        r.submit(1, 11, write(0, b"1111"));
        r.submit(1, 12, Request::Flush);
        r.submit(1, 13, write(4, b"2222")); // after the flush
        r.held = None;
        r.pump();
        // Pipelined: each response is matched by its own id.
        assert_eq!(r.reply(1, 11), Some(&Response::Ok));
        assert_eq!(r.reply(1, 12), Some(&Response::Ok));
        assert_eq!(r.reply(1, 13), Some(&Response::Ok));
        let pos = |id| r.replies.iter().position(|(_, i, _)| *i == id).unwrap();
        assert!(pos(11) < pos(12));
    }

    #[test]
    fn empty_write_and_bad_reads_are_errors_not_hangs() {
        let mut r = Rig::new();
        r.submit(1, 1, write(0, b""));
        assert_eq!(r.reply(1, 1), Some(&Response::Err(code::EMPTY_WRITE)));
        r.submit(1, 2, Request::Read { offset: 0, len: 1 });
        assert_eq!(r.reply(1, 2), Some(&Response::Err(code::OUT_OF_RANGE)));
        r.submit(
            1,
            3,
            Request::Read {
                offset: 0,
                len: u32::MAX,
            },
        );
        assert_eq!(r.reply(1, 3), Some(&Response::Err(code::OUT_OF_RANGE)));
        assert_eq!(r.server.inflight_writes(), 0);
    }

    #[test]
    fn redirect_fails_only_the_write_it_names() {
        // Two writes in flight (tokens 0 and 1) plus a flush waiting on both. The head
        // then redirects the first, older write: only that client is failed, the second
        // write stays in flight and can still complete, and the flush then answers.
        let mut server = ShareServer::new();
        let mut replies = Vec::new();
        let collect = |outs: Vec<Output>, replies: &mut Vec<(ClientId, u64, Response)>| {
            for o in outs {
                if let Output::Reply { client, id, resp } = o {
                    replies.push((client, id, resp));
                }
            }
        };
        for (client, id, offset) in [(1, 1, 0), (2, 1, 4)] {
            let outs = server.step(Input::Request {
                client: ClientId(client),
                id,
                req: write(offset, b"data"),
            });
            collect(outs, &mut replies);
        }
        let outs = server.step(Input::Request {
            client: ClientId(1),
            id: 2,
            req: Request::Flush,
        });
        collect(outs, &mut replies);
        assert_eq!(server.inflight_writes(), 2);

        let outs = server.step(Input::HeadOutput(chain::Output::Redirect {
            to: Some(n(9)),
            token: Some(0),
        }));
        collect(outs, &mut replies);
        assert_eq!(
            replies,
            vec![(ClientId(1), 1, Response::Err(code::UNAVAILABLE))],
            "the redirect must fail the named write only"
        );
        assert_eq!(server.inflight_writes(), 1);

        let outs = server.step(Input::HeadOutput(chain::Output::WriteComplete {
            seq: 1,
            token: Some(1),
        }));
        collect(outs, &mut replies);
        assert_eq!(
            replies,
            vec![
                (ClientId(1), 1, Response::Err(code::UNAVAILABLE)),
                (ClientId(2), 1, Response::Ok),
                (ClientId(1), 2, Response::Ok),
            ]
        );
        assert_eq!(server.inflight_writes(), 0);
    }

    /// Submits one request directly to a server (no replicas): returns its outputs.
    fn submit(server: &mut ShareServer, client: u64, id: u64, req: Request) -> Vec<Output> {
        server.step(Input::Request {
            client: ClientId(client),
            id,
            req,
        })
    }

    fn only_reply(outs: &[Output]) -> Option<(ClientId, u64, &Response)> {
        match outs {
            [Output::Reply { client, id, resp }] => Some((*client, *id, resp)),
            _ => None,
        }
    }

    #[test]
    fn write_caps_refuse_with_busy_and_recover_after_completion() {
        let mut server = ShareServer::new();
        // Client 1 fills its per-client share; nothing completes (the chain is stuck).
        for id in 0..MAX_INFLIGHT_WRITES_PER_CLIENT as u64 {
            let outs = submit(&mut server, 1, id, write(0, b"data"));
            assert!(
                matches!(outs[..], [Output::Head(_)]),
                "write {id} refused early"
            );
        }
        // Past the per-client cap: explicit BUSY, and nothing reaches the head.
        let outs = submit(&mut server, 1, 999, write(0, b"data"));
        assert_eq!(
            only_reply(&outs),
            Some((ClientId(1), 999, &Response::Err(code::BUSY)))
        );
        assert_eq!(server.inflight_writes(), MAX_INFLIGHT_WRITES_PER_CLIENT);
        // Another client is not starved by client 1: it can fill its own share too.
        for client in 2..=4u64 {
            for id in 0..MAX_INFLIGHT_WRITES_PER_CLIENT as u64 {
                let outs = submit(&mut server, client, id, write(0, b"data"));
                assert!(matches!(outs[..], [Output::Head(_)]));
            }
        }
        assert_eq!(server.inflight_writes(), MAX_INFLIGHT_WRITES);
        // The total cap now refuses even a client with nothing in flight.
        let outs = submit(&mut server, 5, 1, write(0, b"data"));
        assert_eq!(
            only_reply(&outs),
            Some((ClientId(5), 1, &Response::Err(code::BUSY)))
        );
        // An accepted write still completes normally past the cap (token 0 is client 1's
        // first), and the freed slot lets both the total and client 1 accept again.
        let outs = server.step(Input::HeadOutput(chain::Output::WriteComplete {
            seq: 0,
            token: Some(0),
        }));
        assert_eq!(only_reply(&outs), Some((ClientId(1), 0, &Response::Ok)));
        let outs = submit(&mut server, 1, 1000, write(0, b"data"));
        assert!(
            matches!(outs[..], [Output::Head(_)]),
            "capacity did not recover"
        );
        assert_eq!(server.inflight_writes(), MAX_INFLIGHT_WRITES);
    }

    #[test]
    fn read_caps_refuse_with_busy_and_recover_after_completion() {
        let mut server = ShareServer::new();
        let read = || Request::Read { offset: 0, len: 4 };
        for id in 0..MAX_INFLIGHT_READS_PER_CLIENT as u64 {
            let outs = submit(&mut server, 1, id, read());
            assert!(
                matches!(outs[..], [Output::Tail(_)]),
                "read {id} refused early"
            );
        }
        // Past the per-client cap: explicit BUSY, and nothing reaches the tail.
        let outs = submit(&mut server, 1, 999, read());
        assert_eq!(
            only_reply(&outs),
            Some((ClientId(1), 999, &Response::Err(code::BUSY)))
        );
        assert_eq!(server.inflight_reads(), MAX_INFLIGHT_READS_PER_CLIENT);
        for client in 2..=4u64 {
            for id in 0..MAX_INFLIGHT_READS_PER_CLIENT as u64 {
                let outs = submit(&mut server, client, id, read());
                assert!(matches!(outs[..], [Output::Tail(_)]));
            }
        }
        assert_eq!(server.inflight_reads(), MAX_INFLIGHT_READS);
        // The total cap refuses a fresh client too.
        let outs = submit(&mut server, 5, 1, read());
        assert_eq!(
            only_reply(&outs),
            Some((ClientId(5), 1, &Response::Err(code::BUSY)))
        );
        // The oldest accepted read still answers normally (FIFO: client 1, id 0), and the
        // freed slot is usable again by the refused client.
        let outs = server.step(Input::TailOutput(chain::Output::ReadDone(Ok(
            b"data".to_vec()
        ))));
        assert_eq!(
            only_reply(&outs),
            Some((ClientId(1), 0, &Response::Data(b"data".to_vec())))
        );
        let outs = submit(&mut server, 5, 2, read());
        assert!(
            matches!(outs[..], [Output::Tail(_)]),
            "capacity did not recover"
        );
        assert_eq!(server.inflight_reads(), MAX_INFLIGHT_READS);
    }

    #[test]
    fn flush_caps_refuse_with_busy_without_losing_writes_and_recover() {
        let mut server = ShareServer::new();
        // One write in flight (token 0); flushes wait for it.
        let outs = submit(&mut server, 1, 0, write(0, b"data"));
        assert!(matches!(outs[..], [Output::Head(_)]));
        for id in 1..=MAX_INFLIGHT_FLUSHES_PER_CLIENT as u64 {
            let outs = submit(&mut server, 1, id, Request::Flush);
            assert!(outs.is_empty(), "flush {id} answered or refused early");
        }
        // Past the per-client cap the flush is refused explicitly...
        let outs = submit(&mut server, 1, 999, Request::Flush);
        assert_eq!(
            only_reply(&outs),
            Some((ClientId(1), 999, &Response::Err(code::BUSY)))
        );
        assert_eq!(server.inflight_flushes(), MAX_INFLIGHT_FLUSHES_PER_CLIENT);
        // ...while other clients fill the rest of the total.
        for client in 2..=4u64 {
            for id in 0..MAX_INFLIGHT_FLUSHES_PER_CLIENT as u64 {
                let outs = submit(&mut server, client, id, Request::Flush);
                assert!(outs.is_empty());
            }
        }
        assert_eq!(server.inflight_flushes(), MAX_INFLIGHT_FLUSHES);
        let outs = submit(&mut server, 5, 1, Request::Flush);
        assert_eq!(
            only_reply(&outs),
            Some((ClientId(5), 1, &Response::Err(code::BUSY)))
        );
        // A second write arrives, then the first completes: every accepted flush answers
        // Ok (the refused flushes did not lose or block the writes), the second write is
        // untouched, and flush capacity is free again while it is still in flight.
        let outs = submit(&mut server, 2, 100, write(4, b"more"));
        assert!(matches!(outs[..], [Output::Head(_)]));
        let outs = server.step(Input::HeadOutput(chain::Output::WriteComplete {
            seq: 0,
            token: Some(0),
        }));
        let replies: Vec<_> = outs
            .iter()
            .filter_map(|o| match o {
                Output::Reply { client, id, resp } => Some((*client, *id, resp.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            replies.len(),
            1 + MAX_INFLIGHT_FLUSHES,
            "write plus every flush"
        );
        assert_eq!(replies[0], (ClientId(1), 0, Response::Ok));
        assert!(replies[1..].iter().all(|(_, _, r)| *r == Response::Ok));
        assert!(
            !replies.iter().any(|(_, id, _)| *id == 999),
            "refused flush must not later answer Ok"
        );
        assert_eq!(server.inflight_flushes(), 0);
        assert_eq!(server.inflight_writes(), 1);
        // Capacity recovered: a new flush is accepted and waits for the remaining write.
        let outs = submit(&mut server, 5, 2, Request::Flush);
        assert!(outs.is_empty(), "flush after recovery was refused");
        let outs = server.step(Input::HeadOutput(chain::Output::WriteComplete {
            seq: 1,
            token: Some(1),
        }));
        assert_eq!(outs.len(), 2, "remaining write and its flush");
        assert_eq!(server.inflight_writes(), 0);
        assert_eq!(server.inflight_flushes(), 0);
    }
}
