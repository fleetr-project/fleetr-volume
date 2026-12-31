//! Node-local extent block store (sans-IO).
//!
//! A volume is a flat byte range split into fixed-size extents. Each extent is stored in a
//! [`Backend`] as `payload (extent_size bytes) || crc32 (4 bytes, little endian)`. The core never
//! performs real I/O: the backend is a trait, and [`MemBackend`] is the deterministic in-memory
//! implementation used by tests and the simulator.
//!
//! # Durable metadata
//!
//! Besides extents, the backend holds durable metadata in two slots that can never collide with
//! a user extent id: a base record ([`Backend::read_meta`] / [`Backend::write_meta`]: magic
//! `FXM1`, extent size, logical size, generation and the dirty map (extent -> generation of its
//! last write), followed by a CRC-32 of everything before it) and an append-only delta log
//! ([`Backend::read_meta_deltas`] / [`Backend::append_meta_delta`]) of small framed, CRC-checked
//! records applied on top of the base on open. A corrupt or mismatching base record is
//! [`Error::CorruptMeta`] on open, never a silent reset to generation 0. A torn tail delta (a
//! partial or CRC-failing final record, as a power cut mid-append leaves) is ignored and
//! truncated on open, so later appends stay reachable; replay stops at the first bad record.
//! When the delta log grows past the base record's size it is compacted: the base record is
//! rewritten with the current state first and the log truncated second, so a crash between the
//! two replays the old deltas over the new base, which is a no-op because replay only ever takes
//! the maximum generation per extent and the maximum `size`/`generation`. A write therefore
//! persists O(touched extents) metadata bytes, plus an amortised share of compaction.
//!
//! Crash-consistency contract: a write is three durable steps, in this order:
//!
//! 1. **Intent delta**: appended with the touched extents marked dirty at `generation + 1`, while
//!    `size` and `generation` keep their previous values.
//! 2. The extents themselves.
//! 3. The **commit delta** with the new `size` and `generation`.
//!
//! A crash after step 1 or 2 reopens with the previous `size` and `generation` (they never run
//! ahead of the data), but `dirty_since(previous_generation)` already lists every extent the
//! crashed write may have changed. Over-reporting dirtiness is safe (a peer re-copies an extent
//! whose bytes may be unchanged); under-reporting is not (a peer would believe it is in sync while
//! the bytes differ). Dirty entries above `generation()` after such a reopen are legitimate and
//! are overwritten by the next write that touches the same extent. [`ExtentStore::install`]
//! follows the same three steps with the target generation. [`ExtentStore::install_repaired`]
//! is the exception: it restores bytes the store already accounts for, so it changes no
//! metadata and appends no delta; a torn repair write is a CRC mismatch the next scrub
//! pass repairs again. A backend without a record (written
//! before this record existed) reopens with the derived size, generation 0 and an empty dirty
//! map, and gets a record on its next write.
//!
//! Cost: two small delta appends per write, each fsynced by the on-disk backend
//! ([`crate::file_backend::FileBackend`]) on top of the extent fsyncs; shortcut: not merged
//! into one because the intent must be durable before the first extent byte changes. Revisit
//! only with a backend that can make intent + extents durable in one ordered flush.

use std::collections::BTreeMap;
use std::fmt;

/// Default extent size: 1 MiB.
pub const DEFAULT_EXTENT_SIZE: u32 = 1 << 20;

/// Maximum length of a single `read`. Larger ranges go through
/// [`ExtentStore::read_chunks`], which yields bounded chunks instead of one capped `Vec`.
pub const MAX_READ_LEN: usize = 64 << 20;

/// Default chunk length yielded by [`ExtentStore::read_chunks`] when the caller does not
/// pick one via [`ExtentStore::read_chunks_with`].
pub const READ_CHUNK_LEN: usize = 1 << 20;

/// Identifier of an extent: its index inside the volume (`offset / extent_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExtentId(pub u64);

/// Errors returned by the extent store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The stored CRC (or length) of this extent does not match its payload.
    Corrupt(ExtentId),
    /// The metadata record is damaged or was written for a different extent size.
    CorruptMeta,
    /// The configured extent size is zero.
    InvalidExtentSize,
    /// A replica's state is not a prefix of the chain's history: it applied writes the
    /// chain never saw, so it must be wiped and rejoined empty, never merged.
    Diverged,
    /// A joining replica has not yet been verified against its predecessor, so it does
    /// not serve reads or writes as a member yet.
    Unverified,
    /// `offset + len` does not fit in a `u64`.
    OutOfRange,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Corrupt(id) => write!(f, "extent {} is corrupt", id.0),
            Error::CorruptMeta => write!(f, "volume metadata record is corrupt"),
            Error::InvalidExtentSize => write!(f, "extent size must be non-zero"),
            Error::Diverged => write!(f, "replica state diverged from the chain history"),
            Error::Unverified => write!(f, "replica join has not been verified yet"),
            Error::OutOfRange => write!(f, "offset + length overflows u64"),
        }
    }
}

impl std::error::Error for Error {}

/// Storage for raw extent blobs. Implementations do the real I/O; the core stays sans-IO.
pub trait Backend {
    /// Returns the stored blob of an extent, or `None` if it was never written.
    fn read(&self, id: ExtentId) -> Option<Vec<u8>>;
    /// Replaces the blob of an extent.
    fn write(&mut self, id: ExtentId, bytes: Vec<u8>);
    /// Lists all stored extents in ascending order.
    fn list(&self) -> Vec<ExtentId>;
    /// Returns the metadata record, or `None` if none was ever written.
    fn read_meta(&self) -> Option<Vec<u8>>;
    /// Replaces the metadata record. Must not affect extents.
    fn write_meta(&mut self, bytes: Vec<u8>);
    /// Returns the whole metadata delta log (concatenated delta records), empty if none.
    fn read_meta_deltas(&self) -> Vec<u8>;
    /// Appends one delta record to the metadata delta log. Must not affect extents or the
    /// metadata record. A power cut mid-append may leave a torn tail, which open ignores.
    fn append_meta_delta(&mut self, bytes: Vec<u8>);
    /// Truncates the metadata delta log to `len` bytes (`len` never exceeds its current
    /// length). Used to drop a torn tail on open and to clear the log after compaction.
    fn truncate_meta_deltas(&mut self, len: usize);
}

/// Deterministic in-memory backend.
#[derive(Debug, Default, Clone)]
pub struct MemBackend {
    extents: BTreeMap<ExtentId, Vec<u8>>,
    meta: Option<Vec<u8>>,
    meta_deltas: Vec<u8>,
}

impl MemBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Test hook: mutable access to a stored blob, used to simulate bit rot.
    pub fn blob_mut(&mut self, id: ExtentId) -> Option<&mut Vec<u8>> {
        self.extents.get_mut(&id)
    }

    /// Test hook: mutable access to the metadata record.
    pub fn meta_mut(&mut self) -> Option<&mut Vec<u8>> {
        self.meta.as_mut()
    }

    /// Test hook: mutable access to the metadata delta log, used to simulate a torn tail.
    pub fn meta_deltas_mut(&mut self) -> &mut Vec<u8> {
        &mut self.meta_deltas
    }

    /// Test hook: drops the metadata record and delta log, as in a backend written before
    /// either existed.
    pub fn clear_meta(&mut self) {
        self.meta = None;
        self.meta_deltas.clear();
    }
}

impl Backend for MemBackend {
    fn read(&self, id: ExtentId) -> Option<Vec<u8>> {
        self.extents.get(&id).cloned()
    }

    fn write(&mut self, id: ExtentId, bytes: Vec<u8>) {
        self.extents.insert(id, bytes);
    }

    fn list(&self) -> Vec<ExtentId> {
        self.extents.keys().copied().collect()
    }

    fn read_meta(&self) -> Option<Vec<u8>> {
        self.meta.clone()
    }

    fn write_meta(&mut self, bytes: Vec<u8>) {
        self.meta = Some(bytes);
    }

    fn read_meta_deltas(&self) -> Vec<u8> {
        self.meta_deltas.clone()
    }

    fn append_meta_delta(&mut self, bytes: Vec<u8>) {
        self.meta_deltas.extend_from_slice(&bytes);
    }

    fn truncate_meta_deltas(&mut self, len: usize) {
        self.meta_deltas.truncate(len);
    }
}

/// Lookup table for CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320),
/// generated at compile time: entry `i` is the remainder of byte `i` after
/// eight reflected polynomial divisions.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    !crc
}

const META_MAGIC: &[u8; 4] = b"FXM1";

fn encode_meta(
    extent_size: u32,
    size: u64,
    generation: u64,
    dirty: &BTreeMap<ExtentId, u64>,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(36 + dirty.len() * 16);
    v.extend_from_slice(META_MAGIC);
    v.extend_from_slice(&extent_size.to_le_bytes());
    v.extend_from_slice(&size.to_le_bytes());
    v.extend_from_slice(&generation.to_le_bytes());
    v.extend_from_slice(&(dirty.len() as u64).to_le_bytes());
    for (id, g) in dirty {
        v.extend_from_slice(&id.0.to_le_bytes());
        v.extend_from_slice(&g.to_le_bytes());
    }
    let crc = crc32(&v);
    v.extend_from_slice(&crc.to_le_bytes());
    v
}

type Meta = (u64, u64, BTreeMap<ExtentId, u64>);

fn decode_meta(raw: &[u8], extent_size: u32) -> Result<Meta, Error> {
    if raw.len() < 36 || &raw[..4] != META_MAGIC {
        return Err(Error::CorruptMeta);
    }
    let (body, crc) = raw.split_at(raw.len() - 4);
    if crc32(body) != u32::from_le_bytes(crc.try_into().expect("4 bytes")) {
        return Err(Error::CorruptMeta);
    }
    let u64_at = |i: usize| u64::from_le_bytes(body[i..i + 8].try_into().expect("8 bytes"));
    if u32::from_le_bytes(body[4..8].try_into().expect("4 bytes")) != extent_size {
        return Err(Error::CorruptMeta);
    }
    let (size, generation, count) = (u64_at(8), u64_at(16), u64_at(24));
    if count.checked_mul(16) != Some((body.len() - 32) as u64) {
        return Err(Error::CorruptMeta);
    }
    let dirty = (0..count as usize)
        .map(|i| (ExtentId(u64_at(32 + i * 16)), u64_at(40 + i * 16)))
        .collect();
    Ok((size, generation, dirty))
}

const DELTA_MAGIC: &[u8; 4] = b"FXD1";
const DELTA_INTENT: u8 = 1;
const DELTA_COMMIT: u8 = 2;
/// Fixed part of a delta record: magic, kind, generation, size, id count and CRC.
const DELTA_FIXED_LEN: usize = 33;

fn encode_delta(kind: u8, generation: u64, size: u64, ids: &[ExtentId]) -> Vec<u8> {
    let mut v = Vec::with_capacity(DELTA_FIXED_LEN + ids.len() * 8);
    v.extend_from_slice(DELTA_MAGIC);
    v.push(kind);
    v.extend_from_slice(&generation.to_le_bytes());
    v.extend_from_slice(&size.to_le_bytes());
    v.extend_from_slice(&(ids.len() as u64).to_le_bytes());
    for id in ids {
        v.extend_from_slice(&id.0.to_le_bytes());
    }
    let crc = crc32(&v);
    v.extend_from_slice(&crc.to_le_bytes());
    v
}

/// Replays delta records over `(size, generation, dirty)` and returns the length of the valid
/// prefix. Replay stops at the first incomplete or CRC-failing record (a torn tail); everything
/// from there on is ignored. Applying a record only ever raises values (per-extent generation,
/// and for commits `size`/`generation`), so replaying deltas already folded into the base record
/// by an interrupted compaction changes nothing.
fn replay_deltas(
    raw: &[u8],
    size: &mut u64,
    generation: &mut u64,
    dirty: &mut BTreeMap<ExtentId, u64>,
) -> usize {
    let mut at = 0;
    while raw.len() - at >= DELTA_FIXED_LEN {
        let rec = &raw[at..];
        if &rec[..4] != DELTA_MAGIC || !matches!(rec[4], DELTA_INTENT | DELTA_COMMIT) {
            break;
        }
        let u64_at = |i: usize| u64::from_le_bytes(rec[i..i + 8].try_into().expect("8 bytes"));
        let (gen, rec_size, count) = (u64_at(5), u64_at(13), u64_at(21));
        let Some(total) = count
            .checked_mul(8)
            .and_then(|n| n.checked_add(DELTA_FIXED_LEN as u64))
            .and_then(|n| usize::try_from(n).ok())
        else {
            break;
        };
        if rec.len() < total {
            break;
        }
        let (body, crc) = rec[..total].split_at(total - 4);
        if crc32(body) != u32::from_le_bytes(crc.try_into().expect("4 bytes")) {
            break;
        }
        for i in 0..count as usize {
            let id = ExtentId(u64_at(29 + i * 8));
            let entry = dirty.entry(id).or_insert(gen);
            *entry = (*entry).max(gen);
        }
        if rec[4] == DELTA_COMMIT {
            *generation = (*generation).max(gen);
            *size = (*size).max(rec_size);
        }
        at += total;
    }
    at
}

/// An extent-based volume on top of a [`Backend`].
#[derive(Debug)]
pub struct ExtentStore<B: Backend> {
    backend: B,
    extent_size: u32,
    size: u64,
    generation: u64,
    /// Generation of the last write that touched each extent. Persisted as the base record plus
    /// intent/commit deltas, never re-serialised whole per write.
    dirty: BTreeMap<ExtentId, u64>,
    /// Length of the durable base record, or `None` if none was ever written.
    base_len: Option<usize>,
    /// Length of the durable delta log's valid prefix.
    delta_len: usize,
}

impl<B: Backend> ExtentStore<B> {
    /// Creates a store with the default 1 MiB extent size.
    pub fn new(backend: B) -> Self {
        Self::with_extent_size(backend, DEFAULT_EXTENT_SIZE).expect("default extent size is valid")
    }

    /// Creates a store with a custom extent size.
    pub fn with_extent_size(mut backend: B, extent_size: u32) -> Result<Self, Error> {
        if extent_size == 0 {
            return Err(Error::InvalidExtentSize);
        }
        let (mut size, mut generation, mut dirty, base_len) = match backend.read_meta() {
            Some(raw) => {
                let (size, generation, dirty) = decode_meta(&raw, extent_size)?;
                (size, generation, dirty, Some(raw.len()))
            }
            None => {
                // Legacy backend without a record: extent-aligned upper bound of the highest
                // stored extent, saturating at `u64::MAX` for the topmost extents.
                let size = backend.list().last().map_or(0, |id| {
                    id.0.saturating_add(1)
                        .saturating_mul(u64::from(extent_size))
                });
                (size, 0, BTreeMap::new(), None)
            }
        };
        let deltas = backend.read_meta_deltas();
        let valid = replay_deltas(&deltas, &mut size, &mut generation, &mut dirty);
        if valid < deltas.len() {
            // Drop the torn tail so future appends are not stranded behind it.
            backend.truncate_meta_deltas(valid);
        }
        Ok(Self {
            backend,
            extent_size,
            size,
            generation,
            dirty,
            base_len,
            delta_len: valid,
        })
    }

    pub fn extent_size(&self) -> u32 {
        self.extent_size
    }

    /// Logical size: the high-water mark of written bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Monotonically increasing counter, bumped by every non-empty write.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Extents written at a generation strictly greater than `generation`, in ascending order.
    pub fn dirty_since(&self, generation: u64) -> Vec<ExtentId> {
        self.dirty
            .iter()
            .filter(|(_, &g)| g > generation)
            .map(|(&id, _)| id)
            .collect()
    }

    /// Generation of the last write (or install) that touched `id`, from the dirty map.
    /// A never-written extent has generation 0, as does a stored extent with no dirty
    /// entry (a legacy backend written before the metadata record existed).
    pub fn extent_generation(&self, id: ExtentId) -> u64 {
        self.dirty.get(&id).copied().unwrap_or(0)
    }

    /// Per-extent generations of every stored extent, for repair planning: one entry
    /// per stored extent, so the map grows with the volume's stored extent count.
    /// Never-written extents are absent and read as generation 0 (see
    /// [`Self::extent_generation`]).
    pub fn extent_generations(&self) -> BTreeMap<ExtentId, u64> {
        self.backend
            .list()
            .into_iter()
            .map(|id| (id, self.extent_generation(id)))
            .collect()
    }

    /// Returns the verified payload of one extent (all zeros if never written). Used to ship
    /// extents to a lagging replica.
    pub fn read_extent(&self, id: ExtentId) -> Result<Vec<u8>, Error> {
        self.load(id)
    }

    /// Installs whole extent payloads received from a peer and moves the store to `generation`
    /// and at least `size`. A payload whose length is not `extent_size` is `Error::Corrupt`, and
    /// a `generation` below the current one is `Error::OutOfRange`; nothing changes on error.
    pub fn install(
        &mut self,
        generation: u64,
        size: u64,
        extents: Vec<(ExtentId, Vec<u8>)>,
    ) -> Result<(), Error> {
        if generation < self.generation {
            return Err(Error::OutOfRange);
        }
        if let Some((id, _)) = extents
            .iter()
            .find(|(_, p)| p.len() != self.extent_size as usize)
        {
            return Err(Error::Corrupt(*id));
        }
        // Intent delta first: the touched extents are dirty at `generation` before any extent
        // byte changes, while the durable size and generation stay at their previous values.
        self.ensure_base();
        let ids: Vec<ExtentId> = extents.iter().map(|(id, _)| *id).collect();
        for id in &ids {
            self.dirty.insert(*id, generation);
        }
        self.append_delta(DELTA_INTENT, generation, &ids);
        for (id, mut payload) in extents {
            let crc = crc32(&payload);
            payload.extend_from_slice(&crc.to_le_bytes());
            self.backend.write(id, payload);
        }
        self.generation = generation;
        self.size = self.size.max(size);
        self.append_delta(DELTA_COMMIT, generation, &[]);
        self.maybe_compact();
        Ok(())
    }

    /// Installs whole extent payloads as a scrub repair: the payload and its checksum
    /// replace the stored bytes, but the dirty map, `generation` and `size` are left
    /// exactly as they were, so a repaired extent keeps the generation of the write
    /// that produced it and `dirty_since` does not re-report it as newly written.
    /// Unlike [`Self::install`] there is no generation/size to move to: repair only
    /// restores bytes the store already accounts for. A payload whose length is not
    /// `extent_size` is `Error::Corrupt` and nothing changes. No intent/commit delta
    /// is appended, because no metadata changes; a crash that tears the payload write
    /// leaves a CRC mismatch that the next scrub pass finds and repairs again.
    pub fn install_repaired(&mut self, extents: Vec<(ExtentId, Vec<u8>)>) -> Result<(), Error> {
        if let Some((id, _)) = extents
            .iter()
            .find(|(_, p)| p.len() != self.extent_size as usize)
        {
            return Err(Error::Corrupt(*id));
        }
        // Persist the current size/generation/dirty map first if no base record
        // exists yet (legacy backend): repairing a never-written extent must not
        // extend the size a reopen would derive from the stored extent list.
        self.ensure_base();
        for (id, mut payload) in extents {
            let crc = crc32(&payload);
            payload.extend_from_slice(&crc.to_le_bytes());
            self.backend.write(id, payload);
        }
        Ok(())
    }

    /// Writes the base record if none exists yet, so a crash during the first write reopens
    /// with the exact previous size/generation instead of the legacy derived size. The dirty
    /// map folded in here was itself built from delta bytes, so this stays amortised O(1) per
    /// delta byte.
    fn ensure_base(&mut self) {
        if self.base_len.is_none() {
            let raw = encode_meta(self.extent_size, self.size, self.generation, &self.dirty);
            self.base_len = Some(raw.len());
            self.backend.write_meta(raw);
        }
    }

    fn append_delta(&mut self, kind: u8, generation: u64, ids: &[ExtentId]) {
        let raw = encode_delta(kind, generation, self.size, ids);
        self.delta_len += raw.len();
        self.backend.append_meta_delta(raw);
    }

    /// Folds the delta log back into the base record once it outgrows the base, keeping replay
    /// bounded. Base first, truncate second: a crash in between replays the old deltas over
    /// the new base, which `replay_deltas` makes a no-op.
    fn maybe_compact(&mut self) {
        if self.delta_len > self.base_len.unwrap_or(36) {
            let raw = encode_meta(self.extent_size, self.size, self.generation, &self.dirty);
            self.base_len = Some(raw.len());
            self.backend.write_meta(raw);
            self.backend.truncate_meta_deltas(0);
            self.delta_len = 0;
        }
    }

    /// Loads and verifies an extent payload; a never-written extent is all zeros.
    fn load(&self, id: ExtentId) -> Result<Vec<u8>, Error> {
        let n = self.extent_size as usize;
        match self.backend.read(id) {
            None => Ok(vec![0; n]),
            Some(blob) => {
                if blob.len() != n + 4 {
                    return Err(Error::Corrupt(id));
                }
                let (payload, crc) = blob.split_at(n);
                let stored = u32::from_le_bytes(crc.try_into().expect("4 bytes"));
                if crc32(payload) != stored {
                    return Err(Error::Corrupt(id));
                }
                Ok(payload.to_vec())
            }
        }
    }

    /// Writes `data` at `offset`, splitting it across extents. All affected extents are verified
    /// before anything is modified, so a corrupt extent leaves the store unchanged.
    pub fn write(&mut self, offset: u64, data: &[u8]) -> Result<(), Error> {
        if data.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(Error::OutOfRange)?;
        let es = u64::from(self.extent_size);
        let mut pending = Vec::new();
        let mut pos = offset;
        while pos < end {
            let id = ExtentId(pos / es);
            let start = (pos % es) as usize;
            let take = ((es - pos % es).min(end - pos)) as usize;
            let mut payload = self.load(id)?;
            let src = (pos - offset) as usize;
            payload[start..start + take].copy_from_slice(&data[src..src + take]);
            pending.push((id, payload));
            pos += take as u64;
        }
        let next = self.generation + 1;
        // Intent delta first (see the module's crash-consistency contract).
        self.ensure_base();
        let ids: Vec<ExtentId> = pending.iter().map(|(id, _)| *id).collect();
        for id in &ids {
            self.dirty.insert(*id, next);
        }
        self.append_delta(DELTA_INTENT, next, &ids);
        for (id, mut payload) in pending {
            let crc = crc32(&payload);
            payload.extend_from_slice(&crc.to_le_bytes());
            self.backend.write(id, payload);
        }
        self.generation = next;
        self.size = self.size.max(end);
        self.append_delta(DELTA_COMMIT, next, &[]);
        self.maybe_compact();
        Ok(())
    }

    /// Reads `len` bytes at `offset`; unwritten ranges inside `size()` read as zeros. A length
    /// above [`MAX_READ_LEN`], or a range that ends beyond `size()` (or overflows `u64`), is
    /// `Error::OutOfRange`, so the result buffer is always bounded by `MAX_READ_LEN`. For a
    /// larger range use [`ExtentStore::read_chunks`].
    pub fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>, Error> {
        let end = offset.checked_add(len as u64).ok_or(Error::OutOfRange)?;
        if len > MAX_READ_LEN || end > self.size {
            return Err(Error::OutOfRange);
        }
        self.read_range(offset, len)
    }

    /// Reads exactly `len` bytes at `offset`, which the caller has already range-checked.
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>, Error> {
        let end = offset + len as u64;
        let es = u64::from(self.extent_size);
        let mut out = Vec::with_capacity(len);
        let mut pos = offset;
        while pos < end {
            let id = ExtentId(pos / es);
            let start = (pos % es) as usize;
            let take = ((es - pos % es).min(end - pos)) as usize;
            let payload = self.load(id)?;
            out.extend_from_slice(&payload[start..start + take]);
            pos += take as u64;
        }
        Ok(out)
    }

    /// Streams `len` bytes at `offset` as an iterator of chunks of at most [`READ_CHUNK_LEN`]
    /// bytes, in order, so a range larger than [`MAX_READ_LEN`] never materialises as one
    /// `Vec`. See [`ExtentStore::read_chunks_with`] for the error semantics.
    pub fn read_chunks(&self, offset: u64, len: u64) -> Result<ReadChunks<'_, B>, Error> {
        self.read_chunks_with(offset, len, READ_CHUNK_LEN)
    }

    /// Like [`ExtentStore::read_chunks`] with a caller-chosen chunk bound. `chunk_len` is
    /// clamped to `1..=MAX_READ_LEN`, so every yielded chunk is bounded by the parameter (or
    /// [`MAX_READ_LEN`]), never by `len`.
    ///
    /// Error semantics match [`ExtentStore::read`], adapted to streaming: a range that ends
    /// beyond `size()` (a short read at the end of the volume) or overflows `u64` is
    /// `Error::OutOfRange` up front, before any chunk is yielded, exactly as `read` rejects
    /// it; unwritten ranges inside `size()` read as zeros. A corrupt extent inside the range
    /// yields `Err(Error::Corrupt(id))` as an item -- the same error `read` returns for that
    /// range -- after the chunks before it, and the iterator ends there (later `next` calls
    /// return `None`). Unlike `read`, chunks before the corrupt extent have already been
    /// handed out, so a caller that needs all-or-nothing must buffer or use `read`.
    pub fn read_chunks_with(
        &self,
        offset: u64,
        len: u64,
        chunk_len: usize,
    ) -> Result<ReadChunks<'_, B>, Error> {
        let end = offset.checked_add(len).ok_or(Error::OutOfRange)?;
        if end > self.size {
            return Err(Error::OutOfRange);
        }
        Ok(ReadChunks {
            store: self,
            pos: offset,
            end,
            chunk_len: chunk_len.clamp(1, MAX_READ_LEN),
            done: false,
        })
    }
}

/// Iterator over the bounded chunks of one range, from [`ExtentStore::read_chunks`].
/// Yields `Ok(chunk)` items of at most the chunk bound in order, or one final
/// `Err(Error::Corrupt(id))` item if an extent in the range is corrupt.
#[derive(Debug)]
pub struct ReadChunks<'a, B: Backend> {
    store: &'a ExtentStore<B>,
    pos: u64,
    end: u64,
    chunk_len: usize,
    done: bool,
}

impl<B: Backend> Iterator for ReadChunks<'_, B> {
    type Item = Result<Vec<u8>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.pos >= self.end {
            return None;
        }
        let take = (self.chunk_len as u64).min(self.end - self.pos) as usize;
        match self.store.read_range(self.pos, take) {
            Ok(chunk) => {
                self.pos += take as u64;
                Some(Ok(chunk))
            }
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.done || self.pos >= self.end {
            return (0, Some(0));
        }
        let chunks = (self.end - self.pos).div_ceil(self.chunk_len as u64);
        // An error can end the iterator early, so the lower bound is one item.
        (1, usize::try_from(chunks).ok())
    }
}

impl<B: Backend> std::iter::FusedIterator for ReadChunks<'_, B> {}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(extent_size: u32) -> ExtentStore<MemBackend> {
        ExtentStore::with_extent_size(MemBackend::new(), extent_size).unwrap()
    }

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    /// Bitwise reference implementation, kept only to prove the
    /// table-driven `crc32` is bit-identical to it.
    fn crc32_bitwise(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn crc32_table_matches_bitwise_reference() {
        // Empty and short inputs.
        for data in [&b""[..], b"a", b"ab", b"123456789", b"\x00\xff\x00\xff"] {
            assert_eq!(crc32(data), crc32_bitwise(data), "len {}", data.len());
        }
        // Every single byte value, and all 256 values in sequence.
        let all: Vec<u8> = (0u16..256).map(|i| i as u8).collect();
        for &b in &all {
            assert_eq!(crc32(&[b]), crc32_bitwise(&[b]), "byte {b}");
        }
        assert_eq!(crc32(&all), crc32_bitwise(&all));
        // Seeded pseudo-random inputs of several lengths (xorshift32,
        // deterministic: no clock or RNG dependency).
        let mut state = 0x2545_F491u32;
        let mut next_byte = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        };
        for len in [1usize, 7, 64, 255, 256, 1024, 4097] {
            let data: Vec<u8> = (0..len).map(|_| next_byte()).collect();
            assert_eq!(crc32(&data), crc32_bitwise(&data), "len {len}");
        }
    }

    #[test]
    fn default_extent_size_is_one_mib() {
        assert_eq!(ExtentStore::new(MemBackend::new()).extent_size(), 1 << 20);
        assert_eq!(
            ExtentStore::with_extent_size(MemBackend::new(), 0).unwrap_err(),
            Error::InvalidExtentSize
        );
    }

    #[test]
    fn cross_extent_round_trip() {
        let mut s = store(8);
        let data: Vec<u8> = (1..=20).collect();
        s.write(5, &data).unwrap(); // spans extents 0,1,2,3
        assert_eq!(s.read(5, 20).unwrap(), data);
        assert_eq!(s.size(), 25);
        // Overwrite a middle slice; neighbours stay intact.
        s.write(10, &[0xAA; 4]).unwrap();
        let mut expect = data.clone();
        expect[5..9].copy_from_slice(&[0xAA; 4]);
        assert_eq!(s.read(5, 20).unwrap(), expect);
        // A write wholly inside the existing size must not shrink it.
        assert_eq!(s.size(), 25);
    }

    #[test]
    fn unwritten_ranges_read_as_zeros() {
        let mut s = store(8);
        s.write(20, &[7, 7]).unwrap();
        assert_eq!(s.read(0, 20).unwrap(), vec![0; 20]);
        assert_eq!(s.read(18, 4).unwrap(), vec![0, 0, 7, 7]);
        // Bytes around the write inside the same extent are zero as well.
        assert_eq!(s.read(16, 4).unwrap(), vec![0; 4]);
        // Reading past the logical size is an error, not zeros.
        assert_eq!(s.read(18, 5), Err(Error::OutOfRange));
    }

    #[test]
    fn corruption_is_detected() {
        let mut s = store(8);
        s.write(0, &[1; 24]).unwrap();
        s.backend_mut().blob_mut(ExtentId(1)).unwrap()[3] ^= 0xFF;
        assert_eq!(s.read(0, 8).unwrap(), vec![1; 8]);
        assert_eq!(s.read(8, 8), Err(Error::Corrupt(ExtentId(1))));
        assert_eq!(s.read(0, 24), Err(Error::Corrupt(ExtentId(1))));
        // A write that must read-modify-write the corrupt extent fails and changes nothing.
        let gen = s.generation();
        assert_eq!(s.write(6, &[9; 4]), Err(Error::Corrupt(ExtentId(1))));
        assert_eq!(s.generation(), gen);
        assert_eq!(s.read(0, 8).unwrap(), vec![1; 8]);
        // Flipping a CRC byte is detected too.
        let mut t = store(8);
        t.write(0, &[2; 8]).unwrap();
        t.backend_mut().blob_mut(ExtentId(0)).unwrap()[9] ^= 1;
        assert_eq!(t.read(0, 1), Err(Error::Corrupt(ExtentId(0))));
    }

    #[test]
    fn dirty_since_returns_exactly_touched_extents() {
        let mut s = store(8);
        assert_eq!(s.generation(), 0);
        s.write(0, &[1; 8]).unwrap(); // gen 1: extent 0
        let g1 = s.generation();
        s.write(12, &[2; 10]).unwrap(); // gen 2: extents 1,2
        let g2 = s.generation();
        s.write(3, &[3]).unwrap(); // gen 3: extent 0
        assert!(g1 < g2 && g2 < s.generation());
        assert_eq!(
            s.dirty_since(0),
            vec![ExtentId(0), ExtentId(1), ExtentId(2)]
        );
        assert_eq!(
            s.dirty_since(g1),
            vec![ExtentId(0), ExtentId(1), ExtentId(2)]
        );
        assert_eq!(s.dirty_since(g2), vec![ExtentId(0)]);
        assert_eq!(s.dirty_since(s.generation()), vec![]);
        // Reads and empty writes do not bump the generation.
        let g = s.generation();
        s.read(0, 8).unwrap();
        s.write(0, &[]).unwrap();
        assert_eq!(s.generation(), g);
    }

    #[test]
    fn extent_generations_track_each_extents_last_write() {
        let mut s = store(8);
        // Never-written extents are generation 0 and absent from the map.
        assert_eq!(s.extent_generation(ExtentId(0)), 0);
        assert!(s.extent_generations().is_empty());
        s.write(0, &[1; 8]).unwrap(); // gen 1: extent 0
        s.write(8, &[2; 8]).unwrap(); // gen 2: extent 1
        s.write(0, &[3; 8]).unwrap(); // gen 3: extent 0 again
        assert_eq!(s.generation(), 3);
        // Each extent keeps its own last-write generation, not the store's overall
        // generation: extent 1 was not touched by the gen-3 write.
        assert_eq!(s.extent_generation(ExtentId(0)), 3);
        assert_eq!(s.extent_generation(ExtentId(1)), 2);
        assert_eq!(s.extent_generation(ExtentId(2)), 0);
        assert_eq!(
            s.extent_generations(),
            BTreeMap::from([(ExtentId(0), 3), (ExtentId(1), 2)])
        );
    }

    #[test]
    fn read_chunks_reassembles_across_extents_within_the_bound() {
        let mut s = store(8);
        let data: Vec<u8> = (0..100u8).collect();
        s.write(3, &data).unwrap(); // spans extents 0..=12, unwritten head reads as zeros
                                    // Chunk bound smaller than an extent, and one spanning several extents: both
                                    // reassemble byte-identically and never exceed the bound.
        for chunk_len in [5usize, 30] {
            let chunks: Vec<Vec<u8>> = s
                .read_chunks_with(0, 103, chunk_len)
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            assert!(chunks.iter().all(|c| c.len() <= chunk_len), "{chunk_len}");
            assert_eq!(chunks.len(), 103usize.div_ceil(chunk_len));
            let mut joined = chunks.concat();
            assert_eq!(joined.split_off(3), data);
            assert_eq!(joined, vec![0; 3]);
        }
        // A range larger than MAX_READ_LEN streams in bounded chunks (sparse: no big data).
        let mut sparse = store(1 << 20);
        sparse.write(MAX_READ_LEN as u64 + 16, &[7]).unwrap();
        let mut total = 0u64;
        for chunk in sparse.read_chunks(0, MAX_READ_LEN as u64 + 17).unwrap() {
            let chunk = chunk.unwrap();
            assert!(chunk.len() <= READ_CHUNK_LEN);
            total += chunk.len() as u64;
        }
        assert_eq!(total, MAX_READ_LEN as u64 + 17);
        assert_eq!(sparse.read(0, MAX_READ_LEN + 1), Err(Error::OutOfRange));
    }

    #[test]
    fn read_chunks_matches_read_error_semantics() {
        let mut s = store(8);
        s.write(0, &[1; 24]).unwrap();
        // Out-of-range and overflow are rejected up front, like `read`.
        assert!(matches!(
            s.read_chunks_with(18, 7, 4),
            Err(Error::OutOfRange)
        ));
        assert!(matches!(
            s.read_chunks_with(u64::MAX, 2, 4),
            Err(Error::OutOfRange)
        ));
        // An empty range at the end of the volume yields nothing.
        assert_eq!(s.read_chunks_with(24, 0, 4).unwrap().count(), 0);
        // A corrupt extent surfaces the same error kind as `read`, after the good chunks,
        // and the iterator then ends.
        s.backend_mut().blob_mut(ExtentId(1)).unwrap()[3] ^= 0xFF;
        assert_eq!(s.read(0, 24), Err(Error::Corrupt(ExtentId(1))));
        let mut it = s.read_chunks_with(0, 24, 8).unwrap();
        assert_eq!(it.next(), Some(Ok(vec![1; 8])));
        assert_eq!(it.next(), Some(Err(Error::Corrupt(ExtentId(1)))));
        assert_eq!(it.next(), None);
        assert_eq!(it.next(), None);
    }

    #[test]
    fn offset_overflow_is_rejected() {
        let mut s = store(8);
        assert_eq!(s.write(u64::MAX, &[1, 2]), Err(Error::OutOfRange));
        assert_eq!(s.read(u64::MAX, 2), Err(Error::OutOfRange));
    }

    #[test]
    fn huge_read_returns_error_without_allocating() {
        let mut s = store(8);
        s.write(0, &[1; 16]).unwrap();
        assert_eq!(s.read(0, usize::MAX), Err(Error::OutOfRange));
        assert_eq!(s.read(0, 1 << 40), Err(Error::OutOfRange));
        assert_eq!(s.read(0, 17), Err(Error::OutOfRange));
        assert_eq!(s.read(0, 16).unwrap(), vec![1; 16]);
    }

    #[test]
    fn read_length_is_capped_even_inside_a_sparse_size() {
        let mut s = store(8);
        s.write(1 << 40, &[1]).unwrap(); // size is now 2^40 + 1
        assert_eq!(s.read(0, 1 << 40), Err(Error::OutOfRange));
        assert_eq!(s.read(0, MAX_READ_LEN + 1), Err(Error::OutOfRange));
        // A read of exactly the cap is still served (zeros from the sparse hole).
        let v = s.read(0, MAX_READ_LEN).unwrap();
        assert_eq!(v.len(), MAX_READ_LEN);
        assert!(v.iter().all(|&b| b == 0));
        assert_eq!(s.read(1 << 40, 1).unwrap(), vec![1]);
    }

    #[test]
    fn reopening_a_backend_with_the_top_extent_does_not_overflow() {
        let mut s = store(8);
        s.write(u64::MAX - 7, &[1]).unwrap(); // lands in extent 2^61 - 1
        assert_eq!(s.size(), u64::MAX - 6);
        let exact = ExtentStore::with_extent_size(s.backend().clone(), 8).unwrap();
        assert_eq!(exact.size(), u64::MAX - 6); // persisted size is byte-exact
        let mut legacy = s.backend().clone();
        legacy.clear_meta();
        let reopened = ExtentStore::with_extent_size(legacy, 8).unwrap();
        assert_eq!(reopened.size(), u64::MAX); // legacy extent-aligned bound saturates
        assert_eq!(reopened.read(u64::MAX - 7, 1).unwrap(), vec![1]);
        // Extent size 1 with the very last addressable byte.
        let mut t = store(1);
        t.write(u64::MAX - 1, &[2]).unwrap();
        let mut legacy = t.backend().clone();
        legacy.clear_meta();
        let reopened = ExtentStore::with_extent_size(legacy, 1).unwrap();
        assert_eq!(reopened.size(), u64::MAX);
    }

    #[test]
    fn generation_is_bumped_exactly_once_per_successful_write() {
        let mut s = store(8);
        assert_eq!(s.generation(), 0);
        s.write(0, &[1; 4]).unwrap(); // single extent
        assert_eq!(s.generation(), 1);
        s.write(5, &[2; 20]).unwrap(); // spans extents 0..=3
        assert_eq!(s.generation(), 2);
        s.write(0, &[]).unwrap(); // empty write
        assert_eq!(s.generation(), 2);
        assert_eq!(s.write(u64::MAX, &[1, 2]), Err(Error::OutOfRange));
        assert_eq!(s.generation(), 2);
        s.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
        assert_eq!(s.write(0, &[9]), Err(Error::Corrupt(ExtentId(0)))); // failed write
        assert_eq!(s.generation(), 2);
        s.write(16, &[3]).unwrap();
        assert_eq!(s.generation(), 3);
    }

    #[test]
    fn truncated_or_padded_blob_is_corrupt() {
        for new_len in [0usize, 3, 8, 9, 11, 13] {
            let mut s = store(8); // valid blob is 8 + 4 = 12 bytes
            s.write(0, &[5; 8]).unwrap();
            let blob = s.backend_mut().blob_mut(ExtentId(0)).unwrap();
            blob.resize(new_len, 0);
            assert_eq!(
                s.read(0, 8),
                Err(Error::Corrupt(ExtentId(0))),
                "len {new_len}"
            );
        }
    }

    #[test]
    fn install_moves_generation_and_rejects_bad_payloads() {
        let mut s = store(8);
        s.write(0, &[1; 8]).unwrap();
        let mut t = store(8);
        let payload = s.read_extent(ExtentId(0)).unwrap();
        assert_eq!(
            t.install(5, 8, vec![(ExtentId(0), vec![0; 3])]),
            Err(Error::Corrupt(ExtentId(0)))
        );
        assert_eq!(t.generation(), 0);
        t.install(5, 8, vec![(ExtentId(0), payload)]).unwrap();
        assert_eq!((t.generation(), t.size()), (5, 8));
        assert_eq!(t.read(0, 8).unwrap(), vec![1; 8]);
        assert_eq!(t.dirty_since(4), vec![ExtentId(0)]);
        assert_eq!(t.install(4, 8, vec![]), Err(Error::OutOfRange));
    }

    fn reopen(s: &ExtentStore<MemBackend>) -> Result<ExtentStore<MemBackend>, Error> {
        ExtentStore::with_extent_size(s.backend().clone(), 8)
    }

    #[test]
    fn reopen_preserves_exact_size_generation_and_dirty() {
        let mut s = store(8);
        s.write(0, &[1; 8]).unwrap(); // gen 1: extent 0
        s.write(10, &[2; 3]).unwrap(); // gen 2: extent 1, ends mid-extent
        s.write(3, &[3]).unwrap(); // gen 3: extent 0
        let mut r = reopen(&s).unwrap();
        assert_eq!(r.size(), 13); // byte-exact, not 16
        assert_eq!(r.generation(), 3);
        assert_eq!(r.dirty_since(0), vec![ExtentId(0), ExtentId(1)]);
        assert_eq!(r.dirty_since(2), vec![ExtentId(0)]);
        assert_eq!(r.dirty_since(3), vec![]);
        assert_eq!(r.read(0, 13).unwrap(), s.read(0, 13).unwrap());
        r.write(20, &[4]).unwrap();
        assert_eq!(r.generation(), 4); // monotonic across reopen
        assert_eq!(reopen(&r).unwrap().generation(), 4);
    }

    #[test]
    fn install_is_durable() {
        let mut s = store(8);
        s.write(0, &[1; 8]).unwrap();
        let payload = s.read_extent(ExtentId(0)).unwrap();
        let mut t = store(8);
        t.install(5, 6, vec![(ExtentId(0), payload)]).unwrap();
        let r = reopen(&t).unwrap();
        assert_eq!((r.generation(), r.size()), (5, 6));
        assert_eq!(r.dirty_since(4), vec![ExtentId(0)]);
    }

    /// Backend that loses power after `budget` mutating calls (extent or metadata writes): later
    /// calls are silently dropped, as if the machine died mid-write.
    #[derive(Clone)]
    struct PowerCut {
        inner: MemBackend,
        budget: usize,
    }

    impl Backend for PowerCut {
        fn read(&self, id: ExtentId) -> Option<Vec<u8>> {
            self.inner.read(id)
        }
        fn write(&mut self, id: ExtentId, bytes: Vec<u8>) {
            if self.budget > 0 {
                self.budget -= 1;
                self.inner.write(id, bytes);
            }
        }
        fn list(&self) -> Vec<ExtentId> {
            self.inner.list()
        }
        fn read_meta(&self) -> Option<Vec<u8>> {
            self.inner.read_meta()
        }
        fn write_meta(&mut self, bytes: Vec<u8>) {
            if self.budget > 0 {
                self.budget -= 1;
                self.inner.write_meta(bytes);
            }
        }
        fn read_meta_deltas(&self) -> Vec<u8> {
            self.inner.read_meta_deltas()
        }
        fn append_meta_delta(&mut self, bytes: Vec<u8>) {
            if self.budget > 0 {
                self.budget -= 1;
                self.inner.append_meta_delta(bytes);
            }
        }
        fn truncate_meta_deltas(&mut self, len: usize) {
            if self.budget > 0 {
                self.budget -= 1;
                self.inner.truncate_meta_deltas(len);
            }
        }
    }

    /// Runs `op` on a store prepared by `setup`, cutting power after every possible number of
    /// backend mutations, and checks the reopened store at each cut point. `touched` are the
    /// extents `op` changes; `old` and `new` are (generation, size) before and after `op`.
    fn crash_matrix(
        setup: impl Fn(&mut ExtentStore<PowerCut>),
        op: impl Fn(&mut ExtentStore<PowerCut>),
        touched: &[ExtentId],
        old: (u64, u64),
        new: (u64, u64),
    ) {
        let mut cut_points = 0;
        for budget in 0..8 {
            let backend = PowerCut {
                inner: MemBackend::new(),
                budget: usize::MAX,
            };
            let mut s = ExtentStore::with_extent_size(backend, 8).unwrap();
            setup(&mut s);
            let mut backend = s.backend().clone();
            backend.budget = budget;
            let before = backend.inner.clone();
            let mut s = ExtentStore::with_extent_size(backend, 8).unwrap();
            op(&mut s);
            let after = s.backend().inner.clone();
            let r = ExtentStore::with_extent_size(after.clone(), 8).unwrap();
            // Never ahead of the data: size and generation are either the old or the new pair.
            let pair = (r.generation(), r.size());
            assert!(pair == old || pair == new, "budget {budget}: {pair:?}");
            for &id in touched {
                let changed = before.read(id) != after.read(id);
                if changed || pair == new {
                    // Whenever the bytes may differ from what a peer synced at `old.0` holds,
                    // the extent must be reported dirty since that generation.
                    assert!(
                        r.dirty_since(old.0).contains(&id),
                        "budget {budget}: extent {id:?} changed but is not dirty"
                    );
                }
            }
            if pair == old {
                cut_points += 1;
            }
        }
        assert!(cut_points >= 2, "the matrix must include mid-write cuts");
    }

    #[test]
    fn crash_after_extent_write_still_reports_overwritten_extent_dirty() {
        // Overwrite of an already-dirty extent: the PR #13 ordering reopened with
        // dirty_since(1) == [] although the bytes had changed.
        crash_matrix(
            |s| s.write(0, &[1; 8]).unwrap(),
            |s| s.write(0, &[2; 8]).unwrap(),
            &[ExtentId(0)],
            (1, 8),
            (2, 8),
        );
    }

    #[test]
    fn crash_after_extent_write_still_reports_new_extent_dirty() {
        crash_matrix(
            |s| s.write(0, &[1; 8]).unwrap(),
            |s| s.write(8, &[2; 4]).unwrap(),
            &[ExtentId(1)],
            (1, 8),
            (2, 12),
        );
    }

    #[test]
    fn crash_during_multi_extent_write_reports_every_touched_extent_dirty() {
        crash_matrix(
            |s| s.write(0, &[1; 16]).unwrap(),
            |s| s.write(0, &[2; 16]).unwrap(),
            &[ExtentId(0), ExtentId(1)],
            (1, 16),
            (2, 16),
        );
    }

    #[test]
    fn crash_during_multi_extent_install_reports_every_extent_dirty() {
        crash_matrix(
            |s| s.write(0, &[1; 8]).unwrap(),
            |s| {
                s.install(
                    5,
                    16,
                    vec![(ExtentId(0), vec![9; 8]), (ExtentId(1), vec![9; 8])],
                )
                .unwrap()
            },
            &[ExtentId(0), ExtentId(1)],
            (1, 8),
            (5, 16),
        );
    }

    #[test]
    fn crash_during_install_still_reports_installed_extents_dirty() {
        let payload = vec![9; 8];
        crash_matrix(
            |s| s.write(0, &[1; 8]).unwrap(),
            |s| {
                s.install(5, 16, vec![(ExtentId(0), payload.clone())])
                    .unwrap()
            },
            &[ExtentId(0)],
            (1, 8),
            (5, 16),
        );
    }

    #[test]
    fn write_after_a_crashed_write_supersedes_the_intent() {
        let backend = PowerCut {
            inner: MemBackend::new(),
            budget: usize::MAX,
        };
        let mut s = ExtentStore::with_extent_size(backend, 8).unwrap();
        s.write(0, &[1; 8]).unwrap();
        // Power is cut after the intent record and the extent, before the final record.
        let mut backend = s.backend().clone();
        backend.budget = 2;
        let mut s = ExtentStore::with_extent_size(backend, 8).unwrap();
        s.write(0, &[2; 8]).unwrap();
        let mut r = ExtentStore::with_extent_size(s.backend().inner.clone(), 8).unwrap();
        assert_eq!((r.generation(), r.size()), (1, 8));
        assert_eq!(r.read(0, 8).unwrap(), vec![2; 8]);
        assert_eq!(r.dirty_since(1), vec![ExtentId(0)]);
        r.write(0, &[3; 8]).unwrap();
        assert_eq!(r.generation(), 2);
        assert_eq!(r.dirty_since(1), vec![ExtentId(0)]);
        assert_eq!(reopen(&r).unwrap().read(0, 8).unwrap(), vec![3; 8]);
    }

    #[test]
    fn legacy_backend_without_meta_derives_old_values_then_persists() {
        let mut s = store(8);
        s.write(0, &[1; 8]).unwrap();
        s.write(8, &[2; 3]).unwrap();
        let mut legacy = s.backend().clone();
        legacy.clear_meta();
        let mut r = ExtentStore::with_extent_size(legacy, 8).unwrap();
        assert_eq!((r.size(), r.generation()), (16, 0));
        assert_eq!(r.dirty_since(0), vec![]);
        r.write(0, &[9]).unwrap();
        let again = reopen(&r).unwrap();
        assert_eq!((again.size(), again.generation()), (16, 1));
        assert_eq!(again.dirty_since(0), vec![ExtentId(0)]);
    }

    #[test]
    fn short_meta_with_valid_crc_is_an_error_not_a_panic() {
        for len in 0..36usize {
            let mut raw = Vec::new();
            raw.extend_from_slice(b"FXM1");
            raw.extend_from_slice(&8u32.to_le_bytes());
            raw.resize(len.saturating_sub(4).max(raw.len()), 0);
            let crc = crc32(&raw);
            raw.extend_from_slice(&crc.to_le_bytes());
            let mut b = MemBackend::new();
            b.write_meta(raw);
            assert_eq!(
                ExtentStore::with_extent_size(b, 8).unwrap_err(),
                Error::CorruptMeta,
                "len {len}"
            );
        }
    }

    #[test]
    fn corrupt_or_mismatched_meta_is_an_error_not_a_reset() {
        let mut s = store(8);
        s.write(0, &[1; 12]).unwrap();
        for i in [0usize, 5, 12, 20, 33] {
            let mut b = s.backend().clone();
            b.meta_mut().unwrap()[i] ^= 1;
            assert_eq!(
                ExtentStore::with_extent_size(b, 8).unwrap_err(),
                Error::CorruptMeta,
                "byte {i}"
            );
        }
        let mut b = s.backend().clone();
        b.meta_mut().unwrap().truncate(10);
        assert_eq!(
            ExtentStore::with_extent_size(b, 8).unwrap_err(),
            Error::CorruptMeta
        );
        // Opened with a different extent size than the record was written for.
        assert_eq!(
            ExtentStore::with_extent_size(s.backend().clone(), 16).unwrap_err(),
            Error::CorruptMeta
        );
    }

    /// Backend counting metadata bytes written (base record + delta appends), to prove a
    /// write's metadata cost does not grow with the dirty map.
    #[derive(Default)]
    struct Counting {
        inner: MemBackend,
        meta_bytes: usize,
    }

    impl Backend for Counting {
        fn read(&self, id: ExtentId) -> Option<Vec<u8>> {
            self.inner.read(id)
        }
        fn write(&mut self, id: ExtentId, bytes: Vec<u8>) {
            self.inner.write(id, bytes)
        }
        fn list(&self) -> Vec<ExtentId> {
            self.inner.list()
        }
        fn read_meta(&self) -> Option<Vec<u8>> {
            self.inner.read_meta()
        }
        fn write_meta(&mut self, bytes: Vec<u8>) {
            self.meta_bytes += bytes.len();
            self.inner.write_meta(bytes)
        }
        fn read_meta_deltas(&self) -> Vec<u8> {
            self.inner.read_meta_deltas()
        }
        fn append_meta_delta(&mut self, bytes: Vec<u8>) {
            self.meta_bytes += bytes.len();
            self.inner.append_meta_delta(bytes)
        }
        fn truncate_meta_deltas(&mut self, len: usize) {
            self.inner.truncate_meta_deltas(len)
        }
    }

    #[test]
    fn metadata_bytes_per_write_do_not_grow_with_the_dirty_map() {
        // 200 single-extent writes to distinct extents: the dirty map grows to 200 entries.
        // Re-serialising it per write would cost ~2 * sum(36 + 16n) ~= 650k metadata bytes;
        // intent+commit deltas plus amortised compaction stay a small constant per write.
        let mut s = ExtentStore::with_extent_size(Counting::default(), 8).unwrap();
        for i in 0..200u64 {
            s.write(i * 8, &[1; 8]).unwrap();
        }
        assert_eq!(s.dirty_since(0).len(), 200);
        assert!(
            s.backend().meta_bytes <= 200 * 256,
            "metadata bytes {} for 200 writes",
            s.backend().meta_bytes
        );
        // Compaction keeps the delta log bounded by the base record after every write.
        let base = s.backend().inner.read_meta().unwrap().len();
        assert!(s.backend().inner.read_meta_deltas().len() <= base);
    }

    #[test]
    fn reopen_after_every_write_prefix_recovers_exact_state() {
        let mut s = store(8);
        let mut expect_dirty: Vec<ExtentId> = Vec::new();
        for i in 0..40u64 {
            // Alternate fresh extents and overwrites so deltas and compaction both engage.
            let at = if i % 3 == 2 { 0 } else { i * 8 };
            s.write(at, &[i as u8; 8]).unwrap();
            if !expect_dirty.contains(&ExtentId(at / 8)) {
                expect_dirty.push(ExtentId(at / 8));
                expect_dirty.sort();
            }
            let r = reopen(&s).unwrap();
            assert_eq!(
                (r.generation(), r.size()),
                (s.generation(), s.size()),
                "i {i}"
            );
            assert_eq!(r.dirty_since(0), expect_dirty, "i {i}");
            assert_eq!(r.dirty_since(s.generation()), vec![], "i {i}");
            assert_eq!(
                r.read(0, s.size() as usize).unwrap(),
                s.read(0, s.size() as usize).unwrap()
            );
        }
    }

    #[test]
    fn torn_final_delta_is_ignored_and_truncated_on_open() {
        let mut s = store(8);
        for i in 0..30u64 {
            s.write(i * 8, &[1; 8]).unwrap();
        }
        // One more write; the base is now large enough that no compaction hides the deltas.
        s.write(0, &[2; 8]).unwrap();
        let gen = s.generation();
        assert!(!s.backend().read_meta_deltas().is_empty());
        // Tear the commit delta: flip a generation byte in the last record (33 bytes:
        // magic 4, kind 1, generation 8, size 8, count 8, CRC 4, so generation starts at
        // n - 28). The framing stays valid, so only the CRC check can reject the record;
        // flipping a count byte instead would stop replay on length alone and would not
        // exercise the checksum.
        let mut b = s.backend().clone();
        let n = b.meta_deltas_mut().len();
        b.meta_deltas_mut()[n - 28] ^= 0xFF;
        let mut r = ExtentStore::with_extent_size(b, 8).unwrap();
        // The commit is ignored (previous generation), but the intent still reports the
        // touched extent dirty, so nothing acknowledged is missing from the dirty map.
        assert_eq!(r.generation(), gen - 1);
        assert!(r.dirty_since(gen - 1).contains(&ExtentId(0)));
        // Open truncated the torn tail, so the next write's deltas are reachable on reopen.
        r.write(8, &[3; 8]).unwrap();
        let r2 = reopen(&r).unwrap();
        assert_eq!(r2.generation(), gen);
        assert_eq!(r2.read(8, 8).unwrap(), vec![3; 8]);
        // A garbage tail after a complete commit is likewise ignored.
        let mut b = s.backend().clone();
        b.meta_deltas_mut().extend_from_slice(b"FXD1garbage");
        let r = ExtentStore::with_extent_size(b, 8).unwrap();
        assert_eq!(r.generation(), gen);
        assert_eq!(r.dirty_since(0).len(), 30);
    }

    #[test]
    fn legacy_fxm1_only_backend_opens_with_same_state() {
        // A backend holding only a legacy FXM1 base record and no deltas.
        let dirty: BTreeMap<ExtentId, u64> =
            [(ExtentId(0), 3), (ExtentId(2), 2)].into_iter().collect();
        let mut b = MemBackend::new();
        b.write_meta(encode_meta(8, 20, 3, &dirty));
        let mut r = ExtentStore::with_extent_size(b, 8).unwrap();
        assert_eq!((r.size(), r.generation()), (20, 3));
        assert_eq!(r.dirty_since(0), vec![ExtentId(0), ExtentId(2)]);
        assert_eq!(r.dirty_since(2), vec![ExtentId(0)]);
        // And it keeps working: the next write appends deltas over the legacy base.
        r.write(8, &[9; 8]).unwrap();
        let r2 = reopen(&r).unwrap();
        assert_eq!((r2.size(), r2.generation()), (20, 4));
        assert_eq!(r2.dirty_since(3), vec![ExtentId(1)]);
    }
}
