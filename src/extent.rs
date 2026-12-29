//! Node-local extent block store (sans-IO).
//!
//! A volume is a flat byte range split into fixed-size extents. Each extent is stored in a
//! [`Backend`] as `payload (extent_size bytes) || crc32 (4 bytes, little endian)`. The core never
//! performs real I/O: the backend is a trait, and [`MemBackend`] is the deterministic in-memory
//! implementation used by tests and the simulator.
//!
//! # Durable metadata
//!
//! Besides extents, the backend holds one metadata record (a separate slot, [`Backend::read_meta`]
//! / [`Backend::write_meta`], so it can never collide with a user extent id): magic `FXM1`,
//! extent size, logical size, generation and the dirty map (extent -> generation of its last
//! write), followed by a CRC-32 of everything before it. A corrupt or mismatching record is
//! [`Error::CorruptMeta`] on open, never a silent reset to generation 0.
//!
//! Crash-consistency contract: a write is three durable steps, in this order:
//!
//! 1. **Intent record**: the metadata record is rewritten with the touched extents marked dirty at
//!    `generation + 1`, while `size` and `generation` keep their previous values.
//! 2. The extents themselves.
//! 3. The **final record** with the new `size` and `generation`.
//!
//! A crash after step 1 or 2 reopens with the previous `size` and `generation` (they never run
//! ahead of the data), but `dirty_since(previous_generation)` already lists every extent the
//! crashed write may have changed. Over-reporting dirtiness is safe (a peer re-copies an extent
//! whose bytes may be unchanged); under-reporting is not (a peer would believe it is in sync while
//! the bytes differ). Dirty entries above `generation()` after such a reopen are legitimate and
//! are overwritten by the next write that touches the same extent. [`ExtentStore::install`]
//! follows the same three steps with the target generation. A backend without a record (written
//! before this record existed) reopens with the derived size, generation 0 and an empty dirty
//! map, and gets a record on its next write.
//!
//! Cost: one extra metadata record write per write; shortcut: not merged with step 3 because the
//! intent must be durable before the first extent byte changes; revisit with a real on-disk
//! backend (a single journal append could carry both).

use std::collections::BTreeMap;
use std::fmt;

/// Default extent size: 1 MiB.
pub const DEFAULT_EXTENT_SIZE: u32 = 1 << 20;

/// Maximum length of a single `read`.
// shortcut: reads are materialised into one Vec, so a fixed cap keeps allocation bounded; revisit
// when callers need larger ranges (switch to a streaming/iterator read API).
pub const MAX_READ_LEN: usize = 64 << 20;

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
}

/// Deterministic in-memory backend.
#[derive(Debug, Default, Clone)]
pub struct MemBackend {
    extents: BTreeMap<ExtentId, Vec<u8>>,
    meta: Option<Vec<u8>>,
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

    /// Test hook: drops the metadata record, as in a backend written before it existed.
    pub fn clear_meta(&mut self) {
        self.meta = None;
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
}

/// CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320).
// shortcut: bitwise implementation, no lookup table; revisit if checksumming shows up in profiles.
pub fn crc32(data: &[u8]) -> u32 {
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

/// An extent-based volume on top of a [`Backend`].
#[derive(Debug)]
pub struct ExtentStore<B: Backend> {
    backend: B,
    extent_size: u32,
    size: u64,
    generation: u64,
    /// Generation of the last write that touched each extent.
    // shortcut: the whole dirty map is re-serialised on every write (O(dirty extents)); revisit
    // when volumes are large enough for that to show up (switch to an append-only delta log).
    dirty: BTreeMap<ExtentId, u64>,
}

impl<B: Backend> ExtentStore<B> {
    /// Creates a store with the default 1 MiB extent size.
    pub fn new(backend: B) -> Self {
        Self::with_extent_size(backend, DEFAULT_EXTENT_SIZE).expect("default extent size is valid")
    }

    /// Creates a store with a custom extent size.
    pub fn with_extent_size(backend: B, extent_size: u32) -> Result<Self, Error> {
        if extent_size == 0 {
            return Err(Error::InvalidExtentSize);
        }
        let (size, generation, dirty) = match backend.read_meta() {
            Some(raw) => decode_meta(&raw, extent_size)?,
            None => {
                // Legacy backend without a record: extent-aligned upper bound of the highest
                // stored extent, saturating at `u64::MAX` for the topmost extents.
                let size = backend.list().last().map_or(0, |id| {
                    id.0.saturating_add(1)
                        .saturating_mul(u64::from(extent_size))
                });
                (size, 0, BTreeMap::new())
            }
        };
        Ok(Self {
            backend,
            extent_size,
            size,
            generation,
            dirty,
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
        // Intent record first: the touched extents are dirty at `generation` before any extent byte
        // changes, while the durable size and generation stay at their previous values.
        for (id, _) in &extents {
            self.dirty.insert(*id, generation);
        }
        self.persist_meta();
        for (id, mut payload) in extents {
            let crc = crc32(&payload);
            payload.extend_from_slice(&crc.to_le_bytes());
            self.backend.write(id, payload);
        }
        self.generation = generation;
        self.size = self.size.max(size);
        self.persist_meta();
        Ok(())
    }

    fn persist_meta(&mut self) {
        let raw = encode_meta(self.extent_size, self.size, self.generation, &self.dirty);
        self.backend.write_meta(raw);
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
        // Intent record first (see the module's crash-consistency contract).
        for (id, _) in &pending {
            self.dirty.insert(*id, next);
        }
        self.persist_meta();
        for (id, mut payload) in pending {
            let crc = crc32(&payload);
            payload.extend_from_slice(&crc.to_le_bytes());
            self.backend.write(id, payload);
        }
        self.generation = next;
        self.size = self.size.max(end);
        self.persist_meta();
        Ok(())
    }

    /// Reads `len` bytes at `offset`; unwritten ranges inside `size()` read as zeros. A length
    /// above [`MAX_READ_LEN`], or a range that ends beyond `size()` (or overflows `u64`), is
    /// `Error::OutOfRange`, so the result buffer is always bounded by `MAX_READ_LEN`.
    pub fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>, Error> {
        let end = offset.checked_add(len as u64).ok_or(Error::OutOfRange)?;
        if len > MAX_READ_LEN || end > self.size {
            return Err(Error::OutOfRange);
        }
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
}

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
}
