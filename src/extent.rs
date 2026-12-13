//! Node-local extent block store (sans-IO).
//!
//! A volume is a flat byte range split into fixed-size extents. Each extent is stored in a
//! [`Backend`] as `payload (extent_size bytes) || crc32 (4 bytes, little endian)`. The core never
//! performs real I/O: the backend is a trait, and [`MemBackend`] is the deterministic in-memory
//! implementation used by tests and the simulator.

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
    /// The configured extent size is zero.
    InvalidExtentSize,
    /// `offset + len` does not fit in a `u64`.
    OutOfRange,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Corrupt(id) => write!(f, "extent {} is corrupt", id.0),
            Error::InvalidExtentSize => write!(f, "extent size must be non-zero"),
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
}

/// Deterministic in-memory backend.
#[derive(Debug, Default, Clone)]
pub struct MemBackend {
    extents: BTreeMap<ExtentId, Vec<u8>>,
}

impl MemBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Test hook: mutable access to a stored blob, used to simulate bit rot.
    pub fn blob_mut(&mut self, id: ExtentId) -> Option<&mut Vec<u8>> {
        self.extents.get_mut(&id)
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

/// An extent-based volume on top of a [`Backend`].
#[derive(Debug)]
pub struct ExtentStore<B: Backend> {
    backend: B,
    extent_size: u32,
    size: u64,
    generation: u64,
    /// Generation of the last write that touched each extent.
    // shortcut: dirty tracking is in memory only and restarts at generation 0 after reopening a
    // backend; revisit when replication needs durable catch-up state (chain replication Issue).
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
        // shortcut: the logical size is not persisted; a reopened store reports the extent-aligned
        // upper bound of the highest stored extent, saturating at `u64::MAX` for the topmost
        // extents. Revisit when volumes get a metadata record.
        let size = backend.list().last().map_or(0, |id| {
            id.0.saturating_add(1)
                .saturating_mul(u64::from(extent_size))
        });
        Ok(Self {
            backend,
            extent_size,
            size,
            generation: 0,
            dirty: BTreeMap::new(),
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
        for (id, mut payload) in extents {
            let crc = crc32(&payload);
            payload.extend_from_slice(&crc.to_le_bytes());
            self.backend.write(id, payload);
            self.dirty.insert(id, generation);
        }
        self.generation = generation;
        self.size = self.size.max(size);
        Ok(())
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
        self.generation += 1;
        for (id, mut payload) in pending {
            let crc = crc32(&payload);
            payload.extend_from_slice(&crc.to_le_bytes());
            self.backend.write(id, payload);
            self.dirty.insert(id, self.generation);
        }
        self.size = self.size.max(end);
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
        let reopened = ExtentStore::with_extent_size(s.backend().clone(), 8).unwrap();
        assert_eq!(reopened.size(), u64::MAX); // extent-aligned bound saturates
        assert_eq!(reopened.read(u64::MAX - 7, 1).unwrap(), vec![1]);
        // Extent size 1 with the very last addressable byte.
        let mut t = store(1);
        t.write(u64::MAX - 1, &[2]).unwrap();
        let reopened = ExtentStore::with_extent_size(t.backend().clone(), 1).unwrap();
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
}
