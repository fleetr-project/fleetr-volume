//! On-disk [`Backend`] for one volume replica: extent blobs, the metadata base record and
//! the metadata delta log as separate files in one directory.
//!
//! # Layout
//!
//! ```text
//! <dir>/extent-<id>.blob   one file per stored extent (id is the decimal extent id)
//! <dir>/meta               the metadata base record
//! <dir>/meta.deltas        the append-only metadata delta log
//! <dir>/*.tmp              scratch files for atomic replacement (see below)
//! ```
//!
//! Extent file names can never collide with `meta` / `meta.deltas`, and [`Backend::list`]
//! only recognises canonical `extent-<id>.blob` names on regular files, so temp files and
//! foreign entries in the directory (including a directory or symlink named like a blob)
//! are ignored. Stale-temp cleanup likewise only removes regular files: a non-file entry
//! named like a temp file is left alone at open, and a later write that needs that temp
//! path then fails stop (see Error surface) instead of deleting a foreign entry.
//! One directory holds one replica and has exactly one writer at a time: there is no locking, and two `FileBackend`s on the same directory would race
//! (including on the fixed temp file names). The caller owns that exclusion, like it owns
//! the chain membership that decides which node may write a replica.
//!
//! # Durability
//!
//! Every [`Backend`] write is one durable step of the crash-consistency contract in
//! [`crate::extent`], so every write fsyncs before it returns:
//!
//! * Extent blobs and the metadata base record are replaced atomically: the new bytes go to
//!   a temp file in the same directory, the temp file is fsynced, renamed over the target,
//!   and the directory is fsynced so the rename itself is durable. A crash therefore leaves
//!   either the whole old record or the whole new one visible, never a torn record; a
//!   leftover temp file is removed on the next [`FileBackend::open`]. (The extent CRC and
//!   the metadata CRC would also catch a torn record, but rename means the previous good
//!   copy survives instead of merely being detected as corrupt.)
//! * A delta append writes to `meta.deltas` and fsyncs the file; when the append creates
//!   the file, the directory is fsynced too so the new directory entry is durable. A power
//!   cut mid-append may still leave a torn tail record, which open ignores and truncates
//!   (see [`crate::extent`]).
//! * Truncating the delta log fsyncs the file (and the directory, if it created it).
//!
//! Hypothesis: this ordering makes an acknowledged write survive a power cut on a
//! filesystem that honours fsync. Verify on a real node by writing through an
//! [`ExtentStore`](crate::extent::ExtentStore) on this backend, cutting power without a
//! clean shutdown, and checking that the reopened store has the acknowledged size and
//! generation with every extent CRC-valid; the tests here cover process restart, torn
//! tails and corruption, not power loss.
//!
//! # Error surface
//!
//! [`FileBackend::open`] returns `io::Result`: failing to create or inspect the directory
//! is a startup error the caller can report and retry. After open, the [`Backend`] trait is
//! infallible, so an I/O error in any backend operation is fatal and panics with the path
//! and the OS error. That is deliberate fail-stop, not a shortcut around error handling:
//! the trait's contract is that a returned write is durable, and the sans-IO core above it
//! (chain, scrub) has no channel to report a half-durable write through. Continuing after
//! a failed fsync would risk reporting a write as durable that a crash then loses, which
//! the crash contract forbids; panicking before the step returns keeps the on-disk state
//! inside the contract (an intent delta may be durable, the commit never is), and the
//! process restart reopens the store and rejoins the chain unverified, which the chain
//! already tolerates as a node loss. A caller that wants recoverable I/O errors needs the
//! trait itself to become fallible, which is a core-wide change, not a backend-local one.

use crate::extent::{Backend, ExtentId};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const META_FILE: &str = "meta";
const META_TMP_FILE: &str = "meta.tmp";
const DELTAS_FILE: &str = "meta.deltas";

/// On-disk backend rooted at one directory (one volume replica). See the module docs for
/// the layout, durability ordering and error surface.
#[derive(Debug)]
pub struct FileBackend {
    dir: PathBuf,
    /// Whether `meta.deltas` is known to exist, so an append only fsyncs the directory
    /// when it creates the file. Set from the directory state at open and after the first
    /// append/truncate that creates it.
    deltas_exist: bool,
}

impl FileBackend {
    /// Opens (creating if needed) the replica directory at `dir` and removes stale temp
    /// files left by a crash mid-replacement. The parent directory must already exist (or
    /// be creatable): `dir` is created with all missing parents, and if this call created
    /// `dir` itself its parent is fsynced so the new directory entry is durable.
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let existed = dir.exists();
        fs::create_dir_all(&dir)?;
        if !existed {
            if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                sync_dir(parent)?;
            }
        }
        let backend = Self {
            deltas_exist: dir.join(DELTAS_FILE).exists(),
            dir,
        };
        backend.remove_stale_temps()?;
        Ok(backend)
    }

    /// The replica directory this backend is rooted at.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn extent_path(&self, id: ExtentId) -> PathBuf {
        self.dir.join(format!("extent-{}.blob", id.0))
    }

    fn extent_tmp_path(&self, id: ExtentId) -> PathBuf {
        self.dir.join(format!("extent-{}.tmp", id.0))
    }

    /// Removes temp files a crash left behind. They are never read, so a failure to remove
    /// one (other than it already being gone) is reported: it usually means the directory
    /// is not writable, which the first real write would hit anyway.
    fn remove_stale_temps(&self) -> io::Result<()> {
        let mut removed = false;
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if (name == META_TMP_FILE || parse_extent_name(name, ".tmp").is_some())
                && entry.file_type()?.is_file()
            {
                match fs::remove_file(entry.path()) {
                    Ok(()) => removed = true,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
        if removed {
            sync_dir(&self.dir)?;
        }
        Ok(())
    }

    /// Atomically replaces `target` with `bytes`: write + fsync the temp file, rename it
    /// over the target, fsync the directory. Panics on any I/O error (see module docs).
    fn replace_atomically(&self, tmp: &Path, target: &Path, bytes: &[u8]) {
        let write_tmp = || -> io::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(tmp)?;
            file.write_all(bytes)?;
            file.sync_all()
        };
        if let Err(e) = write_tmp() {
            panic!("fleetr-volume: writing {} failed: {e}", tmp.display());
        }
        if let Err(e) = fs::rename(tmp, target) {
            panic!(
                "fleetr-volume: renaming {} over {} failed: {e}",
                tmp.display(),
                target.display()
            );
        }
        if let Err(e) = sync_dir(&self.dir) {
            panic!(
                "fleetr-volume: fsyncing directory {} failed: {e}",
                self.dir.display()
            );
        }
    }

    /// Reads a whole file, mapping "not there" to `None`. Any other error is fatal: a
    /// stored extent that cannot be read must never be served as zeros or as absent.
    fn read_file(&self, path: &Path) -> Option<Vec<u8>> {
        match fs::read(path) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => panic!("fleetr-volume: reading {} failed: {e}", path.display()),
        }
    }

    /// Opens `meta.deltas` for appending/truncating, fsyncing the directory afterwards if
    /// this created the file. The caller writes/truncates and fsyncs the file itself.
    fn open_deltas(&mut self, append: bool) -> File {
        let path = self.dir.join(DELTAS_FILE);
        let mut options = OpenOptions::new();
        options.write(true).create(true);
        if append {
            options.append(true);
        }
        let file = options
            .open(&path)
            .unwrap_or_else(|e| panic!("fleetr-volume: opening {} failed: {e}", path.display()));
        if !self.deltas_exist {
            self.deltas_exist = true;
            if let Err(e) = sync_dir(&self.dir) {
                panic!(
                    "fleetr-volume: fsyncing directory {} failed: {e}",
                    self.dir.display()
                );
            }
        }
        file
    }
}

/// Fsyncs a directory so creations/renames inside it are durable. Unix-only in effect:
/// opening a directory as a file is how POSIX exposes this, and fleetr targets Linux.
fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Parses a canonical `extent-<id><suffix>` file name, rejecting non-canonical ids
/// (`extent-007.blob`) so one extent can never be listed twice under two spellings.
fn parse_extent_name(name: &str, suffix: &str) -> Option<ExtentId> {
    let digits = name.strip_prefix("extent-")?.strip_suffix(suffix)?;
    let id: u64 = digits.parse().ok()?;
    (digits == id.to_string()).then_some(ExtentId(id))
}

impl Backend for FileBackend {
    fn read(&self, id: ExtentId) -> Option<Vec<u8>> {
        self.read_file(&self.extent_path(id))
    }

    fn write(&mut self, id: ExtentId, bytes: Vec<u8>) {
        self.replace_atomically(&self.extent_tmp_path(id), &self.extent_path(id), &bytes);
    }

    fn list(&self) -> Vec<ExtentId> {
        let entries = fs::read_dir(&self.dir).unwrap_or_else(|e| {
            panic!(
                "fleetr-volume: listing directory {} failed: {e}",
                self.dir.display()
            )
        });
        let mut ids: Vec<ExtentId> = entries
            .filter_map(|entry| {
                let entry = entry.unwrap_or_else(|e| {
                    panic!(
                        "fleetr-volume: listing directory {} failed: {e}",
                        self.dir.display()
                    )
                });
                let file_type = entry.file_type().unwrap_or_else(|e| {
                    panic!(
                        "fleetr-volume: listing directory {} failed: {e}",
                        self.dir.display()
                    )
                });
                if !file_type.is_file() {
                    return None;
                }
                entry
                    .file_name()
                    .to_str()
                    .and_then(|name| parse_extent_name(name, ".blob"))
            })
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn read_meta(&self) -> Option<Vec<u8>> {
        self.read_file(&self.dir.join(META_FILE))
    }

    fn write_meta(&mut self, bytes: Vec<u8>) {
        self.replace_atomically(
            &self.dir.join(META_TMP_FILE),
            &self.dir.join(META_FILE),
            &bytes,
        );
    }

    fn read_meta_deltas(&self) -> Vec<u8> {
        self.read_file(&self.dir.join(DELTAS_FILE))
            .unwrap_or_default()
    }

    fn append_meta_delta(&mut self, bytes: Vec<u8>) {
        let mut file = self.open_deltas(true);
        if let Err(e) = file.write_all(&bytes).and_then(|()| file.sync_all()) {
            panic!(
                "fleetr-volume: appending to {} failed: {e}",
                self.dir.join(DELTAS_FILE).display()
            );
        }
    }

    fn truncate_meta_deltas(&mut self, len: usize) {
        if len == 0 && !self.deltas_exist {
            return;
        }
        let file = self.open_deltas(false);
        if let Err(e) = file.set_len(len as u64).and_then(|()| file.sync_all()) {
            panic!(
                "fleetr-volume: truncating {} to {len} bytes failed: {e}",
                self.dir.join(DELTAS_FILE).display()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extent::{Error, ExtentStore};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A unique temp directory removed on drop, so tests need no external crate.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(test: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fleetr-volume-file-backend-{}-{unique}-{test}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn open_store(dir: &Path) -> Result<ExtentStore<FileBackend>, Error> {
        ExtentStore::with_extent_size(FileBackend::open(dir).unwrap(), 8)
    }

    #[test]
    fn write_read_reopen_round_trip_preserves_data_size_generation_and_dirty() {
        let tmp = TempDir::new("round-trip");
        let dir = tmp.path().join("replica");
        {
            let mut store = open_store(&dir).unwrap();
            store.write(0, b"hello world!").unwrap(); // spans extents 0 and 1
            store.write(24, b"tail").unwrap(); // extent 3, leaving 2 sparse
            assert_eq!(store.size(), 28);
            assert_eq!(store.generation(), 2);
            assert_eq!(store.backend().dir(), dir.as_path());
        }
        // Foreign and temp files must not be listed as extents. (Created after the first
        // open so the stale-temp cleanup is not what hides them from list().)
        fs::write(dir.join("foreign.txt"), b"x").unwrap();
        fs::write(dir.join("extent-abc.blob"), b"x").unwrap();
        fs::write(dir.join("extent-007.blob"), b"x").unwrap();
        fs::write(dir.join("extent-9.tmp"), b"x").unwrap();

        let store = open_store(&dir).unwrap();
        assert_eq!(store.size(), 28);
        assert_eq!(store.generation(), 2);
        assert_eq!(store.read(0, 12).unwrap(), b"hello world!");
        assert_eq!(store.read(24, 4).unwrap(), b"tail");
        assert_eq!(store.read(16, 8).unwrap(), vec![0; 8], "sparse extent");
        assert_eq!(
            store.backend().list(),
            vec![ExtentId(0), ExtentId(1), ExtentId(3)]
        );
        assert_eq!(
            store.dirty_since(0),
            vec![ExtentId(0), ExtentId(1), ExtentId(3)]
        );
        assert_eq!(store.dirty_since(1), vec![ExtentId(3)]);
        assert_eq!(store.extent_generation(ExtentId(0)), 1);
        assert_eq!(store.extent_generation(ExtentId(3)), 2);
    }

    #[test]
    fn torn_tail_delta_is_dropped_on_open_and_later_appends_stay_reachable() {
        let tmp = TempDir::new("torn-delta");
        let dir = tmp.path().join("replica");
        {
            let mut store = open_store(&dir).unwrap();
            store.write(0, b"first!").unwrap();
        }
        let deltas = dir.join(DELTAS_FILE);
        let good_len = fs::metadata(&deltas).unwrap().len();
        // A power cut mid-append: a partial delta record after the valid ones.
        let mut file = OpenOptions::new().append(true).open(&deltas).unwrap();
        file.write_all(b"FXD1\x02\x03\x00").unwrap();
        drop(file);

        {
            let mut store = open_store(&dir).unwrap();
            assert_eq!(store.generation(), 1, "torn commit must not apply");
            assert_eq!(store.read(0, 6).unwrap(), b"first!");
            assert_eq!(
                fs::metadata(&deltas).unwrap().len(),
                good_len,
                "open truncates the torn tail"
            );
            store.write(8, b"second").unwrap();
        }
        let store = open_store(&dir).unwrap();
        assert_eq!(store.generation(), 2);
        assert_eq!(store.read(0, 6).unwrap(), b"first!");
        assert_eq!(store.read(8, 6).unwrap(), b"second");
    }

    #[test]
    fn bit_flipped_extent_blob_reads_as_corrupt() {
        let tmp = TempDir::new("corrupt-extent");
        let dir = tmp.path().join("replica");
        {
            let mut store = open_store(&dir).unwrap();
            store.write(0, b"payload!").unwrap();
        }
        let blob = dir.join("extent-0.blob");
        let mut bytes = fs::read(&blob).unwrap();
        bytes[0] ^= 0xFF;
        fs::write(&blob, bytes).unwrap();

        let store = open_store(&dir).unwrap();
        assert_eq!(store.read(0, 8), Err(Error::Corrupt(ExtentId(0))));
    }

    #[test]
    fn corrupt_metadata_record_fails_open_instead_of_resetting() {
        let tmp = TempDir::new("corrupt-meta");
        let dir = tmp.path().join("replica");
        {
            let mut store = open_store(&dir).unwrap();
            store.write(0, b"payload!").unwrap();
        }
        let meta = dir.join(META_FILE);
        let mut bytes = fs::read(&meta).unwrap();
        bytes[10] ^= 0xFF;
        fs::write(&meta, bytes).unwrap();

        assert_eq!(open_store(&dir).unwrap_err(), Error::CorruptMeta);
    }

    #[test]
    fn stale_temp_files_do_not_shadow_the_good_records() {
        let tmp = TempDir::new("stale-temps");
        let dir = tmp.path().join("replica");
        {
            let mut store = open_store(&dir).unwrap();
            store.write(0, b"payload!").unwrap();
        }
        // A crash mid-replacement leaves temp files behind; the renamed records are the
        // durable ones and open cleans the temps up.
        fs::write(dir.join(META_TMP_FILE), b"torn garbage").unwrap();
        fs::write(dir.join("extent-0.tmp"), b"torn garbage").unwrap();

        let store = open_store(&dir).unwrap();
        assert_eq!(store.read(0, 8).unwrap(), b"payload!");
        assert!(!dir.join(META_TMP_FILE).exists());
        assert!(!dir.join("extent-0.tmp").exists());
    }

    #[test]
    fn failed_extent_write_panics_and_reopen_keeps_the_old_generation() {
        let tmp = TempDir::new("failed-write");
        let dir = tmp.path().join("replica");
        let mut store = open_store(&dir).unwrap();
        store.write(0, b"first!").unwrap();
        // Block the next extent write: its temp path is a directory, so creating the temp
        // file fails. The intent delta for extent 1 is appended (and fsynced) first.
        fs::create_dir(dir.join("extent-1.tmp")).unwrap();

        let result = catch_unwind(AssertUnwindSafe(|| store.write(8, b"second")));
        assert!(result.is_err(), "a failed write must never report success");
        drop(store);
        fs::remove_dir(dir.join("extent-1.tmp")).unwrap();

        let store = open_store(&dir).unwrap();
        assert_eq!(store.generation(), 1, "the failed write never committed");
        assert_eq!(store.size(), 6);
        assert_eq!(store.read(0, 6).unwrap(), b"first!");
        assert_eq!(
            store.dirty_since(1),
            vec![ExtentId(1)],
            "the durable intent delta still reports the extent the crashed write touched"
        );
    }

    #[test]
    fn failed_meta_replace_panics_and_keeps_the_previous_record() {
        let tmp = TempDir::new("failed-meta");
        let dir = tmp.path().join("replica");
        let mut backend = FileBackend::open(&dir).unwrap();
        backend.write_meta(b"good record".to_vec());
        fs::create_dir(dir.join(META_TMP_FILE)).unwrap();

        let result = catch_unwind(AssertUnwindSafe(|| {
            backend.write_meta(b"torn replacement".to_vec())
        }));
        assert!(result.is_err());
        assert_eq!(backend.read_meta().unwrap(), b"good record");
    }

    #[test]
    fn non_file_entries_named_like_blobs_or_temps_are_ignored() {
        let tmp = TempDir::new("non-file-entries");
        let dir = tmp.path().join("replica");
        {
            let mut store = open_store(&dir).unwrap();
            store.write(0, b"payload!").unwrap();
        }
        // Foreign non-files wearing our names: a directory like a blob (list() used to
        // return it and read() then panicked), directories like temp files (open used
        // to fail removing them), and a symlink to the real blob under another id.
        fs::create_dir(dir.join("extent-5.blob")).unwrap();
        fs::create_dir(dir.join("extent-1.tmp")).unwrap();
        fs::create_dir(dir.join(META_TMP_FILE)).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("extent-0.blob"), dir.join("extent-6.blob")).unwrap();

        let store = open_store(&dir).unwrap();
        assert_eq!(store.backend().list(), vec![ExtentId(0)]);
        assert_eq!(store.read(0, 8).unwrap(), b"payload!");
        // The foreign entries are left untouched, not deleted.
        assert!(dir.join("extent-5.blob").is_dir());
        assert!(dir.join("extent-1.tmp").is_dir());
        assert!(dir.join(META_TMP_FILE).is_dir());
    }

    #[test]
    fn open_reports_startup_errors_and_creates_nested_directories() {
        let tmp = TempDir::new("open-errors");
        let nested = tmp.path().join("a/b/replica");
        let backend = FileBackend::open(&nested).unwrap();
        assert!(nested.is_dir());
        assert_eq!(backend.list(), Vec::<ExtentId>::new());
        assert_eq!(backend.read_meta(), None);
        assert!(backend.read_meta_deltas().is_empty());

        let file = tmp.path().join("not-a-directory");
        fs::write(&file, b"x").unwrap();
        assert!(FileBackend::open(&file).is_err());
    }
}
