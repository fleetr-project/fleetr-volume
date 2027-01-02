//! Durable file store for the [`RepairCoordinator`] stats snapshot: the
//! shell-side persistence the sans-IO coordinator deliberately does not
//! do, so every shell does not hand-roll atomic file handling around
//! [`encode_coordinator_stats`] / [`decode_coordinator_stats`].
//!
//! [`CoordinatorStatsStore::save`] encodes the snapshot and replaces the
//! file atomically: the bytes go to a staging file in the same
//! directory (`<path>.tmp`, owner-only `0o600` on Unix), the staging
//! file is fsynced, renamed over the target, and the directory is
//! fsynced so the rename itself is durable — the same pattern as
//! [`crate::file_backend`]. A crash therefore leaves either the whole
//! old snapshot or the whole new one, never a torn one; a leftover
//! staging file is ignored by `load` and truncated by the next `save`.
//!
//! [`CoordinatorStatsStore::load`] returns `None` for a missing file
//! (first boot: seed a fresh coordinator at zero) and a typed error
//! for anything else it cannot trust: corrupt or foreign bytes fail
//! the codec, and content longer than one fixed-size snapshot is
//! rejected as oversized after reading at most one byte past the
//! snapshot length, so a foreign or hostile file cannot drive an
//! unbounded allocation. A failed load seeds nothing; the caller
//! decides whether to start at zero or refuse to start.
//!
//! One path holds one snapshot and has exactly one writer at a time:
//! there is no locking, and two stores on the same path would race on
//! the fixed staging name. The caller owns that exclusion, like it
//! owns choosing the path and the save cadence.
//!
//! Hypothesis: this ordering makes an acknowledged `save` survive a
//! power cut on a filesystem that honours fsync. Verify on a real
//! node by saving, cutting power without a clean shutdown, and
//! checking that `load` returns the saved counters; the tests here
//! cover process restart, corruption, and replacement, not power
//! loss.

use crate::coordinator::{
    decode_coordinator_stats, encode_coordinator_stats, CoordinatorStats,
    CoordinatorStatsCodecError, STATS_LEN,
};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Why loading or saving a stats snapshot failed. Every variant means
/// no snapshot was seeded or acknowledged; a failed `save` may still
/// have replaced the file if the failure came after the rename (the
/// directory fsync), so a later `load` can return the new snapshot
/// even though `save` reported an error.
#[derive(Debug)]
pub enum CoordinatorStatsStoreError {
    /// The file could not be read, written, renamed, or fsynced.
    Io(io::Error),
    /// The file's bytes are not a valid stats snapshot: corrupt,
    /// foreign, or truncated content, rejected by the codec.
    Codec(CoordinatorStatsCodecError),
    /// The file is longer than one fixed-size snapshot, so it is not
    /// a snapshot this store wrote. Carries the snapshot length, the
    /// most a valid file may hold; the actual length is not read.
    Oversized { max: usize },
}

impl std::fmt::Display for CoordinatorStatsStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CoordinatorStatsStoreError::Io(e) => {
                write!(f, "coordinator stats store I/O error: {e}")
            }
            CoordinatorStatsStoreError::Codec(e) => {
                write!(f, "coordinator stats snapshot rejected: {e}")
            }
            CoordinatorStatsStoreError::Oversized { max } => {
                write!(
                    f,
                    "coordinator stats file is longer than one snapshot ({max} bytes)"
                )
            }
        }
    }
}

impl std::error::Error for CoordinatorStatsStoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CoordinatorStatsStoreError::Io(e) => Some(e),
            CoordinatorStatsStoreError::Codec(e) => Some(e),
            CoordinatorStatsStoreError::Oversized { .. } => None,
        }
    }
}

impl From<io::Error> for CoordinatorStatsStoreError {
    fn from(e: io::Error) -> Self {
        CoordinatorStatsStoreError::Io(e)
    }
}

impl From<CoordinatorStatsCodecError> for CoordinatorStatsStoreError {
    fn from(e: CoordinatorStatsCodecError) -> Self {
        CoordinatorStatsStoreError::Codec(e)
    }
}

/// A durable store for one [`CoordinatorStats`] snapshot at one path;
/// see the module docs. Constructing it touches nothing on disk: the
/// parent directory must already exist when `save` is called.
#[derive(Debug, Clone)]
pub struct CoordinatorStatsStore {
    path: PathBuf,
}

impl CoordinatorStatsStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        CoordinatorStatsStore { path: path.into() }
    }

    /// The snapshot file this store reads and replaces.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Atomically and durably replaces the snapshot file with `stats`
    /// (staging file + fsync + rename + directory fsync; see the
    /// module docs). On failure the staging file is removed
    /// best-effort and the previous snapshot stays in place, except
    /// for a directory-fsync failure after the rename (see
    /// [`CoordinatorStatsStoreError`]).
    pub fn save(&self, stats: &CoordinatorStats) -> Result<(), CoordinatorStatsStoreError> {
        let bytes = encode_coordinator_stats(stats);
        debug_assert_eq!(bytes.len(), STATS_LEN);
        let staging = self.staging_path();
        let result = self.write_staging(&staging, &bytes).and_then(|()| {
            fs::rename(&staging, &self.path)?;
            sync_dir(parent_dir(&self.path))
        });
        if result.is_err() {
            // Best-effort: a leftover staging file is ignored by load
            // and truncated by the next save, so failing to remove it
            // must not mask the real error.
            let _ = fs::remove_file(&staging);
        }
        result.map_err(CoordinatorStatsStoreError::from)
    }

    /// Loads the persisted snapshot: `Ok(None)` when no file exists
    /// yet, `Ok(Some(stats))` for exactly one valid snapshot, and a
    /// typed error for corrupt, foreign, or oversized content.
    /// Reads at most one byte past the fixed snapshot length.
    pub fn load(&self) -> Result<Option<CoordinatorStats>, CoordinatorStatsStoreError> {
        let file = match File::open(&self.path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let mut bytes = Vec::with_capacity(STATS_LEN + 1);
        file.take((STATS_LEN + 1) as u64).read_to_end(&mut bytes)?;
        if bytes.len() > STATS_LEN {
            return Err(CoordinatorStatsStoreError::Oversized { max: STATS_LEN });
        }
        Ok(Some(decode_coordinator_stats(&bytes)?))
    }

    /// The staging file `save` writes before renaming: the target
    /// path with `.tmp` appended, so it always sits in the same
    /// directory (rename stays on one filesystem) and never collides
    /// with the target itself.
    fn staging_path(&self) -> PathBuf {
        let mut name: OsString = self.path.as_os_str().to_owned();
        name.push(".tmp");
        PathBuf::from(name)
    }

    fn write_staging(&self, staging: &Path, bytes: &[u8]) -> io::Result<()> {
        let mut options = OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(staging)?;
        #[cfg(unix)]
        {
            // A staging file left by an earlier save (or planted with
            // wider permissions) keeps its mode through truncate;
            // tighten it before any snapshot bytes land in it.
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(bytes)?;
        file.sync_all()
    }
}

/// The directory holding `path`, for the post-rename fsync. A bare
/// file name has an empty parent, which means the current directory.
fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

/// Fsyncs a directory so the rename inside it is durable. Unix-only
/// in effect: opening a directory as a file is how POSIX exposes
/// this, and fleetr targets Linux (same helper as
/// [`crate::file_backend`]).
fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::NodeId;
    use crate::coordinator::{RepairCoordinator, RepairCoordinatorConfig};
    use crate::extent::ExtentId;
    use crate::fetch::{FetchConfig, FetchRefusal, FetchResponse, FetchStats};
    use crate::scrub::{RepairSchedulerConfig, ReplicaReport};
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(test: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fleetr-volume-stats-store-{}-{unique}-{test}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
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

    fn config() -> RepairCoordinatorConfig {
        RepairCoordinatorConfig {
            scheduler: RepairSchedulerConfig {
                rate_limit: 4,
                max_report_age: 1_000,
                base_backoff: 10,
                max_backoff: 100,
            },
            fetch: FetchConfig {
                max_in_flight: 4,
                timeout: 10,
                max_retries: 1,
            },
        }
    }

    fn report(node: u64, corrupt: &[u64]) -> ReplicaReport {
        ReplicaReport {
            node: NodeId(node),
            generation: 3,
            extent_generations: BTreeMap::from([(ExtentId(1), 2)]),
            corrupt: corrupt
                .iter()
                .map(|&i| ExtentId(i))
                .collect::<BTreeSet<_>>(),
        }
    }

    fn stats(installs: u64) -> CoordinatorStats {
        CoordinatorStats {
            installs,
            failures: installs + 1,
            refusals: installs + 2,
            timeouts: installs + 3,
            unrepairable: installs + 4,
            fetch: FetchStats {
                duplicates_ignored: installs + 5,
                rejected_responses: installs + 6,
                unknown_responses: installs + 7,
                timeouts: installs + 8,
                retries: installs + 9,
            },
        }
    }

    #[test]
    fn disk_round_trip_seeds_a_fresh_coordinator_without_double_counting() {
        let dir = TempDir::new("round-trip");
        let store = CoordinatorStatsStore::new(dir.path().join("coordinator-stats.bin"));

        // Drive a real refusal so the persisted counters are earned,
        // not just seeded: one failure, one refusal.
        let mut c = RepairCoordinator::new(config());
        c.ingest(0, report(1, &[]));
        c.ingest(0, report(2, &[1]));
        let step = c.tick(0);
        assert_eq!(step.requests.len(), 1);
        let refusal = FetchResponse::Refused {
            id: step.requests[0].id,
            source: NodeId(1),
            extent: ExtentId(1),
            reason: FetchRefusal::Corrupt,
        };
        let step = c.on_response(1, refusal.clone());
        assert_eq!(step.outcomes.len(), 1);
        let saved = c.stats();
        assert_eq!(saved.failures, 1);
        assert_eq!(saved.refusals, 1);

        store.save(&saved).unwrap();
        let loaded = store.load().unwrap().expect("snapshot persisted");
        assert_eq!(loaded, saved);

        // A fresh coordinator seeded from disk continues the counters
        // exactly, and the pre-restart refusal replayed after the
        // restore records no second terminal outcome.
        let mut restored = RepairCoordinator::with_stats(config(), loaded);
        assert_eq!(restored.stats(), saved);
        let step = restored.on_response(2, refusal);
        assert!(step.outcomes.is_empty());
        assert!(step.installs.is_empty());
        let after = restored.stats();
        assert_eq!(after.installs, saved.installs);
        assert_eq!(after.failures, saved.failures);
        assert_eq!(after.refusals, saved.refusals);
        // The replay is visible only as an unknown response.
        assert_eq!(
            after.fetch.unknown_responses,
            saved.fetch.unknown_responses + 1
        );
    }

    #[test]
    fn missing_file_loads_as_none() {
        let dir = TempDir::new("missing");
        let store = CoordinatorStatsStore::new(dir.path().join("coordinator-stats.bin"));
        assert_eq!(store.load().unwrap(), None);
    }

    #[test]
    fn corrupt_truncated_and_foreign_files_are_typed_errors() {
        let dir = TempDir::new("corrupt");
        let path = dir.path().join("coordinator-stats.bin");
        let store = CoordinatorStatsStore::new(&path);
        store.save(&stats(3)).unwrap();
        let good = fs::read(&path).unwrap();
        assert_eq!(good.len(), STATS_LEN);

        // One flipped counter bit: the codec checksum rejects it, so
        // nothing plausible-looking is seeded.
        let mut flipped = good.clone();
        flipped[10] ^= 0xFF;
        fs::write(&path, &flipped).unwrap();
        assert!(matches!(
            store.load(),
            Err(CoordinatorStatsStoreError::Codec(
                CoordinatorStatsCodecError::BadChecksum
            ))
        ));

        // Truncated mid-snapshot.
        fs::write(&path, &good[..STATS_LEN - 1]).unwrap();
        assert!(matches!(
            store.load(),
            Err(CoordinatorStatsStoreError::Codec(
                CoordinatorStatsCodecError::Truncated
            ))
        ));

        // Foreign bytes of exactly snapshot length.
        fs::write(&path, vec![b'x'; STATS_LEN]).unwrap();
        assert!(matches!(
            store.load(),
            Err(CoordinatorStatsStoreError::Codec(
                CoordinatorStatsCodecError::BadMagic
            ))
        ));

        // Empty file is a truncated snapshot, not a missing one.
        fs::write(&path, []).unwrap();
        assert!(matches!(
            store.load(),
            Err(CoordinatorStatsStoreError::Codec(
                CoordinatorStatsCodecError::Truncated
            ))
        ));
    }

    #[test]
    fn oversized_file_is_rejected_without_reading_it_all() {
        let dir = TempDir::new("oversized");
        let path = dir.path().join("coordinator-stats.bin");
        let store = CoordinatorStatsStore::new(&path);

        // A valid snapshot with one trailing byte is already too big:
        // the file holds exactly one snapshot or it is not ours.
        let mut bytes = encode_coordinator_stats(&stats(1));
        bytes.push(0);
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            store.load(),
            Err(CoordinatorStatsStoreError::Oversized { max }) if max == STATS_LEN
        ));

        // A much larger foreign file is rejected the same way; load
        // reads at most STATS_LEN + 1 bytes of it.
        fs::write(&path, vec![b'x'; 1 << 20]).unwrap();
        assert!(matches!(
            store.load(),
            Err(CoordinatorStatsStoreError::Oversized { .. })
        ));
    }

    #[test]
    fn saving_twice_leaves_exactly_the_second_snapshot() {
        let dir = TempDir::new("replace");
        let path = dir.path().join("coordinator-stats.bin");
        let store = CoordinatorStatsStore::new(&path);

        store.save(&stats(1)).unwrap();
        assert_eq!(store.load().unwrap(), Some(stats(1)));

        store.save(&stats(9)).unwrap();
        assert_eq!(store.load().unwrap(), Some(stats(9)));
        // Exactly one snapshot on disk, and no staging file left.
        assert_eq!(fs::read(&path).unwrap().len(), STATS_LEN);
        assert!(!store.staging_path().exists());
    }

    #[cfg(unix)]
    #[test]
    fn saved_snapshot_is_owner_only_even_over_a_wide_staging_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new("permissions");
        let path = dir.path().join("coordinator-stats.bin");
        let store = CoordinatorStatsStore::new(&path);

        // A leftover staging file with wide permissions must not
        // carry its mode into the renamed snapshot.
        fs::write(store.staging_path(), b"stale").unwrap();
        fs::set_permissions(store.staging_path(), fs::Permissions::from_mode(0o666)).unwrap();

        store.save(&stats(2)).unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(store.load().unwrap(), Some(stats(2)));
    }

    #[test]
    fn save_into_a_missing_directory_is_an_io_error_and_leaves_nothing() {
        let dir = TempDir::new("missing-dir");
        let store = CoordinatorStatsStore::new(dir.path().join("no-such-dir").join("stats.bin"));
        assert!(matches!(
            store.save(&stats(1)),
            Err(CoordinatorStatsStoreError::Io(_))
        ));
        assert!(!store.staging_path().exists());
        // Load from the same missing directory is still just missing.
        assert_eq!(store.load().unwrap(), None);
    }
}
