//! Shared storage: extent-based block store, chain replication, RWX share, scrubbing and
//! repair planning, locality hints (Phase 2).

pub mod chain;
pub mod extent;
pub mod file_backend;
pub mod scrub;
pub mod share;
