//! Shared storage: extent-based block store, chain replication, RWX share, scrubbing,
//! repair planning and the extent-fetch protocol, locality hints (Phase 2).

pub mod chain;
pub mod extent;
pub mod fetch;
pub mod file_backend;
pub mod scrub;
pub mod share;
