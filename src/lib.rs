//! Shared storage: extent-based block store, chain replication, RWX share, scrubbing,
//! repair planning, the extent-fetch protocol and the repair coordinator, locality hints (Phase 2).

pub mod chain;
pub mod coordinator;
pub mod coordinator_stats_store;
pub mod extent;
pub mod fetch;
pub mod file_backend;
pub mod scrub;
pub mod share;
