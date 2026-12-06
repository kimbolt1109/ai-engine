#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Bit-exact world snapshot envelope, checksums and in-memory snapshot store.
//! Implementation lands in Phase 3 (P3.1-P3.3).

/// Snapshot envelope/versioning.
pub mod envelope;
/// Bounded in-memory snapshot store.
pub mod store;
