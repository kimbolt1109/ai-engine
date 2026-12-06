#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Vectorized multi-environment stepping with flat observation/action buffers.

/// `VecWorld` implementation and seed derivation.
pub mod vec_world;

pub use vec_world::{child_seed, VecError, VecWorld};
