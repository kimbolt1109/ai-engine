#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Vectorized multi-environment stepping with flat observation/action buffers.

/// `VecWorld` implementation and seed derivation.
pub mod vec_world;

/// Independent, deterministic branch rollouts on reusable worker worlds.
pub mod branch;

pub use branch::{
    until_reason, validate_branches, validate_until, Branch, BranchError, BranchInput,
    BranchResult, BranchRunner, DistanceTarget, EventKind, RolloutOptions, Segment, StopReason,
    TickedEvent, UntilCondition, MAX_UNTIL_CONDITIONS,
};

pub use vec_world::{child_seed, VecError, VecWorld};
