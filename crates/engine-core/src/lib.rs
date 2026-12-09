#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Canonical deterministic simulation core.
//!
//! Everything that can affect a simulation tick lives here and is fully
//! deterministic, snapshotable and hashable:
//!
//! - [`entity::EntityId`] — an opaque, monotonically allocated 64-bit handle.
//! - [`ecs::World`] — typed component storage ordered canonically by entity.
//! - [`clock::SimClock`] — fixed-timestep clock, never wall-clock driven.
//! - [`rng::DeterministicRng`] — seeded ChaCha8 stream with snapshotable state.
//! - [`hash::WorldHash`] — canonical BLAKE3 digest of the whole world.
//! - [`env::SimEnv`] — the observation/action/reset/step contract.

pub mod binio;
pub mod clock;
pub mod ecs;
pub mod entity;
pub mod env;
pub mod error;
pub mod hash;
pub mod rng;
pub mod spec;

pub use binio::{CanonicalReader, CanonicalWriter};
pub use clock::SimClock;
pub use ecs::{Component, World};
pub use entity::{EntityAllocator, EntityId};
pub use env::{
    AdvanceOutcome, DynEnv, HashPolicy, ImpulseDesc, SetDesc, SimEnv, SimEvent, Snapshotable,
    SpawnDesc, StepOutcome, StepResult,
};
pub use error::{CoreError, EnvError};
pub use hash::{CanonicalHasher, WorldHash};
pub use rng::{DeterministicRng, RngState};
pub use spec::{ActionSpace, ActionSpec, FieldSpec, ObservationSpace, ObservationSpec};
