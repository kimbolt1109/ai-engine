#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! SceneSpec v1 and the generic `SceneEnv` built from it (P4-M2).
//!
//! Stage 1 (this module layout): `spec` (types + serde), `validate`
//! (JSON-pointer validation) and `canonical` (the spec hash). Stage 2 adds
//! `build`/`terms` and the `SceneEnv` itself; stage 3 wires it into the
//! registry and protocol. The term set is closed — see `spec.rs`.

/// Canonical spec bytes and hash.
pub mod canonical;
/// SceneSpec v1 types.
pub mod spec;
/// Spec validation with JSON pointers.
pub mod validate;

pub use canonical::{canonical_bytes, spec_hash};
pub use spec::{
    AgentSpec, AvoidTerm, AxisSpec, BodyKindSpec, BodySpec, ControllerTerm, FallbackRadius,
    FallbackTerm, ObservationTerm, PlacementTerm, RewardTerm, RoleSpec, RoomSpec, SceneSpec,
    ShapeSpec, SizeRandom, SpawnerSpec, TerminationTerm, SCENE_FORMAT,
};
pub use validate::{validate, SpecError};
