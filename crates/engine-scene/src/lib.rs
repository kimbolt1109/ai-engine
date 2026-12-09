#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! SceneSpec v1 and the generic `SceneEnv` built from it (P4-M2).
//!
//! Stage 1 (this module layout): `spec` (types + serde), `validate`
//! (JSON-pointer validation) and `canonical` (the spec hash). Stage 2 adds
//! `build`/`terms` and the `SceneEnv` itself; stage 3 wires it into the
//! registry and protocol. The term set is closed — see `spec.rs`.

/// Scene construction from a spec (internal).
pub(crate) mod build;
/// Canonical spec bytes and hash.
pub mod canonical;
/// The generic `SceneEnv`.
pub mod env;
/// SceneSpec v1 types.
pub mod spec;
/// Closed term implementations (placement, controllers, observations).
pub(crate) mod terms;
/// Spec validation with JSON pointers.
pub mod validate;

pub use env::SceneEnv;

pub use canonical::{canonical_bytes, spec_hash};
pub use spec::{
    AgentSpec, AvoidTerm, AxisSpec, BodyKindSpec, BodySpec, ControllerTerm, FallbackRadius,
    FallbackTerm, ObservationTerm, PlacementTerm, RewardTerm, RoleSpec, RoomSpec, SceneSpec,
    ShapeSpec, SizeRandom, SpawnerSpec, TerminationTerm, SCENE_FORMAT,
};
pub use validate::{validate, SpecError};

/// The checked-in JSON Schema for `SceneSpec` (`scene.schema.json`),
/// parsed once per call (it is a compile-time embedded constant).
pub fn schema_json() -> serde_json::Value {
    serde_json::from_str(include_str!("../scene.schema.json")).unwrap_or(serde_json::Value::Null)
}
