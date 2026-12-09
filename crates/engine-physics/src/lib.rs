#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Deterministic Rapier 3D rigid-body integration with canonical entity
//! mapping, spatial queries and bit-exact snapshots.

/// Physics world implementation.
pub mod physics;

pub use physics::{
    BodyDesc, BodyInfo, BodyKind, BodyState, ColliderDesc, ColliderShape, CollisionGroups,
    ContactEvent, ContactForceSummary, ContactKind, JointDesc, JointId, JointKindSpec,
    JointMotorSpec, PhysicsError, PhysicsWorld, RayHit, RAPIER_VERSION, SNAPSHOT_VERSION,
};
