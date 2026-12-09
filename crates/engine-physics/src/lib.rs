#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Deterministic Rapier 3D rigid-body integration with canonical entity
//! mapping, spatial queries and bit-exact snapshots.

/// Physics world implementation.
pub mod physics;

pub use physics::{
    BodyDesc, BodyInfo, BodyKind, BodyState, ColliderShape, CollisionGroups, ContactEvent,
    ContactKind, PhysicsError, PhysicsWorld, RayHit, RAPIER_VERSION, SNAPSHOT_VERSION,
};
