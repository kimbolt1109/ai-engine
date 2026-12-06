//! Typed error enums for the core, simulation and environment layers.

use crate::entity::EntityId;

/// Errors raised by canonical encoding, world state and the core primitives.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CoreError {
    #[error("entity {0:?} is not alive")]
    EntityNotAlive(EntityId),
    #[error("component type `{0}` is not registered in this world")]
    UnknownComponent(String),
    #[error("entity {0:?} appears more than once in one column")]
    DuplicateEntity(EntityId),
    #[error("component `{0}` references dead entity {1:?}")]
    OrphanComponent(String, EntityId),
    #[error("buffer truncated: need {need} bytes but only {have} remain")]
    Truncated { need: usize, have: usize },
    #[error("invalid data: {0}")]
    InvalidData(String),
    #[error("invalid timestep: {0} (must be finite and > 0)")]
    InvalidTimestep(f32),
    #[error("unsupported format version {0}")]
    UnsupportedVersion(u8),
    #[error("{0} trailing bytes after decode")]
    TrailingBytes(usize),
    #[error("invalid RNG state")]
    InvalidRngState,
    #[error("snapshot envelope error: {0}")]
    Snapshot(String),
}

/// Errors raised by environment stepping. Wraps [`CoreError`] and adds the
/// action/termination failures an agent can cause.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum EnvError {
    #[error(transparent)]
    Core(#[from] CoreError),
    #[error("action length mismatch: expected {expected}, got {got}")]
    ActionShape { expected: usize, got: usize },
    #[error("action[{index}] is not finite")]
    NonFiniteAction { index: usize },
    #[error("invalid environment configuration: {0}")]
    Config(String),
    #[error("snapshot rejected: {0}")]
    Snapshot(String),
    #[error("physics failure: {0}")]
    Physics(String),
    #[error("environment is in an invalid state: {0}")]
    BadState(String),
}
