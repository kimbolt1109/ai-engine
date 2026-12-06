//! Environment contract: reset, step, observe, snapshot, fork.

use serde::Serialize;

use crate::entity::EntityId;
use crate::error::{CoreError, EnvError};
use crate::hash::WorldHash;
use crate::spec::{ActionSpec, ObservationSpec};

/// Bit-exact snapshot capability. Envs implement this so that `fork` can
/// produce an independent copy from snapshot bytes.
pub trait Snapshotable: Sized {
    fn snapshot(&mut self) -> Result<Vec<u8>, CoreError>;
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError>;
    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError>;

    /// Independent copy of this environment at the current tick.
    fn fork(&mut self) -> Result<Self, CoreError> {
        let bytes = self.snapshot()?;
        Self::from_snapshot(&bytes)
    }
}

/// Result of one simulation step, without the observation copy.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutcome {
    pub tick: u64,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub world_hash: WorldHash,
}

/// Full step result including the flat observation and emitted events.
#[derive(Clone, Debug, PartialEq)]
pub struct StepResult {
    pub tick: u64,
    pub observation: Vec<f32>,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub world_hash: WorldHash,
    pub events: Vec<SimEvent>,
}

/// Structured simulation events, ordered deterministically.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SimEvent {
    GoalReached {
        entity: EntityId,
        target: EntityId,
    },
    Collision {
        entity: EntityId,
        other: EntityId,
    },
    ResourceCollected {
        agent: EntityId,
        resource: EntityId,
        amount: f32,
    },
    ResourceDeposited {
        agent: EntityId,
        amount: f32,
        team_total: f32,
    },
    EpisodeEnded {
        terminated: bool,
        truncated: bool,
        tick: u64,
    },
}

/// The environment interface every simulation implements.
pub trait SimEnv: Snapshotable + Send {
    /// Stable identifier used by the protocol (`physics_arena_3d`, ...).
    fn kind(&self) -> &'static str;
    fn observation_spec(&self) -> &ObservationSpec;
    fn action_spec(&self) -> &ActionSpec;

    /// Resets and reseeds the episode, returning the first outcome.
    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError>;

    /// Advances exactly one fixed tick.
    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError>;

    /// The observation produced by the last `reset`/`step`.
    fn observation(&self) -> &[f32];

    /// Events emitted by the last `reset`/`step`, in canonical order.
    fn events(&self) -> &[SimEvent];

    fn tick(&self) -> u64;
    fn world_hash(&self) -> WorldHash;

    /// Full result for protocol/tool consumers.
    fn step_full(&mut self, action: &[f32]) -> Result<StepResult, EnvError>
    where
        Self: Sized,
    {
        let outcome = self.step(action)?;
        Ok(StepResult {
            tick: outcome.tick,
            observation: self.observation().to_vec(),
            reward: outcome.reward,
            terminated: outcome.terminated,
            truncated: outcome.truncated,
            world_hash: outcome.world_hash,
            events: self.events().to_vec(),
        })
    }

    /// Resets and returns the initial observation with reward 0.
    fn reset_full(&mut self, seed: u64) -> Result<StepResult, EnvError>
    where
        Self: Sized,
    {
        let outcome = self.reset(seed)?;
        Ok(StepResult {
            tick: outcome.tick,
            observation: self.observation().to_vec(),
            reward: outcome.reward,
            terminated: outcome.terminated,
            truncated: outcome.truncated,
            world_hash: outcome.world_hash,
            events: self.events().to_vec(),
        })
    }
}
