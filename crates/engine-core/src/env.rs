//! Environment contract: reset, step, observe, snapshot, fork.

use serde::Serialize;

use crate::entity::EntityId;
use crate::error::{CoreError, EnvError};
use crate::hash::WorldHash;
use crate::spec::{ActionSpec, ObservationSpec};

/// Bit-exact snapshot capability. Envs implement this so that `fork` can
/// produce an independent copy from snapshot bytes.
///
/// There are two interchangeable branch paths. The envelope path (`snapshot`,
/// `restore`, `from_snapshot`, `fork`) is self-contained: it can cross a process
/// boundary and survives a restart. The in-memory path (`fork_in_memory`,
/// `restore_from`) copies live state without encoding it. Invariant D14: for
/// every environment the two paths yield the same `world_hash` and bitwise-equal
/// observations, now and for every later tick.
pub trait Snapshotable: Sized {
    /// Sealed, checksummed snapshot bytes of the current state.
    fn snapshot(&self) -> Result<Vec<u8>, CoreError>;
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError>;
    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError>;

    /// Independent copy of this environment at the current tick.
    fn fork(&mut self) -> Result<Self, CoreError> {
        let bytes = self.snapshot()?;
        Self::from_snapshot(&bytes)
    }

    /// Independent in-memory copy of this environment at the current tick.
    ///
    /// The provided implementation takes the envelope path. Environments that
    /// can copy their state cheaper override it, and the override must be
    /// equivalent to `fork` (D14).
    fn fork_in_memory(&self) -> Result<Self, CoreError> {
        let bytes = self.snapshot()?;
        Self::from_snapshot(&bytes)
    }

    /// Replaces this environment's state with a copy of `source`'s current
    /// state, without encoding it.
    ///
    /// The provided implementation takes the envelope path. An override may
    /// keep reusable scratch memory of `self`, but afterwards `self` must be
    /// indistinguishable from `source.fork_in_memory()` (D14). On error `self`
    /// is unchanged.
    fn restore_from(&mut self, source: &Self) -> Result<(), CoreError> {
        let bytes = source.snapshot()?;
        self.restore(&bytes)
    }
}

/// When an environment, or a vector of them, computes the canonical
/// [`WorldHash`] during stepping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HashPolicy {
    /// Every step returns the hash of the state it produced. The default, and
    /// the only policy the protocol's `world_hash` field ever uses.
    #[default]
    EveryTick,
    /// Steps skip the hash. It is computed only when asked for, from the
    /// current state, so it is never stale.
    OnDemand,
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

/// Result of advancing one tick without computing the canonical hash.
///
/// It carries exactly the fields of [`StepOutcome`] except the hash, so a caller
/// that skipped hashing cannot read a stale one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdvanceOutcome {
    pub tick: u64,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

impl AdvanceOutcome {
    /// Completes the outcome with the hash of the state it produced.
    pub fn with_hash(self, world_hash: WorldHash) -> StepOutcome {
        StepOutcome {
            tick: self.tick,
            reward: self.reward,
            terminated: self.terminated,
            truncated: self.truncated,
            world_hash,
        }
    }
}

impl From<StepOutcome> for AdvanceOutcome {
    fn from(outcome: StepOutcome) -> Self {
        Self {
            tick: outcome.tick,
            reward: outcome.reward,
            terminated: outcome.terminated,
            truncated: outcome.truncated,
        }
    }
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
    /// A solid contact that ended this tick (was `Collision` when it started).
    ContactStopped {
        entity: EntityId,
        other: EntityId,
    },
    /// A body entered a sensor collider this tick.
    SensorEnter {
        entity: EntityId,
        other: EntityId,
    },
    /// A body left a sensor collider this tick.
    SensorExit {
        entity: EntityId,
        other: EntityId,
    },
    /// An environment-defined event. `entity` is the primary entity,
    /// `other` the secondary one when there is one, and `values` are
    /// event-specific payload numbers in the emitting env's own order.
    Custom {
        name: String,
        entity: EntityId,
        other: Option<EntityId>,
        values: Vec<f32>,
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

    /// Advances exactly one fixed tick and does not compute the canonical hash.
    ///
    /// The state, observation, events and every returned field are identical to
    /// `step`; only the hash is left out, so call `world_hash` when it is
    /// needed. The provided implementation delegates to `step`, so an
    /// environment that never overrides it stays correct, just not faster.
    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError> {
        self.step(action).map(AdvanceOutcome::from)
    }

    /// The observation produced by the last `reset`/`step`.
    fn observation(&self) -> &[f32];

    /// Events emitted by the last `reset`/`step`, in canonical order.
    fn events(&self) -> &[SimEvent];

    /// Whether this episode has ended. Implementations that clear transient
    /// events during restore override this with their persisted episode flag.
    fn is_done(&self) -> bool {
        self.events()
            .iter()
            .any(|event| matches!(event, SimEvent::EpisodeEnded { .. }))
    }

    /// Read-only position lookup used by branch stopping conditions: the
    /// rigid-body translation, or the marker's own position for entities that
    /// have none (the arena goal, the forage drop site). `None` only when the
    /// entity has no position at all.
    fn entity_translation(&self, _entity: EntityId) -> Option<[f32; 3]> {
        None
    }

    /// Per-agent rewards of the last `reset`/`step`/`advance`, in agent order,
    /// for multi-agent environments. Their sum is the scalar reward. `None` for
    /// single-agent environments, whose only reward is the scalar one.
    fn agent_rewards(&self) -> Option<&[f32]> {
        None
    }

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
