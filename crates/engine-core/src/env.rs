//! Environment contract: reset, step, observe, snapshot, fork.

use std::any::Any;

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

/// Runtime world-edit description for `world/spawn` (P4-M3 PR-c).
/// `shape` is one of `ball`/`cuboid`/`capsule`/`cylinder`; `size` carries
/// `[radius]`, `[hx, hy, hz]`, `[half_height, radius]` or
/// `[half_height, radius]` respectively. `kind` is one of
/// `fixed`/`dynamic`/`kinematic_position`/`kinematic_velocity` (default
/// `dynamic`). Envs validate every field before touching state; a failed
/// edit changes nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct SpawnDesc {
    pub shape: String,
    pub size: Vec<f32>,
    pub kind: String,
    pub at: [f32; 3],
    pub linvel: [f32; 3],
    pub sensor: bool,
    pub semantic: u16,
}

impl SpawnDesc {
    pub fn new(shape: &str, size: Vec<f32>) -> Self {
        Self {
            shape: shape.to_string(),
            size,
            kind: "dynamic".to_string(),
            at: [0.0; 3],
            linvel: [0.0; 3],
            sensor: false,
            semantic: 0,
        }
    }
}

/// Partial body update for `world/set`: every `Some` field is applied,
/// every `None` field is left alone. At least one field must be set.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SetDesc {
    pub translation: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub linvel: Option<[f32; 3]>,
    pub angvel: Option<[f32; 3]>,
    pub enabled: Option<bool>,
}

impl SetDesc {
    pub fn is_empty(&self) -> bool {
        self.translation.is_none()
            && self.rotation.is_none()
            && self.linvel.is_none()
            && self.angvel.is_none()
            && self.enabled.is_none()
    }
}

/// Impulse edit for `world/apply_impulse`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpulseDesc {
    pub impulse: [f32; 3],
    pub angular_impulse: Option<[f32; 3]>,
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

    /// Spawns a new body-bearing entity (runtime world edit, P4-M3 PR-c).
    /// The default refuses: envs whose worlds are fixed scenes never
    /// override it. A successful edit is hashed (edit digest) and, through
    /// the protocol, recorded in traces, so replay reproduces it exactly.
    fn spawn_body(&mut self, _desc: &SpawnDesc) -> Result<EntityId, EnvError> {
        Err(EnvError::BadState(format!(
            "{} does not support world/spawn",
            self.kind()
        )))
    }

    /// Removes a body-bearing entity and its body. Default: unsupported.
    fn despawn_body(&mut self, _entity: EntityId) -> Result<(), EnvError> {
        Err(EnvError::BadState(format!(
            "{} does not support world/despawn",
            self.kind()
        )))
    }

    /// Applies a partial pose/velocity/enabled update. Default: unsupported.
    fn set_body(&mut self, _entity: EntityId, _desc: &SetDesc) -> Result<(), EnvError> {
        Err(EnvError::BadState(format!(
            "{} does not support world/set",
            self.kind()
        )))
    }

    /// Applies a linear (and optional angular) impulse. Default: unsupported.
    fn apply_body_impulse(
        &mut self,
        _entity: EntityId,
        _desc: &ImpulseDesc,
    ) -> Result<(), EnvError> {
        Err(EnvError::BadState(format!(
            "{} does not support world/apply_impulse",
            self.kind()
        )))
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

/// Object-safe environment interface: the [`SimEnv`] surface plus snapshot
/// and restore, callable through `Box<dyn DynEnv>` (P4-M1). Every
/// `SimEnv + Sync + 'static` type implements it automatically (blanket impl
/// below), so a third-party env only implements `SimEnv`/`Snapshotable` and
/// registers a factory. `from_snapshot` stays a concrete-type constructor:
/// boxed envs are rebuilt by a factory's `restore`, never through the trait
/// object. `Box<dyn DynEnv>` itself implements `SimEnv`/`Snapshotable` by
/// delegation, so generic containers (`VecWorld`, branch runners) work over
/// boxed envs unchanged; its `from_snapshot` is an error (see the impl).
pub trait DynEnv: Send + Sync + Any {
    fn kind(&self) -> &'static str;
    fn observation_spec(&self) -> &ObservationSpec;
    fn action_spec(&self) -> &ActionSpec;
    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError>;
    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError>;
    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError>;
    fn observation(&self) -> &[f32];
    fn events(&self) -> &[SimEvent];
    fn is_done(&self) -> bool;
    fn entity_translation(&self, entity: EntityId) -> Option<[f32; 3]>;
    fn agent_rewards(&self) -> Option<&[f32]>;
    fn tick(&self) -> u64;
    fn world_hash(&self) -> WorldHash;
    fn snapshot(&self) -> Result<Vec<u8>, CoreError>;
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError>;
    fn spawn_body(&mut self, desc: &SpawnDesc) -> Result<EntityId, EnvError>;
    fn despawn_body(&mut self, entity: EntityId) -> Result<(), EnvError>;
    fn set_body(&mut self, entity: EntityId, desc: &SetDesc) -> Result<(), EnvError>;
    fn apply_body_impulse(&mut self, entity: EntityId, desc: &ImpulseDesc) -> Result<(), EnvError>;

    /// Independent boxed copy at the current tick (the concrete type's
    /// in-memory fork).
    fn fork_box(&self) -> Result<Box<dyn DynEnv>, CoreError>;

    /// Replaces this env's state with `source`'s. The default goes through
    /// the snapshot envelope, which is equivalent to the concrete
    /// `restore_from` by D14 (an env restored from its own snapshot is
    /// indistinguishable from an in-memory fork of it).
    fn restore_from_dyn(&mut self, source: &dyn DynEnv) -> Result<(), CoreError> {
        if source.kind() != self.kind() {
            return Err(CoreError::InvalidData(format!(
                "cannot restore a {} environment from a {} one",
                self.kind(),
                source.kind()
            )));
        }
        let bytes = source.snapshot()?;
        self.restore(&bytes)
    }

    /// This env as `&dyn Any`, for downcasting to a concrete env type.
    fn as_any(&self) -> &dyn Any;
}

impl<T> DynEnv for T
where
    T: SimEnv + Sync + 'static,
{
    fn kind(&self) -> &'static str {
        <T as SimEnv>::kind(self)
    }
    fn observation_spec(&self) -> &ObservationSpec {
        <T as SimEnv>::observation_spec(self)
    }
    fn action_spec(&self) -> &ActionSpec {
        <T as SimEnv>::action_spec(self)
    }
    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        <T as SimEnv>::reset(self, seed)
    }
    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
        <T as SimEnv>::step(self, action)
    }
    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError> {
        <T as SimEnv>::advance(self, action)
    }
    fn observation(&self) -> &[f32] {
        <T as SimEnv>::observation(self)
    }
    fn events(&self) -> &[SimEvent] {
        <T as SimEnv>::events(self)
    }
    fn is_done(&self) -> bool {
        <T as SimEnv>::is_done(self)
    }
    fn entity_translation(&self, entity: EntityId) -> Option<[f32; 3]> {
        <T as SimEnv>::entity_translation(self, entity)
    }
    fn agent_rewards(&self) -> Option<&[f32]> {
        <T as SimEnv>::agent_rewards(self)
    }
    fn tick(&self) -> u64 {
        <T as SimEnv>::tick(self)
    }
    fn world_hash(&self) -> WorldHash {
        <T as SimEnv>::world_hash(self)
    }
    fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
        <T as Snapshotable>::snapshot(self)
    }
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        <T as Snapshotable>::restore(self, bytes)
    }
    fn spawn_body(&mut self, desc: &SpawnDesc) -> Result<EntityId, EnvError> {
        <T as SimEnv>::spawn_body(self, desc)
    }
    fn despawn_body(&mut self, entity: EntityId) -> Result<(), EnvError> {
        <T as SimEnv>::despawn_body(self, entity)
    }
    fn set_body(&mut self, entity: EntityId, desc: &SetDesc) -> Result<(), EnvError> {
        <T as SimEnv>::set_body(self, entity, desc)
    }
    fn apply_body_impulse(&mut self, entity: EntityId, desc: &ImpulseDesc) -> Result<(), EnvError> {
        <T as SimEnv>::apply_body_impulse(self, entity, desc)
    }
    fn fork_box(&self) -> Result<Box<dyn DynEnv>, CoreError> {
        Ok(Box::new(<T as Snapshotable>::fork_in_memory(self)?))
    }
    fn restore_from_dyn(&mut self, source: &dyn DynEnv) -> Result<(), CoreError> {
        // Fast path: a same-type source restores in memory (no envelope
        // round trip), exactly like the concrete `restore_from`.
        if let Some(source) = source.as_any().downcast_ref::<T>() {
            return <T as Snapshotable>::restore_from(self, source);
        }
        if source.kind() != <T as SimEnv>::kind(self) {
            return Err(CoreError::InvalidData(format!(
                "cannot restore a {} environment from a {} one",
                <T as SimEnv>::kind(self),
                source.kind()
            )));
        }
        let bytes = source.snapshot()?;
        self.restore(&bytes)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl SimEnv for Box<dyn DynEnv> {
    fn kind(&self) -> &'static str {
        (**self).kind()
    }
    fn observation_spec(&self) -> &ObservationSpec {
        (**self).observation_spec()
    }
    fn action_spec(&self) -> &ActionSpec {
        (**self).action_spec()
    }
    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        (**self).reset(seed)
    }
    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
        (**self).step(action)
    }
    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError> {
        (**self).advance(action)
    }
    fn observation(&self) -> &[f32] {
        (**self).observation()
    }
    fn events(&self) -> &[SimEvent] {
        (**self).events()
    }
    fn is_done(&self) -> bool {
        (**self).is_done()
    }
    fn entity_translation(&self, entity: EntityId) -> Option<[f32; 3]> {
        (**self).entity_translation(entity)
    }
    fn agent_rewards(&self) -> Option<&[f32]> {
        (**self).agent_rewards()
    }
    fn tick(&self) -> u64 {
        (**self).tick()
    }
    fn world_hash(&self) -> WorldHash {
        (**self).world_hash()
    }
    fn spawn_body(&mut self, desc: &SpawnDesc) -> Result<EntityId, EnvError> {
        (**self).spawn_body(desc)
    }
    fn despawn_body(&mut self, entity: EntityId) -> Result<(), EnvError> {
        (**self).despawn_body(entity)
    }
    fn set_body(&mut self, entity: EntityId, desc: &SetDesc) -> Result<(), EnvError> {
        (**self).set_body(entity, desc)
    }
    fn apply_body_impulse(&mut self, entity: EntityId, desc: &ImpulseDesc) -> Result<(), EnvError> {
        (**self).apply_body_impulse(entity, desc)
    }
}

impl Snapshotable for Box<dyn DynEnv> {
    fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
        (**self).snapshot()
    }
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        (**self).restore(bytes)
    }
    fn from_snapshot(_bytes: &[u8]) -> Result<Self, CoreError> {
        Err(CoreError::InvalidData(
            "a boxed env cannot be rebuilt from snapshot bytes without its \
             factory; restore through the registry instead"
                .to_string(),
        ))
    }
    fn fork_in_memory(&self) -> Result<Self, CoreError> {
        (**self).fork_box()
    }
    fn fork(&mut self) -> Result<Self, CoreError> {
        (**self).fork_box()
    }
    fn restore_from(&mut self, source: &Self) -> Result<(), CoreError> {
        (**self).restore_from_dyn(source.as_ref())
    }
}
