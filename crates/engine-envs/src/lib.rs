#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Reference environments: `physics_arena_3d` and `multi_agent_forage`.
//!
//! Both environments are fixed-timestep, fully deterministic, snapshotable and
//! built only from `engine-core` + `engine-physics` primitives.

/// 3D walled arena with lidar and a goal.
pub mod arena;
mod describe;
/// Multi-agent resource collection and drop-off.
pub mod forage;
pub(crate) mod util;

pub use arena::{ArenaConfig, PhysicsArena};
pub use describe::EntityDesc;
pub use forage::{ForageConfig, MultiAgentForage};

use engine_core::{
    ActionSpec, EntityId, EnvError, ObservationSpec, SimEnv, Snapshotable, StepOutcome, WorldHash,
};

/// Environment selector used by the protocol, FFI and benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvKind {
    PhysicsArena3d,
    MultiAgentForage,
}

impl EnvKind {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "physics_arena_3d" => Some(Self::PhysicsArena3d),
            "multi_agent_forage" | "multi_agent_forage_3d" => Some(Self::MultiAgentForage),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PhysicsArena3d => "physics_arena_3d",
            Self::MultiAgentForage => "multi_agent_forage",
        }
    }

    pub fn all() -> [Self; 2] {
        [Self::PhysicsArena3d, Self::MultiAgentForage]
    }
}

/// Tagged union so servers and FFI can hold either environment.
pub enum AnyEnv {
    Arena(PhysicsArena),
    Forage(MultiAgentForage),
}

impl AnyEnv {
    /// Creates an environment with its default configuration.
    pub fn new(kind: EnvKind) -> Result<Self, EnvError> {
        match kind {
            EnvKind::PhysicsArena3d => Ok(Self::Arena(PhysicsArena::new(ArenaConfig::default())?)),
            EnvKind::MultiAgentForage => Ok(Self::Forage(MultiAgentForage::new(
                ForageConfig::default(),
            )?)),
        }
    }

    pub fn kind_enum(&self) -> EnvKind {
        match self {
            Self::Arena(_) => EnvKind::PhysicsArena3d,
            Self::Forage(_) => EnvKind::MultiAgentForage,
        }
    }

    pub fn arena(&self) -> Option<&PhysicsArena> {
        match self {
            Self::Arena(env) => Some(env),
            Self::Forage(_) => None,
        }
    }

    pub fn forage(&self) -> Option<&MultiAgentForage> {
        match self {
            Self::Forage(env) => Some(env),
            Self::Arena(_) => None,
        }
    }

    pub fn is_done(&self) -> bool {
        match self {
            Self::Arena(env) => env.is_done(),
            Self::Forage(env) => env.is_done(),
        }
    }

    pub fn agent_rewards(&self) -> Option<&[f32]> {
        match self {
            Self::Arena(_) => None,
            Self::Forage(env) => Some(env.agent_rewards()),
        }
    }

    /// The environment's physics world, for sensors and diagnostics.
    pub fn physics(&self) -> &engine_physics::PhysicsWorld {
        match self {
            Self::Arena(env) => env.physics(),
            Self::Forage(env) => env.physics(),
        }
    }

    /// Flat entity descriptions for `world/query` and diagnostics.
    pub fn entity_descriptions(&self) -> Vec<EntityDesc> {
        match self {
            Self::Arena(env) => env.entity_descriptions(),
            Self::Forage(env) => env.entity_descriptions(),
        }
    }

    /// Entity observed by sensors at an agent index.
    pub fn agent_entity(&self, agent_index: usize) -> Option<EntityId> {
        match self {
            Self::Arena(env) => env.agent_entity(agent_index),
            Self::Forage(env) => env.agent_entity(agent_index),
        }
    }

    /// Camera origin and yaw for an agent (the arena has a single agent).
    pub fn camera_pose(&self, agent_index: usize) -> Option<([f32; 3], f32)> {
        match self {
            Self::Arena(env) => env
                .agent_entity(agent_index)
                .and_then(|_| env.camera_pose()),
            Self::Forage(env) => env.camera_pose(agent_index),
        }
    }
}

impl Snapshotable for AnyEnv {
    fn snapshot(&mut self) -> Result<Vec<u8>, engine_core::CoreError> {
        match self {
            Self::Arena(env) => env.snapshot(),
            Self::Forage(env) => env.snapshot(),
        }
    }

    fn restore(&mut self, bytes: &[u8]) -> Result<(), engine_core::CoreError> {
        match self {
            Self::Arena(env) => env.restore(bytes),
            Self::Forage(env) => env.restore(bytes),
        }
    }

    fn from_snapshot(bytes: &[u8]) -> Result<Self, engine_core::CoreError> {
        let snapshot = util::open(bytes)?;
        let mut reader = engine_core::CanonicalReader::new(&snapshot.payload);
        let version = reader.read_u8()?;
        if version != util::PAYLOAD_VERSION {
            return Err(engine_core::CoreError::Snapshot(format!(
                "unsupported env payload version {version}"
            )));
        }
        let tag = reader.read_u8()?;
        match tag {
            util::ARENA_TAG => Ok(Self::Arena(PhysicsArena::from_snapshot(bytes)?)),
            util::FORAGE_TAG => Ok(Self::Forage(MultiAgentForage::from_snapshot(bytes)?)),
            other => Err(engine_core::CoreError::Snapshot(format!(
                "unknown environment tag {other}"
            ))),
        }
    }
}

impl SimEnv for AnyEnv {
    fn kind(&self) -> &'static str {
        match self {
            Self::Arena(env) => env.kind(),
            Self::Forage(env) => env.kind(),
        }
    }

    fn observation_spec(&self) -> &ObservationSpec {
        match self {
            Self::Arena(env) => env.observation_spec(),
            Self::Forage(env) => env.observation_spec(),
        }
    }

    fn action_spec(&self) -> &ActionSpec {
        match self {
            Self::Arena(env) => env.action_spec(),
            Self::Forage(env) => env.action_spec(),
        }
    }

    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        match self {
            Self::Arena(env) => env.reset(seed),
            Self::Forage(env) => env.reset(seed),
        }
    }

    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
        match self {
            Self::Arena(env) => env.step(action),
            Self::Forage(env) => env.step(action),
        }
    }

    fn observation(&self) -> &[f32] {
        match self {
            Self::Arena(env) => env.observation(),
            Self::Forage(env) => env.observation(),
        }
    }

    fn events(&self) -> &[engine_core::SimEvent] {
        match self {
            Self::Arena(env) => env.events(),
            Self::Forage(env) => env.events(),
        }
    }

    fn tick(&self) -> u64 {
        match self {
            Self::Arena(env) => env.tick(),
            Self::Forage(env) => env.tick(),
        }
    }

    fn world_hash(&self) -> WorldHash {
        match self {
            Self::Arena(env) => env.world_hash(),
            Self::Forage(env) => env.world_hash(),
        }
    }
}

/// Creators used by vectorized worlds, the protocol and the FFI layer.
pub fn create_env(kind: EnvKind) -> Result<AnyEnv, EnvError> {
    AnyEnv::new(kind)
}
