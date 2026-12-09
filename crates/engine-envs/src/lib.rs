#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Reference environments: `physics_arena_3d` and `multi_agent_forage`.
//!
//! Both environments are fixed-timestep, fully deterministic, snapshotable and
//! built only from `engine-core` + `engine-physics` primitives.

/// 3D walled arena with lidar and a goal.
pub mod arena;
/// JSON configuration shared by the protocol and the C ABI.
pub mod config;
/// Roles, semantic labels and the `world/describe` templates.
pub mod describe;
/// Multi-agent resource collection and drop-off.
pub mod forage;
pub(crate) mod util;

pub use arena::{ArenaConfig, PhysicsArena};
pub use config::{ConfigError, EnvConfig};
pub use describe::{
    describe, semantic_label, DescribeOptions, Description, EntityDesc, Frame, Role, RoleKind,
    AHEAD_RANGE, MAX_NEAR, SEMANTIC_LABELS,
};
pub use forage::{ForageConfig, MultiAgentForage};
pub use util::world_hash_computations;

use engine_core::{
    ActionSpec, AdvanceOutcome, EntityId, EnvError, ObservationSpec, SimEnv, Snapshotable,
    StepOutcome, WorldHash,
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

    /// The stored role of an entity.
    pub fn role_of(&self, entity: EntityId) -> Option<RoleKind> {
        match self {
            Self::Arena(env) => env.role_of(entity),
            Self::Forage(env) => env.role_of(entity),
        }
    }

    /// Live entities in the ECS world: bodies plus the markers without one.
    pub fn entity_count(&self) -> usize {
        match self {
            Self::Arena(env) => env.entity_count(),
            Self::Forage(env) => env.entity_count(),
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
    fn snapshot(&self) -> Result<Vec<u8>, engine_core::CoreError> {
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

    /// Verifies the envelope checksum once: the tag is read from the opened
    /// envelope, which is then handed to the matching environment.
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
            util::ARENA_TAG => Ok(Self::Arena(PhysicsArena::load_opened(&snapshot)?)),
            util::FORAGE_TAG => Ok(Self::Forage(MultiAgentForage::load_opened(&snapshot)?)),
            other => Err(engine_core::CoreError::Snapshot(format!(
                "unknown environment tag {other}"
            ))),
        }
    }

    fn fork_in_memory(&self) -> Result<Self, engine_core::CoreError> {
        match self {
            Self::Arena(env) => env.fork_in_memory().map(Self::Arena),
            Self::Forage(env) => env.fork_in_memory().map(Self::Forage),
        }
    }

    fn restore_from(&mut self, source: &Self) -> Result<(), engine_core::CoreError> {
        match (self, source) {
            (Self::Arena(env), Self::Arena(source)) => env.restore_from(source),
            (Self::Forage(env), Self::Forage(source)) => env.restore_from(source),
            (target, source) => Err(engine_core::CoreError::Snapshot(format!(
                "cannot restore a {} environment from a {} one",
                target.kind(),
                source.kind()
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

    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError> {
        match self {
            Self::Arena(env) => env.advance(action),
            Self::Forage(env) => env.advance(action),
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

    fn is_done(&self) -> bool {
        AnyEnv::is_done(self)
    }

    fn agent_rewards(&self) -> Option<&[f32]> {
        AnyEnv::agent_rewards(self)
    }

    fn entity_translation(&self, entity: EntityId) -> Option<[f32; 3]> {
        match self {
            Self::Arena(env) => env.entity_translation(entity),
            Self::Forage(env) => env.entity_translation(entity),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn opens() -> u64 {
        util::ENVELOPE_OPENS.with(std::cell::Cell::get)
    }

    #[test]
    fn restore_paths_verify_the_envelope_checksum_once() {
        for kind in EnvKind::all() {
            let mut env = AnyEnv::new(kind).unwrap();
            env.reset(4).unwrap();
            let zero = vec![0.0; env.action_spec().dim];
            for _ in 0..5 {
                env.step(&zero).unwrap();
            }
            let sealed = env.snapshot().unwrap();

            let before = opens();
            let fork = AnyEnv::from_snapshot(&sealed).unwrap();
            assert_eq!(opens() - before, 1, "{}: from_snapshot", kind.label());
            assert_eq!(fork.world_hash(), env.world_hash());

            let before = opens();
            env.restore(&sealed).unwrap();
            assert_eq!(opens() - before, 1, "{}: restore", kind.label());

            let before = opens();
            let _ = env.fork_in_memory().unwrap();
            let mut other = AnyEnv::new(kind).unwrap();
            other.restore_from(&env).unwrap();
            assert_eq!(opens() - before, 0, "{}: in-memory path", kind.label());
        }
    }

    /// P3-M2 moved the payload to version 3 (every entity carries a `Role`). A
    /// version 2 payload under a valid envelope must be refused by name on every
    /// restore path, and a refused in-place restore must leave the env alone.
    #[test]
    fn version_two_payloads_are_rejected_by_name() {
        for kind in EnvKind::all() {
            let mut env = AnyEnv::new(kind).unwrap();
            env.reset(4).unwrap();
            let zero = vec![0.0; env.action_spec().dim];
            for _ in 0..5 {
                env.step(&zero).unwrap();
            }
            let sealed = env.snapshot().unwrap();
            let mut opened = util::open(&sealed).unwrap();
            assert_eq!(opened.payload[0], util::PAYLOAD_VERSION);
            assert_eq!(util::PAYLOAD_VERSION, 3);
            opened.payload[0] = 2;
            let old = util::seal(opened.tick, opened.world_hash, opened.payload).unwrap();

            let from = AnyEnv::from_snapshot(&old).err().unwrap().to_string();
            assert!(
                from.contains("payload version 2"),
                "{}: from_snapshot said {from}",
                kind.label()
            );
            let hash = env.world_hash();
            let tick = env.tick();
            let restore = env.restore(&old).err().unwrap().to_string();
            assert!(
                restore.contains("payload version 2"),
                "{}: restore said {restore}",
                kind.label()
            );
            assert_eq!(env.world_hash(), hash, "a refused restore changed the env");
            assert_eq!(env.tick(), tick);
            env.step(&zero).unwrap();
        }
    }
}
