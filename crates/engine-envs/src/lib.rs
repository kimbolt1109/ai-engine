#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Reference environments: `physics_arena_3d` and `multi_agent_forage`, plus
//! the open registry third-party environments register with (P4-M1).
//!
//! Both environments are fixed-timestep, fully deterministic, snapshotable and
//! built only from `engine-core` + `engine-physics` primitives. All env
//! construction goes through [`Registry`]: the protocol, the FFI and the
//! bench create envs from factories, never from concrete types (I14).

/// 3D walled arena with lidar and a goal.
pub mod arena;
/// JSON configuration shared by the protocol and the C ABI.
pub mod config;
/// Shared simulation core (world, physics, clock, RNG, snapshot payload).
pub mod core;
/// Roles, semantic labels and the `world/describe` templates.
pub mod describe;
/// Multi-agent resource collection and drop-off.
pub mod forage;
pub mod util;

pub use arena::{ArenaConfig, PhysicsArena};
pub use config::{ConfigError, EnvConfig};
pub use describe::{
    describe, semantic_label, DescribeOptions, Description, EntityDesc, Frame, Role, RoleKind,
    AHEAD_RANGE, MAX_NEAR, SEMANTIC_LABELS,
};
pub use engine_core::DynEnv;
pub use forage::{ForageConfig, MultiAgentForage};
pub use util::world_hash_computations;

use engine_core::{
    ActionSpec, AdvanceOutcome, CoreError, EntityId, EnvError, ObservationSpec, SimEnv,
    Snapshotable, StepOutcome, WorldHash,
};
use engine_snapshot::envelope::WorldSnapshot;
use serde_json::{json, Value};

/// Environment selector for the built-in environments, used by the FFI and
/// benchmarks. Third-party envs register by name string instead.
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

/// How one environment type is created, described and restored. Registering
/// an env is one `Registry::register` call with one of these. `restore` takes
/// sealed snapshot bytes the env produced; `restore_opened` takes an
/// envelope whose checksum was already verified (the registry peeks at the
/// payload tag first), so restore paths still verify exactly once.
pub type FactoryDescribe = fn() -> Result<Value, EnvError>;
pub type FactoryCreate = fn(&Value) -> Result<Box<dyn DynEnv>, ConfigError>;
pub type FactoryRestore = fn(&[u8]) -> Result<Box<dyn DynEnv>, CoreError>;
pub type FactoryRestoreOpened = fn(&WorldSnapshot) -> Result<Box<dyn DynEnv>, CoreError>;

pub struct EnvFactory {
    pub name: &'static str,
    pub describe: FactoryDescribe,
    pub create: FactoryCreate,
    pub restore: FactoryRestore,
    pub restore_opened: FactoryRestoreOpened,
}

impl EnvFactory {
    pub const fn new(
        name: &'static str,
        describe: FactoryDescribe,
        create: FactoryCreate,
        restore: FactoryRestore,
        restore_opened: FactoryRestoreOpened,
    ) -> Self {
        Self {
            name,
            describe,
            create,
            restore,
            restore_opened,
        }
    }
}

/// Deterministic env registry: factories in registration order, looked up by
/// name. The built-ins register first (see [`Registry::with_builtins`]);
/// third-party envs append.
#[derive(Default)]
pub struct Registry {
    factories: Vec<EnvFactory>,
}

impl Registry {
    pub fn new() -> Self {
        Self {
            factories: Vec::new(),
        }
    }

    /// A registry with the two built-in environments.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        // Distinct built-in names cannot collide.
        let _ = registry.register(arena_factory());
        let _ = registry.register(forage_factory());
        registry
    }

    /// Registers one factory. A duplicate name is an error and registers
    /// nothing.
    pub fn register(&mut self, factory: EnvFactory) -> Result<(), CoreError> {
        if self
            .factories
            .iter()
            .any(|existing| existing.name == factory.name)
        {
            return Err(CoreError::InvalidData(format!(
                "env_type `{}` is already registered",
                factory.name
            )));
        }
        self.factories.push(factory);
        Ok(())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.factories.iter().any(|factory| factory.name == name)
    }

    pub fn names(&self) -> Vec<&'static str> {
        self.factories.iter().map(|factory| factory.name).collect()
    }

    /// Creates an unreset env of `name` from its JSON `config` (the caller
    /// resets it with the episode seed, as `env/create` always did).
    pub fn create(&self, name: &str, config: &Value) -> Result<Box<dyn DynEnv>, ConfigError> {
        let factory = self
            .factories
            .iter()
            .find(|factory| factory.name == name)
            .ok_or_else(|| ConfigError {
                message: format!("unknown env_type `{name}`"),
                data: json!({"expected": self.names(), "got": name}),
            })?;
        (factory.create)(config)
    }

    /// Rebuilds the env a sealed snapshot came from, by the string tag in
    /// its payload. The envelope checksum is verified once, here.
    pub fn restore(&self, bytes: &[u8]) -> Result<Box<dyn DynEnv>, CoreError> {
        let snapshot = util::open(bytes)?;
        let tag = payload_tag(&snapshot.payload)?;
        let factory = self
            .factories
            .iter()
            .find(|factory| factory.name == tag)
            .ok_or_else(|| CoreError::Snapshot(format!("unknown environment tag {tag}")))?;
        (factory.restore_opened)(&snapshot)
    }

    /// `engine/info` entries for every registered env, in registration order.
    pub fn describe_all(&self) -> Result<Vec<Value>, EnvError> {
        self.factories
            .iter()
            .map(|factory| (factory.describe)())
            .collect()
    }
}

/// Reads the env tag from a v4 payload (version byte, then the tag string)
/// without touching the rest of the payload.
fn payload_tag(payload: &[u8]) -> Result<&str, CoreError> {
    let mut reader = engine_core::CanonicalReader::new(payload);
    let version = reader.read_u8()?;
    if version != util::PAYLOAD_VERSION {
        return Err(CoreError::Snapshot(format!(
            "unsupported env payload version {version}"
        )));
    }
    reader.read_str()
}

/// The process-wide registry with the built-in environments.
pub fn default_registry() -> &'static Registry {
    static REGISTRY: std::sync::OnceLock<Registry> = std::sync::OnceLock::new();
    REGISTRY.get_or_init(Registry::with_builtins)
}

fn arena_factory() -> EnvFactory {
    EnvFactory::new(
        "physics_arena_3d",
        arena::describe_env,
        arena::create_env,
        |bytes| PhysicsArena::from_snapshot(bytes).map(|env| Box::new(env) as Box<dyn DynEnv>),
        |snapshot| PhysicsArena::load_opened(snapshot).map(|env| Box::new(env) as Box<dyn DynEnv>),
    )
}

fn forage_factory() -> EnvFactory {
    EnvFactory::new(
        "multi_agent_forage",
        forage::describe_env,
        forage::create_env,
        |bytes| MultiAgentForage::from_snapshot(bytes).map(|env| Box::new(env) as Box<dyn DynEnv>),
        |snapshot| {
            MultiAgentForage::load_opened(snapshot).map(|env| Box::new(env) as Box<dyn DynEnv>)
        },
    )
}

/// The environment handle servers, the FFI and vectorized worlds hold: a
/// boxed `dyn DynEnv` (built-in or third-party) with downcast accessors for
/// the two reference envs' introspection surface.
pub struct AnyEnv {
    inner: Box<dyn DynEnv>,
}

impl AnyEnv {
    /// Creates a built-in environment with its default configuration,
    /// through the default registry.
    pub fn new(kind: EnvKind) -> Result<Self, EnvError> {
        Ok(Self {
            inner: default_registry()
                .create(kind.label(), &json!({}))
                .map_err(|error| EnvError::Config(error.message))?,
        })
    }

    pub fn from_dyn(inner: Box<dyn DynEnv>) -> Self {
        Self { inner }
    }

    pub fn into_dyn(self) -> Box<dyn DynEnv> {
        self.inner
    }

    fn dyn_env(&self) -> &dyn DynEnv {
        &*self.inner
    }

    fn dyn_env_mut(&mut self) -> &mut dyn DynEnv {
        &mut *self.inner
    }

    pub fn as_dyn(&self) -> &dyn DynEnv {
        &*self.inner
    }

    /// The built-in kind, or `None` for a third-party env.
    pub fn kind_enum(&self) -> Option<EnvKind> {
        EnvKind::parse(self.dyn_env().kind())
    }

    pub fn arena(&self) -> Option<&PhysicsArena> {
        self.dyn_env().as_any().downcast_ref::<PhysicsArena>()
    }

    pub fn forage(&self) -> Option<&MultiAgentForage> {
        self.dyn_env().as_any().downcast_ref::<MultiAgentForage>()
    }

    pub fn is_done(&self) -> bool {
        self.dyn_env().is_done()
    }

    pub fn agent_rewards(&self) -> Option<&[f32]> {
        self.dyn_env().agent_rewards()
    }

    /// The environment's physics world (reference envs only), for sensors
    /// and diagnostics. Third-party envs have no Rapier world to share.
    pub fn physics(&self) -> Option<&engine_physics::PhysicsWorld> {
        if let Some(env) = self.arena() {
            return Some(env.physics());
        }
        self.forage().map(|env| env.physics())
    }

    /// Flat entity descriptions for `world/query` and diagnostics (empty
    /// for third-party envs).
    pub fn entity_descriptions(&self) -> Vec<EntityDesc> {
        if let Some(env) = self.arena() {
            return env.entity_descriptions();
        }
        if let Some(env) = self.forage() {
            return env.entity_descriptions();
        }
        Vec::new()
    }

    /// The stored role of an entity (reference envs only).
    pub fn role_of(&self, entity: EntityId) -> Option<RoleKind> {
        if let Some(env) = self.arena() {
            return env.role_of(entity);
        }
        self.forage().and_then(|env| env.role_of(entity))
    }

    /// Live entities in the ECS world (reference envs only; 0 otherwise).
    pub fn entity_count(&self) -> usize {
        if let Some(env) = self.arena() {
            return env.entity_count();
        }
        self.forage().map_or(0, |env| env.entity_count())
    }

    /// Entity observed by sensors at an agent index (reference envs only).
    pub fn agent_entity(&self, agent_index: usize) -> Option<EntityId> {
        if let Some(env) = self.arena() {
            return env.agent_entity(agent_index);
        }
        self.forage().and_then(|env| env.agent_entity(agent_index))
    }

    /// Camera origin and yaw for an agent (reference envs only).
    pub fn camera_pose(&self, agent_index: usize) -> Option<([f32; 3], f32)> {
        if let Some(env) = self.arena() {
            return env
                .agent_entity(agent_index)
                .and_then(|_| env.camera_pose());
        }
        self.forage().and_then(|env| env.camera_pose(agent_index))
    }
}

impl Snapshotable for AnyEnv {
    fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
        self.dyn_env().snapshot()
    }

    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        self.dyn_env_mut().restore(bytes)
    }

    /// Rebuilds through the default registry, verifying the envelope
    /// checksum once (see `Registry::restore`).
    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        Ok(Self {
            inner: default_registry().restore(bytes)?,
        })
    }

    fn fork_in_memory(&self) -> Result<Self, CoreError> {
        Ok(Self {
            inner: self.dyn_env().fork_box()?,
        })
    }

    fn restore_from(&mut self, source: &Self) -> Result<(), CoreError> {
        self.dyn_env_mut().restore_from_dyn(source.dyn_env())
    }
}

impl SimEnv for AnyEnv {
    fn kind(&self) -> &'static str {
        self.dyn_env().kind()
    }
    fn observation_spec(&self) -> &ObservationSpec {
        self.dyn_env().observation_spec()
    }
    fn action_spec(&self) -> &ActionSpec {
        self.dyn_env().action_spec()
    }
    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        self.dyn_env_mut().reset(seed)
    }
    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
        self.dyn_env_mut().step(action)
    }
    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError> {
        self.dyn_env_mut().advance(action)
    }
    fn observation(&self) -> &[f32] {
        self.dyn_env().observation()
    }
    fn events(&self) -> &[engine_core::SimEvent] {
        self.dyn_env().events()
    }
    fn tick(&self) -> u64 {
        self.dyn_env().tick()
    }
    fn is_done(&self) -> bool {
        self.dyn_env().is_done()
    }
    fn agent_rewards(&self) -> Option<&[f32]> {
        self.dyn_env().agent_rewards()
    }
    fn entity_translation(&self, entity: EntityId) -> Option<[f32; 3]> {
        self.dyn_env().entity_translation(entity)
    }
    fn world_hash(&self) -> WorldHash {
        self.dyn_env().world_hash()
    }
    fn spawn_body(
        &mut self,
        desc: &engine_core::SpawnDesc,
    ) -> Result<engine_core::EntityId, EnvError> {
        self.dyn_env_mut().spawn_body(desc)
    }
    fn despawn_body(&mut self, entity: engine_core::EntityId) -> Result<(), EnvError> {
        self.dyn_env_mut().despawn_body(entity)
    }
    fn set_body(
        &mut self,
        entity: engine_core::EntityId,
        desc: &engine_core::SetDesc,
    ) -> Result<(), EnvError> {
        self.dyn_env_mut().set_body(entity, desc)
    }
    fn apply_body_impulse(
        &mut self,
        entity: engine_core::EntityId,
        desc: &engine_core::ImpulseDesc,
    ) -> Result<(), EnvError> {
        self.dyn_env_mut().apply_body_impulse(entity, desc)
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
            <AnyEnv as SimEnv>::reset(&mut env, 4).unwrap();
            let zero = vec![0.0; <AnyEnv as SimEnv>::action_spec(&env).dim];
            for _ in 0..5 {
                <AnyEnv as SimEnv>::step(&mut env, &zero).unwrap();
            }
            let sealed = <AnyEnv as Snapshotable>::snapshot(&env).unwrap();

            let before = opens();
            let fork = <AnyEnv as Snapshotable>::from_snapshot(&sealed).unwrap();
            assert_eq!(opens() - before, 1, "{}: from_snapshot", kind.label());
            assert_eq!(
                <AnyEnv as SimEnv>::world_hash(&fork),
                <AnyEnv as SimEnv>::world_hash(&env)
            );

            let before = opens();
            <AnyEnv as Snapshotable>::restore(&mut env, &sealed).unwrap();
            assert_eq!(opens() - before, 1, "{}: restore", kind.label());

            let before = opens();
            let _ = <AnyEnv as Snapshotable>::fork_in_memory(&env).unwrap();
            let mut other = AnyEnv::new(kind).unwrap();
            <AnyEnv as Snapshotable>::restore_from(&mut other, &env).unwrap();
            assert_eq!(opens() - before, 0, "{}: in-memory path", kind.label());
        }
    }

    /// P3-M2 moved the payload to version 3 (every entity carries a `Role`)
    /// and P4-M1 to version 4 (string env tag). A version 2 payload under a
    /// valid envelope must be refused by name on every restore path, and a
    /// refused in-place restore must leave the env alone.
    #[test]
    fn version_two_payloads_are_rejected_by_name() {
        for kind in EnvKind::all() {
            let mut env = AnyEnv::new(kind).unwrap();
            <AnyEnv as SimEnv>::reset(&mut env, 4).unwrap();
            let zero = vec![0.0; <AnyEnv as SimEnv>::action_spec(&env).dim];
            for _ in 0..5 {
                <AnyEnv as SimEnv>::step(&mut env, &zero).unwrap();
            }
            let sealed = <AnyEnv as Snapshotable>::snapshot(&env).unwrap();
            let mut opened = util::open(&sealed).unwrap();
            assert_eq!(opened.payload[0], util::PAYLOAD_VERSION);
            assert_eq!(util::PAYLOAD_VERSION, 4);
            opened.payload[0] = 2;
            let old = util::seal(opened.tick, opened.world_hash, opened.payload).unwrap();

            let from = <AnyEnv as Snapshotable>::from_snapshot(&old)
                .err()
                .unwrap()
                .to_string();
            assert!(
                from.contains("payload version 2"),
                "{}: from_snapshot said {from}",
                kind.label()
            );
            let hash = <AnyEnv as SimEnv>::world_hash(&env);
            let tick = <AnyEnv as SimEnv>::tick(&env);
            let restore = <AnyEnv as Snapshotable>::restore(&mut env, &old)
                .err()
                .unwrap()
                .to_string();
            assert!(
                restore.contains("payload version 2"),
                "{}: restore said {restore}",
                kind.label()
            );
            assert_eq!(
                <AnyEnv as SimEnv>::world_hash(&env),
                hash,
                "a refused restore changed the env"
            );
            assert_eq!(<AnyEnv as SimEnv>::tick(&env), tick);
            <AnyEnv as SimEnv>::step(&mut env, &zero).unwrap();
        }
    }
}
