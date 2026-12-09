//! Shared simulation core for the reference environments (P4-M1).
//!
//! `SimCore` owns the state every env carries in the same shape — ECS world,
//! physics world, fixed-step clock, RNG, done flag and config hash — plus
//! the shared snapshot payload encode/decode and the transactional restore
//! mechanics. Environment-specific scene building, observations, actions and
//! rewards stay in `arena.rs`/`forage.rs`. The world hash is unchanged by
//! this extraction (see `util::hash_state`): payload v4 carries the env tag
//! as a string while the hash layout stays at its frozen v3 bytes.

use engine_core::{
    CanonicalReader, CanonicalWriter, CoreError, DeterministicRng, DynEnv, EntityId, EnvError,
    ImpulseDesc, RngState, SetDesc, SimClock, World, WorldHash,
};
use engine_physics::{BodyDesc, BodyKind, ColliderShape, PhysicsError, PhysicsWorld};

use crate::describe::{EntityDesc, Role, RoleKind};

use crate::util;

/// Fixed simulation timestep shared by the reference environments.
pub const FIXED_DT: f32 = 1.0 / 60.0;
/// Gravity shared by the reference environments.
pub const GRAVITY: [f32; 3] = [0.0, -9.81, 0.0];

/// The parts of every reference env that snapshot, hash and restore alike.
pub struct SimCore {
    pub world: World,
    pub physics: PhysicsWorld,
    pub clock: SimClock,
    pub rng: DeterministicRng,
    pub done: bool,
    pub config_hash: WorldHash,
    /// Frozen hash-layout tag byte (see `util::hash_state`).
    hash_tag: u8,
}

/// One decoded snapshot payload before env-specific reconstruction.
pub struct DecodedSnapshot<C> {
    pub config: C,
    pub clock: SimClock,
    pub rng_state: RngState,
    pub world_bytes: Vec<u8>,
    pub physics_bytes: Vec<u8>,
    pub done: bool,
}

impl SimCore {
    pub fn new(world: World, hash_tag: u8, config_hash: WorldHash) -> Result<Self, EnvError> {
        Ok(Self {
            world,
            physics: PhysicsWorld::new(FIXED_DT, GRAVITY)
                .map_err(|error| EnvError::Physics(error.to_string()))?,
            clock: SimClock::new(FIXED_DT)?,
            rng: DeterministicRng::from_u64_seed(0),
            done: false,
            config_hash,
            hash_tag,
        })
    }

    /// Resets the shared state for a new episode in a fresh `world`.
    pub fn reset(&mut self, seed: u64, world: World) -> Result<(), EnvError> {
        self.world = world;
        self.physics = PhysicsWorld::new(FIXED_DT, GRAVITY)
            .map_err(|error| EnvError::Physics(error.to_string()))?;
        self.clock = SimClock::new(FIXED_DT)?;
        self.rng.reseed_u64(seed);
        self.done = false;
        Ok(())
    }

    /// Runtime world edit (P4-M3 PR-c): spawns a body-bearing entity with
    /// the shared `Obstacle` role. Every field is validated before any
    /// state changes; on failure the half-spawned entity is rolled back
    /// and nothing is recorded in the edit digest.
    pub fn spawn_body(&mut self, desc: &engine_core::SpawnDesc) -> Result<EntityId, EnvError> {
        let shape = spawn_shape(&desc.shape, &desc.size)?;
        let kind = spawn_kind(&desc.kind)?;
        if !desc
            .at
            .iter()
            .chain(desc.linvel.iter())
            .all(|value| value.is_finite())
        {
            return Err(EnvError::Config(
                "spawn position/velocity must be finite".to_string(),
            ));
        }
        // Budget and bounds are checked before an entity id is allocated, so
        // a refused spawn leaves the world, its allocator and the edit digest
        // exactly as they were.
        self.physics
            .check_spawn_edit(desc.at, desc.linvel)
            .map_err(edit_error)?;
        let entity = self.world.spawn();
        self.world.insert(entity, Role(RoleKind::Obstacle))?;
        let body_desc = BodyDesc::new(entity, kind, shape)
            .at(desc.at)
            .with_linvel(desc.linvel)
            .as_sensor(desc.sensor)
            .with_semantic(desc.semantic);
        if let Err(error) = self.physics.insert_body_edit(body_desc) {
            self.world.despawn(entity);
            return Err(edit_error(error));
        }
        Ok(entity)
    }

    /// Runtime world edit: removes an obstacle and its body. Unknown ids and
    /// entities the environment owns (agents, goals, resources, drop sites,
    /// scores, the floor and walls) are refused before anything changes:
    /// removing them would leave the episode unable to step.
    pub fn despawn_body(&mut self, entity: EntityId) -> Result<(), EnvError> {
        match self.world.get::<Role>(entity).map(|role| role.0) {
            None => return Err(unknown_entity(entity)),
            Some(RoleKind::Obstacle) => {}
            Some(other) => {
                return Err(EnvError::Config(format!(
                    "entity {} is the environment's `{}`; only obstacles can be despawned",
                    entity.raw(),
                    other.label()
                )));
            }
        }
        self.physics.remove_body_edit(entity).map_err(edit_error)?;
        if !self.world.despawn(entity) {
            return Err(EnvError::BadState(format!(
                "entity {} vanished during despawn",
                entity.raw()
            )));
        }
        Ok(())
    }

    /// Runtime world edit: partial pose/velocity/enabled update.
    pub fn set_body(&mut self, entity: EntityId, desc: &SetDesc) -> Result<(), EnvError> {
        if desc.is_empty() {
            return Err(EnvError::Config(
                "world/set needs at least one of translation, rotation, linvel, angvel, enabled"
                    .to_string(),
            ));
        }
        if self.world.get::<Role>(entity).is_none() {
            return Err(unknown_entity(entity));
        }
        self.physics
            .set_body_edit(
                entity,
                desc.translation,
                desc.rotation,
                desc.linvel,
                desc.angvel,
                desc.enabled,
            )
            .map_err(edit_error)
    }

    /// Runtime world edit: linear (and optional angular) impulse.
    pub fn apply_body_impulse(
        &mut self,
        entity: EntityId,
        desc: &ImpulseDesc,
    ) -> Result<(), EnvError> {
        if self.world.get::<Role>(entity).is_none() {
            return Err(unknown_entity(entity));
        }
        self.physics
            .apply_impulse_edit(entity, desc.impulse, desc.angular_impulse)
            .map_err(edit_error)
    }

    pub fn compute_hash(&self) -> WorldHash {
        util::hash_state(
            self.hash_tag,
            self.config_hash,
            self.done,
            &self.clock,
            &self.rng,
            &self.world,
            &self.physics,
        )
    }

    /// Seals this state under `tag` (the env's registry name) with the
    /// env-specific config `header`.
    pub fn seal_snapshot(
        &self,
        tag: &str,
        header: impl FnOnce(&mut CanonicalWriter),
    ) -> Result<Vec<u8>, CoreError> {
        let hash = self.compute_hash();
        let payload = util::build_payload(
            tag,
            header,
            &self.clock,
            &self.rng,
            &self.world,
            &self.physics,
            |writer| writer.write_bool(self.done),
        )?;
        util::seal(self.clock.tick(), hash, payload)
    }

    /// Decodes the shared payload shape: version, string tag, the caller's
    /// config, clock, RNG state, world and physics bytes, and the done flag.
    /// `expected_dt` names the fixed timestep the decoded config implies (the
    /// reference envs always run at [`FIXED_DT`]; a scene runs at its own).
    pub fn decode_snapshot<C>(
        payload: &[u8],
        expected_tag: &str,
        decode_config: impl FnOnce(&mut CanonicalReader) -> Result<C, CoreError>,
        expected_dt: impl FnOnce(&C) -> f32,
    ) -> Result<DecodedSnapshot<C>, CoreError> {
        let mut reader = CanonicalReader::new(payload);
        let version = reader.read_u8()?;
        if version != util::PAYLOAD_VERSION {
            return Err(CoreError::Snapshot(format!(
                "unsupported env payload version {version}"
            )));
        }
        let tag = reader.read_str()?;
        if tag != expected_tag {
            return Err(CoreError::Snapshot(format!(
                "snapshot tag {tag} is not a {expected_tag}"
            )));
        }
        let config = decode_config(&mut reader)?;
        let dt = expected_dt(&config);
        let clock = SimClock::decode(&mut reader)?;
        let rng_state = RngState::decode(&mut reader)?;
        let world_bytes = reader.read_bytes()?.to_vec();
        let physics_bytes = reader.read_bytes()?.to_vec();
        let done = reader.read_bool()?;
        reader.ensure_end()?;
        if (clock.dt_seconds() - dt).abs() > 1e-6 {
            return Err(CoreError::Snapshot(
                "snapshot clock is not the fixed timestep".to_string(),
            ));
        }
        Ok(DecodedSnapshot {
            config,
            clock,
            rng_state,
            world_bytes,
            physics_bytes,
            done,
        })
    }

    /// Installs decoded snapshot parts into this (fresh) core. The caller
    /// reconstructs env-specific entities afterwards and hash-checks.
    pub fn install_decoded<C>(&mut self, decoded: DecodedSnapshot<C>) -> Result<(), CoreError> {
        self.clock = decoded.clock;
        self.rng = DeterministicRng::from_state(decoded.rng_state)?;
        self.world.decode_from_slice(&decoded.world_bytes)?;
        self.physics
            .restore(&decoded.physics_bytes)
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        self.done = decoded.done;
        Ok(())
    }

    /// Independent in-memory copy (fresh Rapier workspaces, no events: the
    /// events vec lives in the env, not the core).
    pub fn fork_in_memory(&self) -> Result<Self, CoreError> {
        Ok(Self {
            world: self.world.clone(),
            physics: self.physics.fork_in_memory(),
            clock: self.clock,
            rng: self.rng.clone(),
            done: self.done,
            config_hash: self.config_hash,
            hash_tag: self.hash_tag,
        })
    }

    /// Installs `other` (already validated) into this core, moving its
    /// physics state into this core's existing Rapier pipeline so the solver
    /// workspaces stay warm across restores.
    pub fn adopt(&mut self, other: SimCore) {
        self.physics.adopt_state(other.physics);
        self.world = other.world;
        self.clock = other.clock;
        self.rng = other.rng;
        self.done = other.done;
        self.config_hash = other.config_hash;
        self.hash_tag = other.hash_tag;
    }

    /// Adopts another core's state in place, keeping this physics pipeline's
    /// workspaces warm via `adopt_state` where the env does a full restore.
    pub fn restore_from(&mut self, source: &SimCore) {
        self.world = source.world.clone();
        self.physics.restore_from(&source.physics);
        self.clock = source.clock;
        self.rng = source.rng.clone();
        self.done = source.done;
        self.config_hash = source.config_hash;
        self.hash_tag = source.hash_tag;
    }

    /// Compares this core's hash with the envelope's, with the env's label
    /// in the message (env-specific reconstruction must already be done,
    /// since the agents/goal re-queries feed the world encode).
    pub fn check_hash(&self, expected: WorldHash, label: &str) -> Result<(), CoreError> {
        let computed = self.compute_hash();
        if computed != expected {
            return Err(CoreError::Snapshot(format!(
                "{label} hash mismatch after restore: expected {expected}, computed {computed}"
            )));
        }
        Ok(())
    }
}

/// Maps a physics failure onto the env error type (shared by both envs).
pub fn physics_error(error: PhysicsError) -> EnvError {
    EnvError::Physics(error.to_string())
}

/// Maps a physics refusal of a world edit onto the env error type. A bad
/// value, shape, budget or entity is the caller's mistake (`Config`, the
/// protocol's `-32602`); anything else is a genuine physics failure.
pub fn edit_error(error: PhysicsError) -> EnvError {
    match &error {
        PhysicsError::InvalidData(_)
        | PhysicsError::InvalidShape
        | PhysicsError::UnknownEntity(_)
        | PhysicsError::DuplicateBody(_) => EnvError::Config(error.to_string()),
        _ => EnvError::Physics(error.to_string()),
    }
}

fn unknown_entity(entity: EntityId) -> EnvError {
    EnvError::Config(format!(
        "entity {} is not a known world entity",
        entity.raw()
    ))
}

/// Maps a protocol spawn shape/size pair onto a collider shape,
/// validating the per-shape sizes (finite, positive, bounded) first.
fn spawn_shape(shape: &str, size: &[f32]) -> Result<ColliderShape, EnvError> {
    let bad = |message: &str| EnvError::Config(message.to_string());
    let arity = match shape {
        "ball" => 1,
        "cuboid" => 3,
        "capsule" | "cylinder" => 2,
        other => return Err(bad(&format!("unknown spawn shape `{other}`"))),
    };
    if size.len() != arity {
        return Err(bad("spawn size has the wrong length for the shape"));
    }
    if !size
        .iter()
        .all(|value| value.is_finite() && *value > 0.0 && *value <= 1.0e6)
    {
        return Err(bad("spawn size values must be finite and in (0, 1e6]"));
    }
    let shape = match shape {
        "ball" => ColliderShape::ball(size[0]),
        "cuboid" => ColliderShape::cuboid(size[0], size[1], size[2]),
        "capsule" => ColliderShape::capsule_y(size[0], size[1]),
        _ => ColliderShape::cylinder(size[0], size[1]),
    };
    Ok(shape)
}

fn spawn_kind(kind: &str) -> Result<BodyKind, EnvError> {
    match kind {
        "fixed" => Ok(BodyKind::Fixed),
        "dynamic" => Ok(BodyKind::Dynamic),
        "kinematic_position" => Ok(BodyKind::KinematicPosition),
        "kinematic_velocity" => Ok(BodyKind::KinematicVelocity),
        other => Err(EnvError::Config(format!("unknown spawn kind `{other}`"))),
    }
}

/// Builds the shared room: a floor slab and four walls around a square of
/// half-extent `half`. Entity allocation order (floor, then walls in spec
/// order) is part of the deterministic scene and must not change.
pub fn build_room(
    world: &mut World,
    physics: &mut PhysicsWorld,
    half: f32,
    wall_height: f32,
    thickness: f32,
) -> Result<(), EnvError> {
    let floor = world.spawn();
    world.insert(floor, Role(RoleKind::Floor))?;
    physics
        .insert_body(
            BodyDesc::new(
                floor,
                BodyKind::Fixed,
                ColliderShape::cuboid(half, 0.1, half),
            )
            .at([0.0, -0.1, 0.0])
            .with_friction(0.9)
            .with_semantic(1),
        )
        .map_err(physics_error)?;
    let wall_specs = [
        (
            [0.0, wall_height * 0.5, half + thickness],
            [half + thickness, wall_height * 0.5, thickness],
        ),
        (
            [0.0, wall_height * 0.5, -(half + thickness)],
            [half + thickness, wall_height * 0.5, thickness],
        ),
        (
            [half + thickness, wall_height * 0.5, 0.0],
            [thickness, wall_height * 0.5, half + thickness],
        ),
        (
            [-(half + thickness), wall_height * 0.5, 0.0],
            [thickness, wall_height * 0.5, half + thickness],
        ),
    ];
    for (position, half_extents) in wall_specs {
        let wall = world.spawn();
        world.insert(wall, Role(RoleKind::Wall))?;
        physics
            .insert_body(
                BodyDesc::new(
                    wall,
                    BodyKind::Fixed,
                    ColliderShape::cuboid(half_extents[0], half_extents[1], half_extents[2]),
                )
                .at(position)
                .with_friction(0.7)
                .with_semantic(1),
            )
            .map_err(physics_error)?;
    }
    Ok(())
}

/// Spawns the shared upright agent capsule (yaw-only rotation lock, the
/// damping/friction both reference envs tune identically).
#[allow(clippy::too_many_arguments)]
pub fn spawn_agent_capsule(
    physics: &mut PhysicsWorld,
    agent: engine_core::EntityId,
    half_height: f32,
    radius: f32,
    semantic: u16,
    at: [f32; 3],
) -> Result<(), EnvError> {
    let mut desc = BodyDesc::new(
        agent,
        BodyKind::Dynamic,
        ColliderShape::capsule_y(half_height, radius),
    )
    .at(at)
    .with_damping(0.5, 2.0)
    .with_friction(0.6)
    .with_semantic(semantic);
    desc.lock_rotation_xz = true;
    physics.insert_body(desc).map_err(physics_error)?;
    Ok(())
}

/// Shared `entity_descriptions` skeleton: walks entities in id order, reads
/// each role/body/semantic, then lets the env's `per_role` closure supply
/// flags and the pose triple (`None` skips the entity).
pub fn collect_descriptions<F>(
    world: &World,
    physics: &PhysicsWorld,
    mut per_role: F,
) -> Vec<EntityDesc>
where
    F: FnMut(
        engine_core::EntityId,
        RoleKind,
        &mut Vec<(&'static str, f32)>,
        Option<engine_physics::BodyState>,
    ) -> Option<(Option<[f32; 3]>, Option<[f32; 4]>, Option<[f32; 3]>)>,
{
    let mut out = Vec::with_capacity(world.len());
    for entity in world.entities() {
        let Some(role) = world.get::<Role>(entity).map(|role| role.0) else {
            continue;
        };
        let state = physics.body_state(entity);
        let semantic = physics.body_info(entity).map_or(0, |info| info.semantic);
        let mut flags = Vec::new();
        let Some((position, rotation, linvel)) = per_role(entity, role, &mut flags, state) else {
            continue;
        };
        out.push(EntityDesc {
            entity,
            role: role.label(),
            body: state.is_some(),
            position,
            rotation,
            linvel,
            semantic,
            flags,
        });
    }
    out
}

/// The `SimEnv` methods both reference envs implement identically (getters
/// over the shared fields, plus `step` = `advance` + hash). Invoke inside an
/// env's `SimEnv` impl.
#[macro_export]
macro_rules! shared_simenv_getters {
    () => {
        fn observation_spec(&self) -> &ObservationSpec {
            &self.obs_spec
        }
        fn action_spec(&self) -> &ActionSpec {
            &self.action_spec
        }
        fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
            let outcome = self.advance(action)?;
            Ok(outcome.with_hash(self.compute_hash()))
        }
        fn observation(&self) -> &[f32] {
            &self.obs
        }
        fn events(&self) -> &[SimEvent] {
            &self.events
        }
        fn tick(&self) -> u64 {
            self.core.clock.tick()
        }
        fn is_done(&self) -> bool {
            self.core.done
        }
        fn world_hash(&self) -> WorldHash {
            self.compute_hash()
        }
        fn spawn_body(
            &mut self,
            desc: &engine_core::SpawnDesc,
        ) -> Result<engine_core::EntityId, EnvError> {
            self.core.spawn_body(desc)
        }
        fn despawn_body(&mut self, entity: engine_core::EntityId) -> Result<(), EnvError> {
            self.core.despawn_body(entity)
        }
        fn set_body(
            &mut self,
            entity: engine_core::EntityId,
            desc: &engine_core::SetDesc,
        ) -> Result<(), EnvError> {
            self.core.set_body(entity, desc)
        }
        fn apply_body_impulse(
            &mut self,
            entity: engine_core::EntityId,
            desc: &engine_core::ImpulseDesc,
        ) -> Result<(), EnvError> {
            self.core.apply_body_impulse(entity, desc)
        }
    };
}

/// One config field write/read dispatch for `config_codec!`.
macro_rules! config_write {
    ($writer:expr, $value:expr, f32) => {
        $writer.write_f32($value)
    };
    ($writer:expr, $value:expr, u64) => {
        $writer.write_u64($value)
    };
    ($writer:expr, $value:expr, u32) => {
        $writer.write_u32($value)
    };
    ($writer:expr, $value:expr, usize) => {
        $writer.write_u64($value as u64)
    };
}
pub(crate) use config_write;

/// One config field read dispatch for `config_codec!`.
macro_rules! config_read {
    ($reader:expr, f32) => {
        $reader.read_f32()?
    };
    ($reader:expr, u64) => {
        $reader.read_u64()?
    };
    ($reader:expr, u32) => {
        $reader.read_u32()?
    };
    ($reader:expr, usize) => {
        $reader.read_u64()? as usize
    };
}
pub(crate) use config_read;

/// Generates a config's binary `encode`/`decode` pair from its field list
/// `(name, kind)` in encode order. The byte layout is snapshot format: it
/// feeds `config_hash`, so field order/kind changes change every hash.
macro_rules! config_codec {
    ($cfg:ty, $(($field:ident, $kind:tt)),+ $(,)?) => {
        impl $cfg {
            fn encode(&self, writer: &mut CanonicalWriter) {
                $(crate::core::config_write!(writer, self.$field, $kind);)+
            }
            fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
                let config = Self {
                    $($field: crate::core::config_read!(reader, $kind)),+
                };
                config
                    .validate()
                    .map_err(|error| CoreError::InvalidData(error.to_string()))?;
                Ok(config)
            }
        }
    };
}
pub(crate) use config_codec;

/// Hash of a config's binary encoding (the `config_hash` both envs store).
pub fn config_hash_of(encode: impl FnOnce(&mut CanonicalWriter)) -> WorldHash {
    let mut writer = CanonicalWriter::new();
    encode(&mut writer);
    WorldHash::of_bytes(writer.as_bytes())
}

/// Camera origin/yaw from an agent body state (shared by both envs).
pub fn camera_pose(state: &engine_physics::BodyState, agent_half_height: f32) -> ([f32; 3], f32) {
    (
        [
            state.translation[0],
            state.translation[1] + agent_half_height * 0.5,
            state.translation[2],
        ],
        crate::util::yaw_from_rotation(state.rotation),
    )
}

/// A fresh world with the shared `Role` component registered first, then
/// the env's own components.
pub fn fresh_world_with(register: impl FnOnce(&mut World)) -> World {
    let mut world = World::new();
    world.register::<Role>();
    register(&mut world);
    world
}

/// Shared `engine/info` entry for a reference env (registry `describe`).
pub fn describe_env_entry(name: &str, kind: crate::EnvKind, env: &dyn DynEnv) -> serde_json::Value {
    serde_json::json!({
        "env_type": name,
        "observation_spec": env.observation_spec(),
        "action_spec": env.action_spec(),
        "semantic_labels": crate::describe::semantic_labels_json(kind),
    })
}

/// Shared registry `create`: parse the JSON config, build the env, box it.
pub fn create_boxed<C, T>(
    config: &serde_json::Value,
    parse: fn(&serde_json::Value) -> Result<C, crate::config::ConfigError>,
    build: fn(C) -> Result<T, EnvError>,
    name: &str,
) -> Result<Box<dyn DynEnv>, crate::config::ConfigError>
where
    C: serde::Serialize + Copy,
    T: engine_core::SimEnv + Sync + 'static,
{
    let parsed = parse(config)?;
    let env = build(parsed).map_err(|error| crate::config::ConfigError {
        message: error.to_string(),
        data: serde_json::json!({"expected": format!("valid {name} config"), "got": parsed}),
    })?;
    Ok(Box::new(env))
}
