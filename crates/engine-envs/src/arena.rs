//! `physics_arena_3d`: a walled 3D arena with lidar, a goal and obstacles.
//!
//! The agent is an upright capsule with X/Z rotations locked so actions are a
//! clean 3-DOF control problem (forward force, strafe force, yaw torque).
//! Observations are a 16-ray fan, ego kinematics and the goal vector.

use engine_core::binio::CanonicalSink;
use engine_core::{
    ActionSpec, AdvanceOutcome, CanonicalReader, CanonicalWriter, Component, CoreError, EntityId,
    EnvError, FieldSpec, ObservationSpec, SimEnv, SimEvent, Snapshotable, StepOutcome, World,
    WorldHash,
};
use engine_physics::{BodyDesc, BodyKind, ColliderShape, ContactKind, PhysicsWorld};
use engine_snapshot::envelope::WorldSnapshot;
use serde_json::Value;

use crate::core::SimCore;
use crate::describe::{EntityDesc, Role, RoleKind};
use crate::util::{
    self, forward_from_yaw, horizontal_distance, right_from_yaw, yaw_from_rotation, ARENA_TAG,
};

/// Fixed simulation timestep for every environment.
pub use crate::core::FIXED_DT;
const MAX_FORWARD_FORCE: f32 = 12.0;
const MAX_STRAFE_FORCE: f32 = 10.0;
const MAX_YAW_TORQUE: f32 = 3.0;

/// Scene and episode configuration.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ArenaConfig {
    pub arena_half_extent: f32,
    pub wall_height: f32,
    pub wall_thickness: f32,
    pub num_static_obstacles: usize,
    pub num_dynamic_obstacles: usize,
    pub max_episode_ticks: u64,
    pub lidar_rays: usize,
    pub lidar_max_distance: f32,
    pub agent_radius: f32,
    pub agent_half_height: f32,
    pub goal_radius: f32,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            arena_half_extent: 9.0,
            wall_height: 1.2,
            wall_thickness: 0.4,
            num_static_obstacles: 8,
            num_dynamic_obstacles: 4,
            max_episode_ticks: 900,
            lidar_rays: 16,
            lidar_max_distance: 20.0,
            agent_radius: 0.35,
            agent_half_height: 0.5,
            goal_radius: 1.2,
        }
    }
}

impl ArenaConfig {
    pub(crate) fn validate(&self) -> Result<(), EnvError> {
        let positive = |value: f32| value.is_normal() && value > 0.0 && value <= 1e4;
        if !self.arena_half_extent.is_finite() || !(4.0..=1e4).contains(&self.arena_half_extent) {
            return Err(EnvError::Config(
                "arena_half_extent must be in [4, 10000]".to_string(),
            ));
        }
        if !positive(self.wall_height) || !positive(self.wall_thickness) {
            return Err(EnvError::Config(
                "wall_height and wall_thickness must be normal and in (0, 10000]".to_string(),
            ));
        }
        if self.num_static_obstacles > 4_000 || self.num_dynamic_obstacles > 64 {
            return Err(EnvError::Config(
                "too many obstacles for a bounded scene".to_string(),
            ));
        }
        if self.max_episode_ticks == 0 {
            return Err(EnvError::Config(
                "max_episode_ticks must be >= 1".to_string(),
            ));
        }
        if self.lidar_rays < 4 || self.lidar_rays > 128 || !self.lidar_rays.is_multiple_of(2) {
            return Err(EnvError::Config(
                "lidar_rays must be even and in [4, 128]".to_string(),
            ));
        }
        if !positive(self.lidar_max_distance) {
            return Err(EnvError::Config(
                "lidar_max_distance must be normal and in (0, 10000]".to_string(),
            ));
        }
        if !positive(self.agent_radius) || !positive(self.agent_half_height) {
            return Err(EnvError::Config(
                "agent dimensions must be normal and in (0, 10000]".to_string(),
            ));
        }
        if !positive(self.goal_radius) {
            return Err(EnvError::Config(
                "goal_radius must be normal and in (0, 10000]".to_string(),
            ));
        }
        if self.arena_half_extent <= self.wall_thickness + self.agent_radius {
            return Err(EnvError::Config(
                "arena is smaller than the agent".to_string(),
            ));
        }
        Ok(())
    }
}

crate::core::config_codec! {
    ArenaConfig,
    (arena_half_extent, f32),
    (wall_height, f32),
    (wall_thickness, f32),
    (num_static_obstacles, usize),
    (num_dynamic_obstacles, usize),
    (max_episode_ticks, u64),
    (lidar_rays, usize),
    (lidar_max_distance, f32),
    (agent_radius, f32),
    (agent_half_height, f32),
    (goal_radius, f32),
}

/// Marks the single controllable agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Agent {
    pub index: u8,
}

impl Component for Agent {
    const NAME: &'static str = "arena::Agent";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_u8(self.index);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            index: reader.read_u8()?,
        })
    }
}

/// Goal marker (no physics body, membership only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal {
    pub position: [f32; 3],
    pub radius: f32,
}

impl Component for Goal {
    const NAME: &'static str = "arena::Goal";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        for value in self.position {
            writer.write_f32(value);
        }
        writer.write_f32(self.radius);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            position: [reader.read_f32()?, reader.read_f32()?, reader.read_f32()?],
            radius: reader.read_f32()?,
        })
    }
}

/// Obstacle data; the floor and the walls carry only a [`Role`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Obstacle {
    pub dynamic: bool,
}

impl Component for Obstacle {
    const NAME: &'static str = "arena::Obstacle";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_bool(self.dynamic);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            dynamic: reader.read_bool()?,
        })
    }
}

/// Distance to the goal at the end of the previous tick, used for shaping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceState {
    pub previous: f32,
}

impl Component for DistanceState {
    const NAME: &'static str = "arena::DistanceState";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_f32(self.previous);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            previous: reader.read_f32()?,
        })
    }
}

/// Registry pieces for this env: its `engine/info` entry and creation from a
/// JSON config value (see `crate::Registry`).
pub fn describe_env() -> Result<Value, EnvError> {
    let env = PhysicsArena::new(ArenaConfig::default())?;
    Ok(crate::core::describe_env_entry(
        "physics_arena_3d",
        crate::EnvKind::PhysicsArena3d,
        &env,
    ))
}

/// Creates an unreset env from a JSON config value.
pub fn create_env(
    config: &Value,
) -> Result<Box<dyn engine_core::DynEnv>, crate::config::ConfigError> {
    crate::core::create_boxed(
        config,
        crate::config::parse_arena_config,
        PhysicsArena::new,
        "physics_arena_3d",
    )
}

pub struct PhysicsArena {
    config: ArenaConfig,
    core: SimCore,
    obs_spec: ObservationSpec,
    action_spec: ActionSpec,
    obs: Vec<f32>,
    action_buf: Vec<f32>,
    events: Vec<SimEvent>,
    agent: Option<EntityId>,
    goal: Option<EntityId>,
    lidar_dirs: Vec<[f32; 3]>,
    lidar_dist: Vec<f32>,
}

impl PhysicsArena {
    pub fn new(config: ArenaConfig) -> Result<Self, EnvError> {
        config.validate()?;
        let mut env = Self {
            config,
            core: SimCore::new(Self::fresh_world(), ARENA_TAG, WorldHash::of_bytes(&[]))?,
            obs_spec: ObservationSpec::default(),
            action_spec: ActionSpec::symmetric(3, 1.0),
            obs: Vec::new(),
            action_buf: vec![0.0; 3],
            events: Vec::new(),
            agent: None,
            goal: None,
            lidar_dirs: Vec::new(),
            lidar_dist: Vec::new(),
        };
        env.apply_config(config)?;
        env.lidar_dirs = vec![[0.0; 3]; config.lidar_rays];
        env.lidar_dist = vec![0.0; config.lidar_rays];
        Ok(env)
    }

    pub fn config(&self) -> &ArenaConfig {
        &self.config
    }

    pub fn is_done(&self) -> bool {
        self.core.done
    }

    /// The physics world, for sensors and diagnostics.
    pub fn physics(&self) -> &PhysicsWorld {
        &self.core.physics
    }

    /// Flat snapshot of every live entity, ordered by entity id.
    /// Flat snapshot of every live entity, ordered by entity id.
    pub fn entity_descriptions(&self) -> Vec<EntityDesc> {
        crate::core::collect_descriptions(
            &self.core.world,
            &self.core.physics,
            |entity, role, flags, state| {
                let body_pose = (
                    state.map(|value| value.translation),
                    state.map(|value| value.rotation),
                    state.map(|value| value.linvel),
                );
                match role {
                    RoleKind::Agent => {
                        if let Some(agent) = self.core.world.get::<Agent>(entity) {
                            flags.push(("index", agent.index as f32));
                        }
                        Some(body_pose)
                    }
                    RoleKind::Goal => {
                        let goal = self.core.world.get::<Goal>(entity)?;
                        flags.push(("radius", goal.radius));
                        Some((Some(goal.position), None, None))
                    }
                    RoleKind::Obstacle => {
                        if let Some(obstacle) = self.core.world.get::<Obstacle>(entity) {
                            flags.push(("dynamic", if obstacle.dynamic { 1.0 } else { 0.0 }));
                        }
                        Some(body_pose)
                    }
                    RoleKind::Floor | RoleKind::Wall => Some(body_pose),
                    RoleKind::Resource | RoleKind::DropSite | RoleKind::TeamScore => None,
                }
            },
        )
    }

    /// The stored role of an entity.
    pub fn role_of(&self, entity: EntityId) -> Option<RoleKind> {
        self.core.world.get::<Role>(entity).map(|role| role.0)
    }

    /// Live entities in the ECS world: every physics body plus the goal.
    pub fn entity_count(&self) -> usize {
        self.core.world.len()
    }

    /// Entity observed by sensors; the arena has only agent index zero.
    pub fn agent_entity(&self, agent_index: usize) -> Option<EntityId> {
        if agent_index == 0 {
            self.agent
        } else {
            None
        }
    }

    /// Camera origin and yaw for the agent, if the environment is reset.
    pub fn camera_pose(&self) -> Option<([f32; 3], f32)> {
        let agent = self.agent?;
        let state = self.core.physics.body_state(agent)?;
        Some(crate::core::camera_pose(
            &state,
            self.config.agent_half_height,
        ))
    }

    fn fresh_world() -> World {
        crate::core::fresh_world_with(|world| {
            world.register::<Agent>();
            world.register::<Goal>();
            world.register::<Obstacle>();
            world.register::<DistanceState>();
        })
    }

    fn apply_config(&mut self, config: ArenaConfig) -> Result<(), EnvError> {
        config.validate()?;
        self.config = config;
        self.core.config_hash = crate::core::config_hash_of(|writer| config.encode(writer));
        self.obs_spec = Self::observation_spec_for(&config)?;
        self.action_spec = Self::action_spec_for()?;
        self.obs = vec![0.0; self.obs_spec.dim];
        self.obs_spec
            .validate(&self.obs)
            .map_err(|error| EnvError::Config(error.to_string()))?;
        self.lidar_dirs = vec![[0.0; 3]; config.lidar_rays];
        self.lidar_dist = vec![0.0; config.lidar_rays];
        self.action_buf = vec![0.0; 3];
        Ok(())
    }

    /// Same layout as ever: lidar, ego, target. Only the descriptions are new.
    fn observation_spec_for(config: &ArenaConfig) -> Result<ObservationSpec, EnvError> {
        ObservationSpec::from_fields(vec![
            FieldSpec::new("lidar", config.lidar_rays)
                .bounded(0.0, 1.0)
                .unit("frac"),
            FieldSpec::new("ego", 9).unit("mixed").labeled(&[
                "x_frac",
                "y_m",
                "z_frac",
                "vx_mps",
                "vy_mps",
                "vz_mps",
                "sin_yaw",
                "cos_yaw",
                "yaw_rate_rps",
            ]),
            FieldSpec::new("target", 4)
                .unit("frac")
                .labeled(&["dx", "dy", "dz", "dist"]),
        ])
    }

    fn action_spec_for() -> Result<ActionSpec, EnvError> {
        ActionSpec::symmetric(3, 1.0).labeled(
            vec!["forward".into(), "strafe".into(), "yaw".into()],
            vec![
                format!("frac of {MAX_FORWARD_FORCE} N"),
                format!("frac of {MAX_STRAFE_FORCE} N"),
                format!("frac of {MAX_YAW_TORQUE} N*m"),
            ],
        )
    }

    fn compute_hash(&self) -> WorldHash {
        self.core.compute_hash()
    }

    fn require_agent_entity(&self) -> Result<EntityId, EnvError> {
        self.agent
            .ok_or_else(|| EnvError::BadState("arena has not been reset".to_string()))
    }

    fn goal_entity(&self) -> Result<EntityId, EnvError> {
        self.goal
            .ok_or_else(|| EnvError::BadState("arena has not been reset".to_string()))
    }

    /// Builds the whole scene deterministically from the current RNG state.
    fn build_scene(&mut self) -> Result<(), EnvError> {
        let half = self.config.arena_half_extent;
        {
            let core = &mut self.core;
            crate::core::build_room(
                &mut core.world,
                &mut core.physics,
                half,
                self.config.wall_height,
                self.config.wall_thickness,
            )?;
        }

        // Agent.
        let agent = self.core.world.spawn();
        self.core.world.insert(agent, Role(RoleKind::Agent))?;
        self.core.world.insert(agent, Agent { index: 0 })?;
        let agent_height = self.config.agent_half_height + self.config.agent_radius + 0.05;
        crate::core::spawn_agent_capsule(
            &mut self.core.physics,
            agent,
            self.config.agent_half_height,
            self.config.agent_radius,
            4,
            [0.0, agent_height, 0.0],
        )?;
        self.agent = Some(agent);

        // Goal, sampled away from the spawn point.
        let mut goal_position = [0.0f32, 0.0, 0.0];
        let mut found_goal = false;
        for _ in 0..64 {
            let x = self.core.rng.range_f32(-half + 2.0, half - 2.0);
            let z = self.core.rng.range_f32(-half + 2.0, half - 2.0);
            if (x * x + z * z).sqrt() >= 4.0 {
                goal_position = [x, 0.0, z];
                found_goal = true;
                break;
            }
        }
        if !found_goal {
            goal_position = [half * 0.5, 0.0, 0.0];
        }
        let goal = self.core.world.spawn();
        self.core.world.insert(goal, Role(RoleKind::Goal))?;
        self.core.world.insert(
            goal,
            Goal {
                position: goal_position,
                radius: self.config.goal_radius,
            },
        )?;
        self.goal = Some(goal);

        let mut occupied: Vec<[f32; 2]> = vec![[0.0, 0.0], [goal_position[0], goal_position[2]]];

        // Static obstacles.
        for index in 0..self.config.num_static_obstacles {
            let (position, found) = self.sample_obstacle(&occupied, half);
            let placement = if found {
                position
            } else {
                let angle = index as f32 * 2.399_963_2;
                let radius = half - 1.5;
                [libm::cosf(angle) * radius, libm::sinf(angle) * radius]
            };
            occupied.push(placement);
            let hx = self.core.rng.range_f32(0.4, 1.0);
            let hy = self.core.rng.range_f32(0.4, 1.2);
            let hz = self.core.rng.range_f32(0.4, 1.0);
            let obstacle = self.core.world.spawn();
            self.core.world.insert(obstacle, Role(RoleKind::Obstacle))?;
            self.core
                .world
                .insert(obstacle, Obstacle { dynamic: false })?;
            self.core
                .physics
                .insert_body(
                    BodyDesc::new(obstacle, BodyKind::Fixed, ColliderShape::cuboid(hx, hy, hz))
                        .at([placement[0], hy, placement[1]])
                        .with_friction(0.7)
                        .with_semantic(2),
                )
                .map_err(crate::core::physics_error)?;
        }

        // Dynamic obstacles.
        for index in 0..self.config.num_dynamic_obstacles {
            let (position, found) = self.sample_obstacle(&occupied, half);
            let placement = if found {
                position
            } else {
                let angle = index as f32 * 1.7 + 0.4;
                let radius = half * 0.6;
                [libm::cosf(angle) * radius, libm::sinf(angle) * radius]
            };
            occupied.push(placement);
            let radius = self.core.rng.range_f32(0.3, 0.6);
            let height = self.core.rng.range_f32(0.8, 2.5);
            let obstacle = self.core.world.spawn();
            self.core.world.insert(obstacle, Role(RoleKind::Obstacle))?;
            self.core
                .world
                .insert(obstacle, Obstacle { dynamic: true })?;
            self.core
                .physics
                .insert_body(
                    BodyDesc::new(obstacle, BodyKind::Dynamic, ColliderShape::ball(radius))
                        .at([placement[0], height, placement[1]])
                        .with_damping(0.2, 0.5)
                        .with_friction(0.5)
                        .with_semantic(3),
                )
                .map_err(crate::core::physics_error)?;
        }

        let agent_position = self
            .core
            .physics
            .translation(agent)
            .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
        self.core.world.insert(
            agent,
            DistanceState {
                previous: horizontal_distance(agent_position, goal_position),
            },
        )?;
        Ok(())
    }

    fn sample_obstacle(&mut self, occupied: &[[f32; 2]], half: f32) -> ([f32; 2], bool) {
        for _ in 0..64 {
            let candidate = [
                self.core.rng.range_f32(-half + 1.0, half - 1.0),
                self.core.rng.range_f32(-half + 1.0, half - 1.0),
            ];
            let clear = occupied.iter().all(|other| {
                let dx = candidate[0] - other[0];
                let dz = candidate[1] - other[1];
                dx * dx + dz * dz > 9.0
            });
            if clear {
                return (candidate, true);
            }
        }
        ([0.0, 0.0], false)
    }

    fn write_observation(&mut self) -> Result<(), EnvError> {
        let agent = self.require_agent_entity()?;
        let goal_entity = self.goal_entity()?;
        let state = self
            .core
            .physics
            .body_state(agent)
            .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
        let goal = *self
            .core
            .world
            .get::<Goal>(goal_entity)
            .ok_or_else(|| EnvError::BadState("goal component missing".to_string()))?;
        let half = self.config.arena_half_extent;
        let max_distance = self.config.lidar_max_distance;
        let yaw = yaw_from_rotation(state.rotation);

        let per_ring = self.config.lidar_rays / 2;
        self.lidar_dirs.clear();
        for index in 0..self.config.lidar_rays {
            let ring = index / per_ring;
            let slot = index % per_ring;
            let angle = yaw + slot as f32 * (std::f32::consts::TAU / per_ring as f32);
            let elevation = ring as f32 * 0.35;
            let (sin_elevation, cos_elevation) = (libm::sinf(elevation), libm::cosf(elevation));
            self.lidar_dirs.push([
                libm::sinf(angle) * cos_elevation,
                sin_elevation,
                libm::cosf(angle) * cos_elevation,
            ]);
        }
        let origin = [
            state.translation[0],
            state.translation[1] + 0.25,
            state.translation[2],
        ];
        self.core
            .physics
            .lidar_distances(
                origin,
                &self.lidar_dirs,
                max_distance,
                &mut self.lidar_dist,
                Some(agent),
            )
            .map_err(crate::core::physics_error)?;

        let mut cursor = 0;
        for distance in &self.lidar_dist {
            self.obs[cursor] = (distance / max_distance).clamp(0.0, 1.0);
            cursor += 1;
        }
        let ego = [
            state.translation[0] / half,
            state.translation[1],
            state.translation[2] / half,
            state.linvel[0],
            state.linvel[1],
            state.linvel[2],
            libm::sinf(yaw),
            libm::cosf(yaw),
            state.angvel[1],
        ];
        self.obs[cursor..cursor + 9].copy_from_slice(&ego);
        cursor += 9;
        let dx = goal.position[0] - state.translation[0];
        let dy = goal.position[1] - state.translation[1];
        let dz = goal.position[2] - state.translation[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        self.obs[cursor..cursor + 4].copy_from_slice(&[
            dx / half,
            dy / half,
            dz / half,
            distance / half,
        ]);
        self.obs_spec
            .validate(&self.obs)
            .map_err(|error| EnvError::BadState(error.to_string()))?;
        Ok(())
    }

    fn load_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        Self::load_opened(&util::open(bytes)?)
    }

    /// Builds an environment from an envelope whose checksum was already
    /// verified, so callers that peeked at the tag do not verify it twice.
    pub(crate) fn load_opened(snapshot: &WorldSnapshot) -> Result<Self, CoreError> {
        let decoded = SimCore::decode_snapshot(
            &snapshot.payload,
            "physics_arena_3d",
            ArenaConfig::decode,
            |_| crate::core::FIXED_DT,
        )?;
        let config = decoded.config;
        let mut env = Self::new(config).map_err(|error| CoreError::Snapshot(error.to_string()))?;
        env.core.install_decoded(decoded)?;
        env.events.clear();
        env.agent = env
            .core
            .world
            .query::<Agent>()
            .next()
            .map(|(entity, _)| entity);
        env.goal = env
            .core
            .world
            .query::<Goal>()
            .next()
            .map(|(entity, _)| entity);
        env.core.check_hash(snapshot.world_hash, "arena")?;
        env.write_observation()
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        Ok(env)
    }
}

impl Snapshotable for PhysicsArena {
    fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
        self.core
            .seal_snapshot("physics_arena_3d", |writer| self.config.encode(writer))
    }

    /// Transactional: the snapshot is decoded, validated and hash-checked into
    /// a detached environment first, and only a fully valid one is installed.
    /// The installed physics state moves into this environment's existing
    /// Rapier world, so its solver workspaces stay warm across restores.
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let fresh = Self::load_snapshot(bytes)?;
        let Self {
            config,
            core,
            obs_spec,
            action_spec,
            obs,
            action_buf,
            events,
            agent,
            goal,
            lidar_dirs,
            lidar_dist,
        } = fresh;
        self.core.adopt(core);
        self.config = config;
        self.obs_spec = obs_spec;
        self.action_spec = action_spec;
        self.obs = obs;
        self.action_buf = action_buf;
        self.events = events;
        self.agent = agent;
        self.goal = goal;
        self.lidar_dirs = lidar_dirs;
        self.lidar_dist = lidar_dist;
        Ok(())
    }

    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        Self::load_snapshot(bytes)
    }

    fn fork_in_memory(&self) -> Result<Self, CoreError> {
        Ok(Self {
            config: self.config,
            core: self.core.fork_in_memory()?,
            obs_spec: self.obs_spec.clone(),
            action_spec: self.action_spec.clone(),
            obs: self.obs.clone(),
            action_buf: vec![0.0; self.action_buf.len()],
            events: Vec::new(),
            agent: self.agent,
            goal: self.goal,
            lidar_dirs: self.lidar_dirs.clone(),
            lidar_dist: self.lidar_dist.clone(),
        })
    }

    fn restore_from(&mut self, source: &Self) -> Result<(), CoreError> {
        let Self {
            config,
            core,
            obs_spec,
            action_spec,
            obs,
            action_buf,
            events: _,
            agent,
            goal,
            lidar_dirs,
            lidar_dist,
        } = source;
        self.config = *config;
        self.core.restore_from(core);
        self.obs_spec.clone_from(obs_spec);
        self.action_spec.clone_from(action_spec);
        self.obs.clone_from(obs);
        self.action_buf.clear();
        self.action_buf.resize(action_buf.len(), 0.0);
        self.events.clear();
        self.agent = *agent;
        self.goal = *goal;
        self.lidar_dirs.clone_from(lidar_dirs);
        self.lidar_dist.clone_from(lidar_dist);
        Ok(())
    }
}

impl SimEnv for PhysicsArena {
    crate::shared_simenv_getters!();
    fn kind(&self) -> &'static str {
        "physics_arena_3d"
    }

    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        self.core.reset(seed, Self::fresh_world())?;
        self.events.clear();
        self.agent = None;
        self.goal = None;
        self.build_scene()?;
        self.write_observation()?;
        let world_hash = self.compute_hash();
        Ok(StepOutcome {
            tick: 0,
            reward: 0.0,
            terminated: false,
            truncated: false,
            world_hash,
        })
    }

    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError> {
        if self.core.done {
            return Err(EnvError::BadState(
                "arena episode has finished; reset before stepping".to_string(),
            ));
        }
        let agent = self.require_agent_entity()?;
        let goal_entity = self.goal_entity()?;
        self.action_spec
            .sanitize_into(action, &mut self.action_buf)?;
        self.events.clear();

        let state = self
            .core
            .physics
            .body_state(agent)
            .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
        let yaw = yaw_from_rotation(state.rotation);
        let forward = forward_from_yaw(yaw);
        let right = right_from_yaw(yaw);
        let force = [
            forward[0] * self.action_buf[0] * MAX_FORWARD_FORCE
                + right[0] * self.action_buf[1] * MAX_STRAFE_FORCE,
            0.0,
            forward[2] * self.action_buf[0] * MAX_FORWARD_FORCE
                + right[2] * self.action_buf[1] * MAX_STRAFE_FORCE,
        ];
        self.core
            .physics
            .add_force(agent, force)
            .map_err(crate::core::physics_error)?;
        self.core
            .physics
            .add_torque(agent, [0.0, self.action_buf[2] * MAX_YAW_TORQUE, 0.0])
            .map_err(crate::core::physics_error)?;

        self.core.clock.advance();
        self.core
            .physics
            .step()
            .map_err(crate::core::physics_error)?;

        let mut collided = false;
        for event in self.core.physics.contact_events() {
            if event.sensor {
                // Sensor contacts are reported for every pair in canonical
                // (a, b) order, not only pairs involving the agent.
                self.events.push(match event.kind {
                    ContactKind::Started => SimEvent::SensorEnter {
                        entity: event.a,
                        other: event.b,
                    },
                    ContactKind::Stopped => SimEvent::SensorExit {
                        entity: event.a,
                        other: event.b,
                    },
                });
                continue;
            }
            let other = if event.a == agent {
                Some(event.b)
            } else if event.b == agent {
                Some(event.a)
            } else {
                None
            };
            if let Some(other) = other {
                match event.kind {
                    ContactKind::Started => {
                        collided = true;
                        self.events.push(SimEvent::Collision {
                            entity: agent,
                            other,
                        });
                    }
                    ContactKind::Stopped => {
                        self.events.push(SimEvent::ContactStopped {
                            entity: agent,
                            other,
                        });
                    }
                }
            }
        }

        let agent_position = self
            .core
            .physics
            .translation(agent)
            .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
        let goal = *self
            .core
            .world
            .get::<Goal>(goal_entity)
            .ok_or_else(|| EnvError::BadState("goal component missing".to_string()))?;
        let goal_distance = horizontal_distance(agent_position, goal.position);
        let previous = self
            .core
            .world
            .get::<DistanceState>(agent)
            .map(|state| state.previous)
            .unwrap_or(goal_distance);
        let progress = previous - goal_distance;
        let mut reward = progress * 5.0 - 0.01;
        if collided {
            reward -= 0.5;
        }
        let reached = goal_distance <= goal.radius + self.config.agent_radius;
        if reached {
            reward += 10.0;
            self.events.push(SimEvent::GoalReached {
                entity: agent,
                target: goal_entity,
            });
        }
        if let Some(state) = self.core.world.get_mut::<DistanceState>(agent) {
            state.previous = goal_distance;
        }
        if !reward.is_finite() {
            return Err(EnvError::BadState(
                "arena produced a non-finite reward".to_string(),
            ));
        }

        let terminated = reached;
        let mut truncated = false;
        if !terminated {
            truncated =
                self.core.clock.tick() >= self.config.max_episode_ticks || agent_position[1] < -2.0;
        }
        self.write_observation()?;
        if terminated || truncated {
            self.core.done = true;
            self.events.push(SimEvent::EpisodeEnded {
                terminated,
                truncated,
                tick: self.core.clock.tick(),
            });
        }
        Ok(AdvanceOutcome {
            tick: self.core.clock.tick(),
            reward,
            terminated,
            truncated,
        })
    }

    fn entity_translation(&self, entity: EntityId) -> Option<[f32; 3]> {
        // Same source as `entity_descriptions`: the goal marker has no body.
        if let Some(goal) = self.core.world.get::<Goal>(entity) {
            return Some(goal.position);
        }
        self.core.physics.translation(entity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::GRAVITY;

    fn scripted_action(tick: u64) -> [f32; 3] {
        let t = tick as f32;
        [
            0.8 * libm::sinf(t * 0.05),
            0.4 * libm::cosf(t * 0.031),
            0.5 * libm::sinf(t * 0.017),
        ]
    }

    #[test]
    fn config_validation_rejects_bad_values() {
        let config = ArenaConfig {
            lidar_rays: 0,
            ..ArenaConfig::default()
        };
        assert!(PhysicsArena::new(config).is_err());
        let config = ArenaConfig {
            arena_half_extent: f32::NAN,
            ..ArenaConfig::default()
        };
        assert!(PhysicsArena::new(config).is_err());
    }

    #[test]
    fn reset_produces_a_finite_observation_of_the_right_size() {
        let mut env = PhysicsArena::new(ArenaConfig::default()).unwrap();
        let outcome = env.reset(7).unwrap();
        assert_eq!(outcome.tick, 0);
        assert_eq!(env.observation().len(), env.observation_spec().dim);
        assert!(env.observation().iter().all(|value| value.is_finite()));
        assert_eq!(env.action_spec().dim, 3);
        assert_eq!(env.world_hash(), outcome.world_hash);
    }

    #[test]
    fn thousand_tick_soak_has_no_nan_and_deterministic_twin() {
        let config = ArenaConfig {
            max_episode_ticks: 100_000,
            ..ArenaConfig::default()
        };
        let mut first = PhysicsArena::new(config).unwrap();
        let mut second = PhysicsArena::new(config).unwrap();
        let mut seed = 11u64;
        first.reset(seed).unwrap();
        second.reset(seed).unwrap();
        for tick in 0..1_000 {
            let action = scripted_action(tick);
            let a = first.step(&action).unwrap();
            let b = second.step(&action).unwrap();
            assert_eq!(a.world_hash, b.world_hash, "diverged at tick {tick}");
            assert!(a.reward.is_finite());
            assert!(first.observation().iter().all(|value| value.is_finite()));
            if a.terminated || a.truncated {
                seed = seed.wrapping_add(1);
                first.reset(seed).unwrap();
                second.reset(seed).unwrap();
                assert_eq!(first.world_hash(), second.world_hash());
            }
        }
    }

    #[test]
    fn step_after_done_is_rejected() {
        let mut env = PhysicsArena::new(ArenaConfig::default()).unwrap();
        env.reset(1).unwrap();
        let goal_entity = env.goal.unwrap();
        let agent_position = env.core.physics.translation(env.agent.unwrap()).unwrap();
        if let Some(goal) = env.core.world.get_mut::<Goal>(goal_entity) {
            goal.position = agent_position;
        }
        let outcome = env.step(&[0.0, 0.0, 0.0]).unwrap();
        assert!(outcome.terminated);
        assert!(matches!(
            env.step(&[0.0, 0.0, 0.0]),
            Err(EnvError::BadState(_))
        ));
    }

    #[test]
    fn contact_stopped_is_reported() {
        // Seed 11: steady forward action drives the agent into an obstacle
        // or wall and the contact ends again (the agent bounces/slides off)
        // within 300 ticks. Measured on this seed: 3 Collision events and
        // 1 ContactStopped over 300 ticks.
        let mut env = PhysicsArena::new(ArenaConfig::default()).unwrap();
        env.reset(11).unwrap();
        let mut collisions = 0usize;
        let mut stopped = 0usize;
        for _ in 0..300 {
            let outcome = env.step(&[1.0, 0.0, 0.0]).unwrap();
            for event in env.events() {
                match event {
                    SimEvent::Collision { .. } => collisions += 1,
                    SimEvent::ContactStopped { .. } => stopped += 1,
                    _ => {}
                }
            }
            if outcome.terminated || outcome.truncated {
                break;
            }
        }
        assert!(collisions >= 1, "the agent never contacted anything");
        assert!(
            stopped >= 1,
            "300 ticks of forward action gave no ContactStopped"
        );
        println!("contact_stopped_is_reported seed=11 collisions={collisions} stopped={stopped}");
    }

    #[test]
    fn rollback_replay_is_bit_exact() {
        let mut env = PhysicsArena::new(ArenaConfig::default()).unwrap();
        env.reset(3).unwrap();
        for tick in 0..300 {
            let _ = env.step(&scripted_action(tick)).unwrap();
        }
        let snapshot = env.snapshot().unwrap();
        for tick in 300..400 {
            let _ = env.step(&scripted_action(tick)).unwrap();
        }
        let expected = env.world_hash();
        env.restore(&snapshot).unwrap();
        assert_eq!(env.tick(), 300);
        for tick in 300..400 {
            let _ = env.step(&scripted_action(tick)).unwrap();
        }
        assert_eq!(env.world_hash(), expected);
    }

    #[test]
    fn snapshot_size_is_reported_and_restore_rejects_corruption() {
        let mut env = PhysicsArena::new(ArenaConfig::default()).unwrap();
        env.reset(5).unwrap();
        let snapshot = env.snapshot().unwrap();
        assert!(snapshot.len() > 100);
        let mut corrupted = snapshot.clone();
        corrupted[40] ^= 0xFF;
        assert!(env.restore(&corrupted).is_err());
        assert!(env.restore(&snapshot).is_ok());
    }

    #[test]
    fn lidar_sees_walls_not_self() {
        let mut env = PhysicsArena::new(ArenaConfig::default()).unwrap();
        env.reset(7).unwrap();
        for _ in 0..100 {
            env.step(&[0.0; 3]).unwrap();
        }
        let lidar = &env.observation()[..16];
        let valid = lidar
            .iter()
            .filter(|&&value| value > 0.0 && value <= 1.0)
            .count();
        let mean = lidar.iter().sum::<f32>() / 16.0;
        println!("lidar seed=7 tick=100: valid={valid}/16 mean={mean:.9}");
        assert_eq!(valid, 16);
        assert!(mean > 0.2, "lidar mean {mean}");
    }

    #[test]
    fn single_tick_action_decays() {
        use crate::{AnyEnv, EnvKind};
        // Seed 7 matches the lidar check and keeps both agents clear of obstacles.
        for kind in EnvKind::all() {
            for yaw in [false, true] {
                let mut env = AnyEnv::new(kind).unwrap();
                env.reset(7).unwrap();
                let agent = env.agent_entity(0).unwrap();
                let mut action = vec![0.0; env.action_spec().dim];
                action[if yaw { 2 } else { 0 }] = 1.0;
                env.step(&action).unwrap();
                let measure = |env: &AnyEnv| {
                    let state = env.physics().unwrap().body_state(agent).unwrap();
                    if yaw {
                        state.angvel[1].abs()
                    } else {
                        (state.linvel[0].powi(2) + state.linvel[2].powi(2)).sqrt()
                    }
                };
                let initial = measure(&env);
                action.fill(0.0);
                let final_tick = if yaw { 60 } else { 45 };
                for _ in 1..final_tick {
                    env.step(&action).unwrap();
                }
                let final_value = measure(&env);
                println!(
                    "{} seed=7 yaw={yaw}: tick1={initial:.9} tick{final_tick}={final_value:.9}",
                    kind.label()
                );
                assert!(initial > 0.0);
                assert!(final_value <= initial);
            }
        }
    }

    fn observation_bits(env: &impl SimEnv) -> Vec<u32> {
        env.observation()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }

    #[test]
    fn tick0_fork_observation_identical() {
        use crate::{AnyEnv, EnvKind};
        for (kind, length) in [
            (EnvKind::PhysicsArena3d, 29),
            (EnvKind::MultiAgentForage, 92),
        ] {
            let mut original = AnyEnv::new(kind).unwrap();
            original.reset(7).unwrap();
            assert_eq!(original.tick(), 0);
            assert_eq!(original.observation().len(), length);
            let bytes = original.snapshot().unwrap();
            let fork = AnyEnv::from_snapshot(&bytes).unwrap();
            let mut restored = AnyEnv::new(kind).unwrap();
            restored.reset(99).unwrap();
            restored
                .step(&vec![0.0; restored.action_spec().dim])
                .unwrap();
            restored.restore(&bytes).unwrap();
            for copy in [&fork, &restored] {
                assert_eq!(copy.tick(), 0);
                assert_eq!(copy.observation().len(), length);
                let equal = observation_bits(&original)
                    .iter()
                    .zip(observation_bits(copy))
                    .filter(|(a, b)| **a == *b)
                    .count();
                println!("{} tick0 observation equal={equal}/{length}", kind.label());
                assert_eq!(equal, length);
                assert_eq!(original.world_hash(), copy.world_hash());
            }
        }
    }

    #[test]
    fn config_and_done_are_hashed() {
        let mut short = PhysicsArena::new(ArenaConfig {
            max_episode_ticks: 10,
            ..ArenaConfig::default()
        })
        .unwrap();
        let mut long = PhysicsArena::new(ArenaConfig {
            max_episode_ticks: 900,
            ..ArenaConfig::default()
        })
        .unwrap();
        assert_ne!(
            short.reset(5).unwrap().world_hash,
            long.reset(5).unwrap().world_hash
        );
        let live = short.compute_hash();
        short.core.done = true;
        assert_ne!(live, short.compute_hash());
        short.core.done = false;
        for _ in 0..10 {
            let outcome = short.step(&[0.0; 3]).unwrap();
            assert_eq!(outcome.world_hash, short.world_hash());
        }
        assert!(short.core.done);
        let terminal = short.world_hash();
        short.core.done = false;
        assert_ne!(terminal, short.world_hash());
        let mut forage = crate::MultiAgentForage::new(crate::ForageConfig::default()).unwrap();
        forage.reset(5).unwrap();
        let mut snapshot = util::open(&forage.snapshot().unwrap()).unwrap();
        assert_eq!(snapshot.payload.last(), Some(&0));
        *snapshot.payload.last_mut().unwrap() = 1;
        // The hash still describes done=false, so changing only done must fail verification.
        let bytes = util::seal(snapshot.tick, snapshot.world_hash, snapshot.payload).unwrap();
        assert!(crate::MultiAgentForage::from_snapshot(&bytes).is_err());
        println!("config hashes differ; done-only changes detected in arena and forage");
    }

    /// The role of every entity is hashed (P3-M2): relabelling one entity changes
    /// the world hash, and the hash returns when the label does.
    #[test]
    fn roles_are_hashed() {
        let mut arena = PhysicsArena::new(ArenaConfig::default()).unwrap();
        arena.reset(5).unwrap();
        let before = arena.compute_hash();
        let goal = arena.goal_entity().unwrap();
        assert_eq!(arena.role_of(goal), Some(RoleKind::Goal));
        arena
            .core
            .world
            .insert(goal, Role(RoleKind::Obstacle))
            .unwrap();
        assert_ne!(
            before,
            arena.compute_hash(),
            "a role change must change the hash"
        );
        arena.core.world.insert(goal, Role(RoleKind::Goal)).unwrap();
        assert_eq!(before, arena.compute_hash());
    }

    fn unique_section(payload: &[u8], section: &[u8]) -> usize {
        let offsets: Vec<_> = payload
            .windows(section.len())
            .enumerate()
            .filter_map(|(index, bytes)| (bytes == section).then_some(index))
            .collect();
        assert_eq!(offsets.len(), 1, "section must occur exactly once");
        offsets[0]
    }

    #[test]
    fn failed_restore_leaves_state_untouched() {
        use crate::{AnyEnv, EnvKind};
        for kind in EnvKind::all() {
            let mut env = AnyEnv::new(kind).unwrap();
            env.reset(7).unwrap();
            let action = vec![0.0; env.action_spec().dim];
            for _ in 0..10 {
                env.step(&action).unwrap();
            }
            let physics = env.physics().unwrap().snapshot().unwrap();
            let mut snapshot = util::open(&env.snapshot().unwrap()).unwrap();
            let offset = unique_section(&snapshot.payload, &physics);
            snapshot.payload[offset] = u8::MAX; // Invalid physics version, inside a valid envelope.
            let corrupt = util::seal(snapshot.tick, snapshot.world_hash, snapshot.payload).unwrap();
            util::open(&corrupt).unwrap();
            for _ in 10..50 {
                env.step(&action).unwrap();
            }
            let hash = env.world_hash();
            let obs = observation_bits(&env);
            let before_bytes = env.snapshot().unwrap();
            let error = env.restore(&corrupt).unwrap_err();
            assert!(matches!(error, CoreError::Snapshot(_)));
            assert!(error.to_string().contains("physics"), "{error}");
            assert_eq!(env.tick(), 50);
            assert_eq!(env.world_hash(), hash);
            assert_eq!(observation_bits(&env), obs);
            assert_eq!(env.snapshot().unwrap(), before_bytes);
            assert_eq!(env.step(&action).unwrap().tick, 51);
            println!("{} failed physics restore: tick50/hash/observation/snapshot unchanged; next tick51 succeeds", kind.label());
        }
    }

    #[test]
    fn crafted_nan_snapshot_is_rejected() {
        use crate::{AnyEnv, EnvKind};
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let mut panics = 0;
        let mut errors = 0;
        let mut expected_errors = 0;
        for kind in EnvKind::all() {
            for tick in [0, 10] {
                let mut env = AnyEnv::new(kind).unwrap();
                env.reset(7).unwrap();
                let action = vec![0.0; env.action_spec().dim];
                for _ in 0..tick {
                    env.step(&action).unwrap();
                }
                assert_eq!(env.tick(), tick);
                let agent = env.agent_entity(0).unwrap();
                let pose = env
                    .physics()
                    .unwrap()
                    .body_state(agent)
                    .unwrap()
                    .translation;
                let pattern: Vec<_> = pose.into_iter().flat_map(f32::to_le_bytes).collect();
                let physics = env.physics().unwrap().snapshot().unwrap();
                let pose_offsets: Vec<_> = physics
                    .windows(pattern.len())
                    .enumerate()
                    .filter_map(|(offset, bytes)| (bytes == pattern).then_some(offset))
                    .collect();
                println!(
                    "{} tick={tick}: pose offsets={pose_offsets:?}",
                    kind.label()
                );
                assert!(pose_offsets.len() >= 2);
                expected_errors += pose_offsets.len() * 2;
                for (copy, pose_offset) in pose_offsets.into_iter().enumerate() {
                    let mut patched = physics.clone();
                    patched[pose_offset..pose_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
                    let mut probe = PhysicsWorld::new(FIXED_DT, GRAVITY).unwrap();
                    let result = probe.restore(&patched);
                    if copy == 0 {
                        assert!(matches!(
                            result,
                            Err(engine_physics::PhysicsError::NonFiniteSnapshot(
                                "body state"
                            ))
                        ));
                    }
                    assert!(
                        matches!(
                            result,
                            Err(engine_physics::PhysicsError::NonFiniteSnapshot(_))
                        ),
                        "{} tick={tick} copy={copy} byte_offset={pose_offset}: {result:?}",
                        kind.label()
                    );
                    let mut snapshot = util::open(&env.snapshot().unwrap()).unwrap();
                    let offset = unique_section(&snapshot.payload, &physics);
                    snapshot.payload[offset..offset + physics.len()].copy_from_slice(&patched);
                    let bytes =
                        util::seal(snapshot.tick, snapshot.world_hash, snapshot.payload).unwrap();
                    let restore = catch_unwind(AssertUnwindSafe(|| env.restore(&bytes)));
                    let fork = catch_unwind(|| AnyEnv::from_snapshot(&bytes));
                    panics += usize::from(restore.is_err()) + usize::from(fork.is_err());
                    assert_eq!(panics, 0);
                    assert!(matches!(restore.unwrap(), Err(CoreError::Snapshot(_))));
                    assert!(matches!(fork.unwrap(), Err(CoreError::Snapshot(_))));
                    errors += 2;
                }
            }
        }
        println!(
            "crafted NaN physics snapshots: panics={panics}, errors={errors}/{expected_errors}"
        );
        assert_eq!(panics, 0);
        assert_eq!(errors, expected_errors);
    }
}
