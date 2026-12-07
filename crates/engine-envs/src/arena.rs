//! `physics_arena_3d`: a walled 3D arena with lidar, a goal and obstacles.
//!
//! The agent is an upright capsule with X/Z rotations locked so actions are a
//! clean 3-DOF control problem (forward force, strafe force, yaw torque).
//! Observations are a 16-ray fan, ego kinematics and the goal vector.

use engine_core::{
    ActionSpec, CanonicalReader, CanonicalWriter, Component, CoreError, DeterministicRng, EntityId,
    EnvError, ObservationSpec, RngState, SimClock, SimEnv, SimEvent, Snapshotable, StepOutcome,
    World, WorldHash,
};
use engine_physics::{BodyDesc, BodyKind, ColliderShape, PhysicsError, PhysicsWorld};

use crate::describe::EntityDesc;
use crate::util::{
    self, forward_from_yaw, horizontal_distance, right_from_yaw, yaw_from_rotation, ARENA_TAG,
};

/// Fixed simulation timestep for every environment.
pub const FIXED_DT: f32 = 1.0 / 60.0;
const GRAVITY: [f32; 3] = [0.0, -9.81, 0.0];
const MAX_FORWARD_FORCE: f32 = 12.0;
const MAX_STRAFE_FORCE: f32 = 10.0;
const MAX_YAW_TORQUE: f32 = 3.0;

/// Scene and episode configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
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
    fn validate(&self) -> Result<(), EnvError> {
        let positive = |value: f32| value.is_finite() && value > 0.0;
        if !self.arena_half_extent.is_finite() || self.arena_half_extent < 4.0 {
            return Err(EnvError::Config(
                "arena_half_extent must be finite and >= 4".to_string(),
            ));
        }
        if !positive(self.wall_height) || !positive(self.wall_thickness) {
            return Err(EnvError::Config(
                "wall_height and wall_thickness must be positive".to_string(),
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
                "lidar_max_distance must be positive".to_string(),
            ));
        }
        if !positive(self.agent_radius) || !self.agent_half_height.is_finite() {
            return Err(EnvError::Config(
                "agent dimensions must be positive".to_string(),
            ));
        }
        if !positive(self.goal_radius) {
            return Err(EnvError::Config("goal_radius must be positive".to_string()));
        }
        if self.arena_half_extent <= self.wall_thickness + self.agent_radius {
            return Err(EnvError::Config(
                "arena is smaller than the agent".to_string(),
            ));
        }
        Ok(())
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.write_f32(self.arena_half_extent);
        writer.write_f32(self.wall_height);
        writer.write_f32(self.wall_thickness);
        writer.write_u64(self.num_static_obstacles as u64);
        writer.write_u64(self.num_dynamic_obstacles as u64);
        writer.write_u64(self.max_episode_ticks);
        writer.write_u64(self.lidar_rays as u64);
        writer.write_f32(self.lidar_max_distance);
        writer.write_f32(self.agent_radius);
        writer.write_f32(self.agent_half_height);
        writer.write_f32(self.goal_radius);
    }

    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        let config = Self {
            arena_half_extent: reader.read_f32()?,
            wall_height: reader.read_f32()?,
            wall_thickness: reader.read_f32()?,
            num_static_obstacles: reader.read_u64()? as usize,
            num_dynamic_obstacles: reader.read_u64()? as usize,
            max_episode_ticks: reader.read_u64()?,
            lidar_rays: reader.read_u64()? as usize,
            lidar_max_distance: reader.read_f32()?,
            agent_radius: reader.read_f32()?,
            agent_half_height: reader.read_f32()?,
            goal_radius: reader.read_f32()?,
        };
        config
            .validate()
            .map_err(|error| CoreError::InvalidData(error.to_string()))?;
        Ok(config)
    }
}

/// Marks the single controllable agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Agent {
    pub index: u8,
}

impl Component for Agent {
    const NAME: &'static str = "arena::Agent";
    fn encode(&self, writer: &mut CanonicalWriter) {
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
    fn encode(&self, writer: &mut CanonicalWriter) {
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

/// Wall or obstacle tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Obstacle {
    pub dynamic: bool,
}

impl Component for Obstacle {
    const NAME: &'static str = "arena::Obstacle";
    fn encode(&self, writer: &mut CanonicalWriter) {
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
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.write_f32(self.previous);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            previous: reader.read_f32()?,
        })
    }
}

/// The `physics_arena_3d` environment.
pub struct PhysicsArena {
    config: ArenaConfig,
    world: World,
    physics: PhysicsWorld,
    clock: SimClock,
    rng: DeterministicRng,
    obs_spec: ObservationSpec,
    action_spec: ActionSpec,
    obs: Vec<f32>,
    action_buf: Vec<f32>,
    events: Vec<SimEvent>,
    agent: Option<EntityId>,
    goal: Option<EntityId>,
    lidar_dirs: Vec<[f32; 3]>,
    lidar_dist: Vec<f32>,
    done: bool,
}

impl PhysicsArena {
    pub fn new(config: ArenaConfig) -> Result<Self, EnvError> {
        config.validate()?;
        let mut env = Self {
            config,
            world: Self::fresh_world(),
            physics: PhysicsWorld::new(FIXED_DT, GRAVITY)
                .map_err(|error| EnvError::Physics(error.to_string()))?,
            clock: SimClock::new(FIXED_DT)?,
            rng: DeterministicRng::from_u64_seed(0),
            obs_spec: ObservationSpec::default(),
            action_spec: ActionSpec::symmetric(3, 1.0),
            obs: Vec::new(),
            action_buf: vec![0.0; 3],
            events: Vec::new(),
            agent: None,
            goal: None,
            lidar_dirs: Vec::new(),
            lidar_dist: Vec::new(),
            done: false,
        };
        env.apply_config(config)?;
        env.lidar_dirs = vec![[0.0; 3]; config.lidar_rays];
        env.lidar_dist = vec![0.0; config.lidar_rays];
        Ok(env)
    }

    pub fn config(&self) -> &ArenaConfig {
        &self.config
    }

    /// The physics world, for sensors and diagnostics.
    pub fn physics(&self) -> &PhysicsWorld {
        &self.physics
    }

    /// Flat snapshot of every live entity, ordered by entity id.
    pub fn entity_descriptions(&self) -> Vec<EntityDesc> {
        let mut out = Vec::with_capacity(self.world.len());
        for entity in self.world.entities() {
            let state = self.physics.body_state(entity);
            let semantic = self
                .physics
                .body_info(entity)
                .map_or(0, |info| info.semantic);
            let mut flags = Vec::new();
            let (role, position, rotation, linvel) =
                if let Some(agent) = self.world.get::<Agent>(entity) {
                    flags.push(("index", agent.index as f32));
                    (
                        "agent",
                        state.map(|value| value.translation),
                        state.map(|value| value.rotation),
                        state.map(|value| value.linvel),
                    )
                } else if let Some(goal) = self.world.get::<Goal>(entity) {
                    flags.push(("radius", goal.radius));
                    ("goal", Some(goal.position), None, None)
                } else if let Some(obstacle) = self.world.get::<Obstacle>(entity) {
                    flags.push(("dynamic", if obstacle.dynamic { 1.0 } else { 0.0 }));
                    (
                        "obstacle",
                        state.map(|value| value.translation),
                        state.map(|value| value.rotation),
                        state.map(|value| value.linvel),
                    )
                } else {
                    continue;
                };
            out.push(EntityDesc {
                entity,
                role,
                position,
                rotation,
                linvel,
                semantic,
                flags,
            });
        }
        out
    }

    /// Camera origin and yaw for the agent, if the environment is reset.
    pub fn camera_pose(&self) -> Option<([f32; 3], f32)> {
        let agent = self.agent?;
        let state = self.physics.body_state(agent)?;
        Some((
            [
                state.translation[0],
                state.translation[1] + self.config.agent_half_height * 0.5,
                state.translation[2],
            ],
            yaw_from_rotation(state.rotation),
        ))
    }

    fn fresh_world() -> World {
        let mut world = World::new();
        world.register::<Agent>();
        world.register::<Goal>();
        world.register::<Obstacle>();
        world.register::<DistanceState>();
        world
    }

    fn apply_config(&mut self, config: ArenaConfig) -> Result<(), EnvError> {
        config.validate()?;
        self.config = config;
        self.obs_spec =
            ObservationSpec::new(&[("lidar", config.lidar_rays), ("ego", 9), ("target", 4)]);
        self.action_spec = ActionSpec::symmetric(3, 1.0);
        self.obs = vec![0.0; self.obs_spec.dim];
        self.obs_spec
            .validate(&self.obs)
            .map_err(|error| EnvError::Config(error.to_string()))?;
        self.lidar_dirs = vec![[0.0; 3]; config.lidar_rays];
        self.lidar_dist = vec![0.0; config.lidar_rays];
        self.action_buf = vec![0.0; 3];
        Ok(())
    }

    fn compute_hash(&self) -> WorldHash {
        util::hash_state(
            ARENA_TAG,
            &self.clock,
            &self.rng,
            &self.world,
            &self.physics,
        )
    }

    fn agent_entity(&self) -> Result<EntityId, EnvError> {
        self.agent
            .ok_or_else(|| EnvError::BadState("arena has not been reset".to_string()))
    }

    fn goal_entity(&self) -> Result<EntityId, EnvError> {
        self.goal
            .ok_or_else(|| EnvError::BadState("arena has not been reset".to_string()))
    }

    fn physics_error(error: PhysicsError) -> EnvError {
        EnvError::Physics(error.to_string())
    }

    /// Builds the whole scene deterministically from the current RNG state.
    fn build_scene(&mut self) -> Result<(), EnvError> {
        let half = self.config.arena_half_extent;
        let thickness = self.config.wall_thickness;
        let wall_height = self.config.wall_height;

        // Floor.
        let floor = self.world.spawn();
        self.world.insert(floor, Obstacle { dynamic: false })?;
        self.physics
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
            .map_err(Self::physics_error)?;

        // Four walls.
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
            let wall = self.world.spawn();
            self.world.insert(wall, Obstacle { dynamic: false })?;
            self.physics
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
                .map_err(Self::physics_error)?;
        }

        // Agent.
        let agent = self.world.spawn();
        self.world.insert(agent, Agent { index: 0 })?;
        let agent_height = self.config.agent_half_height + self.config.agent_radius + 0.05;
        let mut agent_desc = BodyDesc::new(
            agent,
            BodyKind::Dynamic,
            ColliderShape::capsule_y(self.config.agent_half_height, self.config.agent_radius),
        )
        .at([0.0, agent_height, 0.0])
        .with_damping(0.5, 2.0)
        .with_friction(0.6)
        .with_semantic(4);
        agent_desc.lock_rotation_xz = true;
        self.physics
            .insert_body(agent_desc)
            .map_err(Self::physics_error)?;
        self.agent = Some(agent);

        // Goal, sampled away from the spawn point.
        let mut goal_position = [0.0f32, 0.0, 0.0];
        let mut found_goal = false;
        for _ in 0..64 {
            let x = self.rng.range_f32(-half + 2.0, half - 2.0);
            let z = self.rng.range_f32(-half + 2.0, half - 2.0);
            if (x * x + z * z).sqrt() >= 4.0 {
                goal_position = [x, 0.0, z];
                found_goal = true;
                break;
            }
        }
        if !found_goal {
            goal_position = [half * 0.5, 0.0, 0.0];
        }
        let goal = self.world.spawn();
        self.world.insert(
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
                [angle.cos() * radius, angle.sin() * radius]
            };
            occupied.push(placement);
            let hx = self.rng.range_f32(0.4, 1.0);
            let hy = self.rng.range_f32(0.4, 1.2);
            let hz = self.rng.range_f32(0.4, 1.0);
            let obstacle = self.world.spawn();
            self.world.insert(obstacle, Obstacle { dynamic: false })?;
            self.physics
                .insert_body(
                    BodyDesc::new(obstacle, BodyKind::Fixed, ColliderShape::cuboid(hx, hy, hz))
                        .at([placement[0], hy, placement[1]])
                        .with_friction(0.7)
                        .with_semantic(2),
                )
                .map_err(Self::physics_error)?;
        }

        // Dynamic obstacles.
        for index in 0..self.config.num_dynamic_obstacles {
            let (position, found) = self.sample_obstacle(&occupied, half);
            let placement = if found {
                position
            } else {
                let angle = index as f32 * 1.7 + 0.4;
                let radius = half * 0.6;
                [angle.cos() * radius, angle.sin() * radius]
            };
            occupied.push(placement);
            let radius = self.rng.range_f32(0.3, 0.6);
            let height = self.rng.range_f32(0.8, 2.5);
            let obstacle = self.world.spawn();
            self.world.insert(obstacle, Obstacle { dynamic: true })?;
            self.physics
                .insert_body(
                    BodyDesc::new(obstacle, BodyKind::Dynamic, ColliderShape::ball(radius))
                        .at([placement[0], height, placement[1]])
                        .with_damping(0.2, 0.5)
                        .with_friction(0.5)
                        .with_semantic(3),
                )
                .map_err(Self::physics_error)?;
        }

        let agent_position = self
            .physics
            .translation(agent)
            .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
        self.world.insert(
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
                self.rng.range_f32(-half + 1.0, half - 1.0),
                self.rng.range_f32(-half + 1.0, half - 1.0),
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
        let agent = self.agent_entity()?;
        let goal_entity = self.goal_entity()?;
        let state = self
            .physics
            .body_state(agent)
            .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
        let goal = *self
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
            let (sin_elevation, cos_elevation) = elevation.sin_cos();
            self.lidar_dirs.push([
                angle.sin() * cos_elevation,
                sin_elevation,
                angle.cos() * cos_elevation,
            ]);
        }
        let origin = [
            state.translation[0],
            state.translation[1] + 0.25,
            state.translation[2],
        ];
        self.physics
            .lidar_distances(origin, &self.lidar_dirs, max_distance, &mut self.lidar_dist)
            .map_err(Self::physics_error)?;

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
            yaw.sin(),
            yaw.cos(),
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
}

impl Snapshotable for PhysicsArena {
    fn snapshot(&mut self) -> Result<Vec<u8>, CoreError> {
        let hash = self.compute_hash();
        let payload = util::build_payload(
            ARENA_TAG,
            |writer| self.config.encode(writer),
            &self.clock,
            &self.rng,
            &self.world,
            &self.physics,
            |writer| writer.write_bool(self.done),
        )?;
        util::seal(self.clock.tick(), hash, payload)
    }

    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let snapshot = util::open(bytes)?;
        let mut reader = CanonicalReader::new(&snapshot.payload);
        let version = reader.read_u8()?;
        if version != util::PAYLOAD_VERSION {
            return Err(CoreError::Snapshot(format!(
                "unsupported arena payload version {version}"
            )));
        }
        let tag = reader.read_u8()?;
        if tag != ARENA_TAG {
            return Err(CoreError::Snapshot(format!(
                "snapshot tag {tag} is not an arena"
            )));
        }
        let config = ArenaConfig::decode(&mut reader)?;
        let clock = SimClock::decode(&mut reader)?;
        let rng_state = RngState::decode(&mut reader)?;
        let world_bytes = reader.read_bytes()?.to_vec();
        let physics_bytes = reader.read_bytes()?.to_vec();
        let done = reader.read_bool()?;
        reader.ensure_end()?;

        if (clock.dt_seconds() - FIXED_DT).abs() > 1e-6 {
            return Err(CoreError::Snapshot(
                "snapshot clock is not the fixed timestep".to_string(),
            ));
        }
        self.apply_config(config)
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        self.clock = clock;
        self.rng = DeterministicRng::from_state(rng_state)?;
        self.world.decode_from_slice(&world_bytes)?;
        self.physics
            .restore(&physics_bytes)
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        self.done = done;
        self.events.clear();
        self.agent = self.world.query::<Agent>().next().map(|(entity, _)| entity);
        self.goal = self.world.query::<Goal>().next().map(|(entity, _)| entity);
        let computed = self.compute_hash();
        if computed != snapshot.world_hash {
            return Err(CoreError::Snapshot(format!(
                "arena hash mismatch after restore: expected {}, computed {}",
                snapshot.world_hash, computed
            )));
        }
        self.write_observation()
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        Ok(())
    }

    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        let snapshot = util::open(bytes)?;
        let mut reader = CanonicalReader::new(&snapshot.payload);
        let version = reader.read_u8()?;
        if version != util::PAYLOAD_VERSION {
            return Err(CoreError::Snapshot(format!(
                "unsupported arena payload version {version}"
            )));
        }
        let tag = reader.read_u8()?;
        if tag != ARENA_TAG {
            return Err(CoreError::Snapshot(format!(
                "snapshot tag {tag} is not an arena"
            )));
        }
        let config = ArenaConfig::decode(&mut reader)?;
        let mut env =
            Self::new(config).map_err(|error| CoreError::InvalidData(error.to_string()))?;
        env.restore(bytes)?;
        Ok(env)
    }
}

impl SimEnv for PhysicsArena {
    fn kind(&self) -> &'static str {
        "physics_arena_3d"
    }

    fn observation_spec(&self) -> &ObservationSpec {
        &self.obs_spec
    }

    fn action_spec(&self) -> &ActionSpec {
        &self.action_spec
    }

    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        self.world = Self::fresh_world();
        self.physics = PhysicsWorld::new(FIXED_DT, GRAVITY)
            .map_err(|error| EnvError::Physics(error.to_string()))?;
        self.clock = SimClock::new(FIXED_DT)?;
        self.rng.reseed_u64(seed);
        self.events.clear();
        self.done = false;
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

    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
        if self.done {
            return Err(EnvError::BadState(
                "arena episode has finished; reset before stepping".to_string(),
            ));
        }
        let agent = self.agent_entity()?;
        let goal_entity = self.goal_entity()?;
        self.action_spec
            .sanitize_into(action, &mut self.action_buf)?;
        self.events.clear();

        let state = self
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
        self.physics
            .add_force(agent, force)
            .map_err(Self::physics_error)?;
        self.physics
            .add_torque(agent, [0.0, self.action_buf[2] * MAX_YAW_TORQUE, 0.0])
            .map_err(Self::physics_error)?;

        self.clock.advance();
        self.physics.step().map_err(Self::physics_error)?;

        let mut collided = false;
        for event in self.physics.contact_events() {
            if event.sensor {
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
                collided = true;
                self.events.push(SimEvent::Collision {
                    entity: agent,
                    other,
                });
            }
        }

        let agent_position = self
            .physics
            .translation(agent)
            .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
        let goal = *self
            .world
            .get::<Goal>(goal_entity)
            .ok_or_else(|| EnvError::BadState("goal component missing".to_string()))?;
        let goal_distance = horizontal_distance(agent_position, goal.position);
        let previous = self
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
        if let Some(state) = self.world.get_mut::<DistanceState>(agent) {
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
                self.clock.tick() >= self.config.max_episode_ticks || agent_position[1] < -2.0;
        }
        self.write_observation()?;
        if terminated || truncated {
            self.done = true;
            self.events.push(SimEvent::EpisodeEnded {
                terminated,
                truncated,
                tick: self.clock.tick(),
            });
        }
        let world_hash = self.compute_hash();
        Ok(StepOutcome {
            tick: self.clock.tick(),
            reward,
            terminated,
            truncated,
            world_hash,
        })
    }

    fn observation(&self) -> &[f32] {
        &self.obs
    }

    fn events(&self) -> &[SimEvent] {
        &self.events
    }

    fn tick(&self) -> u64 {
        self.clock.tick()
    }

    fn world_hash(&self) -> WorldHash {
        self.compute_hash()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scripted_action(tick: u64) -> [f32; 3] {
        let t = tick as f32;
        [
            0.8 * (t * 0.05).sin(),
            0.4 * (t * 0.031).cos(),
            0.5 * (t * 0.017).sin(),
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
        let agent_position = env.physics.translation(env.agent.unwrap()).unwrap();
        if let Some(goal) = env.world.get_mut::<Goal>(goal_entity) {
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
}
