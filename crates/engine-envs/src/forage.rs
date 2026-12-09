//! `multi_agent_forage`: cooperative 3D resource collection.
//!
//! Two to eight agents share a walled arena. Each agent can carry one resource
//! at a time; walking onto a resource picks it up, entering the drop-off zone
//! deposits it for the team. Rewards decompose into an individual component
//! (pickup) and a team component (deposit).

use engine_core::binio::CanonicalSink;
use engine_core::{
    ActionSpec, AdvanceOutcome, CanonicalReader, CanonicalWriter, Component, CoreError,
    DeterministicRng, EntityId, EnvError, FieldSpec, ObservationSpec, RngState, SimClock, SimEnv,
    SimEvent, Snapshotable, StepOutcome, World, WorldHash,
};
use engine_physics::{BodyDesc, BodyKind, ColliderShape, ContactKind, PhysicsError, PhysicsWorld};
use engine_snapshot::envelope::WorldSnapshot;

use crate::describe::{EntityDesc, Role, RoleKind};
use crate::util::{
    self, distance, forward_from_yaw, horizontal_distance, right_from_yaw, yaw_from_rotation,
    FORAGE_TAG,
};

/// Fixed simulation timestep (shared with the arena).
pub const FIXED_DT: f32 = 1.0 / 60.0;
const GRAVITY: [f32; 3] = [0.0, -9.81, 0.0];
const AGENT_FORWARD_FORCE: f32 = 10.0;
const AGENT_STRAFE_FORCE: f32 = 8.0;
const AGENT_YAW_TORQUE: f32 = 3.0;
const OBS_PER_AGENT: usize = 23;

/// Scene and episode configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForageConfig {
    pub num_agents: usize,
    pub num_resources: usize,
    pub arena_half_extent: f32,
    pub max_episode_ticks: u64,
    pub target_deposits: u32,
    pub agent_radius: f32,
    pub agent_half_height: f32,
    pub resource_radius: f32,
    pub pickup_margin: f32,
    pub dropoff_radius: f32,
}

impl Default for ForageConfig {
    fn default() -> Self {
        Self {
            num_agents: 4,
            num_resources: 8,
            arena_half_extent: 9.0,
            max_episode_ticks: 1_200,
            target_deposits: 6,
            agent_radius: 0.35,
            agent_half_height: 0.5,
            resource_radius: 0.3,
            pickup_margin: 0.25,
            dropoff_radius: 2.0,
        }
    }
}

impl ForageConfig {
    fn validate(&self) -> Result<(), EnvError> {
        let positive = |value: f32| value.is_normal() && value > 0.0 && value <= 1e4;
        if !(2..=8).contains(&self.num_agents) {
            return Err(EnvError::Config("num_agents must be in [2, 8]".to_string()));
        }
        if self.num_resources < 2 || self.num_resources > 64 {
            return Err(EnvError::Config(
                "num_resources must be in [2, 64]".to_string(),
            ));
        }
        if !self.arena_half_extent.is_finite() || !(5.0..=1e4).contains(&self.arena_half_extent) {
            return Err(EnvError::Config(
                "arena_half_extent must be in [5, 10000]".to_string(),
            ));
        }
        if self.max_episode_ticks == 0 {
            return Err(EnvError::Config(
                "max_episode_ticks must be >= 1".to_string(),
            ));
        }
        if self.target_deposits == 0 {
            return Err(EnvError::Config("target_deposits must be >= 1".to_string()));
        }
        if !positive(self.agent_radius) {
            return Err(EnvError::Config(
                "agent_radius must be normal and in (0, 10000]".to_string(),
            ));
        }
        if !positive(self.agent_half_height) {
            return Err(EnvError::Config(
                "agent_half_height must be normal and in (0, 10000]".to_string(),
            ));
        }
        if !positive(self.resource_radius) {
            return Err(EnvError::Config(
                "resource_radius must be normal and in (0, 10000]".to_string(),
            ));
        }
        if self.pickup_margin != 0.0 && !positive(self.pickup_margin) {
            return Err(EnvError::Config(
                "pickup_margin must be zero or normal and in [0, 10000]".to_string(),
            ));
        }
        if !positive(self.dropoff_radius) || self.dropoff_radius <= self.agent_radius {
            return Err(EnvError::Config(
                "dropoff_radius must be normal and in (agent_radius, 10000]".to_string(),
            ));
        }
        if self.arena_half_extent <= self.dropoff_radius + 1.0 {
            return Err(EnvError::Config(
                "arena is too small for the drop-off zone".to_string(),
            ));
        }
        Ok(())
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.write_u64(self.num_agents as u64);
        writer.write_u64(self.num_resources as u64);
        writer.write_f32(self.arena_half_extent);
        writer.write_u64(self.max_episode_ticks);
        writer.write_u32(self.target_deposits);
        writer.write_f32(self.agent_radius);
        writer.write_f32(self.agent_half_height);
        writer.write_f32(self.resource_radius);
        writer.write_f32(self.pickup_margin);
        writer.write_f32(self.dropoff_radius);
    }

    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        let config = Self {
            num_agents: reader.read_u64()? as usize,
            num_resources: reader.read_u64()? as usize,
            arena_half_extent: reader.read_f32()?,
            max_episode_ticks: reader.read_u64()?,
            target_deposits: reader.read_u32()?,
            agent_radius: reader.read_f32()?,
            agent_half_height: reader.read_f32()?,
            resource_radius: reader.read_f32()?,
            pickup_margin: reader.read_f32()?,
            dropoff_radius: reader.read_f32()?,
        };
        config
            .validate()
            .map_err(|error| CoreError::InvalidData(error.to_string()))?;
        Ok(config)
    }
}

/// One foraging agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForageAgent {
    pub index: u8,
}

impl Component for ForageAgent {
    const NAME: &'static str = "forage::Agent";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_u8(self.index);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            index: reader.read_u8()?,
        })
    }
}

/// A collectible resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceTag {
    pub index: u8,
}

impl Component for ResourceTag {
    const NAME: &'static str = "forage::Resource";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_u8(self.index);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            index: reader.read_u8()?,
        })
    }
}

/// The team drop-off zone at the arena centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DropSite {
    pub position: [f32; 2],
    pub radius: f32,
}

impl Component for DropSite {
    const NAME: &'static str = "forage::DropSite";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_f32(self.position[0]);
        writer.write_f32(self.position[1]);
        writer.write_f32(self.radius);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            position: [reader.read_f32()?, reader.read_f32()?],
            radius: reader.read_f32()?,
        })
    }
}

/// Team scoreboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TeamScore {
    pub deposits: u32,
    pub target: u32,
}

impl Component for TeamScore {
    const NAME: &'static str = "forage::TeamScore";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_u32(self.deposits);
        writer.write_u32(self.target);
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        Ok(Self {
            deposits: reader.read_u32()?,
            target: reader.read_u32()?,
        })
    }
}

/// Present on an agent while it carries a resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Carrying {
    pub resource: EntityId,
}

impl Component for Carrying {
    const NAME: &'static str = "forage::Carrying";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_u64(self.resource.raw());
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        let raw = reader.read_u64()?;
        Ok(Self {
            resource: EntityId::from_raw(raw)
                .ok_or_else(|| CoreError::InvalidData("invalid carried resource id".to_string()))?,
        })
    }
}

/// Present on a resource while an agent carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldBy {
    pub agent: EntityId,
}

impl Component for HeldBy {
    const NAME: &'static str = "forage::HeldBy";
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_u64(self.agent.raw());
    }
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        let raw = reader.read_u64()?;
        Ok(Self {
            agent: EntityId::from_raw(raw)
                .ok_or_else(|| CoreError::InvalidData("invalid holder id".to_string()))?,
        })
    }
}

/// The `multi_agent_forage` environment.
pub struct MultiAgentForage {
    config: ForageConfig,
    config_hash: WorldHash,
    world: World,
    physics: PhysicsWorld,
    clock: SimClock,
    rng: DeterministicRng,
    obs_spec: ObservationSpec,
    action_spec: ActionSpec,
    obs: Vec<f32>,
    action_buf: Vec<f32>,
    events: Vec<SimEvent>,
    agents: Vec<EntityId>,
    resources: Vec<EntityId>,
    dropoff: Option<EntityId>,
    score: Option<EntityId>,
    agent_rewards: Vec<f32>,
    done: bool,
}

impl MultiAgentForage {
    pub fn new(config: ForageConfig) -> Result<Self, EnvError> {
        config.validate()?;
        let mut env = Self {
            config,
            config_hash: WorldHash::of_bytes(&[]),
            world: Self::fresh_world(),
            physics: PhysicsWorld::new(FIXED_DT, GRAVITY)
                .map_err(|error| EnvError::Physics(error.to_string()))?,
            clock: SimClock::new(FIXED_DT)?,
            rng: DeterministicRng::from_u64_seed(0),
            obs_spec: ObservationSpec::default(),
            action_spec: ActionSpec::symmetric(config.num_agents * 3, 1.0),
            obs: Vec::new(),
            action_buf: vec![0.0; config.num_agents * 3],
            events: Vec::new(),
            agents: Vec::new(),
            resources: Vec::new(),
            dropoff: None,
            score: None,
            agent_rewards: Vec::new(),
            done: false,
        };
        env.apply_config(config)?;
        Ok(env)
    }

    pub fn config(&self) -> &ForageConfig {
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
            let Some(role) = self.world.get::<Role>(entity).map(|role| role.0) else {
                continue;
            };
            let state = self.physics.body_state(entity);
            let semantic = self
                .physics
                .body_info(entity)
                .map_or(0, |info| info.semantic);
            let mut flags = Vec::new();
            let flag = |present: bool| if present { 1.0 } else { 0.0 };
            let body_pose = (
                state.map(|value| value.translation),
                state.map(|value| value.rotation),
                state.map(|value| value.linvel),
            );
            let (position, rotation, linvel) = match role {
                RoleKind::Agent => {
                    if let Some(agent) = self.world.get::<ForageAgent>(entity) {
                        flags.push(("index", agent.index as f32));
                    }
                    flags.push((
                        "carrying",
                        flag(self.world.get::<Carrying>(entity).is_some()),
                    ));
                    body_pose
                }
                RoleKind::Resource => {
                    if let Some(resource) = self.world.get::<ResourceTag>(entity) {
                        flags.push(("index", resource.index as f32));
                    }
                    flags.push(("held", flag(self.world.get::<HeldBy>(entity).is_some())));
                    body_pose
                }
                RoleKind::DropSite => {
                    let Some(dropoff) = self.world.get::<DropSite>(entity) else {
                        continue;
                    };
                    flags.push(("radius", dropoff.radius));
                    (
                        Some([dropoff.position[0], 0.0, dropoff.position[1]]),
                        None,
                        None,
                    )
                }
                RoleKind::TeamScore => {
                    let Some(score) = self.world.get::<TeamScore>(entity) else {
                        continue;
                    };
                    flags.push(("deposits", score.deposits as f32));
                    flags.push(("target", score.target as f32));
                    (None, None, None)
                }
                RoleKind::Floor | RoleKind::Wall => body_pose,
                RoleKind::Obstacle | RoleKind::Goal => continue,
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

    /// The stored role of an entity.
    pub fn role_of(&self, entity: EntityId) -> Option<RoleKind> {
        self.world.get::<Role>(entity).map(|role| role.0)
    }

    /// Live entities in the ECS world: every physics body plus the drop site
    /// and the scoreboard.
    pub fn entity_count(&self) -> usize {
        self.world.len()
    }

    /// Entity observed by sensors at an agent index.
    pub fn agent_entity(&self, agent_index: usize) -> Option<EntityId> {
        self.agents.get(agent_index).copied()
    }

    /// Camera origin and yaw for one agent, if the environment is reset.
    pub fn camera_pose(&self, agent_index: usize) -> Option<([f32; 3], f32)> {
        let entity = *self.agents.get(agent_index)?;
        let state = self.physics.body_state(entity)?;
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
        world.register::<Role>();
        world.register::<ForageAgent>();
        world.register::<ResourceTag>();
        world.register::<DropSite>();
        world.register::<TeamScore>();
        world.register::<Carrying>();
        world.register::<HeldBy>();
        world
    }

    fn apply_config(&mut self, config: ForageConfig) -> Result<(), EnvError> {
        config.validate()?;
        self.config = config;
        let mut writer = CanonicalWriter::new();
        config.encode(&mut writer);
        self.config_hash = WorldHash::of_bytes(writer.as_bytes());
        self.obs_spec = Self::observation_spec_for(&config)?;
        self.action_spec = Self::action_spec_for(&config)?;
        self.obs = vec![0.0; self.obs_spec.dim];
        self.action_buf = vec![0.0; config.num_agents * 3];
        self.agent_rewards = vec![0.0; config.num_agents];
        Ok(())
    }

    /// One field per agent over the same flat layout the single `agents_flat`
    /// field had: agent `i` owns elements `i * 23 .. (i + 1) * 23`.
    fn observation_spec_for(config: &ForageConfig) -> Result<ObservationSpec, EnvError> {
        const LABELS: [&str; OBS_PER_AGENT] = [
            "x_frac",
            "y_m",
            "z_frac",
            "vx_mps",
            "vy_mps",
            "vz_mps",
            "sin_yaw",
            "cos_yaw",
            "carrying",
            "res_dx_frac",
            "res_dy_m",
            "res_dz_frac",
            "res_dist_frac",
            "drop_dx_frac",
            "drop_dy_frac",
            "drop_dz_frac",
            "drop_dist_frac",
            "mate_dx_frac",
            "mate_dy_frac",
            "mate_dz_frac",
            "mate_dist_frac",
            "resources_left_frac",
            "time_left_frac",
        ];
        ObservationSpec::from_fields(
            (0..config.num_agents)
                .map(|index| {
                    FieldSpec::new(&format!("agent_{index}"), OBS_PER_AGENT)
                        .unit("mixed")
                        .labeled(&LABELS)
                })
                .collect(),
        )
    }

    fn action_spec_for(config: &ForageConfig) -> Result<ActionSpec, EnvError> {
        let dims = [
            ("forward", AGENT_FORWARD_FORCE, "N"),
            ("strafe", AGENT_STRAFE_FORCE, "N"),
            ("yaw", AGENT_YAW_TORQUE, "N*m"),
        ];
        let mut names = Vec::with_capacity(config.num_agents * 3);
        let mut units = Vec::with_capacity(config.num_agents * 3);
        for agent in 0..config.num_agents {
            for (name, scale, unit) in dims {
                names.push(format!("agent_{agent}.{name}"));
                units.push(format!("frac of {scale} {unit}"));
            }
        }
        ActionSpec::symmetric(config.num_agents * 3, 1.0).labeled(names, units)
    }

    fn compute_hash(&self) -> WorldHash {
        util::hash_state(
            FORAGE_TAG,
            self.config_hash,
            self.done,
            &self.clock,
            &self.rng,
            &self.world,
            &self.physics,
        )
    }

    fn physics_error(error: PhysicsError) -> EnvError {
        EnvError::Physics(error.to_string())
    }

    fn score_entity(&self) -> Result<EntityId, EnvError> {
        self.score
            .ok_or_else(|| EnvError::BadState("forage has not been reset".to_string()))
    }

    fn dropoff_entity(&self) -> Result<EntityId, EnvError> {
        self.dropoff
            .ok_or_else(|| EnvError::BadState("forage has not been reset".to_string()))
    }

    fn build_scene(&mut self) -> Result<(), EnvError> {
        let half = self.config.arena_half_extent;
        let thickness = 0.4;
        let wall_height = 1.2;

        let floor = self.world.spawn();
        self.world.insert(floor, Role(RoleKind::Floor))?;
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

        let walls = [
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
        for (position, half_extents) in walls {
            let wall = self.world.spawn();
            self.world.insert(wall, Role(RoleKind::Wall))?;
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

        let dropoff = self.world.spawn();
        self.world.insert(dropoff, Role(RoleKind::DropSite))?;
        self.world.insert(
            dropoff,
            DropSite {
                position: [0.0, 0.0],
                radius: self.config.dropoff_radius,
            },
        )?;
        self.dropoff = Some(dropoff);

        let score = self.world.spawn();
        self.world.insert(score, Role(RoleKind::TeamScore))?;
        self.world.insert(
            score,
            TeamScore {
                deposits: 0,
                target: self.config.target_deposits,
            },
        )?;
        self.score = Some(score);

        let agent_height = self.config.agent_half_height + self.config.agent_radius + 0.05;
        let mut agents = Vec::with_capacity(self.config.num_agents);
        for index in 0..self.config.num_agents {
            let angle = index as f32 * std::f32::consts::TAU / self.config.num_agents as f32;
            let spawn_radius = 2.5;
            let agent = self.world.spawn();
            self.world.insert(agent, Role(RoleKind::Agent))?;
            self.world
                .insert(agent, ForageAgent { index: index as u8 })?;
            let mut desc = BodyDesc::new(
                agent,
                BodyKind::Dynamic,
                ColliderShape::capsule_y(self.config.agent_half_height, self.config.agent_radius),
            )
            .at([
                libm::cosf(angle) * spawn_radius,
                agent_height,
                libm::sinf(angle) * spawn_radius,
            ])
            .with_damping(0.5, 2.0)
            .with_friction(0.6)
            .with_semantic(6);
            desc.lock_rotation_xz = true;
            self.physics
                .insert_body(desc)
                .map_err(Self::physics_error)?;
            agents.push(agent);
        }
        self.agents = agents;

        let mut resources = Vec::with_capacity(self.config.num_resources);
        for index in 0..self.config.num_resources {
            let position = self.sample_resource_position(index);
            let resource = self.world.spawn();
            self.world.insert(resource, Role(RoleKind::Resource))?;
            self.world
                .insert(resource, ResourceTag { index: index as u8 })?;
            self.physics
                .insert_body(
                    BodyDesc::new(
                        resource,
                        BodyKind::Dynamic,
                        ColliderShape::ball(self.config.resource_radius),
                    )
                    .at(position)
                    .with_damping(0.3, 0.8)
                    .with_friction(0.4)
                    .with_semantic(5),
                )
                .map_err(Self::physics_error)?;
            resources.push(resource);
        }
        self.resources = resources;
        self.agent_rewards = vec![0.0; self.config.num_agents];
        Ok(())
    }

    fn sample_resource_position(&mut self, salt: usize) -> [f32; 3] {
        let half = self.config.arena_half_extent;
        let dropoff = self.config.dropoff_radius;
        for _ in 0..64 {
            let x = self.rng.range_f32(-half + 1.2, half - 1.2);
            let z = self.rng.range_f32(-half + 1.2, half - 1.2);
            if (x * x + z * z).sqrt() <= dropoff + 0.5 {
                continue;
            }
            let clear = self
                .agents
                .iter()
                .all(|agent| match self.physics.translation(*agent) {
                    Some(position) => horizontal_distance(position, [x, 0.0, z]) > 1.5,
                    None => false,
                });
            if clear {
                return [x, self.config.resource_radius + 0.3, z];
            }
        }
        let angle = salt as f32 * 2.399_963_2;
        let radius = half * 0.6;
        [
            libm::cosf(angle) * radius,
            self.config.resource_radius + 0.3,
            libm::sinf(angle) * radius,
        ]
    }

    fn write_observation(&mut self) -> Result<(), EnvError> {
        let half = self.config.arena_half_extent;
        let dropoff = *self
            .world
            .get::<DropSite>(self.dropoff_entity()?)
            .ok_or_else(|| EnvError::BadState("drop site missing".to_string()))?;
        let tick = self.clock.tick();
        let time_fraction =
            1.0 - (tick as f32 / self.config.max_episode_ticks as f32).clamp(0.0, 1.0);
        let agent_count = self.agents.len();
        if self.obs.len() != agent_count * OBS_PER_AGENT {
            return Err(EnvError::BadState(
                "observation buffer is not sized for the agent count".to_string(),
            ));
        }
        for index in 0..agent_count {
            let agent = self.agents[index];
            let state = self
                .physics
                .body_state(agent)
                .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
            let yaw = yaw_from_rotation(state.rotation);
            let position = state.translation;

            let mut nearest_resource = [0.0f32, 0.0, 0.0, 1.0];
            let mut nearest_resource_distance = f32::INFINITY;
            for (resource, _) in self.world.query::<ResourceTag>() {
                if self.world.get::<HeldBy>(resource).is_some() {
                    continue;
                }
                if self.physics.is_enabled(resource) != Some(true) {
                    continue;
                }
                let Some(resource_position) = self.physics.translation(resource) else {
                    continue;
                };
                let delta = distance(position, resource_position);
                if delta < nearest_resource_distance {
                    nearest_resource_distance = delta;
                    nearest_resource = [
                        (resource_position[0] - position[0]) / half,
                        resource_position[1] - position[1],
                        (resource_position[2] - position[2]) / half,
                        delta / half,
                    ];
                }
            }

            let mut nearest_team = [0.0f32, 0.0, 0.0, 1.0];
            let mut nearest_team_distance = f32::INFINITY;
            let mut nearest_team_entity: Option<EntityId> = None;
            for (other_index, other) in self.agents.iter().enumerate() {
                if other_index == index {
                    continue;
                }
                let Some(other_state) = self.physics.body_state(*other) else {
                    continue;
                };
                let delta = distance(position, other_state.translation);
                let better = match nearest_team_entity {
                    None => true,
                    Some(current) => {
                        delta < nearest_team_distance
                            || (delta == nearest_team_distance && *other < current)
                    }
                };
                if better {
                    nearest_team_entity = Some(*other);
                    nearest_team_distance = delta;
                    nearest_team = [
                        (other_state.translation[0] - position[0]) / half,
                        0.0,
                        (other_state.translation[2] - position[2]) / half,
                        delta / half,
                    ];
                }
            }

            let carrying = f32::from(u8::from(self.world.get::<Carrying>(agent).is_some()));
            let available = self
                .world
                .query::<ResourceTag>()
                .filter(|(resource, _)| {
                    self.world.get::<HeldBy>(*resource).is_none()
                        && self.physics.is_enabled(*resource) == Some(true)
                })
                .count();
            let dropoff_delta_x = dropoff.position[0] - position[0];
            let dropoff_delta_z = dropoff.position[1] - position[2];
            let dropoff_distance =
                (dropoff_delta_x * dropoff_delta_x + dropoff_delta_z * dropoff_delta_z).sqrt();

            let mut cursor = index * OBS_PER_AGENT;
            let ego = [
                position[0] / half,
                position[1],
                position[2] / half,
                state.linvel[0],
                state.linvel[1],
                state.linvel[2],
                libm::sinf(yaw),
                libm::cosf(yaw),
            ];
            self.obs[cursor..cursor + 8].copy_from_slice(&ego);
            cursor += 8;
            self.obs[cursor] = carrying;
            cursor += 1;
            self.obs[cursor..cursor + 4].copy_from_slice(&nearest_resource);
            cursor += 4;
            self.obs[cursor..cursor + 4].copy_from_slice(&[
                dropoff_delta_x / half,
                0.0,
                dropoff_delta_z / half,
                dropoff_distance / half,
            ]);
            cursor += 4;
            self.obs[cursor..cursor + 4].copy_from_slice(&nearest_team);
            cursor += 4;
            self.obs[cursor] = available as f32 / self.config.num_resources as f32;
            cursor += 1;
            self.obs[cursor] = time_fraction;
        }
        self.obs_spec
            .validate(&self.obs)
            .map_err(|error| EnvError::BadState(error.to_string()))?;
        Ok(())
    }

    /// Individual rewards from the last step, by agent index.
    pub fn agent_rewards(&self) -> &[f32] {
        &self.agent_rewards
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn team_deposits(&self) -> u32 {
        self.score
            .and_then(|entity| self.world.get::<TeamScore>(entity).copied())
            .map(|score| score.deposits)
            .unwrap_or(0)
    }

    pub fn num_agents(&self) -> usize {
        self.agents.len()
    }

    fn load_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        Self::load_opened(&util::open(bytes)?)
    }

    /// Builds an environment from an envelope whose checksum was already
    /// verified, so callers that peeked at the tag do not verify it twice.
    pub(crate) fn load_opened(snapshot: &WorldSnapshot) -> Result<Self, CoreError> {
        let mut reader = CanonicalReader::new(&snapshot.payload);
        let version = reader.read_u8()?;
        if version != util::PAYLOAD_VERSION {
            return Err(CoreError::Snapshot(format!(
                "unsupported forage payload version {version}"
            )));
        }
        let tag = reader.read_u8()?;
        if tag != FORAGE_TAG {
            return Err(CoreError::Snapshot(format!(
                "snapshot tag {tag} is not a forage environment"
            )));
        }
        let config = ForageConfig::decode(&mut reader)?;
        let clock = SimClock::decode(&mut reader)?;
        let rng_state = RngState::decode(&mut reader)?;
        let world_bytes = reader.read_bytes()?;
        let physics_bytes = reader.read_bytes()?;
        let done = reader.read_bool()?;
        reader.ensure_end()?;

        if (clock.dt_seconds() - FIXED_DT).abs() > 1e-6 {
            return Err(CoreError::Snapshot(
                "snapshot clock is not the fixed timestep".to_string(),
            ));
        }
        let mut env = Self::new(config).map_err(|error| CoreError::Snapshot(error.to_string()))?;
        env.clock = clock;
        env.rng = DeterministicRng::from_state(rng_state)?;
        env.world.decode_from_slice(world_bytes)?;
        env.physics
            .restore(physics_bytes)
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        env.done = done;
        env.events.clear();
        env.agent_rewards = vec![0.0; env.config.num_agents];

        let mut agents: Vec<(u8, EntityId)> = env
            .world
            .query::<ForageAgent>()
            .map(|(entity, tag)| (tag.index, entity))
            .collect();
        agents.sort_unstable();
        env.agents = agents.into_iter().map(|(_, entity)| entity).collect();

        let mut resources: Vec<(u8, EntityId)> = env
            .world
            .query::<ResourceTag>()
            .map(|(entity, tag)| (tag.index, entity))
            .collect();
        resources.sort_unstable();
        env.resources = resources.into_iter().map(|(_, entity)| entity).collect();

        env.dropoff = env
            .world
            .query::<DropSite>()
            .next()
            .map(|(entity, _)| entity);
        env.score = env
            .world
            .query::<TeamScore>()
            .next()
            .map(|(entity, _)| entity);

        let computed = env.compute_hash();
        if computed != snapshot.world_hash {
            return Err(CoreError::Snapshot(format!(
                "forage hash mismatch after restore: expected {}, computed {}",
                snapshot.world_hash, computed
            )));
        }
        env.write_observation()
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        Ok(env)
    }
}

impl Snapshotable for MultiAgentForage {
    fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
        let hash = self.compute_hash();
        let payload = util::build_payload(
            FORAGE_TAG,
            |writer| self.config.encode(writer),
            &self.clock,
            &self.rng,
            &self.world,
            &self.physics,
            |writer| writer.write_bool(self.done),
        )?;
        util::seal(self.clock.tick(), hash, payload)
    }

    /// Transactional: the snapshot is decoded, validated and hash-checked into
    /// a detached environment first, and only a fully valid one is installed.
    /// The installed physics state moves into this environment's existing
    /// Rapier world, so its solver workspaces stay warm across restores.
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let fresh = Self::load_snapshot(bytes)?;
        let Self {
            config,
            config_hash,
            world,
            physics,
            clock,
            rng,
            obs_spec,
            action_spec,
            obs,
            action_buf,
            events,
            agents,
            resources,
            dropoff,
            score,
            agent_rewards,
            done,
        } = fresh;
        self.physics.adopt_state(physics);
        self.config = config;
        self.config_hash = config_hash;
        self.world = world;
        self.clock = clock;
        self.rng = rng;
        self.obs_spec = obs_spec;
        self.action_spec = action_spec;
        self.obs = obs;
        self.action_buf = action_buf;
        self.events = events;
        self.agents = agents;
        self.resources = resources;
        self.dropoff = dropoff;
        self.score = score;
        self.agent_rewards = agent_rewards;
        self.done = done;
        Ok(())
    }

    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        Self::load_snapshot(bytes)
    }

    fn fork_in_memory(&self) -> Result<Self, CoreError> {
        Ok(Self {
            config: self.config,
            config_hash: self.config_hash,
            world: self.world.clone(),
            physics: self.physics.fork_in_memory(),
            clock: self.clock,
            rng: self.rng.clone(),
            obs_spec: self.obs_spec.clone(),
            action_spec: self.action_spec.clone(),
            obs: self.obs.clone(),
            action_buf: vec![0.0; self.action_buf.len()],
            events: Vec::new(),
            agents: self.agents.clone(),
            resources: self.resources.clone(),
            dropoff: self.dropoff,
            score: self.score,
            agent_rewards: vec![0.0; self.config.num_agents],
            done: self.done,
        })
    }

    fn restore_from(&mut self, source: &Self) -> Result<(), CoreError> {
        let Self {
            config,
            config_hash,
            world,
            physics,
            clock,
            rng,
            obs_spec,
            action_spec,
            obs,
            action_buf,
            events: _,
            agents,
            resources,
            dropoff,
            score,
            agent_rewards: _,
            done,
        } = source;
        self.config = *config;
        self.config_hash = *config_hash;
        self.world = world.clone();
        self.physics.restore_from(physics);
        self.clock = *clock;
        self.rng = rng.clone();
        self.obs_spec.clone_from(obs_spec);
        self.action_spec.clone_from(action_spec);
        self.obs.clone_from(obs);
        self.action_buf.clear();
        self.action_buf.resize(action_buf.len(), 0.0);
        self.events.clear();
        self.agents.clone_from(agents);
        self.resources.clone_from(resources);
        self.dropoff = *dropoff;
        self.score = *score;
        self.agent_rewards.clear();
        self.agent_rewards.resize(config.num_agents, 0.0);
        self.done = *done;
        Ok(())
    }
}

impl SimEnv for MultiAgentForage {
    fn kind(&self) -> &'static str {
        "multi_agent_forage"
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
        self.agents.clear();
        self.resources.clear();
        self.dropoff = None;
        self.score = None;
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
        let outcome = self.advance(action)?;
        Ok(outcome.with_hash(self.compute_hash()))
    }

    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError> {
        if self.done {
            return Err(EnvError::BadState(
                "forage episode has finished; reset before stepping".to_string(),
            ));
        }
        let agent_count = self.agents.len();
        self.action_spec
            .sanitize_into(action, &mut self.action_buf)?;
        self.events.clear();
        self.agent_rewards.resize(agent_count, 0.0);
        self.agent_rewards.fill(0.0);

        for index in 0..agent_count {
            let agent = self.agents[index];
            let state = self
                .physics
                .body_state(agent)
                .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
            let yaw = yaw_from_rotation(state.rotation);
            let forward = forward_from_yaw(yaw);
            let right = right_from_yaw(yaw);
            let forward_input = self.action_buf[index * 3];
            let strafe_input = self.action_buf[index * 3 + 1];
            let yaw_input = self.action_buf[index * 3 + 2];
            let force = [
                forward[0] * forward_input * AGENT_FORWARD_FORCE
                    + right[0] * strafe_input * AGENT_STRAFE_FORCE,
                0.0,
                forward[2] * forward_input * AGENT_FORWARD_FORCE
                    + right[2] * strafe_input * AGENT_STRAFE_FORCE,
            ];
            self.physics
                .add_force(agent, force)
                .map_err(Self::physics_error)?;
            self.physics
                .add_torque(agent, [0.0, yaw_input * AGENT_YAW_TORQUE, 0.0])
                .map_err(Self::physics_error)?;
        }

        self.clock.advance();
        self.physics.step().map_err(Self::physics_error)?;

        for event in self.physics.contact_events() {
            if event.sensor {
                // Sensor contacts are reported for every pair in canonical
                // (a, b) order, not only agent pairs.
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
            let both_agents = self.agents.contains(&event.a) && self.agents.contains(&event.b);
            if !both_agents {
                continue;
            }
            match event.kind {
                ContactKind::Started => {
                    if let Some(position) = self.agents.iter().position(|agent| *agent == event.a) {
                        self.agent_rewards[position] -= 0.05;
                    }
                    if let Some(position) = self.agents.iter().position(|agent| *agent == event.b) {
                        self.agent_rewards[position] -= 0.05;
                    }
                    self.events.push(SimEvent::Collision {
                        entity: event.a,
                        other: event.b,
                    });
                }
                ContactKind::Stopped => {
                    self.events.push(SimEvent::ContactStopped {
                        entity: event.a,
                        other: event.b,
                    });
                }
            }
        }

        let dropoff = *self
            .world
            .get::<DropSite>(self.dropoff_entity()?)
            .ok_or_else(|| EnvError::BadState("drop site missing".to_string()))?;
        let score_entity = self.score_entity()?;
        let pickup_radius =
            self.config.agent_radius + self.config.resource_radius + self.config.pickup_margin;

        for index in 0..agent_count {
            let agent = self.agents[index];
            let position = self
                .physics
                .translation(agent)
                .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
            let carrying = self.world.get::<Carrying>(agent).copied();
            if let Some(carrying) = carrying {
                let to_dropoff = [
                    dropoff.position[0] - position[0],
                    0.0,
                    dropoff.position[1] - position[2],
                ];
                let dropoff_distance =
                    (to_dropoff[0] * to_dropoff[0] + to_dropoff[2] * to_dropoff[2]).sqrt();
                if dropoff_distance <= dropoff.radius {
                    let resource = carrying.resource;
                    let _ = self.world.remove::<Carrying>(agent);
                    let _ = self.world.remove::<HeldBy>(resource);
                    self.physics
                        .set_enabled(resource, true)
                        .map_err(Self::physics_error)?;
                    let respawn = self.sample_resource_position(index);
                    self.physics
                        .teleport(resource, respawn, [0.0, 0.0, 0.0, 1.0])
                        .map_err(Self::physics_error)?;
                    let mut total = 0;
                    if let Some(score) = self.world.get_mut::<TeamScore>(score_entity) {
                        score.deposits = score.deposits.saturating_add(1);
                        total = score.deposits;
                    }
                    self.agent_rewards[index] += 5.0;
                    self.events.push(SimEvent::ResourceDeposited {
                        agent,
                        amount: 1.0,
                        team_total: total as f32,
                    });
                }
            } else {
                let mut best: Option<EntityId> = None;
                for (resource, _) in self.world.query::<ResourceTag>() {
                    if self.world.get::<HeldBy>(resource).is_some() {
                        continue;
                    }
                    if self.physics.is_enabled(resource) != Some(true) {
                        continue;
                    }
                    let Some(resource_position) = self.physics.translation(resource) else {
                        continue;
                    };
                    let gap = horizontal_distance(position, resource_position);
                    if gap > pickup_radius {
                        continue;
                    }
                    best = match best {
                        None => Some(resource),
                        Some(current) if resource < current => Some(resource),
                        Some(current) => Some(current),
                    };
                }
                if let Some(resource) = best {
                    self.world.insert(resource, HeldBy { agent })?;
                    self.world.insert(agent, Carrying { resource })?;
                    self.physics
                        .set_enabled(resource, false)
                        .map_err(Self::physics_error)?;
                    self.agent_rewards[index] += 1.0;
                    self.events.push(SimEvent::ResourceCollected {
                        agent,
                        resource,
                        amount: 1.0,
                    });
                }
            }
        }

        for reward in &self.agent_rewards {
            if !reward.is_finite() {
                return Err(EnvError::BadState(
                    "forage produced a non-finite agent reward".to_string(),
                ));
            }
        }
        let total_reward: f32 = self.agent_rewards.iter().sum();

        let deposits = self.team_deposits();
        let target = self
            .world
            .get::<TeamScore>(score_entity)
            .map(|score| score.target)
            .unwrap_or(self.config.target_deposits);
        let terminated = deposits >= target;
        let truncated = !terminated && self.clock.tick() >= self.config.max_episode_ticks;

        self.write_observation()?;
        if terminated || truncated {
            self.done = true;
            self.events.push(SimEvent::EpisodeEnded {
                terminated,
                truncated,
                tick: self.clock.tick(),
            });
        }
        Ok(AdvanceOutcome {
            tick: self.clock.tick(),
            reward: total_reward,
            terminated,
            truncated,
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

    fn is_done(&self) -> bool {
        self.done
    }

    fn agent_rewards(&self) -> Option<&[f32]> {
        Some(&self.agent_rewards)
    }

    fn entity_translation(&self, entity: EntityId) -> Option<[f32; 3]> {
        // Same source as `entity_descriptions`: the drop site has no body.
        if let Some(site) = self.world.get::<DropSite>(entity) {
            return Some([site.position[0], 0.0, site.position[1]]);
        }
        self.physics().translation(entity)
    }

    fn world_hash(&self) -> WorldHash {
        self.compute_hash()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scripted_actions(agent_count: usize, tick: u64) -> Vec<f32> {
        let mut actions = vec![0.0; agent_count * 3];
        for index in 0..agent_count {
            let t = tick as f32 + index as f32 * 1.7;
            actions[index * 3] = 0.7 * libm::sinf(t * 0.04);
            actions[index * 3 + 1] = 0.3 * libm::cosf(t * 0.03);
            actions[index * 3 + 2] = 0.4 * libm::sinf(t * 0.02);
        }
        actions
    }

    /// The role of every entity is hashed (P3-M2): relabelling one entity changes
    /// the world hash, and the hash returns when the label does.
    #[test]
    fn roles_are_hashed() {
        let mut forage = MultiAgentForage::new(ForageConfig::default()).unwrap();
        forage.reset(5).unwrap();
        let before = forage.compute_hash();
        let site = forage.dropoff_entity().unwrap();
        assert_eq!(forage.role_of(site), Some(RoleKind::DropSite));
        forage.world.insert(site, Role(RoleKind::Goal)).unwrap();
        assert_ne!(
            before,
            forage.compute_hash(),
            "a role change must change the hash"
        );
        forage.world.insert(site, Role(RoleKind::DropSite)).unwrap();
        assert_eq!(before, forage.compute_hash());
    }

    #[test]
    fn config_validation_is_enforced() {
        let config = ForageConfig {
            num_agents: 1,
            ..ForageConfig::default()
        };
        assert!(MultiAgentForage::new(config).is_err());
        let config = ForageConfig {
            num_agents: 9,
            ..ForageConfig::default()
        };
        assert!(MultiAgentForage::new(config).is_err());
        let config = ForageConfig {
            dropoff_radius: 0.0,
            ..ForageConfig::default()
        };
        assert!(MultiAgentForage::new(config).is_err());
    }

    #[test]
    fn reset_observation_matches_spec_for_two_and_eight_agents() {
        for agents in [2usize, 8] {
            let config = ForageConfig {
                num_agents: agents,
                num_resources: 10,
                ..ForageConfig::default()
            };
            let mut env = MultiAgentForage::new(config).unwrap();
            env.reset(9).unwrap();
            assert_eq!(env.observation().len(), agents * OBS_PER_AGENT);
            assert!(env.observation().iter().all(|value| value.is_finite()));
            assert_eq!(env.action_spec().dim, agents * 3);
            assert_eq!(env.agent_rewards().len(), agents);
        }
    }

    #[test]
    fn thousand_tick_soak_is_deterministic_and_finite() {
        let mut first = MultiAgentForage::new(ForageConfig::default()).unwrap();
        let mut second = MultiAgentForage::new(ForageConfig::default()).unwrap();
        first.reset(21).unwrap();
        second.reset(21).unwrap();
        let agents = first.num_agents();
        for tick in 0..1_000 {
            let actions = scripted_actions(agents, tick);
            let a = first.step(&actions).unwrap();
            let b = second.step(&actions).unwrap();
            assert_eq!(a.world_hash, b.world_hash, "diverged at tick {tick}");
            assert!(a.reward.is_finite());
            assert!(first.observation().iter().all(|value| value.is_finite()));
            if a.terminated || a.truncated {
                break;
            }
        }
    }

    #[test]
    fn pickup_then_deposit_updates_team_score() {
        let mut env = MultiAgentForage::new(ForageConfig::default()).unwrap();
        env.reset(4).unwrap();
        let agent = env.agents[0];
        let resource = env.resources[0];
        let resource_position = env.physics.translation(resource).unwrap();
        env.physics
            .teleport(agent, resource_position, [0.0, 0.0, 0.0, 1.0])
            .unwrap();
        let actions = vec![0.0; env.num_agents() * 3];
        let outcome = env.step(&actions).unwrap();
        assert!(outcome.reward > 0.0);
        assert!(env.world.get::<Carrying>(agent).is_some());
        assert!(env.world.get::<HeldBy>(resource).is_some());

        let dropoff = env.world.get::<DropSite>(env.dropoff.unwrap()).unwrap();
        let drop_position = [dropoff.position[0], 0.9, dropoff.position[1]];
        env.physics
            .teleport(agent, drop_position, [0.0, 0.0, 0.0, 1.0])
            .unwrap();
        let outcome = env.step(&actions).unwrap();
        assert!(outcome.reward >= 5.0);
        assert!(env.world.get::<Carrying>(agent).is_none());
        assert_eq!(env.team_deposits(), 1);
        assert!(env.world.get::<HeldBy>(resource).is_none());
    }

    #[test]
    fn rollback_replay_is_bit_exact() {
        let mut env = MultiAgentForage::new(ForageConfig::default()).unwrap();
        env.reset(13).unwrap();
        let agents = env.num_agents();
        for tick in 0..240 {
            let _ = env.step(&scripted_actions(agents, tick)).unwrap();
        }
        let snapshot = env.snapshot().unwrap();
        for tick in 240..320 {
            let _ = env.step(&scripted_actions(agents, tick)).unwrap();
        }
        let expected = env.world_hash();
        env.restore(&snapshot).unwrap();
        for tick in 240..320 {
            let _ = env.step(&scripted_actions(agents, tick)).unwrap();
        }
        assert_eq!(env.world_hash(), expected);
    }

    #[test]
    fn step_after_termination_is_rejected() {
        let mut env = MultiAgentForage::new(ForageConfig::default()).unwrap();
        env.reset(2).unwrap();
        let agent = env.agents[0];
        let resource = env.resources[0];
        let resource_position = env.physics.translation(resource).unwrap();
        env.physics
            .teleport(agent, resource_position, [0.0, 0.0, 0.0, 1.0])
            .unwrap();
        let actions = vec![0.0; env.num_agents() * 3];
        let _ = env.step(&actions).unwrap();
        let dropoff = env.world.get::<DropSite>(env.dropoff.unwrap()).unwrap();
        env.physics
            .teleport(
                agent,
                [dropoff.position[0], 0.9, dropoff.position[1]],
                [0.0, 0.0, 0.0, 1.0],
            )
            .unwrap();
        if let Some(score) = env.world.get_mut::<TeamScore>(env.score.unwrap()) {
            score.target = 1;
        }
        let outcome = env.step(&actions).unwrap();
        assert!(outcome.terminated);
        assert!(matches!(env.step(&actions), Err(EnvError::BadState(_))));
    }
}
