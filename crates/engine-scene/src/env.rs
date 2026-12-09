//! `SceneEnv`: the generic SimEnv built from a validated `SceneSpec` on
//! top of `SimCore`. All buffers are preallocated in `new`; reset rebuilds
//! the scene from the (already parsed) spec. The spec hash is the core's
//! config hash, so every numeric spec leaf feeds the world hash (D16).

use engine_core::{
    ActionSpec, AdvanceOutcome, CanonicalReader, CoreError, EntityId, EnvError, ObservationSpec,
    SimEnv, SimEvent, Snapshotable, StepOutcome, World, WorldHash,
};
use engine_envs::arena::{Agent as ArenaAgent, DistanceState, Goal as ArenaGoal};
use engine_envs::core::SimCore;
use engine_envs::describe::Role;
use engine_physics::PhysicsWorld;
use engine_snapshot::envelope::WorldSnapshot;

use crate::build;
use crate::canonical::spec_hash;
use crate::spec::{RoleSpec, SceneSpec};
use crate::terms::{controller, horizontal_distance, observation};
use crate::validate::validate;

/// The generic scene environment.
pub struct SceneEnv {
    pub(crate) spec: SceneSpec,
    pub(crate) core: SimCore,
    pub(crate) obs_spec: ObservationSpec,
    pub(crate) action_spec: ActionSpec,
    pub(crate) obs: Vec<f32>,
    pub(crate) action_buf: Vec<f32>,
    pub(crate) events: Vec<SimEvent>,
    /// Agent entities in spec order.
    pub(crate) agents: Vec<EntityId>,
    /// Every spawned/readable entity in build order (entity id order).
    pub(crate) role_entities: Vec<(RoleSpec, EntityId)>,
    /// Previous horizontal distance per agent per reward term (only
    /// `DistancePotential` entries are meaningful).
    pub(crate) prev_distances: Vec<Vec<f32>>,
    pub(crate) lidar_dirs: Vec<[f32; 3]>,
    pub(crate) lidar_dist: Vec<f32>,
    // Per-tick scratch (preallocated; the allocation budget counts these).
    pub(crate) positions_buf: Vec<[f32; 3]>,
    pub(crate) collided_buf: Vec<bool>,
    pub(crate) reached_buf: Vec<Option<EntityId>>,
    pub(crate) contacts_buf: Vec<engine_physics::ContactEvent>,
    /// First entity per reward/observation term target, resolved at build
    /// (avoids per-tick role scans).
    pub(crate) reward_targets: Vec<Option<EntityId>>,
    pub(crate) obs_targets: Vec<Option<EntityId>>,
    pub(crate) first_potential_term: Option<usize>,
}

impl SceneEnv {
    /// Validates `spec`, derives the spec hash and preallocates buffers.
    /// Parsing happens once here (the factory), never per reset.
    pub fn new(spec: SceneSpec) -> Result<Self, EnvError> {
        validate(&spec).map_err(|error| EnvError::Config(error.to_string()))?;
        let obs_spec = observation::observation_spec_for(&spec)?;
        let action_spec = observation::action_spec_for(&spec)?;
        let config_hash = spec_hash(&spec);
        let max_rays = spec
            .observations
            .iter()
            .map(|term| match term {
                crate::spec::ObservationTerm::LidarRings { rays, .. } => *rays as usize,
                _ => 0,
            })
            .max()
            .unwrap_or(0);
        let agent_count = spec.agents.len();
        let reward_count = spec.rewards.len();
        let observation_count = spec.observations.len();
        let first_potential_term = spec
            .rewards
            .iter()
            .position(|term| matches!(term, crate::spec::RewardTerm::DistancePotential { .. }));
        Ok(Self {
            obs: vec![0.0; obs_spec.dim],
            action_buf: vec![0.0; action_spec.dim],
            core: SimCore::new(Self::fresh_world(&spec), 0, config_hash)?,
            spec,
            obs_spec,
            action_spec,
            events: Vec::new(),
            agents: Vec::new(),
            role_entities: Vec::new(),
            prev_distances: Vec::new(),
            lidar_dirs: vec![[0.0; 3]; max_rays],
            lidar_dist: vec![0.0; max_rays],
            positions_buf: vec![[0.0; 3]; agent_count],
            collided_buf: vec![false; agent_count],
            reached_buf: vec![None; agent_count],
            contacts_buf: Vec::new(),
            reward_targets: vec![None; reward_count],
            obs_targets: vec![None; observation_count],
            first_potential_term,
        })
    }

    /// Registers the component set for `spec`: the arena components every
    /// scene builds on (identical names/encodings, so a scene matching the
    /// arena layout hashes its ECS world identically), plus forage
    /// resource/drop-site components when the spec uses those roles.
    pub(crate) fn fresh_world(spec: &SceneSpec) -> World {
        crate::build::fresh_world_for(spec)
    }

    pub fn spec(&self) -> &SceneSpec {
        &self.spec
    }

    /// The physics world, for diagnostics and parity checks.
    pub fn physics(&self) -> &PhysicsWorld {
        &self.core.physics
    }

    pub(crate) fn compute_hash(&self) -> WorldHash {
        self.core.compute_hash()
    }

    /// First built entity with `role`, in build order.
    pub(crate) fn first_of_role(&self, role: RoleSpec) -> Option<EntityId> {
        self.role_entities
            .iter()
            .find(|(candidate, _)| *candidate == role)
            .map(|(_, entity)| *entity)
    }

    /// Marker position for Goal/DropSite entities, else the body translation.
    pub(crate) fn entity_position(&self, entity: EntityId) -> Option<[f32; 3]> {
        if let Some(goal) = self.core.world.get::<ArenaGoal>(entity) {
            return Some(goal.position);
        }
        if let Some(site) = self.core.world.get::<engine_envs::forage::DropSite>(entity) {
            return Some([site.position[0], 0.0, site.position[1]]);
        }
        self.core.physics.translation(entity)
    }

    /// Marker radius of a Goal/DropSite entity (0 for other entities).
    pub(crate) fn marker_radius(&self, entity: EntityId) -> f32 {
        if let Some(goal) = self.core.world.get::<ArenaGoal>(entity) {
            return goal.radius;
        }
        if let Some(site) = self.core.world.get::<engine_envs::forage::DropSite>(entity) {
            return site.radius;
        }
        0.0
    }

    fn require_agent_entity(&self, agent_index: usize) -> Result<EntityId, EnvError> {
        self.agents
            .get(agent_index)
            .copied()
            .ok_or_else(|| EnvError::BadState("scene has no such agent (not reset?)".to_string()))
    }

    fn write_observation(&mut self) -> Result<(), EnvError> {
        let agent = self.require_agent_entity(0)?;
        let state = self
            .core
            .physics
            .body_state(agent)
            .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
        let pos = state.translation;
        let half = self.spec.room.half_extent;
        let yaw = crate::terms::yaw_from_rotation(state.rotation);
        let mut cursor = 0usize;
        for (term_index, term) in self.spec.observations.iter().enumerate() {
            match term {
                crate::spec::ObservationTerm::LidarRings {
                    rays,
                    max_distance,
                    ring_elevation_step,
                    origin_height_offset,
                } => {
                    let rays = *rays as usize;
                    observation::lidar_dirs(
                        rays as u32,
                        yaw,
                        *ring_elevation_step,
                        &mut self.lidar_dirs,
                    );
                    let origin = [pos[0], pos[1] + origin_height_offset, pos[2]];
                    self.core
                        .physics
                        .lidar_distances(
                            origin,
                            &self.lidar_dirs[..rays],
                            *max_distance,
                            &mut self.lidar_dist[..rays],
                            Some(agent),
                        )
                        .map_err(engine_envs::core::physics_error)?;
                    for index in 0..rays {
                        self.obs[cursor + index] =
                            (self.lidar_dist[index] / max_distance).clamp(0.0, 1.0);
                    }
                    cursor += rays;
                }
                crate::spec::ObservationTerm::EgoPose => {
                    let ego = [
                        pos[0] / half,
                        pos[1],
                        pos[2] / half,
                        state.linvel[0],
                        state.linvel[1],
                        state.linvel[2],
                        libm::sinf(yaw),
                        libm::cosf(yaw),
                        state.angvel[1],
                    ];
                    self.obs[cursor..cursor + 9].copy_from_slice(&ego);
                    cursor += 9;
                }
                crate::spec::ObservationTerm::Linvel => {
                    self.obs[cursor..cursor + 3].copy_from_slice(&state.linvel);
                    cursor += 3;
                }
                crate::spec::ObservationTerm::YawSincos => {
                    self.obs[cursor] = libm::sinf(yaw);
                    self.obs[cursor + 1] = libm::cosf(yaw);
                    cursor += 2;
                }
                crate::spec::ObservationTerm::AngvelAxis { axis } => {
                    self.obs[cursor] = state.angvel[match axis {
                        crate::spec::AxisSpec::X => 0,
                        crate::spec::AxisSpec::Y => 1,
                        crate::spec::AxisSpec::Z => 2,
                    }];
                    cursor += 1;
                }
                crate::spec::ObservationTerm::RelativeVector { .. } => {
                    let target = self.obs_targets[term_index].ok_or_else(|| {
                        EnvError::BadState("observation target role not built".to_string())
                    })?;
                    let tpos = self.entity_position(target).ok_or_else(|| {
                        EnvError::BadState("observation target has no position".to_string())
                    })?;
                    let dx = tpos[0] - pos[0];
                    let dy = tpos[1] - pos[1];
                    let dz = tpos[2] - pos[2];
                    let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                    self.obs[cursor..cursor + 4].copy_from_slice(&[
                        dx / half,
                        dy / half,
                        dz / half,
                        distance / half,
                    ]);
                    cursor += 4;
                }
            }
        }
        self.obs_spec
            .validate(&self.obs)
            .map_err(|error| EnvError::BadState(error.to_string()))?;
        Ok(())
    }

    fn load_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        let snapshot =
            WorldSnapshot::decode(bytes).map_err(|error| CoreError::Snapshot(error.to_string()))?;
        Self::load_opened(&snapshot)
    }

    /// Builds from an envelope whose checksum was already verified. The
    /// payload header embeds the spec JSON (see `snapshot`), so the env
    /// type is recovered from the spec itself.
    pub(crate) fn load_opened(snapshot: &WorldSnapshot) -> Result<Self, CoreError> {
        let mut peek = CanonicalReader::new(&snapshot.payload);
        let version = peek.read_u8()?;
        if version != engine_envs::util::PAYLOAD_VERSION {
            return Err(CoreError::Snapshot(format!(
                "unsupported env payload version {version}"
            )));
        }
        let tag = peek.read_str()?;
        if !tag.starts_with("scene:") {
            return Err(CoreError::Snapshot(format!(
                "snapshot tag {tag} is not a scene env"
            )));
        }
        let decoded = SimCore::decode_snapshot(
            &snapshot.payload,
            tag,
            |reader| {
                let bytes = reader.read_bytes()?;
                serde_json::from_slice::<SceneSpec>(bytes)
                    .map_err(|error| CoreError::Snapshot(error.to_string()))
            },
            // A scene runs at its own timestep, fixed by its spec.
            |spec| spec.dt,
        )?;
        let mut env = Self::new(decoded.config.clone())
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        env.core.install_decoded(decoded)?;
        env.events.clear();
        // Reconstruct build-order lists from the restored world: entity ids
        // were allocated in build order, agents carry their index.
        let mut indexed: Vec<(u8, EntityId)> = env
            .core
            .world
            .query::<ArenaAgent>()
            .map(|(entity, agent)| (agent.index, entity))
            .collect();
        indexed.sort_unstable();
        env.agents = indexed.into_iter().map(|(_, entity)| entity).collect();
        env.role_entities.clear();
        for entity in env.core.world.entities() {
            if let Some(role) = env.core.world.get::<Role>(entity) {
                if let Some(spec_role) = RoleSpec::parse(role.0.label()) {
                    env.role_entities.push((spec_role, entity));
                }
            }
        }
        env.refresh_targets();
        env.init_prev_distances_from_world();
        env.core.check_hash(snapshot.world_hash, "scene")?;
        env.write_observation()
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        Ok(env)
    }

    /// Resolves per-term target entities (called at build/load end).
    pub(crate) fn refresh_targets(&mut self) {
        for (index, term) in self.spec.rewards.iter().enumerate() {
            self.reward_targets[index] = match term {
                crate::spec::RewardTerm::DistancePotential { target_role, .. } => {
                    self.first_of_role(*target_role)
                }
                _ => None,
            };
        }
        for (index, term) in self.spec.observations.iter().enumerate() {
            self.obs_targets[index] = match term {
                crate::spec::ObservationTerm::RelativeVector { target_role } => {
                    self.first_of_role(*target_role)
                }
                _ => None,
            };
        }
    }

    /// Previous distances after a restore: the persisted `DistanceState`
    /// for the first potential term, the current distance for any others.
    fn init_prev_distances_from_world(&mut self) {
        let term_count = self.spec.rewards.len();
        self.prev_distances = vec![vec![0.0; term_count]; self.agents.len()];
        let first_potential = self
            .spec
            .rewards
            .iter()
            .position(|term| matches!(term, crate::spec::RewardTerm::DistancePotential { .. }));
        for (agent_index, agent) in self.agents.iter().enumerate() {
            for (term_index, term) in self.spec.rewards.iter().enumerate() {
                if let crate::spec::RewardTerm::DistancePotential { target_role, .. } = term {
                    let current = self
                        .first_of_role(*target_role)
                        .and_then(|target| {
                            Some((
                                self.core.physics.translation(*agent)?,
                                self.entity_position(target)?,
                            ))
                        })
                        .map_or(0.0, |(pos, tpos)| horizontal_distance(pos, tpos));
                    self.prev_distances[agent_index][term_index] = current;
                    if Some(term_index) == first_potential {
                        if let Some(state) = self.core.world.get::<DistanceState>(*agent) {
                            self.prev_distances[agent_index][term_index] = state.previous;
                        }
                    }
                }
            }
        }
    }
}

impl SimEnv for SceneEnv {
    fn kind(&self) -> &'static str {
        "scene"
    }

    engine_envs::shared_simenv_getters!();

    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        // SimCore::reset but at the spec's own dt/gravity (the spec fully
        // determines the tick; SimCore's fixed pair is the arena default).
        self.core.world = Self::fresh_world(&self.spec);
        self.core.physics = PhysicsWorld::new(self.spec.dt, self.spec.gravity)
            .map_err(engine_envs::core::physics_error)?;
        self.core.clock = engine_core::SimClock::new(self.spec.dt)?;
        self.core.rng.reseed_u64(seed);
        self.core.done = false;
        self.events.clear();
        self.agents.clear();
        self.role_entities.clear();
        build::build_scene(self)?;
        self.refresh_targets();
        self.init_prev_distances_from_world();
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
                "scene episode has finished; reset before stepping".to_string(),
            ));
        }
        self.action_spec
            .sanitize_into(action, &mut self.action_buf)?;
        self.events.clear();
        for (index, agent) in self.agents.iter().enumerate() {
            let state = self
                .core
                .physics
                .body_state(*agent)
                .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
            let (force, torque) = controller::apply_controller(
                &self.spec.agents[index].controller,
                &state,
                &self.action_buf[index * 3..index * 3 + 3],
            );
            self.core
                .physics
                .add_force(*agent, force)
                .map_err(engine_envs::core::physics_error)?;
            self.core
                .physics
                .add_torque(*agent, torque)
                .map_err(engine_envs::core::physics_error)?;
        }
        self.core.clock.advance();
        self.core
            .physics
            .step()
            .map_err(engine_envs::core::physics_error)?;

        // Contacts (arena-parity translation; collided flags per agent).
        self.collided_buf.fill(false);
        self.contacts_buf.clear();
        self.contacts_buf
            .extend_from_slice(self.core.physics.contact_events());
        for index in 0..self.contacts_buf.len() {
            let event = &self.contacts_buf[index];
            if event.sensor {
                self.events.push(match event.kind {
                    engine_physics::ContactKind::Started => SimEvent::SensorEnter {
                        entity: event.a,
                        other: event.b,
                    },
                    engine_physics::ContactKind::Stopped => SimEvent::SensorExit {
                        entity: event.a,
                        other: event.b,
                    },
                });
                continue;
            }
            for (index, agent) in self.agents.iter().enumerate() {
                let other = if event.a == *agent {
                    Some(event.b)
                } else if event.b == *agent {
                    Some(event.a)
                } else {
                    None
                };
                if let Some(other) = other {
                    match event.kind {
                        engine_physics::ContactKind::Started => {
                            self.collided_buf[index] = true;
                            self.events.push(SimEvent::Collision {
                                entity: *agent,
                                other,
                            });
                        }
                        engine_physics::ContactKind::Stopped => {
                            self.events.push(SimEvent::ContactStopped {
                                entity: *agent,
                                other,
                            });
                        }
                    }
                }
            }
        }

        // Positions and distances after the tick (arena computes these
        // after contact translation, before reward).
        self.positions_buf.clear();
        for agent in &self.agents {
            self.positions_buf.push(
                self.core
                    .physics
                    .translation(*agent)
                    .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?,
            );
        }
        // Within-distance firings per agent (for ReachBonus + termination).
        self.reached_buf.fill(None);
        for term in &self.spec.terminations {
            if let crate::spec::TerminationTerm::WithinDistance {
                target_role,
                margin,
            } = term
            {
                let Some(target) = self.first_of_role(*target_role) else {
                    continue;
                };
                let (Some(tpos), threshold) = (
                    self.entity_position(target),
                    self.marker_radius(target) + margin,
                ) else {
                    continue;
                };
                for (index, pos) in self.positions_buf.iter().enumerate() {
                    if horizontal_distance(*pos, tpos) <= threshold {
                        self.reached_buf[index] = Some(target);
                    }
                }
            }
        }

        // Reward fold in term order, per agent in order.
        let mut reward = 0.0f32;
        for (index, pos) in self.positions_buf.iter().enumerate() {
            for (term_index, term) in self.spec.rewards.iter().enumerate() {
                match term {
                    crate::spec::RewardTerm::DistancePotential { target_role, scale } => {
                        let target = self.first_of_role(*target_role).ok_or_else(|| {
                            EnvError::BadState("reward target role not built".to_string())
                        })?;
                        let tpos = self.entity_position(target).ok_or_else(|| {
                            EnvError::BadState("reward target has no position".to_string())
                        })?;
                        let distance = horizontal_distance(*pos, tpos);
                        let previous = self.prev_distances[index][term_index];
                        reward += (previous - distance) * scale;
                    }
                    crate::spec::RewardTerm::PerTick { reward: amount } => {
                        reward += amount;
                    }
                    crate::spec::RewardTerm::ContactPenalty { amount } => {
                        if self.collided_buf[index] {
                            reward += amount;
                        }
                    }
                    crate::spec::RewardTerm::ReachBonus { amount } => {
                        if self.reached_buf[index].is_some() {
                            reward += amount;
                        }
                    }
                }
            }
        }
        // Previous-distance updates (struct state + the persisted
        // DistanceState component for the first potential term), then the
        // GoalReached events (arena order: after contacts, before the
        // episode-ended event).
        for (index, pos) in self.positions_buf.iter().enumerate() {
            for (term_index, term) in self.spec.rewards.iter().enumerate() {
                if let crate::spec::RewardTerm::DistancePotential { .. } = term {
                    if let Some(target) = self.reward_targets[term_index] {
                        if let Some(tpos) = self.entity_position(target) {
                            let distance = horizontal_distance(*pos, tpos);
                            self.prev_distances[index][term_index] = distance;
                            let is_first_potential =
                                self.spec.rewards.iter().position(|candidate| {
                                    matches!(
                                        candidate,
                                        crate::spec::RewardTerm::DistancePotential { .. }
                                    )
                                }) == Some(term_index);
                            if is_first_potential {
                                if let Some(state) =
                                    self.core.world.get_mut::<DistanceState>(self.agents[index])
                                {
                                    state.previous = distance;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(target) = self.reached_buf[index] {
                self.events.push(SimEvent::GoalReached {
                    entity: self.agents[index],
                    target,
                });
            }
        }
        if !reward.is_finite() {
            return Err(EnvError::BadState(
                "scene produced a non-finite reward".to_string(),
            ));
        }

        // Terminations: WithinDistance terminates; tick/height truncate
        // (termination wins, mirroring the arena).
        let mut terminated = false;
        let mut truncated = false;
        for term in &self.spec.terminations {
            match term {
                crate::spec::TerminationTerm::WithinDistance { .. } => {
                    if self.reached_buf.iter().any(|target| target.is_some()) {
                        terminated = true;
                    }
                }
                crate::spec::TerminationTerm::TickLimit { ticks } => {
                    if self.core.clock.tick() >= *ticks {
                        truncated = true;
                    }
                }
                crate::spec::TerminationTerm::BelowHeight { height } => {
                    if self.positions_buf.iter().any(|pos| pos[1] < *height) {
                        truncated = true;
                    }
                }
            }
        }
        if terminated {
            truncated = false;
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
        self.entity_position(entity)
    }
}

impl SceneEnv {
    fn seal_tag(&self) -> String {
        format!("scene:{}", self.spec.name)
    }
}

impl Snapshotable for SceneEnv {
    fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
        let tag = self.seal_tag();
        let spec_bytes = serde_json::to_vec(&self.spec)
            .map_err(|error| CoreError::Snapshot(error.to_string()))?;
        self.core
            .seal_snapshot(&tag, |writer| writer.write_bytes(&spec_bytes))
    }

    /// Transactional: decoded into a detached env first (see load_opened).
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let fresh = Self::load_snapshot(bytes)?;
        let Self {
            spec,
            core,
            obs_spec,
            action_spec,
            obs,
            action_buf,
            events,
            agents,
            role_entities,
            prev_distances,
            lidar_dirs,
            lidar_dist,
            positions_buf,
            collided_buf,
            reached_buf,
            contacts_buf,
            reward_targets,
            obs_targets,
            first_potential_term,
        } = fresh;
        self.core.adopt(core);
        self.spec = spec;
        self.obs_spec = obs_spec;
        self.action_spec = action_spec;
        self.obs = obs;
        self.action_buf = action_buf;
        self.events = events;
        self.agents = agents;
        self.role_entities = role_entities;
        self.prev_distances = prev_distances;
        self.lidar_dirs = lidar_dirs;
        self.lidar_dist = lidar_dist;
        self.positions_buf = positions_buf;
        self.collided_buf = collided_buf;
        self.reached_buf = reached_buf;
        self.contacts_buf = contacts_buf;
        self.reward_targets = reward_targets;
        self.obs_targets = obs_targets;
        self.first_potential_term = first_potential_term;
        Ok(())
    }

    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        Self::load_snapshot(bytes)
    }

    fn fork_in_memory(&self) -> Result<Self, CoreError> {
        Ok(Self {
            spec: self.spec.clone(),
            core: self.core.fork_in_memory()?,
            obs_spec: self.obs_spec.clone(),
            action_spec: self.action_spec.clone(),
            obs: self.obs.clone(),
            action_buf: vec![0.0; self.action_buf.len()],
            events: Vec::new(),
            agents: self.agents.clone(),
            role_entities: self.role_entities.clone(),
            prev_distances: self.prev_distances.clone(),
            lidar_dirs: self.lidar_dirs.clone(),
            lidar_dist: self.lidar_dist.clone(),
            positions_buf: self.positions_buf.clone(),
            collided_buf: self.collided_buf.clone(),
            reached_buf: self.reached_buf.clone(),
            contacts_buf: self.contacts_buf.clone(),
            reward_targets: self.reward_targets.clone(),
            obs_targets: self.obs_targets.clone(),
            first_potential_term: self.first_potential_term,
        })
    }

    fn restore_from(&mut self, source: &Self) -> Result<(), CoreError> {
        self.spec = source.spec.clone();
        self.core.restore_from(&source.core);
        self.obs_spec.clone_from(&source.obs_spec);
        self.action_spec.clone_from(&source.action_spec);
        self.obs.clone_from(&source.obs);
        self.action_buf.clear();
        self.action_buf.resize(source.action_buf.len(), 0.0);
        self.events.clear();
        self.agents.clone_from(&source.agents);
        self.role_entities.clone_from(&source.role_entities);
        self.prev_distances.clone_from(&source.prev_distances);
        self.lidar_dirs.clone_from(&source.lidar_dirs);
        self.lidar_dist.clone_from(&source.lidar_dist);
        self.positions_buf.clone_from(&source.positions_buf);
        self.collided_buf.clone_from(&source.collided_buf);
        self.reached_buf.clone_from(&source.reached_buf);
        self.contacts_buf.clone_from(&source.contacts_buf);
        self.reward_targets.clone_from(&source.reward_targets);
        self.obs_targets.clone_from(&source.obs_targets);
        self.first_potential_term = source.first_potential_term;
        Ok(())
    }
}
