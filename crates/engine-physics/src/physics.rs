//! Deterministic Rapier 3D wrapper.
//!
//! Design notes:
//!
//! - Bodies are addressed by canonical [`EntityId`], stored in the collider's
//!   `user_data` so raycasts and contact events map back without any hash-map
//!   lookup or pointer identity.
//! - Sleeping is disabled everywhere. Sleep/wake transitions are the easiest
//!   source of hidden state in a physics engine and a fixed-timestep agent
//!   simulation gains nothing from them.
//! - Snapshots serialise the full Rapier world state (bodies, colliders,
//!   islands, broad phase, narrow phase) with bincode and wrap it in the
//!   canonical writer so corruption is caught before it reaches the solver.
//! - The world hash is computed from canonical body descriptors in entity
//!   order, never from Rapier's internal memory layout.

use std::collections::BTreeMap;
use std::sync::Mutex;

use engine_core::{CanonicalHasher, CanonicalReader, CanonicalWriter, CoreError, EntityId};
use rapier3d::parry::query::{intersection_test, RayCast, RayIntersection};
use rapier3d::parry::shape::{Ball, Capsule, Shape};
use rapier3d::prelude::PhysicsWorld as RapierWorld;
use rapier3d::prelude::*;

/// Binary layout version of a physics snapshot payload.
pub const SNAPSHOT_VERSION: u8 = 1;

/// One rigid-body description used to build the scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyDesc {
    pub entity: EntityId,
    pub kind: BodyKind,
    pub shape: ColliderShape,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub linvel: [f32; 3],
    pub angvel: [f32; 3],
    pub friction: f32,
    pub restitution: f32,
    pub density: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub sensor: bool,
    pub semantic: u16,
    /// Locks rotation around X and Z so an agent can only yaw.
    pub lock_rotation_xz: bool,
}

impl BodyDesc {
    pub fn new(entity: EntityId, kind: BodyKind, shape: ColliderShape) -> Self {
        Self {
            entity,
            kind,
            shape,
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            linvel: [0.0; 3],
            angvel: [0.0; 3],
            friction: 0.6,
            restitution: 0.0,
            density: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            sensor: false,
            semantic: 0,
            lock_rotation_xz: false,
        }
    }

    pub fn at(mut self, translation: [f32; 3]) -> Self {
        self.translation = translation;
        self
    }

    pub fn with_linvel(mut self, linvel: [f32; 3]) -> Self {
        self.linvel = linvel;
        self
    }

    pub fn with_semantic(mut self, semantic: u16) -> Self {
        self.semantic = semantic;
        self
    }

    pub fn as_sensor(mut self, sensor: bool) -> Self {
        self.sensor = sensor;
        self
    }

    pub fn with_damping(mut self, linear: f32, angular: f32) -> Self {
        self.linear_damping = linear;
        self.angular_damping = angular;
        self
    }

    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }
}

/// Rigid body kind. Kinematic bodies are intentionally unsupported: scripted
/// motion is expressed as forces or explicit pose writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Fixed,
    Dynamic,
}

impl BodyKind {
    pub fn tag(self) -> u8 {
        match self {
            Self::Fixed => 0,
            Self::Dynamic => 1,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Dynamic => "dynamic",
        }
    }
}

/// Collider shapes supported by the engine. Kept intentionally tiny and
/// exactly serialisable so the physics scene has a canonical description.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColliderShape {
    Cuboid { half_extents: [f32; 3] },
    Ball { radius: f32 },
    CapsuleY { half_height: f32, radius: f32 },
}

impl ColliderShape {
    pub fn cuboid(hx: f32, hy: f32, hz: f32) -> Self {
        Self::Cuboid {
            half_extents: [hx, hy, hz],
        }
    }

    pub fn ball(radius: f32) -> Self {
        Self::Ball { radius }
    }

    pub fn capsule_y(half_height: f32, radius: f32) -> Self {
        Self::CapsuleY {
            half_height,
            radius,
        }
    }

    fn is_valid(self) -> bool {
        match self {
            Self::Cuboid { half_extents } => half_extents
                .iter()
                .all(|value| value.is_finite() && *value > 0.0),
            Self::Ball { radius } => radius.is_finite() && radius > 0.0,
            Self::CapsuleY {
                half_height,
                radius,
            } => {
                half_height.is_finite() && half_height >= 0.0 && radius.is_finite() && radius > 0.0
            }
        }
    }
}

/// Result of a single ray cast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub entity: EntityId,
    pub semantic: u16,
    pub distance: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
}

/// A contact that started during the last step, sorted by entity pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ContactEvent {
    pub a: EntityId,
    pub b: EntityId,
    pub sensor: bool,
}

/// Public view of one body's kind and collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyInfo {
    pub kind: BodyKind,
    pub shape: ColliderShape,
    pub sensor: bool,
    pub semantic: u16,
}

/// Kinematic state of one body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyState {
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub linvel: [f32; 3],
    pub angvel: [f32; 3],
}

struct BodyRecord {
    body: RigidBodyHandle,
    collider: ColliderHandle,
    kind: BodyKind,
    shape: ColliderShape,
    sensor: bool,
    semantic: u16,
}

impl BodyRecord {
    fn info(&self) -> BodyInfo {
        BodyInfo {
            kind: self.kind,
            shape: self.shape,
            sensor: self.sensor,
            semantic: self.semantic,
        }
    }
}

/// Deterministic rigid-body world.
pub struct PhysicsWorld {
    inner: RapierWorld,
    records: BTreeMap<EntityId, BodyRecord>,
    dt: f32,
    events: Vec<ContactEvent>,
    /// False until the first `step` builds the broad-phase. Before then,
    /// raycasts use direct per-collider shape casts (the broad phase is empty).
    queries_ready: bool,
}

impl PhysicsWorld {
    /// Creates an empty world. `dt_seconds` is fixed for the world's lifetime.
    pub fn new(dt_seconds: f32, gravity: [f32; 3]) -> Result<Self, PhysicsError> {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return Err(PhysicsError::InvalidTimestep(dt_seconds));
        }
        if !gravity.iter().all(|value| value.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "gravity must be finite".to_string(),
            ));
        }
        let mut inner = RapierWorld::default();
        inner.integration_parameters.dt = dt_seconds;
        inner.gravity = Vector::new(gravity[0], gravity[1], gravity[2]);
        Ok(Self {
            inner,
            records: BTreeMap::new(),
            dt: dt_seconds,
            events: Vec::new(),
            queries_ready: false,
        })
    }

    pub fn dt_seconds(&self) -> f32 {
        self.dt
    }

    pub fn gravity(&self) -> [f32; 3] {
        [
            self.inner.gravity.x,
            self.inner.gravity.y,
            self.inner.gravity.z,
        ]
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn entities(&self) -> impl Iterator<Item = EntityId> + '_ {
        self.records.keys().copied()
    }

    /// True when both the body and its collider are enabled, so spatial
    /// queries and overlap tests should see this record.
    fn record_queryable(&self, record: &BodyRecord) -> bool {
        self.inner
            .bodies
            .get(record.body)
            .is_some_and(|body| body.is_enabled())
            && self
                .inner
                .colliders
                .get(record.collider)
                .is_some_and(|collider| collider.is_enabled())
    }

    pub fn body_info(&self, entity: EntityId) -> Option<BodyInfo> {
        self.records.get(&entity).map(BodyRecord::info)
    }

    pub fn entity_for_collider(&self, handle: ColliderHandle) -> Option<EntityId> {
        let collider = self.inner.colliders.get(handle)?;
        unpack_user_data(collider.user_data).map(|(entity, _)| entity)
    }

    pub fn entity_for_body(&self, handle: RigidBodyHandle) -> Option<EntityId> {
        let body = self.inner.bodies.get(handle)?;
        unpack_user_data(body.user_data).map(|(entity, _)| entity)
    }

    pub fn body_state(&self, entity: EntityId) -> Option<BodyState> {
        let record = self.records.get(&entity)?;
        let body = self.inner.bodies.get(record.body)?;
        let rotation = body.rotation();
        Some(BodyState {
            translation: vector_to_array(body.translation()),
            rotation: [rotation.x, rotation.y, rotation.z, rotation.w],
            linvel: vector_to_array(body.linvel()),
            angvel: vector_to_array(body.angvel()),
        })
    }

    pub fn translation(&self, entity: EntityId) -> Option<[f32; 3]> {
        let record = self.records.get(&entity)?;
        let body = self.inner.bodies.get(record.body)?;
        Some(vector_to_array(body.translation()))
    }

    pub fn rotation(&self, entity: EntityId) -> Option<[f32; 4]> {
        let record = self.records.get(&entity)?;
        let body = self.inner.bodies.get(record.body)?;
        let rotation = body.rotation();
        Some([rotation.x, rotation.y, rotation.z, rotation.w])
    }

    pub fn linvel(&self, entity: EntityId) -> Option<[f32; 3]> {
        let record = self.records.get(&entity)?;
        let body = self.inner.bodies.get(record.body)?;
        Some(vector_to_array(body.linvel()))
    }

    pub fn angvel(&self, entity: EntityId) -> Option<[f32; 3]> {
        let record = self.records.get(&entity)?;
        let body = self.inner.bodies.get(record.body)?;
        Some(vector_to_array(body.angvel()))
    }

    /// Inserts a body and its single collider.
    pub fn insert_body(&mut self, desc: BodyDesc) -> Result<(), PhysicsError> {
        self.queries_ready = false;
        if self.records.contains_key(&desc.entity) {
            return Err(PhysicsError::DuplicateBody(desc.entity));
        }
        if !desc.shape.is_valid() {
            return Err(PhysicsError::InvalidShape);
        }
        if !desc
            .translation
            .iter()
            .chain(desc.linvel.iter())
            .chain(desc.angvel.iter())
            .all(|value| value.is_finite())
        {
            return Err(PhysicsError::InvalidData(
                "body pose/velocity must be finite".to_string(),
            ));
        }
        let rotation = unit_quat(desc.rotation)?;

        let mut builder = match desc.kind {
            BodyKind::Fixed => RigidBodyBuilder::fixed(),
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
        };
        builder = builder
            .can_sleep(false)
            .pose(Pose::from_parts(
                Vector::new(
                    desc.translation[0],
                    desc.translation[1],
                    desc.translation[2],
                ),
                rotation,
            ))
            .linvel(Vector::new(desc.linvel[0], desc.linvel[1], desc.linvel[2]))
            .angvel(Vector::new(desc.angvel[0], desc.angvel[1], desc.angvel[2]))
            .linear_damping(desc.linear_damping.max(0.0))
            .angular_damping(desc.angular_damping.max(0.0))
            .user_data(pack_user_data(desc.entity, desc.semantic));
        if desc.lock_rotation_xz {
            builder = builder.enabled_rotations(false, true, false);
        }
        let body_handle = self.inner.bodies.insert(builder);

        let collider_builder = collider_builder(desc.shape)?
            .friction(desc.friction.max(0.0))
            .restitution(desc.restitution.clamp(0.0, 1.0))
            .density(desc.density.max(0.0001))
            .sensor(desc.sensor)
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .user_data(pack_user_data(desc.entity, desc.semantic));
        let collider_handle = self.inner.colliders.insert_with_parent(
            collider_builder,
            body_handle,
            &mut self.inner.bodies,
        );

        self.records.insert(
            desc.entity,
            BodyRecord {
                body: body_handle,
                collider: collider_handle,
                kind: desc.kind,
                shape: desc.shape,
                sensor: desc.sensor,
                semantic: desc.semantic,
            },
        );
        Ok(())
    }

    /// Advances exactly one fixed tick and records started contacts.
    pub fn step(&mut self) -> Result<(), PhysicsError> {
        let collector = CollisionCollector::default();
        self.inner.step_with_events(&(), &collector);
        let mut events = Vec::new();
        for (first, second) in collector.take_started() {
            let Some(a) = self.entity_for_collider(first) else {
                continue;
            };
            let Some(b) = self.entity_for_collider(second) else {
                continue;
            };
            if a == b {
                continue;
            }
            let sensor = self
                .records
                .get(&a)
                .map(|record| record.sensor)
                .unwrap_or(false)
                || self
                    .records
                    .get(&b)
                    .map(|record| record.sensor)
                    .unwrap_or(false);
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            events.push(ContactEvent { a, b, sensor });
        }
        events.sort_unstable();
        events.dedup();
        self.events = events;
        self.queries_ready = true;
        Ok(())
    }

    /// Contacts that started during the last step, sorted by `(a, b)`.
    pub fn contact_events(&self) -> &[ContactEvent] {
        &self.events
    }

    /// First hit along a normalised ray.
    pub fn raycast(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        max_distance: f32,
        solid: bool,
    ) -> Result<Option<RayHit>, PhysicsError> {
        if !origin.iter().all(|value| value.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "ray origin must be finite".to_string(),
            ));
        }
        if !direction.iter().all(|value| value.is_finite()) {
            return Err(PhysicsError::InvalidDirection(direction));
        }
        if !max_distance.is_finite() || max_distance <= 0.0 {
            return Err(PhysicsError::InvalidDistance(max_distance));
        }
        let mut dir = Vector::new(direction[0], direction[1], direction[2]);
        let length = dir.length();
        if !length.is_finite() || length < 1e-6 {
            return Err(PhysicsError::InvalidDirection(direction));
        }
        dir /= length;
        let origin_vector = Vector::new(origin[0], origin[1], origin[2]);
        let ray = Ray {
            origin: origin_vector,
            dir,
        };
        let hit = if self.queries_ready {
            let predicate = |_handle: ColliderHandle, collider: &Collider| {
                collider.is_enabled()
                    && collider.parent().is_none_or(|parent| {
                        self.inner
                            .bodies
                            .get(parent)
                            .is_some_and(|body| body.is_enabled())
                    })
            };
            let filter = QueryFilter::default().predicate(&predicate);
            self.inner
                .cast_ray_and_get_normal(&ray, max_distance, solid, filter)
        } else {
            self.direct_raycast(&ray, max_distance, solid)
        };
        let Some((handle, hit)) = hit else {
            return Ok(None);
        };
        let collider = self
            .inner
            .colliders
            .get(handle)
            .ok_or(PhysicsError::MissingCollider)?;
        let (entity, semantic) =
            unpack_user_data(collider.user_data).ok_or(PhysicsError::InvalidUserData)?;
        let normal = normalised(hit.normal);
        Ok(Some(RayHit {
            entity,
            semantic,
            distance: hit.time_of_impact,
            point: vector_to_array(ray.point_at(hit.time_of_impact)),
            normal,
        }))
    }

    /// Casts a fan of rays and writes one distance per direction. Misses are
    /// clamped to `max_distance`, which keeps observations bounded.
    pub fn lidar_distances(
        &self,
        origin: [f32; 3],
        directions: &[[f32; 3]],
        max_distance: f32,
        out: &mut [f32],
    ) -> Result<(), PhysicsError> {
        if out.len() < directions.len() {
            return Err(PhysicsError::InvalidData(format!(
                "lidar output buffer has {} slots for {} rays",
                out.len(),
                directions.len()
            )));
        }
        for (index, direction) in directions.iter().enumerate() {
            out[index] = match self.raycast(origin, *direction, max_distance, true)? {
                Some(hit) => hit.distance,
                None => max_distance,
            };
        }
        Ok(())
    }

    /// Appends every entity whose collider overlaps a sphere.
    pub fn overlap_sphere(
        &self,
        center: [f32; 3],
        radius: f32,
        out: &mut Vec<EntityId>,
    ) -> Result<(), PhysicsError> {
        if !center.iter().all(|value| value.is_finite()) || !radius.is_finite() || radius <= 0.0 {
            return Err(PhysicsError::InvalidShape);
        }
        let ball = Ball::new(radius);
        let pose = Pose::from_translation(Vector::new(center[0], center[1], center[2]));
        out.clear();
        for (entity, record) in &self.records {
            if !self.record_queryable(record) {
                continue;
            }
            let Some(collider) = self.inner.colliders.get(record.collider) else {
                continue;
            };
            let result = intersection_test(&pose, &ball, collider.position(), collider.shape())
                .map_err(|error| PhysicsError::Query(format!("{error:?}")))?;
            if result.intersecting {
                out.push(*entity);
            }
        }
        Ok(())
    }

    /// Appends every entity whose collider overlaps an upright capsule.
    pub fn overlap_capsule_y(
        &self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        out: &mut Vec<EntityId>,
    ) -> Result<(), PhysicsError> {
        if !center.iter().all(|value| value.is_finite())
            || !half_height.is_finite()
            || half_height < 0.0
            || !radius.is_finite()
            || radius <= 0.0
        {
            return Err(PhysicsError::InvalidShape);
        }
        let capsule = Capsule::new_y(half_height, radius);
        let pose = Pose::from_translation(Vector::new(center[0], center[1], center[2]));
        out.clear();
        for (entity, record) in &self.records {
            if !self.record_queryable(record) {
                continue;
            }
            let Some(collider) = self.inner.colliders.get(record.collider) else {
                continue;
            };
            let result = intersection_test(&pose, &capsule, collider.position(), collider.shape())
                .map_err(|error| PhysicsError::Query(format!("{error:?}")))?;
            if result.intersecting {
                out.push(*entity);
            }
        }
        Ok(())
    }

    pub fn set_translation(
        &mut self,
        entity: EntityId,
        value: [f32; 3],
    ) -> Result<(), PhysicsError> {
        if !value.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "translation must be finite".to_string(),
            ));
        }
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        body.set_translation(Vector::new(value[0], value[1], value[2]), true);
        Ok(())
    }

    pub fn set_rotation(&mut self, entity: EntityId, value: [f32; 4]) -> Result<(), PhysicsError> {
        let rotation = unit_quat(value)?;
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        body.set_rotation(rotation, true);
        Ok(())
    }

    pub fn set_linvel(&mut self, entity: EntityId, value: [f32; 3]) -> Result<(), PhysicsError> {
        if !value.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "linear velocity must be finite".to_string(),
            ));
        }
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        body.set_linvel(Vector::new(value[0], value[1], value[2]), true);
        Ok(())
    }

    pub fn set_angvel(&mut self, entity: EntityId, value: [f32; 3]) -> Result<(), PhysicsError> {
        if !value.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "angular velocity must be finite".to_string(),
            ));
        }
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        body.set_angvel(Vector::new(value[0], value[1], value[2]), true);
        Ok(())
    }

    /// Teleports a body and clears its velocity (used for resource respawns).
    pub fn teleport(
        &mut self,
        entity: EntityId,
        translation: [f32; 3],
        rotation: [f32; 4],
    ) -> Result<(), PhysicsError> {
        self.set_translation(entity, translation)?;
        self.set_rotation(entity, rotation)?;
        self.set_linvel(entity, [0.0; 3])?;
        self.set_angvel(entity, [0.0; 3])?;
        Ok(())
    }

    /// Enables or disables a body's participation in simulation and queries.
    pub fn set_enabled(&mut self, entity: EntityId, enabled: bool) -> Result<(), PhysicsError> {
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        body.set_enabled(enabled);
        Ok(())
    }

    pub fn is_enabled(&self, entity: EntityId) -> Option<bool> {
        let record = self.records.get(&entity)?;
        let body = self.inner.bodies.get(record.body)?;
        Some(body.is_enabled())
    }

    pub fn add_force(&mut self, entity: EntityId, force: [f32; 3]) -> Result<(), PhysicsError> {
        if !force.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "force must be finite".to_string(),
            ));
        }
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        body.add_force(Vector::new(force[0], force[1], force[2]), true);
        Ok(())
    }

    pub fn add_torque(&mut self, entity: EntityId, torque: [f32; 3]) -> Result<(), PhysicsError> {
        if !torque.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "torque must be finite".to_string(),
            ));
        }
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        body.add_torque(Vector::new(torque[0], torque[1], torque[2]), true);
        Ok(())
    }

    pub fn apply_impulse(
        &mut self,
        entity: EntityId,
        impulse: [f32; 3],
    ) -> Result<(), PhysicsError> {
        if !impulse.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "impulse must be finite".to_string(),
            ));
        }
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        body.apply_impulse(Vector::new(impulse[0], impulse[1], impulse[2]), true);
        Ok(())
    }

    /// Canonical description of the physics state, in entity order.
    pub fn hash_into(&self, hasher: &mut CanonicalHasher) {
        hasher.write_u8(SNAPSHOT_VERSION);
        hasher.write_f32(self.dt);
        let gravity = self.gravity();
        hasher.write_f32(gravity[0]);
        hasher.write_f32(gravity[1]);
        hasher.write_f32(gravity[2]);
        hasher.write_u32(self.records.len() as u32);
        for (entity, record) in &self.records {
            hasher.write_u64(entity.raw());
            hasher.write_u8(record.kind.tag());
            hasher.write_u16(record.semantic);
            hasher.write_bool(record.sensor);
            match record.shape {
                ColliderShape::Cuboid { half_extents } => {
                    hasher.write_u8(0);
                    for value in half_extents {
                        hasher.write_f32(value);
                    }
                }
                ColliderShape::Ball { radius } => {
                    hasher.write_u8(1);
                    hasher.write_f32(radius);
                }
                ColliderShape::CapsuleY {
                    half_height,
                    radius,
                } => {
                    hasher.write_u8(2);
                    hasher.write_f32(half_height);
                    hasher.write_f32(radius);
                }
            }
            match self.inner.bodies.get(record.body) {
                Some(body) => {
                    hasher.write_bool(true);
                    hasher.write_bool(body.is_enabled());
                    let translation = body.translation();
                    hasher.write_f32(translation.x);
                    hasher.write_f32(translation.y);
                    hasher.write_f32(translation.z);
                    let rotation = *body.rotation();
                    hasher.write_f32(rotation.x);
                    hasher.write_f32(rotation.y);
                    hasher.write_f32(rotation.z);
                    hasher.write_f32(rotation.w);
                    let linvel = body.linvel();
                    hasher.write_f32(linvel.x);
                    hasher.write_f32(linvel.y);
                    hasher.write_f32(linvel.z);
                    let angvel = body.angvel();
                    hasher.write_f32(angvel.x);
                    hasher.write_f32(angvel.y);
                    hasher.write_f32(angvel.z);
                }
                None => hasher.write_bool(false),
            }
        }
    }

    /// Full physics snapshot payload.
    pub fn snapshot(&self) -> Result<Vec<u8>, PhysicsError> {
        let encoded = bincode::serialize(&self.inner)
            .map_err(|error| PhysicsError::SnapshotEncode(error.to_string()))?;
        let mut writer = CanonicalWriter::with_capacity(encoded.len() + 16);
        writer.write_u8(SNAPSHOT_VERSION);
        writer.write_bytes(&encoded);
        Ok(writer.into_bytes())
    }

    /// Restores a snapshot payload produced by [`Self::snapshot`].
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        let mut reader = CanonicalReader::new(bytes);
        let version = reader.read_u8()?;
        if version != SNAPSHOT_VERSION {
            return Err(PhysicsError::SnapshotVersion(version));
        }
        let encoded = reader.read_bytes()?;
        reader.ensure_end()?;
        let inner: RapierWorld = bincode::deserialize(encoded)
            .map_err(|error| PhysicsError::SnapshotDecode(error.to_string()))?;
        let records = rebuild_records(&inner)?;
        self.dt = inner.integration_parameters.dt;
        self.inner = inner;
        self.records = records;
        self.events.clear();
        // The restored broad phase is part of the snapshot and is valid.
        self.queries_ready = true;
        Ok(())
    }

    fn direct_raycast(
        &self,
        ray: &Ray,
        max_distance: f32,
        solid: bool,
    ) -> Option<(ColliderHandle, RayIntersection)> {
        let mut best: Option<(ColliderHandle, RayIntersection, EntityId)> = None;
        for (entity, record) in &self.records {
            if !self.record_queryable(record) {
                continue;
            }
            let Some(collider) = self.inner.colliders.get(record.collider) else {
                continue;
            };
            let Some(hit) = cast_ray_on_collider(collider, ray, max_distance, solid) else {
                continue;
            };
            let better = match &best {
                None => true,
                Some((_, best_hit, best_entity)) => {
                    hit.time_of_impact < best_hit.time_of_impact
                        || (hit.time_of_impact == best_hit.time_of_impact && *entity < *best_entity)
                }
            };
            if better {
                best = Some((record.collider, hit, *entity));
            }
        }
        best.map(|(handle, hit, _)| (handle, hit))
    }
}

fn cast_ray_on_collider(
    collider: &Collider,
    ray: &Ray,
    max_distance: f32,
    solid: bool,
) -> Option<RayIntersection> {
    let shape = collider.shape();
    let pose = collider.position();
    if let Some(ball) = shape.as_ball() {
        return ball.cast_ray_and_get_normal(pose, ray, max_distance, solid);
    }
    if let Some(cuboid) = shape.as_cuboid() {
        return cuboid.cast_ray_and_get_normal(pose, ray, max_distance, solid);
    }
    if let Some(capsule) = shape.as_capsule() {
        return capsule.cast_ray_and_get_normal(pose, ray, max_distance, solid);
    }
    None
}

/// Physics failures, all typed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum PhysicsError {
    #[error("invalid ray direction {0:?}")]
    InvalidDirection([f32; 3]),
    #[error("invalid ray distance {0}")]
    InvalidDistance(f32),
    #[error("invalid collider shape dimensions")]
    InvalidShape,
    #[error("invalid timestep {0}")]
    InvalidTimestep(f32),
    #[error("invalid data: {0}")]
    InvalidData(String),
    #[error("entity {0:?} already has a body")]
    DuplicateBody(EntityId),
    #[error("entity {0:?} has no body")]
    UnknownEntity(EntityId),
    #[error("collider has no canonical entity user data")]
    InvalidUserData,
    #[error("body has no collider")]
    MissingCollider,
    #[error("unsupported collider shape in snapshot")]
    UnsupportedShape,
    #[error("snapshot encode failed: {0}")]
    SnapshotEncode(String),
    #[error("snapshot decode failed: {0}")]
    SnapshotDecode(String),
    #[error("unsupported physics snapshot version {0}")]
    SnapshotVersion(u8),
    #[error("spatial query failed: {0}")]
    Query(String),
    #[error(transparent)]
    Core(#[from] CoreError),
}

#[derive(Default)]
struct CollisionCollector {
    events: Mutex<Vec<CollisionEvent>>,
}

impl CollisionCollector {
    fn take_started(&self) -> Vec<(ColliderHandle, ColliderHandle)> {
        let mut guard = match self.events.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let events = std::mem::take(&mut *guard);
        events
            .into_iter()
            .filter_map(|event| match event {
                CollisionEvent::Started(first, second, _) => Some((first, second)),
                CollisionEvent::Stopped(..) => None,
            })
            .collect()
    }
}

impl EventHandler for CollisionCollector {
    fn handle_collision_event(
        &self,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        event: CollisionEvent,
        _contact_pair: Option<&ContactPair>,
    ) {
        if let Ok(mut guard) = self.events.lock() {
            guard.push(event);
        }
    }

    fn handle_contact_force_event(
        &self,
        _dt: Real,
        _bodies: &RigidBodySet,
        _colliders: &ColliderSet,
        _contact_pair: &ContactPair,
        _total_force_magnitude: Real,
    ) {
    }

    fn handle_soft_body_tear_event(&self, _soft_bodies: &SoftBodySet, _event: &SoftBodyTearEvent) {}
}

fn collider_builder(shape: ColliderShape) -> Result<ColliderBuilder, PhysicsError> {
    match shape {
        ColliderShape::Cuboid { half_extents } => Ok(ColliderBuilder::cuboid(
            half_extents[0],
            half_extents[1],
            half_extents[2],
        )),
        ColliderShape::Ball { radius } => Ok(ColliderBuilder::ball(radius)),
        ColliderShape::CapsuleY {
            half_height,
            radius,
        } => Ok(ColliderBuilder::capsule_y(half_height, radius)),
    }
}

fn pack_user_data(entity: EntityId, semantic: u16) -> u128 {
    u128::from(entity.raw()) | (u128::from(semantic) << 64)
}

fn unpack_user_data(data: u128) -> Option<(EntityId, u16)> {
    let raw = (data & 0xFFFF_FFFF_FFFF_FFFF) as u64;
    let semantic = (data >> 64) as u16;
    EntityId::from_raw(raw).map(|entity| (entity, semantic))
}

fn vector_to_array(vector: Vector) -> [f32; 3] {
    [vector.x, vector.y, vector.z]
}

fn normalised(vector: Vector) -> [f32; 3] {
    let length = vector.length();
    if length.is_finite() && length > 1e-6 {
        let unit = vector / length;
        [unit.x, unit.y, unit.z]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn unit_quat(values: [f32; 4]) -> Result<Rotation, PhysicsError> {
    if !values.iter().all(|value| value.is_finite()) {
        return Err(PhysicsError::InvalidData(
            "rotation must be finite".to_string(),
        ));
    }
    let rotation = Rotation::from_xyzw(values[0], values[1], values[2], values[3]);
    let norm = rotation.length();
    if !norm.is_finite() || norm < 1e-6 {
        return Err(PhysicsError::InvalidData(
            "rotation quaternion must be non-zero".to_string(),
        ));
    }
    Ok(rotation / norm)
}

fn shape_from_dyn(shape: &dyn Shape) -> Result<ColliderShape, PhysicsError> {
    if let Some(ball) = shape.as_ball() {
        return Ok(ColliderShape::Ball {
            radius: ball.radius,
        });
    }
    if let Some(cuboid) = shape.as_cuboid() {
        return Ok(ColliderShape::Cuboid {
            half_extents: [
                cuboid.half_extents.x,
                cuboid.half_extents.y,
                cuboid.half_extents.z,
            ],
        });
    }
    if let Some(capsule) = shape.as_capsule() {
        return Ok(ColliderShape::CapsuleY {
            half_height: capsule.half_height(),
            radius: capsule.radius,
        });
    }
    Err(PhysicsError::UnsupportedShape)
}

fn rebuild_records(inner: &RapierWorld) -> Result<BTreeMap<EntityId, BodyRecord>, PhysicsError> {
    let mut records = BTreeMap::new();
    for (handle, body) in inner.bodies.iter() {
        let (entity, semantic) =
            unpack_user_data(body.user_data).ok_or(PhysicsError::InvalidUserData)?;
        let collider_handle = *body
            .colliders()
            .first()
            .ok_or(PhysicsError::MissingCollider)?;
        let collider = inner
            .colliders
            .get(collider_handle)
            .ok_or(PhysicsError::MissingCollider)?;
        let shape = shape_from_dyn(collider.shape())?;
        let kind = if body.is_dynamic() {
            BodyKind::Dynamic
        } else {
            BodyKind::Fixed
        };
        records.insert(
            entity,
            BodyRecord {
                body: handle,
                collider: collider_handle,
                kind,
                shape,
                sensor: collider.is_sensor(),
                semantic,
            },
        );
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(raw: u64) -> EntityId {
        EntityId::from_raw(raw).unwrap()
    }

    fn ground(world: &mut PhysicsWorld, floor: EntityId) {
        world
            .insert_body(
                BodyDesc::new(
                    floor,
                    BodyKind::Fixed,
                    ColliderShape::cuboid(10.0, 0.1, 10.0),
                )
                .at([0.0, -0.1, 0.0]),
            )
            .unwrap();
    }

    fn demo_world() -> (PhysicsWorld, EntityId, EntityId) {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        let floor = entity(1);
        ground(&mut world, floor);
        let ball = entity(2);
        world
            .insert_body(
                BodyDesc::new(ball, BodyKind::Dynamic, ColliderShape::ball(0.5))
                    .at([0.0, 3.0, 0.0])
                    .with_linvel([0.2, 0.0, -0.1]),
            )
            .unwrap();
        let obstacle = entity(3);
        world
            .insert_body(
                BodyDesc::new(
                    obstacle,
                    BodyKind::Fixed,
                    ColliderShape::cuboid(0.5, 0.5, 0.5),
                )
                .at([2.0, 0.5, 0.0]),
            )
            .unwrap();
        (world, ball, floor)
    }

    #[test]
    fn twin_worlds_are_bit_identical_for_1000_ticks() {
        let (mut first, _, _) = demo_world();
        let (mut second, _, _) = demo_world();
        for tick in 0..1_000 {
            first.step().unwrap();
            second.step().unwrap();
            if tick % 100 == 0 {
                let mut a = CanonicalHasher::new();
                first.hash_into(&mut a);
                let mut b = CanonicalHasher::new();
                second.hash_into(&mut b);
                assert_eq!(a.finish(), b.finish(), "diverged at tick {tick}");
            }
        }
    }

    #[test]
    fn raycast_finds_nearest_surface() {
        let (world, _, floor) = demo_world();
        let hit = world
            .raycast([0.0, 2.0, 0.0], [0.0, -1.0, 0.0], 4.0, true)
            .unwrap()
            .expect("ray should hit the ground");
        assert_eq!(hit.entity, floor);
        assert!((hit.distance - 2.0).abs() < 1e-4);
        assert!(hit.normal[1] > 0.9);
    }

    #[test]
    fn raycast_validates_inputs() {
        let (world, _, _) = demo_world();
        assert!(matches!(
            world.raycast([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, true),
            Err(PhysicsError::InvalidDirection(_))
        ));
        assert!(matches!(
            world.raycast([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, true),
            Err(PhysicsError::InvalidDistance(_))
        ));
    }

    #[test]
    fn lidar_writes_one_distance_per_ray() {
        let (world, _, _) = demo_world();
        let directions = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let mut out = [0.0f32; 3];
        assert!(matches!(
            world.lidar_distances([0.0, 1.0, 0.0], &directions, 5.0, &mut out),
            Err(PhysicsError::InvalidDirection(_))
        ));
        let directions = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        world
            .lidar_distances([0.0, 1.0, 0.0], &directions, 5.0, &mut out)
            .unwrap();
        assert!((out[0] - 1.0).abs() < 1e-3);
        // The +X ray runs into the obstacle at x = 1.5.
        assert!((out[1] - 1.5).abs() < 1e-2);
        // The +Y ray hits the ball resting above the origin.
        assert!((out[2] - 1.5).abs() < 1e-2);
    }

    #[test]
    fn overlap_sphere_reports_entities() {
        let (world, ball, floor) = demo_world();
        let mut found = Vec::new();
        world
            .overlap_sphere([0.0, 3.0, 0.0], 0.6, &mut found)
            .unwrap();
        assert!(found.contains(&ball));
        found.clear();
        world
            .overlap_sphere([2.0, 0.5, 0.0], 0.4, &mut found)
            .unwrap();
        assert!(found.contains(&entity(3)));
        assert!(!found.contains(&floor));
    }

    #[test]
    fn contact_events_are_sorted_and_unique() {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        let floor = entity(1);
        ground(&mut world, floor);
        let ball = entity(2);
        world
            .insert_body(
                BodyDesc::new(ball, BodyKind::Dynamic, ColliderShape::ball(0.5))
                    .at([0.0, 0.6, 0.0]),
            )
            .unwrap();
        let mut saw_contact = false;
        for _ in 0..120 {
            world.step().unwrap();
            for event in world.contact_events() {
                assert!(event.a < event.b);
                saw_contact = true;
            }
        }
        assert!(saw_contact, "ball should contact the floor");
    }

    #[test]
    fn snapshot_rollback_replays_bit_exactly() {
        let (mut world, ball, _) = demo_world();
        for _ in 0..500 {
            world.add_force(ball, [0.4, 0.0, 0.25]).unwrap();
            world.step().unwrap();
        }
        let snapshot = world.snapshot().unwrap();
        for _ in 0..200 {
            world.add_force(ball, [-0.1, 0.0, 0.3]).unwrap();
            world.step().unwrap();
        }
        let mut expected = CanonicalHasher::new();
        world.hash_into(&mut expected);
        let expected = expected.finish();

        world.restore(&snapshot).unwrap();
        for _ in 0..200 {
            world.add_force(ball, [-0.1, 0.0, 0.3]).unwrap();
            world.step().unwrap();
        }
        let mut actual = CanonicalHasher::new();
        world.hash_into(&mut actual);
        assert_eq!(actual.finish(), expected);
    }

    #[test]
    fn snapshot_rejects_corruption_and_version_mismatch() {
        let (mut world, _, _) = demo_world();
        let mut bytes = world.snapshot().unwrap();
        bytes[0] = 99;
        assert!(matches!(
            world.restore(&bytes),
            Err(PhysicsError::SnapshotVersion(99))
        ));
        let mut bytes = world.snapshot().unwrap();
        bytes.truncate(bytes.len() - 8);
        assert!(matches!(
            world.restore(&bytes),
            Err(PhysicsError::SnapshotDecode(_)) | Err(PhysicsError::Core(_))
        ));
    }

    #[test]
    fn disabling_a_body_removes_it_from_simulation_and_queries() {
        let (mut world, ball, floor) = demo_world();
        world.set_enabled(ball, false).unwrap();
        assert_eq!(world.is_enabled(ball), Some(false));
        let before = world.translation(ball).unwrap();
        for _ in 0..10 {
            world.step().unwrap();
        }
        assert_eq!(world.translation(ball).unwrap(), before);

        let mut found = Vec::new();
        world.overlap_sphere(before, 0.6, &mut found).unwrap();
        assert!(
            !found.contains(&ball),
            "disabled body appeared in sphere overlap: {found:?}"
        );
        let mut found = Vec::new();
        world
            .overlap_capsule_y(before, 0.5, 0.6, &mut found)
            .unwrap();
        assert!(
            !found.contains(&ball),
            "disabled body appeared in capsule overlap: {found:?}"
        );

        let hit = world
            .raycast(
                [before[0], before[1] + 1.0, before[2]],
                [0.0, -1.0, 0.0],
                10.0,
                true,
            )
            .unwrap()
            .expect("the floor is still queryable");
        assert_eq!(
            hit.entity, floor,
            "ray should pass through the disabled body"
        );

        let mut all = Vec::new();
        world
            .overlap_sphere([0.0, 0.0, 0.0], 50.0, &mut all)
            .unwrap();
        assert!(all.contains(&floor));
        assert!(!all.contains(&ball));
    }

    #[test]
    fn duplicate_bodies_are_rejected() {
        let (mut world, ball, _) = demo_world();
        let result = world.insert_body(BodyDesc::new(
            ball,
            BodyKind::Dynamic,
            ColliderShape::ball(0.5),
        ));
        assert!(matches!(result, Err(PhysicsError::DuplicateBody(_))));
    }
}
