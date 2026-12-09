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
pub const SNAPSHOT_VERSION: u8 = 3;

/// Exact `rapier3d` version whose internal bincode layout the snapshot payload
/// carries. The workspace pins `rapier3d = "=0.36.1"`; the test
/// `rapier_version_matches_workspace_pin` fails if the two ever drift, and
/// [`PhysicsWorld::restore`] rejects payloads recorded under another version.
pub const RAPIER_VERSION: &str = "0.36.1";

/// Canonical physics hash layout, independent of the snapshot encoding.
const HASH_LAYOUT_VERSION: u8 = 2;

/// Largest |coordinate| in metres a runtime world edit may place a body at.
pub const EDIT_MAX_POSITION: f32 = 1.0e6;

/// Largest |component| in m/s (rad/s) a runtime edit may set, or that an
/// impulse may leave a body with. Finite values far beyond this overflow to
/// infinity inside the solver within a tick or two.
pub const EDIT_MAX_VELOCITY: f32 = 1.0e4;

/// Runtime edits (spawn, despawn, set, impulse) accepted per episode. The
/// edit digest is re-hashed with the world every tick, so this bounds that
/// cost; a reset starts a fresh world and a fresh budget.
pub const EDIT_BUDGET: usize = 4096;

trait HashSink {
    fn write_u8(&mut self, value: u8);
    fn write_bool(&mut self, value: bool);
    fn write_u16(&mut self, value: u16);
    fn write_u32(&mut self, value: u32);
    fn write_u64(&mut self, value: u64);
    fn write_f32(&mut self, value: f32);

    fn write_f32s(&mut self, values: &[f32]) {
        for value in values {
            self.write_f32(*value);
        }
    }
}

impl HashSink for CanonicalHasher {
    fn write_u8(&mut self, value: u8) {
        CanonicalHasher::write_u8(self, value);
    }

    fn write_bool(&mut self, value: bool) {
        CanonicalHasher::write_bool(self, value);
    }

    fn write_u16(&mut self, value: u16) {
        CanonicalHasher::write_u16(self, value);
    }

    fn write_u32(&mut self, value: u32) {
        CanonicalHasher::write_u32(self, value);
    }

    fn write_u64(&mut self, value: u64) {
        CanonicalHasher::write_u64(self, value);
    }

    fn write_f32(&mut self, value: f32) {
        CanonicalHasher::write_f32(self, value);
    }
}

struct BatchedHashSink<'a> {
    hasher: &'a mut CanonicalHasher,
}

impl<'a> BatchedHashSink<'a> {
    #[inline]
    fn new(hasher: &'a mut CanonicalHasher) -> Self {
        Self { hasher }
    }

    #[inline]
    fn finish(self) {}
}

impl HashSink for BatchedHashSink<'_> {
    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.hasher.write_u8(value);
    }

    #[inline]
    fn write_bool(&mut self, value: bool) {
        self.hasher.write_bool(value);
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.hasher.write_u16(value);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.hasher.write_u32(value);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.hasher.write_u64(value);
    }

    #[inline]
    fn write_f32(&mut self, value: f32) {
        self.hasher.write_f32(value);
    }

    #[inline]
    fn write_f32s(&mut self, values: &[f32]) {
        self.hasher.write_f32s(values);
    }
}

/// One rigid-body description used to build the scene.
#[derive(Clone, Debug, PartialEq)]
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
    /// Collision-group membership/filter (default: interacts with all).
    pub groups: CollisionGroups,
    /// Compound colliders. Empty (the default) means the single-collider
    /// wrapper: `shape` plus the material fields above. When non-empty,
    /// each entry's shape/pose/material/groups are used and the
    /// single-collider fields above are ignored (except `semantic`,
    /// which stays the body's user-data semantic).
    pub colliders: Vec<ColliderDesc>,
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
            groups: CollisionGroups::ALL,
            colliders: Vec::new(),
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

    pub fn with_groups(mut self, groups: CollisionGroups) -> Self {
        self.groups = groups;
        self
    }

    /// A compound body: `colliders` are attached at their local poses.
    /// The `shape` field is unused in this form (a placeholder ball is
    /// stored so the single-collider fields stay readable).
    pub fn compound(entity: EntityId, kind: BodyKind, colliders: Vec<ColliderDesc>) -> Self {
        let mut desc = Self::new(entity, kind, ColliderShape::ball(0.1));
        desc.colliders = colliders;
        desc
    }
}

/// Collision-group membership/filter bitmasks (rapier `InteractionGroups`
/// with the default `TestBoth` mode). Two bodies interact only when each
/// one's memberships intersect the other's filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollisionGroups {
    pub memberships: u32,
    pub filter: u32,
}

impl CollisionGroups {
    pub const ALL: Self = Self {
        memberships: u32::MAX,
        filter: u32::MAX,
    };

    pub const fn new(memberships: u32, filter: u32) -> Self {
        Self {
            memberships,
            filter,
        }
    }
}

impl Default for CollisionGroups {
    fn default() -> Self {
        Self::ALL
    }
}

/// Opaque joint handle assigned by [`PhysicsWorld::insert_joint`].
/// Session-local: ids are reassigned in canonical order on snapshot
/// restore, so never persist them across a snapshot boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct JointId(pub u64);

impl JointId {
    pub fn raw(self) -> u64 {
        self.0
    }
}

/// PD position motor for a revolute/prismatic joint (rapier
/// `MotorModel::AccelerationBased`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointMotorSpec {
    pub target_pos: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub max_force: f32,
}

/// Closed impulse-joint kinds (PR-b). Multibody joints are out of scope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointKindSpec {
    Fixed,
    Revolute {
        axis: [f32; 3],
    },
    Prismatic {
        axis: [f32; 3],
    },
    Spherical,
    Spring {
        rest_length: f32,
        stiffness: f32,
        damping: f32,
    },
}

/// One impulse joint between two bodies, by canonical entity id.
#[derive(Clone, Debug, PartialEq)]
pub struct JointDesc {
    pub body_a: EntityId,
    pub body_b: EntityId,
    /// Anchor expressed in body A's local space.
    pub anchor_a: [f32; 3],
    /// Anchor expressed in body B's local space.
    pub anchor_b: [f32; 3],
    pub kind: JointKindSpec,
    /// `[min, max]` joint limits (revolute/prismatic only).
    pub limits: Option<[f32; 2]>,
    /// PD motor (revolute/prismatic only).
    pub motor: Option<JointMotorSpec>,
    pub contacts_enabled: bool,
}

impl JointDesc {
    pub fn new(body_a: EntityId, body_b: EntityId, kind: JointKindSpec) -> Self {
        Self {
            body_a,
            body_b,
            anchor_a: [0.0; 3],
            anchor_b: [0.0; 3],
            kind,
            limits: None,
            motor: None,
            contacts_enabled: true,
        }
    }

    pub fn anchors(mut self, anchor_a: [f32; 3], anchor_b: [f32; 3]) -> Self {
        self.anchor_a = anchor_a;
        self.anchor_b = anchor_b;
        self
    }

    pub fn with_limits(mut self, limits: [f32; 2]) -> Self {
        self.limits = Some(limits);
        self
    }

    pub fn with_motor(mut self, motor: JointMotorSpec) -> Self {
        self.motor = Some(motor);
        self
    }
}

#[derive(Clone, Debug)]
struct JointRecord {
    handle: ImpulseJointHandle,
    desc: JointDesc,
}

/// One collider of a (possibly compound) body: shape, local pose relative
/// to the body, material, sensor flag, semantic id and collision groups.
#[derive(Clone, Debug, PartialEq)]
pub struct ColliderDesc {
    pub shape: ColliderShape,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub friction: f32,
    pub restitution: f32,
    pub density: f32,
    pub sensor: bool,
    pub semantic: u16,
    pub groups: CollisionGroups,
}

impl ColliderDesc {
    pub fn new(shape: ColliderShape) -> Self {
        Self {
            shape,
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            friction: 0.6,
            restitution: 0.0,
            density: 1.0,
            sensor: false,
            semantic: 0,
            groups: CollisionGroups::ALL,
        }
    }

    pub fn at(mut self, translation: [f32; 3]) -> Self {
        self.translation = translation;
        self
    }

    pub fn with_rotation(mut self, rotation: [f32; 4]) -> Self {
        self.rotation = rotation;
        self
    }

    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    pub fn with_semantic(mut self, semantic: u16) -> Self {
        self.semantic = semantic;
        self
    }

    pub fn with_groups(mut self, groups: CollisionGroups) -> Self {
        self.groups = groups;
        self
    }

    pub fn as_sensor(mut self, sensor: bool) -> Self {
        self.sensor = sensor;
        self
    }
}

/// Rigid body kind. Kinematic bodies (ADR-010, P4-M3 PR-a) reverse the
/// earlier "intentionally unsupported" stance: position-based kinematics
/// follow `set_kinematic_position` targets, velocity-based kinematics
/// follow their linear/angular velocity. Sleeping stays disabled for all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Fixed,
    Dynamic,
    KinematicPosition,
    KinematicVelocity,
}

impl BodyKind {
    pub fn tag(self) -> u8 {
        match self {
            Self::Fixed => 0,
            Self::Dynamic => 1,
            Self::KinematicPosition => 2,
            Self::KinematicVelocity => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Dynamic => "dynamic",
            Self::KinematicPosition => "kinematic_position",
            Self::KinematicVelocity => "kinematic_velocity",
        }
    }
}

/// Collider shapes supported by the engine. Kept exactly serialisable so
/// the physics scene has a canonical description. The v1 shapes (cuboid,
/// ball, capsule) keep their hash tags 0/1/2; PR-a appends cylinder (3),
/// convex hull (4), heightfield (5) and half-space (6) without touching
/// the existing encodings, so existing world hashes are unchanged.
#[derive(Clone, Debug, PartialEq)]
pub enum ColliderShape {
    Cuboid {
        half_extents: [f32; 3],
    },
    Ball {
        radius: f32,
    },
    CapsuleY {
        half_height: f32,
        radius: f32,
    },
    /// Y-axis cylinder (parry `Cylinder`): `half_height` along Y, `radius`
    /// in the xz cross-section. Both must be positive.
    Cylinder {
        half_height: f32,
        radius: f32,
    },
    /// Convex hull of `vertices` (at most 65,536, all finite, spanning a
    /// non-degenerate volume). The stored `vertices` after insertion are
    /// the built hull's own points (canonicalised at insert time), so a
    /// snapshot round trip hashes identically.
    ConvexHull {
        vertices: Vec<[f32; 3]>,
    },
    /// Heightfield grid: `heights` in parry `Array2` column-major order
    /// (`index = z + x * nz`), `nx` columns along x, `nz` rows along z,
    /// square cells of `cell_size`. At least 2x2 points, all finite.
    Heightfield {
        heights: Vec<f32>,
        nx: u32,
        nz: u32,
        cell_size: f32,
    },
    /// Half-space solid below the plane through the body origin with the
    /// given outward `normal` (canonicalised to unit length at insert).
    HalfSpace {
        normal: [f32; 3],
    },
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

    pub fn cylinder(half_height: f32, radius: f32) -> Self {
        Self::Cylinder {
            half_height,
            radius,
        }
    }

    pub fn convex_hull(vertices: Vec<[f32; 3]>) -> Self {
        Self::ConvexHull { vertices }
    }

    pub fn heightfield(heights: Vec<f32>, nx: u32, nz: u32, cell_size: f32) -> Self {
        Self::Heightfield {
            heights,
            nx,
            nz,
            cell_size,
        }
    }

    pub fn half_space(normal: [f32; 3]) -> Self {
        Self::HalfSpace { normal }
    }

    fn is_valid(&self) -> bool {
        match self {
            Self::Cuboid { half_extents } => half_extents
                .iter()
                .all(|value| value.is_finite() && *value > 0.0),
            Self::Ball { radius } => radius.is_finite() && *radius > 0.0,
            Self::CapsuleY {
                half_height,
                radius,
            } => {
                half_height.is_finite()
                    && *half_height >= 0.0
                    && radius.is_finite()
                    && *radius > 0.0
            }
            Self::Cylinder {
                half_height,
                radius,
            } => {
                half_height.is_finite() && *half_height > 0.0 && radius.is_finite() && *radius > 0.0
            }
            Self::ConvexHull { vertices } => {
                // Count/finiteness plus a non-degenerate bounding box on
                // every axis (rejects collinear/coplanar/duplicate sets
                // before parry's hull builder ever sees them).
                if !(4..=65_536).contains(&vertices.len()) {
                    return false;
                }
                let mut lo = [f32::INFINITY; 3];
                let mut hi = [f32::NEG_INFINITY; 3];
                for vertex in vertices {
                    for axis in 0..3 {
                        let value = vertex[axis];
                        if !value.is_finite() {
                            return false;
                        }
                        lo[axis] = lo[axis].min(value);
                        hi[axis] = hi[axis].max(value);
                    }
                }
                (0..3).all(|axis| hi[axis] > lo[axis])
            }
            Self::Heightfield {
                heights,
                nx,
                nz,
                cell_size,
            } => {
                *nx >= 2
                    && *nz >= 2
                    && cell_size.is_finite()
                    && *cell_size > 0.0
                    && heights.len() == (*nx as usize).saturating_mul(*nz as usize)
                    && heights.iter().all(|value| value.is_finite())
            }
            Self::HalfSpace { normal } => {
                // Bounded components keep the normalisation sums finite.
                normal
                    .iter()
                    .all(|value| value.is_finite() && value.abs() <= 1e6)
                    && (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                        .sqrt()
                        >= 1e-6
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

/// Whether a contact started or stopped during the last step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ContactKind {
    Started,
    Stopped,
}

/// A contact that started or stopped during the last step, sorted by entity
/// pair (`a < b`) and then by kind. `sensor` is true when either collider is
/// a sensor; environments map started sensors to `SensorEnter` and stopped
/// sensors to `SensorExit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ContactEvent {
    pub a: EntityId,
    pub b: EntityId,
    pub sensor: bool,
    pub kind: ContactKind,
}

/// Canonical contact-force summary for one entity pair from the last step:
/// the summed force magnitudes rapier reported for that pair, with
/// `a < b`. Only populated when contact-force events are enabled on the
/// world ([`PhysicsWorld::set_contact_force_events`]); empty otherwise,
/// so default worlds step and hash exactly as before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactForceSummary {
    pub a: EntityId,
    pub b: EntityId,
    pub total_magnitude: f32,
}

/// Public view of one body's kind and collider.
#[derive(Clone, Debug, PartialEq)]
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

#[derive(Clone)]
struct ColliderRecord {
    handle: ColliderHandle,
    shape: ColliderShape,
    semantic: u16,
}

#[derive(Clone)]
struct BodyRecord {
    body: RigidBodyHandle,
    /// Attached colliders in insertion order (index 0 is the primary).
    colliders: Vec<ColliderRecord>,
    kind: BodyKind,
    /// Primary collider's canonical shape (see `colliders[0]`).
    shape: ColliderShape,
    /// Primary collider's sensor flag.
    sensor: bool,
    semantic: u16,
}

impl BodyRecord {
    fn info(&self) -> BodyInfo {
        BodyInfo {
            kind: self.kind,
            shape: self.shape.clone(),
            sensor: self.sensor,
            semantic: self.semantic,
        }
    }
}

/// Everything a snapshot carries, detached from any world: the Rapier sets
/// that bincode serializes plus the entity records and the query flag. The
/// pipeline, collision pipeline and CCD solver are workspaces, never state.
struct SimState {
    gravity: Vector,
    integration_parameters: IntegrationParameters,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    records: BTreeMap<EntityId, BodyRecord>,
    queries_ready: bool,
    /// Entities removed in this episode (never reinserted; not persisted
    /// in snapshot bytes — a restore rewinds the episode timeline).
    removed: std::collections::BTreeSet<EntityId>,
    joints: BTreeMap<JointId, JointRecord>,
    next_joint_id: u64,
    /// Canonical bytes of every recorded runtime edit (PR-c), in apply
    /// order. Empty for worlds that were never edited through the
    /// `*_edit` APIs, which keeps their snapshot bytes unchanged.
    edits: Vec<Vec<u8>>,
    contact_force_enabled: bool,
    contact_force_threshold: f32,
}

impl SimState {
    /// Field-by-field copy of a live world.
    fn copy_of(world: &PhysicsWorld) -> Self {
        let inner = &world.inner;
        Self {
            gravity: inner.gravity,
            integration_parameters: inner.integration_parameters,
            islands: inner.islands.clone(),
            broad_phase: inner.broad_phase.clone(),
            narrow_phase: inner.narrow_phase.clone(),
            bodies: inner.bodies.clone(),
            colliders: inner.colliders.clone(),
            impulse_joints: inner.impulse_joints.clone(),
            multibody_joints: inner.multibody_joints.clone(),
            soft_bodies: inner.soft_bodies.clone(),
            records: world.records.clone(),
            queries_ready: world.queries_ready,
            removed: world.removed.clone(),
            joints: world.joints.clone(),
            next_joint_id: world.next_joint_id,
            edits: world.edits.clone(),
            contact_force_enabled: world.contact_force_enabled,
            contact_force_threshold: world.contact_force_threshold,
        }
    }

    /// Moves the state out of a world, dropping its workspaces.
    fn take(world: PhysicsWorld) -> Self {
        let PhysicsWorld {
            inner,
            records,
            queries_ready,
            removed,
            joints,
            next_joint_id,
            edits,
            contact_force_enabled,
            contact_force_threshold,
            ..
        } = world;
        let mut state = Self::from_rapier(inner, records);
        state.queries_ready = queries_ready;
        state.removed = removed;
        state.joints = joints;
        state.next_joint_id = next_joint_id;
        state.edits = edits;
        state.contact_force_enabled = contact_force_enabled;
        state.contact_force_threshold = contact_force_threshold;
        state
    }

    fn from_rapier(inner: RapierWorld, records: BTreeMap<EntityId, BodyRecord>) -> Self {
        let RapierWorld {
            gravity,
            integration_parameters,
            islands,
            broad_phase,
            narrow_phase,
            bodies,
            colliders,
            impulse_joints,
            multibody_joints,
            soft_bodies,
            ..
        } = inner;
        let (joints, next_joint_id) = rebuild_joints(&impulse_joints, &records);
        Self {
            gravity,
            integration_parameters,
            islands,
            broad_phase,
            narrow_phase,
            bodies,
            colliders,
            impulse_joints,
            multibody_joints,
            soft_bodies,
            records,
            queries_ready: false,
            removed: std::collections::BTreeSet::new(),
            joints,
            next_joint_id,
            edits: Vec::new(),
            contact_force_enabled: false,
            contact_force_threshold: 0.0,
        }
    }

    /// Decodes and validates a payload produced by [`PhysicsWorld::snapshot`].
    fn decode(bytes: &[u8]) -> Result<Self, PhysicsError> {
        let mut reader = CanonicalReader::new(bytes);
        let version = reader.read_u8()?;
        if version != SNAPSHOT_VERSION {
            return Err(PhysicsError::SnapshotVersion(version));
        }
        let rapier_version = reader.read_str()?;
        if rapier_version != RAPIER_VERSION {
            return Err(PhysicsError::RapierVersionMismatch {
                found: rapier_version.to_string(),
                expected: RAPIER_VERSION,
            });
        }
        let queries_ready = reader.read_bool()?;
        let encoded = reader.read_bytes()?;
        // Optional trailing extension (PR-c): present only when the
        // snapshot carries recorded edits or contact-force events were
        // enabled, so pre-PR-c payloads decode unchanged.
        let (edits, contact_force_enabled, contact_force_threshold) = if reader.remaining() > 0 {
            let marker = reader.read_u8()?;
            if marker != 1 {
                return Err(PhysicsError::SnapshotDecode(format!(
                    "unknown physics snapshot extension marker {marker}"
                )));
            }
            let count = reader.read_u64()?;
            let mut recorded = Vec::new();
            for _ in 0..count {
                recorded.push(reader.read_bytes()?.to_vec());
            }
            let enabled = reader.read_bool()?;
            let threshold = reader.read_f32()?;
            if !threshold.is_finite() || threshold < 0.0 {
                return Err(PhysicsError::NonFiniteSnapshot("contact force threshold"));
            }
            reader.ensure_end()?;
            (recorded, enabled, threshold)
        } else {
            (Vec::new(), false, 0.0)
        };
        let inner: RapierWorld = bincode::deserialize(encoded)
            .map_err(|error| PhysicsError::SnapshotDecode(error.to_string()))?;
        let records = rebuild_records(&inner)?;
        let mut state = Self::from_rapier(inner, records);
        state.queries_ready = queries_ready;
        state.edits = edits;
        state.contact_force_enabled = contact_force_enabled;
        state.contact_force_threshold = contact_force_threshold;
        Ok(state)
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
    /// Entities removed by `remove_body` in this episode (never reused).
    removed: std::collections::BTreeSet<EntityId>,
    joints: BTreeMap<JointId, JointRecord>,
    next_joint_id: u64,
    /// Last step's canonical contact-force summaries (empty unless
    /// contact-force events are enabled).
    contact_forces: Vec<ContactForceSummary>,
    /// Canonical encoding of every recorded runtime edit, in apply order.
    edits: Vec<Vec<u8>>,
    contact_force_enabled: bool,
    contact_force_threshold: f32,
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
            removed: std::collections::BTreeSet::new(),
            joints: BTreeMap::new(),
            next_joint_id: 1,
            contact_forces: Vec::new(),
            edits: Vec::new(),
            contact_force_enabled: false,
            contact_force_threshold: 0.0,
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
            && record.colliders.iter().any(|collider| {
                self.inner
                    .colliders
                    .get(collider.handle)
                    .is_some_and(|live| live.is_enabled())
            })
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
        if self.removed.contains(&desc.entity) {
            return Err(PhysicsError::InvalidData(format!(
                "entity {} was removed in this episode and cannot be reused",
                desc.entity.raw()
            )));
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
        // Resolve the collider list first (single-collider wrapper when
        // `colliders` is empty) and validate/build every collider before
        // inserting the body, so a bad collider cannot orphan a body.
        let collider_descs: Vec<ColliderDesc> = if desc.colliders.is_empty() {
            if !desc.shape.is_valid() {
                return Err(PhysicsError::InvalidShape);
            }
            vec![ColliderDesc {
                shape: desc.shape.clone(),
                translation: [0.0; 3],
                rotation: [0.0, 0.0, 0.0, 1.0],
                friction: desc.friction,
                restitution: desc.restitution,
                density: desc.density,
                sensor: desc.sensor,
                semantic: desc.semantic,
                groups: desc.groups,
            }]
        } else {
            desc.colliders.clone()
        };
        let mut prepared: Vec<(ColliderBuilder, ColliderShape, u16, bool)> =
            Vec::with_capacity(collider_descs.len());
        for collider_desc in &collider_descs {
            if !collider_desc.shape.is_valid() {
                return Err(PhysicsError::InvalidShape);
            }
            if !collider_desc
                .translation
                .iter()
                .all(|value| value.is_finite())
            {
                return Err(PhysicsError::InvalidData(
                    "collider translation must be finite".to_string(),
                ));
            }
            let collider_rotation = unit_quat(collider_desc.rotation)?;
            let (builder, canonical) = build_collider(&collider_desc.shape)?;
            let builder = builder
                .position(Pose::from_parts(
                    Vector::new(
                        collider_desc.translation[0],
                        collider_desc.translation[1],
                        collider_desc.translation[2],
                    ),
                    collider_rotation,
                ))
                .friction(collider_desc.friction.max(0.0))
                .restitution(collider_desc.restitution.clamp(0.0, 1.0))
                .density(collider_desc.density.max(0.0001))
                .collision_groups(InteractionGroups::new(
                    rapier3d::geometry::Group::from_bits_truncate(collider_desc.groups.memberships),
                    rapier3d::geometry::Group::from_bits_truncate(collider_desc.groups.filter),
                    rapier3d::geometry::InteractionTestMode::And,
                ))
                .sensor(collider_desc.sensor)
                .active_events(ActiveEvents::COLLISION_EVENTS)
                .user_data(pack_user_data(desc.entity, collider_desc.semantic));
            prepared.push((
                builder,
                canonical,
                collider_desc.semantic,
                collider_desc.sensor,
            ));
        }

        let mut builder = match desc.kind {
            BodyKind::Fixed => RigidBodyBuilder::fixed(),
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
            BodyKind::KinematicPosition => RigidBodyBuilder::kinematic_position_based(),
            BodyKind::KinematicVelocity => RigidBodyBuilder::kinematic_velocity_based(),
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

        let mut colliders = Vec::with_capacity(prepared.len());
        for (collider_builder, canonical_shape, semantic, _sensor) in prepared {
            let handle = self.inner.colliders.insert_with_parent(
                collider_builder,
                body_handle,
                &mut self.inner.bodies,
            );
            colliders.push(ColliderRecord {
                handle,
                shape: canonical_shape,
                semantic,
            });
        }
        let shape = colliders[0].shape.clone();
        let sensor = collider_descs[0].sensor;
        self.records.insert(
            desc.entity,
            BodyRecord {
                body: body_handle,
                colliders,
                kind: desc.kind,
                shape,
                sensor,
                semantic: desc.semantic,
            },
        );
        Ok(())
    }

    /// Advances exactly one fixed tick and records started and stopped contacts.
    pub fn step(&mut self) -> Result<(), PhysicsError> {
        let collector = CollisionCollector::default();
        self.inner.step_with_events(&(), &collector);
        for record in self.records.values() {
            if let Some(body) = self.inner.bodies.get_mut(record.body) {
                if body.is_dynamic() {
                    body.reset_forces(false);
                    body.reset_torques(false);
                }
            }
        }
        let mut events = Vec::new();
        for (first, second, kind, flagged_sensor) in collector.take_events() {
            let Some(a) = self.entity_for_collider(first) else {
                continue;
            };
            let Some(b) = self.entity_for_collider(second) else {
                continue;
            };
            if a == b {
                continue;
            }
            // "Either collider is a sensor": rapier's own pair flag covers
            // non-primary sensor colliders of compound bodies; the per-body
            // primary flag keeps every single-collider case as it was.
            let sensor = flagged_sensor
                || self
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
            events.push(ContactEvent { a, b, sensor, kind });
        }
        events.sort_unstable();
        events.dedup();
        self.events = events;
        // Canonical contact-force summary (empty unless enabled): sort the
        // raw reports by entity pair, then sum per pair in that order.
        let mut raw_forces: Vec<(EntityId, EntityId, f32)> = Vec::new();
        for (first, second, magnitude) in collector.take_forces() {
            let (Some(a), Some(b)) = (
                self.entity_for_collider(first),
                self.entity_for_collider(second),
            ) else {
                continue;
            };
            if a == b {
                continue;
            }
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            raw_forces.push((a, b, magnitude));
        }
        // The magnitude's bit pattern is the final key, so the f32 sum below
        // is taken in one canonical order however rapier reported the pair.
        raw_forces.sort_by_key(|(a, b, magnitude)| (*a, *b, magnitude.to_bits()));
        let mut totals: BTreeMap<(EntityId, EntityId), f32> = BTreeMap::new();
        for (a, b, magnitude) in raw_forces {
            *totals.entry((a, b)).or_insert(0.0) += magnitude;
        }
        self.contact_forces = totals
            .into_iter()
            .map(|((a, b), total_magnitude)| ContactForceSummary {
                a,
                b,
                total_magnitude,
            })
            .collect();
        self.queries_ready = true;
        Ok(())
    }

    /// Contacts that started or stopped during the last step, sorted by
    /// `(a, b, kind)`.
    pub fn contact_events(&self) -> &[ContactEvent] {
        &self.events
    }

    /// Per-pair contact-force summaries from the last step, sorted by
    /// `(a, b)`. Empty unless contact-force events are enabled.
    pub fn contact_force_summary(&self) -> &[ContactForceSummary] {
        &self.contact_forces
    }

    /// Opts this world into (or out of) rapier contact-force events.
    /// Enabling sets `CONTACT_FORCE_EVENTS` on every collider with the
    /// given magnitude threshold; summaries are then reported by
    /// [`Self::contact_force_summary`] after each step. The flag and
    /// threshold are hashed and snapshotted only while enabled, so
    /// default worlds are byte-identical to before.
    pub fn set_contact_force_events(
        &mut self,
        enabled: bool,
        threshold: f32,
    ) -> Result<(), PhysicsError> {
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(PhysicsError::InvalidData(
                "contact force threshold must be finite and >= 0".to_string(),
            ));
        }
        let mut handles = Vec::new();
        for record in self.records.values() {
            for collider in &record.colliders {
                handles.push(collider.handle);
            }
        }
        for handle in handles {
            if let Some(collider) = self.inner.colliders.get_mut(handle) {
                collider.set_active_events(if enabled {
                    ActiveEvents::COLLISION_EVENTS | ActiveEvents::CONTACT_FORCE_EVENTS
                } else {
                    ActiveEvents::COLLISION_EVENTS
                });
                collider.set_contact_force_event_threshold(if enabled { threshold } else { 0.0 });
            }
        }
        self.contact_force_enabled = enabled;
        self.contact_force_threshold = if enabled { threshold } else { 0.0 };
        Ok(())
    }

    /// First hit along a normalised ray, excluding the observer if present.
    /// An excluded entity without a body excludes nothing.
    pub fn raycast(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        max_distance: f32,
        solid: bool,
        exclude: Option<EntityId>,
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
            let mut filter = QueryFilter::default().predicate(&predicate);
            if let Some(record) = exclude.and_then(|entity| self.records.get(&entity)) {
                filter = filter.exclude_rigid_body(record.body);
            }
            self.inner
                .cast_ray_and_get_normal(&ray, max_distance, solid, filter)
        } else {
            self.direct_raycast(&ray, max_distance, solid, exclude)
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
        exclude: Option<EntityId>,
    ) -> Result<(), PhysicsError> {
        self.cast_rays_distance(origin, directions, max_distance, exclude, out)
    }

    /// Casts solid rays into the scene, writing only their distances.
    pub fn cast_rays_distance(
        &self,
        origin: [f32; 3],
        directions: &[[f32; 3]],
        max_distance: f32,
        exclude: Option<EntityId>,
        out: &mut [f32],
    ) -> Result<(), PhysicsError> {
        if out.len() < directions.len() {
            return Err(PhysicsError::InvalidData(format!(
                "lidar output buffer has {} slots for {} rays",
                out.len(),
                directions.len()
            )));
        }
        if !origin.iter().all(|value| value.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "ray origin must be finite".to_string(),
            ));
        }
        if !max_distance.is_finite() || max_distance <= 0.0 {
            return Err(PhysicsError::InvalidDistance(max_distance));
        }
        let origin_vector = Vector::new(origin[0], origin[1], origin[2]);
        let predicate = |_handle: ColliderHandle, collider: &Collider| {
            collider.is_enabled()
                && collider.parent().is_none_or(|parent| {
                    self.inner
                        .bodies
                        .get(parent)
                        .is_some_and(|body| body.is_enabled())
                })
        };
        let mut filter = QueryFilter::default().predicate(&predicate);
        if let Some(record) = exclude.and_then(|entity| self.records.get(&entity)) {
            filter = filter.exclude_rigid_body(record.body);
        }
        let pipeline = self.inner.query_pipeline_with_filter(filter);
        for (index, direction) in directions.iter().enumerate() {
            if !direction.iter().all(|value| value.is_finite()) {
                return Err(PhysicsError::InvalidDirection(*direction));
            }
            let mut dir = Vector::new(direction[0], direction[1], direction[2]);
            let length = dir.length();
            if !length.is_finite() || length < 1e-6 {
                return Err(PhysicsError::InvalidDirection(*direction));
            }
            dir /= length;
            let ray = Ray {
                origin: origin_vector,
                dir,
            };
            let distance = if self.queries_ready {
                pipeline
                    .cast_ray(&ray, max_distance, true)
                    .map_or(max_distance, |(_, distance)| distance)
            } else {
                self.direct_raycast_distance(&ray, max_distance, exclude)
                    .unwrap_or(max_distance)
            };
            // A zero distance is always `+0.0`. The sign of a zero out of
            // rapier/parry depends on the compiler (+0.0 under rustc 1.95,
            // -0.0 under 1.100), and observations are compared bitwise, so the
            // guarantee is made here instead of inherited.
            out[index] = if distance == 0.0 { 0.0 } else { distance };
        }
        Ok(())
    }

    /// Appends every entity whose collider overlaps a sphere.
    pub fn overlap_sphere(
        &self,
        center: [f32; 3],
        radius: f32,
        out: &mut Vec<EntityId>,
        exclude: Option<EntityId>,
    ) -> Result<(), PhysicsError> {
        if !center.iter().all(|value| value.is_finite()) || !radius.is_finite() || radius <= 0.0 {
            return Err(PhysicsError::InvalidShape);
        }
        let ball = Ball::new(radius);
        let pose = Pose::from_translation(Vector::new(center[0], center[1], center[2]));
        out.clear();
        for (entity, record) in &self.records {
            if Some(*entity) == exclude || !self.record_queryable(record) {
                continue;
            }
            let Some(collider) = self.inner.colliders.get(record.colliders[0].handle) else {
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
        exclude: Option<EntityId>,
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
            if Some(*entity) == exclude || !self.record_queryable(record) {
                continue;
            }
            let Some(collider) = self.inner.colliders.get(record.colliders[0].handle) else {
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

    /// Removes a body and its collider from the world. The entity id is
    /// retired for the rest of the episode: reinserting it is an error
    /// (snapshot restores rewind that history with the rest of the state).
    /// Rapier handles may be reused internally; canonical records are the
    /// only iteration order, so reuse is invisible.
    pub fn remove_body(&mut self, entity: EntityId) -> Result<(), PhysicsError> {
        let record = self
            .records
            .remove(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        // Removing the body also removes its attached collider.
        let _ = self.inner.bodies.remove(
            record.body,
            &mut self.inner.islands,
            &mut self.inner.colliders,
            &mut self.inner.impulse_joints,
            &mut self.inner.multibody_joints,
            &mut self.inner.soft_bodies,
            true,
        );
        self.events
            .retain(|event| event.a != entity && event.b != entity);
        self.contact_forces
            .retain(|summary| summary.a != entity && summary.b != entity);
        // Rapier detached every impulse joint attached to the removed body;
        // drop the matching canonical records so live, in-memory-fork and
        // snapshot-restored worlds describe (and hash) the same joints.
        self.joints
            .retain(|_, joint| joint.desc.body_a != entity && joint.desc.body_b != entity);
        self.removed.insert(entity);
        Ok(())
    }

    /// Inserts an impulse joint between two existing bodies. The desc is
    /// validated before rapier sees it (finite anchors, sane motor/limits
    /// per kind, canonical axis), then canonicalised from the live joint
    /// data so records, hash and snapshot rebuilds agree.
    pub fn insert_joint(&mut self, desc: JointDesc) -> Result<JointId, PhysicsError> {
        let record_a = self
            .records
            .get(&desc.body_a)
            .ok_or(PhysicsError::UnknownEntity(desc.body_a))?;
        let record_b = self
            .records
            .get(&desc.body_b)
            .ok_or(PhysicsError::UnknownEntity(desc.body_b))?;
        if desc.body_a == desc.body_b {
            return Err(PhysicsError::InvalidData(
                "a joint cannot attach a body to itself".to_string(),
            ));
        }
        if !desc
            .anchor_a
            .iter()
            .chain(desc.anchor_b.iter())
            .all(|value| value.is_finite())
        {
            return Err(PhysicsError::InvalidData(
                "joint anchors must be finite".to_string(),
            ));
        }
        let handle_a = record_a.body;
        let handle_b = record_b.body;
        let anchor_a = Vector::new(desc.anchor_a[0], desc.anchor_a[1], desc.anchor_a[2]);
        let anchor_b = Vector::new(desc.anchor_b[0], desc.anchor_b[1], desc.anchor_b[2]);
        let generic: GenericJoint = match &desc.kind {
            JointKindSpec::Fixed => FixedJointBuilder::new()
                .local_anchor1(anchor_a)
                .local_anchor2(anchor_b)
                .contacts_enabled(desc.contacts_enabled)
                .build()
                .into(),
            JointKindSpec::Revolute { axis } => {
                validate_axis(*axis)?;
                validate_limits_motor(&desc, true)?;
                let mut builder = RevoluteJointBuilder::new(Vector::new(axis[0], axis[1], axis[2]))
                    .local_anchor1(anchor_a)
                    .local_anchor2(anchor_b)
                    .contacts_enabled(desc.contacts_enabled);
                if let Some(limits) = desc.limits {
                    builder = builder.limits(limits);
                }
                if let Some(spec) = desc.motor {
                    builder = builder
                        .motor_position(spec.target_pos, spec.stiffness, spec.damping)
                        .motor_max_force(spec.max_force);
                }
                builder.build().into()
            }
            JointKindSpec::Prismatic { axis } => {
                validate_axis(*axis)?;
                validate_limits_motor(&desc, true)?;
                let mut builder =
                    PrismaticJointBuilder::new(Vector::new(axis[0], axis[1], axis[2]))
                        .local_anchor1(anchor_a)
                        .local_anchor2(anchor_b)
                        .contacts_enabled(desc.contacts_enabled);
                if let Some(limits) = desc.limits {
                    builder = builder.limits(limits);
                }
                if let Some(spec) = desc.motor {
                    builder = builder
                        .set_motor(spec.target_pos, 0.0, spec.stiffness, spec.damping)
                        .motor_max_force(spec.max_force);
                }
                builder.build().into()
            }
            JointKindSpec::Spherical => {
                validate_limits_motor(&desc, false)?;
                SphericalJointBuilder::new()
                    .local_anchor1(anchor_a)
                    .local_anchor2(anchor_b)
                    .contacts_enabled(desc.contacts_enabled)
                    .build()
                    .into()
            }
            JointKindSpec::Spring {
                rest_length,
                stiffness,
                damping,
            } => {
                validate_limits_motor(&desc, false)?;
                if !rest_length.is_finite() || *rest_length <= 0.0 {
                    return Err(PhysicsError::InvalidData(
                        "spring rest_length must be finite and positive".to_string(),
                    ));
                }
                if !stiffness.is_finite() || *stiffness <= 0.0 {
                    return Err(PhysicsError::InvalidData(
                        "spring stiffness must be finite and positive".to_string(),
                    ));
                }
                if !damping.is_finite() || *damping < 0.0 {
                    return Err(PhysicsError::InvalidData(
                        "spring damping must be finite and nonnegative".to_string(),
                    ));
                }
                SpringJointBuilder::new(*rest_length, *stiffness, *damping)
                    .local_anchor1(anchor_a)
                    .local_anchor2(anchor_b)
                    .contacts_enabled(desc.contacts_enabled)
                    .build()
                    .into()
            }
        };
        let handle = self
            .inner
            .impulse_joints
            .insert(handle_a, handle_b, generic, true);
        let canonical = desc_from_live(self, handle).ok_or_else(|| {
            PhysicsError::InvalidData("joint could not be read back after insert".to_string())
        })?;
        let id = JointId(self.next_joint_id);
        self.next_joint_id = self.next_joint_id.saturating_add(1);
        self.joints.insert(
            id,
            JointRecord {
                handle,
                desc: canonical,
            },
        );
        Ok(id)
    }

    /// All live joints in id order.
    pub fn joints(&self) -> Vec<(JointId, JointDesc)> {
        self.joints
            .iter()
            .map(|(id, record)| (*id, record.desc.clone()))
            .collect()
    }

    /// Removes a joint by id.
    pub fn remove_joint(&mut self, id: JointId) -> Result<(), PhysicsError> {
        let record = self
            .joints
            .remove(&id)
            .ok_or_else(|| PhysicsError::InvalidData(format!("unknown joint {}", id.raw())))?;
        let _ = self.inner.impulse_joints.remove(record.handle, true);
        Ok(())
    }

    /// Sets a revolute/prismatic motor's target position (the desc record
    /// follows, so the hash tracks the change).
    pub fn set_motor_target(&mut self, id: JointId, target_pos: f32) -> Result<(), PhysicsError> {
        if !target_pos.is_finite() {
            return Err(PhysicsError::InvalidData(
                "motor target must be finite".to_string(),
            ));
        }
        let record = self
            .joints
            .get_mut(&id)
            .ok_or_else(|| PhysicsError::InvalidData(format!("unknown joint {}", id.raw())))?;
        let axis = match record.desc.kind {
            JointKindSpec::Revolute { .. } => JointAxis::AngX,
            JointKindSpec::Prismatic { .. } => JointAxis::LinX,
            _ => {
                return Err(PhysicsError::InvalidData(
                    "only revolute/prismatic joints have motors".to_string(),
                ))
            }
        };
        if record.desc.motor.is_none() {
            return Err(PhysicsError::InvalidData("joint has no motor".to_string()));
        }
        let handle = record.handle;
        record.desc.motor = record.desc.motor.map(|mut motor| {
            motor.target_pos = target_pos;
            motor
        });
        let joint =
            self.inner
                .impulse_joints
                .get_mut(handle, true)
                .ok_or(PhysicsError::InvalidData(
                    "joint handle missing".to_string(),
                ))?;
        let (stiffness, damping) = match joint.data.motor(axis) {
            Some(motor) => (motor.stiffness, motor.damping),
            None => return Err(PhysicsError::InvalidData("joint has no motor".to_string())),
        };
        joint
            .data
            .set_motor_position(axis, target_pos, stiffness, damping);
        Ok(())
    }

    /// Sets the target pose a kinematic-position body moves to over the
    /// next tick (and holds until replaced). The target is part of the
    /// hashed state. Errors on non-kinematic-position bodies.
    pub fn set_kinematic_position(
        &mut self,
        entity: EntityId,
        translation: [f32; 3],
        rotation: [f32; 4],
    ) -> Result<(), PhysicsError> {
        if !translation.iter().all(|value| value.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "kinematic translation must be finite".to_string(),
            ));
        }
        let rotation = unit_quat(rotation)?;
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        if body.body_type() != RigidBodyType::KinematicPositionBased {
            return Err(PhysicsError::InvalidData(format!(
                "entity {} is not a kinematic-position body",
                entity.raw()
            )));
        }
        body.set_next_kinematic_position(Pose::from_parts(
            Vector::new(translation[0], translation[1], translation[2]),
            rotation,
        ));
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

    /// Applies an angular impulse (the rotational analogue of
    /// [`Self::apply_impulse`]).
    pub fn apply_torque_impulse(
        &mut self,
        entity: EntityId,
        torque_impulse: [f32; 3],
    ) -> Result<(), PhysicsError> {
        if !torque_impulse.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "torque impulse must be finite".to_string(),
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
        body.apply_torque_impulse(
            Vector::new(torque_impulse[0], torque_impulse[1], torque_impulse[2]),
            true,
        );
        Ok(())
    }

    /// Number of recorded runtime edits (the edit digest length).
    pub fn edit_count(&self) -> usize {
        self.edits.len()
    }

    /// Refuses a new edit once the episode's [`EDIT_BUDGET`] is spent.
    fn check_edit_budget(&self) -> Result<(), PhysicsError> {
        if self.edits.len() >= EDIT_BUDGET {
            return Err(PhysicsError::InvalidData(format!(
                "the episode's edit budget of {EDIT_BUDGET} is spent; reset the env to edit again"
            )));
        }
        Ok(())
    }

    /// The refusals a spawn edit can hit before the body is built (edit
    /// budget, position and velocity bounds). Callers that allocate an
    /// entity id first run this before allocating, so a refused spawn leaves
    /// no trace anywhere.
    pub fn check_spawn_edit(
        &self,
        translation: [f32; 3],
        linvel: [f32; 3],
    ) -> Result<(), PhysicsError> {
        self.check_edit_budget()?;
        check_within(&translation, EDIT_MAX_POSITION, "spawn position")?;
        check_within(&linvel, EDIT_MAX_VELOCITY, "spawn linear velocity")
    }

    /// Inserts a body and records the edit in the digest. Everything else
    /// in the world behaves exactly like [`Self::insert_body`], after the
    /// edit budget and the position/velocity bounds are checked.
    pub fn insert_body_edit(&mut self, desc: BodyDesc) -> Result<(), PhysicsError> {
        self.check_spawn_edit(desc.translation, desc.linvel)?;
        check_within(&desc.angvel, EDIT_MAX_VELOCITY, "spawn angular velocity")?;
        let bytes = encode_body_desc_edit(&desc);
        self.insert_body(desc)?;
        self.edits.push(bytes);
        Ok(())
    }

    /// Removes a body and records the edit in the digest.
    pub fn remove_body_edit(&mut self, entity: EntityId) -> Result<(), PhysicsError> {
        self.check_edit_budget()?;
        let mut writer = CanonicalWriter::new();
        writer.write_u8(1);
        writer.write_u64(entity.raw());
        let bytes = writer.into_bytes();
        self.remove_body(entity)?;
        self.edits.push(bytes);
        Ok(())
    }

    /// Applies the present fields of a partial body update and records
    /// the edit. All values are validated before anything is mutated, so
    /// a rejected update leaves the body untouched. For
    /// kinematic-position bodies a translation/rotation field sets the
    /// kinematic target (the missing pose component keeps its current
    /// value); for every other kind it teleports the current pose.
    #[allow(clippy::too_many_arguments)]
    pub fn set_body_edit(
        &mut self,
        entity: EntityId,
        translation: Option<[f32; 3]>,
        rotation: Option<[f32; 4]>,
        linvel: Option<[f32; 3]>,
        angvel: Option<[f32; 3]>,
        enabled: Option<bool>,
    ) -> Result<(), PhysicsError> {
        self.check_edit_budget()?;
        if let Some(values) = translation {
            check_within(&values, EDIT_MAX_POSITION, "translation")?;
        }
        if let Some(values) = linvel {
            check_within(&values, EDIT_MAX_VELOCITY, "linear velocity")?;
        }
        if let Some(values) = angvel {
            check_within(&values, EDIT_MAX_VELOCITY, "angular velocity")?;
        }
        let normalised_rotation = match rotation {
            Some(values) => Some(unit_quat(values)?),
            None => None,
        };
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let body = self
            .inner
            .bodies
            .get_mut(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        if body.body_type() == RigidBodyType::KinematicPositionBased
            && (translation.is_some() || normalised_rotation.is_some())
        {
            let target_translation = match translation {
                Some(values) => Vector::new(values[0], values[1], values[2]),
                None => body.translation(),
            };
            let target_rotation = match normalised_rotation {
                Some(value) => value,
                None => *body.rotation(),
            };
            body.set_next_kinematic_position(Pose::from_parts(target_translation, target_rotation));
        } else {
            if let Some(values) = translation {
                body.set_translation(Vector::new(values[0], values[1], values[2]), true);
            }
            if let Some(value) = normalised_rotation {
                body.set_rotation(value, true);
            }
        }
        if let Some(values) = linvel {
            body.set_linvel(Vector::new(values[0], values[1], values[2]), true);
        }
        if let Some(values) = angvel {
            body.set_angvel(Vector::new(values[0], values[1], values[2]), true);
        }
        if let Some(value) = enabled {
            body.set_enabled(value);
        }
        // Record after applying: the digest encodes the normalised
        // rotation actually applied, so replay is bit-identical.
        let mut writer = CanonicalWriter::new();
        writer.write_u8(2);
        writer.write_u64(entity.raw());
        match translation {
            Some(values) => {
                writer.write_bool(true);
                for value in values {
                    writer.write_f32(value);
                }
            }
            None => writer.write_bool(false),
        }
        match rotation {
            Some(values) => {
                writer.write_bool(true);
                let unit = unit_quat(values)?;
                for value in [unit.x, unit.y, unit.z, unit.w] {
                    writer.write_f32(value);
                }
            }
            None => writer.write_bool(false),
        }
        match linvel {
            Some(values) => {
                writer.write_bool(true);
                for value in values {
                    writer.write_f32(value);
                }
            }
            None => writer.write_bool(false),
        }
        match angvel {
            Some(values) => {
                writer.write_bool(true);
                for value in values {
                    writer.write_f32(value);
                }
            }
            None => writer.write_bool(false),
        }
        match enabled {
            Some(value) => {
                writer.write_bool(true);
                writer.write_bool(value);
            }
            None => writer.write_bool(false),
        }
        self.edits.push(writer.into_bytes());
        Ok(())
    }

    /// Applies a linear (and optional angular) impulse and records the edit.
    pub fn apply_impulse_edit(
        &mut self,
        entity: EntityId,
        impulse: [f32; 3],
        angular_impulse: Option<[f32; 3]>,
    ) -> Result<(), PhysicsError> {
        self.check_edit_budget()?;
        if !impulse.iter().all(|component| component.is_finite()) {
            return Err(PhysicsError::InvalidData(
                "impulse must be finite".to_string(),
            ));
        }
        if let Some(values) = angular_impulse {
            if !values.iter().all(|component| component.is_finite()) {
                return Err(PhysicsError::InvalidData(
                    "angular impulse must be finite".to_string(),
                ));
            }
        }
        // Apply the impulse to a throwaway copy of the body first: a huge
        // finite impulse overflows the velocity to infinity, which would
        // poison the world hash. Checking the copy is exact (same arithmetic)
        // and leaves the real body, its activation state and the edit digest
        // untouched when the edit is refused, so trace replay stays valid.
        let record = self
            .records
            .get(&entity)
            .ok_or(PhysicsError::UnknownEntity(entity))?;
        let mut probe = self
            .inner
            .bodies
            .get(record.body)
            .ok_or(PhysicsError::UnknownEntity(entity))?
            .clone();
        probe.apply_impulse(Vector::new(impulse[0], impulse[1], impulse[2]), false);
        if let Some(values) = angular_impulse {
            probe.apply_torque_impulse(Vector::new(values[0], values[1], values[2]), false);
        }
        check_within(
            &vector_to_array(probe.linvel()),
            EDIT_MAX_VELOCITY,
            "linear velocity after the impulse",
        )?;
        check_within(
            &vector_to_array(probe.angvel()),
            EDIT_MAX_VELOCITY,
            "angular velocity after the impulse",
        )?;
        let mut writer = CanonicalWriter::new();
        writer.write_u8(3);
        writer.write_u64(entity.raw());
        for value in impulse {
            writer.write_f32(value);
        }
        match angular_impulse {
            Some(values) => {
                writer.write_bool(true);
                for value in values {
                    writer.write_f32(value);
                }
            }
            None => writer.write_bool(false),
        }
        let bytes = writer.into_bytes();
        self.apply_impulse(entity, impulse)?;
        if let Some(values) = angular_impulse {
            self.apply_torque_impulse(entity, values)?;
        }
        self.edits.push(bytes);
        Ok(())
    }

    /// Canonical description of the physics state, in entity order.
    pub fn hash_into(&self, hasher: &mut CanonicalHasher) {
        let mut sink = BatchedHashSink::new(hasher);
        self.emit_hash(&mut sink);
        sink.finish();
    }

    fn write_shape_hash<S: HashSink>(&self, hasher: &mut S, shape: &ColliderShape) {
        match shape {
            ColliderShape::Cuboid { half_extents } => {
                hasher.write_u8(0);
                for value in half_extents {
                    hasher.write_f32(*value);
                }
            }
            ColliderShape::Ball { radius } => {
                hasher.write_u8(1);
                hasher.write_f32(*radius);
            }
            ColliderShape::CapsuleY {
                half_height,
                radius,
            } => {
                hasher.write_u8(2);
                hasher.write_f32(*half_height);
                hasher.write_f32(*radius);
            }
            ColliderShape::Cylinder {
                half_height,
                radius,
            } => {
                hasher.write_u8(3);
                hasher.write_f32(*half_height);
                hasher.write_f32(*radius);
            }
            ColliderShape::ConvexHull { vertices } => {
                hasher.write_u8(4);
                hasher.write_u32(vertices.len() as u32);
                for vertex in vertices {
                    hasher.write_f32s(vertex);
                }
            }
            ColliderShape::Heightfield {
                heights,
                nx,
                nz,
                cell_size,
            } => {
                hasher.write_u8(5);
                hasher.write_u32(*nx);
                hasher.write_u32(*nz);
                hasher.write_f32(*cell_size);
                hasher.write_f32s(heights);
            }
            ColliderShape::HalfSpace { normal } => {
                hasher.write_u8(6);
                hasher.write_f32s(normal);
            }
        }
    }

    fn emit_collider_hash<S: HashSink>(&self, hasher: &mut S, handle: ColliderHandle) {
        match self.inner.colliders.get(handle) {
            Some(collider) => {
                hasher.write_bool(true);
                hasher.write_bool(collider.is_enabled());
                let (values, len) = collider_float_values(collider);
                hasher.write_f32s(&values[..len]);
                hasher.write_u8(collider.friction_combine_rule() as u8);
                hasher.write_u8(collider.restitution_combine_rule() as u8);
                hasher.write_bool(collider.is_sensor());
                hasher.write_bool(collider.position_wrt_parent().is_some());
                hasher.write_u32(collider.active_hooks().bits());
                hasher.write_u32(collider.active_events().bits());
                hasher.write_u16(collider.active_collision_types().bits());
                for groups in [collider.collision_groups(), collider.solver_groups()] {
                    hasher.write_u32(groups.memberships.bits());
                    hasher.write_u32(groups.filter.bits());
                    hasher.write_u8(groups.test_mode as u8);
                }
            }
            None => hasher.write_bool(false),
        }
    }

    fn emit_hash<S: HashSink>(&self, hasher: &mut S) {
        hasher.write_u8(HASH_LAYOUT_VERSION);
        hasher.write_f32(self.dt);
        hasher.write_bool(self.queries_ready);
        let parameters = &self.inner.integration_parameters;
        hasher.write_f32s(&integration_floats(parameters));
        for value in [
            parameters.num_solver_iterations,
            parameters.num_internal_pgs_iterations,
            parameters.num_internal_stabilization_iterations,
            parameters.max_ccd_substeps,
            parameters.soft_bodies.max_extra_substeps,
        ] {
            hasher.write_u64(value as u64);
        }
        let recovery = &parameters.soft_bodies.recovery;
        for value in [
            parameters.contact_clustering,
            parameters.contact_recycling,
            parameters.friction_in_bias_pass,
            parameters.warmstart_joints,
            recovery.authored_velocity_margin,
            recovery.edge_speculation,
            recovery.inverted_cell_detection,
            recovery.self_crossing_detection,
            recovery.detection_motion_gating,
            recovery.cross_body_detection,
            recovery.self_stand_down,
            recovery.cross_body_expel_gate,
            recovery.edge_stand_down,
            recovery.crossing_repulsion,
            recovery.crossing_repulsion_guide,
            recovery.crossing_repulsion_self_guide,
            recovery.overlap_constraints,
            recovery.overlap_rigid,
            recovery.overlap_skip_self_tangled,
            recovery.overlap_edge_stand_down,
            recovery.overlap_skin_volume,
            recovery.overlap_self_regions,
            recovery.overlap_normal_push,
            recovery.overlap_multi_volume,
        ] {
            hasher.write_bool(value);
        }
        hasher.write_u8(parameters.friction_model as u8);
        hasher.write_u8(recovery.overlap_patch_constraints as u8);
        hasher.write_u32(recovery.overlap_split);
        hasher.write_u32(recovery.overlap_patience);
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
            self.write_shape_hash(hasher, &record.shape);
            match self.inner.bodies.get(record.body) {
                Some(body) => {
                    hasher.write_bool(true);
                    hasher.write_bool(body.is_enabled());
                    hasher.write_f32s(&body_floats(body));
                    hasher.write_u8(body.locked_axes().bits());
                    hasher.write_u8(body.dominance_group() as u8);
                    hasher.write_bool(body.is_ccd_enabled());
                    hasher.write_u64(body.additional_solver_iterations() as u64);
                    hasher.write_u64(body.additional_pgs_iterations() as u64);
                    match body.mass_properties().additional_local_mprops.as_deref() {
                        None => hasher.write_u8(0),
                        Some(RigidBodyAdditionalMassProps::Mass(mass)) => {
                            hasher.write_u8(1);
                            hasher.write_f32(*mass);
                        }
                        Some(RigidBodyAdditionalMassProps::MassProps(properties)) => {
                            hasher.write_u8(2);
                            hasher.write_f32s(&mass_properties_floats(*properties));
                        }
                    }
                }
                None => hasher.write_bool(false),
            }
            self.emit_collider_hash(hasher, record.colliders[0].handle);
            // Extension (PR-b): compound colliders beyond the primary,
            // only when present, so single-collider bodies hash as before.
            if record.colliders.len() > 1 {
                hasher.write_u8(0xE2);
                hasher.write_u32(record.colliders.len() as u32);
                for extra in &record.colliders[1..] {
                    self.write_shape_hash(hasher, &extra.shape);
                    hasher.write_u16(extra.semantic);
                    self.emit_collider_hash(hasher, extra.handle);
                }
            }
            // Extension (PR-a): only kinematic-position bodies, so every
            // pre-existing body's hash stream is unchanged.
            if record.kind == BodyKind::KinematicPosition {
                hasher.write_u8(0xE1);
                match self.inner.bodies.get(record.body) {
                    Some(body) => {
                        hasher.write_bool(true);
                        hasher.write_f32s(&pose_floats(body.next_position()));
                    }
                    None => hasher.write_bool(false),
                }
            }
        }
        // Extension (PR-b): joints, only when present, written once for the
        // whole world in canonical key order (not once per body).
        if !self.joints.is_empty() {
            hasher.write_u8(0xE3);
            let mut sorted: Vec<&JointRecord> = self.joints.values().collect();
            sorted.sort_by_key(|record| joint_sort_key(&record.desc));
            hasher.write_u64(sorted.len() as u64);
            for record in sorted {
                let desc = &record.desc;
                hasher.write_u64(desc.body_a.raw());
                hasher.write_u64(desc.body_b.raw());
                hasher.write_u8(kind_tag(&desc.kind));
                hasher.write_f32s(&desc.anchor_a);
                hasher.write_f32s(&desc.anchor_b);
                match &desc.kind {
                    JointKindSpec::Revolute { axis } | JointKindSpec::Prismatic { axis } => {
                        hasher.write_f32s(axis);
                    }
                    JointKindSpec::Spring {
                        rest_length,
                        stiffness,
                        damping,
                    } => {
                        hasher.write_f32(*rest_length);
                        hasher.write_f32(*stiffness);
                        hasher.write_f32(*damping);
                    }
                    _ => {}
                }
                match desc.limits {
                    Some([min, max]) => {
                        hasher.write_bool(true);
                        hasher.write_f32(min);
                        hasher.write_f32(max);
                    }
                    None => hasher.write_bool(false),
                }
                match desc.motor {
                    Some(motor) => {
                        hasher.write_bool(true);
                        hasher.write_f32(motor.target_pos);
                        hasher.write_f32(motor.stiffness);
                        hasher.write_f32(motor.damping);
                        hasher.write_f32(motor.max_force);
                    }
                    None => hasher.write_bool(false),
                }
                hasher.write_bool(desc.contacts_enabled);
            }
        }
        // Extension (PR-c): contact-force opt-in, only while enabled, so
        // default worlds hash exactly as before.
        if self.contact_force_enabled {
            hasher.write_u8(0xE4);
            hasher.write_f32(self.contact_force_threshold);
        }
        // Extension (PR-c): the recorded edit digest, only when edits
        // were applied, so unedited worlds hash exactly as before.
        if !self.edits.is_empty() {
            hasher.write_u8(0xE5);
            hasher.write_u64(self.edits.len() as u64);
            for edit in &self.edits {
                hasher.write_u64(edit.len() as u64);
                for byte in edit {
                    hasher.write_u8(*byte);
                }
            }
        }
    }

    /// Full physics snapshot payload.
    pub fn snapshot(&self) -> Result<Vec<u8>, PhysicsError> {
        self.snapshot_recording(RAPIER_VERSION)
    }

    fn snapshot_recording(&self, rapier_version: &str) -> Result<Vec<u8>, PhysicsError> {
        let encoded = bincode::serialize(&self.inner)
            .map_err(|error| PhysicsError::SnapshotEncode(error.to_string()))?;
        let mut writer = CanonicalWriter::with_capacity(encoded.len() + 32);
        writer.write_u8(SNAPSHOT_VERSION);
        writer.write_str(rapier_version);
        writer.write_bool(self.queries_ready);
        writer.write_bytes(&encoded);
        if !self.edits.is_empty() || self.contact_force_enabled {
            writer.write_u8(1);
            writer.write_u64(self.edits.len() as u64);
            for edit in &self.edits {
                writer.write_bytes(edit);
            }
            writer.write_bool(self.contact_force_enabled);
            writer.write_f32(self.contact_force_threshold);
        }
        Ok(writer.into_bytes())
    }

    /// Restores a snapshot payload produced by [`Self::snapshot`].
    ///
    /// The payload is fully decoded and validated before anything is touched,
    /// so a failure leaves this world unchanged. The decoded state is then
    /// moved into the existing Rapier world: its pipeline and CCD workspaces
    /// (solver, contact and constraint buffers) survive, so the first step
    /// after a restore does not re-grow them.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        let state = SimState::decode(bytes)?;
        self.install(state);
        Ok(())
    }

    /// Independent in-memory copy of this world, without encoding it.
    ///
    /// Equivalent to restoring [`Self::snapshot`] into a new world (invariant
    /// D14): the simulation sets are copied field by field and the reusable
    /// workspaces start empty, exactly as they do after a decode. Pending
    /// contact events are not carried over, which matches a restore as well.
    pub fn fork_in_memory(&self) -> Self {
        let state = SimState::copy_of(self);
        Self {
            inner: RapierWorld {
                gravity: state.gravity,
                integration_parameters: state.integration_parameters,
                physics_pipeline: PhysicsPipeline::new(),
                collision_pipeline: CollisionPipeline::new(),
                islands: state.islands,
                broad_phase: state.broad_phase,
                narrow_phase: state.narrow_phase,
                bodies: state.bodies,
                colliders: state.colliders,
                impulse_joints: state.impulse_joints,
                multibody_joints: state.multibody_joints,
                soft_bodies: state.soft_bodies,
                ccd_solver: CCDSolver::new(),
            },
            records: state.records,
            dt: state.integration_parameters.dt,
            events: Vec::new(),
            queries_ready: state.queries_ready,
            removed: state.removed,
            joints: state.joints,
            next_joint_id: state.next_joint_id,
            contact_forces: Vec::new(),
            edits: state.edits,
            contact_force_enabled: state.contact_force_enabled,
            contact_force_threshold: state.contact_force_threshold,
        }
    }

    /// Replaces this world's simulation state with a copy of `source`'s,
    /// keeping this world's pipeline and CCD workspaces warm.
    ///
    /// Afterwards the world behaves exactly like `source.fork_in_memory()`
    /// (invariant D14). Cannot fail.
    pub fn restore_from(&mut self, source: &Self) {
        self.install(SimState::copy_of(source));
    }

    /// Moves the simulation state of `other` into this world, keeping this
    /// world's pipeline and CCD workspaces. `other` is consumed.
    pub fn adopt_state(&mut self, other: Self) {
        self.install(SimState::take(other));
    }

    fn install(&mut self, state: SimState) {
        let has_joints =
            !state.impulse_joints.is_empty() || state.multibody_joints.iter().next().is_some();
        self.dt = state.integration_parameters.dt;
        self.inner.gravity = state.gravity;
        self.inner.integration_parameters = state.integration_parameters;
        self.inner.islands = state.islands;
        self.inner.broad_phase = state.broad_phase;
        self.inner.narrow_phase = state.narrow_phase;
        self.inner.bodies = state.bodies;
        self.inner.colliders = state.colliders;
        self.inner.impulse_joints = state.impulse_joints;
        self.inner.multibody_joints = state.multibody_joints;
        self.inner.soft_bodies = state.soft_bodies;
        self.records = state.records;
        self.removed = state.removed;
        self.joints = state.joints;
        self.next_joint_id = state.next_joint_id;
        self.edits = state.edits;
        self.contact_force_enabled = state.contact_force_enabled;
        self.contact_force_threshold = state.contact_force_threshold;
        self.events.clear();
        self.contact_forces.clear();
        self.queries_ready = state.queries_ready;
        self.inner.ccd_solver.invalidate_fixed_targets_cache();
        if has_joints {
            // Rapier memoizes the active joint selection against a buffer owned
            // by the pipeline; a pipeline that did not build the installed
            // joints' memo must start over rather than trust it.
            self.inner.physics_pipeline = PhysicsPipeline::new();
        }
    }

    fn direct_raycast(
        &self,
        ray: &Ray,
        max_distance: f32,
        solid: bool,
        exclude: Option<EntityId>,
    ) -> Option<(ColliderHandle, RayIntersection)> {
        let mut best: Option<(ColliderHandle, RayIntersection, EntityId)> = None;
        for (entity, record) in &self.records {
            if Some(*entity) == exclude || !self.record_queryable(record) {
                continue;
            }
            for collider_record in &record.colliders {
                let Some(collider) = self.inner.colliders.get(collider_record.handle) else {
                    continue;
                };
                let Some(hit) = cast_ray_on_collider(collider, ray, max_distance, solid) else {
                    continue;
                };
                let better = match &best {
                    None => true,
                    Some((_, best_hit, best_entity)) => {
                        hit.time_of_impact < best_hit.time_of_impact
                            || (hit.time_of_impact == best_hit.time_of_impact
                                && *entity < *best_entity)
                    }
                };
                if better {
                    best = Some((collider_record.handle, hit, *entity));
                }
            }
        }
        best.map(|(handle, hit, _)| (handle, hit))
    }

    fn direct_raycast_distance(
        &self,
        ray: &Ray,
        max_distance: f32,
        exclude: Option<EntityId>,
    ) -> Option<f32> {
        let mut best: Option<(f32, EntityId)> = None;
        for (entity, record) in &self.records {
            if Some(*entity) == exclude || !self.record_queryable(record) {
                continue;
            }
            for collider_record in &record.colliders {
                let Some(collider) = self.inner.colliders.get(collider_record.handle) else {
                    continue;
                };
                let Some(distance) = cast_ray_distance_on_collider(collider, ray, max_distance)
                else {
                    continue;
                };
                let better = match best {
                    None => true,
                    Some((best_distance, best_entity)) => {
                        distance < best_distance
                            || (distance == best_distance && *entity < best_entity)
                    }
                };
                if better {
                    best = Some((distance, *entity));
                }
            }
        }
        best.map(|(distance, _)| distance)
    }
}

// These iterators cover the hash layout; restore validates additional readable
// floating-point state in rebuild_records.
fn mass_properties_floats(properties: MassProperties) -> [f32; 11] {
    let mut values = [0.0; 11];
    values[..3].copy_from_slice(&properties.local_com.to_array());
    values[3] = properties.inv_mass;
    values[4..7].copy_from_slice(&properties.inv_principal_inertia.to_array());
    values[7..].copy_from_slice(&properties.principal_inertia_local_frame.to_array());
    values
}

fn body_floats(body: &RigidBody) -> [f32; 47] {
    let properties = body.mass_properties();
    let inertia = properties.effective_world_inv_inertia;
    let mut values = [0.0; 47];
    values[..3].copy_from_slice(&body.translation().to_array());
    values[3..7].copy_from_slice(&body.rotation().to_array());
    values[7..10].copy_from_slice(&body.linvel().to_array());
    values[10..13].copy_from_slice(&body.angvel().to_array());
    values[13..16].copy_from_slice(&body.user_force().to_array());
    values[16..19].copy_from_slice(&body.user_torque().to_array());
    values[19..24].copy_from_slice(&[
        body.linear_damping(),
        body.angular_damping(),
        body.gravity_scale(),
        body.mass(),
        body.soft_ccd_prediction(),
    ]);
    values[24..35].copy_from_slice(&mass_properties_floats(properties.local_mprops));
    values[35..38].copy_from_slice(&properties.world_com.to_array());
    values[38..41].copy_from_slice(&properties.effective_inv_mass.to_array());
    values[41..].copy_from_slice(&[
        inertia.m11,
        inertia.m12,
        inertia.m13,
        inertia.m22,
        inertia.m23,
        inertia.m33,
    ]);
    values
}

fn pose_floats(pose: &Pose) -> [f32; 7] {
    [
        pose.translation.x,
        pose.translation.y,
        pose.translation.z,
        pose.rotation.x,
        pose.rotation.y,
        pose.rotation.z,
        pose.rotation.w,
    ]
}

fn collider_float_values(collider: &Collider) -> ([f32; 30], usize) {
    let mut values = [0.0; 30];
    values[..5].copy_from_slice(&[
        collider.friction(),
        collider.restitution(),
        collider.density(),
        collider.mass(),
        collider.contact_skin(),
    ]);
    values[5..16].copy_from_slice(&mass_properties_floats(collider.mass_properties()));
    values[16..23].copy_from_slice(&pose_floats(collider.position()));
    let len = if let Some(parent) = collider.position_wrt_parent() {
        values[23..].copy_from_slice(&pose_floats(parent));
        30
    } else {
        23
    };
    (values, len)
}

fn collider_floats(collider: &Collider) -> impl Iterator<Item = f32> {
    let (values, len) = collider_float_values(collider);
    values.into_iter().take(len)
}

fn integration_floats(parameters: &IntegrationParameters) -> [f32; 19] {
    let soft = &parameters.soft_bodies;
    [
        parameters.dt,
        parameters.min_ccd_dt,
        parameters.contact_softness.natural_frequency,
        parameters.contact_softness.damping_ratio,
        parameters.static_contact_softness.natural_frequency,
        parameters.static_contact_softness.damping_ratio,
        parameters.warmstart_coefficient,
        parameters.length_unit,
        parameters.normalized_allowed_linear_error,
        parameters.normalized_max_corrective_velocity,
        parameters.normalized_prediction_distance,
        parameters.normalized_max_linear_velocity,
        parameters.normalized_contact_recycle_distance,
        soft.resweep_strain,
        soft.contact_stiffening,
        soft.recovery.recovery_pace,
        soft.recovery.overlap_constraint_pace,
        soft.recovery.overlap_kept_depth,
        soft.recovery.overlap_progress_margin,
    ]
}

fn require_finite(
    values: impl IntoIterator<Item = f32>,
    field: &'static str,
) -> Result<(), PhysicsError> {
    if values.into_iter().all(f32::is_finite) {
        Ok(())
    } else {
        Err(PhysicsError::NonFiniteSnapshot(field))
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
    if let Some(cylinder) = shape.as_cylinder() {
        return cylinder.cast_ray_and_get_normal(pose, ray, max_distance, solid);
    }
    if let Some(hull) = shape.as_convex_polyhedron() {
        return hull.cast_ray_and_get_normal(pose, ray, max_distance, solid);
    }
    if let Some(heightfield) = shape.as_heightfield() {
        return heightfield.cast_ray_and_get_normal(pose, ray, max_distance, solid);
    }
    if let Some(half_space) = shape.as_halfspace() {
        return half_space.cast_ray_and_get_normal(pose, ray, max_distance, solid);
    }
    None
}

fn cast_ray_distance_on_collider(collider: &Collider, ray: &Ray, max_distance: f32) -> Option<f32> {
    let shape = collider.shape();
    let pose = collider.position();
    if let Some(ball) = shape.as_ball() {
        return ball.cast_ray(pose, ray, max_distance, true);
    }
    if let Some(cuboid) = shape.as_cuboid() {
        return cuboid.cast_ray(pose, ray, max_distance, true);
    }
    if let Some(capsule) = shape.as_capsule() {
        return capsule.cast_ray(pose, ray, max_distance, true);
    }
    if let Some(cylinder) = shape.as_cylinder() {
        return cylinder.cast_ray(pose, ray, max_distance, true);
    }
    if let Some(hull) = shape.as_convex_polyhedron() {
        return hull.cast_ray(pose, ray, max_distance, true);
    }
    if let Some(heightfield) = shape.as_heightfield() {
        return heightfield.cast_ray(pose, ray, max_distance, true);
    }
    if let Some(half_space) = shape.as_halfspace() {
        return half_space.cast_ray(pose, ray, max_distance, true);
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
    #[error("snapshot contains non-finite {0}")]
    NonFiniteSnapshot(&'static str),
    #[error("unsupported physics snapshot version {0}")]
    SnapshotVersion(u8),
    #[error("physics snapshot was recorded under rapier3d {found}, this build pins {expected}")]
    RapierVersionMismatch {
        found: String,
        expected: &'static str,
    },
    #[error("spatial query failed: {0}")]
    Query(String),
    #[error(transparent)]
    Core(#[from] CoreError),
}

#[derive(Default)]
struct CollisionCollector {
    events: Mutex<Vec<CollisionEvent>>,
    forces: Mutex<Vec<(ColliderHandle, ColliderHandle, f32)>>,
}

impl CollisionCollector {
    /// Raw collision events: the two colliders, the kind, and whether rapier
    /// flagged the pair as involving a sensor collider.
    fn take_events(&self) -> Vec<(ColliderHandle, ColliderHandle, ContactKind, bool)> {
        let mut guard = match self.events.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let events = std::mem::take(&mut *guard);
        events
            .into_iter()
            .map(|event| match event {
                CollisionEvent::Started(first, second, flags) => (
                    first,
                    second,
                    ContactKind::Started,
                    flags.contains(CollisionEventFlags::SENSOR),
                ),
                CollisionEvent::Stopped(first, second, flags) => (
                    first,
                    second,
                    ContactKind::Stopped,
                    flags.contains(CollisionEventFlags::SENSOR),
                ),
            })
            .collect()
    }

    fn take_forces(&self) -> Vec<(ColliderHandle, ColliderHandle, f32)> {
        let mut guard = match self.forces.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        std::mem::take(&mut *guard)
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
        contact_pair: &ContactPair,
        total_force_magnitude: Real,
    ) {
        if let Ok(mut guard) = self.forces.lock() {
            guard.push((
                contact_pair.collider1,
                contact_pair.collider2,
                total_force_magnitude,
            ));
        }
    }

    fn handle_soft_body_tear_event(&self, _soft_bodies: &SoftBodySet, _event: &SoftBodyTearEvent) {}
}

/// Canonical shape encoding for the edit digest (same tags and field
/// order as the shape hash, over a plain writer).
fn encode_shape_canonical(writer: &mut CanonicalWriter, shape: &ColliderShape) {
    match shape {
        ColliderShape::Cuboid { half_extents } => {
            writer.write_u8(0);
            for value in half_extents {
                writer.write_f32(*value);
            }
        }
        ColliderShape::Ball { radius } => {
            writer.write_u8(1);
            writer.write_f32(*radius);
        }
        ColliderShape::CapsuleY {
            half_height,
            radius,
        } => {
            writer.write_u8(2);
            writer.write_f32(*half_height);
            writer.write_f32(*radius);
        }
        ColliderShape::Cylinder {
            half_height,
            radius,
        } => {
            writer.write_u8(3);
            writer.write_f32(*half_height);
            writer.write_f32(*radius);
        }
        ColliderShape::ConvexHull { vertices } => {
            writer.write_u8(4);
            writer.write_u32(vertices.len() as u32);
            for vertex in vertices {
                for value in vertex {
                    writer.write_f32(*value);
                }
            }
        }
        ColliderShape::Heightfield {
            heights,
            nx,
            nz,
            cell_size,
        } => {
            writer.write_u8(5);
            writer.write_u32(*nx);
            writer.write_u32(*nz);
            writer.write_f32(*cell_size);
            for value in heights {
                writer.write_f32(*value);
            }
        }
        ColliderShape::HalfSpace { normal } => {
            writer.write_u8(6);
            for value in normal {
                writer.write_f32(*value);
            }
        }
    }
}

/// Canonical encoding of a spawn edit (kind 0): the full body desc, so
/// replaying the same protocol arguments reproduces the same bytes.
fn encode_body_desc_edit(desc: &BodyDesc) -> Vec<u8> {
    let mut writer = CanonicalWriter::with_capacity(128);
    writer.write_u8(0);
    writer.write_u64(desc.entity.raw());
    writer.write_u8(desc.kind.tag());
    encode_shape_canonical(&mut writer, &desc.shape);
    for value in desc
        .translation
        .iter()
        .chain(desc.rotation.iter())
        .chain(desc.linvel.iter())
        .chain(desc.angvel.iter())
    {
        writer.write_f32(*value);
    }
    for value in [
        desc.friction,
        desc.restitution,
        desc.density,
        desc.linear_damping,
        desc.angular_damping,
    ] {
        writer.write_f32(value);
    }
    writer.write_bool(desc.sensor);
    writer.write_u16(desc.semantic);
    writer.write_bool(desc.lock_rotation_xz);
    writer.write_u32(desc.groups.memberships);
    writer.write_u32(desc.groups.filter);
    writer.write_u64(desc.colliders.len() as u64);
    for collider in &desc.colliders {
        encode_shape_canonical(&mut writer, &collider.shape);
        for value in collider.translation.iter().chain(collider.rotation.iter()) {
            writer.write_f32(*value);
        }
        for value in [collider.friction, collider.restitution, collider.density] {
            writer.write_f32(value);
        }
        writer.write_bool(collider.sensor);
        writer.write_u16(collider.semantic);
        writer.write_u32(collider.groups.memberships);
        writer.write_u32(collider.groups.filter);
    }
    writer.into_bytes()
}

/// Builds a collider for `shape` and returns the canonical shape to
/// record (convex-hull points as stored by parry, half-space normal
/// normalised), so the record, the hash and snapshot rebuilds all agree.
/// Callers have already run `shape.is_valid()`, which keeps every parry
/// constructor below inside its stated preconditions (no panics on
/// degenerate user input: hull failure is an `InvalidShape` error).
fn build_collider(shape: &ColliderShape) -> Result<(ColliderBuilder, ColliderShape), PhysicsError> {
    match shape {
        ColliderShape::Cuboid { half_extents } => Ok((
            ColliderBuilder::cuboid(half_extents[0], half_extents[1], half_extents[2]),
            shape.clone(),
        )),
        ColliderShape::Ball { radius } => Ok((ColliderBuilder::ball(*radius), shape.clone())),
        ColliderShape::CapsuleY {
            half_height,
            radius,
        } => Ok((
            ColliderBuilder::capsule_y(*half_height, *radius),
            shape.clone(),
        )),
        ColliderShape::Cylinder {
            half_height,
            radius,
        } => Ok((
            ColliderBuilder::cylinder(*half_height, *radius),
            shape.clone(),
        )),
        ColliderShape::ConvexHull { vertices } => {
            let points: Vec<Vector> = vertices
                .iter()
                .map(|vertex| Vector::new(vertex[0], vertex[1], vertex[2]))
                .collect();
            let shared = rapier3d::parry::shape::SharedShape::convex_hull(&points)
                .ok_or(PhysicsError::InvalidShape)?;
            let hull = shared
                .as_convex_polyhedron()
                .ok_or(PhysicsError::InvalidShape)?;
            let canonical = ColliderShape::ConvexHull {
                vertices: hull
                    .points()
                    .iter()
                    .map(|point| vector_to_array(*point))
                    .collect(),
            };
            Ok((ColliderBuilder::new(shared), canonical))
        }
        ColliderShape::Heightfield {
            heights,
            nx,
            nz,
            cell_size,
        } => {
            let array =
                rapier3d::geometry::Array2::new(*nz as usize, *nx as usize, heights.clone());
            Ok((
                ColliderBuilder::heightfield(array, Vector::new(*cell_size, 1.0, *cell_size)),
                shape.clone(),
            ))
        }
        ColliderShape::HalfSpace { normal } => {
            let unit = normalised(Vector::new(normal[0], normal[1], normal[2]));
            let builder = ColliderBuilder::new(rapier3d::parry::shape::SharedShape::halfspace(
                Vector::new(unit[0], unit[1], unit[2]),
            ));
            Ok((builder, ColliderShape::HalfSpace { normal: unit }))
        }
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

/// Refuses values that are non-finite or exceed `max` in magnitude.
fn check_within(values: &[f32], max: f32, what: &str) -> Result<(), PhysicsError> {
    if values
        .iter()
        .all(|value| value.is_finite() && value.abs() <= max)
    {
        Ok(())
    } else {
        Err(PhysicsError::InvalidData(format!(
            "{what} must be finite with every component within +-{max}"
        )))
    }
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
    if let Some(cylinder) = shape.as_cylinder() {
        return Ok(ColliderShape::Cylinder {
            half_height: cylinder.half_height,
            radius: cylinder.radius,
        });
    }
    if let Some(hull) = shape.as_convex_polyhedron() {
        return Ok(ColliderShape::ConvexHull {
            vertices: hull
                .points()
                .iter()
                .map(|point| vector_to_array(*point))
                .collect(),
        });
    }
    if let Some(heightfield) = shape.as_heightfield() {
        let matrix = heightfield.heights();
        let (nz, nx) = (matrix.nrows(), matrix.ncols());
        let mut heights = Vec::with_capacity(matrix.data().len());
        for row in 0..nz {
            for col in 0..nx {
                heights.push(matrix[(row, col)]);
            }
        }
        return Ok(ColliderShape::Heightfield {
            heights,
            nx: nx as u32,
            nz: nz as u32,
            cell_size: heightfield.scale().x,
        });
    }
    if let Some(half_space) = shape.as_halfspace() {
        return Ok(ColliderShape::HalfSpace {
            normal: vector_to_array(half_space.normal),
        });
    }
    Err(PhysicsError::UnsupportedShape)
}

fn validate_axis(axis: [f32; 3]) -> Result<(), PhysicsError> {
    if !axis
        .iter()
        .all(|value| value.is_finite() && value.abs() <= 1e6)
    {
        return Err(PhysicsError::InvalidData(
            "joint axis components must be finite".to_string(),
        ));
    }
    let length = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if !length.is_finite() || length < 1e-6 {
        return Err(PhysicsError::InvalidData(
            "joint axis must be non-zero".to_string(),
        ));
    }
    Ok(())
}

fn validate_limits_motor(desc: &JointDesc, motorised_kind: bool) -> Result<(), PhysicsError> {
    if desc.limits.is_some() && !motorised_kind {
        return Err(PhysicsError::InvalidData(
            "limits are only supported on revolute/prismatic joints".to_string(),
        ));
    }
    if let Some([min, max]) = desc.limits {
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(PhysicsError::InvalidData(
                "joint limits must be finite with min <= max".to_string(),
            ));
        }
    }
    if desc.motor.is_some() && !motorised_kind {
        return Err(PhysicsError::InvalidData(
            "motors are only supported on revolute/prismatic joints".to_string(),
        ));
    }
    if let Some(motor) = desc.motor {
        if !motor.target_pos.is_finite()
            || !motor.stiffness.is_finite()
            || motor.stiffness < 0.0
            || !motor.damping.is_finite()
            || motor.damping < 0.0
            || !motor.max_force.is_finite()
            || motor.max_force < 0.0
        {
            return Err(PhysicsError::InvalidData(
                "joint motor parameters must be finite (stiffness/damping/max_force >= 0)"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

fn motor_spec(motor: &JointMotor) -> JointMotorSpec {
    JointMotorSpec {
        target_pos: motor.target_pos,
        stiffness: motor.stiffness,
        damping: motor.damping,
        max_force: motor.max_force,
    }
}

/// Canonical desc extracted from live joint data (the single source of
/// truth for records, hash and snapshot rebuilds).
fn desc_from_generic(data: &GenericJoint, body_a: EntityId, body_b: EntityId) -> Option<JointDesc> {
    let anchor_a = vector_to_array(data.local_frame1.translation);
    let anchor_b = vector_to_array(data.local_frame2.translation);
    let locked = data.locked_axes;
    let kind = if locked == JointAxesMask::LOCKED_FIXED_AXES {
        JointKindSpec::Fixed
    } else if locked == JointAxesMask::LOCKED_REVOLUTE_AXES {
        JointKindSpec::Revolute {
            axis: normalised(data.local_axis1()),
        }
    } else if locked == JointAxesMask::LOCKED_PRISMATIC_AXES {
        JointKindSpec::Prismatic {
            axis: normalised(data.local_axis1()),
        }
    } else if locked == JointAxesMask::LOCKED_SPHERICAL_AXES {
        JointKindSpec::Spherical
    } else if locked == JointAxesMask::empty() && data.motor_axes.contains(JointAxesMask::LIN_X) {
        let motor = data.motor(JointAxis::LinX)?;
        JointKindSpec::Spring {
            rest_length: motor.target_pos,
            stiffness: motor.stiffness,
            damping: motor.damping,
        }
    } else {
        return None;
    };
    let limits = match kind {
        JointKindSpec::Revolute { .. } if data.limit_axes.contains(JointAxesMask::ANG_X) => {
            let limits = &data.limits[3];
            Some([limits.min, limits.max])
        }
        JointKindSpec::Prismatic { .. } if data.limit_axes.contains(JointAxesMask::LIN_X) => {
            let limits = &data.limits[0];
            Some([limits.min, limits.max])
        }
        _ => None,
    };
    let motor = match kind {
        JointKindSpec::Revolute { .. } if data.motor_axes.contains(JointAxesMask::ANG_X) => {
            data.motor(JointAxis::AngX).map(motor_spec)
        }
        JointKindSpec::Prismatic { .. } if data.motor_axes.contains(JointAxesMask::LIN_X) => {
            data.motor(JointAxis::LinX).map(motor_spec)
        }
        _ => None,
    };
    Some(JointDesc {
        body_a,
        body_b,
        anchor_a,
        anchor_b,
        kind,
        limits,
        motor,
        contacts_enabled: data.contacts_enabled,
    })
}

fn desc_from_live(world: &PhysicsWorld, handle: ImpulseJointHandle) -> Option<JointDesc> {
    let joint = world.inner.impulse_joints.get(handle)?;
    let body_a = world.entity_for_body(joint.body1())?;
    let body_b = world.entity_for_body(joint.body2())?;
    desc_from_generic(&joint.data, body_a, body_b)
}

fn kind_tag(kind: &JointKindSpec) -> u8 {
    match kind {
        JointKindSpec::Fixed => 0,
        JointKindSpec::Revolute { .. } => 1,
        JointKindSpec::Prismatic { .. } => 2,
        JointKindSpec::Spherical => 3,
        JointKindSpec::Spring { .. } => 4,
    }
}

/// Slots in a [`JointSortKey`]'s bit array: the fullest descriptor (revolute
/// or prismatic with 6 anchor floats, 3 axis floats, 2 limits, 4 motor floats
/// and the contacts flag) needs exactly 16.
const JOINT_KEY_SLOTS: usize = 16;

/// `(body_a, body_b, kind tag, float bit patterns zero-padded, used length)`.
/// Comparing the padded array and then the length orders keys exactly like
/// the lexicographic order of the unpadded bit sequences, without a heap
/// allocation per comparison.
type JointSortKey = (u64, u64, u8, [u32; JOINT_KEY_SLOTS], u8);

/// Canonical sort key for joint hashing/rebuild id assignment: the exact
/// float bit patterns in hash-write order, so live and restored worlds
/// sort identically.
fn joint_sort_key(desc: &JointDesc) -> JointSortKey {
    let mut bits = [0u32; JOINT_KEY_SLOTS];
    let mut used = 0usize;
    let mut push = |value: u32| {
        debug_assert!(used < JOINT_KEY_SLOTS, "joint sort key overflow");
        if used < JOINT_KEY_SLOTS {
            bits[used] = value;
            used += 1;
        }
    };
    for value in desc.anchor_a.iter().chain(desc.anchor_b.iter()) {
        push(value.to_bits());
    }
    match &desc.kind {
        JointKindSpec::Revolute { axis } | JointKindSpec::Prismatic { axis } => {
            for value in axis {
                push(value.to_bits());
            }
        }
        JointKindSpec::Spring {
            rest_length,
            stiffness,
            damping,
        } => {
            push(rest_length.to_bits());
            push(stiffness.to_bits());
            push(damping.to_bits());
        }
        _ => {}
    }
    if let Some([min, max]) = desc.limits {
        push(min.to_bits());
        push(max.to_bits());
    }
    if let Some(motor) = desc.motor {
        push(motor.target_pos.to_bits());
        push(motor.stiffness.to_bits());
        push(motor.damping.to_bits());
        push(motor.max_force.to_bits());
    }
    push(u32::from(desc.contacts_enabled));
    (
        desc.body_a.raw(),
        desc.body_b.raw(),
        kind_tag(&desc.kind),
        bits,
        used as u8,
    )
}

fn rebuild_joints(
    joint_set: &ImpulseJointSet,
    records: &BTreeMap<EntityId, BodyRecord>,
) -> (BTreeMap<JointId, JointRecord>, u64) {
    let entity_of = |handle: RigidBodyHandle| {
        records
            .iter()
            .find(|(_, record)| record.body == handle)
            .map(|(entity, _)| *entity)
    };
    let mut extracted: Vec<(ImpulseJointHandle, JointDesc)> = Vec::new();
    for (handle, joint) in joint_set.iter() {
        let (Some(body_a), Some(body_b)) = (entity_of(joint.body1()), entity_of(joint.body2()))
        else {
            continue;
        };
        if let Some(desc) = desc_from_generic(&joint.data, body_a, body_b) {
            extracted.push((handle, desc));
        }
    }
    extracted.sort_by_key(|(_, desc)| joint_sort_key(desc));
    let mut map = BTreeMap::new();
    for (index, (handle, desc)) in extracted.into_iter().enumerate() {
        map.insert(JointId(index as u64 + 1), JointRecord { handle, desc });
    }
    let next = map.keys().next_back().map_or(1, |id| id.raw() + 1);
    (map, next)
}

fn rebuild_records(inner: &RapierWorld) -> Result<BTreeMap<EntityId, BodyRecord>, PhysicsError> {
    require_finite(
        integration_floats(&inner.integration_parameters),
        "integration parameters",
    )?;
    require_finite(inner.gravity.to_array(), "gravity")?;
    let mut records = BTreeMap::new();
    for (handle, body) in inner.bodies.iter() {
        require_finite(body_floats(body), "body state")?;
        require_finite(pose_floats(body.next_position()), "body state")?;
        let activation = body.activation();
        require_finite(
            [
                activation.normalized_linear_threshold,
                activation.angular_threshold,
                activation.time_until_sleep,
                activation.time_since_can_sleep,
            ],
            "body state",
        )?;
        match body.mass_properties().additional_local_mprops.as_deref() {
            Some(RigidBodyAdditionalMassProps::Mass(mass)) => {
                require_finite([*mass], "additional mass")?;
            }
            Some(RigidBodyAdditionalMassProps::MassProps(properties)) => {
                require_finite(
                    mass_properties_floats(*properties),
                    "additional mass properties",
                )?;
            }
            None => {}
        }
        let (entity, semantic) =
            unpack_user_data(body.user_data).ok_or(PhysicsError::InvalidUserData)?;
        let mut colliders = Vec::new();
        let mut primary_shape = None;
        let mut primary_sensor = false;
        for collider_handle in body.colliders() {
            let collider = inner
                .colliders
                .get(*collider_handle)
                .ok_or(PhysicsError::MissingCollider)?;
            let shape = shape_from_dyn(collider.shape())?;
            if !shape.is_valid() {
                return Err(PhysicsError::InvalidShape);
            }
            require_finite(collider_floats(collider), "collider state")?;
            let (collider_entity, semantic) =
                unpack_user_data(collider.user_data).ok_or(PhysicsError::InvalidUserData)?;
            if collider_entity != entity {
                return Err(PhysicsError::InvalidUserData);
            }
            if colliders.is_empty() {
                primary_shape = Some(shape.clone());
                primary_sensor = collider.is_sensor();
            }
            colliders.push(ColliderRecord {
                handle: *collider_handle,
                shape,
                semantic,
            });
        }
        if colliders.is_empty() {
            return Err(PhysicsError::MissingCollider);
        }
        let Some(shape) = primary_shape else {
            return Err(PhysicsError::MissingCollider);
        };
        let kind = match body.body_type() {
            RigidBodyType::Dynamic => BodyKind::Dynamic,
            RigidBodyType::KinematicPositionBased => BodyKind::KinematicPosition,
            RigidBodyType::KinematicVelocityBased => BodyKind::KinematicVelocity,
            RigidBodyType::Fixed => BodyKind::Fixed,
            RigidBodyType::SoftFrame => {
                return Err(PhysicsError::InvalidData(
                    "soft-frame bodies are not supported".to_string(),
                ));
            }
        };
        records.insert(
            entity,
            BodyRecord {
                body: handle,
                colliders,
                kind,
                shape,
                sensor: primary_sensor,
                semantic,
            },
        );
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_hash(world: &PhysicsWorld) -> engine_core::WorldHash {
        let mut hasher = CanonicalHasher::new();
        world.hash_into(&mut hasher);
        hasher.finish()
    }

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
    fn batched_hash_matches_per_field_hash() {
        let assert_matches = |world: &PhysicsWorld| {
            let mut reference = CanonicalHasher::new();
            world.emit_hash(&mut reference);
            assert_eq!(world_hash(world), reference.finish());
        };

        let (mut world, ball, _) = demo_world();
        assert_matches(&world);

        for _ in 0..100 {
            world.step().unwrap();
        }
        world.add_force(ball, [1.25, -0.5, 0.75]).unwrap();
        world.add_torque(ball, [0.25, 0.5, -0.75]).unwrap();
        assert_matches(&world);

        let snapshot = world.snapshot().unwrap();
        let mut restored = PhysicsWorld::new(world.dt_seconds(), world.gravity()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_matches(&restored);
        assert_eq!(world_hash(&restored), world_hash(&world));

        let (mut negative_zero, ball, _) = demo_world();
        negative_zero.set_linvel(ball, [-0.0, 0.0, 0.0]).unwrap();
        assert_eq!(
            negative_zero.linvel(ball).unwrap()[0].to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_matches(&negative_zero);
        let negative_zero_hash = world_hash(&negative_zero);
        negative_zero.set_linvel(ball, [0.0; 3]).unwrap();
        assert_matches(&negative_zero);
        assert_eq!(world_hash(&negative_zero), negative_zero_hash);
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn batched_hash_rejects_nan() {
        let mut hasher = CanonicalHasher::new();
        let mut sink = BatchedHashSink::new(&mut hasher);
        sink.write_f32(f32::NAN);
        sink.finish();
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
    fn cast_rays_distance_matches_raycast() {
        fn random(state: &mut u64) -> f32 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            (*state >> 40) as f32 / 16_777_216.0
        }

        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        ground(&mut world, entity(1));
        for (raw, position, shape) in [
            (2, [-10.0, 2.0, 0.0], ColliderShape::cuboid(0.1, 2.0, 10.0)),
            (3, [10.0, 2.0, 0.0], ColliderShape::cuboid(0.1, 2.0, 10.0)),
            (4, [0.0, 2.0, -10.0], ColliderShape::cuboid(10.0, 2.0, 0.1)),
            (5, [0.0, 2.0, 10.0], ColliderShape::cuboid(10.0, 2.0, 0.1)),
        ] {
            world
                .insert_body(BodyDesc::new(entity(raw), BodyKind::Fixed, shape).at(position))
                .unwrap();
        }
        let observer = entity(11);
        let disabled = entity(12);
        for (raw, kind, shape, position) in [
            (
                6,
                BodyKind::Fixed,
                ColliderShape::ball(0.8),
                [-3.0, 1.0, -3.0],
            ),
            (
                7,
                BodyKind::Dynamic,
                ColliderShape::ball(0.6),
                [-3.0, 4.0, 1.0],
            ),
            (
                8,
                BodyKind::Fixed,
                ColliderShape::cuboid(0.8, 1.0, 0.6),
                [3.0, 1.0, -3.0],
            ),
            (
                9,
                BodyKind::Dynamic,
                ColliderShape::cuboid(0.6, 0.7, 0.8),
                [3.0, 3.0, 2.0],
            ),
            (
                10,
                BodyKind::Fixed,
                ColliderShape::capsule_y(0.6, 0.4),
                [-1.0, 1.0, 4.0],
            ),
            (
                observer.raw(),
                BodyKind::Dynamic,
                ColliderShape::capsule_y(0.5, 0.4),
                [0.0, 2.0, 0.0],
            ),
            (
                disabled.raw(),
                BodyKind::Dynamic,
                ColliderShape::ball(0.9),
                [0.0, 4.0, -4.0],
            ),
        ] {
            world
                .insert_body(BodyDesc::new(entity(raw), kind, shape).at(position))
                .unwrap();
        }
        world.set_enabled(disabled, false).unwrap();

        for tick in [0, 100] {
            if tick != 0 {
                for _ in 0..100 {
                    world.step().unwrap();
                }
            }
            assert_eq!(world.queries_ready, tick != 0);
            let mut state = 0x6a09_e667_f3bc_c909_u64;
            let mut hits = 0;
            let mut misses = 0;
            for group in 0..250 {
                let mut origin = [
                    -8.0 + 16.0 * random(&mut state),
                    0.1 + 5.9 * random(&mut state),
                    -8.0 + 16.0 * random(&mut state),
                ];
                let mut max_distance = 0.25 + 24.0 * random(&mut state);
                let mut directions = [[0.0; 3]; 4];
                for direction in &mut directions {
                    *direction = [
                        -3.0 + 6.0 * random(&mut state),
                        -3.0 + 6.0 * random(&mut state),
                        -3.0 + 6.0 * random(&mut state),
                    ];
                }
                match group % 8 {
                    0 => origin = [-3.0, 1.0, -3.0],
                    1 => {
                        origin = [0.0, 5.0, 0.0];
                        max_distance = 0.1 + 0.4 * random(&mut state);
                        for direction in &mut directions {
                            direction[1] = direction[1].abs() + 0.1;
                        }
                    }
                    _ => {}
                }
                let exclude = if group % 2 == 0 { None } else { Some(observer) };
                let mut distances = [f32::NAN; 4];
                world
                    .cast_rays_distance(origin, &directions, max_distance, exclude, &mut distances)
                    .unwrap();
                for (index, direction) in directions.iter().enumerate() {
                    let reference = world
                        .raycast(origin, *direction, max_distance, true, exclude)
                        .unwrap();
                    if reference.is_some() {
                        hits += 1;
                    } else {
                        misses += 1;
                    }
                    let expected = reference.map_or(max_distance, |hit| hit.distance);
                    assert_eq!(
                        distances[index].to_bits(),
                        expected.to_bits(),
                        "tick={tick} ray={} origin={origin:?} direction={direction:?} max={max_distance} exclude={exclude:?}",
                        group * directions.len() + index
                    );
                }
            }
            assert!(hits >= 100, "tick={tick}: only {hits}/1000 rays hit");
            assert!(misses >= 100, "tick={tick}: only {misses}/1000 rays missed");
            println!("cast_rays_distance tick={tick}: hits={hits}, misses={misses}");
        }
    }

    /// Scene of exactly representable faces for the on-face parity tests. The
    /// returned entity is a dynamic observer and the world holds one disabled
    /// body, so both exclusion paths matter.
    fn face_parity_world() -> (PhysicsWorld, EntityId) {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        let observer = entity(11);
        let disabled = entity(12);
        for (raw, kind, shape, position) in [
            (
                1,
                BodyKind::Fixed,
                ColliderShape::cuboid(10.0, 0.5, 10.0),
                [0.0, -0.5, 0.0],
            ),
            (
                2,
                BodyKind::Fixed,
                ColliderShape::cuboid(1.0, 1.0, 1.0),
                [4.0, 1.0, 0.0],
            ),
            (
                3,
                BodyKind::Fixed,
                ColliderShape::cuboid(0.5, 1.0, 1.5),
                [-4.0, 1.0, 2.0],
            ),
            (
                4,
                BodyKind::Fixed,
                ColliderShape::ball(1.0),
                [0.0, 1.0, 4.0],
            ),
            (
                5,
                BodyKind::Fixed,
                ColliderShape::capsule_y(0.5, 0.5),
                [-4.0, 1.0, -4.0],
            ),
            (
                6,
                BodyKind::Dynamic,
                ColliderShape::cuboid(0.5, 0.5, 0.5),
                [0.0, 3.0, -4.0],
            ),
            (
                observer.raw(),
                BodyKind::Dynamic,
                ColliderShape::capsule_y(0.5, 0.4),
                [-6.0, 1.0, -6.0],
            ),
            (
                disabled.raw(),
                BodyKind::Dynamic,
                ColliderShape::ball(0.9),
                [4.0, 1.0, -4.0],
            ),
        ] {
            world
                .insert_body(BodyDesc::new(entity(raw), kind, shape).at(position))
                .unwrap();
        }
        world
            .set_rotation(
                entity(3),
                [
                    0.0,
                    std::f32::consts::FRAC_1_SQRT_2,
                    0.0,
                    std::f32::consts::FRAC_1_SQRT_2,
                ],
            )
            .unwrap();
        world.set_enabled(disabled, false).unwrap();
        (world, observer)
    }

    /// Compares one origin and direction set against `raycast`, returning how
    /// many reference distances were hits and how many were exactly zero.
    /// Values must be equal everywhere, bit-identical when non-zero, and a zero
    /// must be `+0.0` even where `raycast` yields `-0.0`.
    fn assert_distance_parity(
        world: &PhysicsWorld,
        origin: [f32; 3],
        directions: &[[f32; 3]],
        max_distance: f32,
        exclude: Option<EntityId>,
    ) -> (usize, usize) {
        let mut distances = vec![f32::NAN; directions.len()];
        world
            .cast_rays_distance(origin, directions, max_distance, exclude, &mut distances)
            .unwrap();
        let mut hits = 0;
        let mut zeros = 0;
        for (index, direction) in directions.iter().enumerate() {
            let reference = world
                .raycast(origin, *direction, max_distance, true, exclude)
                .unwrap();
            hits += usize::from(reference.is_some());
            let expected = reference.map_or(max_distance, |hit| hit.distance);
            let context = format!(
                "queries_ready={} origin={origin:?} direction={direction:?} max={max_distance} exclude={exclude:?}",
                world.queries_ready
            );
            let actual = distances[index];
            assert!(
                actual == expected,
                "distance {actual:?} != raycast {expected:?}, {context}"
            );
            if expected == 0.0 {
                zeros += 1;
                assert_eq!(
                    actual.to_bits(),
                    0,
                    "a zero distance must be +0.0, {context}"
                );
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "non-zero distances must be bit-identical, {context}"
                );
            }
        }
        (hits, zeros)
    }

    #[test]
    fn cast_rays_distance_matches_raycast_on_faces_and_axes() {
        fn random(state: &mut u64) -> f32 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            (*state >> 40) as f32 / 16_777_216.0
        }

        // Every direction in {-2..=2}^3 except zero: the six axes, the
        // horizontal fans with dir.y == 0 that the arena's ring-0 lidar uses,
        // and unnormalised diagonals.
        let mut directions = Vec::new();
        for x in -2..=2 {
            for y in -2..=2 {
                for z in -2..=2 {
                    if (x, y, z) != (0, 0, 0) {
                        directions.push([x as f32, y as f32, z as f32]);
                    }
                }
            }
        }
        assert_eq!(directions.len(), 124);
        assert!(directions.iter().filter(|d| d[1] == 0.0).count() >= 24);

        // Origins on cuboid, ground, ball, capsule and rotated-cuboid surfaces,
        // on edges and corners, inside shapes, and at the observer's centre.
        let mut origins = vec![
            [3.0, 1.0, 0.0],
            [5.0, 1.0, 0.0],
            [4.0, 2.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 1.0, 1.0],
            [4.0, 1.0, -1.0],
            [3.0, 0.5, 0.25],
            [4.5, 2.0, -0.5],
            [3.5, 1.5, 1.0],
            [3.0, 2.0, 1.0],
            [5.0, 0.0, -1.0],
            [4.0, 1.0, 0.0],
            [-2.75, 0.0, 2.0],
            [0.0, 0.0, 0.0],
            [9.5, 0.0, -9.5],
            [10.0, 0.0, 0.0],
            [0.0, -0.25, 0.0],
            [0.0, 1.0, 3.0],
            [0.0, 2.0, 4.0],
            [1.0, 1.0, 4.0],
            [-4.0, 1.0, -3.5],
            [-4.0, 2.0, -4.0],
            [-2.5, 1.0, 2.0],
            [-4.0, 1.0, 2.5],
            [-4.0, 2.0, 2.0],
            [-6.0, 1.0, -6.0],
            [4.0, 1.0, -4.0],
        ];
        let mut state = 0x243f_6a88_85a3_08d3_u64;
        for _ in 0..40 {
            let mut lattice =
                |lo: f32, steps: f32| lo + (random(&mut state) * steps).floor() * 0.25;
            origins.push([lattice(-9.5, 77.0), lattice(0.0, 13.0), lattice(-9.5, 77.0)]);
        }

        let (mut world, observer) = face_parity_world();
        let mut total_zeros = 0;
        for tick in [0, 60] {
            if tick != 0 {
                for _ in 0..60 {
                    world.step().unwrap();
                }
            }
            assert_eq!(world.queries_ready, tick != 0);
            let mut hits = 0;
            let mut zeros = 0;
            for origin in &origins {
                for max_distance in [0.5, 20.0] {
                    for exclude in [None, Some(observer)] {
                        let (new_hits, new_zeros) = assert_distance_parity(
                            &world,
                            *origin,
                            &directions,
                            max_distance,
                            exclude,
                        );
                        hits += new_hits;
                        zeros += new_zeros;
                    }
                }
            }
            println!("cast_rays_distance faces tick={tick}: hits={hits}, zero distances={zeros}");
            assert!(hits >= 1_000, "tick={tick}: only {hits} rays hit");
            assert!(zeros >= 100, "tick={tick}: only {zeros} zero distances");
            total_zeros += zeros;
        }
        assert!(total_zeros >= 200);
    }

    #[test]
    fn cast_rays_distance_zero_distance_is_positive_zero() {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        world
            .insert_body(BodyDesc::new(
                entity(1),
                BodyKind::Fixed,
                ColliderShape::cuboid(1.0, 1.0, 1.0),
            ))
            .unwrap();
        for ready in [false, true] {
            if ready {
                world.step().unwrap();
            }
            assert_eq!(world.queries_ready, ready);
            for (origin, direction) in [
                ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                ([1.0, 0.2, 0.3], [-1.0, 0.1, 0.0]),
                ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]),
            ] {
                let mut out = [f32::NAN];
                world
                    .cast_rays_distance(origin, &[direction], 20.0, None, &mut out)
                    .unwrap();
                let reference = world
                    .raycast(origin, direction, 20.0, true, None)
                    .unwrap()
                    .expect("an origin on the face pointing inward is a hit");
                assert_eq!(
                    reference.distance, 0.0,
                    "queries_ready={ready} origin={origin:?}"
                );
                assert_eq!(
                    out[0].to_bits(),
                    0,
                    "queries_ready={ready} origin={origin:?} direction={direction:?}"
                );
            }
        }
    }

    #[test]
    fn cast_rays_distance_matches_raycast_at_long_range() {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        world
            .insert_body(
                BodyDesc::new(
                    entity(1),
                    BodyKind::Fixed,
                    ColliderShape::cuboid(1.0, 0.5, 1.0),
                )
                .at([0.0, 0.5, 0.0]),
            )
            .unwrap();
        for ready in [false, true] {
            if ready {
                world.step().unwrap();
            }
            assert_eq!(world.queries_ready, ready);
            for range in [20.0, 100.0, 1_000.0, 10_000.0] {
                for below_top in [0.1, 0.01, 0.001, 0.0] {
                    let (hits, _) = assert_distance_parity(
                        &world,
                        [-range, 1.0 - below_top, 0.0],
                        &[[1.0, 0.0, 0.0]],
                        range * 1.1,
                        None,
                    );
                    assert_eq!(hits, 1, "range={range} below_top={below_top}");
                }
            }
        }
    }

    #[test]
    fn raycast_finds_nearest_surface() {
        let (world, _, floor) = demo_world();
        let hit = world
            .raycast([0.0, 2.0, 0.0], [0.0, -1.0, 0.0], 4.0, true, None)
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
            world.raycast([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0, true, None),
            Err(PhysicsError::InvalidDirection(_))
        ));
        assert!(matches!(
            world.raycast([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, true, None),
            Err(PhysicsError::InvalidDistance(_))
        ));
    }

    #[test]
    fn lidar_writes_one_distance_per_ray() {
        let (world, _, _) = demo_world();
        let directions = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let mut out = [0.0f32; 3];
        assert!(matches!(
            world.lidar_distances([0.0, 1.0, 0.0], &directions, 5.0, &mut out, None),
            Err(PhysicsError::InvalidDirection(_))
        ));
        let directions = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        world
            .lidar_distances([0.0, 1.0, 0.0], &directions, 5.0, &mut out, None)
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
            .overlap_sphere([0.0, 3.0, 0.0], 0.6, &mut found, None)
            .unwrap();
        assert!(found.contains(&ball));
        found.clear();
        world
            .overlap_sphere([2.0, 0.5, 0.0], 0.4, &mut found, None)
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
    fn sensor_contact_starts_and_stops() {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        let sensor = entity(1);
        world
            .insert_body(
                BodyDesc::new(
                    sensor,
                    BodyKind::Fixed,
                    ColliderShape::cuboid(1.0, 0.5, 1.0),
                )
                .at([0.0, 2.0, 0.0])
                .as_sensor(true),
            )
            .unwrap();
        let ball = entity(2);
        world
            .insert_body(
                BodyDesc::new(ball, BodyKind::Dynamic, ColliderShape::ball(0.25))
                    .at([0.0, 4.0, 0.0]),
            )
            .unwrap();
        let (mut starts, mut stops) = (0usize, 0usize);
        for _ in 0..300 {
            world.step().unwrap();
            for event in world.contact_events() {
                assert!(event.sensor, "only the sensor pair exists here");
                match event.kind {
                    ContactKind::Started => starts += 1,
                    ContactKind::Stopped => stops += 1,
                }
            }
        }
        assert_eq!(starts, 1, "ball should enter the sensor exactly once");
        assert_eq!(stops, 1, "ball should leave the sensor exactly once");
    }

    #[test]
    fn sensor_enter_exit_events() {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        let sensor = entity(1);
        world
            .insert_body(
                BodyDesc::new(
                    sensor,
                    BodyKind::Fixed,
                    ColliderShape::cuboid(1.0, 0.5, 1.0),
                )
                .at([0.0, 2.0, 0.0])
                .as_sensor(true),
            )
            .unwrap();
        let ball = entity(2);
        world
            .insert_body(
                BodyDesc::new(ball, BodyKind::Dynamic, ColliderShape::ball(0.25))
                    .at([0.0, 4.0, 0.0]),
            )
            .unwrap();
        let mut seen: Vec<(u64, EntityId, EntityId, ContactKind)> = Vec::new();
        for tick in 1..=300u64 {
            world.step().unwrap();
            for event in world.contact_events() {
                seen.push((tick, event.a, event.b, event.kind));
            }
        }
        assert_eq!(seen.len(), 2, "exactly one enter and one exit: {seen:?}");
        assert_eq!(seen[0], (seen[0].0, sensor, ball, ContactKind::Started));
        assert_eq!(seen[1].3, ContactKind::Stopped);
        assert!(seen[0].0 < seen[1].0, "enter must precede exit: {seen:?}");
        let mut ordered = seen.clone();
        ordered.sort();
        assert_eq!(seen, ordered, "events ordered by (tick, a, b)");
    }

    #[test]
    fn contact_force_summary_reports_loaded_pair() {
        fn build() -> (PhysicsWorld, EntityId, EntityId) {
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
            (world, floor, ball)
        }
        fn hash_of(world: &PhysicsWorld) -> engine_core::WorldHash {
            let mut hasher = CanonicalHasher::new();
            world.hash_into(&mut hasher);
            hasher.finish()
        }
        let (mut world, floor, ball) = build();
        for _ in 0..10 {
            world.step().unwrap();
        }
        assert!(
            world.contact_force_summary().is_empty(),
            "no summaries while contact-force events are disabled"
        );
        let disabled_hash = hash_of(&world);
        world.set_contact_force_events(true, 0.0).unwrap();
        assert_ne!(hash_of(&world), disabled_hash, "opt-in flag is hashed");
        let (mut other, _, _) = build();
        for _ in 0..10 {
            other.step().unwrap();
        }
        other.set_contact_force_events(true, 1.0).unwrap();
        assert_ne!(
            hash_of(&other),
            hash_of(&world),
            "threshold is hashed while enabled"
        );
        let mut saw_load = false;
        for _ in 0..180 {
            world.step().unwrap();
            let summaries = world.contact_force_summary();
            assert!(
                summaries
                    .windows(2)
                    .all(|pair| (pair[0].a, pair[0].b) < (pair[1].a, pair[1].b)),
                "summaries sorted by (a, b)"
            );
            for summary in summaries {
                assert_eq!((summary.a, summary.b), (floor, ball));
                if summary.total_magnitude > 0.0 {
                    saw_load = true;
                }
            }
        }
        assert!(saw_load, "resting ball must report a positive force");
    }

    #[test]
    fn edit_digest_changes_hash_and_survives_snapshot() {
        fn build() -> (PhysicsWorld, EntityId) {
            let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
            let floor = entity(1);
            ground(&mut world, floor);
            let ball = entity(2);
            world
                .insert_body(
                    BodyDesc::new(ball, BodyKind::Dynamic, ColliderShape::ball(0.5))
                        .at([0.0, 2.0, 0.0]),
                )
                .unwrap();
            (world, ball)
        }
        fn hash_of(world: &PhysicsWorld) -> engine_core::WorldHash {
            let mut hasher = CanonicalHasher::new();
            world.hash_into(&mut hasher);
            hasher.finish()
        }
        let (mut edited, ball) = build();
        let (plain, _) = build();
        // Setting the velocity the ball already has changes no physics
        // state, so only the edit digest can move the hash.
        edited
            .set_body_edit(ball, None, None, Some([0.0, 0.0, 0.0]), None, None)
            .unwrap();
        assert_eq!(edited.edit_count(), 1);
        assert_ne!(hash_of(&edited), hash_of(&plain), "edit digest hashed");
        // Invalid edits are refused before anything is recorded.
        assert!(edited
            .set_body_edit(ball, Some([f32::NAN, 0.0, 0.0]), None, None, None, None)
            .is_err());
        assert!(edited
            .set_body_edit(entity(999), None, None, Some([0.0; 3]), None, None)
            .is_err());
        assert_eq!(edited.edit_count(), 1);
        let snapshot = edited.snapshot().unwrap();
        let (mut restored, _) = build();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.edit_count(), 1);
        assert_eq!(hash_of(&restored), hash_of(&edited));
    }

    /// Counts every hash write, so the cost shape of the hash stream is
    /// asserted without any timing.
    #[derive(Default)]
    struct CountingSink(u64);

    impl HashSink for CountingSink {
        fn write_u8(&mut self, _value: u8) {
            self.0 += 1;
        }
        fn write_bool(&mut self, _value: bool) {
            self.0 += 1;
        }
        fn write_u16(&mut self, _value: u16) {
            self.0 += 1;
        }
        fn write_u32(&mut self, _value: u32) {
            self.0 += 1;
        }
        fn write_u64(&mut self, _value: u64) {
            self.0 += 1;
        }
        fn write_f32(&mut self, _value: f32) {
            self.0 += 1;
        }
    }

    fn chain_world(links: u64) -> PhysicsWorld {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        world
            .insert_body(
                BodyDesc::new(entity(1), BodyKind::Fixed, ColliderShape::ball(0.2))
                    .at([0.0, 50.0, 0.0]),
            )
            .unwrap();
        for i in 0..links {
            world
                .insert_body(
                    BodyDesc::new(entity(2 + i), BodyKind::Dynamic, ColliderShape::ball(0.2)).at([
                        0.5 * (i as f32 + 1.0),
                        50.0,
                        0.0,
                    ]),
                )
                .unwrap();
            world
                .insert_joint(
                    JointDesc::new(entity(1 + i), entity(2 + i), JointKindSpec::Spherical)
                        .anchors([0.0; 3], [0.0, 0.3, 0.0]),
                )
                .unwrap();
        }
        world
    }

    fn hash_writes(world: &PhysicsWorld) -> u64 {
        let mut sink = CountingSink::default();
        world.emit_hash(&mut sink);
        sink.0
    }

    #[test]
    fn joint_hash_stream_is_linear_in_bodies_and_joints() {
        let small = hash_writes(&chain_world(40));
        let large = hash_writes(&chain_world(80));
        // Doubling bodies and joints doubles the stream (plus a constant). A
        // joint block written once per body would roughly quadruple it.
        assert!(
            large * 2 < small * 5,
            "hash stream grew {small} -> {large} writes for 2x bodies and joints (quadratic)"
        );
    }

    #[test]
    fn extreme_edits_are_refused_without_touching_state() {
        let (mut world, ball, _) = demo_world();
        let hash_before = world_hash(&world);
        let snapshot_before = world.snapshot().unwrap();

        let refused = [
            world.apply_impulse_edit(ball, [3.0e38, 0.0, 0.0], None),
            world.apply_impulse_edit(ball, [1.0e30, 0.0, 0.0], None),
            world.apply_impulse_edit(ball, [0.0; 3], Some([3.0e38, 0.0, 0.0])),
            world.set_body_edit(ball, Some([3.0e38, 1.0, 0.0]), None, None, None, None),
            world.set_body_edit(ball, None, None, Some([2.0e4, 0.0, 0.0]), None, None),
            world.set_body_edit(ball, None, None, None, Some([0.0, 2.0e4, 0.0]), None),
            world.insert_body_edit(
                BodyDesc::new(entity(9), BodyKind::Dynamic, ColliderShape::ball(0.3))
                    .at([3.0e38, 0.0, 0.0]),
            ),
            world.insert_body_edit(
                BodyDesc::new(entity(10), BodyKind::Dynamic, ColliderShape::ball(0.3))
                    .with_linvel([2.0e4, 0.0, 0.0]),
            ),
        ];
        for (index, result) in refused.iter().enumerate() {
            assert!(result.is_err(), "extreme edit {index} must be refused");
        }
        assert_eq!(world.edit_count(), 0, "a refused edit records nothing");
        assert_eq!(
            world_hash(&world),
            hash_before,
            "a refused edit changes nothing"
        );
        assert_eq!(world.snapshot().unwrap(), snapshot_before);

        // In-range edits at the limits still work, and the world stays finite.
        world
            .set_body_edit(
                ball,
                Some([EDIT_MAX_POSITION, 1.0, 0.0]),
                None,
                Some([EDIT_MAX_VELOCITY, 0.0, 0.0]),
                None,
                None,
            )
            .unwrap();
        world.apply_impulse_edit(ball, [0.0; 3], None).unwrap();
        for _ in 0..30 {
            world.step().unwrap();
        }
        assert!(world
            .body_state(ball)
            .unwrap()
            .translation
            .iter()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn edit_budget_is_enforced_per_episode() {
        let (mut world, ball, _) = demo_world();
        for _ in 0..EDIT_BUDGET {
            world.apply_impulse_edit(ball, [0.0; 3], None).unwrap();
        }
        assert_eq!(world.edit_count(), EDIT_BUDGET);
        let hash_before = world_hash(&world);
        assert!(world.apply_impulse_edit(ball, [0.0; 3], None).is_err());
        assert!(world
            .set_body_edit(ball, None, None, Some([0.0; 3]), None, None)
            .is_err());
        assert!(world
            .insert_body_edit(BodyDesc::new(
                entity(9),
                BodyKind::Dynamic,
                ColliderShape::ball(0.3)
            ))
            .is_err());
        assert!(world.remove_body_edit(ball).is_err());
        assert_eq!(world.edit_count(), EDIT_BUDGET);
        assert_eq!(world_hash(&world), hash_before);
    }

    #[test]
    fn sensor_flag_covers_non_primary_sensor_colliders() {
        // A fixed compound whose PRIMARY collider is solid and whose second
        // collider is a sensor: a body entering that sensor must be reported
        // as a sensor contact (ContactEvent::sensor is "either collider").
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0; 3]).unwrap();
        let host = entity(1);
        world
            .insert_body(BodyDesc::compound(
                host,
                BodyKind::Fixed,
                vec![
                    ColliderDesc::new(ColliderShape::ball(0.2)),
                    ColliderDesc::new(ColliderShape::ball(1.0))
                        .at([3.0, 0.0, 0.0])
                        .as_sensor(true),
                ],
            ))
            .unwrap();
        let visitor = entity(2);
        world
            .insert_body(
                BodyDesc::new(visitor, BodyKind::Dynamic, ColliderShape::ball(0.2))
                    .at([3.0, 0.0, 0.0]),
            )
            .unwrap();
        world.step().unwrap();
        let events = world.contact_events();
        assert!(
            events.iter().any(|event| event.kind == ContactKind::Started
                && event.a == host
                && event.b == visitor
                && event.sensor),
            "sensor entry must be flagged as a sensor contact: {events:?}"
        );
    }

    #[test]
    fn a_full_joint_key_fits_the_fixed_sort_key() {
        // The fullest descriptor: revolute with axis, limits and motor.
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        for id in [1, 2] {
            world
                .insert_body(BodyDesc::new(
                    entity(id),
                    BodyKind::Dynamic,
                    ColliderShape::ball(0.2),
                ))
                .unwrap();
        }
        let joint = JointDesc::new(
            entity(1),
            entity(2),
            JointKindSpec::Revolute {
                axis: [0.0, 1.0, 0.0],
            },
        )
        .anchors([0.1, 0.2, 0.3], [0.4, 0.5, 0.6])
        .with_limits([-0.5, 0.5])
        .with_motor(JointMotorSpec {
            target_pos: 0.1,
            stiffness: 2.0,
            damping: 3.0,
            max_force: 4.0,
        });
        world.insert_joint(joint).unwrap();
        let (id, desc) = world.joints().remove(0);
        assert_eq!(id.raw(), 1);
        assert_eq!(
            usize::from(joint_sort_key(&desc).4),
            JOINT_KEY_SLOTS,
            "6 anchors + 3 axis + 2 limits + 4 motor + 1 flag fill the key exactly"
        );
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
    fn nan_in_any_pose_copy_is_rejected() {
        let (mut world, ball, _) = demo_world();
        for _ in 0..10 {
            world.step().unwrap();
        }
        let pose = world.translation(ball).unwrap();
        let pattern: Vec<_> = pose.into_iter().flat_map(f32::to_le_bytes).collect();
        let snapshot = world.snapshot().unwrap();
        let offsets: Vec<_> = snapshot
            .windows(pattern.len())
            .enumerate()
            .filter_map(|(offset, bytes)| (bytes == pattern).then_some(offset))
            .collect();
        println!("dynamic body tick=10: pose offsets={offsets:?}");
        assert!(offsets.len() >= 2);
        let (mut target, _, _) = demo_world();
        let before = world_hash(&target);
        for (copy, offset) in offsets.into_iter().enumerate() {
            let mut patched = snapshot.clone();
            patched[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            let result = target.restore(&patched);
            assert!(
                matches!(result, Err(PhysicsError::NonFiniteSnapshot(_))),
                "tick=10 copy={copy} byte_offset={offset}: {result:?}"
            );
            assert_eq!(
                world_hash(&target),
                before,
                "copy={copy} byte_offset={offset}"
            );
        }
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
    fn snapshot_with_other_rapier_version_is_rejected() {
        let (mut world, _, _) = demo_world();
        world.step().unwrap();
        let before = world_hash(&world);
        let foreign = world.snapshot_recording("0.35.0").unwrap();
        match world.restore(&foreign) {
            Err(PhysicsError::RapierVersionMismatch { found, expected }) => {
                assert_eq!(found, "0.35.0");
                assert_eq!(expected, RAPIER_VERSION);
            }
            other => panic!("expected RapierVersionMismatch, got {other:?}"),
        }
        let empty = world.snapshot_recording("").unwrap();
        assert!(matches!(
            world.restore(&empty),
            Err(PhysicsError::RapierVersionMismatch { .. })
        ));
        assert_eq!(world_hash(&world), before, "failed restore must not mutate");
        let own = world.snapshot().unwrap();
        world.restore(&own).unwrap();
        assert_eq!(world_hash(&world), before);
    }

    #[test]
    fn rapier_version_matches_workspace_pin() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .unwrap();
        let manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
        let pin = manifest
            .lines()
            .find(|line| line.trim_start().starts_with("rapier3d"))
            .unwrap();
        assert!(
            pin.contains(&format!("version = \"={RAPIER_VERSION}\"")),
            "workspace rapier3d requirement must be the exact pin =={RAPIER_VERSION}: {pin}"
        );
        let lock = std::fs::read_to_string(root.join("Cargo.lock")).unwrap();
        let locked = lock
            .lines()
            .collect::<Vec<_>>()
            .windows(2)
            .find(|pair| pair[0].trim() == "name = \"rapier3d\"")
            .map(|pair| pair[1].trim().to_string())
            .unwrap();
        assert_eq!(locked, format!("version = \"{RAPIER_VERSION}\""));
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
        world.overlap_sphere(before, 0.6, &mut found, None).unwrap();
        assert!(
            !found.contains(&ball),
            "disabled body appeared in sphere overlap: {found:?}"
        );
        let mut found = Vec::new();
        world
            .overlap_capsule_y(before, 0.5, 0.6, &mut found, None)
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
                None,
            )
            .unwrap()
            .expect("the floor is still queryable");
        assert_eq!(
            hit.entity, floor,
            "ray should pass through the disabled body"
        );

        let mut all = Vec::new();
        world
            .overlap_sphere([0.0, 0.0, 0.0], 50.0, &mut all, None)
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

    #[test]
    fn hash_covers_material_and_forces() {
        let mut base = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        let agent = entity(1);
        let mut desc = BodyDesc::new(agent, BodyKind::Dynamic, ColliderShape::ball(0.5));
        desc.friction = 0.6;
        desc.restitution = 0.25;
        desc.density = 1.25;
        desc.linear_damping = 0.4;
        desc.angular_damping = 0.6;
        base.insert_body(desc).unwrap();
        let pending_force = 1.25;
        base.add_force(agent, [pending_force, 0.0, 0.0]).unwrap();
        let baseline_hash = world_hash(&base);
        let bytes = base.snapshot().unwrap();
        let next_ulp = |value: f32| f32::from_bits(value.to_bits() + 1);
        let mut changed = 0;
        for parameter in 0..7 {
            let mut variant = PhysicsWorld::new(base.dt_seconds(), base.gravity()).unwrap();
            variant.restore(&bytes).unwrap();
            let record = &variant.records[&agent];
            match parameter {
                0 => {
                    let collider = variant
                        .inner
                        .colliders
                        .get_mut(record.colliders[0].handle)
                        .unwrap();
                    collider.set_friction(next_ulp(collider.friction()));
                }
                1 => {
                    let collider = variant
                        .inner
                        .colliders
                        .get_mut(record.colliders[0].handle)
                        .unwrap();
                    collider.set_restitution(next_ulp(collider.restitution()));
                }
                2 => {
                    let collider = variant
                        .inner
                        .colliders
                        .get_mut(record.colliders[0].handle)
                        .unwrap();
                    collider.set_density(next_ulp(collider.density()));
                }
                3 => {
                    let body = variant.inner.bodies.get_mut(record.body).unwrap();
                    body.set_linear_damping(next_ulp(body.linear_damping()));
                }
                4 => {
                    let body = variant.inner.bodies.get_mut(record.body).unwrap();
                    body.set_angular_damping(next_ulp(body.angular_damping()));
                }
                5 => {
                    let body = variant.inner.bodies.get_mut(record.body).unwrap();
                    body.reset_forces(false);
                    variant
                        .add_force(agent, [next_ulp(pending_force), 0.0, 0.0])
                        .unwrap();
                }
                6 => variant.inner.integration_parameters.num_solver_iterations += 1,
                _ => unreachable!(),
            }
            assert_ne!(world_hash(&variant), baseline_hash, "parameter {parameter}");
            changed += 1;
        }
        assert_eq!(changed, 7);
        println!("WorldHash material/force/integration sensitivity: {changed}/7");
    }

    #[test]
    fn equal_hash_implies_equal_next_hash() {
        let (mut first, ball, _) = demo_world();
        let (mut different_force, _, _) = demo_world();
        different_force.add_force(ball, [1.25, 0.0, 0.0]).unwrap();
        assert_ne!(world_hash(&first), world_hash(&different_force));

        first.add_force(ball, [1.25, 0.0, 0.0]).unwrap();
        assert_eq!(world_hash(&first), world_hash(&different_force));
        first.step().unwrap();
        different_force.step().unwrap();
        assert_eq!(world_hash(&first), world_hash(&different_force));
        assert_eq!(
            first.inner.bodies[first.records[&ball].body].user_force(),
            Vector::ZERO
        );
        assert_eq!(
            first.inner.bodies[first.records[&ball].body].user_torque(),
            Vector::ZERO
        );
        println!("Pending force distinguishes hashes; equal hashes remain equal after one step");
    }

    #[test]
    fn queries_exclude_observer_before_and_after_bvh() {
        let (mut world, ball, floor) = demo_world();
        for ready in [false, true] {
            if ready {
                world.step().unwrap();
            }
            assert_eq!(world.queries_ready, ready);
            let origin = world.translation(ball).unwrap();
            for exclude in [None, Some(entity(999)), Some(ball)] {
                let expected = if exclude == Some(ball) { floor } else { ball };
                let hit = world
                    .raycast(origin, [0.0, -1.0, 0.0], 10.0, true, exclude)
                    .unwrap()
                    .unwrap();
                assert_eq!(hit.entity, expected);
            }
            let mut distances = [0.0];
            world
                .lidar_distances(
                    origin,
                    &[[0.0, -1.0, 0.0]],
                    10.0,
                    &mut distances,
                    Some(ball),
                )
                .unwrap();
            assert!(distances[0] > 0.0);
            let mut found = Vec::new();
            world
                .overlap_sphere(origin, 0.6, &mut found, Some(ball))
                .unwrap();
            assert!(!found.contains(&ball));
            world
                .overlap_capsule_y(origin, 0.5, 0.6, &mut found, Some(ball))
                .unwrap();
            assert!(!found.contains(&ball));
        }
    }

    #[test]
    fn snapshot_rejects_nonfinite_integration_parameters_transactionally() {
        let (mut original, _, _) = demo_world();
        let before = world_hash(&original);
        let (mut invalid, _, _) = demo_world();
        invalid
            .inner
            .integration_parameters
            .contact_softness
            .natural_frequency = f32::NAN;
        let bytes = invalid.snapshot().unwrap();
        assert!(matches!(
            original.restore(&bytes),
            Err(PhysicsError::NonFiniteSnapshot("integration parameters"))
        ));
        assert_eq!(world_hash(&original), before);
    }

    /// Ball plus a small pile of dynamic boxes, so contacts, the narrow phase
    /// and the solver all carry state across the fork point.
    fn crowded_world() -> (PhysicsWorld, EntityId) {
        let (mut world, ball, _) = demo_world();
        for index in 0..6u64 {
            world
                .insert_body(
                    BodyDesc::new(
                        entity(10 + index),
                        BodyKind::Dynamic,
                        ColliderShape::cuboid(0.3, 0.3, 0.3),
                    )
                    .at([-1.0 + 0.2 * index as f32, 0.4 + 0.65 * index as f32, 0.1])
                    .with_semantic(5),
                )
                .unwrap();
        }
        (world, ball)
    }

    fn drive(world: &mut PhysicsWorld, ball: EntityId, tick: u32) {
        let phase = (tick % 40) as f32 / 40.0 - 0.5;
        world.add_force(ball, [0.8 * phase, 0.0, 0.5]).unwrap();
        world.step().unwrap();
    }

    fn probe(world: &PhysicsWorld, ball: EntityId) -> Vec<u32> {
        let state = world.body_state(ball).unwrap();
        let mut out: Vec<u32> = state
            .translation
            .iter()
            .chain(state.rotation.iter())
            .chain(state.linvel.iter())
            .chain(state.angvel.iter())
            .map(|value| value.to_bits())
            .collect();
        let dirs = [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.6, -0.4, 0.3],
            [-1.0, 0.0, 0.0],
        ];
        let mut distances = [0.0f32; 4];
        world
            .lidar_distances([0.0, 1.0, 0.0], &dirs, 20.0, &mut distances, Some(ball))
            .unwrap();
        out.extend(distances.iter().map(|value| value.to_bits()));
        out
    }

    #[test]
    fn fork_in_memory_matches_snapshot_restore() {
        for steps_before_fork in [0u32, 1, 90] {
            let (mut world, ball) = crowded_world();
            for tick in 0..steps_before_fork {
                drive(&mut world, ball, tick);
            }
            let sealed = world.snapshot().unwrap();
            let mut envelope = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
            envelope.restore(&sealed).unwrap();
            let mut cloned = world.fork_in_memory();
            // A scratch world with its own history, restored in place.
            let (mut scratch, scratch_ball, _) = demo_world();
            for tick in 0..25 {
                drive(&mut scratch, scratch_ball, tick);
            }
            scratch.restore_from(&world);
            let mut adopted = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
            adopted.adopt_state(world.fork_in_memory());

            let mut worlds = [
                ("envelope", &mut envelope),
                ("clone", &mut cloned),
                ("restore_from", &mut scratch),
                ("adopt_state", &mut adopted),
            ];
            for (name, other) in &worlds {
                assert_eq!(world_hash(other), world_hash(&world), "{name} at fork");
                assert_eq!(probe(other, ball), probe(&world, ball), "{name} at fork");
                assert_eq!(other.contact_events(), &[], "{name} carries no events");
            }
            for tick in steps_before_fork..steps_before_fork + 300 {
                drive(&mut world, ball, tick);
                for (name, other) in &mut worlds {
                    drive(other, ball, tick);
                    assert_eq!(
                        world_hash(other),
                        world_hash(&world),
                        "{name} diverged at tick {tick} (forked at {steps_before_fork})"
                    );
                    if tick % 25 == 0 {
                        assert_eq!(
                            probe(other, ball),
                            probe(&world, ball),
                            "{name} tick {tick}"
                        );
                    }
                    assert_eq!(other.contact_events(), world.contact_events(), "{name}");
                }
            }
        }
    }

    #[test]
    fn restore_into_a_used_world_matches_a_fresh_decode() {
        let (mut first, ball) = crowded_world();
        for tick in 0..60 {
            drive(&mut first, ball, tick);
        }
        let sealed_first = first.snapshot().unwrap();
        for tick in 60..140 {
            drive(&mut first, ball, tick);
        }
        let sealed_second = first.snapshot().unwrap();

        let mut reused = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        for sealed in [&sealed_first, &sealed_second, &sealed_first] {
            let mut fresh = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
            fresh.restore(sealed).unwrap();
            reused.restore(sealed).unwrap();
            assert_eq!(world_hash(&reused), world_hash(&fresh));
            for tick in 0..120 {
                drive(&mut fresh, ball, tick);
                drive(&mut reused, ball, tick);
                assert_eq!(world_hash(&reused), world_hash(&fresh), "tick {tick}");
            }
            assert_eq!(probe(&reused, ball), probe(&fresh, ball));
        }
    }

    #[test]
    fn failed_restore_leaves_the_world_and_its_workspaces_untouched() {
        let (mut world, ball) = crowded_world();
        for tick in 0..30 {
            drive(&mut world, ball, tick);
        }
        let mut corrupt = world.snapshot().unwrap();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xFF;
        corrupt.truncate(corrupt.len() - 7);
        let before = world_hash(&world);
        assert!(world.restore(&corrupt).is_err());
        assert_eq!(world_hash(&world), before);
        let mut twin = world.fork_in_memory();
        drive(&mut world, ball, 30);
        drive(&mut twin, ball, 30);
        assert_eq!(world_hash(&world), world_hash(&twin));
    }

    #[test]
    fn fork_in_memory_does_not_alias_its_source() {
        let (mut world, ball) = crowded_world();
        for tick in 0..40 {
            drive(&mut world, ball, tick);
        }
        let fork = world.fork_in_memory();
        let frozen = world_hash(&fork);
        for tick in 40..120 {
            drive(&mut world, ball, tick);
        }
        assert_eq!(world_hash(&fork), frozen);
        assert_ne!(world_hash(&world), frozen);
    }

    #[test]
    fn new_shapes_raycast_and_snapshot_roundtrip() {
        // (shape, body position, expected hit distance from [0, 5, 0])
        let cases: Vec<(ColliderShape, [f32; 3], f32)> = vec![
            (ColliderShape::cylinder(1.0, 0.5), [0.0, 1.0, 0.0], 3.0),
            (
                ColliderShape::convex_hull(vec![
                    [1.0, 0.0, 1.0],
                    [-1.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.5, 0.0],
                ]),
                [0.0, 1.0, 0.0],
                2.5,
            ),
            (
                ColliderShape::heightfield(vec![0.25; 16], 4, 4, 1.0),
                [0.0, 0.0, 0.0],
                4.75,
            ),
            (
                ColliderShape::half_space([0.0, 1.0, 0.0]),
                [0.0, 0.0, 0.0],
                5.0,
            ),
        ];
        for (shape, at, expected_distance) in cases {
            // The exact cylinder axis is a degenerate ray for parry's cap
            // test; offset that one ray inside the cap radius.
            let ray_origin = if matches!(shape, ColliderShape::Cylinder { .. }) {
                [0.25, 5.0, 0.0]
            } else {
                [0.0, 5.0, 0.0]
            };
            let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
            let entity = entity(1);
            world
                .insert_body(BodyDesc::new(entity, BodyKind::Fixed, shape.clone()).at(at))
                .unwrap();
            // Pre-step (direct-cast) path must hit too.
            let direct = world
                .raycast(ray_origin, [0.0, -1.0, 0.0], 20.0, true, None)
                .unwrap()
                .unwrap_or_else(|| panic!("direct raycast must hit shape {shape:?}"));
            assert_eq!(direct.entity, entity);
            for _ in 0..10 {
                world.step().unwrap();
            }
            let hit = world
                .raycast(ray_origin, [0.0, -1.0, 0.0], 20.0, true, None)
                .unwrap()
                .unwrap_or_else(|| panic!("raycast must hit shape {shape:?} at {at:?}"));
            assert_eq!(hit.entity, entity);
            assert!(
                (hit.distance - expected_distance).abs() < 0.26,
                "distance {} vs expected ~{expected_distance}",
                hit.distance
            );
            let before = world_hash(&world);
            let snapshot = world.snapshot().unwrap();
            world.restore(&snapshot).unwrap();
            assert_eq!(
                world_hash(&world),
                before,
                "snapshot round trip changed hash"
            );
            let fork = world.fork_in_memory();
            assert_eq!(world_hash(&fork), before, "fork changed hash");
        }
    }

    #[test]
    fn degenerate_shapes_are_rejected_not_panics() {
        let bad_shapes: Vec<ColliderShape> = vec![
            ColliderShape::convex_hull(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            ColliderShape::convex_hull(vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ]),
            ColliderShape::convex_hull(vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
            ]),
            ColliderShape::convex_hull(vec![[1.0, 1.0, 1.0]; 5]),
            ColliderShape::convex_hull(vec![
                [0.0, 0.0, 0.0],
                [1.0, f32::NAN, 0.0],
                [0.0, 1.0, 1.0],
                [1.0, 0.0, 1.0],
            ]),
            ColliderShape::convex_hull(vec![[0.0, 1.0, 2.0]; 65_537]),
            ColliderShape::heightfield(vec![0.0; 4], 1, 4, 1.0),
            ColliderShape::heightfield(vec![0.0; 3], 2, 2, 1.0),
            ColliderShape::heightfield(vec![0.0, f32::NAN, 0.0, 0.0], 2, 2, 1.0),
            ColliderShape::heightfield(vec![0.0; 4], 2, 2, 0.0),
            ColliderShape::heightfield(vec![0.0; 4], 2, 2, -1.0),
            ColliderShape::cylinder(0.0, 0.5),
            ColliderShape::cylinder(1.0, -0.5),
            ColliderShape::half_space([0.0, 0.0, 0.0]),
            ColliderShape::half_space([f32::NAN, 0.0, 0.0]),
            ColliderShape::half_space([1e20, 0.0, 0.0]),
        ];
        for shape in bad_shapes {
            let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
            let result = world.insert_body(BodyDesc::new(entity(1), BodyKind::Fixed, shape));
            assert!(result.is_err(), "degenerate shape must be rejected");
        }
    }

    #[test]
    fn kinematic_bodies_move_and_hash_their_targets() {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        let mover = entity(1);
        world
            .insert_body(
                BodyDesc::new(mover, BodyKind::KinematicPosition, ColliderShape::ball(0.5))
                    .at([0.0, 1.0, 0.0]),
            )
            .unwrap();
        let glider = entity(2);
        world
            .insert_body(
                BodyDesc::new(
                    glider,
                    BodyKind::KinematicVelocity,
                    ColliderShape::ball(0.5),
                )
                .at([0.0, 3.0, 0.0])
                .with_linvel([1.0, 0.0, 0.0]),
            )
            .unwrap();
        for _ in 0..10 {
            world.step().unwrap();
        }
        assert_eq!(
            world.translation(mover),
            Some([0.0, 1.0, 0.0]),
            "no target, no move"
        );
        world
            .set_kinematic_position(mover, [2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0])
            .unwrap();
        let targeted = world_hash(&world);
        let bumped = [f32::from_bits(2.0f32.to_bits() + 1), 1.0, 0.0];
        world
            .set_kinematic_position(mover, bumped, [0.0, 0.0, 0.0, 1.0])
            .unwrap();
        assert_ne!(
            world_hash(&world),
            targeted,
            "1-ULP target change must hash differently"
        );
        world
            .set_kinematic_position(mover, [2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0])
            .unwrap();
        assert_eq!(world_hash(&world), targeted);
        world.step().unwrap();
        assert_eq!(world.translation(mover), Some([2.0, 1.0, 0.0]));
        for _ in 0..50 {
            world.step().unwrap();
        }
        let glider_x = world.translation(glider).expect("glider")[0];
        assert!(
            glider_x > 0.8,
            "velocity kinematic body should glide, x={glider_x}"
        );
        let before = world_hash(&world);
        let snapshot = world.snapshot().unwrap();
        world.restore(&snapshot).unwrap();
        assert_eq!(world_hash(&world), before);
        assert_eq!(
            world.body_info(mover).expect("info").kind,
            BodyKind::KinematicPosition
        );
        assert_eq!(
            world.body_info(glider).expect("info").kind,
            BodyKind::KinematicVelocity
        );
        let dyn_entity = entity(3);
        world
            .insert_body(
                BodyDesc::new(dyn_entity, BodyKind::Dynamic, ColliderShape::ball(0.5))
                    .at([0.0, 5.0, 0.0]),
            )
            .unwrap();
        assert!(world
            .set_kinematic_position(dyn_entity, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
            .is_err());
    }

    #[test]
    fn remove_body_is_canonical() {
        fn build() -> PhysicsWorld {
            let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
            ground(&mut world, entity(100));
            for i in 1..=20u64 {
                world
                    .insert_body(
                        BodyDesc::new(entity(i), BodyKind::Dynamic, ColliderShape::ball(0.5)).at([
                            i as f32 * 2.0 - 21.0,
                            3.0,
                            0.0,
                        ]),
                    )
                    .unwrap();
            }
            world
        }
        let removed = [3u64, 7, 11, 15, 19];
        let (mut a, mut b) = (build(), build());
        for _ in 0..50 {
            a.step().unwrap();
            b.step().unwrap();
        }
        for raw in removed {
            a.remove_body(entity(raw)).unwrap();
            b.remove_body(entity(raw)).unwrap();
        }
        assert_eq!(a.len(), 16);
        assert!(
            a.remove_body(entity(3)).is_err(),
            "second removal must fail"
        );
        assert!(
            a.remove_body(entity(999)).is_err(),
            "unknown removal must fail"
        );
        assert!(
            a.insert_body(
                BodyDesc::new(entity(3), BodyKind::Dynamic, ColliderShape::ball(0.5))
                    .at([0.0, 5.0, 0.0])
            )
            .is_err(),
            "removed entity id must not be reusable"
        );
        for _ in 0..500 {
            a.step().unwrap();
            b.step().unwrap();
        }
        assert_eq!(
            world_hash(&a),
            world_hash(&b),
            "twins diverged after removals"
        );
        for raw in removed {
            let hit = a
                .raycast(
                    [raw as f32 * 2.0 - 21.0, 5.0, 0.0],
                    [0.0, -1.0, 0.0],
                    20.0,
                    true,
                    None,
                )
                .unwrap();
            assert_ne!(
                hit.map(|hit| hit.entity),
                Some(entity(raw)),
                "removed body {raw} still raycastable"
            );
        }
    }

    #[test]
    fn collision_groups_filter_contacts_and_hash() {
        fn pair(groups: Option<(CollisionGroups, CollisionGroups)>) -> PhysicsWorld {
            let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, 0.0, 0.0]).unwrap();
            for (raw, x) in [(1u64, 0.0f32), (2u64, 0.5f32)] {
                let mut desc =
                    BodyDesc::new(entity(raw), BodyKind::Dynamic, ColliderShape::ball(0.5))
                        .at([x, 0.0, 0.0]);
                if let Some((first, second)) = groups {
                    desc = desc.with_groups(if raw == 1 { first } else { second });
                }
                world.insert_body(desc).unwrap();
            }
            world
        }
        let mut interacting = pair(None);
        let mut contacts = 0usize;
        for _ in 0..10 {
            interacting.step().unwrap();
            contacts += interacting.contact_events().len();
        }
        assert!(contacts >= 1, "default groups must interact");

        let mut filtered = pair(Some((
            CollisionGroups::new(0b001, 0b010),
            CollisionGroups::new(0b010, 0b100),
        )));
        for _ in 0..120 {
            filtered.step().unwrap();
            assert!(
                filtered.contact_events().is_empty(),
                "non-interacting groups produced a contact"
            );
        }
        assert_ne!(
            world_hash(&filtered),
            world_hash(&pair(None)),
            "collision groups must be hashed"
        );
    }
}
