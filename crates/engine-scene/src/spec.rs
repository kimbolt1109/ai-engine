//! `SceneSpec` v1: a closed, serde-deserialised description of a whole
//! world (P4-M2). Every struct denies unknown fields, so a typo is a parse
//! error, never a silently ignored key (the lesson of the config parsers).
//! The term sets are deliberately closed — spawners, controllers,
//! observations, rewards and terminations below are the whole v1 vocabulary;
//! there is no expression language.
//!
//! Stage 1 of P4-M2 is this crate's types, `validate` and the canonical
//! spec hash; building a `SceneEnv` from a spec is stage 2 (`build.rs`).

use serde::{Deserialize, Serialize};

/// The only format string v1 accepts.
pub const SCENE_FORMAT: &str = "ai-engine/scene@1";

fn default_dt() -> f32 {
    1.0 / 60.0
}

fn default_gravity() -> [f32; 3] {
    [0.0, -9.81, 0.0]
}

fn one() -> u32 {
    1
}

/// One whole world: room, agents, spawned entities, and how observations,
/// rewards and episode termination are composed from them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSpec {
    /// Must equal [`SCENE_FORMAT`]; checked by `validate`.
    pub format: String,
    /// Scene name (the env label when built; diagnostics and payload tags).
    pub name: String,
    #[serde(default = "default_dt")]
    pub dt: f32,
    #[serde(default = "default_gravity")]
    pub gravity: [f32; 3],
    pub room: RoomSpec,
    /// At least one agent; built first, in list order.
    pub agents: Vec<AgentSpec>,
    /// Entities after the agents, in list order (entity allocation and
    /// Rapier insertion order follow this list exactly).
    #[serde(default)]
    pub spawners: Vec<SpawnerSpec>,
    pub observations: Vec<ObservationTerm>,
    pub rewards: Vec<RewardTerm>,
    pub terminations: Vec<TerminationTerm>,
}

/// The shared room shell: floor plus four walls (see `core::build_room`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomSpec {
    pub half_extent: f32,
    pub wall_height: f32,
    pub wall_thickness: f32,
}

/// One controllable agent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentSpec {
    pub shape: ShapeSpec,
    pub spawn: PlacementTerm,
    pub controller: ControllerTerm,
    /// Physics semantic id (arena agent: 4, forage agent: 6).
    #[serde(default)]
    pub semantic: u16,
    #[serde(default = "default_friction")]
    pub friction: f32,
    /// `[linear, angular]` damping.
    #[serde(default)]
    pub damping: [f32; 2],
    #[serde(default)]
    pub lock_rotation_xz: bool,
}

fn default_friction() -> f32 {
    0.6
}

/// Collider shapes (the closed v1 set).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShapeSpec {
    Cuboid { half_extents: [f32; 3] },
    Ball { radius: f32 },
    CapsuleY { half_height: f32, radius: f32 },
}

/// How an entity's position is chosen. `Fixed` is verbatim. `UniformBox`
/// draws x, then y, then z from `center ± half_extents`. `Rejection` draws
/// x/z pairs in `[min, max]` until the `avoid` rule passes (`attempts`
/// tries), then falls back deterministically; the resulting position is
/// `[x, y, z]` with `y` decided by the spawner (0 for markers, the drawn
/// half-height/height for bodies — see `SizeRandom`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlacementTerm {
    Fixed {
        position: [f32; 3],
    },
    UniformBox {
        center: [f32; 3],
        half_extents: [f32; 3],
    },
    Rejection {
        min: [f32; 2],
        max: [f32; 2],
        avoid: AvoidTerm,
        attempts: u32,
        fallback: FallbackTerm,
    },
}

/// The acceptance rule of a `Rejection` placement. The two rules keep their
/// distinct float operations: origin distance compares after a square root
/// (`>= min_distance`), occupied clearance compares squared (`> clearance_sq`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AvoidTerm {
    /// Distance from the origin (xz) must be at least `min_distance`.
    OriginDistance { min_distance: f32 },
    /// Squared distance from every occupied point (agent spawns, markers
    /// and earlier placements, in build order) must exceed `clearance_sq`.
    Occupied { clearance_sq: f32 },
    /// First candidate always accepted.
    None,
}

/// What a `Rejection` placement does after `attempts` failures. The spiral
/// index is the spawner's per-type entity index (0-based within its
/// spawner), matching the arena's static/dynamic fallback formulas.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FallbackTerm {
    Spiral {
        angle_per_index: f32,
        angle_offset: f32,
        radius: FallbackRadius,
    },
    Point {
        position: [f32; 3],
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FallbackRadius {
    HalfMinus { amount: f32 },
    HalfScale { scale: f32 },
}

/// Per-entity size draws, taken after placement in the order listed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SizeRandom {
    /// Draws cuboid half-extents x, y, z in that order; the placement y is
    /// the drawn y half-extent.
    CuboidHalfExtents { min: [f32; 3], max: [f32; 3] },
    /// Draws the ball radius, then the placement height (y).
    BallRadius {
        radius_min: f32,
        radius_max: f32,
        height_min: f32,
        height_max: f32,
    },
}

/// Entity roles, mirroring `engine_envs::RoleKind` labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoleSpec {
    Floor,
    Wall,
    Obstacle,
    Agent,
    Goal,
    Resource,
    DropSite,
    TeamScore,
}

impl RoleSpec {
    pub fn label(self) -> &'static str {
        match self {
            Self::Floor => "floor",
            Self::Wall => "wall",
            Self::Obstacle => "obstacle",
            Self::Agent => "agent",
            Self::Goal => "goal",
            Self::Resource => "resource",
            Self::DropSite => "drop_site",
            Self::TeamScore => "team_score",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "floor" => Some(Self::Floor),
            "wall" => Some(Self::Wall),
            "obstacle" => Some(Self::Obstacle),
            "agent" => Some(Self::Agent),
            "goal" => Some(Self::Goal),
            "resource" => Some(Self::Resource),
            "drop_site" => Some(Self::DropSite),
            "team_score" => Some(Self::TeamScore),
            _ => None,
        }
    }
}

/// Rigid-body properties of a spawned entity (markers have none).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BodySpec {
    pub kind: BodyKindSpec,
    #[serde(default = "default_friction")]
    pub friction: f32,
    #[serde(default)]
    pub restitution: f32,
    #[serde(default = "default_density")]
    pub density: f32,
    /// `[linear, angular]` damping.
    #[serde(default)]
    pub damping: [f32; 2],
    #[serde(default)]
    pub semantic: u16,
    #[serde(default)]
    pub lock_rotation_xz: bool,
}

fn default_density() -> f32 {
    1.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyKindSpec {
    Fixed,
    Dynamic,
}

/// One repeated spawn rule. Exactly one of `shape`/`size_random` gives the
/// collider kind (with `size_random` the shape's dims are drawn per entity
/// and `shape` may be omitted); `body: None` makes a marker (no collider).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpawnerSpec {
    pub name: String,
    pub role: RoleSpec,
    #[serde(default)]
    pub shape: Option<ShapeSpec>,
    #[serde(default)]
    pub body: Option<BodySpec>,
    pub placement: PlacementTerm,
    #[serde(default = "one")]
    pub count: u32,
    #[serde(default)]
    pub size_random: Option<SizeRandom>,
    /// Radius component for `Goal`/`DropSite` markers (required for those
    /// roles, forbidden otherwise — see `validate`).
    #[serde(default)]
    pub marker_radius: Option<f32>,
}

/// How an agent's action becomes force/torque for one tick.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControllerTerm {
    /// Arena-style: action `[forward, strafe, yaw]`, forward/strafe along
    /// the agent's current yaw, scaled by the three forces.
    YawForce {
        forward_force: f32,
        strafe_force: f32,
        yaw_torque: f32,
    },
    /// World-axis force: action `[x, z, yaw]`, force `[x*scale, 0, z*scale]`
    /// plus yaw torque.
    DirectForce { scale: f32, yaw_torque: f32 },
}

/// One observation block, concatenated in list order.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationTerm {
    /// Two-ring lidar fan: `rays` total (even; half per ring), ring
    /// elevations `ring * ring_elevation_step`, origin offset up by
    /// `origin_height_offset`, values `distance / max_distance` clamped.
    LidarRings {
        rays: u32,
        max_distance: f32,
        ring_elevation_step: f32,
        origin_height_offset: f32,
    },
    /// `[x/half, y, z/half, vx, vy, vz, sin(yaw), cos(yaw), angvel_y]`.
    EgoPose,
    /// Velocity `[vx, vy, vz]`.
    Linvel,
    /// `[sin(yaw), cos(yaw)]`.
    YawSincos,
    /// One angular-velocity component.
    AngvelAxis { axis: AxisSpec },
    /// `(target - agent) / half_extent` xyz plus 3-D distance / half_extent
    /// to the first entity with `target_role`.
    RelativeVector { target_role: RoleSpec },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisSpec {
    X,
    Y,
    Z,
}

/// One reward component, summed in list order each tick.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RewardTerm {
    /// `(previous horizontal distance - distance) * scale`, tracked per
    /// agent against the first entity with `target_role`.
    DistancePotential { target_role: RoleSpec, scale: f32 },
    /// Constant per tick.
    PerTick { reward: f32 },
    /// `amount` (added as-is, so penalties are negative) on any tick where
    /// a started solid contact involves the agent.
    ContactPenalty { amount: f32 },
    /// `amount` added on the tick a `WithinDistance` termination fires.
    ReachBonus { amount: f32 },
}

/// One episode-ending condition. `WithinDistance` terminates; the others
/// truncate. Conditions are evaluated after movement and reward.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TerminationTerm {
    /// Horizontal distance to the first `target_role` entity is at most
    /// its marker radius + `margin`.
    WithinDistance {
        target_role: RoleSpec,
        margin: f32,
    },
    TickLimit {
        ticks: u64,
    },
    /// Agent centre y below `height`.
    BelowHeight {
        height: f32,
    },
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn arena_spec() -> SceneSpec {
        SceneSpec {
            format: SCENE_FORMAT.into(),
            name: "physics_arena_3d".into(),
            dt: default_dt(),
            gravity: default_gravity(),
            room: RoomSpec {
                half_extent: 9.0,
                wall_height: 1.2,
                wall_thickness: 0.4,
            },
            agents: vec![AgentSpec {
                shape: ShapeSpec::CapsuleY {
                    half_height: 0.5,
                    radius: 0.35,
                },
                spawn: PlacementTerm::Fixed {
                    position: [0.0, 0.9, 0.0],
                },
                controller: ControllerTerm::YawForce {
                    forward_force: 12.0,
                    strafe_force: 10.0,
                    yaw_torque: 3.0,
                },
                semantic: 4,
                friction: 0.6,
                damping: [0.5, 2.0],
                lock_rotation_xz: true,
            }],
            spawners: vec![
                SpawnerSpec {
                    name: "goal".into(),
                    role: RoleSpec::Goal,
                    shape: None,
                    body: None,
                    placement: PlacementTerm::Rejection {
                        min: [-7.0, -7.0],
                        max: [7.0, 7.0],
                        avoid: AvoidTerm::OriginDistance { min_distance: 4.0 },
                        attempts: 64,
                        fallback: FallbackTerm::Point {
                            position: [4.5, 0.0, 0.0],
                        },
                    },
                    count: 1,
                    size_random: None,
                    marker_radius: Some(1.2),
                },
                SpawnerSpec {
                    name: "static_obstacles".into(),
                    role: RoleSpec::Obstacle,
                    shape: Some(ShapeSpec::Cuboid {
                        half_extents: [0.7, 0.8, 0.7],
                    }),
                    body: Some(BodySpec {
                        kind: BodyKindSpec::Fixed,
                        friction: 0.7,
                        restitution: 0.0,
                        density: 1.0,
                        damping: [0.0, 0.0],
                        semantic: 2,
                        lock_rotation_xz: false,
                    }),
                    placement: PlacementTerm::Rejection {
                        min: [-8.0, -8.0],
                        max: [8.0, 8.0],
                        avoid: AvoidTerm::Occupied { clearance_sq: 9.0 },
                        attempts: 64,
                        fallback: FallbackTerm::Spiral {
                            angle_per_index: 2.399_963_2,
                            angle_offset: 0.0,
                            radius: FallbackRadius::HalfMinus { amount: 1.5 },
                        },
                    },
                    count: 8,
                    size_random: Some(SizeRandom::CuboidHalfExtents {
                        min: [0.4, 0.4, 0.4],
                        max: [1.0, 1.2, 1.0],
                    }),
                    marker_radius: None,
                },
                SpawnerSpec {
                    name: "dynamic_obstacles".into(),
                    role: RoleSpec::Obstacle,
                    shape: Some(ShapeSpec::Ball { radius: 0.45 }),
                    body: Some(BodySpec {
                        kind: BodyKindSpec::Dynamic,
                        friction: 0.5,
                        restitution: 0.0,
                        density: 1.0,
                        damping: [0.2, 0.5],
                        semantic: 3,
                        lock_rotation_xz: false,
                    }),
                    placement: PlacementTerm::Rejection {
                        min: [-8.0, -8.0],
                        max: [8.0, 8.0],
                        avoid: AvoidTerm::Occupied { clearance_sq: 9.0 },
                        attempts: 64,
                        fallback: FallbackTerm::Spiral {
                            angle_per_index: 1.7,
                            angle_offset: 0.4,
                            radius: FallbackRadius::HalfScale { scale: 0.6 },
                        },
                    },
                    count: 4,
                    size_random: Some(SizeRandom::BallRadius {
                        radius_min: 0.3,
                        radius_max: 0.6,
                        height_min: 0.8,
                        height_max: 2.5,
                    }),
                    marker_radius: None,
                },
            ],
            observations: vec![
                ObservationTerm::LidarRings {
                    rays: 16,
                    max_distance: 20.0,
                    ring_elevation_step: 0.35,
                    origin_height_offset: 0.25,
                },
                ObservationTerm::EgoPose,
                ObservationTerm::RelativeVector {
                    target_role: RoleSpec::Goal,
                },
            ],
            rewards: vec![
                RewardTerm::DistancePotential {
                    target_role: RoleSpec::Goal,
                    scale: 5.0,
                },
                RewardTerm::PerTick { reward: -0.01 },
                RewardTerm::ContactPenalty { amount: -0.5 },
                RewardTerm::ReachBonus { amount: 10.0 },
            ],
            terminations: vec![
                TerminationTerm::WithinDistance {
                    target_role: RoleSpec::Goal,
                    margin: 0.35,
                },
                TerminationTerm::TickLimit { ticks: 900 },
                TerminationTerm::BelowHeight { height: -2.0 },
            ],
        }
    }

    #[test]
    fn arena_fixture_spec_is_valid() {
        let spec = arena_spec();
        crate::validate::validate(&spec).expect("arena fixture spec must validate");
        let json = serde_json::to_string(&spec).expect("serialize");
        let parsed: SceneSpec = serde_json::from_str(&json).expect("round trip");
        assert_eq!(parsed, spec);
    }

    #[test]
    fn unknown_fields_are_parse_errors() {
        let mut value = serde_json::to_value(arena_spec()).expect("value");
        value
            .as_object_mut()
            .expect("object")
            .insert("bogus".into(), serde_json::json!(1));
        assert!(serde_json::from_value::<SceneSpec>(value).is_err());
    }
}
