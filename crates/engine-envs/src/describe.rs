//! Semantic description of a world: roles, semantic labels, flat entity
//! descriptions and the deterministic `world/describe` templates.
//!
//! Everything here is a pure function of the simulation state. Angles go
//! through `libm` (D12), numbers are rounded to fixed decimals before they are
//! printed, and no locale, clock or hash-order iteration is involved, so the
//! same state renders the same bytes on every machine (I12).

use std::fmt::Write as _;

use engine_core::binio::CanonicalSink;
use engine_core::{CanonicalReader, Component, CoreError, EntityId, EnvError, SimEnv};
use serde_json::{json, Map, Value};

use crate::util::{forward_from_yaw, yaw_from_rotation};
use crate::{AnyEnv, EnvKind};

/// What an entity is, for every entity of every environment. Every physics
/// body carries one, the floor and the walls included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleKind {
    Floor,
    Wall,
    Obstacle,
    Agent,
    Goal,
    Resource,
    DropSite,
    TeamScore,
}

impl RoleKind {
    /// Every role, in tag order.
    pub const ALL: [Self; 8] = [
        Self::Floor,
        Self::Wall,
        Self::Obstacle,
        Self::Agent,
        Self::Goal,
        Self::Resource,
        Self::DropSite,
        Self::TeamScore,
    ];

    /// Stable one-byte code stored in snapshots and hashes.
    pub fn tag(self) -> u8 {
        match self {
            Self::Floor => 1,
            Self::Wall => 2,
            Self::Obstacle => 3,
            Self::Agent => 4,
            Self::Goal => 5,
            Self::Resource => 6,
            Self::DropSite => 7,
            Self::TeamScore => 8,
        }
    }

    pub fn from_tag(tag: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|role| role.tag() == tag)
    }

    /// The name used by `world/query` and `world/describe`.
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

    pub fn parse(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|role| role.label() == label)
    }
}

/// Role component: present on every entity the environments spawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Role(pub RoleKind);

impl Component for Role {
    const NAME: &'static str = "envs::Role";

    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_u8(self.0.tag());
    }

    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        let tag = reader.read_u8()?;
        RoleKind::from_tag(tag)
            .map(Self)
            .ok_or_else(|| CoreError::InvalidData(format!("unknown role tag {tag}")))
    }
}

/// `engine/info` semantic-label table for one built-in env kind.
pub(crate) fn semantic_labels_json(kind: EnvKind) -> Value {
    let mut map = Map::new();
    for (id, label) in kind.semantic_table() {
        map.insert(id.to_string(), json!(label));
    }
    Value::Object(map)
}

/// Name of a physics `semantic` id, as sensors report it. Ids 4 and 6 are the
/// arena and forage agents; 0 is "no body".
pub fn semantic_label(id: u16) -> &'static str {
    match id {
        0 => "none",
        1 => "structure",
        2 => "static_obstacle",
        3 => "dynamic_obstacle",
        4 | 6 => "agent",
        5 => "resource",
        _ => "unknown",
    }
}

/// Every label [`semantic_label`] can return for a known id.
pub const SEMANTIC_LABELS: [&str; 6] = [
    "none",
    "structure",
    "static_obstacle",
    "dynamic_obstacle",
    "agent",
    "resource",
];

impl EnvKind {
    /// The semantic ids this environment's bodies use, with their labels.
    pub fn semantic_table(self) -> &'static [(u16, &'static str)] {
        match self {
            Self::PhysicsArena3d => &[
                (0, "none"),
                (1, "structure"),
                (2, "static_obstacle"),
                (3, "dynamic_obstacle"),
                (4, "agent"),
            ],
            Self::MultiAgentForage => {
                &[(0, "none"), (1, "structure"), (5, "resource"), (6, "agent")]
            }
        }
    }
}

/// One entity as exposed to tool-use agents. `None` pose means the entity has
/// no rigid body (goals, drop sites, scoreboards).
#[derive(Clone, Debug, PartialEq)]
pub struct EntityDesc {
    pub entity: EntityId,
    pub role: &'static str,
    /// True when the entity has a rigid body in the physics world.
    pub body: bool,
    pub position: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub linvel: Option<[f32; 3]>,
    pub semantic: u16,
    pub flags: Vec<(&'static str, f32)>,
}

impl EntityDesc {
    pub fn flag(&self, name: &str) -> Option<f32> {
        self.flags
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| *value)
    }
}

// ---- world/describe ----------------------------------------------------------

/// Coordinate convention of a description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frame {
    /// Absolute metres; bearings run from +Z toward +X.
    World,
    /// Offsets as `[right, up, forward]`; bearings are measured from the
    /// observer's heading and are positive to its right.
    Agent,
}

impl Frame {
    pub fn parse(label: &str) -> Option<Self> {
        match label {
            "world" => Some(Self::World),
            "agent" => Some(Self::Agent),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Agent => "agent",
        }
    }
}

/// What to describe and from whose point of view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescribeOptions {
    pub frame: Frame,
    pub agent_index: usize,
    /// Nearest other entities to list (`world/describe` allows 0 to 16).
    pub k: usize,
}

impl Default for DescribeOptions {
    fn default() -> Self {
        Self {
            frame: Frame::World,
            agent_index: 0,
            k: 4,
        }
    }
}

/// Longest distance of the `ahead` probe, in metres.
pub const AHEAD_RANGE: f32 = 20.0;
/// Largest `k` a description accepts.
pub const MAX_NEAR: usize = 16;
/// Radians to degrees, written once so the text template never recomputes it.
const DEGREES_PER_RADIAN: f64 = 57.295_779_513_082_32;

#[derive(Clone, Debug, PartialEq)]
struct Entry {
    id: u64,
    role: &'static str,
    /// World position, or `[right, up, forward]` in the agent frame.
    position: [f32; 3],
    distance: f32,
    bearing: f32,
    /// Flags worth printing, only when set (`dynamic`, `carrying`, `radius`).
    marks: Vec<(&'static str, f32)>,
}

#[derive(Clone, Debug, PartialEq)]
struct Observer {
    id: u64,
    index: usize,
    position: [f32; 3],
    yaw: f32,
    speed: f32,
    carrying: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct Ahead {
    id: u64,
    role: &'static str,
    distance: f32,
}

/// A deterministic, size-bounded description of one environment from one
/// agent's point of view. Render it with [`Description::to_json`] or
/// [`Description::to_text`]; both round every number to fixed decimals.
#[derive(Clone, Debug, PartialEq)]
pub struct Description {
    env: &'static str,
    tick: u64,
    done: bool,
    frame: Frame,
    half_extent: f32,
    observer: Observer,
    markers: Vec<Entry>,
    score: Option<(u32, u32)>,
    near: Vec<Entry>,
    ahead: Option<Ahead>,
}

/// Rounds to `decimals` (0 to 3) half away from zero, with no negative zero.
fn rounded(value: f32, decimals: usize) -> f64 {
    const SCALES: [f64; 4] = [1.0, 10.0, 100.0, 1000.0];
    let scale = SCALES[decimals.min(3)];
    let result = (f64::from(value) * scale).round() / scale;
    if result == 0.0 {
        0.0
    } else {
        result
    }
}

/// `value` as fixed-point text, e.g. `fixed(-0.001, 2) == "0.00"`.
fn fixed(value: f32, decimals: usize) -> String {
    format!("{:.*}", decimals, rounded(value, decimals))
}

fn degrees(radians: f32) -> String {
    let whole = (f64::from(radians) * DEGREES_PER_RADIAN).round();
    if whole == 0.0 {
        "0".to_string()
    } else {
        format!("{whole:+}")
    }
}

fn triple(values: [f32; 3], decimals: usize) -> Value {
    json!([
        rounded(values[0], decimals),
        rounded(values[1], decimals),
        rounded(values[2], decimals)
    ])
}

fn triple_text(values: [f32; 3]) -> String {
    format!(
        "({}, {}, {})",
        fixed(values[0], 2),
        fixed(values[1], 2),
        fixed(values[2], 2)
    )
}

impl Description {
    /// Observer position and heading are always absolute.
    fn entry_of(&self, desc: &EntityDesc, position: [f32; 3]) -> Entry {
        let observer = &self.observer;
        let dx = position[0] - observer.position[0];
        let dz = position[2] - observer.position[2];
        let distance = (dx * dx + dz * dz).sqrt();
        let world_bearing = libm::atan2f(dx, dz);
        let (shown, bearing) = match self.frame {
            Frame::World => (position, world_bearing),
            Frame::Agent => {
                let (sin, cos) = (libm::sinf(observer.yaw), libm::cosf(observer.yaw));
                let right = dx * cos - dz * sin;
                let forward = dx * sin + dz * cos;
                let mut relative = world_bearing - observer.yaw;
                if relative > std::f32::consts::PI {
                    relative -= std::f32::consts::TAU;
                } else if relative <= -std::f32::consts::PI {
                    relative += std::f32::consts::TAU;
                }
                (
                    [right, position[1] - observer.position[1], forward],
                    relative,
                )
            }
        };
        let marks = desc
            .flags
            .iter()
            .filter(|(name, value)| match *name {
                "dynamic" | "carrying" => *value != 0.0,
                "radius" => true,
                _ => false,
            })
            .copied()
            .collect();
        Entry {
            id: desc.entity.raw(),
            role: desc.role,
            position: shown,
            distance,
            bearing,
            marks,
        }
    }

    fn entry_json(&self, entry: &Entry, with_role: bool) -> Value {
        let mut map = Map::new();
        map.insert("id".to_string(), json!(entry.id));
        if with_role {
            map.insert("role".to_string(), json!(entry.role));
        }
        map.insert("dist".to_string(), json!(rounded(entry.distance, 2)));
        map.insert("bearing".to_string(), json!(rounded(entry.bearing, 3)));
        let key = match self.frame {
            Frame::World => "pos",
            Frame::Agent => "rel",
        };
        map.insert(key.to_string(), triple(entry.position, 2));
        for (name, value) in &entry.marks {
            let shown = if *name == "radius" {
                json!(rounded(*value, 2))
            } else {
                json!(true)
            };
            map.insert((*name).to_string(), shown);
        }
        Value::Object(map)
    }

    /// The description as JSON. Keys are the same on every call; numbers are
    /// rounded to 2 decimals (metres) or 3 (radians).
    pub fn to_json(&self) -> Value {
        let observer = &self.observer;
        let mut agent = Map::new();
        agent.insert("id".to_string(), json!(observer.id));
        agent.insert("index".to_string(), json!(observer.index));
        agent.insert("pos".to_string(), triple(observer.position, 2));
        agent.insert("yaw".to_string(), json!(rounded(observer.yaw, 3)));
        agent.insert("speed".to_string(), json!(rounded(observer.speed, 2)));
        if observer.carrying {
            agent.insert("carrying".to_string(), json!(true));
        }
        let mut map = Map::new();
        map.insert("env".to_string(), json!(self.env));
        map.insert("tick".to_string(), json!(self.tick));
        map.insert("done".to_string(), json!(self.done));
        map.insert("frame".to_string(), json!(self.frame.label()));
        map.insert(
            "half_extent".to_string(),
            json!(rounded(self.half_extent, 2)),
        );
        map.insert("agent".to_string(), Value::Object(agent));
        for marker in &self.markers {
            map.insert(marker.role.to_string(), self.entry_json(marker, false));
        }
        if let Some((deposits, target)) = self.score {
            map.insert(
                "score".to_string(),
                json!({"deposits": deposits, "target": target}),
            );
        }
        let near: Vec<Value> = self
            .near
            .iter()
            .map(|entry| self.entry_json(entry, true))
            .collect();
        map.insert("near".to_string(), Value::Array(near));
        if let Some(ahead) = &self.ahead {
            map.insert(
                "ahead".to_string(),
                json!({
                    "id": ahead.id,
                    "role": ahead.role,
                    "dist": rounded(ahead.distance, 2),
                }),
            );
        }
        Value::Object(map)
    }

    fn entry_text(&self, entry: &Entry) -> String {
        let place = match self.frame {
            Frame::World => "at",
            Frame::Agent => "rel",
        };
        let mut line = format!(
            "{} #{}: {} m, bearing {} deg, {} {}",
            entry.role,
            entry.id,
            fixed(entry.distance, 2),
            degrees(entry.bearing),
            place,
            triple_text(entry.position)
        );
        for (name, value) in &entry.marks {
            if *name == "radius" {
                let _ = write!(line, ", radius {} m", fixed(*value, 2));
            } else {
                let _ = write!(line, ", {name}");
            }
        }
        line
    }

    /// The description as plain text for language models: one fact per line,
    /// numbers in fixed decimals, bearings in whole degrees.
    pub fn to_text(&self) -> String {
        let observer = &self.observer;
        let mut text = String::with_capacity(512);
        let legend = match self.frame {
            Frame::World => "bearing: deg from +Z toward +X; (x, y, z) m",
            Frame::Agent => "bearing: deg from heading, + is right; rel (right, up, forward) m",
        };
        let _ = writeln!(
            text,
            "{} tick {}{}, {} frame ({legend})",
            self.env,
            self.tick,
            if self.done { " done" } else { "" },
            self.frame.label()
        );
        let _ = write!(
            text,
            "agent #{} (index {}): at {}, yaw {} deg, speed {} m/s",
            observer.id,
            observer.index,
            triple_text(observer.position),
            degrees(observer.yaw),
            fixed(observer.speed, 2)
        );
        if observer.carrying {
            text.push_str(", carrying");
        }
        text.push('\n');
        for marker in &self.markers {
            let _ = writeln!(text, "{}", self.entry_text(marker));
        }
        if let Some((deposits, target)) = self.score {
            let _ = writeln!(text, "score: {deposits}/{target}");
        }
        if self.near.is_empty() {
            text.push_str("near: none\n");
        } else {
            text.push_str("near:\n");
            for entry in &self.near {
                let _ = writeln!(text, "  {}", self.entry_text(entry));
            }
        }
        match &self.ahead {
            Some(ahead) => {
                let _ = write!(
                    text,
                    "ahead: {} #{} at {} m",
                    ahead.role,
                    ahead.id,
                    fixed(ahead.distance, 2)
                );
            }
            None => {
                let _ = write!(text, "ahead: clear {} m", fixed(AHEAD_RANGE, 2));
            }
        }
        text
    }
}

/// Describes `env` from agent `options.agent_index`'s point of view.
pub fn describe(env: &AnyEnv, options: &DescribeOptions) -> Result<Description, EnvError> {
    let observer_entity = env
        .agent_entity(options.agent_index)
        .ok_or_else(|| EnvError::BadState("environment has no such agent".to_string()))?;
    let descriptions = env.entity_descriptions();
    let observer_desc = descriptions
        .iter()
        .find(|desc| desc.entity == observer_entity)
        .ok_or_else(|| EnvError::BadState("observer is not described".to_string()))?;
    let (Some(position), Some(rotation)) = (observer_desc.position, observer_desc.rotation) else {
        return Err(EnvError::BadState("observer has no body".to_string()));
    };
    let linvel = observer_desc.linvel.unwrap_or([0.0; 3]);
    let yaw = yaw_from_rotation(rotation);
    let kind = env
        .kind_enum()
        .ok_or_else(|| EnvError::BadState("environment is not a reference env".to_string()))?;
    let half_extent = if let Some(arena) = env.arena() {
        arena.config().arena_half_extent
    } else if let Some(forage) = env.forage() {
        forage.config().arena_half_extent
    } else {
        return Err(EnvError::BadState(
            "environment is not a reference env".to_string(),
        ));
    };
    let mut description = Description {
        env: kind.label(),
        tick: env.tick(),
        done: env.is_done(),
        frame: options.frame,
        half_extent,
        observer: Observer {
            id: observer_entity.raw(),
            index: options.agent_index,
            position,
            yaw,
            speed: (linvel[0] * linvel[0] + linvel[2] * linvel[2]).sqrt(),
            carrying: observer_desc
                .flag("carrying")
                .is_some_and(|value| value != 0.0),
        },
        markers: Vec::new(),
        score: None,
        near: Vec::new(),
        ahead: None,
    };

    let mut near: Vec<Entry> = Vec::new();
    for desc in &descriptions {
        if desc.entity == observer_entity {
            continue;
        }
        match RoleKind::parse(desc.role) {
            Some(RoleKind::Goal | RoleKind::DropSite) => {
                if let Some(place) = desc.position {
                    let entry = description.entry_of(desc, place);
                    description.markers.push(entry);
                }
            }
            Some(RoleKind::TeamScore) => {
                let deposits = desc.flag("deposits").unwrap_or(0.0);
                let target = desc.flag("target").unwrap_or(0.0);
                description.score = Some((deposits as u32, target as u32));
            }
            Some(RoleKind::Obstacle | RoleKind::Agent | RoleKind::Resource) => {
                if desc.flag("held").is_some_and(|value| value != 0.0) {
                    continue;
                }
                if let Some(place) = desc.position {
                    near.push(description.entry_of(desc, place));
                }
            }
            Some(RoleKind::Floor | RoleKind::Wall) | None => {}
        }
    }
    near.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
    near.truncate(options.k.min(MAX_NEAR));
    description.near = near;

    let origin = [position[0], position[1] + 0.25, position[2]];
    let physics = env
        .physics()
        .ok_or_else(|| EnvError::BadState("environment has no physics world".to_string()))?;
    let hit = physics
        .raycast(
            origin,
            forward_from_yaw(yaw),
            AHEAD_RANGE,
            true,
            Some(observer_entity),
        )
        .map_err(|error| EnvError::Physics(error.to_string()))?;
    description.ahead = hit.map(|hit| Ahead {
        id: hit.entity.raw(),
        role: descriptions
            .iter()
            .find(|desc| desc.entity == hit.entity)
            .map_or("unknown", |desc| desc.role),
        distance: hit.distance,
    });
    Ok(description)
}

impl AnyEnv {
    /// A deterministic description of the world for agent `options.agent_index`.
    pub fn describe(&self, options: &DescribeOptions) -> Result<Description, EnvError> {
        describe(self, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AnyEnv, EnvKind};
    use engine_core::{ObservationSpec, SimEnv};

    #[test]
    fn descriptions_cover_all_roles() {
        let mut arena = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
        arena.reset(7).unwrap();
        let descriptions = arena.entity_descriptions();
        for role in ["floor", "wall", "agent", "goal", "obstacle"] {
            assert!(
                descriptions.iter().any(|desc| desc.role == role),
                "missing {role}"
            );
        }
        assert!(descriptions.iter().all(|desc| desc
            .position
            .is_none_or(|position| position.iter().all(|value| value.is_finite()))));

        let mut forage = AnyEnv::new(EnvKind::MultiAgentForage).unwrap();
        forage.reset(7).unwrap();
        let descriptions = forage.entity_descriptions();
        for role in [
            "agent",
            "resource",
            "drop_site",
            "team_score",
            "floor",
            "wall",
        ] {
            assert!(
                descriptions.iter().any(|desc| desc.role == role),
                "missing {role}"
            );
        }
        assert_eq!(
            descriptions
                .iter()
                .filter(|desc| desc.role == "agent")
                .count(),
            4
        );
        assert_eq!(
            descriptions
                .iter()
                .filter(|desc| desc.role == "wall")
                .count(),
            4
        );
    }

    #[test]
    fn camera_poses_are_finite_after_reset() {
        let mut arena = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
        arena.reset(1).unwrap();
        let (origin, yaw) = arena.camera_pose(0).unwrap();
        assert!(origin.iter().all(|value| value.is_finite()));
        assert!(yaw.is_finite());

        let mut forage = AnyEnv::new(EnvKind::MultiAgentForage).unwrap();
        forage.reset(1).unwrap();
        assert!(forage.camera_pose(0).is_some());
        assert!(forage.camera_pose(8).is_none());
    }

    #[test]
    fn every_body_has_a_role() {
        for kind in EnvKind::all() {
            for seed in [1, 7, 19] {
                let mut env = AnyEnv::new(kind).unwrap();
                env.reset(seed).unwrap();
                let zero = vec![0.0; env.action_spec().dim];
                for _ in 0..30 {
                    env.step(&zero).unwrap();
                }
                let descriptions = env.entity_descriptions();
                let bodies = env.physics().unwrap().len();
                assert!(bodies > 0);
                // Every body is described, with a role, and nothing but the
                // markers (goal, drop site, scoreboard) is left out of the count.
                let described_bodies = descriptions.iter().filter(|desc| desc.body).count();
                assert_eq!(
                    described_bodies,
                    bodies,
                    "{} seed {seed}: world/query describes {described_bodies} bodies, physics has {bodies}",
                    kind.label()
                );
                for entity in env.physics().unwrap().entities() {
                    let desc = descriptions
                        .iter()
                        .find(|desc| desc.entity == entity)
                        .unwrap_or_else(|| panic!("body {entity:?} has no description"));
                    assert!(
                        RoleKind::parse(desc.role).is_some(),
                        "{}: {entity:?} has no role",
                        kind.label()
                    );
                    assert_ne!(desc.semantic, 0, "{} bodies carry a semantic id", desc.role);
                }
                let markers = descriptions.len() - described_bodies;
                match kind {
                    EnvKind::PhysicsArena3d => assert_eq!(markers, 1, "the goal"),
                    EnvKind::MultiAgentForage => assert_eq!(markers, 2, "drop site and score"),
                }
                // The role of every described entity is the stored component.
                let world_entities = env.entity_count();
                assert_eq!(descriptions.len(), world_entities, "no entity is hidden");
            }
        }
    }

    #[test]
    fn roles_round_trip_and_reject_unknown_tags() {
        for role in RoleKind::ALL {
            assert_eq!(RoleKind::from_tag(role.tag()), Some(role));
            assert_eq!(RoleKind::parse(role.label()), Some(role));
        }
        assert_eq!(RoleKind::from_tag(0), None);
        assert_eq!(RoleKind::from_tag(9), None);
        let mut bytes = Vec::new();
        {
            let mut writer = engine_core::CanonicalWriter::new();
            Role(RoleKind::Wall).encode(&mut writer);
            bytes.extend_from_slice(writer.as_bytes());
        }
        let decoded = Role::decode(&mut CanonicalReader::new(&bytes)).unwrap();
        assert_eq!(decoded, Role(RoleKind::Wall));
        assert!(Role::decode(&mut CanonicalReader::new(&[42])).is_err());
    }

    #[test]
    fn roles_survive_every_snapshot_path() {
        use engine_core::Snapshotable;
        for kind in EnvKind::all() {
            let mut env = AnyEnv::new(kind).unwrap();
            env.reset(3).unwrap();
            let zero = vec![0.0; env.action_spec().dim];
            for _ in 0..10 {
                env.step(&zero).unwrap();
            }
            let before = env.entity_descriptions();
            let sealed = env.snapshot().unwrap();
            let restored = AnyEnv::from_snapshot(&sealed).unwrap();
            assert_eq!(restored.entity_descriptions(), before);
            let forked = env.fork_in_memory().unwrap();
            assert_eq!(forked.entity_descriptions(), before);
        }
    }

    #[test]
    fn semantic_labels_cover_every_body() {
        for kind in EnvKind::all() {
            let mut env = AnyEnv::new(kind).unwrap();
            env.reset(5).unwrap();
            let table = kind.semantic_table();
            for desc in env.entity_descriptions() {
                let (_, label) = table
                    .iter()
                    .find(|(id, _)| *id == desc.semantic)
                    .unwrap_or_else(|| {
                        panic!("{}: unlisted semantic {}", kind.label(), desc.semantic)
                    });
                assert_eq!(*label, semantic_label(desc.semantic));
                assert!(SEMANTIC_LABELS.contains(label));
            }
        }
        assert_eq!(semantic_label(99), "unknown");
    }

    #[test]
    fn spec_json_carries_bounds_units_and_labels() {
        let mut arena = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
        arena.reset(1).unwrap();
        let json = serde_json::to_value(arena.observation_spec()).unwrap();
        assert_eq!(json["fields"][0]["unit"], "frac");
        assert_eq!(json["fields"][0]["low"], 0.0);
        assert_eq!(json["fields"][0]["high"], 1.0);
        assert_eq!(json["fields"][1]["labels"][8], "yaw_rate_rps");
        assert_eq!(json["fields"][1]["labels"].as_array().unwrap().len(), 9);
        let action = serde_json::to_value(arena.action_spec()).unwrap();
        assert_eq!(action["names"], json!(["forward", "strafe", "yaw"]));
        assert_eq!(
            action["units"],
            json!(["frac of 12 N", "frac of 10 N", "frac of 3 N*m"])
        );
        let plain = serde_json::to_value(ObservationSpec::new(&[("a", 1)])).unwrap();
        assert!(plain["fields"][0].get("unit").is_none());
        assert!(plain["fields"][0]["low"].is_null());
        let old: ObservationSpec =
            serde_json::from_str(r#"{"dim":2,"fields":[{"name":"a","offset":0,"len":2}]}"#)
                .unwrap();
        assert_eq!(old.fields[0].unit, "");
        let old_action: engine_core::ActionSpec =
            serde_json::from_str(r#"{"dim":1,"low":[-1.0],"high":[1.0]}"#).unwrap();
        assert!(old_action.names.is_empty());
    }

    #[test]
    fn forage_observation_splits_per_agent_without_moving_a_byte() {
        for agents in [2usize, 4, 8] {
            let config = crate::ForageConfig {
                num_agents: agents,
                ..crate::ForageConfig::default()
            };
            let mut env = crate::MultiAgentForage::new(config).unwrap();
            env.reset(9).unwrap();
            let spec = env.observation_spec();
            assert_eq!(spec.fields.len(), agents);
            assert_eq!(spec.dim, agents * 23);
            for (index, field) in spec.fields.iter().enumerate() {
                assert_eq!(field.name, format!("agent_{index}"));
                assert_eq!(field.offset, index * 23);
                assert_eq!(field.len, 23);
                assert_eq!(field.labels.len(), 23);
            }
            let action = env.action_spec();
            assert_eq!(action.names.len(), action.dim);
            assert_eq!(action.units.len(), action.dim);
            assert_eq!(action.names[4], "agent_1.strafe");
        }
    }

    fn describe_text(env: &AnyEnv, frame: Frame) -> String {
        let options = DescribeOptions {
            frame,
            ..DescribeOptions::default()
        };
        env.describe(&options).unwrap().to_text()
    }

    #[test]
    fn describe_is_a_pure_function_of_the_state() {
        for kind in EnvKind::all() {
            let mut first = AnyEnv::new(kind).unwrap();
            let mut second = AnyEnv::new(kind).unwrap();
            first.reset(7).unwrap();
            second.reset(7).unwrap();
            let dim = first.action_spec().dim;
            for tick in 0..60 {
                let action: Vec<f32> = (0..dim)
                    .map(|slot| ((tick + slot) % 5) as f32 / 4.0 - 0.5)
                    .collect();
                first.step(&action).unwrap();
                second.step(&action).unwrap();
                for frame in [Frame::World, Frame::Agent] {
                    assert_eq!(describe_text(&first, frame), describe_text(&second, frame));
                    let options = DescribeOptions {
                        frame,
                        ..DescribeOptions::default()
                    };
                    assert_eq!(
                        first.describe(&options).unwrap().to_json().to_string(),
                        second.describe(&options).unwrap().to_json().to_string()
                    );
                }
            }
        }
    }

    #[test]
    fn text_template_is_fixed_decimals_without_negative_zero() {
        assert_eq!(fixed(-0.001, 2), "0.00");
        assert_eq!(fixed(1.0, 2), "1.00");
        assert_eq!(fixed(2.345, 2), "2.35");
        assert_eq!(fixed(-2.345, 2), "-2.35");
        assert_eq!(degrees(0.0), "0");
        assert_eq!(degrees(-0.001), "0");
        assert_eq!(degrees(std::f32::consts::FRAC_PI_2), "+90");
        assert_eq!(degrees(-std::f32::consts::FRAC_PI_2), "-90");
        assert_eq!(rounded(-0.0004, 3), 0.0);
        assert!(rounded(-0.0004, 3).is_sign_positive());

        let mut env = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
        env.reset(7).unwrap();
        let text = describe_text(&env, Frame::World);
        assert!(
            text.starts_with("physics_arena_3d tick 0, world frame"),
            "{text}"
        );
        assert!(text.contains("goal #"), "{text}");
        assert!(text.contains("near:\n"), "{text}");
        assert!(text.contains("ahead: "), "{text}");
        assert!(!text.contains("-0.00"), "{text}");
        assert!(text.is_ascii());
        let agent = describe_text(&env, Frame::Agent);
        assert!(agent.contains("rel ("), "{agent}");
    }

    #[test]
    fn agent_frame_bearing_is_relative_to_the_heading() {
        let mut env = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
        env.reset(11).unwrap();
        // Turn the agent so its heading differs from the world axes.
        for _ in 0..40 {
            env.step(&[0.0, 0.0, 1.0]).unwrap();
        }
        let world = env.describe(&DescribeOptions::default()).unwrap().to_json();
        let relative = env
            .describe(&DescribeOptions {
                frame: Frame::Agent,
                ..DescribeOptions::default()
            })
            .unwrap()
            .to_json();
        let yaw = world["agent"]["yaw"].as_f64().unwrap();
        assert!(yaw.abs() > 0.05, "the agent should have turned, yaw {yaw}");
        let absolute = world["goal"]["bearing"].as_f64().unwrap();
        let shown = relative["goal"]["bearing"].as_f64().unwrap();
        let mut expected = absolute - yaw;
        if expected > std::f64::consts::PI {
            expected -= std::f64::consts::TAU;
        } else if expected <= -std::f64::consts::PI {
            expected += std::f64::consts::TAU;
        }
        assert!((shown - expected).abs() < 0.0025, "{shown} vs {expected}");
        assert_eq!(world["goal"]["dist"], relative["goal"]["dist"]);
        assert!(relative["goal"].get("rel").is_some());
        assert!(world["goal"].get("pos").is_some());
    }

    #[test]
    fn forage_description_lists_resources_the_drop_site_and_the_score() {
        let mut env = AnyEnv::new(EnvKind::MultiAgentForage).unwrap();
        env.reset(5).unwrap();
        let value = env
            .describe(&DescribeOptions {
                k: 6,
                ..DescribeOptions::default()
            })
            .unwrap()
            .to_json();
        assert_eq!(value["score"]["target"], 6);
        assert!(value.get("drop_site").is_some());
        let near = value["near"].as_array().unwrap();
        assert_eq!(near.len(), 6);
        let distances: Vec<f64> = near
            .iter()
            .map(|entry| entry["dist"].as_f64().unwrap())
            .collect();
        assert!(distances.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(near.iter().any(|entry| entry["role"] == "resource"));
        let walls = near.iter().filter(|entry| entry["role"] == "wall").count();
        assert_eq!(walls, 0, "structure is not listed as a neighbour");
        let missing = env.describe(&DescribeOptions {
            agent_index: 9,
            ..DescribeOptions::default()
        });
        assert!(missing.is_err());
    }
}
