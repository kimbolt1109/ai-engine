//! The semantic world surface: `world/describe`, the spatial queries
//! (`world/raycast`, `world/overlap`, `world/nearest`, `world/line_of_sight`),
//! the `world/query` extensions and the opt-in `float_format`.
//!
//! These methods are strict: a key the method does not know is refused, `null`
//! is never read as "absent", and a bound the input schema states is a bound the
//! parser enforces (`scripts/check_mcp_conformance.py` fails on any gap).

use engine_core::{EntityId, SimEnv};
use engine_envs::{
    semantic_label, AnyEnv, DescribeOptions, EntityDesc, Frame, RoleKind, MAX_NEAR, SEMANTIC_LABELS,
};
use serde_json::{json, Map, Number, Value};

use crate::search::keys;
use crate::server::{json_u64, RpcError};

/// Longest ray, sphere radius or capsule half height a query accepts, in metres.
pub(crate) const MAX_RANGE: f64 = 10_000.0;
/// Largest magnitude of a point coordinate a query accepts, in metres: ten times
/// the largest valid `arena_half_extent`.
pub(crate) const MAX_COORD: f64 = 100_000.0;
/// Ray length of `world/raycast` when `max_distance` is omitted.
const DEFAULT_RANGE: f64 = 20.0;
/// A ray that stops within this distance of its target has reached it.
const SIGHT_TOLERANCE: f32 = 1e-3;
/// Fields `world/query` can project.
pub(crate) const QUERY_FIELDS: [&str; 9] = [
    "id", "role", "position", "rotation", "linvel", "semantic", "flags", "body", "distance",
];
/// What `world/query` returns per entity when `fields` is omitted.
const DEFAULT_FIELDS: [&str; 7] = [
    "id", "role", "position", "rotation", "linvel", "semantic", "flags",
];

/// A read-only `world/...` method: the env, its handle and the raw arguments.
pub(crate) type WorldMethod = fn(&AnyEnv, u64, &Map<String, Value>) -> Result<Value, RpcError>;

// ---- float_format ------------------------------------------------------------

/// How floating point numbers are written in a result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FloatFormat {
    /// Every `f32` is widened to `f64` and printed with its full digits
    /// (`0.30000001192092896`). The default and the historical output.
    F64,
    /// An `f32` prints as its shortest decimal that reads back to the same
    /// `f32` (`0.3`), whether the client parses the number as an `f32` or as an
    /// `f64` that it narrows. Lossless for `f32` clients, about a third smaller.
    F32,
}

pub(crate) fn float_format(map: &Map<String, Value>) -> Result<FloatFormat, RpcError> {
    match map.get("float_format") {
        None => Ok(FloatFormat::F64),
        Some(Value::String(text)) if text == "f64" => Ok(FloatFormat::F64),
        Some(Value::String(text)) if text == "f32" => Ok(FloatFormat::F32),
        Some(other) => Err(
            RpcError::invalid_params("`float_format` must be \"f64\" or \"f32\"")
                .with_data(json!({"expected": ["f64", "f32"], "got": other})),
        ),
    }
}

impl FloatFormat {
    /// Rewrites every number of `value` that is exactly an `f32` so that it
    /// prints with the fewest digits that identify it. Integers, booleans,
    /// strings and numbers that are not `f32` values are left alone.
    pub(crate) fn apply(self, mut value: Value) -> Value {
        if self == Self::F32 {
            shorten(&mut value);
        }
        value
    }
}

fn shorten(value: &mut Value) {
    match value {
        Value::Number(number) if number.is_f64() => {
            let Some(wide) = number.as_f64() else { return };
            let narrow = wide as f32;
            if !narrow.is_finite() || f64::from(narrow) != wide {
                return;
            }
            // A client that reads the number as an `f64` and then narrows it
            // rounds twice, which can land one step away from the `f32` the
            // digits identify. The shorter number is only used when that reader
            // gets the same bits; otherwise the exact `f64` stays.
            let shortest = narrow
                .to_string()
                .parse::<f64>()
                .ok()
                .filter(|shortest| (*shortest as f32).to_bits() == narrow.to_bits());
            if let Some(replacement) = shortest.and_then(Number::from_f64) {
                *number = replacement;
            }
        }
        Value::Array(items) => items.iter_mut().for_each(shorten),
        Value::Object(map) => map.values_mut().for_each(shorten),
        _ => {}
    }
}

// ---- strict argument readers ---------------------------------------------------

/// `None` only when the key is absent: `null` is an error.
fn strict_u64(map: &Map<String, Value>, key: &str) -> Result<Option<u64>, RpcError> {
    match map.get(key) {
        None => Ok(None),
        Some(value) => json_u64(value).map(Some).ok_or_else(|| {
            RpcError::invalid_params(format!("`{key}` must be a non-negative integer"))
                .with_data(json!({"expected": "non-negative integer", "got": value}))
        }),
    }
}

fn strict_number(map: &Map<String, Value>, key: &str) -> Result<Option<f64>, RpcError> {
    match map.get(key) {
        None => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .map(Some)
            .ok_or_else(|| {
                RpcError::invalid_params(format!("`{key}` must be a finite number"))
                    .with_data(json!({"expected": "finite number", "got": value}))
            }),
    }
}

/// A positive number of at most [`MAX_RANGE`].
fn range(map: &Map<String, Value>, key: &str, allow_zero: bool) -> Result<Option<f32>, RpcError> {
    let Some(value) = strict_number(map, key)? else {
        return Ok(None);
    };
    let ok = value <= MAX_RANGE
        && if allow_zero {
            value >= 0.0
        } else {
            value > 0.0
        };
    if !ok {
        let bound = if allow_zero {
            "[0, 10000]"
        } else {
            "(0, 10000]"
        };
        return Err(
            RpcError::invalid_params(format!("`{key}` must be in {bound}"))
                .with_data(json!({"expected": bound, "got": value})),
        );
    }
    Ok(Some(value as f32))
}

fn required<'a>(map: &'a Map<String, Value>, key: &str) -> Result<&'a Value, RpcError> {
    map.get(key)
        .ok_or_else(|| RpcError::invalid_params(format!("`{key}` is required")))
}

/// `[x, y, z]` of finite `f32` numbers, each at most `bound` in magnitude when
/// a bound is given.
fn vec3(value: &Value, key: &str, bound: Option<f64>) -> Result<[f32; 3], RpcError> {
    let bad = || {
        RpcError::invalid_params(format!("`{key}` must be [x, y, z] of finite numbers"))
            .with_data(json!({"expected": "[x, y, z]", "got": value}))
    };
    let items = value
        .as_array()
        .filter(|items| items.len() == 3)
        .ok_or_else(bad)?;
    let mut out = [0.0f32; 3];
    for (slot, item) in out.iter_mut().zip(items) {
        let number = item.as_f64().ok_or_else(bad)?;
        if !(number as f32).is_finite() {
            return Err(bad());
        }
        if bound.is_some_and(|bound| number.abs() > bound) {
            return Err(RpcError::invalid_params(format!(
                "`{key}` must have every coordinate within {MAX_COORD} m of the origin"
            ))
            .with_data(json!({
                "expected": "[x, y, z], each in [-100000, 100000]", "got": value,
            })));
        }
        *slot = number as f32;
    }
    Ok(out)
}

/// A place: `[x, y, z]` with every coordinate in `[-MAX_COORD, MAX_COORD]`.
/// Past that bound `f32` can no longer tell the points of a ray or a sphere
/// from the geometry (spacing above 8 mm, then metres), so the queries would
/// return wrong answers to a schema-valid call instead of refusing it.
pub(crate) fn point(value: &Value, key: &str) -> Result<[f32; 3], RpcError> {
    vec3(value, key, Some(MAX_COORD))
}

/// A direction: `[x, y, z]` of finite `f32` numbers. Only its direction counts,
/// and the physics world refuses one it cannot normalise, so it has no bound.
fn vector(value: &Value, key: &str) -> Result<[f32; 3], RpcError> {
    vec3(value, key, None)
}

fn entity_id(value: &Value, key: &str) -> Result<EntityId, RpcError> {
    json_u64(value).and_then(EntityId::from_raw).ok_or_else(|| {
        RpcError::invalid_params(format!("`{key}` must be an entity id (an integer >= 1)"))
            .with_data(json!({"expected": "integer >= 1", "got": value}))
    })
}

fn optional_entity(map: &Map<String, Value>, key: &str) -> Result<Option<EntityId>, RpcError> {
    map.get(key).map(|value| entity_id(value, key)).transpose()
}

/// A place named either by an entity id or by a point.
pub(crate) enum Spot {
    Entity(EntityId),
    Point([f32; 3]),
}

pub(crate) fn spot(value: &Value, key: &str) -> Result<Spot, RpcError> {
    if value.is_array() {
        point(value, key).map(Spot::Point)
    } else {
        entity_id(value, key).map(Spot::Entity)
    }
}

/// The position of a spot and the entity it names, if any.
pub(crate) fn resolve(
    env: &AnyEnv,
    spot: &Spot,
    key: &str,
) -> Result<([f32; 3], Option<EntityId>), RpcError> {
    match spot {
        Spot::Point(position) => Ok((*position, None)),
        Spot::Entity(entity) => env
            .entity_translation(*entity)
            .map(|position| (position, Some(*entity)))
            .ok_or_else(|| {
                RpcError::invalid_params(format!(
                    "`{key}` names entity {} which does not exist or has no position",
                    entity.raw()
                ))
                .with_data(json!({"entity": entity.raw()}))
            }),
    }
}

pub(crate) fn distance3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn role_label(env: &AnyEnv, entity: EntityId) -> &'static str {
    env.role_of(entity).map_or("unknown", RoleKind::label)
}

/// Every physics error a query can return comes from its own arguments.
fn physics_error(error: impl std::fmt::Display) -> RpcError {
    RpcError::invalid_params(error.to_string())
}

/// The env's physics world; third-party envs have none to query.
fn physics_world(env: &AnyEnv) -> Result<&engine_physics::PhysicsWorld, RpcError> {
    env.physics()
        .ok_or_else(|| RpcError::internal("environment has no physics world"))
}

// ---- world/describe ------------------------------------------------------------

pub(crate) fn describe(
    env: &AnyEnv,
    env_id: u64,
    map: &Map<String, Value>,
) -> Result<Value, RpcError> {
    keys(map, &["env_id", "format", "frame", "agent_index", "k"])?;
    let choice = |key: &str, allowed: [&'static str; 2]| -> Result<&'static str, RpcError> {
        match map.get(key) {
            None => Ok(allowed[0]),
            Some(Value::String(text)) => allowed
                .into_iter()
                .find(|option| *option == text)
                .ok_or_else(|| {
                    RpcError::invalid_params(format!("`{key}` must be one of {allowed:?}"))
                        .with_data(json!({"expected": allowed, "got": text}))
                }),
            Some(other) => Err(RpcError::invalid_params(format!(
                "`{key}` must be one of {allowed:?}"
            ))
            .with_data(json!({"expected": allowed, "got": other}))),
        }
    };
    let format = choice("format", ["json", "text"])?;
    let frame = choice("frame", ["world", "agent"])?;
    let agent_index = strict_u64(map, "agent_index")?.unwrap_or(0);
    let default_k = DescribeOptions::default().k as u64;
    let k = strict_u64(map, "k")?.unwrap_or(default_k);
    if k > MAX_NEAR as u64 {
        return Err(
            RpcError::invalid_params(format!("`k` must be in [0, {MAX_NEAR}]"))
                .with_data(json!({"expected": format!("[0, {MAX_NEAR}]"), "got": k})),
        );
    }
    let agent_index = usize::try_from(agent_index).unwrap_or(usize::MAX);
    if env.agent_entity(agent_index).is_none() {
        return Err(RpcError::invalid_params("environment has no such agent"));
    }
    let options = DescribeOptions {
        frame: Frame::parse(frame).unwrap_or(Frame::World),
        agent_index,
        k: k as usize,
    };
    let description = env.describe(&options)?;
    let mut result = json!({"env_id": env_id, "tick": env.tick(), "format": format});
    if let Some(object) = result.as_object_mut() {
        if format == "text" {
            object.insert("text".to_string(), json!(description.to_text()));
        } else {
            object.insert("description".to_string(), description.to_json());
        }
    }
    Ok(result)
}

// ---- world/raycast ---------------------------------------------------------------

pub(crate) fn raycast(
    env: &AnyEnv,
    env_id: u64,
    map: &Map<String, Value>,
) -> Result<Value, RpcError> {
    keys(
        map,
        &["env_id", "origin", "direction", "max_distance", "exclude"],
    )?;
    let origin = point(required(map, "origin")?, "origin")?;
    let direction = vector(required(map, "direction")?, "direction")?;
    let max_distance = range(map, "max_distance", false)?.unwrap_or(DEFAULT_RANGE as f32);
    let exclude = optional_entity(map, "exclude")?;
    let hit = physics_world(env)?
        .raycast(origin, direction, max_distance, true, exclude)
        .map_err(physics_error)?;
    let mut result = json!({"env_id": env_id, "tick": env.tick(), "hit": hit.is_some()});
    if let (Some(hit), Some(object)) = (hit, result.as_object_mut()) {
        object.insert("entity_id".to_string(), json!(hit.entity.raw()));
        object.insert("role".to_string(), json!(role_label(env, hit.entity)));
        object.insert("semantic".to_string(), json!(semantic_label(hit.semantic)));
        object.insert("distance".to_string(), json!(hit.distance));
        object.insert("point".to_string(), json!(hit.point));
        object.insert("normal".to_string(), json!(hit.normal));
    }
    Ok(result)
}

// ---- world/overlap ---------------------------------------------------------------

pub(crate) fn overlap(
    env: &AnyEnv,
    env_id: u64,
    map: &Map<String, Value>,
) -> Result<Value, RpcError> {
    keys(
        map,
        &[
            "env_id",
            "center",
            "radius",
            "half_height",
            "exclude",
            "limit",
        ],
    )?;
    let center = point(required(map, "center")?, "center")?;
    let radius = range(map, "radius", false)?
        .ok_or_else(|| RpcError::invalid_params("`radius` is required"))?;
    let half_height = range(map, "half_height", true)?;
    let exclude = optional_entity(map, "exclude")?;
    let limit = limit(map, 256)?;
    let mut found = Vec::new();
    match half_height {
        None => physics_world(env)?.overlap_sphere(center, radius, &mut found, exclude),
        Some(half_height) => {
            physics_world(env)?.overlap_capsule_y(center, half_height, radius, &mut found, exclude)
        }
    }
    .map_err(physics_error)?;
    let count = found.len();
    let entities: Vec<Value> = found
        .into_iter()
        .take(limit)
        .map(|entity| json!({"id": entity.raw(), "role": role_label(env, entity)}))
        .collect();
    Ok(json!({"env_id": env_id, "tick": env.tick(), "count": count, "entities": entities}))
}

/// `limit` in `[1, 4096]`, refused (not clamped) outside it.
fn limit(map: &Map<String, Value>, default: usize) -> Result<usize, RpcError> {
    let Some(value) = strict_u64(map, "limit")? else {
        return Ok(default);
    };
    if !(1..=4_096).contains(&value) {
        return Err(RpcError::invalid_params("`limit` must be in [1, 4096]")
            .with_data(json!({"expected": "[1, 4096]", "got": value})));
    }
    Ok(value as usize)
}

// ---- world/nearest ---------------------------------------------------------------

pub(crate) fn nearest(
    env: &AnyEnv,
    env_id: u64,
    map: &Map<String, Value>,
) -> Result<Value, RpcError> {
    keys(map, &["env_id", "from", "component", "k"])?;
    let (origin, origin_entity) = resolve(env, &spot(required(map, "from")?, "from")?, "from")?;
    let role = match map.get("component") {
        None => None,
        Some(Value::String(label)) => Some(
            RoleKind::parse(label)
                .ok_or_else(|| {
                    RpcError::invalid_params(format!("unknown component `{label}`"))
                        .with_data(json!({"expected": role_labels(), "got": label}))
                })?
                .label(),
        ),
        Some(other) => {
            return Err(RpcError::invalid_params("`component` must be a string")
                .with_data(json!({"expected": role_labels(), "got": other})))
        }
    };
    let k = strict_u64(map, "k")?.unwrap_or(1);
    if !(1..=64).contains(&k) {
        return Err(RpcError::invalid_params("`k` must be in [1, 64]")
            .with_data(json!({"expected": "[1, 64]", "got": k})));
    }
    let mut ranked: Vec<(f32, &EntityDesc, [f32; 3])> = Vec::new();
    let descriptions = env.entity_descriptions();
    for desc in &descriptions {
        if Some(desc.entity) == origin_entity || role.is_some_and(|role| desc.role != role) {
            continue;
        }
        if let Some(position) = desc.position {
            ranked.push((distance3(origin, position), desc, position));
        }
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.entity.cmp(&b.1.entity)));
    let entities: Vec<Value> = ranked
        .into_iter()
        .take(k as usize)
        .map(|(distance, desc, position)| {
            json!({
                "id": desc.entity.raw(), "role": desc.role,
                "distance": distance, "position": position,
            })
        })
        .collect();
    Ok(json!({
        "env_id": env_id, "tick": env.tick(),
        "count": entities.len(), "entities": entities,
    }))
}

pub(crate) fn role_labels() -> Vec<&'static str> {
    RoleKind::ALL.iter().map(|role| role.label()).collect()
}

// ---- world/line_of_sight ---------------------------------------------------------

pub(crate) fn line_of_sight(
    env: &AnyEnv,
    env_id: u64,
    map: &Map<String, Value>,
) -> Result<Value, RpcError> {
    keys(map, &["env_id", "from", "to"])?;
    let (start, from_entity) = resolve(env, &spot(required(map, "from")?, "from")?, "from")?;
    let (end, to_entity) = resolve(env, &spot(required(map, "to")?, "to")?, "to")?;
    let delta = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
    let total = distance3(start, end);
    // The reach of `world/raycast`. A longer segment is refused, not answered:
    // at that range one `f32` step of a cast is a millimetre or more, and the two
    // ends can disagree about a surface the line grazes (INVARIANTS I8).
    if total.is_nan() || total > MAX_RANGE as f32 {
        return Err(
            RpcError::invalid_params("`from` and `to` must be at most 10000 m apart")
                .with_data(json!({"expected": "distance in [0, 10000]", "got": total})),
        );
    }
    let mut result = json!({"env_id": env_id, "tick": env.tick(), "distance": total});
    let blocker = sight_blocker(env, start, delta, total, from_entity, to_entity)?;
    if let Some(object) = result.as_object_mut() {
        object.insert("visible".to_string(), json!(blocker.is_none()));
        if let Some((entity, distance)) = blocker {
            object.insert(
                "blocker".to_string(),
                json!({
                    "id": entity.raw(),
                    "role": role_label(env, entity),
                    "distance": distance,
                }),
            );
        }
    }
    Ok(result)
}

/// The first thing standing in the open segment from `start` to `end`, with its
/// distance from `start`. The segment is open at both ends by [`SIGHT_TOLERANCE`]
/// so that the answer does not depend on the direction it is asked in: a point
/// that sits on a surface (the arena goal and the forage drop site lie on the
/// floor, at `y = 0`) is in contact with it, not behind it. The source body is
/// excluded by the cast and the target body never blocks.
fn sight_blocker(
    env: &AnyEnv,
    start: [f32; 3],
    delta: [f32; 3],
    total: f32,
    from_entity: Option<EntityId>,
    to_entity: Option<EntityId>,
) -> Result<Option<(EntityId, f32)>, RpcError> {
    if total <= 2.0 * SIGHT_TOLERANCE {
        return Ok(None);
    }
    let physics = physics_world(env)?;
    let mut hit = physics
        .raycast(start, delta, total, true, from_entity)
        .map_err(physics_error)?;
    let mut offset = 0.0f32;
    if hit.is_some_and(|first| first.distance <= SIGHT_TOLERANCE && Some(first.entity) != to_entity)
    {
        // Contact at the near end: begin the cast just past it, so the segment
        // is open there as it is at the far end.
        let scale = SIGHT_TOLERANCE / total;
        let moved = [
            start[0] + delta[0] * scale,
            start[1] + delta[1] * scale,
            start[2] + delta[2] * scale,
        ];
        offset = SIGHT_TOLERANCE;
        hit = physics
            .raycast(moved, delta, total - offset, true, from_entity)
            .map_err(physics_error)?;
    }
    Ok(hit.and_then(|hit| {
        let distance = hit.distance + offset;
        (Some(hit.entity) != to_entity && distance < total - SIGHT_TOLERANCE)
            .then_some((hit.entity, distance))
    }))
}

// ---- world/query extensions --------------------------------------------------------

/// The `fields` projection of `world/query`: the requested names in the order
/// they were given, `id` first. `None` selects the default set.
pub(crate) fn projection(map: &Map<String, Value>) -> Result<Option<Vec<&'static str>>, RpcError> {
    let Some(value) = map.get("fields") else {
        return Ok(None);
    };
    let expected = || json!({"expected": QUERY_FIELDS, "got": value});
    let items = value
        .as_array()
        .filter(|items| !items.is_empty() && items.len() <= QUERY_FIELDS.len())
        .ok_or_else(|| {
            RpcError::invalid_params("`fields` must be a non-empty array of field names")
                .with_data(expected())
        })?;
    let mut chosen: Vec<&'static str> = Vec::with_capacity(items.len());
    for item in items {
        let name = item
            .as_str()
            .and_then(|text| QUERY_FIELDS.iter().find(|field| **field == text))
            .ok_or_else(|| {
                RpcError::invalid_params("`fields` holds an unknown field name")
                    .with_data(expected())
            })?;
        if chosen.contains(name) {
            return Err(
                RpcError::invalid_params("`fields` must not repeat a name").with_data(expected())
            );
        }
        chosen.push(name);
    }
    Ok(Some(chosen))
}

/// The `semantic` filter of `world/query`: one of the label names.
pub(crate) fn semantic_filter(map: &Map<String, Value>) -> Result<Option<&'static str>, RpcError> {
    let Some(value) = map.get("semantic") else {
        return Ok(None);
    };
    value
        .as_str()
        .and_then(|text| SEMANTIC_LABELS.iter().find(|label| **label == text))
        .map(|label| Some(*label))
        .ok_or_else(|| {
            RpcError::invalid_params("`semantic` must be a semantic label")
                .with_data(json!({"expected": SEMANTIC_LABELS, "got": value}))
        })
}

/// One `world/query` entity, restricted to `fields` (the default set when
/// `None`). `distance` is the Euclidean distance to the `sort_by_distance_from`
/// point, when there is one.
pub(crate) fn query_entry(
    desc: &EntityDesc,
    fields: Option<&[&'static str]>,
    distance: Option<f32>,
) -> Value {
    let default = DEFAULT_FIELDS.as_slice();
    let names = fields.unwrap_or(default);
    let mut entry = Map::new();
    entry.insert("id".to_string(), json!(desc.entity.raw()));
    for name in names {
        let value = match *name {
            "role" => json!(desc.role),
            "position" => json!(desc.position),
            "rotation" => json!(desc.rotation),
            "linvel" => json!(desc.linvel),
            "semantic" => json!(desc.semantic),
            "body" => json!(desc.body),
            "flags" => {
                let mut flags = Map::new();
                for (key, value) in &desc.flags {
                    let _ = flags.insert((*key).to_string(), json!(value));
                }
                Value::Object(flags)
            }
            "distance" => json!(distance),
            _ => continue,
        };
        entry.insert((*name).to_string(), value);
    }
    if fields.is_none() {
        if let Some(distance) = distance {
            entry.insert("distance".to_string(), json!(distance));
        }
    }
    Value::Object(entry)
}

/// Orders descriptions by Euclidean distance to `origin` (ties by entity id);
/// entities with no position come last in id order. Returns each distance.
pub(crate) fn sort_by_distance(
    descriptions: Vec<EntityDesc>,
    origin: [f32; 3],
) -> Vec<(EntityDesc, Option<f32>)> {
    let mut ranked: Vec<(EntityDesc, Option<f32>)> = descriptions
        .into_iter()
        .map(|desc| {
            let distance = desc.position.map(|position| distance3(origin, position));
            (desc, distance)
        })
        .collect();
    ranked.sort_by(|a, b| match (a.1, b.1) {
        (Some(x), Some(y)) => x.total_cmp(&y).then(a.0.entity.cmp(&b.0.entity)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.0.entity.cmp(&b.0.entity),
    });
    ranked
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// The text `float_format: "f32"` puts on the wire for one `f32`.
    fn emitted(value: f32) -> String {
        let mut number = json!(f64::from(value));
        shorten(&mut number);
        number.to_string()
    }

    /// Both ways a client reads a number back: parsed as an `f64` that is then
    /// narrowed, and parsed directly as an `f32`.
    fn assert_reads_back(value: f32) {
        let text = emitted(value);
        let through_f64 = text.parse::<f64>().unwrap() as f32;
        let direct = text.parse::<f32>().unwrap();
        assert_eq!(
            through_f64.to_bits(),
            value.to_bits(),
            "{text} read as f64 then narrowed ({:#010x})",
            value.to_bits()
        );
        assert_eq!(
            direct.to_bits(),
            value.to_bits(),
            "{text} read as f32 ({:#010x})",
            value.to_bits()
        );
    }

    #[test]
    fn shortened_numbers_survive_a_client_that_narrows_an_f64() {
        // The one magnitude (of all 2,139,095,039 positive finite f32) whose
        // shortest decimal, 7.038531e-26, is read as an f64 and narrowed to the
        // neighbouring f32: the double rounding the reader performs.
        let bad = f32::from_bits(0x15ae_43fd);
        assert_eq!(
            bad.to_string().parse::<f64>().unwrap() as f32,
            f32::from_bits(0x15ae_43fe)
        );
        for value in [bad, -bad] {
            assert_reads_back(value);
            assert_eq!(
                emitted(value),
                json!(f64::from(value)).to_string(),
                "a value the short form cannot carry keeps its exact digits"
            );
        }
        // Everything else still gets the short form.
        assert_eq!(emitted(0.3), "0.3");
        assert_eq!(emitted(-0.3), "-0.3");
        assert_eq!(emitted(1.0 / 3.0), "0.33333334");
        assert_eq!(emitted(7.0e-26), "7e-26");
    }

    #[test]
    fn shortened_numbers_read_back_for_every_kind_of_client() {
        // Every 4,099th bit pattern of the positive and negative finite range
        // (about a million values, subnormals and both ends included), and the
        // neighbourhood of the known double-rounding value.
        let mut checked = 0u32;
        let mut bits = 0u32;
        while bits < 0x7f80_0000 {
            for pattern in [bits, bits | 0x8000_0000] {
                let value = f32::from_bits(pattern);
                assert_reads_back(value);
                assert!(
                    emitted(value).len() <= json!(f64::from(value)).to_string().len(),
                    "the short form is never longer ({pattern:#010x})"
                );
                checked += 1;
            }
            bits += 4_099;
        }
        for pattern in 0x15ae_43c0u32..0x15ae_4400 {
            assert_reads_back(f32::from_bits(pattern));
            assert_reads_back(-f32::from_bits(pattern));
            checked += 2;
        }
        for value in [
            f32::MAX,
            f32::MIN_POSITIVE,
            f32::EPSILON,
            1.0,
            0.1,
            16_777_216.0,
        ] {
            assert_reads_back(value);
            assert_reads_back(-value);
        }
        assert!(checked > 1_000_000, "{checked}");
    }

    #[test]
    fn shorten_leaves_what_is_not_an_f32_alone() {
        let mut value = json!({
            "integer": 7, "text": "0.30000001192092896", "flag": true, "nothing": null,
            "wide": 0.1, "short": [f64::from(0.3f32), 2.5],
        });
        shorten(&mut value);
        assert_eq!(value["integer"], 7);
        assert_eq!(value["text"], "0.30000001192092896");
        assert_eq!(value["flag"], true);
        assert!(value["nothing"].is_null());
        assert_eq!(value["wide"], 0.1, "an f64 that is not an f32 is kept");
        assert_eq!(value["short"][0].to_string(), "0.3");
        assert_eq!(value["short"][1], 2.5);
    }
}
