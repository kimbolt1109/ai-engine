//! MCP tool catalogue: hand-written JSON Schema 2020-12 `inputSchema` and
//! `outputSchema` for every tool, behavior annotations and protocol-version
//! negotiation.
//!
//! The schemas are plain `serde_json::Value`s, so there is no schema-generation
//! dependency. They are the contract MCP clients see. `tools/call` enforces the
//! top-level key set of every closed input schema, the method parsers enforce
//! types, bounds and the cross-field rules a schema cannot state at the root,
//! and `scripts/check_mcp_conformance.py` validates the schemas themselves and
//! every structured result against `outputSchema`. Schema validity is
//! necessary, not sufficient: INVARIANTS.md I11 lists what only the parsers see.
//!
//! No `inputSchema` has a root `oneOf`, `anyOf` or `allOf`: Anthropic's API
//! rejects such a tool definition with a 400 that fails the whole request.
//!
//! Size matters: `tools/list` is sent whole, so the schemas are written to fit
//! a 24 KiB budget (`tools_list_stays_within_budget`). Schemas carry no
//! `$schema` keyword because MCP defaults to 2020-12 without one.

use std::sync::OnceLock;

use engine_envs::SEMANTIC_LABELS;
use serde_json::{json, Value};

use crate::world::role_labels;

/// Newest revision, served statelessly from per-request `_meta`.
pub(crate) const MODERN_VERSION: &str = "2026-07-28";
/// Revisions negotiated through the `initialize` handshake, oldest first.
pub(crate) const HANDSHAKE_VERSIONS: [&str; 2] = ["2025-06-18", "2025-11-25"];
/// Handshake fallback when the client asks for a version the server lacks.
pub(crate) const LATEST_HANDSHAKE_VERSION: &str = "2025-11-25";
/// Every revision the server speaks, newest first.
pub(crate) const SUPPORTED_VERSIONS: [&str; 3] = ["2026-07-28", "2025-11-25", "2025-06-18"];

/// Picks the handshake version: the client's own when supported, otherwise the
/// latest handshake revision.
pub(crate) fn negotiate(requested: Option<&str>) -> &'static str {
    HANDSHAKE_VERSIONS
        .iter()
        .copied()
        .find(|version| Some(*version) == requested)
        .unwrap_or(LATEST_HANDSHAKE_VERSION)
}

/// How a tool touches server state, for MCP annotations.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    ReadOnly,
    Mutating,
}

/// One MCP tool: its name, the JSON-RPC method it calls and its definition.
pub(crate) struct Tool {
    pub(crate) name: &'static str,
    pub(crate) method: &'static str,
    pub(crate) definition: Value,
}

impl Tool {
    /// Top-level argument names when the input schema forbids all others.
    pub(crate) fn closed_keys(&self) -> Option<Vec<&str>> {
        let schema = self.definition.get("inputSchema")?;
        if schema.get("additionalProperties") != Some(&Value::Bool(false)) {
            return None;
        }
        Some(
            schema
                .get("properties")
                .and_then(Value::as_object)
                .map(|properties| properties.keys().map(String::as_str).collect())
                .unwrap_or_default(),
        )
    }

    fn is_listed(&self) -> bool {
        self.name != "sensor_capture" || engine_vision::VISION_CPU_ENABLED
    }
}

/// All tools, in listing order. `sensor_capture` is always present; the
/// listing hides it when the build has no `vision-cpu` feature.
pub(crate) fn catalogue() -> &'static [Tool] {
    static CATALOGUE: OnceLock<Vec<Tool>> = OnceLock::new();
    CATALOGUE.get_or_init(build)
}

pub(crate) fn find(name: &str) -> Option<&'static Tool> {
    catalogue().iter().find(|tool| tool.name == name)
}

/// Definitions advertised by `tools/list` for this build.
pub(crate) fn listed() -> Vec<Value> {
    catalogue()
        .iter()
        .filter(|tool| tool.is_listed())
        .map(|tool| tool.definition.clone())
        .collect()
}

pub(crate) fn listed_count() -> usize {
    catalogue().iter().filter(|tool| tool.is_listed()).count()
}

/// Wraps a tool outcome in a `CallToolResult`: structured content plus its
/// serialized text for clients that read only text, or an `isError` result
/// whose text is the JSON error object (`code`, `message`, `data`).
pub(crate) fn call_result(outcome: Result<Value, crate::server::RpcError>) -> Value {
    match outcome {
        Ok(value) => json!({
            "content": [{"type": "text", "text": value.to_string()}],
            "structuredContent": value,
            "isError": false,
        }),
        Err(error) => json!({
            "content": [{"type": "text", "text": error.to_value().to_string()}],
            "isError": true,
        }),
    }
}

fn tool(
    name: &'static str,
    method: &'static str,
    title: &str,
    access: Access,
    description: &str,
    input: Value,
    output: Value,
) -> Tool {
    let mut definition = json!({
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": input,
        "outputSchema": output,
    });
    if access == Access::ReadOnly {
        if let Some(map) = definition.as_object_mut() {
            map.insert("annotations".to_string(), json!({"readOnlyHint": true}));
        }
    }
    Tool {
        name,
        method,
        definition,
    }
}

// ---- schema building blocks -------------------------------------------------

fn with(mut schema: Value, key: &str, value: Value) -> Value {
    if let Some(map) = schema.as_object_mut() {
        map.insert(key.to_string(), value);
    }
    schema
}

fn described(schema: Value, text: &str) -> Value {
    with(schema, "description", json!(text))
}

/// An input object that rejects unknown keys.
fn closed(properties: Value, required: &[&str]) -> Value {
    let schema = json!({"type": "object", "additionalProperties": false, "properties": properties});
    if required.is_empty() {
        schema
    } else {
        with(schema, "required", json!(required))
    }
}

/// A result object where only `required` of the listed properties always
/// appear (a miss has no hit fields).
fn partial(required: &[&str], properties: Value) -> Value {
    json!({"type": "object", "required": required, "properties": properties})
}

/// `[x, y, z]` in metres.
fn vec3() -> Value {
    json!({"type": "array", "minItems": 3, "maxItems": 3, "items": num()})
}

/// An entity id or a point: the shape of an `until` distance target.
fn spot() -> Value {
    json!({
        "type": ["integer", "array"], "minimum": 1,
        "minItems": 3, "maxItems": 3, "items": num(),
    })
}

/// A result object whose listed properties are all required. Results may
/// carry further fields; the schema names the ones clients can rely on.
fn core(properties: Value) -> Value {
    let required: Vec<&String> = properties
        .as_object()
        .map(|map| map.keys().collect())
        .unwrap_or_default();
    json!({"type": "object", "required": required, "properties": properties})
}

fn handle(text: &str) -> Value {
    described(uint(), text)
}

fn env_id() -> Value {
    handle("Env handle.")
}

fn snapshot_id() -> Value {
    handle("Snapshot handle.")
}

/// A non-negative integer: input handles, seeds, indices.
fn uint() -> Value {
    json!({"type": "integer", "minimum": 0})
}

fn int() -> Value {
    json!({"type": "integer"})
}

fn num() -> Value {
    json!({"type": "number"})
}

fn flag() -> Value {
    json!({"type": "boolean"})
}

fn text() -> Value {
    json!({"type": "string"})
}

fn array() -> Value {
    json!({"type": "array"})
}

fn object() -> Value {
    json!({"type": "object"})
}

fn list_of(items: Value) -> Value {
    json!({"type": "array", "items": items})
}

fn observation() -> Value {
    list_of(num())
}

/// Opt-in compact floats for results that carry `f32` values.
fn float_format() -> Value {
    json!({"enum": ["f64", "f32"]})
}

fn float_format_described() -> Value {
    described(float_format(), "f32: shortest exact f32 digits, smaller.")
}

// ---- stepping grammar -------------------------------------------------------

const ACTION_TEXT: &str =
    "Length action_spec.dim. physics_arena_3d: [forward, strafe, yaw_torque], \
each clamped to [-1, 1], scaled by 12 N, 10 N, 3 N*m, applied for one tick only. \
multi_agent_forage: that triple per agent, scaled by 10 N, 8 N, 3 N*m.";

fn schedule_schema() -> Value {
    json!({
        "type": "array", "minItems": 1, "maxItems": 4096,
        "items": closed(
            json!({"action": list_of(num()), "ticks": {"type": "integer", "minimum": 1}}),
            &["action", "ticks"],
        ),
    })
}

/// One `until` condition: exactly one of four closed shapes. Each shape needs a
/// key the others forbid, so `oneOf` holds for every valid condition; this
/// mirrors `search::parse_until`, which rejects any other key combination. The
/// shapes omit `type: object` (the condition carries it once) and the three
/// single-key shapes say `maxProperties: 1` with the key required, which is a
/// closed object 11 bytes shorter than `additionalProperties: false`.
fn until_condition() -> Value {
    let entity = || json!({"type": "integer", "minimum": 1});
    let events = [
        "goal_reached",
        "collision",
        "contact_stopped",
        "sensor_enter",
        "sensor_exit",
        "resource_collected",
        "resource_deposited",
        "episode_ended",
    ];
    let only = |key: &str, schema: Value| json!({"maxProperties": 1, "properties": {key: schema}, "required": [key]});
    json!({
        "type": "object",
        "oneOf": [
            {
                "additionalProperties": false, "required": ["event"],
                "properties": {"event": {"enum": events}, "entity": entity()},
            },
            only("distance", closed(
                json!({
                    "a": entity(),
                    "b": {"type": ["integer", "array"], "minimum": 1, "minItems": 3, "maxItems": 3, "items": num()},
                    "lte": {"type": "number", "minimum": 0},
                }),
                &["a", "b", "lte"],
            )),
            only("reward_sum", with(
                closed(json!({"gte": num(), "lte": num()}), &[]),
                "minProperties",
                json!(1),
            )),
            only("tick", uint()),
        ],
    })
}

fn until_schema() -> Value {
    described(
        closed(
            json!({"any_of": {
                "type": "array", "minItems": 1, "maxItems": 64,
                "items": until_condition(),
            }}),
            &["any_of"],
        ),
        "Stop at the first tick where any condition holds.",
    )
}

fn until_reference() -> Value {
    described(
        json!({
            "type": "object", "required": ["any_of"],
            "properties": {"any_of": {"type": "array", "minItems": 1, "maxItems": 64}},
        }),
        "Same grammar as env_step until.",
    )
}

// The cross-field rules of the three tools below (`env_step`: action xor
// schedule, schedule excludes ticks; `search_rollout`: env_id xor snapshot_id)
// are stated in their descriptions and enforced by the parsers only. A root-level
// `oneOf`/`anyOf`/`allOf` would express them, but Anthropic's API rejects such an
// `input_schema` with a 400 that fails the whole request, so no tool uses one
// (`every_tool_has_typed_schemas`, `check_mcp_conformance.py`).

fn step_input() -> Value {
    closed(
        json!({
            "env_id": uint(),
            "action": described(list_of(num()), ACTION_TEXT),
            "ticks": json!({"type": "integer", "minimum": 1, "maximum": 100000, "default": 1}),
            "schedule": described(schedule_schema(), "Exclusive with action and ticks."),
            "until": until_schema(),
            "float_format": float_format_described(),
        }),
        &["env_id"],
    )
}

fn batch_input() -> Value {
    closed(
        json!({"batch": described(
            json!({
                "type": "array", "maxItems": 1024,
                "items": {
                    "type": "object",
                    "required": ["env_id"],
                    "oneOf": [
                        {"required": ["action"]},
                        {"required": ["schedule"], "not": {"required": ["ticks"]}},
                    ],
                    "properties": {
                        "env_id": uint(),
                        "action": list_of(num()),
                        "ticks": {"type": "integer", "minimum": 1},
                        "schedule": {"type": "array", "minItems": 1},
                        "until": object(),
                    },
                },
            }),
            "Distinct env_ids, each with env_step arguments; total ticks capped at 100000.",
        ), "float_format": float_format()}),
        &["batch"],
    )
}

fn rollout_input() -> Value {
    let branch = with(
        closed(
            json!({
                "schedule": schedule_schema(),
                "actions": described(
                    json!({"type": "array", "minItems": 1, "items": list_of(num())}),
                    "One action vector per tick.",
                ),
                "until": until_reference(),
            }),
            &[],
        ),
        "oneOf",
        json!([{"required": ["schedule"]}, {"required": ["actions"]}]),
    );
    closed(
        json!({
            "env_id": handle("Root: a live env, left unchanged. Give exactly one root."),
            "snapshot_id": handle("Root: a stored snapshot."),
            "branches": described(
                json!({"type": "array", "minItems": 1, "maxItems": 4096, "items": branch}),
                "Action sequences run from the root; results keep this order for any thread count.",
            ),
            "gamma": described(
                json!({"type": "number", "minimum": 0, "maximum": 1, "default": 1}),
                "Per-tick discount.",
            ),
            "return": described(
                json!({
                    "type": "array", "maxItems": 10, "uniqueItems": true,
                    "items": {"enum": [
                        "reward_sum", "discounted_return", "steps", "tick", "terminated",
                        "truncated", "stop_reason", "final_hash", "events", "final_obs"
                    ]},
                }),
                "Result fields; default all but events and final_obs.",
            ),
            "keep": described(
                json!({"type": "array", "uniqueItems": true, "items": uint()}),
                "Branch indices to store as snapshots (see kept).",
            ),
        }),
        &["branches"],
    )
}

// ---- configuration ----------------------------------------------------------

fn length() -> Value {
    json!({"$ref": "#/$defs/len"})
}

fn count(min: u64, max: u64, default: u64) -> Value {
    json!({"type": "integer", "minimum": min, "maximum": max, "default": default})
}

fn arena_config() -> Value {
    closed(
        json!({
            "arena_half_extent": {"type": "number", "minimum": 4, "maximum": 10000},
            "wall_height": length(),
            "wall_thickness": length(),
            "num_static_obstacles": count(0, 4000, 8),
            "num_dynamic_obstacles": count(0, 64, 4),
            "max_episode_ticks": {"type": "integer", "minimum": 1, "default": 900},
            "lidar_rays": {"type": "integer", "minimum": 4, "maximum": 128, "multipleOf": 2, "default": 16},
            "lidar_max_distance": length(),
            "agent_radius": length(),
            "agent_half_height": length(),
            "goal_radius": length(),
        }),
        &[],
    )
}

fn forage_config() -> Value {
    closed(
        json!({
            "num_agents": count(2, 8, 4),
            "num_resources": count(2, 64, 8),
            "arena_half_extent": {"type": "number", "minimum": 5, "maximum": 10000},
            "max_episode_ticks": {"type": "integer", "minimum": 1, "default": 1200},
            "target_deposits": count(1, 4_294_967_295, 6),
            "agent_radius": length(),
            "agent_half_height": length(),
            "resource_radius": length(),
            "pickup_margin": {"type": "number", "minimum": 0, "maximum": 10000},
            "dropoff_radius": length(),
        }),
        &[],
    )
}

/// The per-env settings live inside `config`, not at the root, so the schema has
/// no root combinator. `anyOf`, not `oneOf`: `{}` and configs that use only the
/// keys both families share match both closed schemas. Which keys belong to
/// which `env_type` is a parser rule stated in the description.
fn create_input() -> Value {
    with(
        closed(
            json!({
                "env_type": described(
                    json!({"enum": ["physics_arena_3d", "multi_agent_forage"]}),
                    "Environment family.",
                ),
                "seed": described(uint(), "First-episode seed; default 1."),
                "config": described(
                    json!({"anyOf": [{"$ref": "#/$defs/arena"}, {"$ref": "#/$defs/forage"}]}),
                    "Metres; omitted keys use defaults. First schema: physics_arena_3d, second: multi_agent_forage; the other's keys are rejected.",
                ),
                "scene": object(),
            }),
            &[],
        ),
        "$defs",
        json!({
            "len": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000},
            "arena": arena_config(),
            "forage": forage_config(),
        }),
    )
}

// ---- other tools ------------------------------------------------------------

fn query_input() -> Value {
    let fields = [
        "id", "role", "position", "rotation", "linvel", "semantic", "flags", "body", "distance",
    ];
    let components = role_labels();
    with(
        closed(
            json!({
                "env_id": env_id(),
                "entity_id": uint(),
                "component": json!({"enum": components}),
                "semantic": described(
                    json!({"enum": SEMANTIC_LABELS}),
                    "Keep entities whose physics body has this semantic label (none: no body).",
                ),
                "center": json!({"type": "array", "minItems": 3, "maxItems": 3, "items": num()}),
                "radius": {"type": "number", "minimum": 0},
                "sort_by_distance_from": described(
                    spot(),
                    "Order by distance to an entity or point; ties by id.",
                ),
                "limit": {"type": "integer", "minimum": 1, "maximum": 4096, "default": 256},
                "fields": described(
                    json!({
                        "type": "array", "minItems": 1, "maxItems": 9, "uniqueItems": true,
                        "items": {"enum": fields},
                    }),
                    "Keys to return; id always.",
                ),
                "float_format": float_format_described(),
            }),
            &["env_id"],
        ),
        "dependentRequired",
        json!({"center": ["radius"]}),
    )
}

fn capture_input() -> Value {
    closed(
        json!({
            "env_id": uint(),
            "agent_index": uint(),
            "width": {"type": "integer", "minimum": 1, "maximum": 256},
            "height": {"type": "integer", "minimum": 1, "maximum": 256},
            "fov_degrees": num(),
            "max_distance": num(),
            "pitch": described(num(), "Radians; positive looks down."),
        }),
        &["env_id"],
    )
}

fn build() -> Vec<Tool> {
    use Access::{Mutating, ReadOnly};
    let no_args = || json!({"type": "object", "additionalProperties": false});
    let env_only = || closed(json!({"env_id": env_id()}), &["env_id"]);
    vec![
        tool(
            "engine_info",
            "engine/info",
            "Engine info",
            ReadOnly,
            "Engine version, env types and specs, MCP versions. Call first.",
            no_args(),
            core(json!({
                "name": text(), "version": text(),
                "mcp": core(json!({"supported_versions": list_of(text())})),
            })),
        ),
        tool(
            "env_create",
            "env/create",
            "Create env",
            Mutating,
            "Creates/resets a deterministic env (same seed+config replay identically); env_id valid until env_close, max 1024 envs. Give env_type+config, or scene instead.",
            create_input(),
            core(json!({
                "env_id": int(), "env_type": text(), "tick": int(),
                "observation": observation(), "world_hash": text(),
                "observation_spec": object(),
                "action_spec": core(json!({"dim": int()})),
            })),
        ),
        tool(
            "env_close",
            "env/close",
            "Close env",
            Mutating,
            "Frees an env and its snapshots.",
            env_only(),
            core(json!({"closed": flag(), "env_count": int()})),
        ),
        tool(
            "env_list",
            "env/list",
            "List envs",
            ReadOnly,
            "Lists live envs by env_id.",
            no_args(),
            core(json!({"count": int(), "envs": array()})),
        ),
        tool(
            "env_reset",
            "env/reset",
            "Reset env",
            Mutating,
            "Starts a new episode (derived seed when omitted).",
            closed(
                json!({
                    "env_id": uint(), "seed": described(uint(), "Explicit seed."),
                    "float_format": float_format(),
                }),
                &["env_id"],
            ),
            core(json!({
                "env_id": int(), "tick": int(), "terminated": flag(), "truncated": flag(),
                "observation": observation(), "world_hash": text(),
            })),
        ),
        tool(
            "env_step",
            "env/step",
            "Step env",
            Mutating,
            "Steps one env: give action (repeated for ticks) or schedule, never both; stops early at episode end or when until holds.",
            step_input(),
            core(json!({
                "env_id": int(), "tick": int(), "ticks_executed": int(),
                "observation": observation(), "reward": num(),
                "terminated": flag(), "truncated": flag(),
                "stop_reason": {"enum": [
                    "until_event", "until_distance", "until_reward_sum", "until_tick",
                    "terminated", "truncated", "ticks_exhausted"
                ]},
                "world_hash": text(), "events": {"type": "array"},
            })),
        ),
        tool(
            "env_step_batch",
            "env/step_batch",
            "Step envs",
            Mutating,
            "Steps distinct envs in parallel (validated first, order kept).",
            batch_input(),
            core(json!({"results": array()})),
        ),
        tool(
            "search_rollout",
            "search/rollout",
            "Branch search",
            Mutating,
            "Runs action sequences from one root in parallel; root unchanged, no env created. keep stores snapshots.",
            rollout_input(),
            core(json!({"results": array(), "kept": array()})),
        ),
        tool(
            "world_query",
            "world/query",
            "Query world",
            ReadOnly,
            "Entities by role/pose/flags; filter id/role/semantic/sphere, sort by distance, project fields.",
            query_input(),
            core(json!({"tick": int(), "count": int(), "entities": array()})),
        ),
        tool(
            "world_describe",
            "world/describe",
            "Describe world",
            ReadOnly,
            "Planner summary: pose, goal/drop site, k nearest, ahead.",
            closed(
                json!({
                    "env_id": env_id(),
                    "format": described(
                        json!({"enum": ["json", "text"]}),
                        "Bearings: json rad, text deg.",
                    ),
                    "frame": described(
                        json!({"enum": ["world", "agent"]}),
                        "agent: offsets [right, up, forward], bearing + is right.",
                    ),
                    "agent_index": uint(),
                    "k": {"type": "integer", "minimum": 0, "maximum": 16},
                }),
                &["env_id"],
            ),
            partial(
                &["tick", "format"],
                json!({"tick": int(), "format": text(), "text": text(), "description": object()}),
            ),
        ),
        tool(
            "world_raycast",
            "world/raycast",
            "Raycast",
            ReadOnly,
            "First solid hit along a ray in metres; exclude skips one entity (the observer). A miss is hit false.",
            closed(
                json!({
                    "env_id": env_id(),
                    "origin": described(vec3(), "Ray start."),
                    "direction": described(vec3(), "Non-zero; normalised."),
                    "max_distance": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000},
                    "exclude": {"type": "integer", "minimum": 1},
                }),
                &["env_id", "origin", "direction"],
            ),
            partial(
                &["hit"],
                json!({"hit": flag(), "entity_id": int(), "role": text(), "distance": num()}),
            ),
        ),
        tool(
            "world_overlap",
            "world/overlap",
            "Overlap query",
            ReadOnly,
            "Entities overlapping a sphere, or an upright capsule with half_height. Floor and walls count.",
            closed(
                json!({
                    "env_id": env_id(),
                    "center": described(vec3(), "Shape centre."),
                    "radius": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000},
                    "half_height": {"type": "number", "minimum": 0, "maximum": 10000},
                    "exclude": {"type": "integer", "minimum": 1},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 4096},
                }),
                &["env_id", "center", "radius"],
            ),
            core(json!({"count": int(), "entities": array()})),
        ),
        tool(
            "world_nearest",
            "world/nearest",
            "Nearest entities",
            ReadOnly,
            "k nearest entities to a point/entity, never itself, optional role.",
            closed(
                json!({
                    "env_id": env_id(),
                    "from": described(spot(), "Entity id or [x, y, z]."),
                    "component": {"enum": role_labels()},
                    "k": {"type": "integer", "minimum": 1, "maximum": 64},
                }),
                &["env_id", "from"],
            ),
            core(json!({"count": int(), "entities": array()})),
        ),
        tool(
            "world_line_of_sight",
            "world/line_of_sight",
            "Line of sight",
            ReadOnly,
            "Whether a line between entities/points is clear, else first blocker.",
            closed(
                json!({
                    "env_id": env_id(),
                    "from": described(spot(), "Entity id or [x, y, z]."),
                    "to": described(spot(), "Entity id or [x, y, z]."),
                }),
                &["env_id", "from", "to"],
            ),
            partial(
                &["visible", "distance"],
                json!({"visible": flag(), "distance": num(), "blocker": object()}),
            ),
        ),
        tool(
            "world_hash",
            "world/hash",
            "World hash",
            ReadOnly,
            "Complete-state hash; equal hashes mean identical futures.",
            env_only(),
            core(json!({
                "tick": int(),
                "world_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            })),
        ),
        tool(
            "snapshot_create",
            "snapshot/create",
            "Create snapshot",
            Mutating,
            "Stores full env state; valid until snapshot_delete, FIFO past 64/env, or env_close.",
            env_only(),
            core(json!({"snapshot_id": int(), "tick": int(), "world_hash": text()})),
        ),
        tool(
            "snapshot_restore",
            "snapshot/restore",
            "Restore snapshot",
            Mutating,
            "Rewinds the snapshot's env to stored state; snapshot stays valid.",
            closed(
                json!({"snapshot_id": snapshot_id(), "env_id": handle("Optional; must own the snapshot.")}),
                &["snapshot_id"],
            ),
            core(json!({"tick": int(), "observation": observation(), "world_hash": text()})),
        ),
        tool(
            "snapshot_fork",
            "snapshot/fork",
            "Fork snapshot",
            Mutating,
            "Creates a new independent env from a snapshot; new_env_id stays valid until env_close.",
            closed(json!({"snapshot_id": snapshot_id()}), &["snapshot_id"]),
            core(json!({
                "new_env_id": int(), "tick": int(), "observation": observation(), "world_hash": text(),
            })),
        ),
        tool(
            "snapshot_list",
            "snapshot/list",
            "List snapshots",
            ReadOnly,
            "Lists snapshots by id, optionally for one env.",
            closed(json!({"env_id": env_id()}), &[]),
            core(json!({"count": int(), "snapshots": array()})),
        ),
        tool(
            "snapshot_delete",
            "snapshot/delete",
            "Delete snapshot",
            Mutating,
            "Deletes a snapshot; its id becomes invalid.",
            closed(json!({"snapshot_id": snapshot_id()}), &["snapshot_id"]),
            core(json!({"deleted": flag()})),
        ),
        tool(
            "snapshot_diff",
            "snapshot/diff",
            "Diff snapshots",
            ReadOnly,
            "Entity diff of two snapshots: moved/spawned/despawned/velocity-changed.",
            closed(
                json!({"snapshot_a": handle("Earlier snapshot."), "snapshot_b": handle("Later snapshot.")}),
                &["snapshot_a", "snapshot_b"],
            ),
            core(json!({
                "tick_a": int(), "tick_b": int(), "hash_equal": flag(),
                "moved": array(), "spawned": array(),
                "despawned": array(), "velocity_changed": array(),
            })),
        ),
        tool(
            "sensor_capture",
            "sensor/capture",
            "Capture frame",
            ReadOnly,
            "CPU depth+semantic frame from an agent, excluding it.",
            capture_input(),
            core(json!({
                "width": int(), "height": int(),
                "depth_base64": described(text(), "width*height f32le."),
                "semantic_base64": described(text(), "width*height u16le."),
            })),
        ),
        tool(
            "events_poll",
            "events/poll",
            "Poll events",
            ReadOnly,
            "Events with seq > after_seq (default 0), oldest first, max 4096 (default 1024). Ring holds last 65536.",
            closed(
                json!({
                    "env_id": env_id(),
                    "after_seq": uint(),
                    "max": {"type": "integer", "minimum": 1, "maximum": 4096, "default": 1024},
                }),
                &["env_id"],
            ),
            partial(
                &["env_id", "events", "dropped_before_seq"],
                json!({
                    "env_id": int(), "events": array(),
                    "dropped_before_seq": int(), "last_seq": int(),
                }),
            ),
        ),
        tool(
            "trace_start",
            "trace/start",
            "Start trace",
            Mutating,
            "Record reset/step calls; hash checkpoint every checkpoint_every ticks (default 100, 0 off). Start at tick 0 to verify.",
            closed(
                json!({
                    "env_id": env_id(),
                    "checkpoint_every": {"type": "integer", "minimum": 0, "maximum": 1000000, "default": 100},
                }),
                &["env_id"],
            ),
            core(json!({
                "env_id": int(), "tick": int(), "world_hash": text(),
                "checkpoint_every": int(),
            })),
        ),
        tool(
            "trace_export",
            "trace/export",
            "Export trace",
            ReadOnly,
            "Export the recording as JSON lines; recording continues.",
            env_only(),
            core(json!({"env_id": int(), "trace": text(), "lines": int()})),
        ),
        tool(
            "trace_verify",
            "trace/verify",
            "Verify trace",
            ReadOnly,
            "Replay a trace in a fresh env (none is created here). ok false: divergent_tick is the divergent call's first tick.",
            closed(
                json!({"trace": described(text(), "JSON lines from trace_export.")}),
                &["trace"],
            ),
            partial(
                &["ok"],
                json!({
                    "ok": flag(),
                    "divergent_tick": {"type": ["integer", "null"]},
                    "ticks": int(), "calls": int(), "hashes": array(), "error": text(),
                }),
            ),
        ),
        tool(
            "scene_validate",
            "scene/validate",
            "Validate scene",
            ReadOnly,
            "Validates a SceneSpec without building it; errors carry JSON pointers.",
            closed(
                json!({"scene": described(object(), "SceneSpec object.")}),
                &["scene"],
            ),
            partial(
                &["valid", "errors"],
                json!({"valid": flag(), "errors": array()}),
            ),
        ),
        tool(
            "scene_schema",
            "scene/schema",
            "Scene schema",
            ReadOnly,
            "The checked-in SceneSpec JSON Schema (ai-engine/scene@1).",
            no_args(),
            core(json!({"schema": object()})),
        ),
        tool(
            "env_metrics",
            "env/metrics",
            "Metrics",
            ReadOnly,
            "Process memory, uptime, limits, snapshot totals, per-env steps.",
            closed(json!({"env_id": env_id()}), &[]),
            core(json!({
                "env_count": int(), "snapshot_count": int(), "total_steps": int(),
                "envs": array(),
            })),
        ),
    ]
}
