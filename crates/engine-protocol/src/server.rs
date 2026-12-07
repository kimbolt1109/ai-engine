//! Newline-delimited JSON-RPC 2.0 server with MCP tool compatibility.
//!
//! One JSON request per line on stdin, one JSON response per line on stdout.
//! The server owns every environment instance, its snapshot store and the
//! aggregate metrics used by `env/metrics`.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::time::Instant;

#[cfg(feature = "vision-cpu")]
use base64::engine::general_purpose::STANDARD as BASE64;
#[cfg(feature = "vision-cpu")]
use base64::Engine as _;
use engine_core::{SimEnv, Snapshotable};
use engine_envs::{AnyEnv, ArenaConfig, EnvKind, ForageConfig, MultiAgentForage, PhysicsArena};
use engine_snapshot::envelope::{SnapshotError, WorldSnapshot};
use engine_snapshot::store::SnapshotStore;
use serde_json::{json, Map, Value};

/// JSON-RPC / server error.
#[derive(Debug, Clone)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcError {
    fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    fn parse(message: impl Into<String>) -> Self {
        Self::new(-32700, message)
    }

    fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(-32600, message)
    }

    fn method_not_found(method: &str) -> Self {
        Self::new(-32601, format!("method `{method}` not found"))
    }

    fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(-32602, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(-32603, message)
    }

    #[cfg(not(feature = "vision-cpu"))]
    fn feature_disabled() -> Self {
        Self::new(
            -32001,
            "sensor/capture requires a build with `--features vision-cpu`",
        )
    }

    fn env_not_found(env_id: u64) -> Self {
        Self::new(-32002, format!("env {env_id} does not exist"))
    }

    fn snapshot_not_found(snapshot_id: u64) -> Self {
        Self::new(-32003, format!("snapshot {snapshot_id} does not exist"))
    }

    fn to_value(&self) -> Value {
        let mut value = json!({"code": self.code, "message": self.message});
        if let Some(data) = &self.data {
            if let Some(map) = value.as_object_mut() {
                map.insert("data".to_string(), data.clone());
            }
        }
        value
    }
}

impl From<engine_core::EnvError> for RpcError {
    fn from(error: engine_core::EnvError) -> Self {
        Self::internal(error.to_string())
    }
}

impl From<engine_core::CoreError> for RpcError {
    fn from(error: engine_core::CoreError) -> Self {
        Self::internal(error.to_string())
    }
}

impl From<SnapshotError> for RpcError {
    fn from(error: SnapshotError) -> Self {
        Self::internal(error.to_string())
    }
}

struct EnvSlot {
    env: AnyEnv,
    store: SnapshotStore,
    base_seed: u64,
    resets: u64,
    steps: u64,
    micros: u128,
}

#[derive(Clone, Copy)]
struct SnapshotRef {
    env_id: u64,
    local_id: u64,
}

/// In-process JSON-RPC engine server.
pub struct EngineServer {
    next_env_id: u64,
    next_snapshot_id: u64,
    envs: BTreeMap<u64, EnvSlot>,
    snapshots: BTreeMap<u64, SnapshotRef>,
    started: Instant,
    total_steps: u64,
    total_micros: u128,
}

impl Default for EngineServer {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineServer {
    pub fn new() -> Self {
        Self {
            next_env_id: 1,
            next_snapshot_id: 1,
            envs: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            started: Instant::now(),
            total_steps: 0,
            total_micros: 0,
        }
    }

    /// Handles one newline-delimited request. Returns the response line, or
    /// `None` for notifications and empty input.
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let line = line.trim();
        if line.is_empty() {
            return None;
        }
        let request: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(error) => {
                let response = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": RpcError::parse(error.to_string()).to_value(),
                });
                return Some(response.to_string());
            }
        };
        if !request.is_object() {
            let response = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": RpcError::invalid_request("request must be a JSON object").to_value(),
            });
            return Some(response.to_string());
        }
        let id = request.get("id").cloned();
        if id.is_none() {
            // Notification: execute for its side effects, emit nothing.
            let _ = self.dispatch(&request);
            return None;
        }
        let response = match self.dispatch(&request) {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": error.to_value()}),
        };
        Some(response.to_string())
    }

    fn dispatch(&mut self, request: &Value) -> Result<Value, RpcError> {
        let method = request
            .get("method")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_request("missing `method`"))?;
        let params = request.get("params").cloned().unwrap_or(Value::Null);
        match method {
            "initialize" => Ok(self.initialize(&params)),
            "notifications/initialized" => Ok(json!({})),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tool_definitions()})),
            "tools/call" => self.tools_call(&params),
            "engine/info" => self.info(),
            "env/create" => self.env_create(&params),
            "env/reset" => self.env_reset(&params),
            "env/step" => self.env_step(&params),
            "env/step_batch" => self.env_step_batch(&params),
            "world/query" => self.world_query(&params),
            "world/hash" => self.world_hash(&params),
            "snapshot/create" => self.snapshot_create(&params),
            "snapshot/restore" => self.snapshot_restore(&params),
            "snapshot/fork" => self.snapshot_fork(&params),
            "sensor/capture" => self.sensor_capture(&params),
            "env/metrics" => self.env_metrics(&params),
            other => Err(RpcError::method_not_found(other)),
        }
    }

    fn initialize(&self, params: &Value) -> Value {
        let version = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or("2024-11-05");
        json!({
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {
                "name": "ai-engine",
                "version": env!("CARGO_PKG_VERSION"),
            },
            "instructions": "Headless deterministic 3D simulation. Call tools/list for the schema.",
        })
    }

    fn tools_call(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let name = map
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_params("`name` must be a string"))?;
        let arguments = map.get("arguments").cloned().unwrap_or(json!({}));
        let method = tools()
            .iter()
            .find(|(tool, _)| *tool == name)
            .map(|(_, method)| *method)
            .ok_or_else(|| RpcError::invalid_params(format!("unknown tool `{name}`")))?;
        let result = self.dispatch(&json!({"method": method, "params": arguments, "id": 1}))?;
        Ok(json!({
            "content": [{"type": "text", "text": result.to_string()}],
            "isError": false,
        }))
    }

    fn info(&self) -> Result<Value, RpcError> {
        let mut envs = Vec::new();
        for kind in EnvKind::all() {
            let env = AnyEnv::new(kind)?;
            envs.push(json!({
                "env_type": kind.label(),
                "observation_spec": env.observation_spec(),
                "action_spec": env.action_spec(),
            }));
        }
        Ok(json!({
            "name": "ai-engine",
            "version": env!("CARGO_PKG_VERSION"),
            "features": {
                "vision_cpu": engine_vision::VISION_CPU_ENABLED,
                "vision_gpu": false,
            },
            "envs": envs,
            "methods": [
                "engine/info", "env/create", "env/reset", "env/step", "env/step_batch",
                "world/query", "world/hash", "snapshot/create", "snapshot/restore",
                "snapshot/fork", "sensor/capture", "env/metrics"
            ],
            "mcp": {"protocol_version": "2024-11-05", "tools": tools().len()},
        }))
    }

    fn env_create(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let env_type = map
            .get("env_type")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_params("`env_type` must be a string"))?;
        let kind = EnvKind::parse(env_type)
            .ok_or_else(|| RpcError::invalid_params(format!("unknown env_type `{env_type}`")))?;
        let seed = optional_u64(map, "seed")?.unwrap_or(1);
        let config = map.get("config").cloned().unwrap_or(Value::Null);
        let env = match kind {
            EnvKind::PhysicsArena3d => {
                AnyEnv::Arena(PhysicsArena::new(parse_arena_config(&config)?)?)
            }
            EnvKind::MultiAgentForage => {
                AnyEnv::Forage(MultiAgentForage::new(parse_forage_config(&config)?)?)
            }
        };
        let env_id = self.next_env_id;
        self.next_env_id = self.next_env_id.saturating_add(1);
        let mut env = env;
        env.reset(seed)?;
        let result = json!({
            "env_id": env_id,
            "env_type": kind.label(),
            "seed": seed,
            "observation_spec": env.observation_spec(),
            "action_spec": env.action_spec(),
            "tick": env.tick(),
            "observation": env.observation(),
            "world_hash": env.world_hash().to_hex(),
        });
        self.envs.insert(
            env_id,
            EnvSlot {
                env,
                store: SnapshotStore::new(64),
                base_seed: seed,
                resets: 1,
                steps: 0,
                micros: 0,
            },
        );
        Ok(result)
    }

    fn env_reset(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let env_id = required_u64(map, "env_id")?;
        let slot = self.slot_mut(env_id)?;
        let seed = match optional_u64(map, "seed")? {
            Some(seed) => seed,
            None => {
                let seed = slot.base_seed.wrapping_add(slot.resets);
                slot.resets = slot.resets.saturating_add(1);
                seed
            }
        };
        let outcome = slot.env.reset(seed)?;
        Ok(json!({
            "env_id": env_id,
            "seed": seed,
            "tick": outcome.tick,
            "reward": outcome.reward,
            "terminated": outcome.terminated,
            "truncated": outcome.truncated,
            "observation": slot.env.observation(),
            "world_hash": outcome.world_hash.to_hex(),
            "events": slot.env.events(),
        }))
    }

    fn env_step(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let env_id = required_u64(map, "env_id")?;
        let action = f32_array(
            map.get("action")
                .ok_or_else(|| RpcError::invalid_params("missing `action` array"))?,
        )?;
        let ticks = optional_u64(map, "ticks")?.unwrap_or(1).clamp(1, 100_000);
        self.step_env(env_id, &action, ticks)
    }

    fn step_env(&mut self, env_id: u64, action: &[f32], ticks: u64) -> Result<Value, RpcError> {
        let started = Instant::now();
        let (response, elapsed, executed) = {
            let slot = self.slot_mut(env_id)?;
            let mut reward = 0.0f32;
            let mut outcome = None;
            let mut executed = 0u64;
            for _ in 0..ticks {
                let step = slot.env.step(action)?;
                reward += step.reward;
                executed += 1;
                let terminal = step.terminated || step.truncated;
                outcome = Some(step);
                if terminal {
                    break;
                }
            }
            let elapsed = started.elapsed().as_micros();
            slot.steps = slot.steps.saturating_add(executed);
            slot.micros += elapsed;
            let outcome = outcome.ok_or_else(|| RpcError::internal("step produced no outcome"))?;
            let response = json!({
                "env_id": env_id,
                "tick": outcome.tick,
                "ticks_executed": executed,
                "observation": slot.env.observation(),
                "reward": reward,
                "terminated": outcome.terminated,
                "truncated": outcome.truncated,
                "world_hash": outcome.world_hash.to_hex(),
                "events": slot.env.events(),
            });
            (response, elapsed, executed)
        };
        self.total_steps = self.total_steps.saturating_add(executed);
        self.total_micros += elapsed;
        Ok(response)
    }

    fn env_step_batch(&mut self, params: &Value) -> Result<Value, RpcError> {
        let requests = params
            .as_array()
            .cloned()
            .or_else(|| params.get("batch").and_then(Value::as_array).cloned())
            .or_else(|| params.get("requests").and_then(Value::as_array).cloned())
            .ok_or_else(|| {
                RpcError::invalid_params("batch must be an array of {env_id, action, ticks?}")
            })?;
        let mut results = Vec::with_capacity(requests.len());
        for request in &requests {
            let map = as_object(request)?;
            let env_id = required_u64(map, "env_id")?;
            let action = f32_array(
                map.get("action")
                    .ok_or_else(|| RpcError::invalid_params("batch entry is missing `action`"))?,
            )?;
            let ticks = optional_u64(map, "ticks")?.unwrap_or(1).clamp(1, 100_000);
            results.push(self.step_env(env_id, &action, ticks)?);
        }
        Ok(json!({"results": results}))
    }

    fn world_query(&self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let env_id = required_u64(map, "env_id")?;
        let slot = self.slot(env_id)?;
        let mut descriptions = slot.env.entity_descriptions();
        if let Some(raw) = optional_u64(map, "entity_id")? {
            descriptions.retain(|desc| desc.entity.raw() == raw);
        }
        if let Some(component) = map.get("component").and_then(Value::as_str) {
            let role = component_role(component)?;
            descriptions.retain(|desc| desc.role == role);
        }
        if let Some(center) = map.get("center") {
            let center = f32_array(center)?;
            if center.len() != 3 {
                return Err(RpcError::invalid_params("center must be [x, y, z]"));
            }
            let radius = number_field(map, "radius")?
                .ok_or_else(|| RpcError::invalid_params("`center` requires `radius`"))?
                as f32;
            if radius < 0.0 {
                return Err(RpcError::invalid_params("radius must be non-negative"));
            }
            descriptions.retain(|desc| {
                desc.position.is_some_and(|position| {
                    let dx = position[0] - center[0];
                    let dy = position[1] - center[1];
                    let dz = position[2] - center[2];
                    (dx * dx + dy * dy + dz * dz).sqrt() <= radius
                })
            });
        }
        let total = descriptions.len();
        let limit = optional_u64(map, "limit")?.unwrap_or(256).clamp(1, 4_096) as usize;
        descriptions.truncate(limit);
        let entities: Vec<Value> = descriptions
            .into_iter()
            .map(|desc| {
                let mut flags = Map::new();
                for (key, value) in desc.flags {
                    let _ = flags.insert(key.to_string(), json!(value));
                }
                json!({
                    "id": desc.entity.raw(),
                    "role": desc.role,
                    "position": desc.position,
                    "rotation": desc.rotation,
                    "linvel": desc.linvel,
                    "semantic": desc.semantic,
                    "flags": flags,
                })
            })
            .collect();
        Ok(json!({
            "env_id": env_id,
            "tick": slot.env.tick(),
            "count": total,
            "entities": entities,
        }))
    }

    fn world_hash(&self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let env_id = required_u64(map, "env_id")?;
        let slot = self.slot(env_id)?;
        Ok(json!({
            "env_id": env_id,
            "tick": slot.env.tick(),
            "world_hash": slot.env.world_hash().to_hex(),
        }))
    }

    fn snapshot_create(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let env_id = required_u64(map, "env_id")?;
        let slot = self.slot_mut(env_id)?;
        let sealed = slot.env.snapshot()?;
        let snapshot = WorldSnapshot::decode(&sealed)?;
        let tick = snapshot.tick;
        let world_hash = snapshot.world_hash;
        let bytes = sealed.len();
        let local_id = slot.store.create(snapshot);
        let snapshot_id = self.next_snapshot_id;
        self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);
        self.snapshots
            .insert(snapshot_id, SnapshotRef { env_id, local_id });
        // The per-env store is a bounded FIFO; drop references to snapshots
        // that were just evicted so the registry cannot grow without bound.
        let envs = &self.envs;
        self.snapshots.retain(|_, reference| {
            envs.get(&reference.env_id)
                .is_some_and(|slot| slot.store.get(reference.local_id).is_some())
        });
        Ok(json!({
            "snapshot_id": snapshot_id,
            "env_id": env_id,
            "tick": tick,
            "bytes": bytes,
            "world_hash": world_hash.to_hex(),
        }))
    }

    fn snapshot_restore(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let snapshot_id = required_u64(map, "snapshot_id")?;
        let reference = *self
            .snapshots
            .get(&snapshot_id)
            .ok_or_else(|| RpcError::snapshot_not_found(snapshot_id))?;
        let env_id = optional_u64(map, "env_id")?.unwrap_or(reference.env_id);
        if env_id != reference.env_id {
            return Err(RpcError::invalid_params(format!(
                "snapshot {snapshot_id} belongs to env {}",
                reference.env_id
            )));
        }
        let bytes = {
            let slot = self.slot(env_id)?;
            let snapshot = slot
                .store
                .restore_payload(reference.local_id)
                .ok_or_else(|| RpcError::snapshot_not_found(snapshot_id))?;
            snapshot.encode()?
        };
        let slot = self.slot_mut(env_id)?;
        slot.env.restore(&bytes)?;
        Ok(json!({
            "snapshot_id": snapshot_id,
            "env_id": env_id,
            "tick": slot.env.tick(),
            "observation": slot.env.observation(),
            "world_hash": slot.env.world_hash().to_hex(),
        }))
    }

    fn snapshot_fork(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let snapshot_id = required_u64(map, "snapshot_id")?;
        let reference = *self
            .snapshots
            .get(&snapshot_id)
            .ok_or_else(|| RpcError::snapshot_not_found(snapshot_id))?;
        let bytes = {
            let slot = self.slot(reference.env_id)?;
            let snapshot = slot
                .store
                .restore_payload(reference.local_id)
                .ok_or_else(|| RpcError::snapshot_not_found(snapshot_id))?;
            snapshot.encode()?
        };
        let env = <AnyEnv as Snapshotable>::from_snapshot(&bytes)?;
        let env_id = self.next_env_id;
        self.next_env_id = self.next_env_id.saturating_add(1);
        let kind = env.kind_enum();
        let result = json!({
            "snapshot_id": snapshot_id,
            "new_env_id": env_id,
            "env_type": kind.label(),
            "tick": env.tick(),
            "observation": env.observation(),
            "observation_spec": env.observation_spec(),
            "action_spec": env.action_spec(),
            "world_hash": env.world_hash().to_hex(),
        });
        self.envs.insert(
            env_id,
            EnvSlot {
                env,
                store: SnapshotStore::new(64),
                base_seed: 0,
                resets: 0,
                steps: 0,
                micros: 0,
            },
        );
        Ok(result)
    }

    #[cfg(feature = "vision-cpu")]
    fn sensor_capture(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let env_id = required_u64(map, "env_id")?;
        let slot = self.slot(env_id)?;
        let agent_index = optional_u64(map, "agent_index")?.unwrap_or(0) as usize;
        let observer = slot
            .env
            .agent_entity(agent_index)
            .ok_or_else(|| RpcError::invalid_params("environment has no such agent"))?;
        let (origin, yaw) = slot
            .env
            .camera_pose(agent_index)
            .ok_or_else(|| RpcError::invalid_params("environment has no such agent"))?;
        let mut config = engine_vision::CameraConfig::default();
        if let Some(width) = optional_u64(map, "width")? {
            config.width = width.clamp(1, 256) as usize;
        }
        if let Some(height) = optional_u64(map, "height")? {
            config.height = height.clamp(1, 256) as usize;
        }
        if let Some(fov) = number_field(map, "fov_degrees")? {
            config.fov_y_degrees = fov as f32;
        }
        if let Some(max_distance) = number_field(map, "max_distance")? {
            config.max_distance = max_distance as f32;
        }
        let pitch = number_field(map, "pitch")?.unwrap_or(0.0) as f32;
        let mut camera = engine_vision::RaycastCamera::new(config)
            .map_err(|error| RpcError::invalid_params(error.to_string()))?;
        let frame = camera
            .capture(slot.env.physics(), origin, yaw, pitch, Some(observer))
            .map_err(|error| RpcError::internal(error.to_string()))?;
        let mut depth_bytes = Vec::with_capacity(frame.pixels() * 4);
        for depth in &frame.depth {
            depth_bytes.extend_from_slice(&depth.to_le_bytes());
        }
        let mut semantic_bytes = Vec::with_capacity(frame.pixels() * 2);
        for semantic in &frame.semantic {
            semantic_bytes.extend_from_slice(&semantic.to_le_bytes());
        }
        let hit_depth: Vec<f32> = frame
            .depth
            .iter()
            .zip(&frame.semantic)
            .filter_map(|(depth, semantic)| (*semantic != 0).then_some(*depth))
            .collect();
        let min_hit = hit_depth.iter().copied().fold(f32::INFINITY, f32::min);
        let max_hit = hit_depth.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        Ok(json!({
            "env_id": env_id,
            "agent_index": agent_index,
            "width": frame.width,
            "height": frame.height,
            "depth_format": "f32le",
            "semantic_format": "u16le",
            "depth_base64": BASE64.encode(&depth_bytes),
            "semantic_base64": BASE64.encode(&semantic_bytes),
            "stats": {
                "hits": frame.hits,
                "hit_ratio": frame.hit_ratio(),
                "min_hit": if hit_depth.is_empty() { Value::Null } else { json!(min_hit) },
                "max_hit": if hit_depth.is_empty() { Value::Null } else { json!(max_hit) },
                "mean_depth": frame.mean_depth(),
            },
        }))
    }

    #[cfg(not(feature = "vision-cpu"))]
    fn sensor_capture(&mut self, _params: &Value) -> Result<Value, RpcError> {
        Err(RpcError::feature_disabled())
    }

    fn env_metrics(&self, params: &Value) -> Result<Value, RpcError> {
        let map = params.as_object();
        let only = match map.and_then(|map| map.get("env_id")) {
            Some(value) => Some(
                value
                    .as_u64()
                    .ok_or_else(|| RpcError::invalid_params("`env_id` must be a u64"))?,
            ),
            None => None,
        };
        if let Some(env_id) = only {
            if !self.envs.contains_key(&env_id) {
                return Err(RpcError::env_not_found(env_id));
            }
        }
        let mut per_env = Vec::new();
        for (env_id, slot) in &self.envs {
            if only.is_some_and(|only| only != *env_id) {
                continue;
            }
            per_env.push(json!({
                "env_id": env_id,
                "env_type": slot.env.kind_enum().label(),
                "tick": slot.env.tick(),
                "steps": slot.steps,
                "avg_step_micros": if slot.steps == 0 { 0.0 } else { slot.micros as f64 / slot.steps as f64 },
                "snapshots": slot.store.len(),
                "snapshot_bytes": slot.store.total_bytes(),
            }));
        }
        let rss = memory_stats::memory_stats().map(|stats| stats.physical_mem as u64);
        let uptime = self.started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        Ok(json!({
            "process_rss_bytes": rss,
            "uptime_micros": uptime,
            "env_count": self.envs.len(),
            "total_steps": self.total_steps,
            "avg_step_micros": if self.total_steps == 0 { 0.0 } else { self.total_micros as f64 / self.total_steps as f64 },
            "envs": per_env,
        }))
    }

    fn slot(&self, env_id: u64) -> Result<&EnvSlot, RpcError> {
        self.envs
            .get(&env_id)
            .ok_or_else(|| RpcError::env_not_found(env_id))
    }

    fn slot_mut(&mut self, env_id: u64) -> Result<&mut EnvSlot, RpcError> {
        self.envs
            .get_mut(&env_id)
            .ok_or_else(|| RpcError::env_not_found(env_id))
    }
}

/// Runs the stdio server. Returns a process exit code.
pub fn run_stdio() -> i32 {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    let mut server = EngineServer::new();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(error) => {
                eprintln!("engine-server: stdin error: {error}");
                return 1;
            }
        };
        if let Some(response) = server.handle_line(&line) {
            if writeln!(stdout, "{response}").is_err() {
                return 1;
            }
            if stdout.flush().is_err() {
                return 1;
            }
        }
    }
    let _ = stdout.flush();
    0
}

fn tools() -> &'static [(&'static str, &'static str)] {
    &[
        ("engine_info", "engine/info"),
        ("env_create", "env/create"),
        ("env_reset", "env/reset"),
        ("env_step", "env/step"),
        ("env_step_batch", "env/step_batch"),
        ("world_query", "world/query"),
        ("world_hash", "world/hash"),
        ("snapshot_create", "snapshot/create"),
        ("snapshot_restore", "snapshot/restore"),
        ("snapshot_fork", "snapshot/fork"),
        ("sensor_capture", "sensor/capture"),
        ("env_metrics", "env/metrics"),
    ]
}

fn tool_definitions() -> Vec<Value> {
    let mut definitions = Vec::new();
    for (name, method) in tools() {
        if *name == "sensor_capture" && !engine_vision::VISION_CPU_ENABLED {
            continue;
        }
        definitions.push(json!({
            "name": name,
            "description": format!("Calls the `{method}` JSON-RPC method."),
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
            },
        }));
    }
    definitions
}

fn as_object(params: &Value) -> Result<&Map<String, Value>, RpcError> {
    params
        .as_object()
        .ok_or_else(|| RpcError::invalid_params("params must be a JSON object"))
}

fn required_u64(map: &Map<String, Value>, key: &str) -> Result<u64, RpcError> {
    map.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| RpcError::invalid_params(format!("`{key}` must be a non-negative integer")))
}

fn optional_u64(map: &Map<String, Value>, key: &str) -> Result<Option<u64>, RpcError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            RpcError::invalid_params(format!("`{key}` must be a non-negative integer"))
        }),
    }
}

fn number_field(map: &Map<String, Value>, key: &str) -> Result<Option<f64>, RpcError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .map(Some)
            .ok_or_else(|| RpcError::invalid_params(format!("`{key}` must be a finite number"))),
    }
}

fn int_field(map: &Map<String, Value>, key: &str) -> Result<Option<u64>, RpcError> {
    let Some(value) = number_field(map, key)? else {
        return Ok(None);
    };
    if value < 0.0 || value.fract() != 0.0 || value > u64::MAX as f64 {
        return Err(RpcError::invalid_params(format!(
            "`{key}` must be a non-negative integer"
        )));
    }
    Ok(Some(value as u64))
}

fn f32_array(value: &Value) -> Result<Vec<f32>, RpcError> {
    let array = value
        .as_array()
        .ok_or_else(|| RpcError::invalid_params("action must be an array of numbers"))?;
    array
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_f64()
                .filter(|number| number.is_finite())
                .map(|number| number as f32)
                .ok_or_else(|| {
                    RpcError::invalid_params(format!("action[{index}] must be a finite number"))
                })
        })
        .collect()
}

fn parse_arena_config(value: &Value) -> Result<ArenaConfig, RpcError> {
    let mut config = ArenaConfig::default();
    if value.is_null() {
        return Ok(config);
    }
    let map = value
        .as_object()
        .ok_or_else(|| RpcError::invalid_params("config must be an object"))?;
    if let Some(number) = number_field(map, "arena_half_extent")? {
        config.arena_half_extent = number as f32;
    }
    if let Some(number) = number_field(map, "wall_height")? {
        config.wall_height = number as f32;
    }
    if let Some(number) = number_field(map, "wall_thickness")? {
        config.wall_thickness = number as f32;
    }
    if let Some(number) = int_field(map, "num_static_obstacles")? {
        config.num_static_obstacles = number as usize;
    }
    if let Some(number) = int_field(map, "num_dynamic_obstacles")? {
        config.num_dynamic_obstacles = number as usize;
    }
    if let Some(number) = int_field(map, "max_episode_ticks")? {
        config.max_episode_ticks = number;
    }
    if let Some(number) = int_field(map, "lidar_rays")? {
        config.lidar_rays = number as usize;
    }
    if let Some(number) = number_field(map, "lidar_max_distance")? {
        config.lidar_max_distance = number as f32;
    }
    if let Some(number) = number_field(map, "agent_radius")? {
        config.agent_radius = number as f32;
    }
    if let Some(number) = number_field(map, "agent_half_height")? {
        config.agent_half_height = number as f32;
    }
    if let Some(number) = number_field(map, "goal_radius")? {
        config.goal_radius = number as f32;
    }
    Ok(config)
}

fn parse_forage_config(value: &Value) -> Result<ForageConfig, RpcError> {
    let mut config = ForageConfig::default();
    if value.is_null() {
        return Ok(config);
    }
    let map = value
        .as_object()
        .ok_or_else(|| RpcError::invalid_params("config must be an object"))?;
    if let Some(number) = int_field(map, "num_agents")? {
        config.num_agents = number as usize;
    }
    if let Some(number) = int_field(map, "num_resources")? {
        config.num_resources = number as usize;
    }
    if let Some(number) = number_field(map, "arena_half_extent")? {
        config.arena_half_extent = number as f32;
    }
    if let Some(number) = int_field(map, "max_episode_ticks")? {
        config.max_episode_ticks = number;
    }
    if let Some(number) = int_field(map, "target_deposits")? {
        config.target_deposits = number as u32;
    }
    if let Some(number) = number_field(map, "agent_radius")? {
        config.agent_radius = number as f32;
    }
    if let Some(number) = number_field(map, "agent_half_height")? {
        config.agent_half_height = number as f32;
    }
    if let Some(number) = number_field(map, "resource_radius")? {
        config.resource_radius = number as f32;
    }
    if let Some(number) = number_field(map, "pickup_margin")? {
        config.pickup_margin = number as f32;
    }
    if let Some(number) = number_field(map, "dropoff_radius")? {
        config.dropoff_radius = number as f32;
    }
    Ok(config)
}

fn component_role(component: &str) -> Result<&'static str, RpcError> {
    match component {
        "agent" | "arena::Agent" | "forage::Agent" => Ok("agent"),
        "goal" | "arena::Goal" => Ok("goal"),
        "obstacle" | "arena::Obstacle" => Ok("obstacle"),
        "resource" | "forage::Resource" => Ok("resource"),
        "drop_site" | "forage::DropSite" => Ok("drop_site"),
        "team_score" | "forage::TeamScore" => Ok("team_score"),
        other => Err(RpcError::invalid_params(format!(
            "unknown component `{other}`"
        ))),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn call(server: &mut EngineServer, request: Value) -> Value {
        let line = server.handle_line(&request.to_string()).unwrap();
        serde_json::from_str(&line).unwrap()
    }

    fn ok(server: &mut EngineServer, request: Value) -> Value {
        let response = call(server, request);
        assert!(
            response.get("error").is_none(),
            "unexpected error: {response}"
        );
        response.get("result").cloned().unwrap()
    }

    #[test]
    fn info_lists_both_environments() {
        let mut server = EngineServer::new();
        let info = ok(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 1, "method": "engine/info"}),
        );
        assert_eq!(info["envs"].as_array().unwrap().len(), 2);
        assert_eq!(
            info["features"]["vision_cpu"],
            engine_vision::VISION_CPU_ENABLED
        );
    }

    #[test]
    fn create_step_snapshot_and_fork_round_trip() {
        let mut server = EngineServer::new();
        let created = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "env/create",
                "params": {"env_type": "physics_arena_3d", "seed": 42}
            }),
        );
        let env_id = created["env_id"].as_u64().unwrap();
        assert_eq!(created["tick"], 0);
        assert_eq!(created["observation"].as_array().unwrap().len(), 29);

        let stepped = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "env/step",
                "params": {"env_id": env_id, "action": [0.5, 0.0, 0.1], "ticks": 5}
            }),
        );
        assert_eq!(stepped["tick"], 5);
        assert_eq!(stepped["observation"].as_array().unwrap().len(), 29);

        let hash = ok(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 3, "method": "world/hash", "params": {"env_id": env_id}}),
        );
        assert_eq!(hash["tick"], 5);
        assert_eq!(hash["world_hash"], stepped["world_hash"]);

        let snapshot = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 4, "method": "snapshot/create",
                "params": {"env_id": env_id}
            }),
        );
        let snapshot_id = snapshot["snapshot_id"].as_u64().unwrap();
        assert!(snapshot["bytes"].as_u64().unwrap() > 0);

        let forked = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 5, "method": "snapshot/fork",
                "params": {"snapshot_id": snapshot_id}
            }),
        );
        let forked_id = forked["new_env_id"].as_u64().unwrap();
        assert_ne!(forked_id, env_id);
        assert_eq!(forked["tick"], 5);
        assert_eq!(forked["world_hash"], hash["world_hash"]);

        let restored = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 6, "method": "snapshot/restore",
                "params": {"env_id": env_id, "snapshot_id": snapshot_id}
            }),
        );
        assert_eq!(restored["tick"], 5);
        assert_eq!(restored["world_hash"], hash["world_hash"]);
    }

    #[test]
    fn multi_tick_step_stops_at_episode_end() {
        let mut server = EngineServer::new();
        let created = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "env/create",
                "params": {
                    "env_type": "physics_arena_3d",
                    "seed": 5,
                    "config": {"max_episode_ticks": 2}
                }
            }),
        );
        let env_id = created["env_id"].as_u64().unwrap();
        let stepped = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "env/step",
                "params": {"env_id": env_id, "action": [0.0, 0.0, 0.0], "ticks": 50}
            }),
        );
        assert_eq!(stepped["ticks_executed"], 2);
        assert_eq!(stepped["tick"], 2);
        assert!(stepped["terminated"] == true || stepped["truncated"] == true);
    }

    #[test]
    fn snapshot_registry_is_bounded_by_store_capacity() {
        let mut server = EngineServer::new();
        let created = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "env/create",
                "params": {"env_type": "physics_arena_3d", "seed": 1}
            }),
        );
        let env_id = created["env_id"].as_u64().unwrap();
        for id in 0..65 {
            let _ = ok(
                &mut server,
                json!({
                    "jsonrpc": "2.0", "id": id, "method": "snapshot/create",
                    "params": {"env_id": env_id}
                }),
            );
        }
        assert_eq!(server.snapshots.len(), 64);
        let evicted = call(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 100, "method": "snapshot/restore",
                "params": {"snapshot_id": 1}
            }),
        );
        assert_eq!(evicted["error"]["code"], -32003);
        let newest = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 101, "method": "snapshot/restore",
                "params": {"snapshot_id": 65}
            }),
        );
        assert!(newest["tick"].is_u64());
    }

    #[test]
    fn world_query_filters_by_role_and_radius() {
        let mut server = EngineServer::new();
        let created = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "env/create",
                "params": {"env_type": "multi_agent_forage", "seed": 3}
            }),
        );
        let env_id = created["env_id"].as_u64().unwrap();
        let agents = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "world/query",
                "params": {"env_id": env_id, "component": "agent"}
            }),
        );
        assert_eq!(agents["count"], 4);
        let all = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "world/query",
                "params": {"env_id": env_id}
            }),
        );
        assert!(all["count"].as_u64().unwrap() >= 14);
        let none = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 4, "method": "world/query",
                "params": {"env_id": env_id, "center": [100.0, 0.0, 0.0], "radius": 0.5}
            }),
        );
        assert_eq!(none["count"], 0);
    }

    #[test]
    fn step_batch_and_metrics_work() {
        let mut server = EngineServer::new();
        let mut ids = Vec::new();
        for seed in [1, 2] {
            let created = ok(
                &mut server,
                json!({
                    "jsonrpc": "2.0", "id": seed, "method": "env/create",
                    "params": {"env_type": "physics_arena_3d", "seed": seed}
                }),
            );
            ids.push(created["env_id"].as_u64().unwrap());
        }
        let batch = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "env/step_batch",
                "params": {"batch": [
                    {"env_id": ids[0], "action": [0.1, 0.0, 0.0], "ticks": 2},
                    {"env_id": ids[1], "action": [0.0, 0.1, 0.0], "ticks": 3}
                ]}
            }),
        );
        assert_eq!(batch["results"].as_array().unwrap().len(), 2);
        assert_eq!(batch["results"][1]["tick"], 3);
        let metrics = ok(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 4, "method": "env/metrics"}),
        );
        assert_eq!(metrics["env_count"], 2);
        assert_eq!(metrics["total_steps"], 5);
        assert!(metrics["process_rss_bytes"].as_u64().unwrap() > 0);
    }

    #[test]
    fn notifications_and_errors_follow_json_rpc() {
        let mut server = EngineServer::new();
        assert!(server
            .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none());
        let response = server.handle_line("{not json").unwrap();
        assert!(response.contains("-32700"));
        let response = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 1, "method": "nope"}),
        );
        assert_eq!(response["error"]["code"], -32601);
        let response = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 2, "method": "env/step", "params": {"env_id": 99, "action": []}}),
        );
        assert_eq!(response["error"]["code"], -32002);
    }

    #[test]
    fn tools_list_and_call_are_available() {
        let mut server = EngineServer::new();
        let tools = ok(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        );
        let names: Vec<&str> = tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"engine_info"));
        assert!(names.contains(&"env_create"));
        assert_eq!(
            names.contains(&"sensor_capture"),
            engine_vision::VISION_CPU_ENABLED
        );
        let response = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "env_create", "arguments": {"env_type": "physics_arena_3d"}}
            }),
        );
        let text = response["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("env_id"));
    }

    #[cfg(feature = "vision-cpu")]
    #[test]
    fn sensor_capture_excludes_observer() {
        const AGENT_SEMANTIC: u16 = 4;
        const FLOOR_SEMANTIC: u16 = 1;
        const WALL_SEMANTIC: u16 = 1;

        let mut server = EngineServer::new();
        let created = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "env/create",
                "params": {"env_type": "physics_arena_3d", "seed": 9}
            }),
        );
        let env_id = created["env_id"].as_u64().unwrap();
        let captured = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "sensor/capture",
                "params": {"env_id": env_id, "width": 32, "height": 24}
            }),
        );
        let config = engine_vision::CameraConfig {
            width: 32,
            height: 24,
            ..engine_vision::CameraConfig::default()
        };
        assert_eq!(config.width * config.height, 768);
        assert_eq!(captured["width"], config.width);
        assert_eq!(captured["height"], config.height);
        assert_eq!(captured["semantic_format"], "u16le");
        let bytes = BASE64
            .decode(captured["semantic_base64"].as_str().unwrap())
            .unwrap();
        assert_eq!(bytes.len(), 768 * 2);
        let semantic: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
            .collect();
        assert_eq!(semantic.len(), 768);
        let observer_pixels = semantic
            .iter()
            .filter(|&&value| value == AGENT_SEMANTIC)
            .count();
        assert_eq!(observer_pixels, 0);
        assert!(semantic.contains(&FLOOR_SEMANTIC));
        assert!(semantic.contains(&WALL_SEMANTIC));

        // Arena floor and walls share semantic 1; normals distinguish the surfaces.
        let env = &server.slot(env_id).unwrap().env;
        let (origin, yaw) = env.camera_pose(0).unwrap();
        let mut camera = engine_vision::RaycastCamera::new(config).unwrap();
        let frame = camera
            .capture(env.physics(), origin, yaw, 0.0, env.agent_entity(0))
            .unwrap();
        assert_eq!(semantic, frame.semantic);
        let floor_pixels = frame
            .semantic
            .iter()
            .zip(&frame.normals)
            .filter(|(semantic, normal)| **semantic == FLOOR_SEMANTIC && normal[1] > 0.9)
            .count();
        let wall_pixels = frame
            .semantic
            .iter()
            .zip(&frame.normals)
            .filter(|(semantic, normal)| **semantic == WALL_SEMANTIC && normal[1].abs() < 0.1)
            .count();
        assert!(floor_pixels >= 1);
        assert!(wall_pixels >= 1);
        println!(
            "sensor pixels=768 observer={observer_pixels} floor={floor_pixels} wall={wall_pixels}"
        );
    }

    #[cfg(feature = "vision-cpu")]
    #[test]
    fn sensor_capture_returns_camera_buffers() {
        let mut server = EngineServer::new();
        let created = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "env/create",
                "params": {"env_type": "physics_arena_3d", "seed": 9}
            }),
        );
        let env_id = created["env_id"].as_u64().unwrap();
        let captured = ok(
            &mut server,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "sensor/capture",
                "params": {"env_id": env_id, "width": 16, "height": 12, "pitch": 0.4}
            }),
        );
        assert_eq!(captured["width"], 16);
        assert_eq!(captured["height"], 12);
        let depth = BASE64
            .decode(captured["depth_base64"].as_str().unwrap())
            .unwrap();
        assert_eq!(depth.len(), 16 * 12 * 4);
        assert!(captured["stats"]["hit_ratio"].as_f64().unwrap() > 0.0);
    }

    #[cfg(not(feature = "vision-cpu"))]
    #[test]
    fn sensor_capture_reports_disabled_feature() {
        let mut server = EngineServer::new();
        let response = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 1, "method": "sensor/capture", "params": {}}),
        );
        assert_eq!(response["error"]["code"], -32001);
    }
}
