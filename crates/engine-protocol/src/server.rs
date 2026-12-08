//! Newline-delimited JSON-RPC 2.0 server with MCP tool compatibility.
//!
//! One JSON request per line on stdin, one JSON response per line on stdout.
//! The server owns every environment instance, its snapshot store and the
//! aggregate metrics used by `env/metrics`.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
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

    fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }

    fn limit(limit: impl Into<Value>, current: impl Into<Value>) -> Self {
        Self::new(-32004, "server limit exceeded")
            .with_data(json!({"limit": limit.into(), "current": current.into()}))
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
        use engine_core::EnvError;
        let message = error.to_string();
        match error {
            EnvError::ActionShape { expected, got } => {
                Self::invalid_params(message).with_data(json!({"expected": expected, "got": got}))
            }
            EnvError::NonFiniteAction { index } => Self::invalid_params(message)
                .with_data(json!({"expected": "finite f32", "got": "non-finite", "index": index})),
            EnvError::Config(expected) => {
                Self::invalid_params(message).with_data(json!({"expected": expected, "got": null}))
            }
            _ => Self::internal(message),
        }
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

/// Resource bounds for one protocol session.
#[derive(Clone, Debug)]
pub struct ServerLimits {
    pub max_envs: usize,
    pub snapshot_byte_budget: usize,
    pub max_ticks_per_request: u64,
    pub max_batch_len: usize,
    pub max_events: usize,
    pub max_line_bytes: usize,
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            max_envs: 1_024,
            snapshot_byte_budget: 268_435_456,
            max_ticks_per_request: 100_000,
            max_batch_len: 1_024,
            max_events: 4_096,
            max_line_bytes: 16_777_216,
        }
    }
}

impl ServerLimits {
    fn to_value(&self) -> Value {
        json!({
            "max_envs": self.max_envs,
            "snapshot_byte_budget": self.snapshot_byte_budget,
            "max_ticks_per_request": self.max_ticks_per_request,
            "max_batch_len": self.max_batch_len,
            "max_events": self.max_events,
            "max_line_bytes": self.max_line_bytes,
        })
    }
}

struct ValidatedStep {
    env_id: u64,
    action: Vec<f32>,
    ticks: u64,
}

/// In-process JSON-RPC engine server.
pub struct EngineServer {
    limits: ServerLimits,
    touched_env: Cell<Option<u64>>,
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
        Self::with_limits(ServerLimits::default())
    }

    pub fn with_limits(limits: ServerLimits) -> Self {
        Self {
            limits,
            touched_env: Cell::new(None),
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
        self.touched_env.set(None);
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
        if request.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(error_response(
                id.unwrap_or(Value::Null),
                RpcError::invalid_request("jsonrpc must be exactly \"2.0\""),
            ));
        }
        let method = request.get("method").and_then(Value::as_str);
        let notification =
            id.is_none() && method.is_some_and(|method| method.starts_with("notifications/"));
        if id.is_none() && !notification {
            return Some(error_response(
                Value::Null,
                RpcError::invalid_request("non-notification requests require an id")
                    .with_data(json!({"method": request.get("method")})),
            ));
        }
        let result = match catch_unwind(AssertUnwindSafe(|| self.dispatch(&request))) {
            Ok(result) => result,
            Err(payload) => {
                let env_id = self.touched_env.take();
                if let Some(env_id) = env_id {
                    self.remove_env(env_id);
                }
                let message = payload
                    .downcast_ref::<&str>()
                    .map(|message| (*message).to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic payload".to_string());
                Err(RpcError::internal(format!("request panicked: {message}"))
                    .with_data(json!({"env_dropped": env_id})))
            }
        };
        if notification {
            return None;
        }
        let response = match result {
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
            "env/close" => self.env_close(&params),
            "env/list" => self.env_list(&params),
            "env/reset" => self.env_reset(&params),
            "env/step" => self.env_step(&params),
            "env/step_batch" => self.env_step_batch(&params),
            "world/query" => self.world_query(&params),
            "world/hash" => self.world_hash(&params),
            "snapshot/create" => self.snapshot_create(&params),
            "snapshot/restore" => self.snapshot_restore(&params),
            "snapshot/fork" => self.snapshot_fork(&params),
            "snapshot/list" => self.snapshot_list(&params),
            "snapshot/delete" => self.snapshot_delete(&params),
            "sensor/capture" => self.sensor_capture(&params),
            "env/metrics" => self.env_metrics(&params),
            #[cfg(test)]
            "test/panic" => {
                let env_id = required_u64(as_object(&params)?, "env_id")?;
                let _ = self.slot_mut(env_id)?;
                panic!("test/panic for env {env_id}");
            }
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
                "snapshot/fork", "sensor/capture", "env/metrics", "env/close", "env/list",
                "snapshot/list", "snapshot/delete"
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
        self.check_env_capacity()?;
        self.touched_env.set(None);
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

    fn check_env_capacity(&self) -> Result<(), RpcError> {
        if self.envs.len() >= self.limits.max_envs {
            return Err(RpcError::limit(self.limits.max_envs, self.envs.len()));
        }
        Ok(())
    }

    fn remove_env(&mut self, env_id: u64) {
        self.envs.remove(&env_id);
        self.snapshots
            .retain(|_, reference| reference.env_id != env_id);
    }

    fn env_close(&mut self, params: &Value) -> Result<Value, RpcError> {
        let env_id = required_u64(as_object(params)?, "env_id")?;
        let snapshots_released = self.slot(env_id)?.store.len();
        self.remove_env(env_id);
        Ok(json!({
            "env_id": env_id,
            "closed": true,
            "snapshots_released": snapshots_released,
            "env_count": self.envs.len(),
        }))
    }

    fn env_list(&self, params: &Value) -> Result<Value, RpcError> {
        if !params.is_null() {
            as_object(params)?;
        }
        let mut envs = Vec::with_capacity(self.envs.len());
        for env_id in self.envs.keys() {
            let slot = self.slot(*env_id)?;
            envs.push(json!({
                "env_id": env_id,
                "env_type": slot.env.kind_enum().label(),
                "tick": slot.env.tick(),
                "done": slot.env.is_done(),
                "snapshots": slot.store.len(),
                "snapshot_bytes": slot.store.total_bytes(),
            }));
        }
        Ok(json!({"count": envs.len(), "envs": envs}))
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
        let step = self.validate_step(map, true)?;
        self.step_env(step.env_id, &step.action, step.ticks)
    }

    fn validate_step(
        &self,
        map: &Map<String, Value>,
        single: bool,
    ) -> Result<ValidatedStep, RpcError> {
        let env_id = required_u64(map, "env_id")?;
        let slot = self.slot(env_id)?;
        let action = map
            .get("action")
            .and_then(Value::as_array)
            .ok_or_else(|| RpcError::invalid_params("`action` must be an array"))?;
        if slot.env.is_done() {
            return Err(RpcError::new(-32005, "episode finished; call env/reset")
                .with_data(json!({"env_id": env_id, "tick": slot.env.tick()})));
        }
        let ticks = optional_u64(map, "ticks")?.unwrap_or(1);
        if ticks == 0 {
            return Err(RpcError::invalid_params("ticks must be >= 1")
                .with_data(json!({"expected": ">= 1", "got": ticks})));
        }
        if single && ticks > self.limits.max_ticks_per_request {
            return Err(RpcError::limit(self.limits.max_ticks_per_request, ticks));
        }
        let expected = slot.env.action_spec().dim;
        if action.len() != expected {
            return Err(RpcError::invalid_params("action length mismatch")
                .with_data(json!({"expected": expected, "got": action.len()})));
        }
        Ok(ValidatedStep {
            env_id,
            action: action
                .iter()
                .enumerate()
                .map(|(index, value)| action_number(value, index))
                .collect::<Result<_, _>>()?,
            ticks,
        })
    }

    fn step_env(&mut self, env_id: u64, action: &[f32], ticks: u64) -> Result<Value, RpcError> {
        let started = Instant::now();
        let max_events = self.limits.max_events;
        let (response, elapsed, executed) = {
            let slot = self.slot_mut(env_id)?;
            let mut reward = 0.0f32;
            let mut per_agent = slot
                .env
                .agent_rewards()
                .map(|rewards| vec![0.0f32; rewards.len()]);
            let mut events = Vec::new();
            let mut events_truncated = false;
            let mut outcome = None;
            let mut executed = 0u64;
            for _ in 0..ticks {
                // Intermediate ticks skip the canonical hash; the response carries
                // the hash of the final state, computed once after the loop.
                let step = slot.env.advance(action)?;
                reward += step.reward;
                if let (Some(sums), Some(rewards)) = (per_agent.as_mut(), slot.env.agent_rewards())
                {
                    for (sum, reward) in sums.iter_mut().zip(rewards) {
                        *sum += *reward;
                    }
                }
                for event in slot.env.events() {
                    if events.len() >= max_events {
                        events_truncated = true;
                        break;
                    }
                    let mut event = serde_json::to_value(event)
                        .map_err(|error| RpcError::internal(error.to_string()))?;
                    if let Some(event) = event.as_object_mut() {
                        event.insert("tick".to_string(), json!(step.tick));
                    }
                    events.push(event);
                }
                executed += 1;
                let terminal = step.terminated || step.truncated;
                outcome = Some(step);
                if terminal {
                    break;
                }
            }
            let world_hash = slot.env.world_hash();
            let elapsed = started.elapsed().as_micros();
            slot.steps = slot.steps.saturating_add(executed);
            slot.micros += elapsed;
            let outcome = outcome.ok_or_else(|| RpcError::internal("step produced no outcome"))?;
            let mut response = json!({
                "env_id": env_id,
                "tick": outcome.tick,
                "ticks_executed": executed,
                "observation": slot.env.observation(),
                "reward": reward,
                "terminated": outcome.terminated,
                "truncated": outcome.truncated,
                "world_hash": world_hash.to_hex(),
                "events": events,
                "events_truncated": events_truncated,
            });
            if let (Some(rewards), Some(response)) = (per_agent, response.as_object_mut()) {
                response.insert("per_agent".to_string(), json!({"rewards": rewards}));
            }
            (response, elapsed, executed)
        };
        self.total_steps = self.total_steps.saturating_add(executed);
        self.total_micros += elapsed;
        Ok(response)
    }

    fn env_step_batch(&mut self, params: &Value) -> Result<Value, RpcError> {
        let requests = params
            .as_array()
            .or_else(|| params.get("batch").and_then(Value::as_array))
            .or_else(|| params.get("requests").and_then(Value::as_array))
            .ok_or_else(|| {
                RpcError::invalid_params("batch must be an array of {env_id, action, ticks?}")
            })?;
        if requests.len() > self.limits.max_batch_len {
            return Err(RpcError::limit(self.limits.max_batch_len, requests.len()));
        }
        let mut validated = Vec::with_capacity(requests.len());
        let mut seen = BTreeSet::new();
        let mut total_ticks = 0u64;
        for request in requests {
            let step = self.validate_step(as_object(request)?, false)?;
            if !seen.insert(step.env_id) {
                return Err(RpcError::invalid_params("duplicate env_id in batch")
                    .with_data(json!({"env_id": step.env_id})));
            }
            total_ticks = total_ticks.saturating_add(step.ticks);
            validated.push(step);
        }
        if total_ticks > self.limits.max_ticks_per_request {
            return Err(RpcError::limit(
                self.limits.max_ticks_per_request,
                total_ticks,
            ));
        }
        let mut results = Vec::with_capacity(validated.len());
        for step in validated {
            results.push(self.step_env(step.env_id, &step.action, step.ticks)?);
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
        let sealed = self.slot_mut(env_id)?.env.snapshot()?;
        let snapshot = WorldSnapshot::decode(&sealed)?;
        let current = self.snapshot_bytes();
        if snapshot.payload.len() > self.limits.snapshot_byte_budget.saturating_sub(current) {
            return Err(RpcError::limit(self.limits.snapshot_byte_budget, current));
        }
        let tick = snapshot.tick;
        let world_hash = snapshot.world_hash;
        let bytes = sealed.len();
        let local_id = self.slot_mut(env_id)?.store.create(snapshot);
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

    fn snapshot_bytes(&self) -> usize {
        self.envs
            .values()
            .map(|slot| slot.store.total_bytes())
            .sum()
    }

    fn snapshot_list(&self, params: &Value) -> Result<Value, RpcError> {
        let only = match params {
            Value::Null => None,
            other => optional_u64(as_object(other)?, "env_id")?,
        };
        if let Some(env_id) = only {
            let _ = self.slot(env_id)?;
        }
        let mut snapshots = Vec::new();
        let mut total_bytes = 0usize;
        for (snapshot_id, reference) in &self.snapshots {
            if only.is_some_and(|env_id| env_id != reference.env_id) {
                continue;
            }
            let slot = self.slot(reference.env_id)?;
            let snapshot = slot
                .store
                .get(reference.local_id)
                .ok_or_else(|| RpcError::snapshot_not_found(*snapshot_id))?;
            total_bytes += snapshot.bytes;
            snapshots.push(json!({
                "snapshot_id": snapshot_id,
                "env_id": reference.env_id,
                "tick": snapshot.tick,
                "bytes": snapshot.bytes,
                "world_hash": snapshot.world_hash.to_hex(),
            }));
        }
        Ok(json!({"count": snapshots.len(), "total_bytes": total_bytes, "snapshots": snapshots}))
    }

    fn snapshot_delete(&mut self, params: &Value) -> Result<Value, RpcError> {
        let snapshot_id = required_u64(as_object(params)?, "snapshot_id")?;
        let reference = *self
            .snapshots
            .get(&snapshot_id)
            .ok_or_else(|| RpcError::snapshot_not_found(snapshot_id))?;
        let slot = self.slot_mut(reference.env_id)?;
        let bytes = slot
            .store
            .get(reference.local_id)
            .ok_or_else(|| RpcError::snapshot_not_found(snapshot_id))?
            .bytes;
        if !slot.store.evict(reference.local_id) {
            return Err(RpcError::snapshot_not_found(snapshot_id));
        }
        self.snapshots.remove(&snapshot_id);
        Ok(json!({
            "snapshot_id": snapshot_id,
            "env_id": reference.env_id,
            "deleted": true,
            "bytes_released": bytes,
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
        self.check_env_capacity()?;
        let bytes = {
            let slot = self.slot(reference.env_id)?;
            let snapshot = slot
                .store
                .restore_payload(reference.local_id)
                .ok_or_else(|| RpcError::snapshot_not_found(snapshot_id))?;
            snapshot.encode()?
        };
        self.touched_env.set(None);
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
            self.touched_env.set(Some(*env_id));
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
            "limits": self.limits.to_value(),
            "snapshot_bytes": self.snapshot_bytes(),
            "snapshot_count": self.snapshots.len(),
            "total_steps": self.total_steps,
            "avg_step_micros": if self.total_steps == 0 { 0.0 } else { self.total_micros as f64 / self.total_steps as f64 },
            "envs": per_env,
        }))
    }

    fn slot(&self, env_id: u64) -> Result<&EnvSlot, RpcError> {
        let slot = self
            .envs
            .get(&env_id)
            .ok_or_else(|| RpcError::env_not_found(env_id))?;
        self.touched_env.set(Some(env_id));
        Ok(slot)
    }

    fn slot_mut(&mut self, env_id: u64) -> Result<&mut EnvSlot, RpcError> {
        let slot = self
            .envs
            .get_mut(&env_id)
            .ok_or_else(|| RpcError::env_not_found(env_id))?;
        self.touched_env.set(Some(env_id));
        Ok(slot)
    }
}

/// Runs the stdio server. Returns a process exit code.
pub fn run_stdio() -> i32 {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut server = EngineServer::new();
    serve(&mut server, stdin.lock(), stdout.lock())
}

/// Serves bounded newline-delimited requests, continuing after malformed lines.
pub fn serve<R: BufRead, W: Write>(server: &mut EngineServer, mut reader: R, mut writer: W) -> i32 {
    let limit = server.limits.max_line_bytes;
    let mut line = Vec::with_capacity(limit.min(8_192));
    let mut oversized = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                eprintln!("engine-server: stdin error: {error}");
                return 1;
            }
        };
        let eof = available.is_empty();
        if eof && line.is_empty() && !oversized {
            break;
        }
        if !eof {
            let newline = available.iter().position(|byte| *byte == b'\n');
            let count = newline.unwrap_or(available.len());
            if !oversized {
                if count > limit.saturating_sub(line.len()) {
                    oversized = true;
                    line.clear();
                } else {
                    line.extend_from_slice(&available[..count]);
                }
            }
            reader.consume(count + usize::from(newline.is_some()));
            if newline.is_none() {
                continue;
            }
        }
        let response = if oversized {
            Some(error_response(
                Value::Null,
                RpcError::invalid_request("request line exceeds byte limit")
                    .with_data(json!({"limit": limit})),
            ))
        } else {
            match std::str::from_utf8(&line) {
                Ok(line) => server.handle_line(line),
                Err(error) => Some(error_response(
                    Value::Null,
                    RpcError::parse(error.to_string()),
                )),
            }
        };
        line.clear();
        oversized = false;
        if let Some(response) = response {
            if writeln!(writer, "{response}").is_err() || writer.flush().is_err() {
                return 1;
            }
        }
        if eof {
            break;
        }
    }
    if writer.flush().is_err() {
        return 1;
    }
    0
}

fn error_response(id: Value, error: RpcError) -> String {
    json!({"jsonrpc": "2.0", "id": id, "error": error.to_value()}).to_string()
}

fn tools() -> &'static [(&'static str, &'static str)] {
    &[
        ("engine_info", "engine/info"),
        ("env_create", "env/create"),
        ("env_close", "env/close"),
        ("env_list", "env/list"),
        ("env_reset", "env/reset"),
        ("env_step", "env/step"),
        ("env_step_batch", "env/step_batch"),
        ("world_query", "world/query"),
        ("world_hash", "world/hash"),
        ("snapshot_create", "snapshot/create"),
        ("snapshot_restore", "snapshot/restore"),
        ("snapshot_fork", "snapshot/fork"),
        ("snapshot_list", "snapshot/list"),
        ("snapshot_delete", "snapshot/delete"),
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

fn config_error(key: &str, expected: &str, got: &Value) -> RpcError {
    RpcError::invalid_params(format!("`{key}` must be {expected}"))
        .with_data(json!({"key": key, "expected": expected, "got": got}))
}

fn config_keys(map: &Map<String, Value>, allowed: &[&str]) -> Result<(), RpcError> {
    let mut allowed = allowed.to_vec();
    allowed.sort_unstable();
    let mut unknown: Vec<_> = map
        .keys()
        .filter(|key| !allowed.contains(&key.as_str()))
        .cloned()
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        return Err(RpcError::invalid_params(format!(
            "unknown config keys; allowed keys: {}",
            allowed.join(", ")
        ))
        .with_data(json!({"unknown": unknown, "allowed": allowed})));
    }
    Ok(())
}

fn config_int(
    map: &Map<String, Value>,
    key: &str,
    min: u64,
    max: u64,
) -> Result<Option<u64>, RpcError> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    let expected = format!("integer in [{min}, {max}]");
    let number = value.as_u64().or_else(|| {
        value
            .as_f64()
            .filter(|number| {
                number.is_finite()
                    && *number >= 0.0
                    && number.fract() == 0.0
                    && *number < u64::MAX as f64
            })
            .map(|number| number as u64)
    });
    number
        .filter(|number| *number >= min && *number <= max)
        .map(Some)
        .ok_or_else(|| config_error(key, &expected, value))
}

fn config_float(
    map: &Map<String, Value>,
    key: &str,
    min: f64,
    inclusive: bool,
) -> Result<Option<f32>, RpcError> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    let expected = format!(
        "normal f32{} in {}{min}, 10000]",
        if inclusive && min == 0.0 {
            " or zero"
        } else {
            ""
        },
        if inclusive { "[" } else { "(" }
    );
    let number = value
        .as_f64()
        .filter(|number| {
            let cast = *number as f32;
            number.is_finite()
                && *number <= 10_000.0
                && (if inclusive {
                    *number >= min
                } else {
                    *number > min
                })
                && (cast.is_normal() || (inclusive && min == 0.0 && *number == 0.0))
        })
        .ok_or_else(|| config_error(key, &expected, value))?;
    Ok(Some(number as f32))
}

fn action_number(value: &Value, index: usize) -> Result<f32, RpcError> {
    value
        .as_f64()
        .map(|number| number as f32)
        .filter(|number| number.is_finite())
        .ok_or_else(|| {
            RpcError::invalid_params(format!("action[{index}] must be a finite f32"))
                .with_data(json!({"expected": "finite f32", "got": value, "index": index}))
        })
}

fn f32_array(value: &Value) -> Result<Vec<f32>, RpcError> {
    let array = value
        .as_array()
        .ok_or_else(|| RpcError::invalid_params("action must be an array of numbers"))?;
    array
        .iter()
        .enumerate()
        .map(|(index, value)| action_number(value, index))
        .collect()
}

fn parse_arena_config(value: &Value) -> Result<ArenaConfig, RpcError> {
    let mut config = ArenaConfig::default();
    if value.is_null() {
        return Ok(config);
    }
    let map = value
        .as_object()
        .ok_or_else(|| config_error("config", "object", value))?;
    config_keys(
        map,
        &[
            "arena_half_extent",
            "wall_height",
            "wall_thickness",
            "num_static_obstacles",
            "num_dynamic_obstacles",
            "max_episode_ticks",
            "lidar_rays",
            "lidar_max_distance",
            "agent_radius",
            "agent_half_height",
            "goal_radius",
        ],
    )?;
    if let Some(number) = config_float(map, "arena_half_extent", 4.0, true)? {
        config.arena_half_extent = number;
    }
    if let Some(number) = config_float(map, "wall_height", 0.0, false)? {
        config.wall_height = number;
    }
    if let Some(number) = config_float(map, "wall_thickness", 0.0, false)? {
        config.wall_thickness = number;
    }
    if let Some(number) = config_int(map, "num_static_obstacles", 0, 4_000)? {
        config.num_static_obstacles = number as usize;
    }
    if let Some(number) = config_int(map, "num_dynamic_obstacles", 0, 64)? {
        config.num_dynamic_obstacles = number as usize;
    }
    if let Some(number) = config_int(map, "max_episode_ticks", 1, u64::MAX)? {
        config.max_episode_ticks = number;
    }
    if let Some(number) = config_int(map, "lidar_rays", 4, 128)? {
        if !number.is_multiple_of(2) {
            return Err(config_error(
                "lidar_rays",
                "even integer in [4, 128]",
                &json!(number),
            ));
        }
        config.lidar_rays = number as usize;
    }
    if let Some(number) = config_float(map, "lidar_max_distance", 0.0, false)? {
        config.lidar_max_distance = number;
    }
    if let Some(number) = config_float(map, "agent_radius", 0.0, false)? {
        config.agent_radius = number;
    }
    if let Some(number) = config_float(map, "agent_half_height", 0.0, false)? {
        config.agent_half_height = number;
    }
    if let Some(number) = config_float(map, "goal_radius", 0.0, false)? {
        config.goal_radius = number;
    }
    if config.arena_half_extent <= config.wall_thickness + config.agent_radius {
        return Err(config_error(
            "arena_half_extent",
            "> wall_thickness + agent_radius",
            &json!(config.arena_half_extent),
        ));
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
        .ok_or_else(|| config_error("config", "object", value))?;
    config_keys(
        map,
        &[
            "num_agents",
            "num_resources",
            "arena_half_extent",
            "max_episode_ticks",
            "target_deposits",
            "agent_radius",
            "agent_half_height",
            "resource_radius",
            "pickup_margin",
            "dropoff_radius",
        ],
    )?;
    if let Some(number) = config_int(map, "num_agents", 2, 8)? {
        config.num_agents = number as usize;
    }
    if let Some(number) = config_int(map, "num_resources", 2, 64)? {
        config.num_resources = number as usize;
    }
    if let Some(number) = config_float(map, "arena_half_extent", 5.0, true)? {
        config.arena_half_extent = number;
    }
    if let Some(number) = config_int(map, "max_episode_ticks", 1, u64::MAX)? {
        config.max_episode_ticks = number;
    }
    if let Some(number) = config_int(map, "target_deposits", 1, u64::MAX)? {
        config.target_deposits = u32::try_from(number).map_err(|_| {
            config_error(
                "target_deposits",
                "integer in [1, 4294967295]",
                &json!(number),
            )
        })?;
    }
    if let Some(number) = config_float(map, "agent_radius", 0.0, false)? {
        config.agent_radius = number;
    }
    if let Some(number) = config_float(map, "agent_half_height", 0.0, false)? {
        config.agent_half_height = number;
    }
    if let Some(number) = config_float(map, "resource_radius", 0.0, false)? {
        config.resource_radius = number;
    }
    if let Some(number) = config_float(map, "pickup_margin", 0.0, true)? {
        config.pickup_margin = number;
    }
    if let Some(number) = config_float(map, "dropoff_radius", 0.0, false)? {
        config.dropoff_radius = number;
    }
    if config.dropoff_radius <= config.agent_radius {
        return Err(config_error(
            "dropoff_radius",
            "> agent_radius and <= 10000",
            &json!(config.dropoff_radius),
        ));
    }
    if config.arena_half_extent <= config.dropoff_radius + 1.0 {
        return Err(config_error(
            "arena_half_extent",
            "> dropoff_radius + 1",
            &json!(config.arena_half_extent),
        ));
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

    fn p1_rpc(server: &mut EngineServer, method: &str, params: Value) -> Value {
        call(
            server,
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
        )
    }

    fn p1_ok(server: &mut EngineServer, method: &str, params: Value) -> Value {
        let response = p1_rpc(server, method, params);
        assert!(response.get("error").is_none(), "{response}");
        response["result"].clone()
    }

    fn p1_arena(server: &mut EngineServer, seed: u64) -> Value {
        p1_ok(
            server,
            "env/create",
            json!({"env_type": "physics_arena_3d", "seed": seed}),
        )
    }

    #[test]
    fn step_batch_is_all_or_nothing() {
        let mut server = EngineServer::new();
        let created = p1_arena(&mut server, 1);
        let env_id = created["env_id"].as_u64().unwrap();
        let response = p1_rpc(
            &mut server,
            "env/step_batch",
            json!([
                {"env_id": env_id, "action": [1, 0, 0], "ticks": 1},
                {"env_id": 999, "action": [0, 0, 0]}
            ]),
        );
        assert_eq!(response["error"]["code"], -32002);
        let hash = p1_ok(&mut server, "world/hash", json!({"env_id": env_id}));
        assert_eq!(hash["tick"], 0);
        assert_eq!(hash["world_hash"], created["world_hash"]);
        let duplicate = p1_rpc(
            &mut server,
            "env/step_batch",
            json!({"requests": [
                {"env_id": env_id, "action": [1, 0, 0]},
                {"env_id": env_id, "action": [0, 0, 0]}
            ]}),
        );
        assert_eq!(duplicate["error"]["code"], -32602);
        assert_eq!(
            p1_ok(&mut server, "world/hash", json!({"env_id": env_id}))["tick"],
            0
        );
        assert_eq!(
            p1_ok(&mut server, "env/step_batch", json!([])),
            json!({"results": []})
        );
        println!("atomic batch rejected missing and duplicate env; tick=0; hash unchanged");
    }

    #[test]
    fn step_batch_tick_budget_rejects_fast() {
        let mut server = EngineServer::new();
        let mut batch = Vec::new();
        for seed in 1..=20 {
            let created = p1_arena(&mut server, seed);
            batch.push(json!({"env_id": created["env_id"], "action": [0, 0, 0], "ticks": 100_000}));
        }
        let request =
            json!({"jsonrpc": "2.0", "id": 1, "method": "env/step_batch", "params": batch})
                .to_string();
        let started = Instant::now();
        let line = server.handle_line(&request).unwrap();
        let elapsed = started.elapsed();
        let response: Value = serde_json::from_str(&line).unwrap();
        println!(
            "20 x 100000 tick budget rejection elapsed_us={}",
            elapsed.as_micros()
        );
        assert!(
            elapsed < std::time::Duration::from_millis(10),
            "{elapsed:?}"
        );
        assert_eq!(response["error"]["code"], -32004);
        assert_eq!(
            response["error"]["data"],
            json!({"limit": 100_000, "current": 2_000_000})
        );
        let list = p1_ok(&mut server, "env/list", json!({}));
        assert_eq!(list["count"], 20);
        for env in list["envs"].as_array().unwrap() {
            assert_eq!(env["tick"], 0);
        }
    }

    fn p1_event_equivalence(ticks: u64) -> (usize, usize) {
        let mut total_events = 0;
        let mut last_tick_events = 0;
        for seed in 1..=20 {
            let mut server = EngineServer::new();
            let a = p1_arena(&mut server, seed)["env_id"].as_u64().unwrap();
            let b = p1_arena(&mut server, seed)["env_id"].as_u64().unwrap();
            let stepped = p1_ok(
                &mut server,
                "env/step",
                json!({"env_id": a, "action": [1.0, 0.3, 0.2], "ticks": ticks}),
            );
            let executed = stepped["ticks_executed"].as_u64().unwrap();
            let mut events = Vec::new();
            let mut last = Value::Null;
            for _ in 0..executed {
                last = p1_ok(
                    &mut server,
                    "env/step",
                    json!({"env_id": b, "action": [1.0, 0.3, 0.2], "ticks": 1}),
                );
                assert_eq!(last["events_truncated"], false);
                for event in last["events"].as_array().unwrap() {
                    assert_eq!(event["tick"], last["tick"], "seed {seed}: event stamp");
                    if event["type"] == "episode_ended" {
                        let original = server
                            .slot(b)
                            .unwrap()
                            .env
                            .events()
                            .iter()
                            .find_map(|event| {
                                if let engine_core::SimEvent::EpisodeEnded { tick, .. } = event {
                                    Some(*tick)
                                } else {
                                    None
                                }
                            })
                            .unwrap();
                        assert_eq!(event["tick"], original);
                    }
                    events.push(event.clone());
                }
                if last["terminated"] == true || last["truncated"] == true {
                    break;
                }
            }
            assert_eq!(stepped["events"], json!(events), "seed {seed}");
            assert_eq!(stepped["events_truncated"], false);
            assert_eq!(stepped["tick"], last["tick"]);
            assert_eq!(stepped["world_hash"], last["world_hash"]);
            total_events += events.len();
            last_tick_events += last["events"].as_array().unwrap().len();
        }
        (total_events, last_tick_events)
    }

    #[test]
    fn multi_tick_step_keeps_every_event() {
        let (mut x, mut y) = p1_event_equivalence(120);
        let mut ticks = 120;
        if x <= y {
            (x, y) = p1_event_equivalence(300);
            ticks = 300;
        }
        println!("multi-tick event equivalence seeds=20 N={ticks} X={x} Y={y}");
        assert!(x > y, "must observe events before the last executed tick");
        let mut server = EngineServer::new();
        let terminal = p1_ok(
            &mut server,
            "env/create",
            json!({"env_type": "physics_arena_3d", "config": {"max_episode_ticks": 2}}),
        );
        let id = terminal["env_id"].as_u64().unwrap();
        let result = p1_ok(
            &mut server,
            "env/step",
            json!({"env_id": id, "action": [0, 0, 0], "ticks": 5}),
        );
        let event = result["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|event| event["type"] == "episode_ended")
            .unwrap();
        let original_tick = server
            .slot(id)
            .unwrap()
            .env
            .events()
            .iter()
            .find_map(|event| {
                if let engine_core::SimEvent::EpisodeEnded { tick, .. } = event {
                    Some(*tick)
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(original_tick, 2);
        assert_eq!(event["tick"], original_tick);
    }

    /// P2-M2: a multi-tick `env/step` advances every tick without hashing and
    /// hashes the final state once; the digest equals the one that 300 single
    /// ticks end on.
    #[test]
    fn multi_tick_hashes_once() {
        for (env_type, action) in [
            ("physics_arena_3d", vec![0.3, 0.1, -0.2]),
            (
                "multi_agent_forage",
                (0..4)
                    .flat_map(|agent| [0.4 - 0.2 * agent as f32, 0.1, 0.2])
                    .collect(),
            ),
        ] {
            let mut server = EngineServer::new();
            let create = |server: &mut EngineServer| {
                p1_ok(
                    server,
                    "env/create",
                    json!({"env_type": env_type, "seed": 17, "config": {"max_episode_ticks": 100_000}}),
                )["env_id"]
                    .as_u64()
                    .unwrap()
            };
            let batched = create(&mut server);
            let single = create(&mut server);

            let before = engine_envs::world_hash_computations();
            let big = p1_ok(
                &mut server,
                "env/step",
                json!({"env_id": batched, "action": action, "ticks": 300}),
            );
            assert_eq!(
                engine_envs::world_hash_computations() - before,
                1,
                "{env_type}: a 300-tick call must hash exactly once"
            );
            assert_eq!(big["ticks_executed"], 300, "{env_type}");

            let before = engine_envs::world_hash_computations();
            let mut last = Value::Null;
            for _ in 0..300 {
                last = p1_ok(
                    &mut server,
                    "env/step",
                    json!({"env_id": single, "action": action, "ticks": 1}),
                );
            }
            assert_eq!(
                engine_envs::world_hash_computations() - before,
                300,
                "{env_type}: 300 one-tick calls hash once each"
            );
            assert_eq!(big["tick"], 300);
            assert_eq!(big["tick"], last["tick"], "{env_type}");
            assert_eq!(big["world_hash"], last["world_hash"], "{env_type}");
            assert_eq!(big["observation"], last["observation"], "{env_type}");
            let queried = p1_ok(&mut server, "world/hash", json!({"env_id": batched}));
            assert_eq!(queried["world_hash"], big["world_hash"], "{env_type}");
        }
    }

    fn p1_check_rewards(result: &Value, num_agents: usize) -> bool {
        let rewards = result["per_agent"]["rewards"].as_array().unwrap();
        assert_eq!(rewards.len(), num_agents);
        let sum: f64 = rewards.iter().map(|value| value.as_f64().unwrap()).sum();
        let reward = result["reward"].as_f64().unwrap();
        assert!((sum - reward).abs() <= 1e-5, "sum={sum} reward={reward}");
        reward != 0.0
    }

    #[test]
    fn forage_step_reports_per_agent_rewards() {
        let mut server = EngineServer::new();
        let mut nonzero = false;
        for num_agents in [4, 8] {
            let mut params = json!({"env_type": "multi_agent_forage", "seed": 3});
            if num_agents == 8 {
                params["config"] = json!({"num_agents": 8});
            }
            let created = p1_ok(&mut server, "env/create", params);
            let env_id = created["env_id"].as_u64().unwrap();
            for index in 0..24 {
                let action: Vec<f32> = (0..num_agents)
                    .flat_map(|agent| {
                        let sign = if agent % 2 == 0 { 1.0 } else { -1.0 };
                        [sign, if index < 12 { 0.3 } else { -0.3 }, 0.2]
                    })
                    .collect();
                let stepped = p1_ok(
                    &mut server,
                    "env/step",
                    json!({"env_id": env_id, "action": action, "ticks": if index % 3 == 0 { 1 } else { 30 }}),
                );
                nonzero |= p1_check_rewards(&stepped, num_agents);
                if stepped["terminated"] == true || stepped["truncated"] == true {
                    p1_ok(
                        &mut server,
                        "env/reset",
                        json!({"env_id": env_id, "seed": 3}),
                    );
                }
            }
            let batch = p1_ok(
                &mut server,
                "env/step_batch",
                json!({"batch": [{"env_id": env_id, "action": vec![0.2; num_agents * 3], "ticks": 30}]}),
            );
            nonzero |= p1_check_rewards(&batch["results"][0], num_agents);
        }
        let arena = p1_arena(&mut server, 1)["env_id"].as_u64().unwrap();
        let result = p1_ok(
            &mut server,
            "env/step",
            json!({"env_id": arena, "action": [1, 0, 0]}),
        );
        assert!(result.get("per_agent").is_none());
        let batch = p1_ok(
            &mut server,
            "env/step_batch",
            json!([{"env_id": arena, "action": [0, 0, 0]}]),
        );
        assert!(batch["results"][0].get("per_agent").is_none());
        println!("forage reward dimensions=4,8; sum tolerance=1e-5; observed_nonzero={nonzero}");
        assert!(nonzero);
    }

    #[test]
    fn typed_config_and_action_errors() {
        let mut server = EngineServer::new();
        let unknown = p1_rpc(
            &mut server,
            "env/create",
            json!({"env_type": "multi_agent_forage", "config": {"num_agent": 8}}),
        );
        assert_eq!(unknown["error"]["code"], -32602);
        assert!(unknown["error"]["message"]
            .as_str()
            .unwrap()
            .contains("num_agents"));
        assert!(unknown["error"]["data"]["allowed"]
            .as_array()
            .unwrap()
            .contains(&json!("num_agents")));
        assert_eq!(unknown["error"]["data"]["unknown"], json!(["num_agent"]));
        let allowed = unknown["error"]["data"]["allowed"].as_array().unwrap();
        assert!(allowed
            .windows(2)
            .all(|pair| pair[0].as_str() <= pair[1].as_str()));
        let arena_unknown = p1_rpc(
            &mut server,
            "env/create",
            json!({"env_type": "physics_arena_3d", "config": {"wall_heigt": 8}}),
        );
        assert_eq!(arena_unknown["error"]["code"], -32602);
        assert_eq!(
            arena_unknown["error"]["data"]["unknown"],
            json!(["wall_heigt"])
        );
        let created = p1_arena(&mut server, 1);
        let id = created["env_id"].as_u64().unwrap();
        let shape = p1_rpc(
            &mut server,
            "env/step",
            json!({"env_id": id, "action": [0, 0]}),
        );
        assert_eq!(shape["error"]["code"], -32602);
        assert_eq!(shape["error"]["data"], json!({"expected": 3, "got": 2}));
        let huge = p1_rpc(
            &mut server,
            "env/step",
            json!({"env_id": id, "action": [1e300, 0, 0]}),
        );
        assert_eq!(huge["error"]["code"], -32602);
        assert_eq!(
            huge["error"]["data"],
            json!({"expected": "finite f32", "got": 1e300, "index": 0})
        );
        let deposits = p1_rpc(
            &mut server,
            "env/create",
            json!({"env_type": "multi_agent_forage", "config": {"target_deposits": 4_294_967_296u64}}),
        );
        assert_eq!(deposits["error"]["code"], -32602);
        assert_eq!(deposits["error"]["data"]["key"], "target_deposits");
        for env_type in ["physics_arena_3d", "multi_agent_forage"] {
            let invalid = p1_rpc(
                &mut server,
                "env/create",
                json!({"env_type": env_type, "config": false}),
            );
            assert_eq!(invalid["error"]["code"], -32602);
            assert_eq!(
                invalid["error"]["data"],
                json!({"key": "config", "expected": "object", "got": false})
            );
            let integral = p1_ok(
                &mut server,
                "env/create",
                json!({"env_type": env_type, "config": {"max_episode_ticks": 2.0}}),
            );
            assert_eq!(integral["tick"], 0);
            for half_height in [0.0, -1.0] {
                let response = p1_rpc(
                    &mut server,
                    "env/create",
                    json!({"env_type": env_type, "config": {"agent_half_height": half_height}}),
                );
                assert_eq!(response["error"]["code"], -32602);
                assert_eq!(response["error"]["data"]["key"], "agent_half_height");
                assert_eq!(response["error"]["data"]["got"], half_height);
                assert!(response["error"]["data"]["expected"].is_string());
            }
        }
        let zero = p1_rpc(
            &mut server,
            "env/step",
            json!({"env_id": id, "action": [0, 0, 0], "ticks": 0}),
        );
        assert_eq!(zero["error"]["code"], -32602);
        assert_eq!(zero["error"]["data"], json!({"expected": ">= 1", "got": 0}));
        let terminal = p1_ok(
            &mut server,
            "env/create",
            json!({"env_type": "physics_arena_3d", "config": {"max_episode_ticks": 2}}),
        )["env_id"]
            .as_u64()
            .unwrap();
        p1_ok(
            &mut server,
            "env/step",
            json!({"env_id": terminal, "action": [0, 0, 0], "ticks": 5}),
        );
        for (method, params) in [
            ("env/step", json!({"env_id": terminal, "action": [0, 0, 0]})),
            (
                "env/step_batch",
                json!([{"env_id": terminal, "action": [0, 0, 0]}]),
            ),
        ] {
            let response = p1_rpc(&mut server, method, params);
            assert_eq!(response["error"]["code"], -32005);
            assert_eq!(
                response["error"]["data"],
                json!({"env_id": terminal, "tick": 2})
            );
        }
        for config in [
            ArenaConfig {
                arena_half_extent: 1e20,
                ..ArenaConfig::default()
            },
            ArenaConfig {
                agent_half_height: 0.0,
                ..ArenaConfig::default()
            },
        ] {
            assert!(matches!(
                PhysicsArena::new(config),
                Err(engine_core::EnvError::Config(_))
            ));
        }
        for config in [
            ForageConfig {
                arena_half_extent: 1e20,
                ..ForageConfig::default()
            },
            ForageConfig {
                agent_half_height: 0.0,
                ..ForageConfig::default()
            },
        ] {
            assert!(matches!(
                MultiAgentForage::new(config),
                Err(engine_core::EnvError::Config(_))
            ));
        }
        let shape = RpcError::from(engine_core::EnvError::ActionShape {
            expected: 3,
            got: 2,
        });
        assert_eq!(shape.code, -32602);
        assert_eq!(shape.data, Some(json!({"expected": 3, "got": 2})));
        let finite = RpcError::from(engine_core::EnvError::NonFiniteAction { index: 1 });
        assert_eq!(finite.code, -32602);
        assert_eq!(
            finite.data,
            Some(json!({"expected": "finite f32", "got": "non-finite", "index": 1}))
        );
        let config = RpcError::from(engine_core::EnvError::Config("valid config".to_string()));
        assert_eq!(config.code, -32602);
        assert_eq!(
            config.data,
            Some(json!({"expected": "valid config", "got": null}))
        );
        println!("typed config/action errors: expected_dim=3 got_dim=2; terminal tick=2");
    }

    #[test]
    fn jsonrpc_version_and_ids_are_enforced() {
        let mut server = EngineServer::new();
        for request in [
            json!({"jsonrpc": "1.0", "id": "version", "method": "engine/info"}),
            json!({"id": "version", "method": "engine/info"}),
        ] {
            let response = call(&mut server, request);
            assert_eq!(response["error"]["code"], -32600);
            assert_eq!(response["id"], "version");
        }
        let before = p1_ok(&mut server, "env/list", json!({}))["count"].clone();
        let response = call(
            &mut server,
            json!({"jsonrpc": "2.0", "method": "env/create", "params": {"env_type": "physics_arena_3d"}}),
        );
        assert_eq!(response["error"]["code"], -32600);
        assert_eq!(response["id"], Value::Null);
        assert_eq!(response["error"]["data"], json!({"method": "env/create"}));
        assert_eq!(p1_ok(&mut server, "env/list", json!({}))["count"], before);
        assert!(server
            .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none());
        println!("version errors=2; id-less create dispatched=0");
    }

    #[test]
    fn limits_return_32004_and_metrics_report_them() {
        let mut server = EngineServer::with_limits(ServerLimits {
            max_envs: 2,
            max_batch_len: 1,
            ..ServerLimits::default()
        });
        let a = p1_arena(&mut server, 1)["env_id"].as_u64().unwrap();
        p1_arena(&mut server, 2);
        let snapshot = p1_ok(&mut server, "snapshot/create", json!({"env_id": a}));
        for (method, params) in [
            ("env/create", json!({"env_type": "physics_arena_3d"})),
            (
                "snapshot/fork",
                json!({"snapshot_id": snapshot["snapshot_id"]}),
            ),
        ] {
            let response = p1_rpc(&mut server, method, params);
            assert_eq!(response["error"]["code"], -32004);
            assert_eq!(response["error"]["data"], json!({"limit": 2, "current": 2}));
        }
        let over_ticks = p1_rpc(
            &mut server,
            "env/step",
            json!({"env_id": a, "action": [0, 0, 0], "ticks": 100_001}),
        );
        assert_eq!(over_ticks["error"]["code"], -32004);
        assert_eq!(
            over_ticks["error"]["data"],
            json!({"limit": 100_000, "current": 100_001})
        );
        let over_batch = p1_rpc(&mut server, "env/step_batch", json!([{}, {}]));
        assert_eq!(over_batch["error"]["code"], -32004);
        assert_eq!(
            over_batch["error"]["data"],
            json!({"limit": 1, "current": 2})
        );
        let payload_bytes = p1_ok(&mut server, "snapshot/list", json!({}))["total_bytes"]
            .as_u64()
            .unwrap() as usize;
        let mut limited = EngineServer::with_limits(ServerLimits {
            snapshot_byte_budget: payload_bytes,
            ..ServerLimits::default()
        });
        let id = p1_arena(&mut limited, 1)["env_id"].as_u64().unwrap();
        p1_ok(&mut limited, "snapshot/create", json!({"env_id": id}));
        let rejected = p1_rpc(&mut limited, "snapshot/create", json!({"env_id": id}));
        assert_eq!(rejected["error"]["code"], -32004);
        assert_eq!(
            rejected["error"]["data"],
            json!({"limit": payload_bytes, "current": payload_bytes})
        );
        let metrics = p1_ok(&mut limited, "env/metrics", json!({}));
        assert_eq!(
            metrics["limits"],
            json!({"max_envs": 1024, "snapshot_byte_budget": payload_bytes, "max_ticks_per_request": 100_000, "max_batch_len": 1024, "max_events": 4096, "max_line_bytes": 16_777_216})
        );
        assert_eq!(metrics["snapshot_bytes"], payload_bytes);
        assert_eq!(metrics["snapshot_count"], 1);
        println!("snapshot budget={payload_bytes} bytes; snapshot_count=1; env cap=2");
    }

    #[test]
    fn close_list_and_snapshot_delete_round_trip() {
        let mut server = EngineServer::new();
        let a = p1_arena(&mut server, 1)["env_id"].as_u64().unwrap();
        let b = p1_arena(&mut server, 2)["env_id"].as_u64().unwrap();
        let first = p1_ok(&mut server, "snapshot/create", json!({"env_id": a}));
        let second = p1_ok(&mut server, "snapshot/create", json!({"env_id": b}));
        let third = p1_ok(&mut server, "snapshot/create", json!({"env_id": a}));
        let list = p1_ok(&mut server, "env/list", json!({}));
        assert_eq!(list["count"], 2);
        assert_eq!(list["envs"][0]["env_id"], a);
        assert_eq!(list["envs"][1]["env_id"], b);
        assert_eq!(list["envs"][0]["env_type"], "physics_arena_3d");
        assert_eq!(list["envs"][0]["tick"], 0);
        assert_eq!(list["envs"][0]["done"], false);
        assert_eq!(list["envs"][0]["snapshots"], 2);
        let snapshots = p1_ok(&mut server, "snapshot/list", json!({}));
        assert_eq!(snapshots["count"], 3);
        assert_eq!(
            snapshots["snapshots"][0]["snapshot_id"],
            first["snapshot_id"]
        );
        assert_eq!(
            snapshots["snapshots"][1]["snapshot_id"],
            second["snapshot_id"]
        );
        assert_eq!(
            snapshots["snapshots"][2]["snapshot_id"],
            third["snapshot_id"]
        );
        let bytes: u64 = snapshots["snapshots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["bytes"].as_u64().unwrap())
            .sum();
        assert_eq!(snapshots["total_bytes"], bytes);
        let filtered = p1_ok(&mut server, "snapshot/list", json!({"env_id": a}));
        assert_eq!(filtered["count"], 2);
        assert_eq!(filtered["total_bytes"], list["envs"][0]["snapshot_bytes"]);
        for entry in filtered["snapshots"].as_array().unwrap() {
            assert_eq!(entry["env_id"], a);
            assert_eq!(entry["tick"], 0);
            assert_eq!(entry["world_hash"], first["world_hash"]);
        }
        let unknown = p1_rpc(&mut server, "snapshot/list", json!({"env_id": 999}));
        assert_eq!(unknown["error"]["code"], -32002);
        let deleted = p1_ok(
            &mut server,
            "snapshot/delete",
            json!({"snapshot_id": first["snapshot_id"]}),
        );
        assert_eq!(deleted["deleted"], true);
        assert_eq!(deleted["env_id"], a);
        assert_eq!(deleted["bytes_released"], filtered["snapshots"][0]["bytes"]);
        for method in ["snapshot/restore", "snapshot/delete"] {
            assert_eq!(
                p1_rpc(
                    &mut server,
                    method,
                    json!({"snapshot_id": first["snapshot_id"]})
                )["error"]["code"],
                -32003
            );
        }
        let closed = p1_ok(&mut server, "env/close", json!({"env_id": a}));
        assert_eq!(
            closed,
            json!({"env_id": a, "closed": true, "snapshots_released": 1, "env_count": 1})
        );
        assert_eq!(p1_ok(&mut server, "snapshot/list", json!({}))["count"], 1);
        assert_eq!(p1_ok(&mut server, "env/list", json!({}))["count"], 1);
        assert_eq!(
            p1_rpc(
                &mut server,
                "snapshot/restore",
                json!({"snapshot_id": third["snapshot_id"]})
            )["error"]["code"],
            -32003
        );
        assert_eq!(
            p1_rpc(&mut server, "env/close", json!({"env_id": a}))["error"]["code"],
            -32002
        );
        let tools = p1_ok(&mut server, "tools/list", json!({}));
        let info = p1_ok(&mut server, "engine/info", json!({}));
        for (name, method) in [
            ("env_close", "env/close"),
            ("env_list", "env/list"),
            ("snapshot_list", "snapshot/list"),
            ("snapshot_delete", "snapshot/delete"),
        ] {
            assert!(tools["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| tool["name"] == name));
            assert!(info["methods"].as_array().unwrap().contains(&json!(method)));
        }
        println!("snapshot/list count=3; delete releases payload bytes; close leaves env_count=1 snapshot_count=1");
    }

    #[test]
    fn list_methods_accept_omitted_params() {
        let mut server = EngineServer::new();
        let a = p1_arena(&mut server, 1)["env_id"].as_u64().unwrap();
        p1_arena(&mut server, 2);
        p1_ok(&mut server, "snapshot/create", json!({"env_id": a}));
        for (method, key, count) in [("env/list", "envs", 2), ("snapshot/list", "snapshots", 1)] {
            let response = call(
                &mut server,
                json!({"jsonrpc": "2.0", "id": 1, "method": method}),
            );
            assert!(response.get("error").is_none(), "{method}: {response}");
            assert_eq!(response["result"]["count"], count, "{method}");
            assert_eq!(
                response["result"][key].as_array().map(Vec::len),
                Some(count),
                "{method}"
            );
            let with_object = p1_ok(&mut server, method, json!({}));
            assert_eq!(response["result"], with_object, "{method}");
            let explicit_null = p1_ok(&mut server, method, Value::Null);
            assert_eq!(response["result"], explicit_null, "{method}");
            for bad in [json!(false), json!("x"), json!([1])] {
                let rejected = p1_rpc(&mut server, method, bad);
                assert_eq!(rejected["error"]["code"], -32602, "{method}");
            }
        }
        println!("env/list and snapshot/list without params: ok; non-object params still -32602");
    }

    #[test]
    fn panic_in_request_drops_only_that_env() {
        let mut server = EngineServer::new();
        let a = p1_arena(&mut server, 1)["env_id"].as_u64().unwrap();
        let b = p1_arena(&mut server, 2);
        p1_ok(&mut server, "snapshot/create", json!({"env_id": a}));
        let snapshot_b = p1_ok(
            &mut server,
            "snapshot/create",
            json!({"env_id": b["env_id"]}),
        );
        let response = p1_rpc(&mut server, "test/panic", json!({"env_id": a}));
        assert_eq!(response["error"]["code"], -32603);
        assert_eq!(response["error"]["data"], json!({"env_dropped": a}));
        assert!(response["error"]["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()));
        assert_eq!(
            p1_rpc(&mut server, "world/hash", json!({"env_id": a}))["error"]["code"],
            -32002
        );
        let snapshots = p1_ok(&mut server, "snapshot/list", json!({}));
        assert_eq!(snapshots["count"], 1);
        assert_eq!(
            snapshots["snapshots"][0]["snapshot_id"],
            snapshot_b["snapshot_id"]
        );
        let hash = p1_ok(&mut server, "world/hash", json!({"env_id": b["env_id"]}));
        assert_eq!(hash["world_hash"], b["world_hash"]);
        assert_eq!(p1_ok(&mut server, "env/list", json!({}))["count"], 1);
        println!("contained panic dropped env={a}; surviving env and snapshot count=1");
    }

    #[test]
    fn max_events_cap_sets_events_truncated() {
        let mut uncapped = EngineServer::new();
        let id = p1_arena(&mut uncapped, 4)["env_id"].as_u64().unwrap();
        let all = p1_ok(
            &mut uncapped,
            "env/step",
            json!({"env_id": id, "action": [1.0, 0.3, 0.2], "ticks": 120}),
        );
        let events = all["events"].as_array().unwrap();
        let cap = 1;
        assert!(
            events.len() > cap,
            "seed 4 must produce more than {cap} events"
        );
        let mut capped = EngineServer::with_limits(ServerLimits {
            max_events: cap,
            ..ServerLimits::default()
        });
        let id = p1_arena(&mut capped, 4)["env_id"].as_u64().unwrap();
        let result = p1_ok(
            &mut capped,
            "env/step",
            json!({"env_id": id, "action": [1.0, 0.3, 0.2], "ticks": 120}),
        );
        assert_eq!(result["events"].as_array().unwrap().len(), cap);
        assert_eq!(result["events_truncated"], true);
        assert_eq!(result["events"], json!(&events[..cap]));
        assert_eq!(result["world_hash"], all["world_hash"]);
        println!(
            "uncapped_events={} cap={cap} events_truncated=true",
            events.len()
        );
    }

    #[test]
    fn oversized_and_invalid_utf8_lines_do_not_stop_serve() {
        let mut server = EngineServer::with_limits(ServerLimits {
            max_line_bytes: 256,
            ..ServerLimits::default()
        });
        let mut input = vec![b'x'; 1024];
        input.extend_from_slice(
            b"\n\xff\xfe\n{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"engine/info\"}\n",
        );
        let mut output = Vec::new();
        assert_eq!(
            serve(&mut server, std::io::Cursor::new(input), &mut output),
            0
        );
        let output = String::from_utf8(output).unwrap();
        let responses: Vec<Value> = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(responses.len(), 3);
        assert_eq!(responses[0]["error"]["code"], -32600);
        assert_eq!(responses[0]["id"], Value::Null);
        assert_eq!(responses[0]["error"]["data"], json!({"limit": 256}));
        assert_eq!(responses[1]["error"]["code"], -32700);
        assert_eq!(responses[2]["id"], 7);
        assert!(responses[2].get("result").is_some());
        println!("serve responses=3; oversized=-32600; invalid_utf8=-32700; EOF exit=0");
    }

    #[test]
    fn fuzz_requests_never_panic() {
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^ (z >> 31)
            }
            fn pick(&mut self, len: usize) -> usize {
                (self.next() % len as u64) as usize
            }
        }
        #[derive(Default)]
        struct Counts {
            sent: usize,
            responses: usize,
            escaped: usize,
            contained: usize,
            cap_errors: usize,
        }
        fn checked(server: &mut EngineServer, line: &str, counts: &mut Counts) -> Option<Value> {
            counts.sent += 1;
            let expected_id = serde_json::from_str::<Value>(line)
                .ok()
                .and_then(|request| request.get("id").cloned());
            let response = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                server.handle_line(line)
            })) {
                Ok(response) => response,
                Err(_) => {
                    counts.escaped += 1;
                    return None;
                }
            };
            if expected_id.is_some() {
                assert!(
                    response.is_some(),
                    "request with id had no response: {line}"
                );
            }
            response.map(|line| {
                assert_eq!(line.lines().count(), 1);
                let response: Value = serde_json::from_str(&line).unwrap();
                assert!(response.is_object());
                assert_eq!(response["jsonrpc"], "2.0");
                assert_ne!(
                    response.get("result").is_some(),
                    response.get("error").is_some()
                );
                if let Some(id) = expected_id {
                    assert_eq!(response["id"], id);
                }
                counts.responses += 1;
                if response["error"]["data"].get("env_dropped").is_some() {
                    counts.contained += 1;
                }
                if response["error"]["code"] == -32004 {
                    counts.cap_errors += 1;
                }
                response
            })
        }
        let started = Instant::now();
        let mut server = EngineServer::with_limits(ServerLimits {
            max_envs: 64,
            ..ServerLimits::default()
        });
        let mut rng = SplitMix64(0x14c0_90ca_51f0_82ea);
        let mut counts = Counts::default();
        let methods = [
            "initialize",
            "notifications/initialized",
            "ping",
            "tools/list",
            "tools/call",
            "engine/info",
            "env/create",
            "env/reset",
            "env/step",
            "env/step_batch",
            "env/close",
            "env/list",
            "world/query",
            "world/hash",
            "snapshot/create",
            "snapshot/restore",
            "snapshot/fork",
            "snapshot/list",
            "snapshot/delete",
            "sensor/capture",
            "env/metrics",
            "unknown/method",
        ];
        let tick_values = [
            Value::Null,
            json!(0),
            json!(1),
            json!(2),
            json!(7),
            json!(120),
            json!(100_001),
            json!(u64::MAX),
            json!(-1),
            json!(1.5),
            json!("x"),
        ];
        let action_values = [
            json!(0),
            json!(1),
            json!(-1),
            json!(0.3),
            json!(1e300),
            json!(-1e300),
            json!("x"),
            Value::Null,
        ];
        for index in 0..65 {
            let request = json!({"jsonrpc": "2.0", "id": index, "method": "env/create", "params": {"env_type": "physics_arena_3d", "seed": index}});
            checked(&mut server, &request.to_string(), &mut counts);
        }
        for index in 0..10_000 {
            if index % 97 == 0 {
                let garbage = ["{", "not json", "[", "{not-json}", "\u{0000}"][rng.pick(5)];
                checked(&mut server, garbage, &mut counts);
                continue;
            }
            let method = methods[index % methods.len()];
            let env_ids: Vec<u64> = server.envs.keys().copied().collect();
            let snapshot_ids: Vec<u64> = server.snapshots.keys().copied().collect();
            let env_id = if !env_ids.is_empty() && rng.pick(3) != 0 {
                env_ids[rng.pick(env_ids.len())]
            } else {
                10_000 + rng.next() % 100
            };
            let snapshot_id = if !snapshot_ids.is_empty() && rng.pick(3) != 0 {
                snapshot_ids[rng.pick(snapshot_ids.len())]
            } else {
                10_000 + rng.next() % 100
            };
            let dim = server
                .envs
                .get(&env_id)
                .map(|slot| slot.env.action_spec().dim)
                .unwrap_or(3);
            let action_len = if rng.pick(3) == 0 { dim } else { rng.pick(30) };
            let action: Vec<Value> = (0..action_len)
                .map(|_| action_values[rng.pick(action_values.len())].clone())
                .collect();
            let mut entry = json!({"env_id": env_id, "action": action});
            let ticks = tick_values[rng.pick(tick_values.len())].clone();
            if !ticks.is_null() {
                entry["ticks"] = ticks;
            }
            let mut params = match method {
                "env/create" => {
                    let config = match rng.pick(5) {
                        0 => json!({"max_episode_ticks": 7}),
                        1 => json!({"arena_half_extent": 1e20}),
                        2 => json!({"unknown_config": 1}),
                        3 => json!({"agent_half_height": "x"}),
                        _ => json!({}),
                    };
                    json!({"env_type": if rng.pick(2) == 0 { "physics_arena_3d" } else { "multi_agent_forage" }, "seed": rng.next(), "config": config})
                }
                "env/step" => entry.clone(),
                "env/step_batch" => {
                    let batch = if rng.pick(2) == 0 {
                        json!([entry])
                    } else {
                        json!([entry, {"env_id": 999, "action": [0, 0, 0]}])
                    };
                    match rng.pick(3) {
                        0 => batch,
                        1 => json!({"batch": batch}),
                        _ => json!({"requests": batch}),
                    }
                }
                "snapshot/restore" => json!({"env_id": env_id, "snapshot_id": snapshot_id}),
                "snapshot/fork" | "snapshot/delete" => json!({"snapshot_id": snapshot_id}),
                "snapshot/list" => {
                    if rng.pick(2) == 0 {
                        json!({})
                    } else {
                        json!({"env_id": env_id})
                    }
                }
                "world/query" => {
                    json!({"env_id": env_id, "center": [0, 0, 0], "radius": 10, "limit": 4})
                }
                "sensor/capture" => {
                    let numbers = [
                        json!(0),
                        json!(2),
                        json!(-1),
                        json!(1e300),
                        json!(-1e300),
                        json!(1e-300),
                        json!(180),
                        json!(f64::MAX),
                        json!(u64::MAX),
                        json!("x"),
                    ];
                    let mut capture =
                        json!({"env_id": env_id, "width": 2, "height": 2, "max_distance": 10});
                    for key in [
                        "width",
                        "height",
                        "max_distance",
                        "fov_degrees",
                        "pitch",
                        "agent_index",
                    ] {
                        if rng.pick(3) == 0 {
                            capture[key] = numbers[rng.pick(numbers.len())].clone();
                        }
                    }
                    capture
                }
                "tools/call" => {
                    let names = [
                        "env_step",
                        "env_create",
                        "env_close",
                        "snapshot_fork",
                        "engine_info",
                        "snapshot_list",
                        "unknown_tool",
                    ];
                    json!({"name": names[rng.pick(names.len())], "arguments": entry})
                }
                _ => json!({"env_id": env_id}),
            };
            match rng.pick(10) {
                0 => params = Value::Null,
                1 => params = json!(false),
                2 => params = json!("bad params"),
                3 => params = json!([1, "x", null]),
                4 => params = json!({"env_id": "bad", "snapshot_id": false, "action": "bad"}),
                _ => {}
            }
            let mut request =
                json!({"jsonrpc": "2.0", "id": index, "method": method, "params": params});
            match rng.pick(12) {
                0 => {
                    request.as_object_mut().unwrap().remove("jsonrpc");
                }
                1 => request["jsonrpc"] = json!("1.0"),
                2 => request["jsonrpc"] = json!(2),
                _ => {}
            }
            match rng.pick(10) {
                0 => {
                    request.as_object_mut().unwrap().remove("id");
                }
                1 => request["id"] = Value::Null,
                2 => request["id"] = json!(format!("id-{index}")),
                _ => {}
            }
            if rng.pick(25) == 0 {
                request.as_object_mut().unwrap().remove("params");
            }
            checked(&mut server, &request.to_string(), &mut counts);
        }
        let remaining_ids: Vec<u64> = server.envs.keys().copied().collect();
        for env_id in remaining_ids {
            checked(&mut server, &json!({"jsonrpc": "2.0", "id": "cleanup", "method": "env/close", "params": {"env_id": env_id}}).to_string(), &mut counts);
        }
        let arena_float_keys = [
            "arena_half_extent",
            "wall_height",
            "wall_thickness",
            "lidar_max_distance",
            "agent_radius",
            "agent_half_height",
            "goal_radius",
        ];
        let forage_float_keys = [
            "arena_half_extent",
            "agent_radius",
            "agent_half_height",
            "resource_radius",
            "pickup_margin",
            "dropoff_radius",
        ];
        let rejected_extremes = [
            1e20,
            -1e20,
            2e38,
            -2e38,
            1e30,
            -1.0,
            0.0,
            -0.0,
            1e-40,
            1.4e-45,
            5e-324,
            f64::MIN_POSITIVE,
            1e-310,
            10_000.5,
        ];
        // Valid or borderline values that reach the physics world.
        let boundary_extremes = [
            10_000.0,
            f64::from(f32::MIN_POSITIVE),
            1e-30,
            1e-6,
            0.5,
            4.0,
        ];
        /// Creates one environment with `config`, steps it 120 ticks, closes
        /// it, and reports whether the create was accepted.
        fn extreme_round(
            server: &mut EngineServer,
            counts: &mut Counts,
            index: usize,
            arena: bool,
            config: Map<String, Value>,
        ) -> bool {
            let expected_id = server.next_env_id;
            let request = json!({"jsonrpc": "2.0", "id": 10_000 + index * 3, "method": "env/create", "params": {"env_type": if arena { "physics_arena_3d" } else { "multi_agent_forage" }, "seed": index, "config": config}});
            let response = checked(server, &request.to_string(), counts).unwrap();
            let created = response.get("result").is_some();
            let (env_id, dim) = if created {
                (
                    response["result"]["env_id"].as_u64().unwrap(),
                    response["result"]["action_spec"]["dim"].as_u64().unwrap() as usize,
                )
            } else {
                (
                    expected_id,
                    if arena {
                        3
                    } else {
                        ForageConfig::default().num_agents * 3
                    },
                )
            };
            let step = json!({"jsonrpc": "2.0", "id": 10_001 + index * 3, "method": "env/step", "params": {"env_id": env_id, "action": vec![0.0; dim], "ticks": 120}});
            let stepped = checked(server, &step.to_string(), counts).unwrap();
            if !created {
                assert!(stepped.get("error").is_some());
            }
            if created {
                let close = json!({"jsonrpc": "2.0", "id": 10_002 + index * 3, "method": "env/close", "params": {"env_id": env_id}});
                checked(server, &close.to_string(), counts);
            }
            created
        }
        // Phase 1: every (environment, key, extreme) combination once, so each
        // extreme reaches each float field. Phase 2: random multi-key configs
        // carrying at least one rejected extreme, up to 2,000 creates in total.
        let mut index = 0;
        let mut created_extremes = 0;
        let mut swept = 0;
        for (arena, keys) in [
            (true, &arena_float_keys[..]),
            (false, &forage_float_keys[..]),
        ] {
            for key in keys {
                for value in rejected_extremes.iter().chain(&boundary_extremes) {
                    let mut config = Map::new();
                    config.insert((*key).to_string(), json!(value));
                    created_extremes += usize::from(extreme_round(
                        &mut server,
                        &mut counts,
                        index,
                        arena,
                        config,
                    ));
                    index += 1;
                    swept += 1;
                }
            }
        }
        while index < 2_000 {
            let arena = rng.pick(2) == 0;
            let keys: &[&str] = if arena {
                &arena_float_keys
            } else {
                &forage_float_keys
            };
            let mut config = Map::new();
            for _ in 0..1 + rng.pick(3) {
                let key = keys[rng.pick(keys.len())];
                let value = if rng.pick(3) == 0 {
                    boundary_extremes[rng.pick(boundary_extremes.len())]
                } else {
                    rejected_extremes[rng.pick(rejected_extremes.len())]
                };
                config.insert(key.to_string(), json!(value));
            }
            if !config.values().any(|value| {
                value
                    .as_f64()
                    .is_some_and(|value| rejected_extremes.contains(&value))
            }) {
                continue;
            }
            created_extremes += usize::from(extreme_round(
                &mut server,
                &mut counts,
                index,
                arena,
                config,
            ));
            index += 1;
        }
        println!("fuzz requests_sent={} responses={} escaped_panics={} internally_contained_panics={} elapsed_seconds={:.3} random_requests=10000 extreme_creates={} swept={} extreme_created={} capacity_errors={}", counts.sent, counts.responses, counts.escaped, counts.contained, started.elapsed().as_secs_f64(), index, swept, created_extremes, counts.cap_errors);
        assert_eq!(index, 2_000);
        assert_eq!(counts.escaped, 0);
        assert!(counts.cap_errors > 0, "max_envs=64 must be exercised");
    }
}
