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
use engine_vec::{
    until_reason, validate_until, Branch, BranchError, BranchInput, BranchRunner, RolloutOptions,
    Segment, StopReason,
};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::search;
use crate::tools::{self, Tool};

/// JSON-RPC / server error.
#[derive(Debug, Clone)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcError {
    pub(crate) fn new(code: i64, message: impl Into<String>) -> Self {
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

    pub(crate) fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(-32602, message)
    }

    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self::new(-32603, message)
    }

    pub(crate) fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }

    pub(crate) fn limit(limit: impl Into<Value>, current: impl Into<Value>) -> Self {
        Self::new(-32004, "server limit exceeded")
            .with_data(json!({"limit": limit.into(), "current": current.into()}))
    }

    fn unsupported_version(requested: Value) -> Self {
        Self::new(-32022, "Unsupported protocol version")
            .with_data(json!({"supported": tools::SUPPORTED_VERSIONS, "requested": requested}))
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

    pub(crate) fn to_value(&self) -> Value {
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
    #[cfg(test)]
    panic_after_advance: bool,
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
    branch: Branch,
    ticks: u64,
    scheduled: bool,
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
    runner: BranchRunner<AnyEnv>,
    #[cfg(test)]
    panic_in_rollout: bool,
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
            runner: BranchRunner::default(),
            #[cfg(test)]
            panic_in_rollout: false,
        }
    }

    /// Selects parallelism without creating a worker pool until it is used.
    pub fn with_threads(limits: ServerLimits, threads: usize) -> Result<Self, BranchError> {
        let mut server = Self::with_limits(limits);
        server.runner = BranchRunner::new(threads)?;
        Ok(server)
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
        let mut params = request.get("params").cloned().unwrap_or(Value::Null);
        let stateless = take_request_meta(method, &mut params)?;
        let result = self.dispatch_method(method, &params)?;
        if stateless || method == "server/discover" {
            Ok(stateless_result(method, result))
        } else {
            Ok(result)
        }
    }

    fn dispatch_method(&mut self, method: &str, params: &Value) -> Result<Value, RpcError> {
        match method {
            "initialize" => Ok(self.initialize(params)),
            "server/discover" => Ok(self.discover()),
            "notifications/initialized" => Ok(json!({})),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tools::listed()})),
            "tools/call" => self.tools_call(params),
            "engine/info" => self.info(),
            "env/create" => self.env_create(params),
            "env/close" => self.env_close(params),
            "env/list" => self.env_list(params),
            "env/reset" => self.env_reset(params),
            "env/step" => self.env_step(params),
            "env/step_batch" => self.env_step_batch(params),
            "search/rollout" => self.search_rollout(params),
            "world/query" => self.world_query(params),
            "world/hash" => self.world_hash(params),
            "snapshot/create" => self.snapshot_create(params),
            "snapshot/restore" => self.snapshot_restore(params),
            "snapshot/fork" => self.snapshot_fork(params),
            "snapshot/list" => self.snapshot_list(params),
            "snapshot/delete" => self.snapshot_delete(params),
            "snapshot/diff" => self.snapshot_diff(params),
            "sensor/capture" => self.sensor_capture(params),
            "env/metrics" => self.env_metrics(params),
            #[cfg(test)]
            "test/panic" => {
                let env_id = required_u64(as_object(params)?, "env_id")?;
                let _ = self.slot_mut(env_id)?;
                panic!("test/panic for env {env_id}");
            }
            other => Err(RpcError::method_not_found(other)),
        }
    }

    fn initialize(&self, params: &Value) -> Value {
        let version = tools::negotiate(params.get("protocolVersion").and_then(Value::as_str));
        json!({
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": server_info(),
            "instructions": SERVER_INSTRUCTIONS,
        })
    }

    fn discover(&self) -> Value {
        json!({
            "supportedVersions": tools::SUPPORTED_VERSIONS,
            "capabilities": {"tools": {}},
            "instructions": SERVER_INSTRUCTIONS,
        })
    }

    fn tools_call(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let name = map
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_params("`name` must be a string"))?;
        let tool = tools::find(name)
            .ok_or_else(|| RpcError::invalid_params(format!("unknown tool `{name}`")))?;
        let outcome = self.call_tool(tool, map.get("arguments"));
        Ok(tools::call_result(outcome))
    }

    /// Runs one tool. Every failure after the tool name resolves is reported to
    /// the caller as an `isError` result, not as a JSON-RPC error.
    fn call_tool(&mut self, tool: &Tool, arguments: Option<&Value>) -> Result<Value, RpcError> {
        let none = Value::Object(Map::new());
        let arguments = match arguments {
            None | Some(Value::Null) => &none,
            Some(value) if value.is_object() => value,
            Some(_) => {
                return Err(RpcError::invalid_params(
                    "`arguments` must be a JSON object",
                ))
            }
        };
        if let (Some(allowed), Some(map)) = (tool.closed_keys(), arguments.as_object()) {
            let unknown: Vec<&String> = map
                .keys()
                .filter(|key| !allowed.contains(&key.as_str()))
                .collect();
            if !unknown.is_empty() {
                return Err(RpcError::invalid_params(format!(
                    "unknown arguments for `{}`; allowed arguments: {}",
                    tool.name,
                    allowed.join(", ")
                ))
                .with_data(json!({"unknown": unknown, "allowed": allowed})));
            }
        }
        self.dispatch_method(tool.method, arguments)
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
                "snapshot/list", "snapshot/delete", "search/rollout", "snapshot/diff"
            ],
            "mcp": {
                "supported_versions": tools::SUPPORTED_VERSIONS,
                "handshake_versions": tools::HANDSHAKE_VERSIONS,
                "stateless_versions": [tools::MODERN_VERSION],
                "protocol_version": tools::LATEST_HANDSHAKE_VERSION,
                "tools": tools::listed_count(),
            },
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
                #[cfg(test)]
                panic_after_advance: false,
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
        let step = self.validate_step(as_object(params)?, true)?;
        let max_events = self.limits.max_events;
        let slot = self.slot_mut(step.env_id)?;
        let (response, elapsed, executed) = execute_step(slot, &step, max_events)?;
        self.total_steps = self.total_steps.saturating_add(executed);
        self.total_micros += elapsed;
        Ok(response)
    }

    fn validate_step(
        &self,
        map: &Map<String, Value>,
        single: bool,
    ) -> Result<ValidatedStep, RpcError> {
        let env_id = required_u64(map, "env_id")?;
        let slot = self.slot(env_id)?;
        if slot.env.is_done() {
            return Err(RpcError::new(-32005, "episode finished; call env/reset")
                .with_data(json!({"env_id":env_id,"tick":slot.env.tick()})));
        }
        let scheduled = map.contains_key("schedule");
        let segments = if let Some(schedule) = map.get("schedule") {
            if map.contains_key("action") || map.contains_key("ticks") {
                return Err(RpcError::invalid_params(
                    "schedule is mutually exclusive with action/ticks",
                ));
            }
            search::parse_schedule(schedule, slot.env.action_spec().dim)?
        } else {
            let action = search::parse_action(
                map.get("action").unwrap_or(&Value::Null),
                slot.env.action_spec().dim,
            )?;
            let ticks = optional_u64(map, "ticks")?.unwrap_or(1);
            if ticks == 0 {
                return Err(RpcError::invalid_params("ticks must be >= 1")
                    .with_data(json!({"expected":">= 1","got":ticks})));
            }
            vec![Segment { action, ticks }]
        };
        let ticks = segments
            .iter()
            .try_fold(0u64, |total, segment| total.checked_add(segment.ticks))
            .ok_or_else(|| RpcError::limit(self.limits.max_ticks_per_request, u64::MAX))?;
        if single && ticks > self.limits.max_ticks_per_request {
            return Err(RpcError::limit(self.limits.max_ticks_per_request, ticks));
        }
        let until = search::parse_until(map.get("until"))?;
        validate_until(&slot.env, &until, 0).map_err(search::branch_error)?;
        Ok(ValidatedStep {
            env_id,
            branch: Branch {
                input: BranchInput::Schedule(segments),
                until,
            },
            ticks,
            scheduled,
        })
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
        let mut validated = BTreeMap::new();
        let mut total_ticks = 0u64;
        for (index, request) in requests.iter().enumerate() {
            let step = self.validate_step(as_object(request)?, false)?;
            total_ticks = total_ticks
                .checked_add(step.ticks)
                .ok_or_else(|| RpcError::limit(self.limits.max_ticks_per_request, u64::MAX))?;
            if validated.insert(step.env_id, (index, step)).is_some() {
                return Err(RpcError::invalid_params("duplicate env_id in batch")
                    .with_data(json!({"env_id":required_u64(as_object(request)?,"env_id")?})));
            }
        }
        if total_ticks > self.limits.max_ticks_per_request {
            return Err(RpcError::limit(
                self.limits.max_ticks_per_request,
                total_ticks,
            ));
        }
        if validated.is_empty() {
            return Ok(json!({"results":[]}));
        }
        self.touched_env.set(None);
        let pool = self.runner.pool().map_err(search::branch_error)?;
        let max_events = self.limits.max_events;
        let work: Vec<_> = self
            .envs
            .iter_mut()
            .filter_map(|(id, slot)| {
                validated
                    .remove(id)
                    .map(|(index, step)| (index, step, slot))
            })
            .collect();
        let run = |(index, step, slot): (usize, ValidatedStep, &mut EnvSlot)| {
            let result = catch_unwind(AssertUnwindSafe(|| execute_step(slot, &step, max_events)));
            (index, step.env_id, result)
        };
        let mut completed: Vec<_> = match pool {
            Some(pool) => pool.install(|| work.into_par_iter().map(run).collect()),
            None => work.into_iter().map(run).collect(),
        };
        completed.sort_by_key(|(index, _, _)| *index);
        let mut results = Vec::with_capacity(completed.len());
        let mut failure = None;
        for (_, env_id, result) in completed {
            match result {
                Ok(Ok((response, elapsed, executed))) => {
                    self.total_steps = self.total_steps.saturating_add(executed);
                    self.total_micros += elapsed;
                    results.push(response);
                }
                Ok(Err(error)) => {
                    if failure.is_none() {
                        failure = Some(error);
                    }
                }
                Err(_) => {
                    self.remove_env(env_id);
                    if failure.is_none() {
                        failure = Some(
                            RpcError::internal("batch task panicked")
                                .with_data(json!({"env_dropped":env_id})),
                        );
                    }
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(json!({"results":results}))
    }

    fn search_rollout(&mut self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        search::keys(
            map,
            &[
                "snapshot_id",
                "env_id",
                "branches",
                "gamma",
                "return",
                "keep",
            ],
        )?;
        if map.contains_key("snapshot_id") == map.contains_key("env_id") {
            return Err(RpcError::invalid_params(
                "exactly one of snapshot_id or env_id is required",
            ));
        }
        let raw_branches = map
            .get("branches")
            .and_then(Value::as_array)
            .ok_or_else(|| RpcError::invalid_params("branches must be an array"))?;
        if raw_branches.len() > 4096 {
            return Err(RpcError::limit(4096, raw_branches.len()));
        }
        let (owner, temporary) = if map.contains_key("snapshot_id") {
            let id = required_u64(map, "snapshot_id")?;
            let reference = self
                .snapshots
                .get(&id)
                .ok_or_else(|| RpcError::snapshot_not_found(id))?;
            let slot = self
                .envs
                .get(&reference.env_id)
                .ok_or_else(|| RpcError::env_not_found(reference.env_id))?;
            let snapshot = slot
                .store
                .get(reference.local_id)
                .ok_or_else(|| RpcError::snapshot_not_found(id))?;
            (
                reference.env_id,
                Some(AnyEnv::from_snapshot(&snapshot.snapshot.encode()?)?),
            )
        } else {
            (required_u64(map, "env_id")?, None)
        };
        let root = match temporary.as_ref() {
            Some(root) => root,
            None => {
                &self
                    .envs
                    .get(&owner)
                    .ok_or_else(|| RpcError::env_not_found(owner))?
                    .env
            }
        };
        let branches = raw_branches
            .iter()
            .enumerate()
            .map(|(index, value)| {
                search::parse_branch(value, root.action_spec().dim).map_err(|mut error| {
                    error.message = format!("branch {index}: {}", error.message);
                    error.data = Some(json!({"branch":index,"detail":error.data}));
                    error
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let fields = search::return_fields(map.get("return"))?;
        let mut keep = Vec::new();
        if let Some(indices) = map.get("keep") {
            let indices = indices
                .as_array()
                .ok_or_else(|| RpcError::invalid_params("keep must be an array"))?;
            let mut seen = BTreeSet::new();
            for index in indices {
                let index = json_u64(index)
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|n| *n < branches.len())
                    .ok_or_else(|| RpcError::invalid_params("keep index out of range"))?;
                if !seen.insert(index) {
                    return Err(RpcError::invalid_params("duplicate keep index"));
                }
                keep.push(index);
            }
        }
        let opts = RolloutOptions {
            gamma: match map.get("gamma") {
                Some(value) => value
                    .as_f64()
                    .filter(|gamma| gamma.is_finite())
                    .ok_or_else(|| RpcError::invalid_params("gamma must be a finite number"))?,
                None => 1.0,
            },
            max_total_ticks: self.limits.max_ticks_per_request,
            max_events: self.limits.max_events,
            return_events: fields.iter().any(|s| s == "events"),
            return_final_obs: fields.iter().any(|s| s == "final_obs"),
            return_final_hash: fields.iter().any(|s| s == "final_hash"),
            keep: keep.clone(),
        };
        let store = &self
            .envs
            .get(&owner)
            .ok_or_else(|| RpcError::env_not_found(owner))?
            .store;
        if keep.len() > store.capacity().saturating_sub(store.len()) {
            return Err(RpcError::limit(store.capacity(), store.len() + keep.len()));
        }
        self.touched_env.set(None);
        #[cfg(test)]
        if std::mem::take(&mut self.panic_in_rollout) {
            self.runner
                .install(|| panic!("injected rollout pool panic"))
                .map_err(search::branch_error)?;
        }
        let results = self
            .runner
            .rollout(root, &branches, &opts)
            .map_err(search::branch_error)?;
        let values = results
            .iter()
            .map(|result| search::result_value(result, &fields))
            .collect::<Result<Vec<_>, _>>()?;
        // Decode and check the complete set before inserting even the first snapshot.
        let pending = keep
            .iter()
            .map(|index| {
                let bytes = results[*index]
                    .final_snapshot
                    .as_ref()
                    .ok_or_else(|| RpcError::internal("missing kept state"))?;
                Ok((*index, WorldSnapshot::decode(bytes)?))
            })
            .collect::<Result<Vec<_>, RpcError>>()?;
        let added = pending
            .iter()
            .try_fold(0usize, |sum, (_, snapshot)| {
                sum.checked_add(snapshot.payload.len())
            })
            .ok_or_else(|| RpcError::limit(self.limits.snapshot_byte_budget, usize::MAX))?;
        let current = self.snapshot_bytes();
        if added > self.limits.snapshot_byte_budget.saturating_sub(current) {
            return Err(RpcError::limit(
                self.limits.snapshot_byte_budget,
                current.saturating_add(added),
            ));
        }
        let mut kept = Vec::with_capacity(pending.len());
        for (branch, snapshot) in pending {
            let tick = snapshot.tick;
            let hash = snapshot.world_hash;
            let slot = self
                .envs
                .get_mut(&owner)
                .ok_or_else(|| RpcError::env_not_found(owner))?;
            let local_id = slot.store.create(snapshot);
            let snapshot_id = self.next_snapshot_id;
            self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);
            self.snapshots.insert(
                snapshot_id,
                SnapshotRef {
                    env_id: owner,
                    local_id,
                },
            );
            kept.push(json!({"branch":branch,"snapshot_id":snapshot_id,"tick":tick,"world_hash":hash.to_hex()}));
        }
        Ok(json!({"results":values,"kept":kept}))
    }

    fn snapshot_diff(&self, params: &Value) -> Result<Value, RpcError> {
        use engine_snapshot::store::{diff_entities, EntityState};
        let map = as_object(params)?;
        search::keys(map, &["snapshot_a", "snapshot_b"])?;
        let load = |key| -> Result<_, RpcError> {
            let id = required_u64(map, key)?;
            let reference = self
                .snapshots
                .get(&id)
                .ok_or_else(|| RpcError::snapshot_not_found(id))?;
            let slot = self
                .envs
                .get(&reference.env_id)
                .ok_or_else(|| RpcError::snapshot_not_found(id))?;
            let stored = slot
                .store
                .get(reference.local_id)
                .ok_or_else(|| RpcError::snapshot_not_found(id))?;
            let env = AnyEnv::from_snapshot(&stored.snapshot.encode()?)?;
            Ok((stored, env))
        };
        let (a, env_a) = load("snapshot_a")?;
        let (b, env_b) = load("snapshot_b")?;
        if env_a.kind_enum() != env_b.kind_enum() {
            return Err(RpcError::invalid_params(
                "snapshots have different environment kinds",
            ));
        }
        let states = |env: &AnyEnv| -> Vec<EntityState> {
            env.entity_descriptions()
                .into_iter()
                .map(|desc| EntityState {
                    entity: desc.entity,
                    position: desc.position,
                    rotation: desc.rotation,
                    linvel: desc.linvel,
                })
                .collect()
        };
        let diff = diff_entities(&states(&env_a), &states(&env_b));
        let state = |s: &EntityState| json!({"entity_id":s.entity.raw(),"position":s.position,"rotation":s.rotation,"linvel":s.linvel});
        Ok(json!({
            "tick_a":a.tick,"tick_b":b.tick,"hash_equal":a.world_hash==b.world_hash,"bytes_a":a.bytes,"bytes_b":b.bytes,
            "moved":diff.moved.iter().map(|m| json!({"entity_id":m.entity.raw(),"from":state(&m.from),"to":state(&m.to),"delta":m.delta})).collect::<Vec<_>>(),
            "spawned":diff.spawned.iter().map(state).collect::<Vec<_>>(),
            "despawned":diff.despawned.iter().map(state).collect::<Vec<_>>(),
            "velocity_changed":diff.velocity_changed.iter().map(|v| json!({"entity_id":v.entity.raw(),"from":v.from,"to":v.to})).collect::<Vec<_>>(),
        }))
    }

    fn world_query(&self, params: &Value) -> Result<Value, RpcError> {
        let map = as_object(params)?;
        let env_id = required_u64(map, "env_id")?;
        let slot = self.slot(env_id)?;
        let mut descriptions = slot.env.entity_descriptions();
        if let Some(raw) = optional_u64(map, "entity_id")? {
            descriptions.retain(|desc| desc.entity.raw() == raw);
        }
        match map.get("component") {
            None | Some(Value::Null) => {}
            Some(Value::String(component)) => {
                let role = component_role(component)?;
                descriptions.retain(|desc| desc.role == role);
            }
            Some(other) => {
                return Err(RpcError::invalid_params("`component` must be a string")
                    .with_data(json!({"expected":"string","got":other})));
            }
        }
        let center = map
            .get("center")
            .map(|center| {
                let center = f32_array(center)?;
                if center.len() == 3 {
                    Ok(center)
                } else {
                    Err(RpcError::invalid_params("center must be [x, y, z]"))
                }
            })
            .transpose()?;
        // Checked with or without `center`, so a bad radius is never ignored.
        let radius = number_field(map, "radius")?.map(|radius| radius as f32);
        if radius.is_some_and(|radius| radius < 0.0) {
            return Err(RpcError::invalid_params("radius must be non-negative"));
        }
        if let Some(center) = center {
            let radius =
                radius.ok_or_else(|| RpcError::invalid_params("`center` requires `radius`"))?;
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
                #[cfg(test)]
                panic_after_advance: false,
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
            None | Some(Value::Null) => None,
            Some(value) => Some(
                json_u64(value)
                    .ok_or_else(|| RpcError::invalid_params("`env_id` must be a u64"))?,
            ),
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

fn execute_step(
    slot: &mut EnvSlot,
    request: &ValidatedStep,
    max_events: usize,
) -> Result<(Value, u128, u64), RpcError> {
    let started = Instant::now();
    let BranchInput::Schedule(segments) = &request.branch.input else {
        return Err(RpcError::internal("step requires a schedule"));
    };
    let mut reward = 0.0f32;
    let mut per_agent = slot.env.agent_rewards().map(|r| vec![0.0f32; r.len()]);
    let mut events = Vec::new();
    let mut events_truncated = false;
    let mut executed = 0u64;
    let mut outcome = None;
    let mut stop_reason = StopReason::TicksExhausted;
    let mut segment_results = Vec::with_capacity(segments.len());
    'segments: for segment in segments {
        let mut segment_reward = 0.0f32;
        let mut segment_agents = per_agent.as_ref().map(|r| vec![0.0f32; r.len()]);
        let mut segment_ticks = 0u64;
        for _ in 0..segment.ticks {
            let step = slot.env.advance(&segment.action)?;
            #[cfg(test)]
            if std::mem::take(&mut slot.panic_after_advance) {
                panic!("injected batch panic after mutation");
            }
            segment_reward += step.reward;
            if let (Some(sums), Some(rewards)) = (segment_agents.as_mut(), slot.env.agent_rewards())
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
                if let Some(map) = event.as_object_mut() {
                    map.insert("tick".to_string(), json!(step.tick));
                }
                events.push(event);
            }
            executed += 1;
            segment_ticks += 1;
            let until = until_reason(&slot.env, &request.branch.until, reward + segment_reward);
            let reason = until.or({
                if step.terminated {
                    Some(StopReason::Terminated)
                } else if step.truncated {
                    Some(StopReason::Truncated)
                } else {
                    None
                }
            });
            outcome = Some(step);
            if let Some(reason) = reason {
                stop_reason = reason;
                break;
            }
        }
        reward += segment_reward;
        if let (Some(totals), Some(sums)) = (per_agent.as_mut(), segment_agents.as_ref()) {
            for (total, sum) in totals.iter_mut().zip(sums) {
                *total += *sum;
            }
        }
        let mut result = json!({"ticks_executed":segment_ticks,"reward":segment_reward});
        if let (Some(rewards), Some(map)) = (segment_agents, result.as_object_mut()) {
            map.insert("per_agent".to_string(), json!({"rewards":rewards}));
        }
        segment_results.push(result);
        if stop_reason != StopReason::TicksExhausted {
            break 'segments;
        }
    }
    let outcome = outcome.ok_or_else(|| RpcError::internal("step produced no outcome"))?;
    let hash = slot.env.world_hash();
    let elapsed = started.elapsed().as_micros();
    slot.steps = slot.steps.saturating_add(executed);
    slot.micros += elapsed;
    let mut response = json!({
        "env_id":request.env_id,"tick":outcome.tick,"ticks_executed":executed,"observation":slot.env.observation(),
        "reward":reward,"terminated":outcome.terminated,"truncated":outcome.truncated,"stop_reason":stop_reason.as_str(),
        "world_hash":hash.to_hex(),"events":events,"events_truncated":events_truncated,
    });
    if let Some(map) = response.as_object_mut() {
        if let Some(rewards) = per_agent {
            map.insert("per_agent".to_string(), json!({"rewards":rewards}));
        }
        if request.scheduled {
            map.insert("segments".to_string(), json!(segment_results));
        }
    }
    Ok((response, elapsed, executed))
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

const SERVER_INSTRUCTIONS: &str =
    "Headless deterministic 3D simulation. Call tools/list for typed schemas; \
env_create returns the handles and action layout the other tools use.";
const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
const META_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
const META_SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";

fn server_info() -> Value {
    json!({"name": "ai-engine", "version": env!("CARGO_PKG_VERSION")})
}

/// Removes `_meta` from request params and reports whether the request is
/// stateless, meaning it names a protocol version in `_meta`. A named version
/// must be the stateless revision; every other request is handshake-era.
fn take_request_meta(method: &str, params: &mut Value) -> Result<bool, RpcError> {
    let Some(map) = params.as_object_mut() else {
        return Ok(false);
    };
    if !map.get("_meta").is_some_and(Value::is_object) {
        return Ok(false);
    }
    let Some(Value::Object(meta)) = map.remove("_meta") else {
        return Ok(false);
    };
    let Some(version) = meta.get(META_VERSION) else {
        return Ok(false);
    };
    if version.as_str() != Some(tools::MODERN_VERSION) {
        return Err(RpcError::unsupported_version(version.clone()));
    }
    // `server/discover` is the version probe, so it tolerates thin metadata.
    if method != "server/discover" && !meta.get(META_CAPABILITIES).is_some_and(Value::is_object) {
        return Err(RpcError::invalid_params(format!(
            "`_meta` requires `{META_CAPABILITIES}` as an object"
        )));
    }
    Ok(true)
}

/// Adds the stateless-era fields to the results of the MCP-defined methods.
/// Engine methods keep their result shape in every era.
fn stateless_result(method: &str, mut result: Value) -> Value {
    if !matches!(
        method,
        "server/discover" | "tools/list" | "tools/call" | "ping"
    ) {
        return result;
    }
    if let Some(map) = result.as_object_mut() {
        map.insert("resultType".to_string(), json!("complete"));
        map.insert(
            "_meta".to_string(),
            json!({ META_SERVER_INFO: server_info() }),
        );
        if matches!(method, "server/discover" | "tools/list") {
            // Schemas and versions are fixed for the life of the process.
            map.insert("ttlMs".to_string(), json!(3_600_000));
            map.insert("cacheScope".to_string(), json!("public"));
        }
    }
    result
}

pub(crate) fn as_object(params: &Value) -> Result<&Map<String, Value>, RpcError> {
    params
        .as_object()
        .ok_or_else(|| RpcError::invalid_params("params must be a JSON object"))
}

/// Largest float that is exactly an integer and survives the `f64` round trip
/// of every smaller integer.
const MAX_FLOAT_INTEGER: f64 = 9_007_199_254_740_992.0;

/// A JSON number the way JSON Schema's `integer` type reads it: `2` and `2.0`
/// are both the integer 2, so a client that serialises a whole number as a float
/// (`json.dumps(4 / 2)`) is not rejected for a call the schema accepts. Integral
/// floats are taken up to 2^53; larger or fractional numbers are not integers.
pub(crate) fn json_u64(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        value
            .as_f64()
            .filter(|number| {
                number.is_finite()
                    && *number >= 0.0
                    && *number <= MAX_FLOAT_INTEGER
                    && number.fract() == 0.0
            })
            .map(|number| number as u64)
    })
}

pub(crate) fn required_u64(map: &Map<String, Value>, key: &str) -> Result<u64, RpcError> {
    map.get(key)
        .and_then(json_u64)
        .ok_or_else(|| RpcError::invalid_params(format!("`{key}` must be a non-negative integer")))
}

fn optional_u64(map: &Map<String, Value>, key: &str) -> Result<Option<u64>, RpcError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => json_u64(value).map(Some).ok_or_else(|| {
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

pub(crate) fn action_number(value: &Value, index: usize) -> Result<f32, RpcError> {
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
            ("snapshot_diff", "snapshot/diff"),
            ("search_rollout", "search/rollout"),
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
            "search/rollout",
            "snapshot/diff",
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

#[cfg(test)]
mod p2m3_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn rpc_line(server: &mut EngineServer, method: &str, params: Value) -> String {
        server
            .handle_line(
                &json!({"jsonrpc":"2.0", "id":1, "method":method, "params":params}).to_string(),
            )
            .unwrap()
    }

    fn rpc(server: &mut EngineServer, method: &str, params: Value) -> Value {
        serde_json::from_str(&rpc_line(server, method, params)).unwrap()
    }

    fn ok(server: &mut EngineServer, method: &str, params: Value) -> Value {
        let response = rpc(server, method, params);
        assert!(response.get("error").is_none(), "{response}");
        response["result"].clone()
    }

    fn create(server: &mut EngineServer, kind: &str, seed: u64, config: Value) -> Value {
        ok(
            server,
            "env/create",
            json!({"env_type":kind, "seed":seed, "config":config}),
        )
    }

    fn scalar_bits(value: &Value) -> u32 {
        (value.as_f64().unwrap() as f32).to_bits()
    }

    fn action(dim: usize, index: usize) -> Vec<f32> {
        (0..dim)
            .map(|axis| match (axis + index) % 5 {
                0 => 1.0,
                1 => -0.5,
                2 => 0.25,
                _ => 0.0,
            })
            .collect()
    }

    #[test]
    fn rollout_thread_parity() {
        for kind in ["physics_arena_3d", "multi_agent_forage"] {
            let mut inline = EngineServer::with_threads(ServerLimits::default(), 1).unwrap();
            let mut parallel = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
            let created = create(&mut inline, kind, 37, json!({}));
            assert_eq!(created, create(&mut parallel, kind, 37, json!({})));
            let env_id = created["env_id"].as_u64().unwrap();
            let dim = created["action_spec"]["dim"].as_u64().unwrap() as usize;
            let query = ok(
                &mut inline,
                "world/query",
                json!({"env_id":env_id,"component":"agent"}),
            );
            let entity = query["entities"][0]["id"].as_u64().unwrap();
            let branches: Vec<_> = (0..64).map(|index| {
                let current = action(dim, index);
                let mut branch = if index % 2 == 0 {
                    json!({"schedule":[{"action":current,"ticks":20},{"action":action(dim,index+1),"ticks":40}]})
                } else {
                    json!({"actions":vec![current;60]})
                };
                match index % 8 {
                    0 => branch["until"] = json!({"any_of":[{"event":"collision"}]}),
                    1 => branch["until"] = json!({"any_of":[{"distance":{"a":entity,"b":entity,"lte":0}}]}),
                    2 => branch["until"] = json!({"any_of":[{"reward_sum":{"gte":-1000000}}]}),
                    3 => branch["until"] = json!({"any_of":[{"tick":32}]}),
                    _ => {},
                }
                branch
            }).collect();
            assert_eq!(branches.len(), 64);
            let params = json!({"env_id":env_id,"branches":branches,"gamma":0.97,
                "return":["reward_sum","discounted_return","steps","tick","terminated","truncated","stop_reason","final_hash","events","final_obs"]});
            let first = rpc_line(&mut inline, "search/rollout", params.clone());
            let second = rpc_line(&mut parallel, "search/rollout", params);
            assert_eq!(first, second, "thread parity for {kind}");
            let response: Value = serde_json::from_str(&first).unwrap();
            assert!(response.get("error").is_none(), "{response}");
            assert_eq!(response["result"]["results"].as_array().unwrap().len(), 64);
            assert_eq!(
                ok(&mut inline, "world/hash", json!({"env_id":env_id})),
                ok(&mut parallel, "world/hash", json!({"env_id":env_id}))
            );
            assert_eq!(ok(&mut inline, "env/list", json!({}))["count"], 1);
            assert_eq!(ok(&mut parallel, "env/list", json!({}))["count"], 1);
        }
    }

    #[test]
    fn search_rollout_is_atomic() {
        let mut server = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
        let created = create(&mut server, "physics_arena_3d", 11, json!({}));
        let env_id = created["env_id"].as_u64().unwrap();
        let _ = ok(&mut server, "snapshot/create", json!({"env_id":env_id}));
        let hash_before = ok(&mut server, "world/hash", json!({"env_id":env_id}));
        let envs_before = ok(&mut server, "env/list", json!({}));
        let snapshots_before = ok(&mut server, "snapshot/list", json!({}));
        let mut branches = vec![json!({"schedule":[{"action":[1,0,0],"ticks":60}]}); 8];
        branches[5] = json!({"schedule":[{"action":[1,0],"ticks":60}]});
        let result = rpc(
            &mut server,
            "search/rollout",
            json!({"env_id":env_id,"branches":branches,"keep":[0]}),
        );
        assert_eq!(result["error"]["code"], -32602);
        assert!(result["error"].to_string().contains('5'), "{result}");
        assert_eq!(
            ok(&mut server, "world/hash", json!({"env_id":env_id})),
            hash_before
        );
        assert_eq!(
            server.envs[&env_id].env.observation(),
            created["observation"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect::<Vec<_>>()
        );
        assert_eq!(ok(&mut server, "env/list", json!({})), envs_before);
        assert_eq!(
            ok(&mut server, "snapshot/list", json!({})),
            snapshots_before
        );
    }

    #[test]
    fn until_collision_stops_at_first_contact() {
        let mut collisions = 0;
        for seed in 1..=20 {
            let mut server = EngineServer::with_threads(ServerLimits::default(), 1).unwrap();
            let config = json!({"arena_half_extent":4,"num_static_obstacles":0,"num_dynamic_obstacles":0,"max_episode_ticks":1200,"goal_radius":0.001});
            let a = create(&mut server, "physics_arena_3d", seed, config.clone())["env_id"]
                .as_u64()
                .unwrap();
            let b = create(&mut server, "physics_arena_3d", seed, config)["env_id"]
                .as_u64()
                .unwrap();
            let mut first = None;
            for _ in 0..1000 {
                let step = ok(
                    &mut server,
                    "env/step",
                    json!({"env_id":a,"action":[1,0,0],"ticks":1}),
                );
                if step["events"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|event| event["type"] == "collision")
                {
                    first = Some(step);
                    break;
                }
                assert_ne!(
                    step["terminated"], true,
                    "seed {seed} ended before collision"
                );
                assert_ne!(
                    step["truncated"], true,
                    "seed {seed} truncated before collision"
                );
            }
            let first = first.unwrap_or_else(|| panic!("seed {seed} produced no collision"));
            collisions += 1;
            let stopped = ok(
                &mut server,
                "env/step",
                json!({"env_id":b,"action":[1,0,0],"ticks":1000,"until":{"any_of":[{"event":"collision"}]}}),
            );
            assert_eq!(stopped["tick"], first["tick"], "seed {seed}");
            assert_eq!(stopped["world_hash"], first["world_hash"], "seed {seed}");
            assert_eq!(stopped["stop_reason"], "until_event");
            let events = stopped["events"].as_array().unwrap();
            assert!(events
                .iter()
                .any(|event| event["type"] == "collision" && event["tick"] == stopped["tick"]));
            assert!(events
                .iter()
                .filter(|event| event["type"] == "collision")
                .all(|event| event["tick"] == stopped["tick"]));
        }
        assert_eq!(collisions, 20, "every seed must actually collide");
    }

    #[test]
    fn schedule_matches_sequential_calls() {
        for kind in ["physics_arena_3d", "multi_agent_forage"] {
            let mut server = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
            let a = create(&mut server, kind, 53, json!({}));
            let b = create(&mut server, kind, 53, json!({}));
            let id_a = a["env_id"].as_u64().unwrap();
            let id_b = b["env_id"].as_u64().unwrap();
            let dim = a["action_spec"]["dim"].as_u64().unwrap() as usize;
            let schedule: Vec<_> = [7u64, 11, 13, 17, 19]
                .into_iter()
                .enumerate()
                .map(|(index, ticks)| json!({"action":action(dim,index),"ticks":ticks}))
                .collect();
            let mut sum = 0.0f32;
            let mut agent_sums: Option<Vec<f32>> = None;
            let mut events = Vec::new();
            let mut segment_rewards = Vec::new();
            let mut last = Value::Null;
            for segment in &schedule {
                let mut params = segment.clone();
                params["env_id"] = json!(id_a);
                let step = ok(&mut server, "env/step", params);
                sum += step["reward"].as_f64().unwrap() as f32;
                if let Some(rewards) = step["per_agent"]["rewards"].as_array() {
                    let sums = agent_sums.get_or_insert_with(|| vec![0.0; rewards.len()]);
                    for (sum, reward) in sums.iter_mut().zip(rewards) {
                        *sum += reward.as_f64().unwrap() as f32;
                    }
                }
                events.extend(step["events"].as_array().unwrap().iter().cloned());
                segment_rewards.push(scalar_bits(&step["reward"]));
                last = step;
            }
            let scheduled = ok(
                &mut server,
                "env/step",
                json!({"env_id":id_b,"schedule":schedule}),
            );
            assert_eq!(scalar_bits(&scheduled["reward"]), sum.to_bits(), "{kind}");
            assert_eq!(scheduled["events"], json!(events), "{kind}");
            for key in [
                "tick",
                "observation",
                "world_hash",
                "terminated",
                "truncated",
            ] {
                assert_eq!(scheduled[key], last[key], "{kind} {key}");
            }
            assert_eq!(scheduled["stop_reason"], "ticks_exhausted");
            let segments = scheduled["segments"].as_array().unwrap();
            assert_eq!(segments.len(), 5);
            for ((segment, ticks), bits) in segments
                .iter()
                .zip([7u64, 11, 13, 17, 19])
                .zip(segment_rewards)
            {
                assert_eq!(segment["ticks_executed"], ticks);
                assert_eq!(scalar_bits(&segment["reward"]), bits);
            }
            if let Some(expected) = agent_sums {
                let actual: Vec<_> = scheduled["per_agent"]["rewards"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(scalar_bits)
                    .collect();
                assert_eq!(
                    actual,
                    expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn snapshot_diff_reports_agent_motion() {
        let mut server = EngineServer::new();
        let env_id = create(
            &mut server,
            "physics_arena_3d",
            17,
            json!({"num_static_obstacles":0,"num_dynamic_obstacles":0}),
        )["env_id"]
            .as_u64()
            .unwrap();
        let before = ok(&mut server, "world/query", json!({"env_id":env_id}));
        let entities = before["entities"].as_array().unwrap();
        let agent = entities
            .iter()
            .find(|entity| entity["role"] == "agent")
            .unwrap();
        let agent_id = agent["id"].as_u64().unwrap();
        let static_ids: Vec<_> = entities
            .iter()
            .filter(|entity| entity["role"] == "obstacle" && entity["flags"]["dynamic"] == 0.0)
            .map(|entity| entity["id"].as_u64().unwrap())
            .collect();
        assert_eq!(static_ids.len(), 5, "floor and four walls");
        let a = ok(&mut server, "snapshot/create", json!({"env_id":env_id}))["snapshot_id"]
            .as_u64()
            .unwrap();
        let _ = ok(
            &mut server,
            "env/step",
            json!({"env_id":env_id,"action":[1,0.5,0],"ticks":45}),
        );
        let after = ok(
            &mut server,
            "world/query",
            json!({"env_id":env_id,"entity_id":agent_id}),
        );
        let b = ok(&mut server, "snapshot/create", json!({"env_id":env_id}))["snapshot_id"]
            .as_u64()
            .unwrap();
        let diff = ok(
            &mut server,
            "snapshot/diff",
            json!({"snapshot_a":a,"snapshot_b":b}),
        );
        assert_eq!(diff["tick_a"], 0);
        assert_eq!(diff["tick_b"], 45);
        assert_eq!(diff["hash_equal"], false);
        let moved = diff["moved"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entity| entity["entity_id"] == agent_id)
            .unwrap();
        for axis in 0..3 {
            let expected = (after["entities"][0]["position"][axis].as_f64().unwrap() as f32)
                - (agent["position"][axis].as_f64().unwrap() as f32);
            let actual = moved["delta"][axis].as_f64().unwrap() as f32;
            assert!(
                (actual - expected).abs() <= 1e-6,
                "axis {axis}: {actual} vs {expected}"
            );
        }
        for list in ["moved", "spawned", "despawned", "velocity_changed"] {
            let entries = diff[list].as_array().unwrap();
            let ids: Vec<_> = entries
                .iter()
                .map(|entry| entry["entity_id"].as_u64().unwrap())
                .collect();
            assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(
                ids.iter().all(|id| !static_ids.contains(id)),
                "static entity in {list}: {ids:?}"
            );
        }
    }

    #[test]
    fn snapshot_diff_reports_entities_without_rigid_bodies() {
        fn bits(value: &Value) -> Option<Vec<u64>> {
            value.as_array().map(|items| {
                items
                    .iter()
                    .map(|item| item.as_f64().unwrap().to_bits())
                    .collect()
            })
        }
        fn ids(list: &Value) -> Vec<u64> {
            list.as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["entity_id"].as_u64().unwrap())
                .collect()
        }
        fn query_ids(query: &Value) -> Vec<u64> {
            query["entities"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entity| entity["id"].as_u64().unwrap())
                .collect()
        }

        for kind in ["physics_arena_3d", "multi_agent_forage"] {
            let mut server = EngineServer::new();
            let env_id = create(&mut server, kind, 3, json!({}))["env_id"]
                .as_u64()
                .unwrap();
            let before = ok(&mut server, "world/query", json!({"env_id":env_id}));
            let a = ok(&mut server, "snapshot/create", json!({"env_id":env_id}))["snapshot_id"]
                .as_u64()
                .unwrap();
            let _ = ok(&mut server, "env/reset", json!({"env_id":env_id,"seed":4}));
            let after = ok(&mut server, "world/query", json!({"env_id":env_id}));
            let b = ok(&mut server, "snapshot/create", json!({"env_id":env_id}))["snapshot_id"]
                .as_u64()
                .unwrap();
            let diff = ok(
                &mut server,
                "snapshot/diff",
                json!({"snapshot_a":a,"snapshot_b":b}),
            );
            let (moved, velocity_changed) = (ids(&diff["moved"]), ids(&diff["velocity_changed"]));
            let (before_ids, after_ids) = (query_ids(&before), query_ids(&after));
            assert_eq!(
                ids(&diff["spawned"]),
                after_ids
                    .iter()
                    .copied()
                    .filter(|id| !before_ids.contains(id))
                    .collect::<Vec<_>>(),
                "{kind} spawned"
            );
            assert_eq!(
                ids(&diff["despawned"]),
                before_ids
                    .iter()
                    .copied()
                    .filter(|id| !after_ids.contains(id))
                    .collect::<Vec<_>>(),
                "{kind} despawned"
            );
            let mut pose_less = 0;
            for entity in before["entities"].as_array().unwrap() {
                let id = entity["id"].as_u64().unwrap();
                let Some(other) = after["entities"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|candidate| candidate["id"] == entity["id"])
                else {
                    continue;
                };
                let pose_changed = bits(&entity["position"]) != bits(&other["position"])
                    || bits(&entity["rotation"]) != bits(&other["rotation"]);
                let velocity_differs = bits(&entity["linvel"]) != bits(&other["linvel"]);
                let context = format!("{kind} entity {id} role {}", entity["role"]);
                assert_eq!(moved.contains(&id), pose_changed, "{context} moved");
                assert_eq!(
                    velocity_changed.contains(&id),
                    velocity_differs,
                    "{context} velocity_changed"
                );
                if entity["rotation"].is_null() && entity["linvel"].is_null() {
                    pose_less += 1;
                    assert!(!velocity_changed.contains(&id), "{context}");
                }
                if entity["role"] == "goal" {
                    assert!(
                        pose_changed,
                        "{context}: reset seed 4 must relocate the goal"
                    );
                    let entry = diff["moved"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|entry| entry["entity_id"] == entity["id"])
                        .unwrap();
                    assert!(entry["from"]["rotation"].is_null(), "{context}");
                    assert!(entry["from"]["linvel"].is_null(), "{context}");
                    for axis in 0..3 {
                        let expected = other["position"][axis].as_f64().unwrap() as f32
                            - entity["position"][axis].as_f64().unwrap() as f32;
                        let actual = entry["delta"][axis].as_f64().unwrap() as f32;
                        assert!(
                            (actual - expected).abs() <= 1e-6,
                            "{context} axis {axis}: {actual} vs {expected}"
                        );
                    }
                }
            }
            assert!(pose_less > 0, "{kind} must contain entities without a body");
        }
    }

    #[test]
    fn step_batch_thread_parity() {
        let mut inline = EngineServer::with_threads(ServerLimits::default(), 1).unwrap();
        let mut parallel = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
        let mut batch = Vec::new();
        for index in 0..16 {
            let kind = if index % 2 == 0 {
                "physics_arena_3d"
            } else {
                "multi_agent_forage"
            };
            let a = create(&mut inline, kind, index + 1, json!({}));
            assert_eq!(a, create(&mut parallel, kind, index + 1, json!({})));
            let dim = a["action_spec"]["dim"].as_u64().unwrap() as usize;
            batch
                .push(json!({"env_id":a["env_id"],"action":action(dim,index as usize),"ticks":50}));
        }
        batch.reverse();
        let first = rpc_line(&mut inline, "env/step_batch", json!({"batch":batch}));
        let second = rpc_line(&mut parallel, "env/step_batch", json!({"batch":batch}));
        assert_eq!(first, second);
        let response: Value = serde_json::from_str(&first).unwrap();
        assert!(response.get("error").is_none(), "{response}");
        let results = response["result"]["results"].as_array().unwrap();
        assert_eq!(results.len(), 16);
        for (result, request) in results.iter().zip(batch) {
            assert_eq!(result["env_id"], request["env_id"]);
        }
    }

    #[test]
    fn rollout_keep_budget_and_capacity_are_atomic() {
        let limits = ServerLimits {
            snapshot_byte_budget: 0,
            ..ServerLimits::default()
        };
        let mut server = EngineServer::with_threads(limits, 8).unwrap();
        let env_id = create(&mut server, "physics_arena_3d", 3, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let before = ok(&mut server, "world/hash", json!({"env_id":env_id}));
        let branches = vec![json!({"schedule":[{"action":[1,0,0],"ticks":2}]}); 2];
        let result = rpc(
            &mut server,
            "search/rollout",
            json!({"env_id":env_id,"branches":branches,"return":[],"keep":[0,1]}),
        );
        assert_eq!(result["error"]["code"], -32004);
        assert_eq!(ok(&mut server, "snapshot/list", json!({}))["count"], 0);
        assert_eq!(
            ok(&mut server, "world/hash", json!({"env_id":env_id})),
            before
        );
        assert_eq!(ok(&mut server, "env/list", json!({}))["count"], 1);

        let mut server = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
        let env_id = create(&mut server, "physics_arena_3d", 3, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let mut root = 0;
        for index in 0..63 {
            let created = ok(&mut server, "snapshot/create", json!({"env_id":env_id}));
            if index == 0 {
                root = created["snapshot_id"].as_u64().unwrap();
            }
        }
        let before = ok(&mut server, "snapshot/list", json!({}));
        let result = rpc(
            &mut server,
            "search/rollout",
            json!({"snapshot_id":root,"branches":branches,"return":[],"keep":[0,1]}),
        );
        assert_eq!(result["error"]["code"], -32004);
        assert_eq!(
            ok(&mut server, "snapshot/list", json!({})),
            before,
            "neither insertion nor eviction is allowed"
        );
        let kept = ok(
            &mut server,
            "search/rollout",
            json!({"snapshot_id":root,"branches":branches,"return":[],"keep":[1]}),
        );
        assert_eq!(kept["kept"].as_array().unwrap().len(), 1);
        assert_eq!(kept["kept"][0]["branch"], 1);
        assert_eq!(kept["kept"][0]["tick"], 2);
        assert!(kept["kept"][0]["world_hash"].as_str().is_some());
        assert_eq!(
            kept["results"],
            json!([{}, {}]),
            "hashes needed for keep are not returned implicitly"
        );
        let listed = ok(&mut server, "snapshot/list", json!({}));
        assert_eq!(listed["count"], 64);
        assert!(listed["snapshots"]
            .as_array()
            .unwrap()
            .iter()
            .all(|snapshot| snapshot["env_id"] == env_id));
        assert_eq!(ok(&mut server, "env/list", json!({}))["count"], 1);
        assert_eq!(
            ok(&mut server, "world/hash", json!({"env_id":env_id}))["tick"],
            0
        );
    }

    #[test]
    fn rollout_done_roots_and_unknown_keys_are_rejected() {
        let mut server = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
        let env_id = create(
            &mut server,
            "physics_arena_3d",
            5,
            json!({"max_episode_ticks":1}),
        )["env_id"]
            .as_u64()
            .unwrap();
        let _ = ok(
            &mut server,
            "env/step",
            json!({"env_id":env_id,"action":[0,0,0]}),
        );
        let snapshot_id = ok(&mut server, "snapshot/create", json!({"env_id":env_id}))
            ["snapshot_id"]
            .as_u64()
            .unwrap();
        let branch = json!({"schedule":[{"action":[0,0,0],"ticks":1}]});
        for root in [json!({"env_id":env_id}), json!({"snapshot_id":snapshot_id})] {
            let mut params = root;
            params["branches"] = json!([branch]);
            assert_eq!(
                rpc(&mut server, "search/rollout", params)["error"]["code"],
                -32005
            );
        }
        let env_id = create(&mut server, "physics_arena_3d", 5, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let before = ok(&mut server, "world/hash", json!({"env_id":env_id}));
        for params in [
            json!({"env_id":env_id,"branches":[branch],"surprise":true}),
            json!({"env_id":env_id,"branches":[{"schedule":[{"action":[0,0,0],"ticks":1}],"surprise":true}]}),
            json!({"env_id":env_id,"branches":[{"schedule":[{"action":[0,0,0],"ticks":1,"surprise":true}]}]}),
            json!({"env_id":env_id,"branches":[{"schedule":[{"action":[0,0,0],"ticks":1}],"until":{"any_of":[{"tick":1,"surprise":true}]}}]}),
            json!({"env_id":env_id,"branches":[branch],"keep":[0,0]}),
            json!({"env_id":env_id,"branches":[branch],"return":["surprise"]}),
            json!({"env_id":env_id,"branches":[branch],"gamma":1.1}),
            json!({"env_id":env_id,"branches":[branch],"gamma":null}),
        ] {
            let response = rpc(&mut server, "search/rollout", params);
            assert_eq!(response["error"]["code"], -32602, "{response}");
            assert_eq!(
                ok(&mut server, "world/hash", json!({"env_id":env_id})),
                before
            );
        }
        assert_eq!(
            rpc(
                &mut server,
                "search/rollout",
                json!({"env_id":env_id,"branches":vec![branch;4097]})
            )["error"]["code"],
            -32004
        );
        assert_eq!(
            rpc(
                &mut server,
                "search/rollout",
                json!({"env_id":env_id,"branches":[{"schedule":[{"action":[0,0,0],"ticks":100001}]}]})
            )["error"]["code"],
            -32004
        );
        assert_eq!(
            ok(&mut server, "world/hash", json!({"env_id":env_id})),
            before
        );
    }

    #[test]
    fn parallel_panics_leave_server_usable() {
        let mut server = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
        let a = create(&mut server, "physics_arena_3d", 7, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let b = create(&mut server, "physics_arena_3d", 9, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let before = ok(&mut server, "world/hash", json!({"env_id":a}));
        server.panic_in_rollout = true;
        let params = json!({"env_id":a,"branches":[{"schedule":[{"action":[1,0,0],"ticks":3}]}]});
        let response = rpc(&mut server, "search/rollout", params.clone());
        assert_eq!(response["error"]["code"], -32603);
        assert_eq!(response["error"]["data"]["env_dropped"], Value::Null);
        assert_eq!(ok(&mut server, "world/hash", json!({"env_id":a})), before);
        assert_eq!(ok(&mut server, "env/list", json!({}))["count"], 2);
        assert_eq!(
            ok(&mut server, "search/rollout", params)["results"][0]["steps"],
            3
        );

        server.envs.get_mut(&a).unwrap().panic_after_advance = true;
        let response = rpc(
            &mut server,
            "env/step_batch",
            json!({"batch":[
                {"env_id":a,"action":[1,0,0],"ticks":3},
                {"env_id":b,"action":[0,1,0],"ticks":3}
            ]}),
        );
        assert_eq!(response["error"]["code"], -32603);
        assert_eq!(response["error"]["data"]["env_dropped"], a);
        assert_eq!(
            rpc(&mut server, "world/hash", json!({"env_id":a}))["error"]["code"],
            -32002
        );
        assert_eq!(
            ok(&mut server, "world/hash", json!({"env_id":b}))["tick"],
            3
        );
        assert_eq!(ok(&mut server, "env/list", json!({}))["count"], 1);
        let recovered = ok(
            &mut server,
            "env/step_batch",
            json!({"batch":[{"env_id":b,"action":[0,0,0],"ticks":2}]}),
        );
        assert_eq!(recovered["results"][0]["tick"], 5);
    }

    #[test]
    fn schedule_event_cap_is_request_wide() {
        let limits = ServerLimits {
            max_events: 1,
            ..ServerLimits::default()
        };
        let mut server = EngineServer::with_threads(limits, 1).unwrap();
        let config = json!({"max_episode_ticks":120,"goal_radius":0.001,"num_static_obstacles":0,"num_dynamic_obstacles":0});
        let a = create(&mut server, "physics_arena_3d", 4, config.clone())["env_id"]
            .as_u64()
            .unwrap();
        let b = create(&mut server, "physics_arena_3d", 4, config)["env_id"]
            .as_u64()
            .unwrap();
        let segment = json!({"action":[1.0,0.3,0.2],"ticks":60});
        let first = ok(
            &mut server,
            "env/step",
            json!({"env_id":a,"action":segment["action"],"ticks":60}),
        );
        let second = ok(
            &mut server,
            "env/step",
            json!({"env_id":a,"action":segment["action"],"ticks":60}),
        );
        let mut separate_events = first["events"].as_array().unwrap().clone();
        separate_events.extend(second["events"].as_array().unwrap().iter().cloned());
        assert!(
            separate_events.len() > 1,
            "separate request caps must permit more than one event: {separate_events:?}"
        );
        let scheduled = ok(
            &mut server,
            "env/step",
            json!({"env_id":b,"schedule":[segment,segment]}),
        );
        assert_eq!(scheduled["events"], json!(&separate_events[..1]));
        assert_eq!(scheduled["events"].as_array().unwrap().len(), 1);
        assert_eq!(scheduled["events_truncated"], true);
        assert_eq!(scheduled["world_hash"], second["world_hash"]);
        assert_eq!(scheduled["tick"], 120);
    }

    fn role_entity(server: &mut EngineServer, env_id: u64, role: &str) -> u64 {
        ok(
            server,
            "world/query",
            json!({"env_id":env_id,"component":role}),
        )["entities"][0]["id"]
            .as_u64()
            .unwrap()
    }

    fn position_of(server: &mut EngineServer, env_id: u64, entity: u64) -> [f32; 3] {
        let query = ok(
            server,
            "world/query",
            json!({"env_id":env_id,"entity_id":entity}),
        );
        let position = &query["entities"][0]["position"];
        std::array::from_fn(|axis| position[axis].as_f64().unwrap() as f32)
    }

    fn squared_distance(a: [f32; 3], b: [f32; 3]) -> f64 {
        (0..3).fold(0.0, |sum, axis| {
            let delta = f64::from(b[axis]) - f64::from(a[axis]);
            sum + delta * delta
        })
    }

    #[test]
    fn distance_until_reads_positions_of_entities_without_bodies() {
        for (kind, role) in [
            ("physics_arena_3d", "goal"),
            ("multi_agent_forage", "drop_site"),
        ] {
            let mut server = EngineServer::with_threads(ServerLimits::default(), 4).unwrap();
            let created = create(&mut server, kind, 3, json!({}));
            let env_id = created["env_id"].as_u64().unwrap();
            let dim = created["action_spec"]["dim"].as_u64().unwrap() as usize;
            let agent = role_entity(&mut server, env_id, "agent");
            let marker = role_entity(&mut server, env_id, role);
            let marker_position = position_of(&mut server, env_id, marker);
            let raw = engine_core::EntityId::from_raw(marker).unwrap();
            assert!(
                server.envs[&env_id]
                    .env
                    .physics()
                    .translation(raw)
                    .is_none(),
                "{kind}: the {role} must have no rigid body"
            );
            // Both slots negative drives the agent steadily toward the marker.
            let mut action = vec![0.0f32; dim];
            action[0] = -1.0;
            action[1] = -1.0;

            // The expected stop comes from a twin stepped one tick at a time and
            // measured through `world/query`, a source independent of the grammar.
            let twin = create(&mut server, kind, 3, json!({}))["env_id"]
                .as_u64()
                .unwrap();
            let distances: Vec<f64> = (0..30)
                .map(|_| {
                    ok(
                        &mut server,
                        "env/step",
                        json!({"env_id":twin,"action":action,"ticks":1}),
                    );
                    squared_distance(
                        position_of(&mut server, twin, agent),
                        position_of(&mut server, twin, marker),
                    )
                })
                .collect();
            let nearest = distances[..20].iter().copied().fold(f64::MAX, f64::min);
            let mut lte = nearest.sqrt() as f32;
            while f64::from(lte) * f64::from(lte) < nearest {
                lte = f32::from_bits(lte.to_bits() + 1);
            }
            let limit = f64::from(lte) * f64::from(lte);
            let expected_steps = distances.iter().position(|d| *d <= limit).unwrap() as u64 + 1;
            assert!(
                (2..=20).contains(&expected_steps),
                "{kind}: the stop must fall mid-run, got {expected_steps}"
            );

            let mut offset = marker_position;
            offset[0] += 3.0;
            let until = |distance: Value| json!({"any_of":[{"distance":distance}]});
            let lte = f64::from(lte);
            let schedule = json!([{"action":action,"ticks":30}]);
            let branches = json!([
                {"schedule":schedule,"until":until(json!({"a":agent,"b":marker,"lte":lte}))},
                {"schedule":schedule,"until":until(json!({"a":marker,"b":agent,"lte":lte}))},
                {"schedule":schedule,"until":until(json!({"a":marker,"b":marker_position,"lte":0}))},
                {"schedule":schedule,"until":until(json!({"a":marker,"b":offset,"lte":2.9}))},
                {"schedule":schedule,"until":until(json!({"a":marker,"b":offset,"lte":3.1}))},
            ]);
            let before = ok(&mut server, "world/hash", json!({"env_id":env_id}));
            let results = ok(
                &mut server,
                "search/rollout",
                json!({"env_id":env_id,"branches":branches,
                    "return":["steps","tick","stop_reason","final_hash"]}),
            );
            let results = results["results"].as_array().unwrap();
            for index in [0, 1] {
                assert_eq!(results[index]["steps"], expected_steps, "{kind} {index}");
                assert_eq!(results[index]["stop_reason"], "until_distance");
            }
            for index in [2, 4] {
                assert_eq!(results[index]["steps"], 1, "{kind} {index}");
                assert_eq!(results[index]["stop_reason"], "until_distance");
            }
            assert_eq!(results[3]["steps"], 30, "{kind}");
            assert_eq!(results[3]["stop_reason"], "ticks_exhausted");
            assert_eq!(
                ok(&mut server, "world/hash", json!({"env_id":env_id})),
                before
            );

            // env/step takes the same grammar and lands on the same state.
            let stepped = create(&mut server, kind, 3, json!({}))["env_id"]
                .as_u64()
                .unwrap();
            let step = ok(
                &mut server,
                "env/step",
                json!({"env_id":stepped,"action":action,"ticks":30,
                    "until":until(json!({"a":agent,"b":marker,"lte":lte}))}),
            );
            assert_eq!(step["stop_reason"], "until_distance", "{kind}");
            assert_eq!(step["tick"], results[0]["tick"], "{kind}");
            assert_eq!(step["world_hash"], results[0]["final_hash"], "{kind}");
            let step = ok(
                &mut server,
                "env/step",
                json!({"env_id":stepped,"action":action,"ticks":30,
                    "until":until(json!({"a":marker,"b":[0,0,0],"lte":1000000}))}),
            );
            assert_eq!(step["stop_reason"], "until_distance", "{kind}");
            assert_eq!(step["tick"], expected_steps + 1, "{kind}");
        }
    }

    #[test]
    fn distance_until_names_entities_that_have_no_position() {
        let mut server = EngineServer::with_threads(ServerLimits::default(), 2).unwrap();
        let created = create(&mut server, "multi_agent_forage", 3, json!({}));
        let env_id = created["env_id"].as_u64().unwrap();
        let dim = created["action_spec"]["dim"].as_u64().unwrap() as usize;
        let agent = role_entity(&mut server, env_id, "agent");
        let score = role_entity(&mut server, env_id, "team_score");
        for (a, b, text) in [
            (score, agent, "entity a"),
            (agent, score, "entity b"),
            (agent, 9_999_999, "entity b"),
        ] {
            let until = json!({"any_of":[{"distance":{"a":a,"b":b,"lte":1}}]});
            let response = rpc(
                &mut server,
                "search/rollout",
                json!({"env_id":env_id,"branches":[{"schedule":[{"action":vec![0.0f32; dim],"ticks":1}],"until":until}]}),
            );
            assert_eq!(response["error"]["code"], -32602, "{response}");
            let message = response["error"]["message"].as_str().unwrap();
            assert!(
                message.contains(text) && message.contains("no position"),
                "{message}"
            );
        }
    }

    #[test]
    fn rollout_marker_distance_thread_parity() {
        for (kind, role) in [
            ("physics_arena_3d", "goal"),
            ("multi_agent_forage", "drop_site"),
        ] {
            let mut inline = EngineServer::with_threads(ServerLimits::default(), 1).unwrap();
            let mut parallel = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
            let created = create(&mut inline, kind, 3, json!({}));
            assert_eq!(created, create(&mut parallel, kind, 3, json!({})));
            let env_id = created["env_id"].as_u64().unwrap();
            let dim = created["action_spec"]["dim"].as_u64().unwrap() as usize;
            let agent = role_entity(&mut inline, env_id, "agent");
            let marker = role_entity(&mut inline, env_id, role);
            let branches: Vec<_> = (0..32)
                .map(|index| {
                    let current = action(dim, index);
                    let (a, b) = if index % 2 == 0 {
                        (agent, marker)
                    } else {
                        (marker, agent)
                    };
                    let mut branch = if index % 4 < 2 {
                        json!({"schedule":[{"action":current,"ticks":25},{"action":action(dim,index+1),"ticks":25}]})
                    } else {
                        json!({"actions":vec![current;50]})
                    };
                    let lte = 0.5 + (index % 8) as f64 * 2.0;
                    branch["until"] = json!({"any_of":[{"distance":{"a":a,"b":b,"lte":lte}}]});
                    branch
                })
                .collect();
            let params = json!({"env_id":env_id,"branches":branches,"gamma":0.97,
                "return":["reward_sum","discounted_return","steps","tick","terminated","truncated","stop_reason","final_hash","events","final_obs"]});
            let first = rpc_line(&mut inline, "search/rollout", params.clone());
            let second = rpc_line(&mut parallel, "search/rollout", params);
            assert_eq!(first, second, "thread parity for {kind}");
            let response: Value = serde_json::from_str(&first).unwrap();
            assert!(response.get("error").is_none(), "{response}");
            let results = response["result"]["results"].as_array().unwrap();
            let stopped = results
                .iter()
                .filter(|result| result["stop_reason"] == "until_distance")
                .count();
            assert!(
                (1..32).contains(&stopped),
                "{kind}: {stopped} of 32 branches stopped on distance, the case must mix both outcomes"
            );
        }
    }

    #[test]
    fn rollout_rejects_repeated_and_oversized_return_lists_before_stepping() {
        let mut server = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
        let env_id = create(&mut server, "physics_arena_3d", 11, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let hash = ok(&mut server, "world/hash", json!({"env_id":env_id}));
        let branches = json!([{"schedule":[{"action":[1,0,0],"ticks":3}]}]);
        let every_field = [
            "reward_sum",
            "discounted_return",
            "steps",
            "tick",
            "terminated",
            "truncated",
            "stop_reason",
            "final_hash",
            "events",
            "final_obs",
        ];
        let mut eleven = every_field.to_vec();
        eleven.push("tick");
        let oversized: Vec<&str> = std::iter::repeat_n("tick", 20_000).collect();
        for (list, text) in [
            (json!(["tick", "tick"]), "duplicate return field `tick`"),
            (
                json!(["steps", "tick", "steps"]),
                "duplicate return field `steps`",
            ),
            (json!(eleven), "at most 10"),
            (json!(oversized), "at most 10"),
        ] {
            server.panic_in_rollout = true;
            let response = rpc(
                &mut server,
                "search/rollout",
                json!({"env_id":env_id,"branches":branches,"return":list}),
            );
            assert_eq!(response["error"]["code"], -32602, "{response}");
            assert!(
                response["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(text),
                "{response}"
            );
            assert!(
                server.panic_in_rollout,
                "validation must fail before the rollout starts"
            );
            assert_eq!(
                ok(&mut server, "world/hash", json!({"env_id":env_id})),
                hash
            );
        }
        server.panic_in_rollout = false;
        let all = ok(
            &mut server,
            "search/rollout",
            json!({"env_id":env_id,"branches":branches,"return":every_field}),
        );
        let result = all["results"][0].as_object().unwrap();
        assert!(every_field.iter().all(|field| result.contains_key(*field)));
        // `events` brings its `events_truncated` flag along.
        assert_eq!(result.len(), every_field.len() + 1);
        assert!(result.contains_key("events_truncated"));
        let unknown = rpc(
            &mut server,
            "search/rollout",
            json!({"env_id":env_id,"branches":branches,"return":["tick","speed"]}),
        );
        assert_eq!(unknown["error"]["code"], -32602, "{unknown}");
    }

    #[test]
    fn until_lists_are_capped_before_stepping() {
        let limit = engine_vec::MAX_UNTIL_CONDITIONS;
        assert_eq!(limit, 64);
        let mut server = EngineServer::with_threads(ServerLimits::default(), 8).unwrap();
        let config = json!({"max_episode_ticks":100_000});
        let env_id = create(&mut server, "physics_arena_3d", 3, config)["env_id"]
            .as_u64()
            .unwrap();
        let other = create(&mut server, "physics_arena_3d", 4, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let find = |server: &mut EngineServer, component: &str| {
            ok(
                server,
                "world/query",
                json!({"env_id":env_id,"component":component}),
            )["entities"][0]["id"]
                .as_u64()
                .unwrap()
        };
        let agent = find(&mut server, "agent");
        let goal = find(&mut server, "goal");
        let until = |count: usize| json!({"any_of":vec![json!({"distance":{"a":agent,"b":goal,"lte":0}}); count]});
        let hash = ok(&mut server, "world/hash", json!({"env_id":env_id}));
        let other_hash = ok(&mut server, "world/hash", json!({"env_id":other}));
        let rejected = |response: &Value, count: usize| {
            assert_eq!(response["error"]["code"], -32602, "{count}: {response}");
            assert!(
                response["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("at most 64"),
                "{response}"
            );
        };

        // The reviewed worst case: 4,096 distance conditions on a full-budget
        // step must be refused with the environment untouched.
        for count in [limit + 1, 4096] {
            let response = rpc(
                &mut server,
                "env/step",
                json!({"env_id":env_id,"action":[0,0,0],"ticks":100_000,"until":until(count)}),
            );
            rejected(&response, count);
            assert_eq!(
                response["error"]["data"],
                json!({"limit":limit,"got":count})
            );
            assert_eq!(
                ok(&mut server, "world/hash", json!({"env_id":env_id})),
                hash
            );
        }
        let response = rpc(
            &mut server,
            "env/step",
            json!({"env_id":env_id,"schedule":[{"action":[0,0,0],"ticks":100_000}],"until":until(4096)}),
        );
        rejected(&response, 4096);

        // Rollout: the oversized list sits in a late branch, so the whole request
        // fails validation and the injected pool panic proves nothing was stepped.
        let plain = json!({"schedule":[{"action":[0,0,0],"ticks":2}]});
        let mut late = plain.clone();
        late["until"] = until(4096);
        server.panic_in_rollout = true;
        let response = rpc(
            &mut server,
            "search/rollout",
            json!({"env_id":env_id,"branches":[plain, plain, late],"keep":[0]}),
        );
        rejected(&response, 4096);
        assert!(
            response["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("branch 2:"),
            "{response}"
        );
        assert_eq!(response["error"]["data"]["branch"], 2);
        assert!(server.panic_in_rollout, "the rollout must not start");
        server.panic_in_rollout = false;

        // Batch: one oversized entry rejects the whole batch, advancing no env.
        let response = rpc(
            &mut server,
            "env/step_batch",
            json!([
                {"env_id":other,"action":[0,0,0],"ticks":2},
                {"env_id":env_id,"action":[0,0,0],"ticks":2,"until":until(limit + 1)},
            ]),
        );
        rejected(&response, limit + 1);
        assert_eq!(
            ok(&mut server, "world/hash", json!({"env_id":env_id})),
            hash
        );
        assert_eq!(
            ok(&mut server, "world/hash", json!({"env_id":other})),
            other_hash
        );

        // Exactly the cap is still accepted by every entry point.
        let step = ok(
            &mut server,
            "env/step",
            json!({"env_id":env_id,"action":[0,0,0],"ticks":3,"until":until(limit)}),
        );
        assert_eq!(step["ticks_executed"], 3);
        assert_eq!(step["stop_reason"], "ticks_exhausted");
        let rolled = ok(
            &mut server,
            "search/rollout",
            json!({"env_id":env_id,"branches":[{"schedule":[{"action":[0,0,0],"ticks":3}],"until":until(limit)}]}),
        );
        assert_eq!(rolled["results"][0]["steps"], 3);
        let batch = ok(
            &mut server,
            "env/step_batch",
            json!([{"env_id":other,"action":[0,0,0],"ticks":3,"until":until(limit)}]),
        );
        assert_eq!(batch["results"][0]["ticks_executed"], 3);
    }

    #[test]
    fn env_step_and_batch_ignore_unknown_request_keys() {
        // P2-M3 adds `until` and `schedule` but keeps the pre-existing contract
        // that extra top-level keys on `env/step` and on each `env/step_batch`
        // entry are ignored; only the nested `until` and `schedule` grammars
        // are strict. Typed schemas are P2-M4's decision, not this one's.
        let mut server = EngineServer::with_threads(ServerLimits::default(), 2).unwrap();
        let env_id = create(&mut server, "physics_arena_3d", 9, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let other = create(&mut server, "physics_arena_3d", 10, json!({}))["env_id"]
            .as_u64()
            .unwrap();
        let step = ok(
            &mut server,
            "env/step",
            json!({"env_id":env_id,"action":[0,0,0],"ticks":2,"note":"x"}),
        );
        assert_eq!(step["tick"], 2);
        assert_eq!(step["ticks_executed"], 2);
        let batch = ok(
            &mut server,
            "env/step_batch",
            json!([{"env_id":env_id,"action":[0,0,0],"ticks":1,"note":"x"},
                   {"env_id":other,"action":[0,0,0],"ticks":3,"untill":{"any_of":[{"tick":1}]}}]),
        );
        assert_eq!(batch["results"][0]["tick"], 3);
        assert_eq!(batch["results"][1]["tick"], 3);
        assert_eq!(batch["results"][1]["ticks_executed"], 3);

        let before = ok(&mut server, "world/hash", json!({"env_id":env_id}));
        for params in [
            json!({"env_id":env_id,"action":[0,0,0],"until":{"any_of":[{"tick":1,"note":"x"}]}}),
            json!({"env_id":env_id,"action":[0,0,0],"until":{"anyof":[{"tick":1}]}}),
            json!({"env_id":env_id,"schedule":[{"action":[0,0,0],"ticks":1,"note":"x"}]}),
            json!({"env_id":env_id,"schedule":[{"action":[0,0,0],"ticks":1}],"ticks":1}),
        ] {
            let response = rpc(&mut server, "env/step", params);
            assert_eq!(response["error"]["code"], -32602, "{response}");
        }
        assert_eq!(
            ok(&mut server, "world/hash", json!({"env_id":env_id})),
            before
        );
    }
}

#[cfg(test)]
mod p2m4_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    const META: &str = "io.modelcontextprotocol/protocolVersion";
    const CAPS: &str = "io.modelcontextprotocol/clientCapabilities";

    fn rpc(server: &mut EngineServer, method: &str, params: Value) -> Value {
        let line = server
            .handle_line(
                &json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string(),
            )
            .unwrap();
        serde_json::from_str(&line).unwrap()
    }

    fn call_tool(server: &mut EngineServer, name: &str, arguments: Value) -> Value {
        let response = rpc(
            server,
            "tools/call",
            json!({"name":name,"arguments":arguments}),
        );
        assert!(response.get("error").is_none(), "{response}");
        response["result"].clone()
    }

    fn created_arena(server: &mut EngineServer) -> u64 {
        let result = call_tool(server, "env_create", json!({"env_type":"physics_arena_3d"}));
        assert_eq!(result["isError"], false, "{result}");
        result["structuredContent"]["env_id"].as_u64().unwrap()
    }

    #[test]
    fn initialize_never_echoes_an_unsupported_version() {
        let mut server = EngineServer::new();
        for requested in [
            json!("1900-01-01"),
            json!("2024-11-05"),
            json!("2026-07-28"),
            json!(""),
            json!(7),
            Value::Null,
        ] {
            let response = rpc(
                &mut server,
                "initialize",
                json!({"protocolVersion": requested, "capabilities": {}}),
            );
            assert_eq!(
                response["result"]["protocolVersion"], "2025-11-25",
                "requested {requested}"
            );
        }
        let response = rpc(&mut server, "initialize", Value::Null);
        assert_eq!(response["result"]["protocolVersion"], "2025-11-25");
        for supported in ["2025-06-18", "2025-11-25"] {
            let response = rpc(
                &mut server,
                "initialize",
                json!({"protocolVersion": supported}),
            );
            assert_eq!(response["result"]["protocolVersion"], supported);
        }
    }

    #[test]
    fn engine_info_reports_the_supported_versions() {
        let mut server = EngineServer::new();
        let info = rpc(&mut server, "engine/info", Value::Null)["result"].clone();
        assert_eq!(
            info["mcp"]["supported_versions"],
            json!(["2026-07-28", "2025-11-25", "2025-06-18"])
        );
        assert_eq!(
            info["mcp"]["handshake_versions"].as_array().unwrap().len(),
            2
        );
        let listed = rpc(&mut server, "tools/list", Value::Null)["result"]["tools"]
            .as_array()
            .unwrap()
            .len();
        assert_eq!(info["mcp"]["tools"], listed);
    }

    #[test]
    fn tools_list_stays_within_16_kb() {
        const LIMIT: usize = 16 * 1024;
        let handshake = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
        let stateless = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/list",
            "params": {"_meta": {META: "2026-07-28", CAPS: {}}}
        })
        .to_string();
        let mut server = EngineServer::new();
        for (era, request) in [("handshake", handshake), ("stateless", stateless.as_str())] {
            let line = server.handle_line(request).unwrap();
            println!(
                "tools/list era={era} bytes={} tools={} limit={LIMIT}",
                line.len(),
                tools::listed_count()
            );
            let response: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(
                response["result"].get("resultType").is_some(),
                era == "stateless",
                "the {era} request must take the {era} path"
            );
            assert!(
                line.len() <= LIMIT,
                "{era} tools/list is {} bytes, limit {LIMIT}",
                line.len()
            );
        }
    }

    #[test]
    fn every_tool_has_typed_schemas() {
        let mut server = EngineServer::new();
        let info = rpc(&mut server, "engine/info", Value::Null)["result"].clone();
        let methods: Vec<String> = info["methods"]
            .as_array()
            .unwrap()
            .iter()
            .map(|method| method.as_str().unwrap().replace('/', "_"))
            .collect();
        let read_only = [
            "engine_info",
            "env_list",
            "world_query",
            "world_hash",
            "snapshot_list",
            "snapshot_diff",
            "sensor_capture",
            "env_metrics",
        ];
        let mut names = Vec::new();
        for tool in tools::catalogue() {
            names.push(tool.name);
            let definition = &tool.definition;
            assert!(!definition["description"].as_str().unwrap().is_empty());
            assert!(!definition["title"].as_str().unwrap().is_empty());
            for key in ["inputSchema", "outputSchema"] {
                assert_eq!(definition[key]["type"], "object", "{} {key}", tool.name);
                assert!(
                    definition[key].get("$schema").is_none(),
                    "MCP defaults to 2020-12 without $schema"
                );
            }
            assert_ne!(
                definition["inputSchema"]["additionalProperties"],
                json!(true),
                "{} must not accept arbitrary properties",
                tool.name
            );
            for combinator in ["oneOf", "anyOf", "allOf"] {
                assert!(
                    definition["inputSchema"].get(combinator).is_none(),
                    "{} has a root {combinator}: Anthropic's API rejects such an                      input_schema with a 400 that fails the whole request, not only this tool",
                    tool.name
                );
            }
            let properties = definition["inputSchema"]["properties"].as_object();
            if let Some(properties) = properties {
                assert!(
                    properties
                        .values()
                        .any(|property| property["description"].is_string()),
                    "{} has no described property",
                    tool.name
                );
            }
            assert_eq!(
                definition["annotations"]["readOnlyHint"] == true,
                read_only.contains(&tool.name),
                "readOnlyHint for {}",
                tool.name
            );
            assert!(definition["outputSchema"]["required"].is_array());
        }
        for method in &methods {
            assert!(names.contains(&method.as_str()), "no tool for {method}");
        }
        assert_eq!(names.len(), methods.len());
    }

    /// Visits every object schema below `schema`, with the property names it declares.
    fn visit_properties(schema: &Value, visit: &mut dyn FnMut(&str, &Value)) {
        match schema {
            Value::Object(map) => {
                if let Some(properties) = map.get("properties").and_then(Value::as_object) {
                    for (name, property) in properties {
                        visit(name, property);
                    }
                }
                for value in map.values() {
                    visit_properties(value, visit);
                }
            }
            Value::Array(items) => items.iter().for_each(|item| visit_properties(item, visit)),
            _ => {}
        }
    }

    #[test]
    fn input_handles_are_non_negative_integers_in_every_schema() {
        // The parsers reject a negative handle, so a schema that allowed one would
        // advertise a call the server refuses (I11).
        let handles = [
            "env_id",
            "snapshot_id",
            "snapshot_a",
            "snapshot_b",
            "entity_id",
            "agent_index",
        ];
        let mut seen = 0;
        for tool in tools::catalogue() {
            visit_properties(&tool.definition["inputSchema"], &mut |name, property| {
                if handles.contains(&name) {
                    seen += 1;
                    assert_eq!(property["type"], "integer", "{} {name}", tool.name);
                    assert_eq!(property["minimum"], 0, "{} {name}", tool.name);
                }
            });
        }
        assert!(seen >= 20, "only {seen} handle properties found");
    }

    #[test]
    fn until_conditions_are_four_closed_shapes() {
        // `search::parse_until` accepts exactly these key sets; the schema must not
        // describe mixed or open conditions it would reject.
        let step = tools::find("env_step").unwrap();
        let condition =
            &step.definition["inputSchema"]["properties"]["until"]["properties"]["any_of"]["items"];
        let shapes = condition["oneOf"].as_array().unwrap();
        let mut required: Vec<String> = shapes
            .iter()
            .map(|shape| {
                assert_eq!(shape["required"].as_array().unwrap().len(), 1, "{shape}");
                shape["required"][0].as_str().unwrap().to_string()
            })
            .collect();
        required.sort();
        assert_eq!(required, ["distance", "event", "reward_sum", "tick"]);
        for key in ["distance", "reward_sum", "tick"] {
            let shape = shapes
                .iter()
                .find(|shape| shape["required"][0] == key)
                .unwrap();
            // One required key and at most one key: a closed single-key object.
            assert_eq!(shape["maxProperties"], 1, "{key}");
            assert_eq!(shape["properties"].as_object().unwrap().len(), 1, "{key}");
        }
        for key in ["distance", "reward_sum"] {
            let shape = shapes
                .iter()
                .find(|shape| shape["required"][0] == key)
                .unwrap();
            assert_eq!(
                shape["properties"][key]["additionalProperties"], false,
                "{key}"
            );
        }
        let event = shapes
            .iter()
            .find(|shape| shape["required"][0] == "event")
            .unwrap();
        assert_eq!(event["additionalProperties"], false);
        let mut keys: Vec<&String> = event["properties"].as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["entity", "event"]);
        // The batch entry's second branch excludes `ticks` like the parser does.
        let batch = tools::find("env_step_batch").unwrap();
        let entry = &batch.definition["inputSchema"]["properties"]["batch"]["items"];
        assert_eq!(entry["oneOf"][1]["not"]["required"], json!(["ticks"]));
    }

    #[test]
    fn integral_floats_are_accepted_where_the_schema_says_integer() {
        // JSON Schema's `integer` includes 2.0, so a client that serialises a whole
        // number as a float is not rejected for a schema-valid call.
        let mut server = EngineServer::new();
        let env_id = created_arena(&mut server);
        let stepped = call_tool(
            &mut server,
            "env_step",
            json!({
                "env_id": env_id as f64,
                "action": [0.0, 0.0, 0.0],
                "ticks": 5.0,
                "until": {"any_of": [{"tick": 2.0}]}
            }),
        );
        assert_eq!(stepped["isError"], false, "{stepped}");
        assert_eq!(stepped["structuredContent"]["ticks_executed"], 2);
        assert_eq!(stepped["structuredContent"]["stop_reason"], "until_tick");
        let hashed = call_tool(&mut server, "world_hash", json!({"env_id": 1.0}));
        assert_eq!(hashed["isError"], false, "{hashed}");
        // Anything that is not a non-negative integer stays an error.
        for bad in [json!(1.5), json!(-1.0), json!(-1), json!(1e300), json!(0.1)] {
            let result = call_tool(
                &mut server,
                "env_step",
                json!({"env_id": env_id, "action": [0.0, 0.0, 0.0], "ticks": bad}),
            );
            assert_eq!(result["isError"], true, "ticks {bad}: {result}");
        }
        let negative = call_tool(&mut server, "world_hash", json!({"env_id": -1}));
        assert_eq!(negative["isError"], true, "{negative}");
    }

    #[test]
    fn world_query_refuses_filters_it_cannot_apply() {
        // A filter that is ignored silently hands back every entity, so a wrong
        // type or a bad radius is an error whether or not `center` is present.
        let mut server = EngineServer::new();
        let env_id = created_arena(&mut server);
        let everything = call_tool(&mut server, "world_query", json!({"env_id": env_id}));
        let total = everything["structuredContent"]["count"].as_u64().unwrap();
        assert!(total > 1, "{everything}");
        let agents = call_tool(
            &mut server,
            "world_query",
            json!({"env_id": env_id, "component": "agent"}),
        );
        assert_eq!(agents["isError"], false, "{agents}");
        assert!(agents["structuredContent"]["count"].as_u64().unwrap() < total);
        for component in [json!(5), json!(["agent"]), json!({"r": 1}), json!(true)] {
            let arguments = json!({"env_id": env_id, "component": component});
            let result = call_tool(&mut server, "world_query", arguments.clone());
            assert_eq!(result["isError"], true, "component {component}: {result}");
            assert!(
                result["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains("`component` must be a string"),
                "{result}"
            );
            let direct = rpc(&mut server, "world/query", arguments);
            assert_eq!(
                direct["error"]["code"], -32602,
                "direct {component}: {direct}"
            );
        }
        for radius in [json!("x"), json!([1]), json!(true), json!(-1)] {
            let alone = json!({"env_id": env_id, "radius": radius});
            let with_center = json!({"env_id": env_id, "center": [0, 0, 0], "radius": radius});
            for arguments in [alone, with_center] {
                let result = call_tool(&mut server, "world_query", arguments.clone());
                assert_eq!(result["isError"], true, "{arguments}: {result}");
                let direct = rpc(&mut server, "world/query", arguments.clone());
                assert_eq!(
                    direct["error"]["code"], -32602,
                    "direct {arguments}: {direct}"
                );
            }
        }
        // A valid radius without `center` filters nothing, as before; `null` is
        // absent (I11).
        for arguments in [
            json!({"env_id": env_id, "radius": 3.0}),
            json!({"env_id": env_id, "radius": null, "component": null}),
        ] {
            let result = call_tool(&mut server, "world_query", arguments);
            assert_eq!(result["isError"], false, "{result}");
            assert_eq!(result["structuredContent"]["count"], total);
        }
        let near = call_tool(
            &mut server,
            "world_query",
            json!({"env_id": env_id, "center": [0, 0, 0], "radius": 0.0}),
        );
        assert_eq!(near["isError"], false, "{near}");
        let without_radius = call_tool(
            &mut server,
            "world_query",
            json!({"env_id": env_id, "center": [0, 0, 0]}),
        );
        assert_eq!(without_radius["isError"], true, "{without_radius}");
    }

    #[test]
    fn an_empty_batch_steps_nothing_and_the_schema_allows_it() {
        let mut server = EngineServer::new();
        let schema = tools::find("env_step_batch").unwrap().definition["inputSchema"].clone();
        assert_eq!(
            schema["properties"]["batch"]["minItems"]
                .as_u64()
                .unwrap_or(0),
            0,
            "the parser accepts an empty batch, so the schema must not require an entry"
        );
        let result = call_tool(&mut server, "env_step_batch", json!({"batch": []}));
        assert_eq!(result["isError"], false, "{result}");
        assert_eq!(result["structuredContent"], json!({"results": []}));
        for params in [json!([]), json!({"batch": []})] {
            let direct = rpc(&mut server, "env/step_batch", params);
            assert_eq!(direct["result"], json!({"results": []}), "{direct}");
        }
    }

    #[test]
    fn env_metrics_reads_null_as_no_filter_like_snapshot_list() {
        let mut server = EngineServer::new();
        let first = created_arena(&mut server);
        let second = created_arena(&mut server);
        for tool in ["env_metrics", "snapshot_list"] {
            let result = call_tool(&mut server, tool, json!({"env_id": null}));
            assert_eq!(result["isError"], false, "{tool}: {result}");
        }
        let all = call_tool(&mut server, "env_metrics", json!({"env_id": null}));
        assert_eq!(
            all["structuredContent"]["envs"].as_array().unwrap().len(),
            2
        );
        let one = call_tool(&mut server, "env_metrics", json!({"env_id": second}));
        let envs = one["structuredContent"]["envs"].as_array().unwrap();
        assert_eq!(envs.len(), 1);
        assert_eq!(envs[0]["env_id"], second);
        assert_ne!(first, second);
        for bad in [json!("x"), json!(-1), json!(1.5), json!(true)] {
            let result = call_tool(&mut server, "env_metrics", json!({"env_id": bad}));
            assert_eq!(result["isError"], true, "env_id {bad}: {result}");
        }
    }

    #[cfg(feature = "vision-cpu")]
    #[test]
    fn sensor_capture_clamps_the_frame_size_into_the_schema_range() {
        // Documented in I11: the schema says 1..=256, the parser clamps.
        let mut server = EngineServer::new();
        let env_id = created_arena(&mut server);
        for (width, height, expected) in [
            (1000, 2, (256, 2)),
            (0, 2, (1, 2)),
            (2, 1000, (2, 256)),
            (2, 0, (2, 1)),
        ] {
            let result = call_tool(
                &mut server,
                "sensor_capture",
                json!({"env_id": env_id, "width": width, "height": height}),
            );
            assert_eq!(result["isError"], false, "{width}x{height}: {result}");
            assert_eq!(result["structuredContent"]["width"], expected.0);
            assert_eq!(result["structuredContent"]["height"], expected.1);
        }
    }

    #[test]
    fn tools_call_returns_structured_content_and_matching_text() {
        let mut server = EngineServer::new();
        let env_id = created_arena(&mut server);
        let result = call_tool(
            &mut server,
            "env_step",
            json!({"env_id":env_id,"action":[0.5,0.0,0.1],"ticks":3}),
        );
        assert_eq!(result["isError"], false);
        let structured = result["structuredContent"].clone();
        assert_eq!(structured["tick"], 3);
        let text: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(result["content"][0]["type"], "text");
        assert_eq!(text, structured);
        for key in ["observation", "world_hash", "stop_reason", "events"] {
            assert!(structured.get(key).is_some(), "{key}");
        }
    }

    #[test]
    fn tool_failures_are_is_error_results_with_details() {
        let mut server = EngineServer::new();
        let env_id = created_arena(&mut server);

        let wrong = call_tool(
            &mut server,
            "env_step",
            json!({"env_id":env_id,"action":[0.0,0.0]}),
        );
        assert_eq!(wrong["isError"], true, "{wrong}");
        assert!(wrong.get("structuredContent").is_none());
        let text = wrong["content"][0]["text"].as_str().unwrap();
        let error: Value = serde_json::from_str(text).unwrap();
        assert_eq!(error["code"], -32602);
        assert_eq!(error["data"]["expected"], 3);
        assert_eq!(error["data"]["got"], 2);

        let missing = call_tool(&mut server, "world_hash", json!({"env_id":999}));
        assert_eq!(missing["isError"], true);
        assert!(missing["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("-32002"));

        let unknown_key = call_tool(
            &mut server,
            "world_hash",
            json!({"env_id":env_id,"untill":1}),
        );
        assert_eq!(unknown_key["isError"], true);
        let error: Value =
            serde_json::from_str(unknown_key["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(error["data"]["unknown"], json!(["untill"]));
        assert_eq!(error["data"]["allowed"], json!(["env_id"]));

        let not_object = call_tool(&mut server, "env_list", json!([1]));
        assert_eq!(not_object["isError"], true);

        let bad_config = call_tool(
            &mut server,
            "env_create",
            json!({"env_type":"physics_arena_3d","config":{"arena_half_extent":1e20}}),
        );
        assert_eq!(bad_config["isError"], true);

        let no_arguments = rpc(&mut server, "tools/call", json!({"name":"env_list"}));
        assert_eq!(no_arguments["result"]["isError"], false);

        // Protocol-level failures stay JSON-RPC errors.
        let unknown_tool = rpc(
            &mut server,
            "tools/call",
            json!({"name":"no_such_tool","arguments":{}}),
        );
        assert_eq!(unknown_tool["error"]["code"], -32602);
        let nameless = rpc(&mut server, "tools/call", json!({"arguments":{}}));
        assert_eq!(nameless["error"]["code"], -32602);
        // The environment was untouched by every rejected call.
        let after = call_tool(&mut server, "world_hash", json!({"env_id":env_id}));
        assert_eq!(after["structuredContent"]["tick"], 0);
    }

    #[test]
    fn direct_methods_keep_their_json_rpc_errors() {
        let mut server = EngineServer::new();
        let created = rpc(
            &mut server,
            "env/create",
            json!({"env_type":"physics_arena_3d"}),
        );
        let env_id = created["result"]["env_id"].as_u64().unwrap();
        let wrong = rpc(
            &mut server,
            "env/step",
            json!({"env_id":env_id,"action":[0.0]}),
        );
        assert_eq!(wrong["error"]["code"], -32602);
        assert!(wrong.get("result").is_none());
    }

    #[test]
    fn server_discover_lists_versions_and_rejects_unsupported_meta() {
        let mut server = EngineServer::new();
        let bare = rpc(&mut server, "server/discover", Value::Null);
        let versions = bare["result"]["supportedVersions"].as_array().unwrap();
        assert!(versions.contains(&json!("2026-07-28")));
        assert!(versions.contains(&json!("2025-11-25")));
        assert_eq!(bare["result"]["resultType"], "complete");
        assert!(bare["result"]["ttlMs"].as_u64().unwrap() > 0);
        assert_eq!(
            bare["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
            "ai-engine"
        );

        let rejected = rpc(
            &mut server,
            "server/discover",
            json!({"_meta":{META:"1900-01-01"}}),
        );
        assert_eq!(rejected["error"]["code"], -32022);
        assert_eq!(rejected["error"]["data"]["requested"], "1900-01-01");
        assert_eq!(
            rejected["error"]["data"]["supported"].as_array().unwrap(),
            versions
        );

        let thin = rpc(
            &mut server,
            "tools/list",
            json!({"_meta":{META:"2026-07-28"}}),
        );
        assert_eq!(thin["error"]["code"], -32602);
        let wrong_type = rpc(&mut server, "tools/list", json!({"_meta":{META:7,CAPS:{}}}));
        assert_eq!(wrong_type["error"]["code"], -32022);
        assert_eq!(wrong_type["error"]["data"]["requested"], 7);
    }

    #[test]
    fn stateless_requests_get_result_type_and_engine_methods_ignore_meta() {
        let mut server = EngineServer::new();
        let meta = json!({META:"2026-07-28",CAPS:{}});
        let listed = rpc(&mut server, "tools/list", json!({"_meta":meta}));
        assert_eq!(listed["result"]["resultType"], "complete");
        assert_eq!(listed["result"]["cacheScope"], "public");
        assert_eq!(
            listed["result"]["tools"].as_array().unwrap().len(),
            tools::listed_count()
        );
        let legacy = rpc(&mut server, "tools/list", Value::Null);
        assert!(legacy["result"].get("resultType").is_none());

        let created = rpc(
            &mut server,
            "tools/call",
            json!({"name":"env_create","arguments":{"env_type":"physics_arena_3d"},"_meta":meta}),
        );
        assert_eq!(created["result"]["resultType"], "complete");
        assert_eq!(created["result"]["isError"], false);
        let env_id = created["result"]["structuredContent"]["env_id"]
            .as_u64()
            .unwrap();

        // Engine methods never see `_meta`, in either era; strict parsers
        // would otherwise reject it as an unknown key.
        let first = rpc(
            &mut server,
            "snapshot/create",
            json!({"env_id":env_id,"_meta":meta}),
        );
        let snapshot_id = first["result"]["snapshot_id"].as_u64().unwrap();
        assert!(first["result"].get("resultType").is_none());
        let diff = rpc(
            &mut server,
            "snapshot/diff",
            json!({"snapshot_a":snapshot_id,"snapshot_b":snapshot_id,"_meta":{"progressToken":"t"}}),
        );
        assert!(diff.get("error").is_none(), "{diff}");
        assert_eq!(diff["result"]["hash_equal"], true);
    }

    #[cfg(not(feature = "vision-cpu"))]
    #[test]
    fn sensor_capture_tool_reports_the_disabled_feature_as_is_error() {
        let mut server = EngineServer::new();
        let env_id = created_arena(&mut server);
        let result = call_tool(&mut server, "sensor_capture", json!({"env_id":env_id}));
        assert_eq!(result["isError"], true);
        let error: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(error["code"], -32001);
    }

    #[test]
    fn tool_catalogue_is_independent_of_dispatch_state() {
        // Schemas are static: the same bytes before and after state changes.
        let mut server = EngineServer::new();
        let before = server
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
            .unwrap();
        let _ = created_arena(&mut server);
        let after = server
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
            .unwrap();
        assert_eq!(before, after);
    }
}
