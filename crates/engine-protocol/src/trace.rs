//! Per-env event ring and verifiable traces (P3-M3).
//!
//! The event ring is append-only per env: every event a step or reset emits
//! is pushed with a monotonic sequence number starting at 1, and only the
//! last [`EVENT_RING_CAPACITY`] entries are retained. `events/poll` reports
//! `dropped_before_seq`, the first sequence still retained, so a poller that
//! asks from `after_seq < dropped_before_seq - 1` knows it missed entries.
//!
//! A trace is JSON lines. Line 1 is a header (engine and Rapier versions,
//! env type, config, seed, checkpoint spacing and the hash at trace start).
//! Each following line is one successful `env/reset` or step/batch call
//! (`kind: "reset"` or `"step"`, with the executed segments for a step), and
//! a step line is followed by one `kind: "checkpoint"` line per hash
//! checkpoint taken during that call, every `checkpoint_every` ticks of env
//! tick (0 disables checkpoints). `trace/verify` replays the lines in a
//! fresh local env and compares the tick and world hash after every call and
//! at every checkpoint; the first mismatch is reported at the tick the
//! divergent call started from. Only successful calls are recorded, and a
//! trace verifies only when recording started at an episode start (tick 0
//! after create or a recorded reset): mid-episode state cannot be rebuilt
//! from the header seed alone, and the header tick/hash check says so.

use std::collections::{BTreeMap, VecDeque};

use engine_core::{SimEnv, SimEvent};
use engine_envs::{AnyEnv, Registry};
use engine_physics::RAPIER_VERSION;
use engine_vec::Segment;
use serde_json::{json, Map, Value};

use crate::server::{action_number, json_u64};

/// Entries retained per env in the pollable event ring.
pub(crate) const EVENT_RING_CAPACITY: usize = 65_536;

/// Most replay work one `trace/verify` call accepts, in ticks. A live step
/// call is capped by `max_ticks_per_request`; a recorded trace may span many
/// calls, so the budget is ten times that, enough for a million-tick session
/// and small enough that a crafted trace cannot pin the server.
pub(crate) const MAX_VERIFY_TICKS: u64 = 1_000_000;

/// Work charged for a reset or an edit line, in ticks (building a world costs
/// far more than one tick; this keeps a flood of cheap-looking lines bounded).
const NON_STEP_COST_TICKS: u64 = 100;

/// The replay work a trace asks for, computed from its text alone, before any
/// env is built: every step segment's ticks, plus a fixed charge per reset or
/// edit line. Unparseable lines cost nothing here; `verify_trace` reports
/// them. Saturates instead of overflowing.
pub(crate) fn planned_work(text: &str) -> u64 {
    let mut total = 0u64;
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        match value.get("kind").and_then(Value::as_str) {
            Some("step") => {
                if let Some(segments) = value.get("segments").and_then(Value::as_array) {
                    for segment in segments {
                        let ticks = segment.get("ticks").and_then(json_u64).unwrap_or(0);
                        total = total.saturating_add(ticks);
                    }
                }
            }
            Some("reset" | "edit") => total = total.saturating_add(NON_STEP_COST_TICKS),
            _ => {}
        }
    }
    total
}

/// Append-only log of one env's events with monotonic sequence numbers.
#[derive(Debug)]
pub(crate) struct EventRing {
    entries: VecDeque<(u64, u64, SimEvent)>,
    next_seq: u64,
}

impl Default for EventRing {
    fn default() -> Self {
        Self::new()
    }
}

impl EventRing {
    pub(crate) fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            next_seq: 1,
        }
    }

    /// Appends one event emitted at `tick`, evicting the oldest entries past
    /// the capacity. Sequence numbers never rewind.
    pub(crate) fn push(&mut self, tick: u64, event: SimEvent) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        if self.entries.len() >= EVENT_RING_CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back((seq, tick, event));
    }

    /// First sequence still retained (1 when nothing was ever dropped).
    fn dropped_before_seq(&self) -> u64 {
        self.entries
            .front()
            .map_or(self.next_seq, |(seq, _, _)| *seq)
    }

    fn last_seq(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }

    /// Events with `seq > after_seq`, oldest first, at most `max` of them.
    pub(crate) fn poll(&self, after_seq: u64, max: usize) -> (Vec<Value>, u64, u64) {
        let mut events = Vec::new();
        for (seq, tick, event) in &self.entries {
            if *seq <= after_seq {
                continue;
            }
            if events.len() >= max {
                break;
            }
            let mut value =
                serde_json::to_value(event).unwrap_or_else(|_| Value::Object(Map::new()));
            if let Some(map) = value.as_object_mut() {
                map.insert("seq".to_string(), json!(seq));
                map.insert("tick".to_string(), json!(tick));
            }
            events.push(value);
        }
        (events, self.dropped_before_seq(), self.last_seq())
    }
}

/// Records one env's reset/step calls as JSON-lines trace entries.
#[derive(Debug)]
pub(crate) struct TraceRecorder {
    lines: Vec<Value>,
    checkpoint_every: u64,
}

impl TraceRecorder {
    pub(crate) fn new(
        env_type: &str,
        config: Value,
        seed: u64,
        tick: u64,
        world_hash: &str,
        checkpoint_every: u64,
    ) -> Self {
        Self {
            lines: vec![json!({
                "kind": "header",
                "engine_version": env!("CARGO_PKG_VERSION"),
                "rapier_version": RAPIER_VERSION,
                "env_type": env_type,
                "config": config,
                "seed": seed,
                "checkpoint_every": checkpoint_every,
                "tick": tick,
                "world_hash": world_hash,
            })],
            checkpoint_every,
        }
    }

    pub(crate) fn checkpoint_every(&self) -> u64 {
        self.checkpoint_every
    }

    pub(crate) fn record_reset(
        &mut self,
        seed: u64,
        tick_before: u64,
        tick_after: u64,
        world_hash: &str,
    ) {
        self.lines.push(json!({
            "kind": "reset",
            "seed": seed,
            "tick_before": tick_before,
            "tick": tick_after,
            "world_hash": world_hash,
        }));
    }

    /// Appends one executed step call, then the checkpoints taken during it.
    /// Actions are stored as `f64::from(f32)` so the JSON number parses back
    /// to the exact same `f64`, and narrowing it to `f32` on replay returns
    /// the original bits.
    pub(crate) fn record_step(
        &mut self,
        tick_before: u64,
        tick_after: u64,
        world_hash: &str,
        segments: &[Segment],
        executed: &[u64],
        checkpoints: &[Value],
    ) {
        let recorded: Vec<Value> = segments
            .iter()
            .zip(executed.iter())
            .filter(|(_, ticks)| **ticks > 0)
            .map(|(segment, ticks)| {
                let action: Vec<f64> = segment.action.iter().map(|v| f64::from(*v)).collect();
                json!({"action": action, "ticks": ticks})
            })
            .collect();
        self.lines.push(json!({
            "kind": "step",
            "tick_before": tick_before,
            "tick": tick_after,
            "world_hash": world_hash,
            "segments": recorded,
        }));
        self.lines.extend(checkpoints.iter().cloned());
    }

    /// Appends one successful runtime world edit (P4-M3 PR-c) with the
    /// call's full arguments, so replay re-applies it through the same
    /// strict parsers the live call used.
    pub(crate) fn record_edit(
        &mut self,
        method: &str,
        arguments: Value,
        tick: u64,
        world_hash: &str,
        entity: engine_core::EntityId,
    ) {
        self.lines.push(json!({
            "kind": "edit",
            "method": method,
            "arguments": arguments,
            "tick": tick,
            "world_hash": world_hash,
            "entity": entity.raw(),
        }));
    }

    pub(crate) fn export(&self) -> String {
        let mut text = String::new();
        for line in &self.lines {
            text.push_str(&line.to_string());
            text.push('\n');
        }
        text
    }

    pub(crate) fn lines(&self) -> usize {
        self.lines.len()
    }
}

fn fail(
    divergent_tick: Option<u64>,
    error: String,
    ticks: u64,
    calls: u64,
    hashes: &[String],
) -> Value {
    json!({
        "ok": false,
        "divergent_tick": divergent_tick,
        "ticks": ticks,
        "calls": calls,
        "hashes": hashes,
        "error": error,
    })
}

fn compare(
    line: &Value,
    tick: u64,
    world_hash: &str,
    hashes: &mut Vec<String>,
) -> Result<(), String> {
    if let Some(expected) = line.get("tick").and_then(json_u64) {
        if expected != tick {
            return Err(format!("tick mismatch: trace {expected}, replay {tick}"));
        }
    }
    if let Some(expected) = line.get("world_hash").and_then(Value::as_str) {
        if expected != world_hash {
            return Err(format!(
                "world_hash mismatch at tick {tick}: trace {expected}, replay {world_hash}"
            ));
        }
    }
    hashes.push(world_hash.to_string());
    Ok(())
}

/// Replays a trace in a fresh local env (never registered in the server, so
/// verifying cannot leak an env) and compares every recorded tick and hash.
pub(crate) fn verify_trace(text: &str, registry: &Registry) -> Value {
    let raw_lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let mut hashes: Vec<String> = Vec::new();
    let (mut ticks, mut calls) = (0u64, 0u64);
    if raw_lines.is_empty() {
        return fail(None, "trace is empty".to_string(), ticks, calls, &hashes);
    }
    let mut parsed: Vec<Value> = Vec::with_capacity(raw_lines.len());
    for (index, line) in raw_lines.iter().enumerate() {
        match serde_json::from_str::<Value>(line) {
            Ok(value) => parsed.push(value),
            Err(error) => {
                return fail(
                    None,
                    format!("trace line {} is not JSON: {error}", index + 1),
                    ticks,
                    calls,
                    &hashes,
                );
            }
        }
    }
    let header = &parsed[0];
    if header.get("kind").and_then(Value::as_str) != Some("header") {
        return fail(
            None,
            "first trace line is not a header".to_string(),
            ticks,
            calls,
            &hashes,
        );
    }
    if let Some(found) = header.get("rapier_version").and_then(Value::as_str) {
        if found != RAPIER_VERSION {
            return fail(
                None,
                format!(
                    "trace was recorded under rapier3d {found}, this build pins {RAPIER_VERSION}"
                ),
                ticks,
                calls,
                &hashes,
            );
        }
    }
    let env_type = header
        .get("env_type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let seed = header.get("seed").and_then(json_u64).unwrap_or(0);
    let config = header.get("config").cloned().unwrap_or_else(|| json!({}));
    // Scene traces carry the whole spec in the header config (`{scene}`),
    // written by `env/create {scene}`; other traces go through the registry.
    let mut env = if env_type.starts_with("scene:") {
        let scene_value = config.get("scene").cloned().unwrap_or(Value::Null);
        let spec: Result<engine_scene::SceneSpec, String> =
            serde_json::from_value(scene_value.clone())
                .map_err(|error| format!("invalid scene spec in trace header: {error}"));
        match spec {
            Ok(spec) => match engine_scene::SceneEnv::new(spec) {
                Ok(env) => AnyEnv::from_dyn(Box::new(env)),
                Err(error) => {
                    return fail(None, error.to_string(), ticks, calls, &hashes);
                }
            },
            Err(message) => {
                return fail(None, message, ticks, calls, &hashes);
            }
        }
    } else {
        match registry.create(env_type, &config) {
            Ok(env) => AnyEnv::from_dyn(env),
            Err(error) => {
                return fail(None, error.message, ticks, calls, &hashes);
            }
        }
    };
    if let Err(error) = env.reset(seed) {
        return fail(Some(0), error.to_string(), ticks, calls, &hashes);
    }
    let header_tick = header.get("tick").and_then(json_u64);
    if header_tick.is_some_and(|tick| tick != env.tick()) {
        return fail(
            header_tick,
            format!(
                "trace starts at tick {} but a fresh env is at tick {}: \
                 recording must start at an episode start",
                header_tick.unwrap_or_default(),
                env.tick()
            ),
            ticks,
            calls,
            &hashes,
        );
    }
    if let Err(error) = compare(header, env.tick(), &env.world_hash().to_hex(), &mut hashes) {
        return fail(
            header_tick.or(Some(env.tick())),
            error,
            ticks,
            calls,
            &hashes,
        );
    }

    let dim = env.action_spec().dim;
    let mut index = 1usize;
    while index < parsed.len() {
        let line = &parsed[index];
        let kind = line.get("kind").and_then(Value::as_str).unwrap_or_default();
        let tick_before = env.tick();
        match kind {
            "reset" => {
                let Some(reset_seed) = line.get("seed").and_then(json_u64) else {
                    return fail(
                        Some(tick_before),
                        format!("trace line {} has no valid reset seed", index + 1),
                        ticks,
                        calls,
                        &hashes,
                    );
                };
                calls += 1;
                if let Err(error) = env.reset(reset_seed) {
                    return fail(Some(tick_before), error.to_string(), ticks, calls, &hashes);
                }
                if let Err(error) =
                    compare(line, env.tick(), &env.world_hash().to_hex(), &mut hashes)
                {
                    return fail(Some(tick_before), error, ticks, calls, &hashes);
                }
                index += 1;
            }
            "step" => {
                let Some(segments) = line.get("segments").and_then(Value::as_array) else {
                    return fail(
                        Some(tick_before),
                        format!("trace line {} has no segments array", index + 1),
                        ticks,
                        calls,
                        &hashes,
                    );
                };
                // Checkpoints belonging to this call follow its line.
                let mut checkpoints: BTreeMap<u64, String> = BTreeMap::new();
                let mut next = index + 1;
                while next < parsed.len()
                    && parsed[next].get("kind").and_then(Value::as_str) == Some("checkpoint")
                {
                    if let (Some(tick), Some(hash)) = (
                        parsed[next].get("tick").and_then(json_u64),
                        parsed[next].get("world_hash").and_then(Value::as_str),
                    ) {
                        checkpoints.insert(tick, hash.to_string());
                    }
                    next += 1;
                }
                calls += 1;
                let mut failure: Option<String> = None;
                'segments: for segment in segments {
                    let raw_action = segment.get("action").cloned().unwrap_or(Value::Null);
                    let segment_ticks = segment.get("ticks").and_then(json_u64);
                    let (Some(segment_ticks), Some(raw)) =
                        (segment_ticks, raw_action.as_array().cloned())
                    else {
                        failure = Some(format!(
                            "trace line {} has a segment without action/ticks",
                            index + 1
                        ));
                        break;
                    };
                    let mut action = Vec::with_capacity(raw.len());
                    for (i, value) in raw.iter().enumerate() {
                        match action_number(value, i) {
                            Ok(number) => action.push(number),
                            Err(error) => {
                                failure = Some(error.message);
                                break 'segments;
                            }
                        }
                    }
                    if action.len() != dim {
                        failure = Some(format!(
                            "trace line {} action length: expected {dim}, got {}",
                            index + 1,
                            action.len()
                        ));
                        break;
                    }
                    for _ in 0..segment_ticks {
                        match env.advance(&action) {
                            Ok(outcome) => {
                                ticks = ticks.saturating_add(1);
                                if let Some(expected) = checkpoints.get(&outcome.tick) {
                                    let actual = env.world_hash().to_hex();
                                    if actual != *expected {
                                        failure = Some(format!(
                                            "checkpoint world_hash mismatch at tick {}: trace {expected}, replay {actual}",
                                            outcome.tick
                                        ));
                                        break 'segments;
                                    }
                                }
                            }
                            Err(error) => {
                                failure = Some(error.to_string());
                                break 'segments;
                            }
                        }
                    }
                }
                if let Some(error) = failure {
                    return fail(Some(tick_before), error, ticks, calls, &hashes);
                }
                if let Err(error) =
                    compare(line, env.tick(), &env.world_hash().to_hex(), &mut hashes)
                {
                    return fail(Some(tick_before), error, ticks, calls, &hashes);
                }
                index = next;
            }
            "edit" => {
                let Some(arguments) = line.get("arguments").and_then(Value::as_object) else {
                    return fail(
                        Some(tick_before),
                        format!("trace line {} has no edit arguments object", index + 1),
                        ticks,
                        calls,
                        &hashes,
                    );
                };
                let method = line
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                calls += 1;
                let edit_error: Option<String> = match method {
                    "world/spawn" => crate::server::parse_spawn(arguments)
                        .and_then(|desc| {
                            env.spawn_body(&desc).map(|_| ()).map_err(|error| {
                                crate::server::RpcError::invalid_params(error.to_string())
                            })
                        })
                        .err()
                        .map(|error| error.message),
                    "world/despawn" => crate::server::parse_entity(arguments, "entity")
                        .and_then(|entity| {
                            env.despawn_body(entity).map_err(|error| {
                                crate::server::RpcError::invalid_params(error.to_string())
                            })
                        })
                        .err()
                        .map(|error| error.message),
                    "world/set" => crate::server::parse_set(arguments)
                        .and_then(|(entity, desc)| {
                            env.set_body(entity, &desc).map_err(|error| {
                                crate::server::RpcError::invalid_params(error.to_string())
                            })
                        })
                        .err()
                        .map(|error| error.message),
                    "world/apply_impulse" => crate::server::parse_entity(arguments, "entity")
                        .and_then(|entity| {
                            crate::server::parse_impulse_desc(arguments).and_then(|desc| {
                                env.apply_body_impulse(entity, &desc).map_err(|error| {
                                    crate::server::RpcError::invalid_params(error.to_string())
                                })
                            })
                        })
                        .err()
                        .map(|error| error.message),
                    other => Some(format!("unknown edit method `{other}`")),
                };
                if let Some(error) = edit_error {
                    return fail(Some(tick_before), error, ticks, calls, &hashes);
                }
                if let Err(error) =
                    compare(line, env.tick(), &env.world_hash().to_hex(), &mut hashes)
                {
                    return fail(Some(tick_before), error, ticks, calls, &hashes);
                }
                index += 1;
            }
            "checkpoint" => {
                return fail(
                    Some(tick_before),
                    format!("trace line {} is a checkpoint without a step", index + 1),
                    ticks,
                    calls,
                    &hashes,
                );
            }
            other => {
                return fail(
                    Some(tick_before),
                    format!("trace line {} has unknown kind `{other}`", index + 1),
                    ticks,
                    calls,
                    &hashes,
                );
            }
        }
    }
    json!({
        "ok": true,
        "divergent_tick": Value::Null,
        "ticks": ticks,
        "calls": calls,
        "hashes": hashes,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use engine_core::EntityId;

    #[test]
    fn ring_drops_oldest_and_reports_it() {
        let mut ring = EventRing::new();
        for _ in 0..(EVENT_RING_CAPACITY as u64 + 5) {
            ring.push(
                0,
                SimEvent::Custom {
                    name: "probe".to_string(),
                    entity: EntityId::from_raw(1).unwrap(),
                    other: None,
                    values: Vec::new(),
                },
            );
        }
        let (events, dropped_before_seq, last_seq) = ring.poll(0, 3);
        assert_eq!(dropped_before_seq, 6);
        assert_eq!(last_seq, EVENT_RING_CAPACITY as u64 + 5);
        let seqs: Vec<u64> = events
            .iter()
            .map(|event| event["seq"].as_u64().unwrap())
            .collect();
        assert_eq!(seqs, vec![6, 7, 8]);
        let (events, dropped_before_seq, _) = ring.poll(last_seq, 3);
        assert!(events.is_empty());
        assert_eq!(dropped_before_seq, 6);
    }
}
