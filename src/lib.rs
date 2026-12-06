#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! `ai-engine` — a headless, deterministic, data-oriented 3D simulation engine
//! for machine-learning and tool-use agents.
//!
//! This facade re-exports the simulation core. The workspace splits the engine
//! into small crates so that the default build stays free of windowing, audio,
//! editor and GPU dependencies:
//!
//! - [`engine_core`] — canonical entities, typed ECS, fixed clock, seeded RNG,
//!   canonical world hashing and the environment traits.
//! - `engine_physics` — deterministic Rapier 3D integration.
//! - `engine_snapshot` — bit-exact snapshots, restore and fork store.
//! - `engine_vec` — vectorized multi-world stepping on Rayon.
//! - `engine_envs` — `physics_arena_3d` and `multi_agent_forage`.
//! - `engine_protocol` — newline-delimited JSON-RPC 2.0 / MCP stdio server.
//! - `engine_ffi` — C ABI for Python/RL consumers.
//! - `engine_bench` — real RSS/throughput/latency measurement binary.
//!
//! ```no_run
//! use ai_engine::engine_core::EntityId;
//! assert!(EntityId::from_raw(1).is_some());
//! ```
pub use engine_core;
