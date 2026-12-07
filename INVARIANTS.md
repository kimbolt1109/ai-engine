# Invariants

Each invariant names the test (or command) that enforces it. A task may only be
marked `[x]` while every row below is green.

## Determinism

| # | Invariant | Enforced by |
|---|-----------|-------------|
| D1 | No `HashMap`/`HashSet` in simulation paths; all iteration is canonical (`BTreeMap`/`BTreeSet`/sorted `Vec`) | `engine-envs/tests/hygiene.rs::no_nondeterministic_collections_in_sim_paths` |
| D2 | No ambient time or OS entropy during ticks (`SystemTime::now`, `Instant::now`, `thread_rng`) | `engine-envs/tests/hygiene.rs::no_ambient_nondeterminism` |
| D3 | Float hashing is canonical: NaN/infinity rejected, `-0.0` normalised to `+0.0`, little-endian bytes | `hash::tests::hash_rejects_nan`, `hash::tests::hash_rejects_infinity`, `hash::tests::hash_normalizes_negative_zero`, `binio::tests::negative_zero_is_normalised` |
| D4 | Fixed timestep only; never scaled by wall clock | `clock::tests::sim_clock_is_fixed_step`, `clock::tests::invalid_steps_are_rejected` |
| D5 | Twin worlds produce identical `WorldHash` for 1,000 ticks | `twin_world_1000_ticks_hash_identity`, `multi_agent_twin_world_is_identical` |
| D6 | Snapshot rollback/replay is bit-exact | `physics::tests::snapshot_rollback_replays_bit_exactly`, `rollback_replay_identity`, `arena::tests::rollback_replay_is_bit_exact`, `forage::tests::rollback_replay_is_bit_exact` |
| D7 | 8-way fork isolation: each fork matches an independent replay | `eight_way_fork_isolation` |
| D8 | `VecWorld` 1 thread vs multi-thread byte-identical `WorldHash` arrays | `engine-vec/tests/parity.rs::one_thread_matches_multi_thread` |
| D9 | Child seeds derive from `(master_seed, env_index, episode_count)` via BLAKE3 | `vec_world::tests::child_seed_is_stable_and_distinct` |
| D10 | ECS encode/decode round-trips are hash-identical and decode is transactional | `ecs::tests::encode_decode_roundtrip_is_hash_identical`, `ecs::tests::decode_is_transactional_on_unknown_component`, `ecs::tests::decode_with_trailing_bytes_is_transactional`, `ecs::tests::decode_rejects_orphan_components` |

## Error handling & safety

| # | Invariant | Enforced by |
|---|-----------|-------------|
| S1 | Zero `unwrap`/`expect`/`todo!`/`unimplemented!`/`dbg!` in non-test code | `cargo clippy --workspace --all-targets -- -D warnings` with the workspace lint table |
| S2 | All library errors are typed enums (`CoreError`, `EnvError`, `PhysicsError`, `SnapshotError`, `VecError`, `VisionError`); the protocol exposes structured `RpcError` values | review of the error definitions in each crate |
| S3 | `unsafe` appears only in `engine-ffi` | `engine-envs/tests/hygiene.rs::unsafe_is_confined_to_engine_ffi`, root `tests/hygiene.rs::unsafe_code_is_confined_to_engine_ffi` |
| S4 | Every FFI entry validates pointers/lengths, catches panics and returns `0`/negative codes | `tests::invalid_arguments_return_negative_codes`, `tests::unknown_env_type_returns_null_with_error`, Python `scripts/test_ffi.py` |
| S5 | Frozen builds reject corrupt, truncated or wrong-version snapshots | `envelope::tests::*`, `physics::tests::snapshot_rejects_corruption_and_version_mismatch` |

## Dependencies

| # | Invariant | Enforced by |
|---|-----------|-------------|
| P1 | Default headless tree contains zero GUI/windowing/audio/render crates | `python scripts/check_headless_deps.py`, root `tests/hygiene.rs::cargo_lock_has_no_banned_gui_windowing_audio_or_render_crates` |
| P2 | The vision camera is compiled out unless requested | `cargo build` (default) plus `cargo test --workspace --features vision-cpu` |

## Memory

| # | Invariant | Enforced by |
|---|-----------|-------------|
| M1 | Observation/action/raycast scratch buffers are allocated in constructors, not in the hot tick loop | review of `engine-envs` (`lidar_dirs`, `lidar_dist`, `obs`, `action_buf`, `agent_rewards`), `engine-vec` flat buffers |
| M2 | Single headless 100-body world under 32 MB process RSS in `--release` (target <20 MB) | `cargo run --release -p engine-bench` (measured 5.14 MB) |
| M3 | 10,000-tick steady state shows bounded RSS after warmup | `cargo run --release -p engine-bench` stability section (measured +0 bytes) |

## Interface

| # | Invariant | Enforced by |
|---|-----------|-------------|
| I1 | JSON-RPC methods and MCP tool calls work through the real subprocess | `engine-protocol/tests/stdio.rs::stdio_server_speaks_json_rpc_and_mcp` |
| I2 | FFI observations/actions match the Rust environment dimensions and are finite | `tests::vec_world_round_trip`, `tests::both_environment_types_are_supported` |
| I3 | Vision feature returns deterministic depth/normal/semantic buffers | `camera::tests::capture_is_byte_exact_across_runs`, `camera::tests::downward_center_ray_hits_the_floor` |
| I4 | Disabled bodies are excluded from raycast and overlap queries | `physics::tests::disabling_a_body_removes_it_from_simulation_and_queries` |
| I5 | `VecWorld` returns a typed error instead of panicking on an observation-length mismatch | `vec_world::tests::observation_length_mismatch_is_an_error_not_a_panic` |
| I6 | Multi-tick protocol steps stop at episode end and report the terminal outcome | `server::tests::multi_tick_step_stops_at_episode_end` |
| I7 | The protocol snapshot registry stays bounded by the per-env store capacity | `server::tests::snapshot_registry_is_bounded_by_store_capacity` |

## P1-M2 amendments (2026-12-08)

The following extensions supersede the earlier descriptions of D6 and S5.

| # | Invariant | Enforced by |
|---|-----------|-------------|
| D3 | Float hashing stays canonical in the batched physics hash path (same NaN/infinity rejection, `-0.0` folding and little-endian bytes; digest equal to per-field hashing) | `physics::tests::batched_hash_matches_per_field_hash`, `physics::tests::batched_hash_rejects_nan` |
| D6 | Snapshot rollback/replay is bit-exact, including tick-0 observations; environment restore is transactional and leaves the original state untouched on failure | Existing D6 tests above; `tick0_fork_observation_identical`, `failed_restore_leaves_state_untouched` |
| D11 | `WorldHash` covers every piece of state that affects future ticks, including pending forces, material and solver settings, configuration and episode completion. Known gap: Rapier's private narrow-phase contact and warm-start caches are not hashed, so equal hashes are proven equal-next-hash only for the covered fields (WORKLOG P1-M2) | `physics::tests::hash_covers_material_and_forces`, `physics::tests::equal_hash_implies_equal_next_hash`, `config_and_done_are_hashed` |
| S5 | Frozen builds reject corrupt, truncated and wrong-version physics snapshot payloads, and snapshots whose publicly readable float state (gravity, integration parameters, body pose and next pose, velocities, user forces, damping, mass properties, activation thresholds and timers, collider material and poses) is non-finite, with typed errors before hashing. Known gap: `RigidBodyActivation::sleep_prev_pose`, `RigidBody::ccd_vels`, `RigidBodyCcd::ccd_thickness`, `RigidBody::soft_motion_margin`, `RigidBodyForces::force`/`torque`, and narrow-phase/broad-phase data have no public body accessor and remain unchecked (see WORKLOG P1-M2) | Existing S5 tests above; `crafted_nan_snapshot_is_rejected`, `physics::tests::nan_in_any_pose_copy_is_rejected` |
| I8 | Sensors exclude their observer in both direct and BVH query paths | `lidar_sees_walls_not_self`, `server::tests::sensor_capture_excludes_observer` (`vision-cpu`) |
| I9 | Actions apply forces and torques for exactly one physics tick | `single_tick_action_decays` |

## P1-M3 amendments (2026-12-08)

The following extensions supersede the earlier descriptions of I6, I7 and S2;
S3 remains unchanged.

| # | Invariant | Enforced by |
|---|-----------|-------------|
| I6 | Multi-tick protocol steps stop at episode end and retain every executed tick's events, stamped with the outcome tick in canonical tick then environment order; `max_events` bounds the returned list and sets `events_truncated` when events are omitted | Existing I6 test above; `server::tests::multi_tick_step_keeps_every_event`, `server::tests::max_events_cap_sets_events_truncated` |
| I7 | The per-env snapshot capacity, global environment cap and global snapshot payload-byte budget bound session state; closing an environment releases its slot and snapshots | Existing I7 test above; `engine-protocol/tests/stdio.rs::fork_close_churn_is_bounded`, `server::tests::limits_return_32004_and_metrics_report_them`, `server::tests::close_list_and_snapshot_delete_round_trip` |
| I10 | No request can terminate the server: validation rejects invalid inputs, `catch_unwind` drops only the touched environment after a panic, and bounded stdin lines are discarded without ending the session. Scope: Rust panics under `panic = "unwind"`; process aborts (out-of-memory, stack overflow) are not catchable and are not claimed | `engine-protocol/tests/stdio.rs::invalid_config_does_not_kill_server`, `server::tests::fuzz_requests_never_panic`, `server::tests::panic_in_request_drops_only_that_env`, `server::tests::oversized_and_invalid_utf8_lines_do_not_stop_serve` |
| S2 | Typed protocol errors distinguish invalid parameters, invalid JSON-RPC requests, resource limits, finished episodes and internal failures, with structured error data | `server::tests::typed_config_and_action_errors`, `server::tests::jsonrpc_version_and_ids_are_enforced`, `server::tests::limits_return_32004_and_metrics_report_them` |
| S3 | `catch_unwind` uses safe Rust; `unsafe` remains confined to `engine-ffi` | Existing S3 hygiene tests above |
