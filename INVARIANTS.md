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

## P1-M4 amendments (2026-12-08)

The following rows extend D1/D2 and S5 and add D12, D13 and P3. Trajectories,
`WorldHash` values and snapshot bytes changed once more in this milestone (libm
replaces `std` trigonometry, physics snapshot version 3) and are now frozen by
D13; a later change to any of them is a deliberate fixture regeneration under
ADR-006.

| # | Invariant | Enforced by |
|---|-----------|-------------|
| D1 | The D1 scan now also covers `engine-vision` | `engine-envs/tests/hygiene.rs::no_nondeterministic_collections_in_sim_paths` |
| D2 | The D2 scan now also covers `engine-vision` | `engine-envs/tests/hygiene.rs::no_ambient_nondeterminism` |
| D12 | Simulation crates (`engine-core`, `engine-physics`, `engine-envs`, `engine-vision`) call no `std` transcendental (`sin`, `cos`, `tan`, `atan2`, `sin_cos`, `exp`, `ln`, `powf`, ... as methods or `f32::`/`f64::` paths); they use the pure-Rust `libm` crate (`libm::sinf`, `libm::cosf`, `libm::atan2f`, `libm::tanf`), pinned to `=0.2.16`, so results do not depend on the platform C runtime. `clippy.toml` disallows the same list for every workspace crate; the few non-simulation uses (bench lidar-direction setup, two test action generators) carry a scoped `#[allow(clippy::disallowed_methods)]` with a reason | `engine-envs/tests/hygiene.rs::no_std_transcendentals_in_sim_paths`, `std_transcendental_detector_flags_calls_and_paths`, `clippy_toml_covers_every_std_transcendental`, `cargo clippy --workspace --all-targets -- -D warnings` |
| D13 | Golden fixtures pin the `WorldHash` and a BLAKE3 digest of the observation bytes at ticks {0, 1, 100, 1000} for seeds {1, 2, 3} on both environments under an integer-only action table, plus one committed sealed snapshot per environment that decodes and replays to the committed tick-1000 values. The same committed files are asserted on every CI operating system with no `cfg(target_os)` branches. Fixtures change only with `GOLDEN_REGEN=1`, a WORKLOG entry and a reviewer note (ADR-006). Cross-OS equality is unverified until the `ubuntu-latest` and `windows-latest` CI jobs both pass | `engine-envs/tests/golden.rs::golden_trajectories_match_fixtures`, `golden_fixture_is_complete_and_not_degenerate`, `golden_snapshot_replays`, `golden_snapshot_bytes_match_fresh_capture`, `engine-envs/tests/hygiene.rs::golden_test_has_no_os_branches`; CI step "Golden fixtures (cross-OS)" |
| P3 | `rapier3d` is pinned to exactly `=0.36.1` (with `bincode =1.3.3` and `libm =0.2.16`), because Rapier's bincode image is the physics snapshot format. The physics snapshot header (version 3) records the Rapier version, and a payload recorded under another version is rejected with the typed `PhysicsError::RapierVersionMismatch` before any state is touched. Upgrading Rapier needs a migration ADR and a deliberate golden regeneration | `physics::tests::rapier_version_matches_workspace_pin`, `physics::tests::snapshot_with_other_rapier_version_is_rejected`, `cargo tree -p engine-physics -i rapier3d` |
| S5 | A physics snapshot payload with a wrong version byte or a different recorded Rapier version is rejected with a typed error | Existing S5 tests above; `physics::tests::snapshot_with_other_rapier_version_is_rejected` |

## P2-M1 amendments (2026-12-08)

The hash definition does not change: D13's golden hashes, observations and sealed
snapshot bytes remain unchanged. M1's allocation budget is now executable rather
than review-only: it is enforced at 9 per tick in release (the CI step "Allocation
budget (release)") and at 14 per tick in debug, where Rapier's
`cfg(debug_assertions)` validators add exactly 5 per tick. The remaining
allocations were traced to Rapier/Parry (see WORKLOG P2-M1).

| # | Invariant | Enforced by |
|---|-----------|-------------|
| M1 | Observation/action/raycast buffers remain reusable, and hashing no longer allocates an intermediate writer. The steady-state arena budget is <= 9 allocations/tick in release (what agents run and CI enforces) and <= 14 in debug (9 plus `RAPIER_DEBUG_VALIDATOR_ALLOCS` = 5 for Rapier's `debug_validate_solver_graph` and `debug_validate_body_qualify_info`), for both scripted and zero actions, measured after 100 warmup ticks over 500 ticks. Measured: release scripted 5.778 / zero 5.000, debug scripted 10.778 / zero 10.000 (pre-change 17.778 / 17.000). Debug assertions stay on for rapier3d/parry3d in every profile | `engine-ffi/tests/alloc_budget.rs::steady_state_arena_allocations_per_tick_within_budget`; CI step "Allocation budget (release)" (`cargo test --release -p engine-ffi --test alloc_budget`) |
| D3 | Canonical hashing buffers writes in a fixed 4 KiB inline buffer and is digest-identical to streaming BLAKE3, including typed writes across buffer boundaries; existing float rules are preserved | `hash::tests::buffered_hash_matches_streaming`, `hash::tests::typed_write_fills_buffer_before_flushing`, `hash::tests::bulk_f32_hash_matches_scalar_and_streaming`, `hash::tests::bulk_f32_hash_rejects_non_finite_and_preserves_prefix`; existing D3 tests above |
| I8 | Distance-only casts (`cast_rays_distance`, `lidar_distances`) write the same `f32` value as `raycast(..., solid=true).distance` for every ray (`max_distance` for a miss), exclude the observer, and preserve the pre-BVH tie-break of lower time of impact then lower EntityId. Every non-zero distance is bit-identical. The one bit-level difference is that a zero distance is always `+0.0`, whereas `raycast` can return `-0.0` when the origin lies exactly on a cuboid face and the ray points into the cuboid (`raycast` goes through parry's `Cuboid::cast_local_ray_and_get_normal`, the distance-only path through `Aabb::cast_local_ray`, which starts its entry time at `+0.0` and combines it with `max`). The canonical hash folds `-0.0` into `+0.0` (D3) and the committed goldens are unchanged. Range caveat: parity is tested for ray origins up to 10,000 units from the geometry (and probed equal up to 50,000); the arena lidar range is 20. At about 100,000 units and beyond, parry's `f32` BVH slab test can miss a face that `raycast` still reports when the ray grazes it within roughly 0.01 units, and then `cast_rays_distance` writes `max_distance` (probe: a ray 0.01 below a cuboid top face, 200,000 units away, gives `max_distance` against a `raycast` hit at 199,999). The direct (pre-first-step) path showed no divergence in the same probe | `physics::tests::cast_rays_distance_matches_raycast` (1,000 random rays at ticks 0 and 100, bit-identical), `physics::tests::cast_rays_distance_matches_raycast_on_faces_and_axes` (axis-aligned, horizontal `dir.y == 0` and lattice directions from origins on and inside cuboid, ground, ball, capsule and rotated-cuboid surfaces, ticks 0 and 60, value equality everywhere, bit equality for non-zero, `+0.0` for zero), `physics::tests::cast_rays_distance_zero_distance_is_positive_zero`, `physics::tests::cast_rays_distance_matches_raycast_at_long_range` |
| I4 | Disabled bodies remain excluded from direct and BVH distance casts as well as the existing spatial queries | `physics::tests::disabling_a_body_removes_it_from_simulation_and_queries`; `physics::tests::cast_rays_distance_matches_raycast` |
| D13 | Hash layout, snapshot format, observations and committed fixtures are unchanged by P2-M1 | `engine-envs/tests/golden.rs::golden_trajectories_match_fixtures`, `golden_snapshot_replays`, `golden_snapshot_bytes_match_fresh_capture`; `git status --porcelain crates/engine-envs/tests/golden` |

## P2-M2 amendments (2026-12-08)

The hash definition, snapshot format and committed fixtures do not change: D13 is
asserted unchanged below. D14 is new. The default `HashPolicy` stays `EveryTick`;
`OnDemand` is opt-in for `VecWorld` and the search paths and is never the policy
behind the protocol's `world_hash` field.

| # | Invariant | Enforced by |
|---|-----------|-------------|
| D14 | The in-memory clone fork is equivalent to the envelope fork for every environment: `fork_in_memory`, `restore_from`, an in-place envelope `restore` into a used environment and `from_snapshot` all give the same `world_hash` and bitwise-equal observations at the fork point and the same rewards, flags, events, hashes and observation bits on each of the next 1,000 ticks of the golden action table (arena and forage, forked at ticks 0, 1 and 100). `World` clones deeply and encodes to the same bytes, `PhysicsWorld` copies every Rapier set (bodies, colliders, islands, broad phase, narrow phase, joints, integration parameters) and starts with fresh workspaces, and a fork carries no pending contact or environment events (as after a restore). A fork never aliases its source. `AnyEnv::restore_from` across environment kinds is an error that leaves the target unchanged | `engine-envs/tests/determinism.rs::clone_fork_matches_envelope_fork`, `clone_fork_is_independent_of_its_source`, `restore_from_adopts_the_source_configuration`, `any_env_restore_from_rejects_a_different_kind`; `physics::tests::fork_in_memory_matches_snapshot_restore`, `physics::tests::fork_in_memory_does_not_alias_its_source`; `ecs::tests::clone_is_deep_and_encodes_identically` |
| D5 | Twin worlds produce identical `WorldHash` for 1,000 ticks under the default `EveryTick` policy, unchanged by the `step`/`advance` split | Existing D5 tests above |
| D6 | Envelope restore is transactional and keeps the target's Rapier pipeline and CCD workspaces: a failed restore leaves the world unchanged, and restoring into a used world behaves exactly like restoring into a fresh one. `AnyEnv::from_snapshot` and `restore` verify the envelope checksum once | Existing D6 tests above; `physics::tests::restore_into_a_used_world_matches_a_fresh_decode`, `physics::tests::failed_restore_leaves_the_world_and_its_workspaces_untouched`, `engine-envs/src/lib.rs::tests::restore_paths_verify_the_envelope_checksum_once` |
| D7 | 8-way fork isolation holds on the envelope path and, by D14, on the clone path | Existing D7 test above; D14 tests |
| D8 | `VecWorld` byte-identity across thread counts holds under both hash policies: after 500 steps `OnDemand` plus `compute_world_hashes` equals `EveryTick` byte for byte at 1 and 8 threads (arena, forage and a short-episode arena that crosses auto-resets); `OnDemand` steps do not compute the per-tick hash (the one exception is an auto-reset inside a step: `reset` still computes the hash it returns, which is stored only under `EveryTick` and discarded under `OnDemand`), and `world_hashes()` never returns a stale value under either policy: it is empty between an `OnDemand` step and `compute_world_hashes`, after any failed step or failed reset, and after an environment is borrowed mutably through `env_mut` or `envs_mut` (so under the default `EveryTick` policy `world_hashes()` is empty after `env_mut`/`envs_mut` until `compute_world_hashes()` runs, which recomputes every environment; a successful `step` or `reset_all` makes an `EveryTick` world current again, and `reset_env` keeps current hashes current and stale ones stale). Switching back to `EveryTick` refreshes the hashes. The default policy is `EveryTick` | `engine-vec/tests/parity.rs::ondemand_matches_everytick`, `ondemand_steps_skip_the_hash_and_hash_only_when_asked`, `hashes_follow_direct_environment_mutation`; `vec_world::tests::hash_policy_switches_never_expose_stale_hashes`, `mutable_environment_access_never_leaves_stale_hashes`, `failed_steps_and_resets_never_leave_stale_hashes`; existing D8 test above |
| I6 | A multi-tick protocol `env/step` advances every tick without hashing and hashes the final state once; its `world_hash` equals the one a run of single-tick calls ends on, and a one-tick call still hashes once | `server::tests::multi_tick_hashes_once`; existing I6 tests above |
| D13 | Hash layout, snapshot format, observations and committed fixtures are unchanged by P2-M2 | `engine-envs/tests/golden.rs::golden_trajectories_match_fixtures`, `golden_snapshot_replays`, `golden_snapshot_bytes_match_fresh_capture`; `git status --porcelain crates/engine-envs/tests/golden` |

## P2-M3 amendments (2026-12-08)

Branch search and scheduled stepping change the orchestration surface only.
The hash layout, simulation semantics, snapshot format and observations remain
unchanged. The following rows extend I6, I7 and I10 and add D15.

| # | Invariant | Enforced by |
|---|-----------|-------------|
| D15 | Branch, rollout and `step_batch` results do not depend on thread count: branches are independent, results are collected in branch or request index order, and no float reduction crosses branches. Worker scratch is restored from the same root before every branch | `engine-vec/tests/branch.rs::branch_results_match_threads_and_manual_arena`, `branch_results_match_threads_and_manual_forage` (K=16, T=50, canonical result bytes at 1/2/8 threads and envelope-fork sequential reference); `server::p2m3_tests::rollout_thread_parity`, `server::p2m3_tests::step_batch_thread_parity` |
| I6 | `env/step` supports inclusive per-tick `until` conditions and multi-segment schedules. Stops have fixed reason precedence; events retain tick tags and canonical order subject to the unchanged request-wide `max_events` cap; reward and per-agent sums use per-segment then aggregate `f32` left folds; the final state is hashed once; top-level request keys that `env/step` and `env/step_batch` entries do not use stay ignored as before P2-M3 (only the nested `until` and `schedule` grammars are strict) | Existing I6 tests; `server::p2m3_tests::until_collision_stops_at_first_contact` (20/20 seeds), `server::p2m3_tests::schedule_matches_sequential_calls`, `server::p2m3_tests::schedule_event_cap_is_request_wide`, `server::p2m3_tests::env_step_and_batch_ignore_unknown_request_keys`, `server::tests::multi_tick_hashes_once`; branch sequential-reference tests |
| I7 | `search/rollout` validates every branch before stepping, leaves its root unchanged and creates no persistent environments. Kept states are inserted into their root owner's snapshot store all-or-nothing under the global payload-byte budget and free store capacity, without eviction. Work per tick is bounded by the same validation: an `until` list holds at most `MAX_UNTIL_CONDITIONS` (64) conditions, checked before any tick for `search/rollout`, `env/step` and every `env/step_batch` entry, and `return` lists at most 10 distinct fields, so the tick budget still bounds how long one request occupies the single-threaded dispatcher (100,000 ticks measured 1.00 s with no conditions and 1.37 s with 64 distance conditions; 24.1 s with the 4,096 the grammar once allowed) | Existing I7 tests; `server::p2m3_tests::search_rollout_is_atomic`, `server::p2m3_tests::rollout_keep_budget_and_capacity_are_atomic`, `server::p2m3_tests::until_lists_are_capped_before_stepping`, `server::p2m3_tests::rollout_rejects_repeated_and_oversized_return_lists_before_stepping`, `engine-vec/tests/branch.rs::invalid_late_branch_does_not_step`, `engine-vec/tests/branch.rs::oversized_until_lists_are_rejected_before_stepping` |
| I10 | `search/rollout`, scheduled steps, parallel `step_batch` and `snapshot/diff` remain inside the request panic boundary. A branch task panic leaves its read-only root usable; a batch task panic drops the affected environment and returns `-32603`. Rust unwind scope and abort exclusions remain as above | Existing I10 tests; `server::tests::fuzz_requests_never_panic` including both new methods; `server::p2m3_tests::parallel_panics_leave_server_usable`; `engine-vec/tests/branch.rs` branch panic containment; `engine-protocol/tests/stdio.rs` search/diff subprocess coverage |
| D13 | Hash layout, snapshot format, observations and committed fixtures are unchanged by P2-M3 | `engine-envs/tests/golden.rs::golden_trajectories_match_fixtures`, `golden_snapshot_replays`, `golden_snapshot_bytes_match_fresh_capture`; `git diff --exit-code -- crates/engine-envs/tests/golden` |
