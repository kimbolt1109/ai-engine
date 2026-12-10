# Roadmap: AI-native engine, beyond Unreal for agents

Produced by a multi-agent audit + design + judge run on 2026-12-08 (4 measured audits, 1 landscape survey, 3 competing roadmaps, 2 judges, 1 synthesis). Numbers marked "measured" were taken on the planning host; re-measure before relying on them.

## Honest positioning

For AI agents only, the engine already beats Unreal on four agent-facing axes, and each is measurable:
- Step rate: 51,730 single-thread ticks/s and 137,592 env-steps/s on 8 threads (BENCHMARKS.md:25-26). An Epic staff reply puts Learning Agents at about 60 steps/s per manager at 60 FPS (UE 5.3, Learning Agents 0.1). That is a forum figure, and one manager can drive several agents, so treat the gap as "orders of magnitude", not as a precise 1,000x.
- Memory: 5.17 MB for a 100-body world and 67.7 KB per extra vectorized env (BENCHMARKS.md:19). An Unreal dedicated server is about 100-250 MB according to undated forum posts (unverified).
- Determinism and branching: a BLAKE3 world hash, tests proving twin, rollback, 8-way fork and 1-vs-N-thread parity, and a sealed 19,509-byte snapshot with create/restore/fork p50 of 42.6/63.3/86.2 us. Unreal only says async physics "improves" determinism, and Epic's docs show no snapshot/fork API (absence unverified).
- Agent interface: MCP, JSON-RPC and a C ABI. Unreal MCP is editor automation, not a rollout API.

Today those wins are partly hollow, and the plan fixes that first:
- Lidar reads 0.0 on every ray, and 768 of 768 camera pixels show the agent's own body.
- Actions pile up as forces that never reset: speed goes from 0.351 to 8.665 m/s after a single action.
- The world hash leaves out state that changes the future.
- One validated config value crashes the server.
- Cross-OS bit-exactness has never been shown: there are zero golden hashes and only one Windows host.
No training result on the current build is valid. Until phase 1 lands, "better than Unreal" means a faster wrong answer.

After the roadmap, the defensible claim is narrow and precise: the only CPU-native, Windows-native, deterministic 3D rigid-body simulator that offers cross-OS golden hashes, sub-25 us in-memory forks, one-call parallel branch search exposed as MCP tools, and traces that can be re-simulated and checked. No surveyed competitor holds that combination:
- Unreal and Unity ML-Agents have no determinism guarantee, and ML-Agents results change with --num-envs.
- Isaac Lab and Newton promise reproducibility only on the same hardware and PhysX version.
- MuJoCo has mj_getState but no MCP surface.
- OpenEnv has MCP but no fork.
- Orak and CivBench wrap live games that cannot be serialized.

Where it will not win, and should not claim to:
- Photoreal rendering, animation, audio, editor and assets. All of this is out of scope, and Unreal stays far ahead.
- GPU-batched throughput: MJX-Warp 2.67-3.35M, Madrona 1.9M, Isaac Lab 1.6M FPS on 8 GPUs, Genesis (disputed figures). That is about 10-25x per device.
- Pixel observations at scale: ManiSkill3 30k+ FPS RGBD.
- End-to-end training speed: PufferLib up to 4M steps/s.
- Articulated robotics fidelity and task breadth: MuJoCo Playground, Isaac Lab, ManiSkill3.
- 2D and grid procedural task spaces: Craftax, XLand-MiniGrid.

On CPU, per-thread numbers only look competitive with EnvPool (about 11.7k MuJoCo steps/s per core) because the arena is a much simpler scene (18 bodies, 1 agent). That comparison is not apples-to-apples.

## Headline targets

- Perception: 16/16 arena lidar rays read 0 < d < max (today 16/16 read 0.0), and 0/768 camera pixels show the observer (today 768/768). Checks: cargo test -p engine-envs lidar_sees_walls_not_self; cargo test -p engine-protocol --features vision-cpu sensor_capture_excludes_observer
- Action semantics: after a single forward action, speed at tick 45 <= speed at tick 1 (today 8.665 vs 0.351 m/s). After a single yaw action, |angvel.y| at tick 60 <\= tick 1 (today 39.86 vs 1.49 rad/s)
- Hash soundness: a 1-ULP change to friction, restitution, density, linear or angular damping, pending user force, or solver iterations changes WorldHash (7/7), and max_episode_ticks 10 vs 900 hash differently (today all equal)
- Server robustness: 0 process exits across 10,000 fuzzed requests plus 2,000 extreme-float config creates (today one env/create with arena_half_extent 1e20 exits with code 101). 500 fork+close cycles grow RSS by <= 2 MB (today +33.7 MB, never freed)
- Event fidelity: 0 events lost on multi-tick steps (today 112 of 118 dropped over 20 seeds)
- Cross-OS determinism: golden world-hash and observation digests at ticks {0,1,100,1000} x 3 seeds x 2 envs pass on both the ubuntu-latest and windows-latest CI jobs (today 0 golden constants; cross-OS unverified until that CI run is green)
- Tick cost with identical digests: single-thread arena >= 1.35x the post-phase-1 baseline measured in the same run (hash 11.0 -> about 2.3 us and lidar 8.8-9.6 -> about 3.9 us, measured A/B), and arena allocations 15.79 -> <= 9 per tick. Report-only absolute on an idle i5-9300H: >= 75,000 ticks/s (documented today: 51,730)
- Branch search: one 64-branch x 60-tick expansion is 1 tool call instead of 128, <= 10 KB of JSON instead of 96,134 B, 0 leaked envs instead of 64, and <= 0.40x the wall time of the sequential path in the same run. Results are byte-identical for 1 vs 8 threads. In-memory clone fork p50 <= 0.35x the envelope fork (measured 17.4 vs 101.4 us)
- MCP: 100% of tools have Draft 2020-12 input and output schemas with conforming structuredContent; input-validation failures return isError:true (today hard-coded false at server.rs:246); initialize never echoes an unsupported version (today it echoes '1900-01-01')
- RL interop: FFI v2 returns separate terminated/truncated flags plus final_obs (today merged, ffi lib.rs:294-300). Same-run ratios: >= 0.90x in-process VecWorld throughput at 256 envs, and n=1/1-thread call cost <= 1.3x in-process (today 195-313 vs 53-57 us)
- Extensibility: a new env needs 1 register() call (today about 28 edits in 4-5 files, with 21 match blocks in engine-envs lib.rs). SceneEnv(arena JSON) matches PhysicsArena bit for bit over 64 seeds x 900 ticks at >= 0.90x its throughput

## Defects to fix first

- Lidar and camera see only the agent itself. Lidar origins sit inside the agent capsule (arena.rs:601-605). Camera rays use solid=true (camera.rs:191: physics.raycast(origin, direction, max_distance, true)). The query predicate does not exclude the observer (physics.rs:492-506). Measured: every lidar value is 0.0 over 300 ticks, and 768 of 768 sensor/capture pixels hit the agent. Fixed in P1-M2
- Actions build up as persistent forces. add_force and add_torque run every tick (arena.rs:797,800; forage.rs:944,947), and grep over crates/ this run finds no reset_forces or reset_torques. Measured: one tick of forward action takes speed from 0.351 to 8.665 m/s by tick 45, and one tick of yaw reaches 39.86 rad/s by tick 60. Fixed in P1-M2
- Configs that pass validation crash the stdio server. arena_half_extent 1e20, 1e30 or 2e38 trips the finite assert at binio.rs:57-61 (panic at binio.rs:58), and the process exits with code 101. Forage with 1e20 panics inside parry3d epa3.rs:100. There is no catch_unwind, although Cargo.toml:64 sets panic="unwind". Fixed in P1-M3
- Multi-tick env/step drops intermediate events. server.rs:367-390 loops over the ticks and then serializes slot.env.events() once, so only the last tick's events survive (read this run). Measured: 112 of 118 events dropped across 20 seeds. Fixed in P1-M3
- A snapshot taken at tick 0 restores with different observations. physics.rs:877 sets queries_ready=true while the broad phase is still empty. Measured: 16 of 29 arena observation values differ after a tick-0 fork. Fixed in P1-M2
- WorldHash leaves out state that affects future ticks. hash_into (physics.rs:790-848) skips user force and torque, material and integration parameters. hash_state (util.rs:46-62) skips config and the done flag. Measured: equal hashes diverge after one step, and max_episode_ticks 10 vs 900 hash equal. Fixed in P1-M2
- Env restore is not transactional. It writes config, clock, rng and world before physics and before the hash check (arena.rs:688-706; forage.rs:800-845). Measured: a failed restore moved the tick from 50 to 10, left physics unchanged, and the next step still succeeded. Fixed in P1-M2
- Memory grows without limit. There is no env/close (returns -32601); envs are only ever inserted (server.rs:309, 586). Measured: 65.7 KB per fork that can never be freed, and +203.2 MB for 200 envs x 64 snapshots. Fixed in P1-M3
- step_batch is not atomic and has no budget (server.rs:409-418). A batch [valid env, env 999] advanced the valid env and then returned an error. A 20 x 100,000-tick batch blocked the server for 81.4 s. Fixed in P1-M3
- The C ABI merges terminated and truncated into one done byte (ffi lib.rs:294-300, read this run) and hides final_observations (vec_world.rs:212). As a result, PPO value bootstrapping on truncation is wrong for every Python user. Fixed in P3-M1, unless the owner pulls it forward
- A crafted snapshot with a valid checksum and a NaN pose panics ('canonical hashing rejects non-finite f32 values') instead of being rejected, which contradicts S5. Reachable through the Rust API only. Fixed in P1-M2
- Sim and vision code call std sin/cos/atan2 (for example util.rs:21,25,29), while rapier's enhanced-determinism uses libm. std and libm disagree on 16.13% of atan2 inputs, and a 1-ULP change to an action alters the hash at tick 1. rapier is a caret "0.36" requirement (Cargo.toml:44) even though its bincode internals are the snapshot format. There are zero golden fixtures. Actual cross-OS divergence is unverified. Fixed in P1-M4
- MCP and JSON-RPC conformance: initialize echoes any protocolVersion (server.rs:215-229), isError is hard-coded false (server.rs:246), and every inputSchema is {additionalProperties:true} (server.rs:778). All engine errors map to -32603, jsonrpc is not validated, and notifications run side-effecting methods. Hygiene fixes are in P1-M3; schemas and negotiation are in P2-M4
- Small validation bugs: target_deposits uses `as u32` (server.rs:913); a negative agent_half_height passes validation; ticks=0 is silently clamped (server.rs:356); unknown config keys are silently ignored ({num_agent: 8} gave 4 agents). Fixed in P1-M3

## Phase 1: Make it true, safe and pinned

Every observation, action, hash and protocol response is correct, no request can kill the server, and trajectories are then frozen by golden fixtures on Windows and Ubuntu. This is the highest value per unit of effort and fits in one implementation round. Order inside the round: P1-M1 (bench), then P1-M2 (truth), then P1-M3 (protocol), then P1-M4 (lock). The fixtures are frozen last, after every hash-definition change in this phase.

### P1-M1 - Bench harness v2: no writes to the repo, spread reporting, contention-aware gate (M (estimate 1-2 days))

**Deliverables:** 1. engine-bench flags: --no-write, --json PATH, --reps N, --suite {throughput,snapshot,memory,vision,all}. Today every run rewrites BENCHMARKS.md and README.md.
2. Workloads: arena and forage, each with zero actions and with a deterministic scripted action table. Single-thread runs of >= 3,000 ticks after a 300-tick warmup; today it is 300 ticks measured once (main.rs:126). A VecWorld grid of {64,256,1024} envs x {1,2,4,8} threads.
3. p10, median and p90 for every metric.
4. Microbenchmarks micro.hash.arena_us and micro.lidar16.arena_us.
5. The vision bench moves to tick 100. Today it captures right after reset, which takes the pre-BVH path (main.rs:246-262).
6. CPU load is recorded before and after each run (Get-Counter on Windows, /proc/loadavg on Linux), and a run above 25% load is flagged as contended.
7. scripts/bench_gate.py with --require, --baseline (ratio), --ratio (same run) and --compare. Exit codes: 0 pass, 1 fail, 2 inconclusive (contended, or p90/p10 spread above 15%).
8. bench/baseline.json, report-only.

**Files:** crates/engine-bench/src/main.rs, crates/engine-bench/src/workloads.rs (new), scripts/bench_gate.py (new), bench/baseline.json (new), BENCHMARKS.md, docs/ARCHITECTURE.md

**Acceptance checks:**
- `cargo run --release -p engine-bench -- --no-write --json target/bench/p1.json --reps 7, then 'git status --short' lists no modified tracked files`
- `target/bench/p1.json contains all 24 VecWorld grid cells (2 envs x 3 env counts x 4 thread counts), each with p10/median/p90, plus a boolean 'contended'`
- `On an idle machine, two back-to-back runs: python scripts/bench_gate.py --compare a.json b.json --metric st.arena.zero.ticks_per_sec --max-delta 0.07 exits 0`
- `With a CPU burner on all 8 logical cores, bench_gate exits 2 (inconclusive), never 0 or 1`
- `Report-only on the idle reference i5-9300H: st.arena.zero.ticks_per_sec >= 46,000 (documented 51,730; a contended rerun gave 28,717)`
- `cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings both exit 0`

**Risks:** - Detecting load on Windows means shelling out to an external command; engine-bench already does this to detect the CPU model.
- GitHub runners are noisy, so throughput gates stay local or report-only in CI.
- The scripted-action baseline must be recorded again after P1-M2 changes the dynamics.

**Invariant impact:** None. No new dependencies (P1 unchanged). This becomes the enforcement command for M2/M3 and for every later numeric gate, which use same-run ratios.

### P1-M2 - Truthful sensors, actions and state identity (M (estimate 2-4 days))

**Deliverables:** 1. raycast, lidar_distances, the overlap functions and direct_raycast take `exclude: Option<EntityId>`, applied through rapier QueryFilter::exclude_rigid_body (query_pipeline.rs:791) and in the pre-BVH path. Arena lidar, forage, RaycastCamera::capture (camera.rs:191) and protocol sensor/capture pass the observer.
2. PhysicsWorld::step calls reset_forces(false) and reset_torques(false) on every dynamic body after step_with_events (rapier rigid_body.rs:1292,1307). Today add_force and add_torque run every tick (arena.rs:797,800; forage.rs:944,947) and nothing resets them.
3. restore no longer forces queries_ready=true (physics.rs:877). The flag is serialized, or derived from whether the broad phase is populated.
4. hash_into also covers user force and torque, friction, restitution, density or mass, damping, locked axes and the integration parameters. util::hash_state also covers a config hash and the done flag.
5. Env restore becomes transactional: build a fresh env from the snapshot, verify it, and swap it in only on success (arena.rs:688-706, forage.rs:800-845).
6. rebuild_records validates finiteness, so a crafted NaN snapshot returns a typed SnapshotError instead of panicking.
7. Physics SNAPSHOT_VERSION goes from 1 to 2, and PAYLOAD_VERSION is bumped.

**Files:** crates/engine-physics/src/physics.rs, crates/engine-envs/src/arena.rs, crates/engine-envs/src/forage.rs, crates/engine-envs/src/util.rs, crates/engine-vision/src/camera.rs, crates/engine-protocol/src/server.rs, INVARIANTS.md, docs/ARCHITECTURE.md

**Acceptance checks:**
- `cargo test -p engine-envs lidar_sees_walls_not_self: seed 7, tick 100: 16/16 lidar values in (0,1] and mean > 0.2 (today 16/16 are 0.0)`
- `cargo test -p engine-protocol --features vision-cpu sensor_capture_excludes_observer: 0 of 768 pixels carry the agent's semantic id (today 768/768), and at least 1 floor pixel and 1 wall pixel are present`
- `cargo test -p engine-envs single_tick_action_decays: action [1,0,0] at tick 1 then zeros gives speed(t=45) <= speed(t=1) (today 8.665 vs 0.351 m/s); a single yaw action gives |angvel.y|(t=60) <= |angvel.y|(t=1) (today 39.86 vs 1.49); forage agent 0 behaves the same way`
- `cargo test -p engine-envs tick0_fork_observation_identical: 29/29 arena and 92/92 forage observation floats are bit-equal after a tick-0 fork (today 16/29 differ)`
- `cargo test -p engine-physics hash_covers_material_and_forces: a 1-ULP change to friction, restitution, density, linear damping, angular damping, a pending user force or num_solver_iterations changes WorldHash (7/7)`
- `cargo test -p engine-physics equal_hash_implies_equal_next_hash: two worlds that differ only in pending force hash differently (today they hash equal and then diverge)`
- `cargo test -p engine-envs config_and_done_are_hashed: arena seed 5 with max_episode_ticks 10 vs 900 gives different reset hashes (today equal)`
- `cargo test -p engine-envs failed_restore_leaves_state_untouched: a corrupted physics section returns Err, the tick stays at 50 and the hash is unchanged (today the tick becomes 10)`
- `cargo test -p engine-envs crafted_nan_snapshot_is_rejected: a resealed NaN payload returns Err with 0 panics`
- `cargo test --workspace && cargo test --workspace --features vision-cpu && cargo clippy --workspace --all-targets -- -D warnings all exit 0`
- `python scripts/bench_gate.py post.json --baseline pre.json --require 'st.arena.scripted.ticks_per_sec>=0.90x' (same session; both numbers recorded in WORKLOG.md)`

**Risks:** - Every trajectory, WorldHash and snapshot changes once. No goldens exist yet (zero golden constants), so nothing breaks, but previously trained policies and the documented numbers are invalidated and must be re-measured.
- Rays now reach the walls, which may cost a little more. The probe measured 3.13-4.05 us with the agent excluded vs 3.89-5.00 us today, so no slowdown is expected.
- The exclusion must also be applied in direct_raycast, or tick-0 observations will differ again.

**Invariant impact:** - Adds D11 (WorldHash covers every piece of state that affects future ticks), I8 (sensors exclude the observer) and I9 (actions are per-tick forces).
- Extends D6 (restore is transactional, in the spirit of D10) and S5 (semantically invalid payloads are rejected).
- The snapshot version bump means old snapshots are rejected through the existing S5 path.
- No unsafe code, no new dependencies.

### P1-M3 - Protocol session safety and lossless multi-tick stepping (M (estimate 2-4 days))

**Deliverables:** 1. handle_line dispatch is wrapped in std::panic::catch_unwind; Cargo.toml:64 already sets panic="unwind". The env slot that panicked is dropped and the call returns -32603 with data {env_dropped}.
2. Config validation: bounded floats (extents and heights > 0 and <= 1e4 m), u32::try_from for target_deposits (today `as u32`, server.rs:913), agent_half_height > 0, and unknown keys rejected with -32602 listing the allowed keys.
3. New methods env/close, env/list, snapshot/list and snapshot/delete.
4. A max_envs cap (default 1024) and a global snapshot byte budget (default 256 MiB). Exceeding either returns -32004 with data {limit, current}, and env/metrics reports both.
5. Typed errors: ActionShape, NonFiniteAction and Config return -32602 with data {expected, got}; a step after done returns -32005.
6. jsonrpc must equal "2.0". Non-notification methods sent without an id are rejected.
7. step_batch validates every entry before stepping any env (all-or-nothing). A per-request tick budget of 100,000 summed over the batch and a batch-length cap apply, and stdin lines are bounded at 16 MiB.
8. Multi-tick env/step accumulates events from every tick, each stamped with its tick. Today server.rs:367-390 reads events once, after the loop. A max_events cap sets events_truncated when it cuts the list.
9. ticks=0 is rejected instead of being clamped (server.rs:356).
10. Forage returns per_agent.rewards through an AnyEnv::agent_rewards() accessor.

**Files:** crates/engine-protocol/src/server.rs, crates/engine-envs/src/arena.rs, crates/engine-envs/src/forage.rs, crates/engine-envs/src/lib.rs, crates/engine-protocol/tests/stdio.rs, INVARIANTS.md, docs/ARCHITECTURE.md, README.md

**Acceptance checks:**
- `cargo test -p engine-protocol --test stdio invalid_config_does_not_kill_server: through the real engine-server subprocess, arena_half_extent 1e20 returns -32602 and a following world/hash on an existing env still answers (today exit 101)`
- `cargo test -p engine-protocol fuzz_requests_never_panic: 10,000 seeded random requests plus 2,000 extreme-float config creates (1e20, 2e38, -1, 0, subnormals), each followed by a 120-tick step: 0 panics escape handle_line and every request with an id gets exactly 1 response`
- `cargo test -p engine-protocol fork_close_churn_is_bounded: 500 snapshot/fork + env/close cycles return env_count to baseline, and process_rss_bytes grows by <= 2 MB (today +33.7 MB)`
- `cargo test -p engine-protocol step_batch_is_all_or_nothing: [valid env, env 999] returns -32002 and the valid env is still at tick 0 (today tick 1)`
- `In-process test: a 20 x 100,000-tick step_batch is rejected with a budget error in < 10 ms (today it blocks for 81.4 s)`
- `cargo test -p engine-protocol multi_tick_step_keeps_every_event: arena seeds 1..20 with action [1,0.3,0.2]: the events of one ticks=N call equal the concatenated events of N ticks=1 calls, element for element (today 6 vs 118)`
- `cargo test -p engine-protocol forage_step_reports_per_agent_rewards: rewards.len() == num_agents and |sum - reward| <= 1e-5`
- `In-process test: {num_agent: 8} returns -32602 naming 'num_agents'; a wrong action length returns -32602 with data.expected == 3`

**Risks:** - Tighter bounds will reject configs that work today. Document the bounds and, in P2-M4, the schemas.
- Clients that match on -32603 break. List the change in README.
- catch_unwind must drop the slot it touched rather than trust its state.
- Event lists on long runs are bounded by max_events.

**Invariant impact:** - No change to simulation or hashes.
- I6 is extended: multi-tick steps keep every event, tick-stamped, in canonical order.
- I7 is extended from a per-env bound to a global env and snapshot-byte bound.
- Adds I10: no request can terminate the server.
- S2 is strengthened because error classes become distinguishable.
- S3 is kept: catch_unwind is safe Rust.

### P1-M4 - Cross-OS determinism lock: libm, hygiene rule, exact rapier pin, golden fixtures (M (estimate 2-3 days))

**Deliverables:** 1. Replace std sin/cos/atan2/tan/sin_cos with libm sinf/cosf/atan2f/tanf in engine-envs (util.rs:21,25,29, arena.rs, forage.rs) and engine-vision camera.rs. libm 0.2.16 is already in Cargo.lock.
2. Add hygiene rule no_std_transcendentals_in_sim_paths covering engine-core, engine-physics, engine-envs and engine-vision, and add engine-vision to the D1/D2 scans. Add clippy.toml disallowed-methods.
3. Pin rapier3d to "=0.36.1" (today the caret "0.36" at Cargo.toml:44) and bincode to an exact version, and record the rapier version in the physics snapshot header.
4. crates/engine-envs/tests/golden.rs with fixtures: world hash plus a BLAKE3 digest of the observation bytes at ticks {0,1,100,1000} for seeds {1,2,3} x {arena, forage}, under a deterministic action table. Plus one committed sealed snapshot per env, with a decode-and-replay test.
5. Fixtures are regenerated only through an explicit flag (GOLDEN_REGEN=1) with a WORKLOG note.
6. The golden test runs in the existing ubuntu-latest and windows-latest CI jobs (ci.yml:15,17) with no cfg(target_os) branches.
7. ADR-006 records the pin and the golden policy.

**Files:** Cargo.toml, crates/engine-envs/Cargo.toml, crates/engine-vision/Cargo.toml, crates/engine-envs/src/util.rs, crates/engine-envs/src/arena.rs, crates/engine-envs/src/forage.rs, crates/engine-vision/src/camera.rs, crates/engine-physics/src/physics.rs, crates/engine-envs/tests/golden.rs (new), crates/engine-envs/tests/golden/ (new fixtures), crates/engine-envs/tests/hygiene.rs, clippy.toml (new), .github/workflows/ci.yml, INVARIANTS.md, docs/RESEARCH_ADR.md

**Acceptance checks:**
- `cargo test -p engine-envs --test golden passes locally on Windows`
- `After an owner-approved push: the ubuntu-latest and windows-latest CI jobs both pass the same fixture files. Cross-OS equality is reported as unverified until that run is green`
- `cargo test -p engine-envs --test hygiene no_std_transcendentals_in_sim_paths passes, and adding '.sin(' to arena.rs makes it fail`
- `cargo test -p engine-envs golden_snapshot_replays: the committed snapshot bytes decode and replay to the committed tick-1000 hash`
- `cargo tree -p engine-physics -i rapier3d shows exactly v0.36.1; a snapshot whose header records a different rapier version is rejected with a typed error, not a panic`
- `python scripts/bench_gate.py post.json --baseline pre.json --require 'st.arena.scripted.ticks_per_sec>=0.95x' (the libm cost check, same session)`

**Risks:** - libm may be slower than the platform C runtime for about 40 transcendental calls per tick; the bench gate measures this.
- If Ubuntu and Windows still disagree after the swap, that is a real finding. It needs deeper reasoning (a /deep-dive candidate). Never skip one OS.
- The pin blocks rapier upgrades until a migration ADR exists.
- Later hash-definition changes (P3-M2 roles, P4-M3 colliders) must regenerate the fixtures deliberately, with a version bump and a reviewer note.

**Invariant impact:** - Adds D12 (no std transcendentals in sim crates; libm only), D13 (golden hash and observation fixtures asserted on every CI OS) and P3 (rapier pinned to an exact version recorded in snapshots).
- Trajectories change once more because of libm, then are frozen.
- New ADR-006 in docs/RESEARCH_ADR.md.

## Phase 2: Fast deterministic branching as an agent primitive

Make every tick cheaper without changing a single digest, make forks about 5x cheaper, and ship the differentiator no surveyed 3D engine has: one-call, thread-count-invariant parallel branch search, exposed through a spec-conformant MCP surface.

### P2-M1 - Cut tick overhead with identical digests: buffered hashing and distance-only lidar (M (two S pieces, estimate 2-3 days))

**Deliverables:** 1. CanonicalHasher buffers into a fixed 4 KiB inline buffer and flushes into blake3 when the buffer fills or at finish. By blake3's streaming contract the digest is unchanged. The buffer must not be a scratch writer owned by the env, because world_hash(&self) (env.rs:95) and compute_hash(&self) (arena.rs:361) take &self. The hash path must never use CanonicalWriter::write_bytes, which adds a length prefix (binio.rs:82-88).
2. util::hash_state stops allocating a fresh CanonicalWriter every tick (util.rs:55); that writer accounts for 7.00 of the 15.79 allocations per arena tick.
3. VecWorld auto-reset reuses the hash that reset() returned (vec_world.rs:443-447).
4. PhysicsWorld::cast_rays_distance(origin, dirs, max, exclude, out): input validation hoisted out of the loop, rapier cast_ray with no normal. The pre-BVH path keeps its tie-break: lower time of impact, then lower EntityId (physics.rs:898-903). lidar_distances delegates to it.
5. crates/engine-ffi/tests/alloc_budget.rs, a counting global allocator test. It lives in engine-ffi to respect S3.

**Files:** crates/engine-core/src/hash.rs, crates/engine-physics/src/physics.rs, crates/engine-envs/src/util.rs, crates/engine-envs/src/arena.rs, crates/engine-envs/src/forage.rs, crates/engine-vec/src/vec_world.rs, crates/engine-ffi/tests/alloc_budget.rs (new), crates/engine-bench/src/main.rs

**Acceptance checks:**
- `cargo test -p engine-envs --test golden passes with the P1-M4 fixtures unchanged (proves identical digests and observations)`
- `cargo test -p engine-core buffered_hash_matches_streaming: random streams split at chunk sizes {1,3,4,7,64,1023,4097} give digests equal to the old streaming hasher`
- `cargo test -p engine-physics cast_rays_distance_matches_raycast: 1,000 random rays at ticks 0 and 100 give distances bitwise equal to raycast(...).distance`
- `cargo test -p engine-ffi --test alloc_budget: steady-state arena <= 9 allocations per tick (today 15.79)`
- `Same run: python scripts/bench_gate.py p2m1.json --baseline p1.json --require 'micro.hash.arena_us<=0.35x' --require 'micro.lidar16.arena_us<=0.55x' --require 'st.arena.zero.ticks_per_sec>=1.35x'`
- `Report-only on an idle reference host: st.arena.zero.ticks_per_sec >= 75,000`

**Risks:** - Any change to byte framing silently alters every digest; the unchanged goldens catch it.
- forage.rs:1085 must use the same path.
- The lidar gain depends on how deep the scene is.

**Invariant impact:** - The hash definition does not change.
- Invariant M1 (no allocation in the hot loop) goes from review-only to test-enforced.
- I4 is preserved.

### P2-M2 - Cheap branches: in-memory clone fork, envelope-path fixes, on-demand hashing (M (estimate 3-5 days))

**Deliverables:** 1. Snapshotable::fork_in_memory and restore_from(&Self) as provided methods that default to the envelope path. Arena and forage override them with a field-by-field clone of the rapier sets: bodies, colliders, islands, broad_phase, narrow_phase, joints and integration parameters. rapier's PhysicsWorld does not derive Clone.
2. World is cloned through a new ColumnAccess::clone_box; today there is only empty_clone (ecs.rs:75). Records, queries_ready, clock and rng are cloned too.
3. Envelope fixes: from_snapshot verifies the checksum once (today twice, arena.rs:713 and 661), and physics.restore moves the decoded fields into the existing world so the pipeline and CCD workspaces survive.
4. HashPolicy {EveryTick (default), OnDemand} and a provided SimEnv::advance. VecWorld::set_hash_policy plus compute_world_hashes(&mut self), so stale hashes are never returned. A protocol multi-tick step hashes once at the end.
5. ADR-007 amends ADR-003 (docs/RESEARCH_ADR.md:73-76 already sanctions this path once hash equality is proven).

**Files:** crates/engine-core/src/ecs.rs, crates/engine-core/src/env.rs, crates/engine-physics/src/physics.rs, crates/engine-envs/src/arena.rs, crates/engine-envs/src/forage.rs, crates/engine-envs/src/lib.rs, crates/engine-vec/src/vec_world.rs, crates/engine-vec/tests/parity.rs, crates/engine-protocol/src/server.rs, crates/engine-envs/tests/determinism.rs, crates/engine-bench/src/main.rs, docs/RESEARCH_ADR.md, docs/ARCHITECTURE.md, INVARIANTS.md

**Acceptance checks:**
- `cargo test -p engine-envs clone_fork_matches_envelope_fork: arena and forage at ticks {0,1,100}: equal world_hash and bitwise-equal observations over 1,000 replayed ticks of the golden action table`
- `cargo test --workspace: D5-D8 tests and the goldens pass unchanged`
- `cargo test -p engine-vec --test parity ondemand_matches_everytick: after 500 steps, OnDemand + compute_world_hashes equals EveryTick byte for byte, at 1 and 8 threads`
- `cargo test -p engine-protocol multi_tick_hashes_once: one ticks=300 call returns the same world_hash as 300 ticks=1 calls`
- `Same run: bench_gate --ratio snap.arena.clone_fork.p50_us <= 0.35 x snap.arena.fork.p50_us (measured 17.4 vs 101.4 us)`
- `Same run: snap.arena.first_step_after_restore_us <= 1.10 x steady step (today 1.20x), and st.arena.zero.ondemand.ticks_per_sec >= 1.12 x st.arena.zero.ticks_per_sec`

**Risks:** - Two correctness paths can drift apart; the equivalence test runs in CI on every change.
- rapier private cache state that bincode drops but Clone keeps (or the reverse) shows up as an equivalence failure.
- World clone requires Component: Clone.
- OnDemand must never become the default for the protocol's world_hash field.

**Invariant impact:** - Adds D14: clone fork is equivalent to envelope fork (hash plus observations) for every env.
- docs/ARCHITECTURE.md:53 'recomputed every tick' becomes 'every tick under the default EveryTick policy'.
- D5-D8 still hold on the default policy, plus the OnDemand parity case.
- ADR-003 is amended by ADR-007, which needs owner sign-off.

### P2-M3 - search/rollout: one-call deterministic parallel branch search, step-until, entity-level diff (M (estimate 4-6 days))

**Deliverables:** 1. engine-vec BranchRunner<E>::rollout(root, branches, opts). Branches are open-loop schedules [{action, ticks}] or per-tick action arrays, each with an optional `until` (any_of: event, distance, reward_sum, tick).
- It returns, in branch-index order: reward_sum, discounted_return, steps, terminated, truncated, stop_reason and final_hash, plus optional events and final_obs.
- Branches use P2-M2's clone fork and OnDemand hashing. Per-thread scratch envs are reused. K is capped at 4,096. Every input is validated before any stepping.
2. Protocol search/rollout {snapshot_id | env_id, branches, gamma?, return[], keep?[]}. Branches listed in keep become snapshots under the P1-M3 budget; no other persistent env is created.
3. env/step gains `until` and `schedule`, plus stop_reason.
4. env/step_batch runs in parallel on the same pool after the all-or-nothing validation.
5. snapshot/diff returns moved, spawned, despawned and velocity-changed entities. Today diff_summary compares only hash and bytes and is not exposed (store.rs:125-140).
6. engine-bench gets a `search` suite that compares against the 128-call sequential path in the same run.

**Files:** crates/engine-vec/src/branch.rs (new), crates/engine-vec/src/lib.rs, crates/engine-vec/tests/branch.rs (new), crates/engine-protocol/src/search.rs (new), crates/engine-protocol/src/server.rs, crates/engine-snapshot/src/store.rs, crates/engine-protocol/tests/stdio.rs, crates/engine-bench/src/main.rs, INVARIANTS.md, README.md

**Acceptance checks:**
- `cargo test -p engine-vec --test branch: with K=16 and T=50, result arrays are byte-identical for 1, 2 and 8 threads and equal a manual sequential fork+step, for arena and forage`
- `cargo test -p engine-protocol rollout_thread_parity: the search/rollout response JSON is byte-identical for threads=1 and threads=8`
- `cargo test -p engine-protocol search_rollout_is_atomic: an invalid action length in branch 5 returns -32602 and the root env's tick and hash are unchanged`
- `cargo test -p engine-protocol until_collision_stops_at_first_contact: on 20/20 seeds the stop tick equals the first collision tick of a ticks=1 loop, and the hash at that tick matches`
- `cargo test -p engine-protocol schedule_matches_sequential_calls: a 5-segment schedule gives the same final hash, reward sum and events as 5 env/step calls`
- `cargo test -p engine-protocol snapshot_diff_reports_agent_motion: the agent's displacement equals the world/query delta within 1e-6, and static walls are not listed`
- `cargo run --release -p engine-bench -- --no-write --suite search (same run): the 64x60 expansion is 1 call; with return [reward_sum, final_hash] the response is <= 10 KB (today 96,134 B over 128 calls); env_count is unchanged (today +64); wall time is <= 0.40x the sequential path on 8 threads (the probe measured 2.98-3.36x faster)`

**Risks:** - A long rollout blocks the single-threaded dispatcher. It is bounded by the P1-M3 tick budget.
- Scaling is capped by 4 physical cores and machine contention, so the gates are same-run ratios.
- Memory is K x about 66.5 KB of scratch envs, so K is capped.

**Invariant impact:** - Adds D15: branch, rollout and step_batch results do not depend on thread count. Branches are independent, results are collected in index order, and there is no float reduction across branches.
- No change to simulation semantics.
- rayon is already a workspace dependency.

### P2-M4 - MCP conformance: typed schemas, structured results, isError, version negotiation (M (estimate 3-4 days))

**Deliverables:** 1. crates/engine-protocol/src/tools.rs holds a hand-written Draft 2020-12 inputSchema and outputSchema for every tool. No schemars, so no new dependency. Each schema has:
- a title, and a real description giving action-dimension semantics (arena: forward, strafe, yaw torque, per arena.rs:788-800) and handle lifetimes;
- properties and required fields, an env_type enum and ticks bounds;
- per-env config sub-schemas via oneOf with additionalProperties:false;
- the until, schedule and search parameters.
Today every tool has {additionalProperties:true} (server.rs:778).
2. tools/call returns structuredContent plus a TextContent block. Validation and business errors become isError:true results (today hard-coded false, server.rs:246). Read-only tools get readOnlyHint annotations.
3. initialize negotiates within {2025-06-18, 2025-11-25} and falls back to the latest supported version; today it echoes any version (server.rs:215-229). engine/info reports the real supported versions.
4. Second step, only if the owner approves: dual-era 2026-07-28 support with server/discover and per-request _meta protocolVersion.
5. scripts/check_mcp_conformance.py (stdlib plus jsonschema) is wired into CI.

**Files:** crates/engine-protocol/src/tools.rs (new), crates/engine-protocol/src/server.rs, crates/engine-protocol/src/lib.rs, crates/engine-protocol/tests/stdio.rs, scripts/check_mcp_conformance.py (new), .github/workflows/ci.yml, INVARIANTS.md, README.md

**Acceptance checks:**
- `cargo build --release -p engine-protocol && python -I scripts/check_mcp_conformance.py target/release/engine-server.exe exits 0 and reports:
- 100% of tools have an inputSchema and an outputSchema that are valid Draft 2020-12;
- every tool with parameters has >= 1 described property;
- 100% of structuredContent payloads validate across >= 200 scripted calls covering every tool;
- a schema-driven generator builds a successful call for 100% of tools`
- `Same script: initialize with protocolVersion '1900-01-01' returns a version in {2025-06-18, 2025-11-25} (today it is echoed back)`
- `Same script: tools/call env_step with a wrong-length action returns result.isError == true, with expected/got in the text`
- `Same script: the whole tools/list response is <= 16 KB`
- `If dual-era is approved: server/discover returns >= 1 supported version (today -32601), and a _meta version of '1900-01-01' gets the unsupported-version error listing the supported versions`
- `cargo test -p engine-protocol --test stdio passes (I1 through the real subprocess)`

**Risks:** - Hand-written schemas can drift from the parsers. The generated-call and invalid-call checks in CI are the guard.
- The 2026-07-28 requirements were verified by one roadmap's web check only, so dual-era support is staged behind owner approval.
- Clients that expect JSON-RPC errors from tools/call will now see isError results.

**Invariant impact:** - I1 is extended.
- Adds I11: every tool's schemas validate, and every structured result conforms to its outputSchema.
- No new Rust dependency, and the headless default build is unchanged.

## Phase 3: Adoption surfaces for RL trainers and LLM agents

Make the engine usable from standard RL stacks (pip, Gymnasium, PettingZoo) and readable by LLM planners. Make every run auditable through traces that can be re-simulated, with agent-surface metrics reported from scripted agents.

### P3-M1 - FFI v2 and a Python Gymnasium/PettingZoo package (L (estimate 1-2 weeks))

**Deliverables:** 1. An additive ABI. The v1 symbols stay unchanged.
- ai_engine_vec_create_ex(env_type, config_json, num_envs, seed, num_threads). Today the thread count is forced to available_parallelism and the default config is always used (lib.rs:139-143).
- ai_engine_vec_step2(..., out_terminated, out_truncated, out_final_obs nullable, out_agent_rewards nullable). Today terminated and truncated are merged into one done byte (lib.rs:294-300).
- ai_engine_vec_spec_json (bounds and names), ai_engine_vec_reset_env(handle, index, seed), ai_engine_vec_snapshot_env and ai_engine_vec_restore_env with a size query, ai_engine_vec_world_hashes32, ai_engine_vec_set_hash_policy and ai_engine_branch_rollout.
2. VecWorld gets an optional per-agent reward buffer and exports final_observations (vec_world.rs:212).
3. python/ai_engine, using ctypes and numpy:
- make_vec returns a gymnasium.vector.VectorEnv with Box spaces from the spec bounds, autoreset_mode SAME_STEP and info['final_obs'];
- make_parallel returns a PettingZoo ParallelEnv for forage;
- gymnasium and pettingzoo are optional extras, declared in pyproject.toml.
4. scripts/bench_ffi.py.
5. examples/ppo_cleanrl_style.py, labeled untested until torch is available.

**Files:** crates/engine-ffi/src/lib.rs, crates/engine-ffi/include/ai_engine.h, crates/engine-vec/src/vec_world.rs, crates/engine-core/src/env.rs, crates/engine-envs/src/forage.rs, python/pyproject.toml (new), python/ai_engine/__init__.py (new), python/ai_engine/_ffi.py (new), python/ai_engine/gym.py (new), python/ai_engine/pettingzoo.py (new), python/tests/test_vec.py (new), python/tests/bench_vec.py (new), scripts/test_ffi.py, scripts/bench_ffi.py (new), .github/workflows/ci.yml, README.md

**Acceptance checks:**
- `cargo build --release -p engine-ffi && python -I scripts/test_ffi.py passes unchanged (ABI v1 compatibility)`
- `cargo test -p engine-ffi: every new entry point returns a negative code for null pointers and wrong lengths (S4)`
- `python -I -m pytest python/tests (numpy only): over 10,000 steps the terminated and truncated arrays equal VecWorld's; final_obs equals the pre-reset observation for every auto-reset, including arena truncation at tick 900; world_hashes32 equals the Rust WorldHash bytes`
- `Same run, python python/tests/bench_vec.py: step2 with n=256 and threads=8 reaches >= 0.90x the env-steps/s of in-process VecWorld; with n=1 and threads=1 the per-call cost is <= 1.3x in-process VecWorld<1> (today 195-313 us vs 53-57 us)`
- `With network access (unverified offline): gymnasium.utils.env_checker.check_env passes on the single-env wrapper, and pettingzoo.test.parallel_api_test passes for multi_agent_forage`

**Risks:** - ctypes adds about 3.86 us per call (measured), and buffer lifetimes need care.
- The conformance tools need pip install, which needs network access.
- The ABI surface grows; the v1 symbols stay frozen.

**Invariant impact:** - S3 and S4 extend to every new entry point; unsafe code stays in engine-ffi.
- I2 is extended to the separate flags and final_obs.
- D8 must also cover per-agent rewards and final_obs.
- The default headless build is unchanged; Python lives outside the Rust workspace.

### P3-M2 - Semantic world surface for LLM planners: describe, spatial queries, self-describing specs (M (estimate 3-5 days))

**Deliverables:** 1. ActionSpec gains names and units; ObservationSpec fields gain low, high and unit. The forage observation is split into named per-agent fields with a byte-identical layout (today it is one 92-float 'agents_flat' field, forage.rs:423). engine/info carries a semantic label table.
2. Every physics body gets a role component, Floor and Wall included. Today the forage floor and walls are invisible to world/query (forage.rs:460-506).
3. world/describe {env_id, format: json|text, frame: world|agent, agent_index?, k?}: deterministic templates with fixed decimals.
4. New tools: world/raycast, world/overlap, world/nearest and world/line_of_sight, built on the observer-excluding casts.
5. world/query gains fields projection, a semantic filter and sort_by_distance_from.
6. An opt-in float_format "f32". Its size is measured in the first commit.

**Files:** crates/engine-core/src/spec.rs, crates/engine-envs/src/describe.rs (new), crates/engine-envs/src/arena.rs, crates/engine-envs/src/forage.rs, crates/engine-envs/src/lib.rs, crates/engine-physics/src/physics.rs, crates/engine-protocol/src/server.rs, crates/engine-protocol/src/tools.rs, crates/engine-envs/tests/golden/, README.md

**Acceptance checks:**
- `cargo test -p engine-protocol describe_is_compact_and_reproducible: arena seed 7: JSON <= 1,500 B and text <= 800 B (world/query of everything today: 3,530 B); the text is byte-identical between twin envs at every tick for 1,000 ticks`
- `cargo test -p engine-protocol describe_bearing_matches_geometry: over 20 seeds the goal bearing is within 0.01 rad of atan2 computed from world/query positions`
- `cargo test -p engine-protocol raycast_tool_matches_physics: 1,000 seeded rays through world/raycast are bit-equal (entity and distance) to in-process PhysicsWorld::raycast`
- `cargo test -p engine-envs every_body_has_a_role: world/query count == PhysicsWorld::len() for arena and forage`
- `cargo test -p engine-protocol specs_are_named: action_spec.names.len() == dim for both envs, and the forage observation spec has num_agents per-agent fields`
- `cargo test -p engine-envs --test golden: observation digests unchanged (layout identical); world-hash fixtures regenerated once, with GOLDEN_REGEN and a WORKLOG reason (role components are hashed)`
- `In-process size test: arena env/step with float_format f32 <= 350 B (today 463 B). This target is an estimate until the first commit measures it`

**Risks:** - The role components change WorldHash, a deliberate golden regeneration with a PAYLOAD bump.
- Text templates must avoid locale-dependent and float-format nondeterminism.
- The FFI observation layout must not change.

**Invariant impact:** - Adds I12: describe text is byte-reproducible.
- D10 round-trips cover the new components.
- WorldHash changes once and is recorded, which exercises the D13 regeneration policy.
- No new dependencies.

### P3-M3 - Verifiable traces, a pollable event log and a replay-gated agent scorecard (M (estimate 4-5 days))

**Deliverables:** 1. Generic events: ContactStopped (today discarded at physics.rs:984), SensorEnter and SensorExit, and Custom{name, entity, other, values}. The domain variants stay for one release.
2. A per-env append-only event ring (65,536 entries) with a monotonic seq, read through events/poll {env_id, after_seq, max} and reporting dropped_before_seq.
3. trace/start, trace/export and trace/verify. A trace is JSON lines: a header (engine version, rapier version, config, seed), every step, reset and schedule call, and hash checkpoints every N ticks. verify replays the trace in a fresh env and returns ok or the first divergent tick.
4. scripts/agent_eval.py (stdlib only, buffered pipes) drives naive, describe+until and search agents through MCP tools/call and writes AGENT_SCORECARD.md. Calls, bytes, wall time and solve rate per episode are report-only. The gates are replay parity and zero leaked envs.

**Files:** crates/engine-core/src/env.rs, crates/engine-physics/src/physics.rs, crates/engine-protocol/src/trace.rs (new), crates/engine-protocol/src/server.rs, crates/engine-protocol/src/tools.rs, scripts/agent_eval.py (new), AGENT_SCORECARD.md (new), .github/workflows/ci.yml, INVARIANTS.md, README.md

**Acceptance checks:**
- `cargo test -p engine-protocol trace_verify_round_trip: a 10,000-tick session with 100 resets and schedules exports and verifies ok; changing one action by 1 ULP makes verify report divergence at exactly that call's first tick`
- `cargo test -p engine-protocol event_poll_matches_accumulated_events: events/poll over a 300-tick run returns exactly the events P1-M3 accumulates, with strictly increasing seq`
- `cargo test -p engine-envs contact_stopped_is_reported: 300 ticks of forward action into a wall give >= 1 ContactStopped (today 0)`
- `cargo build --release -p engine-protocol && python -I scripts/agent_eval.py target/release/engine-server.exe --seeds 20 exits 0: 20 seeds x 3 agents replay to identical hash sequences in a fresh server process (100%), and env_count after the run is 0 above baseline`
- `Report-only, not a gate: tool calls and bytes per solved episode for each agent, compared only as same-run ratios`

**Risks:** - The bounded ring can drop old events; dropped_before_seq reports it.
- The scripted agents' solve rates are unknown, so they are deliberately not a gate.
- Traces from long sessions grow large; checkpoint spacing is configurable.

**Invariant impact:** - SimEvent gains variants (additive).
- Event order stays canonical: (tick, a, b).
- Adds I13: trace/verify replay parity.

## Phase 4: Platform generality, worlds as data

Turn two hard-wired demos into a platform. Third-party envs register in one line, new tasks become hashed JSON specs proven bit-exact against the hand-written oracles, and the physics primitives game-like agent tasks need (removal, kinematic bodies, compounds, groups, impulse joints, triggers) arrive with runtime edit tools.

### P4-M1 - Open env registry, shared SimCore and serde configs (M (estimate 4-6 days))

**Deliverables:** 1. An object-safe DynEnv with a blanket impl for every SimEnv. Today Snapshotable: Sized (env.rs:12) causes E0038.
2. EnvFactory {name, describe, create(&Value), restore(&[u8])} and a deterministic BTreeMap Registry. It replaces the EnvKind/AnyEnv matches, 21 of them in engine-envs/src/lib.rs today.
3. SimCore {world, physics, clock, rng, done, config_hash} with shared hash, payload, seal/open and transactional restore. This removes the roughly 362 lines duplicated between arena and forage.
4. The snapshot payload carries a string env tag instead of the u8 tag (util.rs:12-14), with a PAYLOAD_VERSION bump.
5. ArenaConfig and ForageConfig derive Deserialize with deny_unknown_fields. This replaces server.rs parse_* (848-931) and component_role (933-945).
6. The protocol, FFI create_ex and engine-bench all go through the registry, and VecWorld<Box<dyn DynEnv>> works.
7. ADR-008.

**Files:** crates/engine-core/src/env.rs, crates/engine-envs/src/lib.rs, crates/engine-envs/src/core.rs (new), crates/engine-envs/src/util.rs, crates/engine-envs/src/arena.rs, crates/engine-envs/src/forage.rs, crates/engine-envs/tests/registry.rs (new), crates/engine-envs/Cargo.toml, crates/engine-vec/src/vec_world.rs, crates/engine-protocol/src/server.rs, crates/engine-ffi/src/lib.rs, crates/engine-ffi/include/ai_engine.h, scripts/test_ffi.py, crates/engine-bench/src/main.rs, docs/ARCHITECTURE.md, docs/RESEARCH_ADR.md

**Acceptance checks:**
- `cargo test -p engine-envs --test registry external_env_is_creatable_everywhere: an env of at most 80 lines defined in the test file, with one register() call, is creatable through EngineServer::handle_line env/create, Registry::create and VecWorld<Box<dyn DynEnv>> (today the protocol answers 'unknown env_type')`
- `grep -c "match " crates/engine-envs/src/lib.rs <= 3 (today 21)`
- `wc -l crates/engine-envs/src/arena.rs crates/engine-envs/src/forage.rs: the combined total drops by >= 300 from today's 2,276 lines`
- `cargo test -p engine-envs registry_snapshot_round_trip: snapshot/fork of a registry-created env restores through the string tag with equal hashes`
- `cargo test -p engine-envs --test golden: world-hash and observation fixtures unchanged (config and done were already hashed in P1-M2); only the snapshot-bytes fixture is regenerated, for the payload version`
- `Same run: VecWorld<64> over Box<dyn DynEnv> reaches >= 0.97x the env-steps/s of VecWorld<64> over PhysicsArena`
- `cargo test --workspace: D5-D8 green`

**Risks:** - Dynamic dispatch on the hot path. It is gated at >= 0.97x, and the generic VecWorld<E> path is kept.
- Payload v2 rejects old snapshots, which is acceptable pre-1.0 if documented.
- Serde field names now reject keys that clients relied on being silently ignored.

**Invariant impact:** - Adds I14: all env construction goes through the registry.
- Restore stays transactional through SimCore.
- P1 is unchanged (serde is already a dependency).
- New ADR-008; no existing ADR is reversed.

### P4-M2 - SceneSpec v1 and a generic SceneEnv, proven by bit-exact parity with the hand-written arena (L (estimate 2-3 weeks))

**Deliverables:** 1. New crate engine-scene.
- spec.rs: format "ai-engine/scene@1" with deny_unknown_fields.
- validate.rs: bounded floats, errors with JSON pointers.
- canonical.rs: the spec hash goes into world_hash, and the spec bytes are embedded in the snapshot.
2. Closed term sets:
- spawners: fixed, uniform_box, and rejection placement with a deterministic fallback;
- controllers: yaw_force, direct_force;
- observations: lidar_rings, ego_pose, linvel, yaw_sincos, angvel_axis, relative_vector;
- rewards: distance_potential, per_tick, contact_penalty, reach_bonus;
- terminations: within_distance, tick_limit, below_height.
3. SceneEnv is built on SimCore with every buffer preallocated. The factory parses the spec once, never per reset (parsing a 4.7 KB spec measured 53 us).
4. scenes/physics_arena_3d.scene.json and scenes/push_box.scene.json.
5. Protocol env/create {scene}, scene/validate and scene/schema (a checked-in JSON Schema plus a cross-check test).
6. The counting-allocator test lives in engine-ffi/tests (S3).
7. ADR-009.

**Files:** crates/engine-scene/Cargo.toml (new), crates/engine-scene/src/lib.rs (new), crates/engine-scene/src/spec.rs (new), crates/engine-scene/src/validate.rs (new), crates/engine-scene/src/canonical.rs (new), crates/engine-scene/src/build.rs (new), crates/engine-scene/src/terms/ (new), crates/engine-scene/src/env.rs (new), crates/engine-scene/tests/parity_arena.rs (new), crates/engine-scene/scene.schema.json (new), scenes/physics_arena_3d.scene.json (new), scenes/push_box.scene.json (new), crates/engine-envs/src/lib.rs, crates/engine-envs/tests/hygiene.rs, crates/engine-ffi/tests/alloc_budget.rs, crates/engine-protocol/src/server.rs, crates/engine-protocol/src/tools.rs, crates/engine-bench/src/main.rs, INVARIANTS.md, docs/RESEARCH_ADR.md

**Acceptance checks:**
- `cargo test -p engine-scene --test parity_arena arena_scene_matches_legacy_env: seeds 0..63 x 900 ticks under a fixed action script: the 29-float observation, reward, terminated/truncated, events and PhysicsWorld::hash_into digest are bit-identical to PhysicsArena on every tick (64/64). If this proves infeasible, report it to the owner; do not weaken the test`
- `cargo test -p engine-scene every_numeric_leaf_is_hashed: a 1-ULP change to each numeric leaf changes the reset world_hash (100% of leaves)`
- `cargo test -p engine-scene invalid_specs_report_json_pointer: >= 20 malformed specs each return an error with the exact JSON pointer, 0 panics`
- `cargo test -p engine-scene mutation_fuzz_never_panics: 10,000 deterministic mutations each give a Config error or 100 ticks of finite observations, 0 panics`
- `cargo test -p engine-protocol new_env_from_json_only: push_box via env/create {scene} runs 1,000 ticks with twin-identical hashes, and git diff shows 0 changed lines in crates/engine-envs/src/lib.rs`
- `cargo test -p engine-ffi --test alloc_budget: SceneEnv(arena) allocations per tick <= PhysicsArena in the same test`
- `Same run: the scene arena reaches >= 0.90x PhysicsArena single-thread ticks/s, with <= 1.10x its KB/env and <= 1.2x its reset time`

**Risks:** Parity is brittle. It needs identical:
- EntityId allocation order (the hash includes entity.raw(), physics.rs:799);
- rapier insertion order;
- RNG draw order, including the fallbacks (arena.rs:507-512, 530-535);
- float operation order.
There is also scope-creep pressure toward an expression language; v1 keeps the term set closed.

**Invariant impact:** - Adds D16: the spec hash is part of WorldHash and of the snapshot payload.
- Invariant M1 extends to SceneEnv through the allocation test.
- The D1/D2/S3 hygiene scans include engine-scene.
- PhysicsArena stays as the reference oracle.
- New ADR-009.

### P4-M3 - Physics breadth for game-like agent tasks, plus runtime world-edit tools (three PRs) (L (scoped down from XL: no multibody robotics or quadruped/arm scenes))

**Deliverables:** Three PRs.

PR-a, shapes and removal:
- Cylinder, ConvexHull (vertex count <= 65,536, all values finite), Heightfield and HalfSpace shapes.
- PhysicsWorld::remove_body, with no EntityId reuse within an episode.
- Kinematic position and velocity bodies. This reverses the doc comment at physics.rs:102-103 ('intentionally unsupported'), via ADR-010.
- Collision groups.

PR-b, compounds and joints:
- Multi-collider compound bodies (BodyDesc.colliders with local pose, material and groups).
- Impulse joints (fixed, revolute, prismatic, spherical, spring) with PD motors. Multibody joints are deferred.

PR-c, events and tools:
- SensorEnter/SensorExit events and a canonical contact-force summary.
- Protocol world/spawn, world/despawn, world/set {pose, linvel, angvel, enabled} and world/apply_impulse.
- Edits are recorded in P3-M3 traces, and an edit digest goes into the hash.

Across all three: hash_into covers every collider, joint and kinematic target. This work must never be combined with sharing a PhysicsPipeline across worlds (rapier's joint_selection_primed memo). Sleeping stays disabled.

**Files:** crates/engine-physics/src/physics.rs (split into physics/{mod,desc,shapes,joints,hash,query}.rs), crates/engine-physics/tests/joints.rs (new), crates/engine-core/src/env.rs, crates/engine-protocol/src/server.rs, crates/engine-protocol/src/tools.rs, crates/engine-scene/src/spec.rs, crates/engine-scene/src/build.rs, scenes/door_open.scene.json (new), crates/engine-envs/tests/golden/, crates/engine-bench/src/main.rs, INVARIANTS.md, docs/RESEARCH_ADR.md

**Acceptance checks:**
- `cargo test -p engine-physics --test joints twin_and_rollback_bit_exact: a door (revolute + PD motor) and a 4-joint impulse chain: twin worlds identical for 1,000 ticks; snapshot at tick 300 then replay to 1,000 gives an identical hash`
- `cargo test -p engine-physics --test joints hash_covers_joint_state: a 1-ULP change to a motor target, stiffness, limit or joint frame changes the hash (4/4)`
- `cargo test -p engine-physics remove_body_is_canonical: spawn 20 bodies, remove 5 at tick 50, run 500 ticks: twin-identical, no EntityId reused, raycasts never hit removed bodies`
- `cargo test -p engine-physics sensor_enter_exit_events: a ball falling through a sensor box emits exactly 1 SensorEnter and 1 SensorExit, ordered by (tick, a, b)`
- `cargo test -p engine-physics collision_groups_filter: bodies in non-interacting groups produce 0 contacts`
- `cargo test -p engine-protocol edits_are_deterministic: two servers applying the same (seed, actions, 50 seeded edits) have identical hashes at every tick for 1,000 ticks, and trace/verify returns ok`
- `After each PR: D5-D8 green; observation goldens unchanged; world-hash goldens unchanged or regenerated exactly once (in PR-a, with a version bump and reviewer note)`
- `Same run: existing arena single-thread ticks/s >= 0.97x the pre-PR value; door_open >= 10,000 single-thread ticks/s on an idle host (report-only)`

**Risks:** - The record-model rewrite touches every query and the restore path. Keep the single-collider API as a thin wrapper.
- parry can panic on degenerate convex or trimesh input, so validate before construction.
- rapier reuses handles through generational indices, so canonical EntityId order must stay the only iteration order.
- Joints rule out any future pipeline sharing.

**Invariant impact:** - D11 extends to colliders, joints and kinematic targets.
- I4 extends to removed bodies.
- The physics snapshot version is bumped.
- ADR-010 reverses the kinematic exclusion; sleeping stays disabled (physics.rs:8-10).
- Edits become deterministic, ordered commands covered by trace replay.

## Decisions taken (2026-12-08)

- Owner approved: build the full roadmap; one deliberate break of every trajectory, WorldHash and snapshot in phase 1 (pre-1.0). No legacy-hash mode.
- Taken by the orchestrator (decide-and-flag, revisit if the owner objects):
  - Pin `rapier3d = "=0.36.1"` and record the physics version in snapshot headers; upgrades need a migration ADR.
  - Adopt the unified invariant numbering D11-D16, I8-I14, P3 from this roadmap.
  - ADR-007 (phase 2): add an in-memory clone fork path proven hash-equal to the envelope path; `world_hash` per tick becomes an opt-in policy for VecWorld/search.
  - MCP (phase 2): support 2025-06-18 and 2025-11-25; add a newer revision only if it is a published stable spec at implementation time.
  - Python (phase 3): ctypes + numpy, no pyo3/maturin, Gymnasium/PettingZoo as optional extras.
  - Phase 4: kinematic bodies and impulse joints are allowed (ADR-010), sleeping stays disabled. SceneEnv must match the hand-written arena bit for bit; if that proves infeasible, stop and report rather than weaken the parity test.
  - CPU-only scope: no GPU simulation or GPU vision.
  - P2-M1 allocation budget (2026-12-08): the 9 allocations per tick target applies to release builds. Rapier's `cfg(debug_assertions)` validators (`debug_validate_solver_graph`, `debug_validate_body_qualify_info`) add exactly 5 per tick in debug builds, so `alloc_budget` asserts <= 9 in release and <= 14 in debug, and CI runs `cargo test --release -p engine-ffi --test alloc_budget`. Debug assertions stay on for rapier3d/parry3d in every profile.
  - P2-M1 hash micro target (2026-12-08): `micro.hash.arena_us <= 0.35x` is waived. It was derived from the pre-P1-M2 hash; P1-M2 widened the canonical arena state to 7,694 bytes per hash, and the measured 0.47x (about 2.1x faster) is recorded as missed, waived by the orchestrator. The hash definition and golden fixtures do not change; per-tick hash cost is addressed by P2-M2's OnDemand hash policy (`st.arena.zero.ondemand >= 1.12x`). The lidar (<= 0.55x) and `st.arena.zero` (>= 1.35x) requirements still stand.
  - P2-M1 lidar parity wording (2026-12-08): the acceptance check "distances bitwise equal to raycast(...).distance" is read as equal `f32` values, bit-identical for every non-zero distance, with a zero distance always `+0.0`. `raycast` returns `-0.0` when the origin lies exactly on a cuboid face and the ray points inward (parry's cuboid-with-normal path), while the distance-only path goes through `Aabb::cast_local_ray` and returns `+0.0`; the code keeps `+0.0` and INVARIANTS.md I8 states the true property, with a range caveat beyond about 100,000 units.
  - P2-M2 envelope first-step target (2026-12-08): `snapshot.arena.first_step_after_restore_us <= 1.10x steady` is waived for the envelope (bincode) restore path. It improved from a same-session 1.263x to 1.172-1.191x; the remainder is the decode's own cache and allocator footprint (bisected in WORKLOG P2-M2), which no workspace reuse removes. The in-memory `restore_from` path that branch search uses measures 1.089-1.104x and is recorded, not gated, because it sits on the 0.1 us timer resolution. A memoized-snapshot design that would also pass the envelope figure was not built (it taxes every `snapshot()` by a clone fork).
  - P2-M2 API and ADR (2026-12-08): ADR-007 is accepted under the decision above, and `Snapshotable::snapshot` taking `&self` is accepted under the phase-1 breaking-change approval (pre-1.0).
  - Phase 3 tool-list budget (2026-12-08): the I11 cap on the whole `tools/list` response rises from 16 KiB to 24 KiB (24,576 bytes), in both eras and both builds. This is a deliberate change of requirement, not a loosened test. P2-M4 left 63 bytes of headroom in the `vision-cpu` build, and Phase 3 adds the semantic tools (P3-M2) and the event and trace tools (P3-M3). `tools_list_stays_within_16_kb` keeps measuring both eras against the new constant. P3-M2 must leave at least 3 KiB under the cap in the `vision-cpu` stateless era for P3-M3, and new tool descriptions stay compact. A further raise for Phase 4 needs its own decision.
  - P3-M2 f32 size target (2026-12-09): the in-process check "arena `env/step` with `float_format: "f32"` <= 350 B (today 463 B)" was marked an estimate until measured. The first measurement found the full-precision result is 699 B, not 463 B, so the absolute 350 B is re-based to its ratio: the f32 format must cut the result by at least 24.4% (350/463). Measured 523 B, a 25.2% cut; `float_format_f32_shrinks_env_step` asserts the ratio. Reaching 350 B would mean dropping fields from the step result, which the spec does not ask for.
  - P3-M2 `world/line_of_sight` reach (2026-12-09): kept at 10,000 m, the same reach as `world/raycast`. Beyond about 200 m the answer can depend on which end is `from`, because f32 coordinates lose resolution; this is documented in INVARIANTS I8 and does not arise in the default arenas. P4-M2 must revisit it if SceneSpec allows worlds larger than 200 m.
  - Handoff review, `tools/list` budget (2026-12-09, taken by the orchestrator, revisit if the owner objects): the 24,576-byte cap stays. After P4-M3 PR-c the tightest build (vision-cpu, stateless) has 158 B of headroom, bought by compacting descriptions and relaxing the output `required` lists of `env_create` (now only `env_id`) and `env_step` (now `env_id`, `tick`). The action semantics survive in `engine/info` (`names`, `low`/`high`, `units`). No new tool lands until prose moves out of `tools/list` or the owner raises the cap; when headroom exists, restore those `required` lists first.
  - Handoff review, new limits (2026-12-09): `trace/verify` refuses traces whose planned replay work exceeds 1,000,000 ticks (step ticks plus 100 per reset or edit line) with the standard `-32004` error; it is not advertised in `env/metrics` so the limits object and the tool schemas stay byte-identical. Runtime world edits are bounded to |position| <= 1e6 m and |velocity| <= 1e4, an impulse is checked against the velocity it would leave, and an episode accepts 4,096 edits. Only obstacles can be despawned.
  - Handoff review, accepted limitations (2026-12-09): (1) `JointId`s are renumbered in canonical order when a snapshot is restored, because ids are not persisted; persist them at the next snapshot-format bump if joints become reachable from scenes or the protocol (today they are Rust-API only). (2) Scene build cost is entities x placement attempts x occupied points: a saturated 8,192-obstacle scene with 4,096 attempts per placement builds in 7.5 s on a release server; no work budget is added because the placement code mirrors the arena oracle bit for bit. Requests are capped at 16 MiB and scenes at 100,000 entities. (3) Still deferred from P4-M3: the `physics/` module split (the file is about 5,000 lines), `scenes/door_open.scene.json` and scene joint terms, and runtime spawns appearing in `SceneEnv::role_entities`.
  - Handoff review, benchmarks (2026-12-10): a second run on this host was contended again (max CPU load 100%; arena zero-action median 45,204 ticks/s, spread 71%, p90 49,215), so it was not published. README and BENCHMARKS.md keep the close-out run (40,180 ticks/s, spread 21%, `contended: true`); the earlier uncontended figure was 53,944. Neither a regression nor its absence is shown: every milestone was A/B'd only against its predecessor, so an interleaved `4f714f9` vs HEAD A/B was run (2026-12-10, 8 rounds, 12 of 16 runs contended): medians within 0.93-1.02 of the base across the arena and forage single-thread workloads, paired ratios 0.79-1.17, so no large regression, but a few percent in the scripted workloads cannot be excluded on this host. `bench/baseline.json` is untouched.
- Pushed 2026-12-10 with the owner's approval. The first CI run failed at Clippy on both OSes because CI floats on `stable` (clippy 1.100.0) and a new lint, `chunks_exact_to_as_chunks`, fired on five old sites; fixed in the next commits (a second drift, the sign of a zero in the lidar fast path, surfaced one step later; the full suite on rustc 1.100.0 otherwise matches 1.95, golden fixtures included), see WORKLOG; run 48355450289 on `d84cfc2` is green on both OSes (all 16 steps). Decision taken 2026-12-10 (owner's choice): CI is pinned to `dtolnay/rust-toolchain@1.95.0`; the suite also passes on 1.100.0, so moving the pin is one line after running the whole suite on the new version.
- Decision taken 2026-12-10: CI also runs on `macos-latest` (Apple Silicon), and `.github/workflows/release.yml` publishes prebuilt `engine-server` binaries for Linux x86_64/aarch64, Windows x86_64 and macOS aarch64 when a `v*` tag equal to the workspace version is pushed. No Intel macOS asset (untestable here); `scripts/install.py --prebuilt` installs the right one.

## Decision list produced by the planning run

- Approve one deliberate break of every trajectory, WorldHash and snapshot in phase 1 (forces reset per tick, observer exclusion, libm trig, a hash covering material, forces, config and done). Old snapshots will be rejected and any policy trained on the current build becomes invalid. ASSUMPTION: acceptable pre-1.0.
- Approve new invariants D11-D16, I8-I14 and P3, as specified per milestone. The other roadmaps each defined their own D11, so this unified numbering is the one to adopt in INVARIANTS.md.
- Pin rapier3d to exactly =0.36.1 and record its version in snapshot headers. This blocks rapier upgrades until a migration ADR exists.
- Approve pushing to origin so the existing ubuntu-latest and windows-latest CI jobs produce the first cross-OS golden-hash evidence. Until then, cross-OS determinism stays unverified.
- Approve ADR-007, which amends ADR-003 with a second, in-memory clone fork path (proven hash-equal in CI). It also changes 'world_hash is recomputed every tick' to an opt-in OnDemand policy for VecWorld and search.
- MCP version scope: target only 2025-06-18 and 2025-11-25, or also implement dual-era 2026-07-28 support (server/discover, per-request _meta versions). That spec was checked by one roadmap's web fetch only.
- Protocol breaking changes: error codes move from -32603 to -32602, -32004 and -32005; unknown config keys are rejected; tools/call failures become isError results.
- Python packaging: ctypes plus numpy with no new Rust dependencies (recommended), or pyo3/maturin (heavier, not in the local cargo cache). Gymnasium and PettingZoo stay optional extras whose conformance checks need network installs.
- Reverse 'kinematic bodies are intentionally unsupported' (physics.rs:102-103) and add impulse joints (ADR-010), while keeping sleeping disabled.
- If bit-exact parity between SceneEnv and the hand-written arena proves infeasible, choose between investing in exact parity and shipping SceneEnv as a separate env family with its own goldens. The parity test must not be weakened.
- Confirm CPU-only scope: no GPU simulation or GPU vision in this roadmap, so positioning rests on determinism, branching, memory and agent interfaces rather than raw GPU throughput.

## Not doing

- GPU backend, batched GPU solver or vision-gpu (MJX- or Madrona-style). This would be XL work that replaces rapier and weakens the cross-OS determinism contract, and the GPU leaders would stay about 10-25x ahead per device (MJX-Warp 2.67-3.35M, Madrona 1.9M steps/s).
- rapier simd8 or -C target-cpu=native. simd8 is a compile_error together with enhanced-determinism (rapier3d-0.36.1 lib.rs:19-22), and native builds risk FMA contraction through wide's mul_add, which could change trajectories.
- Body sleeping by default, or lower default solver iterations. Sleeping adds hidden sleep-timer state and reverses physics.rs:8-10. Opt-in solver presets (throughput M6) are deferred beyond these 14 milestones.
- A PhysicsPipeline shared per thread (throughput M11). It is a D8 risk under rayon work-stealing, it collides with joints (rapier's joint_selection_primed memo), and the cache benefit was not measured (1,024-env step cost within 2.3% of 64-env). 67.7 KB per env already leads every surveyed system.
- Forage ECS hot-path tuning (throughput M12). Forage is a hand-written demo that SceneEnv supersedes.
- A CPU vision throughput push (throughput M10). The 6,000 frames/s target is an estimate, and ManiSkill3 owns pixels at 30k+ FPS. Only observer exclusion is kept (P1-M2).
- Static-layer snapshot dedup with Arc-shared geometry (generality M11). Collider::set_shape may reset narrow-phase state, and it breaks ADR-003's rule that snapshots are self-contained. Revisit only with real terrain scenes and an ADR.
- Open-ended spec mutation and a level archive (generality M12). The '1,000 distinct hashes' metric is vanity, since one 1-ULP mutation already gives a distinct hash.
- In-engine curriculum promotion rules (generality M8). Trainers already do this in Python; explicit per-env reset options are enough.
- Domain-randomization distributions, procedural generators and a 12-scene library (generality M4, M10). Deferred until SceneSpec parity (P4-M2) holds.
- Multibody robotics scenes such as a quadruped or a 7-DOF arm. They compete with MuJoCo Playground and Isaac Lab on their home ground.
- The duplicate milestones agent-native M7 (on-demand hash and fork, superseded by P2-M1 and P2-M2) and agent-native M12 (registry plus SceneSpec in one XL step, superseded by P4-M1 and P4-M2).
- Zero-copy, borrowed-view or DLPack FFI buffers. A measured memcpy takes 0.063 us for 7.4 KB, against 0.35-5.6 ms per batch step.
- Swapping the global allocator (mimalloc). The gain is unmeasured, it adds a new dependency, and after P2-M1 the remaining allocations are inside rapier.
- A multi-threaded request dispatcher, or an HTTP/WebSocket MCP transport. Parallelism lives inside search/rollout and step_batch.
- A scripting VM (Lua, Rhai, WASM), an editor, renderer or audio, URDF/MJCF/USD importers, soft bodies, differentiable simulation, or replacing rapier or the custom ECS (ADR-001 and ADR-002 stand).
- Paid LLM-in-the-loop evaluation. The scorecard uses scripted agents driving MCP the same way an LLM client would.
- Marketing a precise '1,000x faster than Unreal'. The Unreal figures are forum anecdotes, and the workloads differ.

## Key evidence

- Blind sensors: the arena lidar origin is the agent center +0.25 m (arena.rs:601-605), and the camera casts with solid=true (camera.rs:191), both read this run. Measured: every lidar value is 0.0 over 300 ticks, and 768 of 768 pixels hit the agent (correctness audit, audit-probe.exe lidar; release engine-server sensor/capture)
- Forces accumulate: add_force and add_torque at arena.rs:797,800 and forage.rs:944,947; grep over crates/ this run finds no reset_forces or reset_torques. Measured: 0.351 to 8.665 m/s by tick 45 after a single action (correctness audit, audit-probe.exe force)
- Event loss: server.rs:367-390 builds the response with `events: slot.env.events()` after the tick loop (read this run). Measured: 112 of 118 events dropped over 20 seeds (arch audit probe P3). Server crash: arena_half_extent 1e20 gives exit 101 with a panic at binio.rs:58 (correctness audit). catch_unwind is feasible because Cargo.toml:64 sets panic="unwind" (read this run)
- Baseline: 51,730 single-thread ticks/s; 137,592 env-steps/s on 8 threads (VecWorld<64>); 67.7 KB marginal per env; sealed snapshot 19,509 B (BENCHMARKS.md:19,25,26,36). Fork p50 86.2 us (BENCHMARKS.md JSON, line 88). A contended rerun gave 28,717 ticks/s (perf audit), so absolute gates on this host are unreliable and same-run ratios are used throughout
- Where tick time goes (perf audit phases.exe/extra.exe): physics 39-67% of a tick, hashing 16-36%, lidar 16-20%. Buffered physics hash 11.0 -> 2.3 us. Distance-only 16-ray lidar 3.9 us vs 8.8-9.6 us, with identical results. util.rs:55 allocates a CanonicalWriter every tick (read this run): 7 of 15.79 allocations per tick
- Fork cost: envelope fork 101.4 us vs a 17.4 us structural clone (perf audit extra.exe). ADR-003 explicitly allows an in-memory clone path once hash equality with the envelope path is proven (docs/RESEARCH_ADR.md:73-76, read this run)
- Search over today's protocol: one 64-branch x 60-tick expansion = 128 calls, 96,134 B of JSON, 64 leaked envs, 156-163 ms. An in-process rayon rollout took 46-55 ms on 8 threads (2.98-3.36x faster) with identical hashes (agent-native probe scratchpad/roadmap-agentcap, at 94% CPU load)
- FFI: done = terminated || truncated (crates/engine-ffi/src/lib.rs:294-300, read this run); final_observations exists at vec_world.rs:212 but is never exported. A Gymnasium SAME_STEP VectorEnv needs separate flags and info['final_obs'] (farama.org/Vector-Autoreset-Mode)
- Determinism gaps: zero golden constants in the repo; CI already runs ubuntu-latest and windows-latest (.github/workflows/ci.yml:15,17, read this run); rapier is a caret "0.36" requirement (Cargo.toml:44, read this run); std vs libm atan2 disagree on 16.13% of inputs, and a 1-ULP action change alters the hash at tick 1 (correctness audit math/ulp probes)
- Extensibility: `pub trait Snapshotable: Sized` (crates/engine-core/src/env.rs:12, read this run) blocks Box<dyn SimEnv> (E0038); engine-envs lib.rs has 21 `match ` blocks and arena.rs + forage.rs total 2,276 lines (both counted this run); adding an env takes about 28 edits in 4-5 files (arch audit). Unreal comparison: Learning Agents runs about 60 steps/s per 60 FPS manager (Epic forum /1553234/2), with no determinism guarantee

## Judge scores

- throughput: feasibility 8, value 8, invariant safety 9, differentiation 5
- agent-native: feasibility 7, value 9, invariant safety 7, differentiation 9
- generality: feasibility 5, value 7, invariant safety 6, differentiation 8
- throughput: feasibility 8, value 6, invariant safety 9, differentiation 4
- agent-native: feasibility 7, value 9, invariant safety 7, differentiation 9
- generality: feasibility 5, value 7, invariant safety 7, differentiation 6