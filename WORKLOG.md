# Worklog

Append-only. Newest entry at the bottom.

## [2026-12-06 23:59] Session start: environment fingerprint

- **Files changed:** `.gitignore`, `TASK_BOARD.md`, `WORKLOG.md`, `INVARIANTS.md`
- **Commands run & exact results:**
  - `rustc --version` -> `rustc 1.95.0 (59807616e 2026-04-14)`
  - `cargo --version` -> `cargo 1.95.0 (f2d3ce0bd 2026-03-21)`
  - `uname -a` -> `MINGW64_NT-10.0-26300 DESKTOP-PK7H1PN ... x86_64 Msys`
  - `nproc` -> `8`
  - `python --version` -> `Python 3.14.6` (`python3` is not on PATH)
  - `git init` -> initialized empty repository
- **Key metrics / decisions:** Windows 10 (MINGW64) host, 8 logical cores, `python` (not `python3`) is the interpreter name for scripts.
- **Commit:** `b95f0a6`

## [2026-12-06 23:59] Phase 0: ECS, physics and snapshot spikes

- **Files changed:** `spikes/hecs-probe`, `spikes/bevy-probe`, `spikes/custom-probe.rs`, `docs/RESEARCH_ADR.md`, `Cargo.toml`
- **Commands run & exact results:**
  - `cargo tree | wc -l` for `hecs` -> 6 dependency-tree lines; clean release build ~0.9 s; 10k-entity iteration 1.14 ns/entity; binary 198,144 B.
  - `bevy_ecs` (`default-features = false`) -> 92 dependency-tree lines; 46.2 s clean release build; 2.087 ns/entity; 380,416 B.
  - custom `BTreeMap` probe -> 44.3 ns/entity; 719 ms rustc build; 163,328 B.
  - Rapier locked at `rapier3d 0.36.1` / `parry3d 0.31.1` with `enhanced-determinism` and `serde-serialize`.
- **Key metrics / decisions:** ADR-001 selects the custom ECS for canonical ordering and exact snapshots, accepting 44 ns/entity; ADR-002 locks Rapier; ADR-003 chooses sealed bincode envelopes; ADR-004/005 document interop and the memory budget.
- **Commit:** `b95f0a6`

## [2026-12-06 23:59] Phase 1: engine-core

- **Files changed:** `crates/engine-core/src/{entity,clock,rng,hash,binio,ecs,spec,env,error,lib}.rs`
- **Commands run & exact results:** `cargo test -p engine-core -p engine-snapshot` -> all core tests pass, including `hash_rejects_nan`, `hash_normalizes_negative_zero`, `sim_clock_is_fixed_step`, `encode_decode_roundtrip_is_hash_identical` and transactional decode failures.
- **Key metrics / decisions:** `EntityId` is monotonic and never zero; every component is stored in a `BTreeMap<EntityId, T>`; `CanonicalWriter` normalises `-0.0` and rejects NaN/infinity; RNG state is part of snapshots.
- **Commit:** `d901442`

## [2026-12-06 23:59] Phase 2: engine-physics

- **Files changed:** `crates/engine-physics/src/physics.rs`
- **Commands run & exact results:** `cargo test -p engine-physics` -> 10 passed, including `twin_worlds_are_bit_identical_for_1000_ticks`, `snapshot_rollback_replays_bit_exactly`, `lidar_writes_one_distance_per_ray` and sorted contact events.
- **Key metrics / decisions:** entity/handle sync is bidirectional; `user_data` packs `entity_raw | (semantic << 64)`; sleeping is disabled; raycasts use the Rapier query pipeline after the first step and direct parry shape casts before it. `detect_collisions` was rejected as a pre-step sync because it leaves Rapier's island manager in a debug-asserting state (reproduced at arena tick 18 on seed 9000).
- **Commit:** `d41d7aa`

## [2026-12-06 23:59] Phase 3: engine-snapshot

- **Files changed:** `crates/engine-snapshot/src/{envelope,store,lib}.rs`
- **Commands run & exact results:** `cargo test -p engine-snapshot` -> all envelope/store tests pass; sealed arena snapshot measured 19,509 bytes in release.
- **Key metrics / decisions:** magic `AIENGSNP`, version 1, blake3 payload checksum, bounded FIFO store with explicit eviction; corrupt, truncated and wrong-version payloads are rejected.
- **Commit:** `18ceda7`

## [2026-12-06 23:59] Phase 4: engine-envs

- **Files changed:** `crates/engine-envs/src/{arena,forage,util,describe,lib}.rs`, `crates/engine-envs/tests/{determinism,hygiene}.rs`
- **Commands run & exact results:** `cargo test -p engine-envs` -> 14 unit tests + 4 determinism + 3 hygiene tests pass; `twin_world_1000_ticks_hash_identity`, `multi_agent_twin_world_is_identical`, `rollback_replay_identity`, `eight_way_fork_isolation` all green.
- **Key metrics / decisions:** arena uses a 16-ray lidar, capsule agent and 8 static/4 dynamic obstacles; forage supports 2–8 agents, 8 resources and a drop-off zone. `EntityDesc` and `camera_pose` were added for protocol/sensor access.
- **Commit:** `e794cbf`

## [2026-12-06 23:59] Phase 5: engine-vec

- **Files changed:** `crates/engine-vec/src/vec_world.rs`, `crates/engine-vec/tests/parity.rs`
- **Commands run & exact results:** `cargo test -p engine-vec` -> 4 unit + 2 parity tests pass, including `one_thread_matches_multi_thread` at 1 vs 4 threads.
- **Key metrics / decisions:** nine nested Rayon zips over flat buffers; child seed = first 8 bytes of `BLAKE3(master_seed ‖ env_index ‖ episode_count)`; auto-reset preserves final observations. The thread-parity panic was traced to the pre-step `detect_collisions` call and fixed in physics rather than masking the test.
- **Commit:** `b657100`

## [2026-12-06 23:59] Phase 6: engine-protocol and engine-ffi

- **Files changed:** `crates/engine-protocol/src/{server,lib,main}.rs`, `crates/engine-protocol/tests/stdio.rs`, `crates/engine-ffi/src/lib.rs`, `crates/engine-ffi/include/ai_engine.h`, `scripts/test_ffi.py`
- **Commands run & exact results:**
  - `cargo test -p engine-protocol` -> 7 unit + 1 stdio subprocess test pass; `--features vision-cpu` also passes.
  - `cargo test -p engine-ffi` -> 5 pass.
  - `python scripts/test_ffi.py` -> `ffi smoke test passed`, obs_dim 29 / action_dim 3, distinct hashes.
- **Key metrics / decisions:** all spec methods plus MCP `initialize`/`tools/list`/`tools/call`/`ping`; `env/metrics` reports real `memory_stats` RSS; FFI validates pointers/lengths, catches panics and keeps a thread-local error string.
- **Commit:** `3172b03`, `0b8a059`

## [2026-12-06 23:59] Phase 7: engine-vision

- **Files changed:** `crates/engine-vision/src/{camera,lib}.rs`
- **Commands run & exact results:** `cargo test -p engine-vision --features vision-cpu` -> 4 pass, including byte-exact repeat captures and center-ray depth; default build compiles with no camera module.
- **Key metrics / decisions:** 64x64 pinhole rays with depth (`f32`), world normals (`[f32;3]`) and semantic ids (`u16`); `vision-gpu` is intentionally not implemented (optional per spec).
- **Commit:** `a6eef2d`

## [2026-12-06 23:59] Phase 8: bench, audits and docs

- **Files changed:** `crates/engine-bench/src/main.rs`, `scripts/check_headless_deps.py`, `tests/hygiene.rs`, `README.md`, `docs/*`, `BENCHMARKS.md`
- **Commands run & exact results:**
  - `cargo run --release -p engine-bench` -> all three checks pass; 5.13 MB (100 bodies), 9.67 MB (1,000 bodies), 13.66/22.27 MB at 128/256 envs, 68.8 KB marginal/env; 52,031 single-thread ticks/s, 118,083 env-steps/s on 8 threads; snapshot create/restore/fork p50 43.8/63.7/90.3 µs; 10,000-tick RSS delta 0 bytes.
  - `cargo run --release -p engine-bench --features vision-cpu` -> 2,457.4 µs per 64x64 depth+normal+semantic frame.
  - `python scripts/check_headless_deps.py` -> 83 unique crates, no banned GUI/windowing/audio/render crates.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0; with `--features vision-cpu` -> exit 0.
  - `cargo test --workspace` -> exit 0; `--features vision-cpu` -> exit 0.
- **Key metrics / decisions:** benchmark runs every RSS scenario in a fresh child process; `BENCHMARKS.md` and the marked README section are generated from real numbers. `vision-gpu` remains unimplemented and therefore its optional check is skipped.
- **Commit:** `62253a4`

## [2026-12-06 23:59] Final verification suite

- **Files changed:** persistent state files only; no engine code changed after `62253a4`.
- **Commands run & exact results:** the twelve §8 gates are executed in order on this committed tree and recorded in the final response; `cargo fmt --all -- --check`, clippy (default + vision-cpu), tests (default + vision-cpu), dependency audit, determinism tests, JSON-RPC subprocess test, FFI + Python ctypes, and the release benchmark all pass. `vision-gpu` is not implemented, so gate 6 is skipped as allowed.
- **Key metrics / decisions:** measured 100-body RSS 5.13 MB, 1,000-body 9.67 MB, 68.8 KB marginal per vectorized env, 0-byte RSS delta over 10,000 ticks, snapshot create p50 43.8 µs.
- **Commit:** this commit

## [2026-12-07 10:41] Post-completion review fixes

- **Files changed:** `crates/engine-physics/src/physics.rs`, `crates/engine-vec/src/vec_world.rs`, `crates/engine-protocol/src/server.rs`, `crates/engine-envs/src/{arena,forage}.rs`, `crates/engine-envs/tests/determinism.rs`, `crates/engine-core/src/{ecs,binio,hash}.rs`, `crates/engine-vision/src/camera.rs`, `INVARIANTS.md`, `docs/ARCHITECTURE.md`, four crate manifests, `Cargo.lock`, `BENCHMARKS.md`, `README.md`, `.github/workflows/ci.yml`, `LICENSE-MIT`, `LICENSE-APACHE`.
- **Commands run & exact results:**
  - `cargo fmt --all -- --check` -> exit 0.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0; with `--features vision-cpu` -> exit 0.
  - `cargo test --workspace` -> exit 0; with `--features vision-cpu` -> exit 0.
  - `python scripts/check_headless_deps.py` -> 83 unique crates, no banned GUI/windowing/audio/render crates.
  - `cargo test -p engine-protocol --test stdio` -> 1 passed.
  - `cargo build -p engine-ffi` + `python scripts/test_ffi.py` -> `ffi smoke test passed`.
  - `cargo test -p engine-envs --test determinism` -> 4 passed; `cargo test -p engine-vec --test parity` -> 2 passed.
  - `cargo run --release -p engine-bench` -> all checks pass; 5.17 MB (100 bodies), 9.55 MB (1,000 bodies), 13.69/22.15 MB at 128/256 envs, 67.7 KB marginal/env; 51,730 ticks/s single-thread, 137,592 env-steps/s on 8 threads; snapshot p50 42.6/63.3/86.2 µs.
- **Key metrics / decisions:** disabled bodies are excluded from raycast and overlap queries; `VecWorld` returns `VecError::ObservationLen` instead of panicking; `env/step` stops at the terminal tick and reports `ticks_executed`; the snapshot registry is pruned to the 64-slot per-env store; the arena twin/soak tests now execute a full 1,000 steps by raising the episode cap and resetting on termination; `decode_from_slice` commits only after `ensure_end`; `write_bytes` fails fast above `u32::MAX`; unused dependencies removed; CI runs on Ubuntu and Windows.
- **Commit:** `739c8bb`, `0362ca7`, `c7c38ea`, `5662612`

## [2026-12-07 10:49] CI follow-up

- **Files changed:** `Cargo.toml`, `crates/engine-core/src/hash.rs`.
- **Commands run & exact results:** GitHub Actions run `47731165004` -> success on `ubuntu-latest` and `windows-latest` (the first two runs failed on newer Cargo/Clippy lints that the local 1.95 toolchain does not emit).
- **Key metrics / decisions:** the newest Cargo flags unused workspace dependencies and missing `[lints]` inheritance; the newest Clippy flags `chunks_exact` with a constant chunk size. Removed the unused workspace deps, inherited workspace lints in the root manifest, and switched hex decoding to `as_chunks::<2>()`.
- **Commit:** `7fb03a8`, `6f48ff0`

## [2026-12-08 03:34] P1-M1: bench harness v2

- **Implementation worker:** gpt-6.1-sol via codex exec
- **Files changed:** `crates/engine-bench/src/main.rs`, `crates/engine-bench/src/workloads.rs`, `scripts/bench_gate.py`, `bench/baseline.json`, generated `BENCHMARKS.md` and README benchmark section, `docs/ARCHITECTURE.md`, `WORKLOG.md`, P1-M1 line only in `TASK_BOARD.md`.
- **Toolchain:** Python 3.12.4 (`python`); rustc 1.95.0 (59807616e 2026-04-14); Windows x86_64, 8 logical CPUs. Cargo commands inherited `CARGO_NET_OFFLINE=true`; no dependency changes.
- **Commands run & exact results:**
  - `cargo fmt --all -- --check` -> exit 0; formatting check passed (0.359 s).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0; Clippy default passed with -D warnings (0.938 s).
  - `cargo clippy --workspace --all-targets --features vision-cpu -- -D warnings` -> exit 0; Clippy vision-cpu passed with -D warnings (0.843 s).
  - `cargo test --workspace` -> exit 0; 106 passed, 0 failed, 0 ignored (includes all six engine-bench tests) (16.0 s).
  - `cargo test --workspace --features vision-cpu` -> exit 0; 110 passed, 0 failed, 0 ignored (15.204 s).
  - `python scripts/check_headless_deps.py` -> exit 0; default headless dependency graph: 83 unique crates; no banned GUI/windowing/audio/render crates (0.343 s).
  - `cargo build -p engine-ffi` -> exit 0; engine-ffi build finished successfully (0.407 s).
  - `python scripts/test_ffi.py` -> exit 0; obs_dim=29 action_dim=3; ffi smoke test passed (0.125 s).
  - `cargo run --release -p engine-bench --features vision-cpu -- --json bench/baseline.json --reps 7` -> exit 0; total wall time 188.796 s; contended=false; max CPU load 16.774566179% via Get-Counter; all three memory checks pass in every rep.
    - Generated `bench/baseline.json`, `BENCHMARKS.md`, and the README marked section from this real run. Contended=false, so the conditional baseline rerun was not needed. Total wall time includes the 32.81 s release build.
  - `cargo run --release -p engine-bench -- --no-write --json target/bench/p1.json --reps 7` -> exit 0; total wall time 184.282 s; contended=false; max CPU load 12.767435161% via Get-Counter; all three memory checks pass in every rep.
    - `git status --short` before and after -> exit 0 each, byte-identical output; BENCHMARKS.md/README.md SHA-256 before and after identical. JSON: 24 distinct vec_grid cells, each p10/median/p90; boolean contended; 43 metrics with seven samples; vision skip reason recorded.
    - `BENCHMARKS.md` SHA-256: `77a8ff011c825d36600e8958eaa9210eca2761d826f35f6fabda5879287dbb4c` (before = after).
    - `README.md` SHA-256: `f2b36a0066d212613109a920ca7dc0be5465c1c7b39dade4ca3156d9cf8f8029` (before = after).
  - `cargo run --release -p engine-bench -- --no-write --json target/bench/p1b.json --reps 7` -> exit 0; total wall time 152.704 s; contended=false; max CPU load 3.906767503% via Get-Counter; all three memory checks pass in every rep.
  - `python scripts/bench_gate.py --compare target/bench/p1.json target/bench/p1b.json --metric st.arena.zero.ticks_per_sec --max-delta 0.07` -> exit 0; output: `st.arena.zero.ticks_per_sec: median_A=53560.6208033 (target/bench/p1.json) median_B=54076.6590719 (target/bench/p1b.json) delta=+0.00963465809131; |delta| <= 0.07 | PASS`.
  - Started eight `python -c "while True: pass"` background processes; `cargo run --release -p engine-bench -- --no-write --json target/bench/burn.json --reps 3 --suite throughput` -> exit 0; 139.203 s; contended=true, max CPU load 100.000000000% via Get-Counter; no memory checks for the throughput-only suite.
    - Terminated and waited for all burner processes. Auxiliary `tasklist /FO CSV /NH` -> exit 1, `ERROR: Access denied`; the acceptance driver consequently exited 1 at confirmation. Resolved without rerunning benchmarks: PowerShell `Get-Process -Id` for all eight recorded PIDs -> exit 0, `Confirmed: all 8 recorded burner PIDs are gone`. PIDs: 16064, 40440, 36492, 35276, 27216, 25496, 18796, 33176. Continued the remaining checks in order; completion driver exited 0.
  - `python scripts/bench_gate.py --compare target/bench/p1.json target/bench/burn.json --metric st.arena.zero.ticks_per_sec --max-delta 0.07` -> exit 2; output: `st.arena.zero.ticks_per_sec: median_A=53560.6208033 (target/bench/p1.json) median_B=32197.8579838 (target/bench/burn.json) delta=-0.398852039037; |delta| <= 0.07 | INCONCLUSIVE: contended target/bench/burn.json`.
  - `python scripts/bench_gate.py --run target/bench/burn.json --require "st.arena.zero.ticks_per_sec>=46000"` -> exit 2; output: `st.arena.zero.ticks_per_sec: median=32197.8579838 (target/bench/burn.json) >= 46000 | INCONCLUSIVE: contended target/bench/burn.json`.
  - `python scripts/bench_gate.py --unknown` -> exit 1; output: `error: unrecognized arguments: --unknown`.
  - `python scripts/bench_gate.py --compare target\bench\self-a.json target\bench\self-b.json --metric st.arena.zero.ticks_per_sec --max-delta 0.07` -> exit 0; output: `st.arena.zero.ticks_per_sec: median_A=100 (target\bench\self-a.json) median_B=104 (target\bench\self-b.json) delta=+0.04; |delta| <= 0.07 | PASS`.
  - `python scripts/bench_gate.py --compare target\bench\self-a.json target\bench\self-regression.json --metric st.arena.zero.ticks_per_sec --max-delta 0.07` -> exit 1; output: `st.arena.zero.ticks_per_sec: median_A=100 (target\bench\self-a.json) median_B=80 (target\bench\self-regression.json) delta=-0.2; |delta| <= 0.07 | FAIL`.
  - `python scripts/bench_gate.py --compare target\bench\self-a.json target\bench\self-spread.json --metric st.arena.zero.ticks_per_sec --max-delta 0.07` -> exit 2; output: `st.arena.zero.ticks_per_sec: median_A=100 (target\bench\self-a.json) median_B=100 (target\bench\self-spread.json) delta=+0; |delta| <= 0.07 | INCONCLUSIVE: spread target\bench\self-spread.json:st.arena.zero.ticks_per_sec spread=0.2 (max=0.15)`.
  - `python scripts/bench_gate.py --run target\bench\self-a.json --ratio "fast/slow>=1.9"` -> exit 0; output: `fast/slow: medians=100/50 (target\bench\self-a.json) ratio=2 >= 1.9 | PASS`.
  - `python scripts/bench_gate.py --run target\bench\self-b.json --baseline target\bench\self-a.json --metric fast --min-ratio 1.0` -> exit 0; output: `fast: median_run=104 (target\bench\self-b.json) median_baseline=100 (target\bench\self-a.json) ratio=1.04 >= 1 | PASS`.
  - `python target/bench/gate_worker_checks.py` -> exit 0, `22 gate worker checks passed` (including unknown metrics, malformed expressions, zero denominators, null spread, mixed modes, missing files and NaN validation precedence). Fixtures and command logs remain ignored under `target/bench/`.
  - Final JSON audit -> exit 0: baseline 44 metrics, p1/p1b 43 each, burn 30; every sample count equals reps, every load count equals reps+1, and all four reports have exactly 24 grid cells. Baseline JSON equals the JSON embedded in BENCHMARKS.md; metric order is canonical.
  - Final strict burner recheck (`Get-Process -ErrorAction Stop`, accepting only `NoProcessFoundForGivenId`) -> exit 0: all eight burner PIDs are gone, with the current PowerShell process query succeeding. Final `git diff --check` and nine-file scope audit -> exit 0; generated report hashes still equal the pre-no-write hashes.
  - Initial auxiliary README comparison against the raw Git blob -> exit 1, `AssertionError` because Git stores LF while core.autocrlf=true materializes CRLF. Correct checkout-filtered comparison (`git cat-file --filters HEAD:README.md`) -> exit 0: bytes outside the benchmark markers are identical. Dependency manifests/lockfile, INVARIANTS.md and the CI workflow are unchanged.
- **Key metrics / decisions:** all times below are per-rep aggregates from the real reports; baseline is report-only, never a CI threshold. Throughput values are ticks/s; grid values are env-steps/s; micro/vision/snapshot values are microseconds.

| Run | st.arena.zero | st.arena.scripted | st.forage.zero | st.forage.scripted | vec.arena.zero.e64.t8 | micro.hash.arena_us | micro.lidar16.arena_us | vision.arena.frame_us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline-1 | 53944.027677 | 37811.043093 | 41376.285596 | 21712.006160 | 189646.311481 | 7.091800 | 3.833700 | 786.710000 |
| p1 | 53560.620803 | 37465.063828 | 41143.007609 | 21626.734104 | 190484.384210 | 7.047550 | 3.865150 | skipped |
| p1b | 54076.659072 | 37624.442845 | 40892.548015 | 21724.773193 | 189849.032707 | 7.062650 | 3.853600 | skipped |
| burn | 32197.857984 | 23347.539014 | 24369.064610 | 13738.251505 | 18435.491336 | 14.903450 | 8.519950 | not run |

| Run | Wall seconds | Contended | Max CPU % | 100-body RSS MB | Marginal KB/env | Stability delta bytes | Snapshot create / restore / fork us |
|---|---:|---|---:|---:|---:|---:|---|
| baseline-1 | 188.796 | false | 16.774566179 | 5.312500 | 66.906250 | 4096.000000 | 39.600000 / 61.350000 / 83.450000 |
| p1 | 184.282 | false | 12.767435161 | 5.308594 | 66.656250 | 4096.000000 | 38.900000 / 62.300000 / 84.200000 |
| p1b | 152.704 | false | 3.906767503 | 5.308594 | 68.187500 | 4096.000000 | 39.700000 / 63.500000 / 86.200000 |
| burn | 139.203 | true | 100.000000000 | not run | not run | not run | not run |

- Report-only step 7: p1 `st.arena.zero.ticks_per_sec` median 53560.62080330219 vs 46,000 = 1.1643613218109172 (16.4361% above); no performance assertion added.
- Linux load-sampling decision: report /proc/loadavg 1-minute load and its logical-CPU percentage, but determine contention from a 1-second /proc/stat busy delta excluding idle and iowait. The benchmark's own completed work remains in the load average and would produce false contention. Windows samples use the last of two Get-Counter samples at a 1-second interval, falling back to CIM on failure; all measured runs used Get-Counter.
- Linux: unverified locally (no WSL/Docker); pending CI. Both binaries exist, but WSL enumeration returned -1 / `Wsl/EnumerateDistros/Service/E_ACCESSDENIED`; Docker returned 1 (config access denied and no docker_engine named pipe). No usable Linux environment was available inside this sandbox.
- ASSUMPTION: fixed seeds are reused across reps (single-thread/micro 7, grid 8; existing memory seeds preserved).
- ASSUMPTION: snapshot setup keeps today's seed 42, actions `[0.1, 0.0, 0.05]`, and timing boundaries.
- ASSUMPTION: MB = bytes / 1,048,576; KB = bytes / 1,024, preserving historical labels.
- ASSUMPTION: suite order is throughput, snapshot, memory, vision within each rep; script table phase starts at row 0 separately for warmup and measurement. Lidar uses public agent position plus `[0, 0.25, 0]` and camera yaw.
- **Dispatcher re-verification (Claude, same tree, after the worker finished):** all eight CI gate commands -> exit 0 (106 tests default, 110 with vision-cpu); `--no-write --json target/bench/v1.json --reps 7` -> exit 0, `git status --short`, SHA-256 of every changed file and `git diff` hash identical before/after; v1.json has 24 grid cells with p10/median/p90 and boolean `contended` (false, max load 1.9%); back-to-back v2.json (max load 3.3%) -> `bench_gate --compare ... --max-delta 0.07` exit 0 (53,628 -> 53,516 ticks/s, -0.21%); with 8 self-terminating Python burners, `--reps 1 --suite throughput` -> contended=true (max load 100%), `--compare` exit 2 and `--require "st.arena.zero.ticks_per_sec>=46000"` exit 2 (median 25,545). Flagged: 8 of 24 grid cells in `bench/baseline.json` (1-3 in each idle rerun) exceed the 15% spread, so gates on those cells would return inconclusive until their measurement windows are lengthened.
- **Commit:** not committed (orchestrator commits)
- **Review fix (gate baseline direction):**
  - **Defect:** baseline gating hard-coded `run/baseline >= min_ratio`, allowing lower-is-better latency regressions and failing to enforce required speedups; it also rejected the ROADMAP positional-report/`Vx` CLI.
  - **CLI:** positional `RUN.json` aliases `--run`; `--require "M>=Vx"`/`"M<=Vx"` compares the run/baseline median ratio with finite positive V and cross-checks either report's `better` field (`higher`: `>=`, `lower`: `<=`). Absolute requirements remain run-median checks. `--baseline` requires a `Vx` requirement and vice versa; `--metric` is compare-only. `--min-ratio` was removed, so the earlier recorded `--metric fast --min-ratio 1.0` command no longer exists. Compare, intra-run ratio, spread and exit precedence are preserved.
  - **Files changed:** `scripts/bench_gate.py`, new `scripts/test_bench_gate.py`, only the gate paragraph in `docs/ARCHITECTURE.md`, only the P1-M1 Verify text in `TASK_BOARD.md`, and this appended `WORKLOG.md` sub-entry.
  - **Commands run & exact results (this review-fix run):**
    - `python scripts/test_bench_gate.py` -> exit 0: `Ran 23 tests in 11.368s`, `OK`; exit 0: `Ran 23 tests in 10.069s`, `OK`. The root rerun additionally verified that no scripts or existing cache files were written; fixtures use `TemporaryDirectory` and gate subprocesses disable bytecode writes.
    - `python scripts/bench_gate.py target/bench/p1.json --baseline bench/baseline.json --require 'st.arena.scripted.ticks_per_sec>=0.90x'` -> exit 0; output: `st.arena.scripted.ticks_per_sec: median_run=37746.8644938 (target/bench/p1.json) median_baseline=37811.0430932 (bench/baseline.json) ratio=0.998302649327 >= 0.9x | PASS`.
    - `python scripts/bench_gate.py target/bench/p1.json --baseline bench/baseline.json --require 'micro.hash.arena_us<=0.35x' --require 'micro.lidar16.arena_us<=0.55x' --require 'st.arena.zero.ticks_per_sec>=1.35x'` -> exit 1; output: `micro.hash.arena_us: median_run=7.0535 (target/bench/p1.json) median_baseline=7.0918 (bench/baseline.json) ratio=0.994599396486 <= 0.35x | micro.lidar16.arena_us: median_run=3.8404 (target/bench/p1.json) median_baseline=3.8337 (bench/baseline.json) ratio=1.00174765892 <= 0.55x | st.arena.zero.ticks_per_sec: median_run=53604.4527432 (target/bench/p1.json) median_baseline=53944.0276769 (bench/baseline.json) ratio=0.993705050433 >= 1.35x | FAIL`.
    - `cargo fmt --all -- --check` -> exit 0; no output (formatting check passed).
    - `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0; output: `Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.44s`.
    - `cargo clippy --workspace --all-targets --features vision-cpu -- -D warnings` -> exit 0; output: `Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.35s`.
    - `cargo test --workspace` -> exit 0; 106 passed, 0 failed, 0 ignored; each test target reported `test result: ok` (including six engine-bench tests).
    - `cargo test --workspace --features vision-cpu` -> exit 0; 110 passed, 0 failed, 0 ignored; each test target reported `test result: ok` (including six engine-bench tests).
    - `python scripts/check_headless_deps.py` -> exit 0; output: `default headless dependency graph: 83 unique crates | no banned GUI/windowing/audio/render crates`.
    - `cargo build -p engine-ffi` -> exit 0; output: `Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.34s`.
    - `python scripts/test_ffi.py` -> exit 0; output: `library: C:\Side projects\gamestudio\unreal engine\target\debug\engine_ffi.dll | version: 0.1.0 | obs_dim=29 action_dim=3 | first hashes: ['0x4381fc7c153cdd19', '0xb31aa5a0d912657e'] | ffi smoke test passed`.
    - `git diff --check -- docs/ARCHITECTURE.md TASK_BOARD.md` -> exit 0; no whitespace errors. `git diff -- docs/ARCHITECTURE.md TASK_BOARD.md` -> exit 0; scoped documentation changes reviewed alongside pre-existing milestone edits.
    - `git diff --check` -> exit 0; no whitespace errors (existing LF/CRLF conversion warnings). `git status --short` -> exit 0; exactly the six previously modified tracked files and expected untracked paths, including new `scripts/test_bench_gate.py` (existing global-ignore permission warnings).
    - Auxiliary `python -` scope/hash/syntax audit -> exit 1, `AssertionError: Unexpected scripts/__pycache__`: the audit incorrectly assumed an empty cache. The ignored `bench_gate.cpython-312.pyc` predates this run; it was left untouched.
    - Auxiliary `Get-Item scripts/__pycache__,scripts/__pycache__/*,target/bench/direction_fix_before.json,scripts/test_bench_gate.py | Select-Object FullName,CreationTimeUtc,LastWriteTimeUtc; Get-Content .gitignore; git check-ignore -v scripts/__pycache__/*; Get-Date -AsUTC` -> exit 1: metadata and `.gitignore:7:__pycache__/` confirmed the pre-existing ignored cache, then installed Windows PowerShell rejected `Get-Date -AsUTC` (unsupported parameter). Python timestamps were used for the corrected audit.
    - Corrected `python -` scope/hash/Python-3.8-syntax/cache-write audit -> exit 0; `PASS: allowed status only; protected hashes unchanged; Python 3.8 syntax parses; self-tests made no scripts/cache writes.` Protected baseline, generated docs, Rust sources, Cargo files, ROADMAP and INVARIANTS hashes matched the pre-fix snapshot. Python 3.8 runtime execution remains unverified; CLI tests ran on Python 3.12.
  - **Results:** the P1-M2-shaped real-report probe passed; the P2-M1-shaped probe failed as required (ratios near 1 do not meet speedup targets). All listed CI gates exited 0. No benchmarks rerun; no dependencies or CI steps added. Full captured check output is ignored under `target/bench/direction_fix_checks.json`.
  - **Report provenance:** `target/bench/p1.json` was regenerated at 03:49 local time by a verification run before this review fix (not by it), so its medians (st.arena.zero 53,604.45; st.arena.scripted 37,746.86) differ from the p1 row in the table above; no benchmark was rerun here.
  - **Dispatcher re-verification (Claude, same tree, after the worker finished):** `python scripts/test_bench_gate.py` -> exit 0 (23 tests OK); independent probes -> 2x latency regression (100 -> 200 us) with `lat_us<=1.05x` exit 1 FAIL, identical reports with `micro.hash.arena_us<=0.35x` exit 1 FAIL, `>=0.95x` on a lower-is-better metric exit 1 error, `--min-ratio` exit 1 unrecognized; real reports: P1-M2 shape (`>=0.90x`) exit 0, P1-M4 shape (`>=0.95x`) exit 0, P2-M1 shape exit 1 FAIL; all eight CI gate commands -> exit 0 (106 tests default, 110 with vision-cpu, 0 failed, 0 ignored). Python 3.8 runtime unverified (ran on 3.12). The self-tests are not wired into CI.
  - **Commit:** not committed (orchestrator commits)
