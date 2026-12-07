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

## [2026-12-08 04:48] P1-M2: truthful sensors, actions and state identity

- **Implementation worker:** gpt-6.1-sol via codex exec
- **Status (worker, superseded by the dispatcher re-verification below):** implementation of the prescribed physics/env changes is verified; the definition of done is not met. R8b specifies a default 768-pixel camera, but the installed project defaults to 64x64 = 4,096 pixels. Under R9, the new assertion is preserved and the default dimension change is stopped pending the owner's answer to the single clarification. No existing test was weakened.
- **Files changed:** `crates/engine-physics/src/physics.rs`; `crates/engine-envs/src/{arena,forage,util,lib}.rs`; `crates/engine-vision/src/camera.rs`; `crates/engine-protocol/src/server.rs`; `crates/engine-bench/src/workloads.rs` (required call sites only); append-only `INVARIANTS.md`, `docs/ARCHITECTURE.md`, `WORKLOG.md`. No other existing call-site files needed changes.
- **Implementation:** observer exclusion covers direct/BVH raycasts, lidar and overlaps, plus camera/protocol/bench callers. Dynamic body forces and torques reset after each fixed tick in entity order. Physics v2 serializes query readiness; env payload v2 rejects legacy payloads. Versioned physics hashing covers the R4 body/material/integration fields, plus collider poses, filters, contact skin and effective mass/inertia values; the same float iterators validate restored state and return `PhysicsError::NonFiniteSnapshot`. Config digests are cached when applied; config and done are hashed. Both envs load into fresh state, verify the hash and observation, then swap on successful restore.
- **Commands run & exact results (final code):**
  - `cargo fmt --all -- --check` -> exit 0; no test count (non-test command).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0; no test count (non-test command).
  - `cargo clippy --workspace --all-targets --features vision-cpu -- -D warnings` -> exit 0; no test count (non-test command).
  - `cargo test --workspace` -> exit 0; 117 passed, 0 failed, 0 ignored.
  - `cargo test --workspace --features vision-cpu` -> exit 101; 96 passed, 1 failed, 0 ignored; Cargo stopped at engine-protocol before later targets; the supplemental --no-fail-fast run below exercised every target; only failure: `sensor_capture_excludes_observer`, `assertion left == right failed: left: 4096, right: 768`.
  - `python scripts/check_headless_deps.py` -> exit 0; 83 unique crates; no banned GUI/windowing/audio/render crates.
  - `cargo build -p engine-ffi` -> exit 0; no test count (non-test command).
  - `python scripts/test_ffi.py` -> exit 0; `ffi smoke test passed`; obs_dim=29, action_dim=3; first hashes `0x535ba4f3a14ccd97`, `0xf79c4735e934723b`.
  - `cargo test -p engine-envs lidar_sees_walls_not_self -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test -p engine-protocol --features vision-cpu sensor_capture_excludes_observer -- --nocapture` -> exit 101; 0 passed, 1 failed, 0 ignored; only failure: `sensor_capture_excludes_observer`, `assertion left == right failed: left: 4096, right: 768`.
  - `cargo test -p engine-envs single_tick_action_decays -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test -p engine-envs tick0_fork_observation_identical -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test -p engine-physics hash_covers_material_and_forces -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test -p engine-physics equal_hash_implies_equal_next_hash -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test -p engine-envs config_and_done_are_hashed -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test -p engine-envs failed_restore_leaves_state_untouched -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test -p engine-envs crafted_nan_snapshot_is_rejected -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test --workspace --features vision-cpu --no-fail-fast` -> exit 101; 121 passed, 1 failed, 0 ignored; only failure: `sensor_capture_excludes_observer`, `assertion left == right failed: left: 4096, right: 768`.
  - `cargo test -p engine-envs ecs_nan_restore_probe_reports_finding -- --nocapture` -> exit 0; 1 passed, 0 failed, 0 ignored.
  - `cargo test -p engine-envs --lib -- --nocapture` -> exit 0; 21 passed, 0 failed, 0 ignored (before simplification of the new NaN test; final named tests rerun above).
  - `cargo test -p engine-vision --features vision-cpu` -> exit 0; 4 unit tests passed, 0 failed, 0 ignored, 0 doc tests (worker run).
  - `cargo test -p engine-physics --lib` -> exit 0; initial 10/10 existing tests, then 14/14 after new tests; final scalar additions verified by workspace and individual commands above.
  - `git diff --check` -> exit 0; no whitespace errors (LF/CRLF warnings). `git status --short` -> exit 0; only the eleven listed tracked files changed; pre-existing `.claude-flow/` and `.omc/` untracked directories left untouched. Append-only audit via `python -` -> exit 0; all original contents of the three docs preserved.
- **Key measurements (this session, seed 7):** arena tick-100 lidar 16/16 values in (0,1], mean **0.738854706**. Arena horizontal speed tick 1 **0.351405442** -> tick 45 **0.000000000** m/s; absolute yaw velocity tick 1 **1.494727015** -> tick 60 **0.215965018** rad/s. Forage agent 0, other agents zero: speed **0.292837888** -> **0.000000000** m/s; yaw **1.494727015** -> **0.215965018** rad/s. These are same-run before/after decay measurements, not a claim to have remeasured the pre-milestone baseline.
- **Key measurements (identity/restore):** tick-0 fork and restore match 29/29 arena and 92/92 forage observation f32 bits, with exact length assertions. Hash sensitivity counter **7/7**. Config max_episode_ticks 10 vs 900 at seed 5 hashes differently; done-only changes are detected. Failed physics restore preserves tick 50, hash, observation bits and complete snapshot bytes in both envs; next tick 51 succeeds. Crafted NaN body-pose snapshots return **4/4 typed env errors, 0 panics** across restore/from_snapshot and both envs; a direct physics probe confirms `NonFiniteSnapshot("body state")`.
- **Sensor subprocess probe:** inline `python -` using the absolute path to `target/debug/engine-server.exe` -> exit 0. Current default 64x64: **0/4096** observer pixels (semantic counts 0:1652, 1:1256, 2:1188); explicit 32x24: **0/768** observer pixels (0:328, 1:260, 2:180). These probes verify exclusion but do not satisfy R8b's default-size assertion. Floor and walls share semantic 1 in the existing scene and have no named constants; the acceptance test also compares decoded semantics to direct capture and requires upward floor normals and horizontal wall normals to distinguish actual surfaces once its dimension assertion can pass.
- **Existing tests changed (R9):** R1 adds only the final `None` argument to queries/capture in these eight tests. Every original assertion is preserved; no expected value or tolerance changed:
  - `physics::tests::raycast_finds_nearest_surface`: old assertions `hit.entity == floor`, distance within 1e-4 of 2 and `hit.normal[1] > 0.9`; new assertions identical; only raycast call receives None (R1).
  - `physics::tests::raycast_validates_inputs`: old assertions match `InvalidDirection` / `InvalidDistance`; new assertions identical, with final None in each asserted query (R1).
  - `physics::tests::lidar_writes_one_distance_per_ray`: old assertions reject the zero direction and check distances within 1e-3 of 1 and within 1e-2 of 1.5 for both +X and +Y rays; new assertions identical, final None added (R1).
  - `physics::tests::overlap_sphere_reports_entities`: old assertions include ball/entity(3), exclude floor for the small query; new assertions identical, final None added (R1).
  - `physics::tests::disabling_a_body_removes_it_from_simulation_and_queries`: old assertions keep disabled translation unchanged, exclude disabled ball from sphere/capsule/ray/all-overlap results and keep floor queryable; new assertions identical, final None added (R1).
  - `camera::tests::downward_center_ray_hits_the_floor`: old assertions center depth within 0.05 of 1, semantic 1, hits > 0, all depths finite and upward normal > 0.9; new assertions identical, capture receives None (R1).
  - `camera::tests::capture_is_byte_exact_across_runs`: old assertion `a == b`; new assertion identical, both captures receive None (R1).
  - `camera::tests::look_forward_sees_the_wall`: old assertions center semantic 2 and depth near 4.5; new assertions identical, capture receives None (R1).
- **Earlier failed/temporary checks:** worker protocol test command exited 1 before any tests while physics was mid-edit (missing helper definitions); physics unit compile exited 1 with E0507 moving a BTreeMap record in a new test, fixed by borrowing, then 14/14 passed. The first full `cargo fmt --all -- --check` exited 1 on intermediate physics formatting, corrected by rustfmt; final fmt exited 0. Initial default workspace test exited 0 with 117 passed; initial feature suite exited 101 with the same 4096-vs-768 failure. First subprocess probe `python -` with relative executable path exited 1 (`FileNotFoundError [WinError 2]`); absolute-path rerun exited 0. A draft WORKLOG assertion-description correction via `python -` exited 1 before writing (`UnicodeDecodeError` from the Windows cp949 default); explicit UTF-8 rerun exited 0. No dependency fetch failed and offline fallback was unnecessary. Complete parent check outputs are in ignored `target/p1_m2/{gates,final_checks,supplemental_checks}.json`.
- **Finding from R6 (not fixed):** the resealed ECS Goal-position NaN probe catches **2/2 panics**, one from restore and one from from_snapshot, at `crates/engine-core/src/binio.rs:58`: `canonical encoding rejects non-finite f32 values`. Physics-body NaN rejection is fixed; ECS semantic validation remains outside this brief and engine-core is unchanged.
- **Hash limitation (unverified):** all explicitly prescribed R4 fields are covered and their tests pass. Universal equality for arbitrary crafted Rapier snapshots remains unproven: private narrow-phase/contact-recycling caches can differ independently of the exposed fields. No allocation-heavy cache serialization or broader physics-state redesign was added. D11 should not be treated as proof of arbitrary crafted-cache equivalence.
- ASSUMPTION: an unknown observer entity excludes nothing; no error is raised. Arena observer index 0 is the only valid index. Action decay uses seed 7 for both envs and the first forage agent's [forward, strafe, yaw] slots, with other agents zero. Existing camera defaults remain unchanged pending the R8b/R9 conflict decision.
- **Needs a decision (superseded: the 768-pixel default was a dispatcher brief error, resolved below):** choose default 32x24 = 768 as R8b states, or amend R8b to the actual default 64x64 = 4096; then rerun the protocol acceptance test and feature workspace suite. The single asynchronous clarification remains unanswered at this entry. The failing assertion was neither removed nor weakened.
- **Skipped:** engine-bench execution and benchmark gate, as explicitly reserved for the dispatcher. No commits, pushes, branches, dependencies, engine-core changes, or reserved P1-M3/P1-M4/P3-M1 changes.
- **Bench gate (dispatcher):** see the dispatcher re-verification sub-entry below (round 1 failed at 0.528x; after round 2, 0.928x PASS).
- **Commit:** not committed (orchestrator commits)

  - **Round 2: stack-buffered physics hashing (2026-12-08):**
    - **Change:** only `crates/engine-physics/src/physics.rs`, two sentences in the existing P1-M2 section of `docs/ARCHITECTURE.md`, and this appended sub-entry. Private `HashSink` implementations use either the existing per-field `CanonicalHasher` methods or a fixed 1 KiB inline stack buffer. Public `hash_into` explicitly finishes the buffer; overflow and final flushes call raw `CanonicalHasher::write_bytes` without a length prefix. One generic emitter retains the existing field set, order and encoding, including integration settings. Finite-f32 rejection uses the same panic message, negative zero folds to positive zero, and integers/floats stay little-endian. No allocation, dependency, unsafe code or engine-core change was introduced; the snapshot finiteness helpers and existing tests remain unchanged.
    - **New tests:** `batched_hash_matches_per_field_hash` compares the batched digest with the per-field reference for `demo_world()` at tick 0, after 100 steps with pending force and torque, after snapshot restore, and with a verified negative-zero velocity component; it also checks positive/negative zero digest equality. `batched_hash_rejects_nan` checks the required non-finite panic. The demo stream exceeds the buffer capacity, exercising overflow and final partial flushes.
    - **Commands run & exact results (this round):**
      - `rustfmt --edition 2021 crates/engine-physics/src/physics.rs` -> exit 0; no output, no test count.
      - `cargo fmt --all -- --check` -> exit 0; no output, no test count.
      - `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0; `Finished dev profile`; no test count.
      - `cargo clippy --workspace --all-targets --features vision-cpu -- -D warnings` -> exit 0; `Finished dev profile`; no test count.
      - `cargo test --workspace` -> exit 0; **118 passed, 0 failed, 0 ignored** (116 existing + 2 new).
      - `cargo test --workspace --features vision-cpu` -> exit 0; **123 passed, 0 failed, 0 ignored**. The earlier feature-suite failure recorded above did not occur in this round; no camera or protocol source/test was changed by this round.
      - `python scripts/check_headless_deps.py` -> exit 0; `default headless dependency graph: 83 unique crates`; `no banned GUI/windowing/audio/render crates`; no test count.
      - `cargo build -p engine-ffi` -> exit 0; `Finished dev profile`; no test count.
      - `python scripts/test_ffi.py` -> exit 0; `obs_dim=29 action_dim=3`; `first hashes: ['0x535ba4f3a14ccd97', '0xf79c4735e934723b']`; `ffi smoke test passed`.
      - `cargo test -p engine-physics batched_hash_matches_per_field_hash` -> exit 0; **1 passed, 0 failed, 0 ignored, 15 filtered out**.
      - `cargo test -p engine-physics batched_hash_rejects_nan` -> exit 0; **1 passed, 0 failed, 0 ignored, 15 filtered out**.
    - **Independent read-only review:** Python audit -> exit 0; expanding the original integration helper yields the same emitter text after whitespace normalization; all seven float/validation helpers and all original test/helper bodies and attributes are preserved. No defects found.
    - **Evidence:** full required-command output and machine-readable exit codes/counts are under ignored `target/p1_m2_hash_batching/check_*.log` and `checks.json`; session-start originals and tracked-file hashes are in `before.json` there.
    - **Skipped:** benchmark execution and performance gate, reserved for the dispatcher; throughput ratio remains **unverified**. No commits, pushes or branches.
  - **Dispatcher re-verification (Claude, same tree, after both worker rounds):**
    - **Pre measurement (before any edit, committed tree `25e8dc9`):** `cargo run --release -p engine-bench -- --no-write --json target/bench/p2-pre.json --reps 7 --suite throughput` -> exit 0, 140.1 s, contended=false (max load 1.69%).
    - **Dispatcher fixes:** (1) the R8b "768-pixel default" wording was a dispatcher brief error; the spec only says 768 pixels (the audit captured 32x24) while `CameraConfig::default()` is 64x64. `sensor_capture_excludes_observer` now requests `width: 32, height: 24` explicitly; every assertion (768 pixels, 0 observer pixels, >=1 floor and >=1 wall pixel) is unchanged and the camera default is untouched. (2) Removed the worker-added probe test `ecs_nan_restore_probe_reports_finding`: it passed whether or not restore panicked. The finding was reproduced first (`cargo test -p engine-envs ecs_nan_restore_probe_reports_finding -- --nocapture` -> 2/2 panics at `crates/engine-core/src/binio.rs:58`) and stays open below. (3) INVARIANTS.md D11 now states the narrow-phase contact/warm-start cache gap; a D3 row lists the batched-sink tests.
    - **Round 1 bench:** `--json target/bench/p2-post.json` (same flags) -> exit 0, contended=false (max load 2.68%); `python scripts/bench_gate.py target/bench/p2-post.json --baseline target/bench/p2-pre.json --require 'st.arena.scripted.ticks_per_sec>=0.90x'` -> exit 1 FAIL, ratio 0.527725903535. Cause: the extended hash fed blake3 once per field (`micro.hash.arena_us` 7.05 -> 35.69 us). Round 2 (worker, above) batched the physics hash into a 1 KiB stack buffer with an identical digest (FFI first hashes unchanged).
    - **Round 2 bench:** `--json target/bench/p2-post2.json` (same flags) -> exit 0, 225.7 s, contended=false (max load 2.27%), `git status --short` identical before/after. `python scripts/bench_gate.py target/bench/p2-post2.json --baseline target/bench/p2-pre.json --require 'st.arena.scripted.ticks_per_sec>=0.90x'` -> exit 0: `median_run=34773.8597941 median_baseline=37486.4111759 ratio=0.927639075154 >= 0.9x | PASS`.

| Metric (median) | pre | post round 1 | post round 2 |
|---|---:|---:|---:|
| `st.arena.zero.ticks_per_sec` | 53726.275 | 20690.654 (0.3851x) | 37907.218 (0.7056x) |
| `st.arena.scripted.ticks_per_sec` | 37486.411 | 19782.550 (0.5277x) | 34773.860 (0.9276x) |
| `st.forage.zero.ticks_per_sec` | 41202.848 | 19130.786 (0.4643x) | 31481.487 (0.7641x) |
| `st.forage.scripted.ticks_per_sec` | 21723.939 | 17776.429 (0.8183x) | 28168.274 (1.2966x) |
| `vec.arena.zero.e64.t8.env_steps_per_sec` | 189756.134 | 80409.606 (0.4238x) | 136088.946 (0.7172x) |
| `micro.hash.arena_us` | 7.049 | 35.693 (5.0638x) | 14.034 (1.9910x) |
| `micro.lidar16.arena_us` | 3.871 | 3.713 (0.9591x) | 3.800 (0.9816x) |

    - **Report-only regressions (not gated by P1-M2):** `st.arena.zero` 0.706x and `vec.arena.zero.e64.t8` 0.717x of pre, because the physics hash still costs about 2x (7.05 -> 14.03 us). Forage scripted is faster (1.297x) because actions no longer accumulate force. P2-M1 gates `st.arena.zero.ticks_per_sec>=1.35x` against a `p1.json` baseline; if that baseline is the P1-M1 report (about 53.6k ticks/s), P2-M1 must recover this loss first.
    - **CI gates (final tree):** `cargo fmt --all -- --check` 0; `cargo clippy --workspace --all-targets -- -D warnings` 0; `cargo clippy --workspace --all-targets --features vision-cpu -- -D warnings` 0; `cargo test --workspace` 0 (118 passed, 0 failed, 0 ignored); `cargo test --workspace --features vision-cpu` 0 (123 passed, 0 failed, 0 ignored); `python scripts/check_headless_deps.py` 0 (83 crates, none banned); `cargo build -p engine-ffi && python scripts/test_ffi.py` 0 (first hashes `0x535ba4f3a14ccd97`, `0xf79c4735e934723b`).
    - **Acceptance tests (final tree, each exactly 1 passed):** `lidar_sees_walls_not_self` (16/16 in (0,1], mean 0.738854706); `sensor_capture_excludes_observer` (768 pixels, observer 0, floor 206, wall 54); `single_tick_action_decays` (arena speed 0.351405442 -> 0.000000000 at t=45, |angvel.y| 1.494727015 -> 0.215965018 at t=60; forage agent 0 speed 0.292837888 -> 0.000000000, yaw 1.494727015 -> 0.215965018); `tick0_fork_observation_identical` (29/29 and 92/92, fork and restore); `hash_covers_material_and_forces` (7/7); `equal_hash_implies_equal_next_hash`; `config_and_done_are_hashed`; `failed_restore_leaves_state_untouched` (tick 50, hash, observation and snapshot bytes unchanged in both envs); `crafted_nan_snapshot_is_rejected` (0 panics, 4/4 typed errors); plus `batched_hash_matches_per_field_hash`, `batched_hash_rejects_nan`.
    - **Open findings:** (a) ECS-section NaN (for example the Goal position) still panics in env restore/from_snapshot at `binio.rs:58`; the physics-section NaN is rejected. Fixing it needs an engine-core reader/decoder change and is outside P1-M2's file list. (b) D11 does not hash Rapier's narrow-phase contact/warm-start caches, so equal hashes are proven equal-next-hash only for the covered fields. (c) Unrequested behaviour change: `AnyEnv::camera_pose(i)` for the arena now returns None for `i != 0` (previously any index returned agent 0's camera), so arena `sensor/capture` with `agent_index != 0` returns invalid_params. (d) `bench/baseline.json`, BENCHMARKS.md and README still show pre-P1-M2 numbers (scripted dynamics changed); they were not regenerated.
    - **Linux:** unverified locally (no WSL distro, Docker daemon down); pending CI. No golden fixtures exist yet (P1-M4).
    - **Commit:** not committed (orchestrator commits)

  - **Round 3: next_position finiteness (review fix, 2026-12-08):**
    - **Tests first:** `crafted_nan_snapshot_is_rejected` was strengthened as explicitly authorized by the review: for every `EnvKind`, reset seed 7 independently at tick 0 and after 10 zero-action steps, collect every translation x/y/z byte-pattern match, require at least two, and patch each separately. Preserve the first-match `NonFiniteSnapshot("body state")` assertion, require typed physics/env errors, catch env restore/from_snapshot panics, and print actual totals. New physics test `nan_in_any_pose_copy_is_rejected` uses the fixed-floor/dynamic-ball `demo_world`, steps 10 times, patches every translation match, and checks failed restore preserves the target hash.
    - **Pre-fix reproduction (tests added before changing validation):**
      - `cargo test -p engine-physics nan_in_any_pose_copy_is_rejected -- --nocapture` -> exit 1; **0 passed, 1 failed, 0 ignored, 16 filtered out**. Exact failure output:
        ```text
        dynamic body tick=10: pose offsets=[2208, 2240, 2341, 3369]
        tick=10 copy=1 byte_offset=2240: Ok(())
        test physics::tests::nan_in_any_pose_copy_is_rejected ... FAILED
        test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 16 filtered out; finished in 0.01s
        ```
      - `cargo test -p engine-envs crafted_nan_snapshot_is_rejected -- --nocapture` -> exit 1; **0 passed, 1 failed, 0 ignored, 19 filtered out**. Exact failure output:
        ```text
        physics_arena_3d tick=0: pose offsets=[3682, 3714, 3815, 10591]
        physics_arena_3d tick=0 copy=1 byte_offset=3714: Ok(())
        test arena::tests::crafted_nan_snapshot_is_rejected ... FAILED
        test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 19 filtered out; finished in 0.01s
        ```
    - **Change:** `rebuild_records` additionally checks `pose_floats(body.next_position())` and the public activation floats `normalized_linear_threshold`, `angular_threshold`, `time_until_sleep`, and `time_since_can_sleep`, using the existing `"body state"` label. These checks run only during restore, before decoded state is committed; the hash field set/order/layout and the per-tick step path are unchanged. No dependency was added. INVARIANTS S5 now describes the public-state coverage and private-state gap, and TASK_BOARD lists the gap. `docs/ARCHITECTURE.md` already limits its validation statement to hashed floats, so it was inspected and left untouched in this round.
    - **Installed-source audit (Rapier 0.36.1):** `src/dynamics/rigid_body.rs:821` exposes the next pose. `src/dynamics/rigid_body_components.rs:1321-1409` confirms the four public activation float names, finite defaults (0.05, 0.5, 0.5, 0.0), and legal finite negative thresholds (`cannot_sleep()` uses -1.0); validation checks finiteness only.
    - **S5 unchecked-private-field gap (intentional):** serialized `RigidBodyActivation::sleep_prev_pose` (`pub(crate)`); `RigidBody::ccd_vels` (`pub(crate)`); `RigidBodyCcd::ccd_thickness` (public component field behind private `RigidBody::ccd`, no body getter); `RigidBody::soft_motion_margin` (`pub(crate)`); `RigidBodyForces::force` and `RigidBodyForces::torque` (internal accumulators behind private `RigidBody::forces`, distinct from public user-force/torque accessors); and narrow-phase/broad-phase data. Verified their names, serialization and access against installed `rigid_body.rs`, `rigid_body_components.rs`, `geometry/narrow_phase/mod.rs` and `geometry/broad_phase_bvh/mod.rs`. They remain unchecked by design; no serde/bincode walker or new dependency was introduced.
    - **Post-fix coverage:** physics rejects all four translation matches after 10 steps and preserves the target hash after each failure. Environment offsets: arena tick 0 `[3682, 3714, 3815, 10591]`, tick 10 `[6351, 6383, 6484, 13260]`; forage tick 0 `[3682, 3714, 3815, 10163]`, tick 10 `[8988, 9020, 9121, 15469]`. Every one of the 16 independently patched payloads returns a typed physics error and both typed env errors. Final summary: `crafted NaN physics snapshots: panics=0, errors=32/32`.
    - **Commands run & exact results (post-fix, from the repository root):**
      - `rustfmt --edition 2021 crates/engine-physics/src/physics.rs crates/engine-envs/src/arena.rs` -> exit 0; no output; passed/failed/ignored N/A (non-test command).
      - `cargo test -p engine-physics nan_in_any_pose_copy_is_rejected -- --nocapture` -> exit 0; **1 passed, 0 failed, 0 ignored, 16 filtered out**.
      - `cargo test -p engine-envs crafted_nan_snapshot_is_rejected -- --nocapture` -> exit 0; **1 passed, 0 failed, 0 ignored**; 19 unit tests and 7 integration tests filtered out; `panics=0, errors=32/32`.
      - `cargo test -p engine-envs failed_restore_leaves_state_untouched` -> exit 0; **1 passed, 0 failed, 0 ignored**; 19 unit tests and 7 integration tests filtered out.
      - `cargo test -p engine-physics hash_covers_material_and_forces` -> exit 0; **1 passed, 0 failed, 0 ignored, 16 filtered out**.
      - `cargo test -p engine-physics equal_hash_implies_equal_next_hash` -> exit 0; **1 passed, 0 failed, 0 ignored, 16 filtered out**.
      - `cargo fmt --all -- --check` -> exit 0; no output; passed/failed/ignored N/A (non-test command).
      - `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0; `Finished dev profile`; passed/failed/ignored N/A (non-test command).
      - `cargo clippy --workspace --all-targets --features vision-cpu -- -D warnings` -> exit 0; `Finished dev profile`; passed/failed/ignored N/A (non-test command).
      - `cargo test --workspace` -> exit 0; **119 passed, 0 failed, 0 ignored** (including doc tests).
      - `cargo test --workspace --features vision-cpu` -> exit 0; **124 passed, 0 failed, 0 ignored** (including doc tests).
      - `python scripts/check_headless_deps.py` -> exit 0; `default headless dependency graph: 83 unique crates`; `no banned GUI/windowing/audio/render crates`; passed/failed/ignored N/A (script has no test-count summary).
      - `cargo build -p engine-ffi && python scripts/test_ffi.py` -> exit 0 for build and Python, combined exit 0; executed with the equivalent PowerShell success guard (`cargo build -p engine-ffi; if ($LASTEXITCODE -eq 0) { python scripts/test_ffi.py; exit $LASTEXITCODE } else { exit $LASTEXITCODE }`). `obs_dim=29 action_dim=3`; `first hashes: ['0x535ba4f3a14ccd97', '0xf79c4735e934723b']`; `ffi smoke test passed`; passed/failed/ignored N/A (build/smoke script has no test-count summary).
      - `git diff --check` -> exit 0; no whitespace errors; existing LF/CRLF warnings; passed/failed/ignored N/A (non-test command).
    - **Runtime verification limitation:** `python --version` -> exit 0, `Python 3.12.4` (`C:\Users\user\anaconda3\python.exe`); `py -0p` -> exit 0, `No installed Pythons found!`. Both required Python scripts passed on that interpreter. A read-only search of standard Python 3.14 paths returned `Access is denied` for the two per-user candidate paths (PowerShell command exit 0 despite those errors). Python 3.14 runtime execution is **unverified**; no installation or environment changes were attempted.
    - **Linux:** unverified, pending CI.
    - **Skipped / scope:** no benchmarks run (prior dispatcher measurement in TASK_BOARD remains historical), no commits, pushes or branches. No engine-core, hash-layout, dependency, ECS NaN, cache-hashing, camera behaviour, baseline or generated benchmark-doc changes. `.claude-flow/` and `.omc/` were left untouched. No dependency fetch failed, so offline fallback was unnecessary.
    - **Final scope audit:** session-start/current SHA-256 comparison of tracked files found exactly five changed files: `crates/engine-physics/src/physics.rs`, `crates/engine-envs/src/arena.rs`, `INVARIANTS.md`, `WORKLOG.md`, `TASK_BOARD.md`. In-memory text checks confirmed the original WORKLOG is an unchanged prefix, INVARIANTS differs only at its P1-M2 S5 row (line 67), and `docs/ARCHITECTURE.md` is unchanged. Reversing only this round's three physics edits (helper comment, restore checks, new test) reproduces the session-start physics source exactly, including its hash layout and every existing test. Independent read-only review found no defect in the required code/test changes.
  - **Dispatcher re-verification of Round 3 (Claude, same tree):**
    - **Diff audit:** exactly five files changed in this round (`physics.rs`, `arena.rs`, INVARIANTS.md S5 row only, TASK_BOARD.md P1-M2 line, this file append-only); every other file's diff is unchanged. No test or assertion removed or loosened; the first-match `NonFiniteSnapshot("body state")` assertion is kept. The two-line comment above `mass_properties_floats` was updated because its old claim (the finite check covers exactly the hashed fields) became false with this fix.
    - **Pre-fix failure re-reproduced:** the eleven added `rebuild_records` lines were removed temporarily -> `nan_in_any_pose_copy_is_rejected` exit 101 (`tick=10 copy=1 byte_offset=2240: Ok(())`), `crafted_nan_snapshot_is_rejected` exit 101 (`physics_arena_3d tick=0 copy=1 byte_offset=3714: Ok(())`); the file was then restored byte-identical (`cmp` clean).
    - **Final tree:** both new/strengthened tests exit 0 (`panics=0, errors=32/32`); `failed_restore_leaves_state_untouched`, `hash_covers_material_and_forces`, `equal_hash_implies_equal_next_hash` each 1 passed; `cargo fmt --all -- --check` 0; both clippy gates 0 (after touching the two edited sources to force a re-lint); `cargo test --workspace` 0 (**119 passed, 0 failed, 0 ignored**); `cargo test --workspace --features vision-cpu` 0 (**124 passed, 0 failed, 0 ignored**); `python scripts/check_headless_deps.py` 0 (83 crates, none banned); `cargo build -p engine-ffi` 0 and `python scripts/test_ffi.py` 0 (first hashes `0x535ba4f3a14ccd97`, `0xf79c4735e934723b`). Python scripts ran under **Python 3.14.6**, which closes the Round 3 Python 3.14 caveat.
    - **Not re-run:** benchmarks (the change is restore-only; `snapshot.arena.restore_us` is report-only and unmeasured after this round). Linux unverified, pending CI.

## [2026-12-08 06:56] P1-M3: protocol session safety and lossless multi-tick stepping

- **Implementation worker:** Claude sonnet-worker (Sonnet 5.5, xhigh). Provenance: the working tree already held an uncommitted, unlogged P1-M3 implementation from an earlier worker round (server.rs, stdio.rs, arena/forage/lib.rs, INVARIANTS.md, README.md, ARCHITECTURE.md, no WORKLOG or TASK_BOARD entry). This session audited it line by line against the spec, re-ran every acceptance test and gate, strengthened the fuzz test, added one robustness fix, and wrote this entry. No commit, push or branch.
- **Files changed (whole milestone, uncommitted vs HEAD f754e78):** `crates/engine-protocol/src/server.rs`, `crates/engine-protocol/tests/stdio.rs`, `crates/engine-envs/src/{arena,forage,lib}.rs`, `INVARIANTS.md`, `README.md`, `docs/ARCHITECTURE.md`, `WORKLOG.md`, `TASK_BOARD.md`. No engine-core, physics, snapshot, vision, bench, FFI or dependency change; Cargo.lock untouched.
- **Deliverables (all 10):**
  1. `handle_line` dispatches inside `catch_unwind(AssertUnwindSafe(..))`; a `Cell<Option<u64>>` records the env slot touched by `slot()`/`slot_mut()`; on panic that env and its snapshot registry entries are removed and the call returns -32603 with `data {env_dropped}` (null while constructing a new env in `env/create` or `snapshot/fork`; fork never drops the source). Release profile is `panic = "unwind"` (Cargo.toml:64).
  2. Config parsing rejects unknown keys (-32602, message lists allowed keys, `data {unknown, allowed}` sorted), bounds every float to a normal f32 in (0, 10000] (extents `[4|5, 10000]`, `pickup_margin` zero or normal), `agent_half_height > 0` in both envs, `target_deposits` via `u32::try_from`. `ArenaConfig::validate` and `ForageConfig::validate` carry the same bounds so the Rust API is covered too.
  3. New methods `env/close`, `env/list`, `snapshot/list`, `snapshot/delete`, also exposed as MCP tools and listed in `engine/info`.
  4. `ServerLimits` (`max_envs` 1,024, `snapshot_byte_budget` 268,435,456, `max_ticks_per_request` 100,000, `max_batch_len` 1,024, `max_events` 4,096, `max_line_bytes` 16,777,216) with `EngineServer::with_limits`; exceeding the env cap or snapshot byte budget returns -32004 `{limit, current}`; `env/metrics` reports `limits`, `snapshot_bytes`, `snapshot_count`.
  5. `EnvError::{ActionShape, NonFiniteAction, Config}` map to -32602 with `data {expected, got}`; a step on a finished episode returns -32005 `{env_id, tick}`.
  6. `jsonrpc` must be exactly `"2.0"` (-32600 otherwise); an id-less request is a notification only when its method starts with `notifications/`, any other id-less request returns -32600 with null id and `data.method` and is never dispatched.
  7. `env/step_batch` validates every entry (env exists, not done, ticks >= 1, action length and finiteness), duplicate env ids, `max_batch_len` and the summed tick budget before stepping anything. Stdin is read through a bounded `serve()` loop (16 MiB lines discarded through the newline with -32600 `{limit}`; invalid UTF-8 gives -32700; neither ends the session).
  8. `env/step` collects events from every executed tick, each object stamped with its step's outcome `tick`, capped at `max_events` with `events_truncated` always present.
  9. `ticks = 0` returns -32602 `{expected: ">= 1", got: 0}`; `ticks > 100000` returns -32004 instead of clamping.
  10. `AnyEnv::agent_rewards()` (forage `Some(&[f32])`, arena `None`) feeds `per_agent: {rewards}` (f32 sums in tick order); `AnyEnv::is_done()` added for the finished-episode check.
- **This session's changes on top of the inherited code:** (a) `fuzz_requests_never_panic` extreme-float phase rewritten: the inherited cycle only ever paired even-indexed extremes with arena fields and odd with forage fields and created just 26 valid envs; it now sweeps every (env, float key, extreme) pair once (13 fields x 20 values = 260 creates, adding the boundary values 10000, 10000.5, f32::MIN_POSITIVE, 1e-30, 1e-6, 0.5, 4) and fills to exactly 2,000 creates with seeded random 1-3-key configs that carry at least one rejected extreme; 72 of the creates are accepted and stepped 120 ticks. (b) `sensor/capture` parameters (width, height, max_distance, fov_degrees, pitch, agent_index) are fuzzed with extreme values too. (c) `serve()` retries `ErrorKind::Interrupted` instead of exiting 1. (d) INVARIANTS I10 states its scope (Rust panics under `panic = "unwind"`; aborts such as out-of-memory or stack overflow are not claimed). (e) One Testing-strategy bullet in `docs/ARCHITECTURE.md`. (f) This entry and the TASK_BOARD line.
- **Existing tests:** none removed, skipped, weakened or edited. Diff audit: zero removed lines inside `mod tests` of server.rs (old line numbers >= 940, awk over `git diff -U0`) and `tests/stdio.rs` is additions only; `stdio_server_speaks_json_rpc_and_mcp` and the other pre-existing server tests pass unchanged.
- **Acceptance checks (final tree, Windows, debug profile):**
  - `cargo test -p engine-protocol --test stdio invalid_config_does_not_kill_server` -> exit 0; 1 passed, 0 failed, 0 ignored. arena and forage `arena_half_extent: 1e20` both return -32602; world/hash on the existing env still answers tick 0; child still running.
  - `cargo test -p engine-protocol fuzz_requests_never_panic -- --nocapture` -> exit 0 in default and `--features vision-cpu`; 1 passed each. `requests_sent=14199 responses=14159 escaped_panics=0 internally_contained_panics=0 elapsed_seconds=10.7 random_requests=10000 extreme_creates=2000 swept=260 extreme_created=72 capacity_errors=92` (every request carrying an id got exactly one single-line response with its id echoed; the 40 lines without a response were id-less `notifications/*` requests, the only path that returns no response).
  - `cargo test -p engine-protocol --test stdio fork_close_churn_is_bounded -- --nocapture` -> exit 0; 1 passed. 500 fork + close cycles, env_count back to 1 each cycle, `rss_before=8945664 rss_after=9203712 delta=258048` bytes (limit 2,000,000; an earlier run gave delta 204,800; the audit's "today" figure was +33.7 MB).
  - `cargo test -p engine-protocol step_batch_is_all_or_nothing` -> exit 0; 1 passed. `[valid env, env 999]` returns -32002, valid env still tick 0 with unchanged hash; duplicate-env batch -32602; empty batch returns `{results: []}`.
  - `cargo test -p engine-protocol step_batch_tick_budget_rejects_fast -- --nocapture` -> exit 0; 1 passed. 20 x 100,000-tick batch rejected with -32004 `{limit: 100000, current: 2000000}` in **178 us** (218 us in an earlier run; limit 10 ms; audit "today" 81.4 s), all 20 envs still tick 0.
  - `cargo test -p engine-protocol multi_tick_step_keeps_every_event -- --nocapture` -> exit 0; 1 passed. Seeds 1..20, action [1,0.3,0.2], N=120: one `ticks=120` call equals the concatenation of the per-tick `ticks=1` calls element for element (including `tick` stamps and `episode_ended`), **28 events kept vs 0 visible in the final tick** (old behaviour returns only the last tick's events).
  - `cargo test -p engine-protocol forage_step_reports_per_agent_rewards -- --nocapture` -> exit 0; 1 passed. `rewards.len() == num_agents` for 4 and 8 agents (env/step and step_batch), `|sum - reward| <= 1e-5`, non-zero reward observed, arena has no `per_agent`.
  - `cargo test -p engine-protocol typed_config_and_action_errors` -> exit 0; 1 passed. `{num_agent: 8}` returns -32602 naming `num_agents` with `unknown == ["num_agent"]`; wrong action length returns -32602 `data == {expected: 3, got: 2}`; also covers 1e300 action, `target_deposits` 2^32, non-object config, `agent_half_height` 0 and -1 in both envs, `ticks=0`, -32005 on step and step_batch after done.
  - Supporting tests also passing: `jsonrpc_version_and_ids_are_enforced`, `limits_return_32004_and_metrics_report_them`, `close_list_and_snapshot_delete_round_trip`, `panic_in_request_drops_only_that_env` (uses a `#[cfg(test)]` `test/panic` method), `max_events_cap_sets_events_truncated`, `oversized_and_invalid_utf8_lines_do_not_stop_serve`.
- **Pre-fix evidence (no same-session "pre" number was needed; the spec's "today" figures come from the audit):** (1) the new `invalid_config_does_not_kill_server` copied onto a `git archive HEAD` tree in the scratchpad (separate target dir, `cargo test --offline`) -> exit 101, `called Result::unwrap() on an Err value: Error("EOF while parsing a value", line: 1, column: 0)` because the server process died on the 1e20 config. (2) Mutation check of the fuzz test: with `catch_unwind` bypassed and the arena extent bound raised to 3e38 the test failed with `panicked at crates\engine-core\src\binio.rs:58:9: canonical encoding rejects non-finite f32 values` (the audited crash); the files were restored byte-identical (`cmp` clean) and the mutated tree was never kept.
- **Real-binary probe (debug engine-server):** a 17 MiB line returned -32600 `{limit: 16777216}`, a following invalid-UTF-8 line returned -32700, and the next valid request was answered; exit 0 at EOF (0.08 s). With vision-cpu: `sensor/capture` pitch 1e300 -> -32603 (see Flagged), fov 1e300/180/0 and max_distance 1e300 -> -32602, pitch 1e30 succeeds.
- **CI gates (final tree):** `cargo fmt --all -- --check` -> exit 0; `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0; `cargo clippy --workspace --all-targets --features vision-cpu -- -D warnings` -> exit 0; `cargo test --workspace` -> exit 0, **134 passed, 0 failed, 0 ignored** (133 before the review fix round below); `cargo test --workspace --features vision-cpu` -> exit 0, **139 passed, 0 failed, 0 ignored** (138 before); `python scripts/check_headless_deps.py` -> exit 0 (83 crates, none banned); `cargo build -p engine-ffi` -> exit 0 and `python scripts/test_ffi.py` -> exit 0 (`obs_dim=29 action_dim=3`, first hashes `0x535ba4f3a14ccd97`, `0xf79c4735e934723b`, unchanged by this milestone). Python 3.14. Logs under the session scratchpad `p1m3/`.
- **Invariants:** INVARIANTS.md P1-M3 amendments extend I6 (every executed tick's events, tick-stamped, `max_events`), I7 (global env cap and snapshot byte budget, close releases), S2 (distinguishable error classes), keep S3, and add I10 (no request can terminate the server, scoped to unwinding panics). Simulation, hashing and snapshot formats are unchanged (FFI hashes identical to P1-M2).
- ASSUMPTION: `env/step_batch` rejects duplicate `env_id`s (the spec does not say); with all-or-nothing validation a repeated env cannot be validated against its post-step state, and sequential duplicates are expressible as one entry with a larger `ticks`. Documented in README and ARCHITECTURE.
- ASSUMPTION: the batch-length cap is 1,024 entries and `max_events` 4,096 (the spec names the caps but not the values); both are `ServerLimits` fields.
- ASSUMPTION: the snapshot byte budget counts stored snapshot payload bytes (`StoredSnapshot.bytes`, the same figure `env/list`/`snapshot/list` show), not the slightly larger sealed envelope length that `snapshot/create` reports as `bytes`.
- ASSUMPTION: integral JSON floats such as `2.0` remain accepted for integer config fields (the previous `int_field` accepted them).
- **Flagged, not fixed:** (a) `sensor/capture` with a `pitch` that is finite as f64 but infinite as f32 (for example 1e300) returns -32603 "camera angles must be finite" instead of -32602; out of the P1-M3 list. (b) The snapshot byte-budget check runs before the per-env 64-snapshot FIFO evicts its oldest entry, so a client sitting exactly at the budget with a full store must `snapshot/delete` first. (c) A panic or internal error in the middle of `env/step_batch` execution leaves earlier entries stepped (atomicity covers validation only; documented). (d) I10 cannot cover aborts (out-of-memory, stack overflow). (e) The churn test measures the debug `engine-server`, not release. (f) Inherited open items from P1-M2 remain (ECS-section NaN panic on crafted snapshots, now contained by `catch_unwind` but only reachable through the Rust API; narrow-phase caches unhashed; bench baseline/BENCHMARKS.md numbers pre-date P1-M2). (g) `initialize` echoing any `protocolVersion`, `isError: false` and `{additionalProperties: true}` tool schemas are P2-M4 and untouched.
- **Breaking protocol changes (listed in README):** -32603 -> -32602/-32004/-32005 for parameter, limit and finished-episode errors; unknown config keys and out-of-range or subnormal floats rejected; `ticks=0` and `ticks>100000` rejected instead of clamped; duplicate batch ids rejected; id-less non-notification requests rejected; every step event object now has a `tick` field and covers all executed ticks.
- **Review fix round (independent verification, blocking problem 1):** `env/list` and `snapshot/list` returned -32602 "params must be a JSON object" when `params` was omitted, although JSON-RPC 2.0 section 4 allows omission and `env/metrics`/`engine/info` already accept it (`dispatch` passes `Value::Null` for a missing `params`). Fix at the cause in `crates/engine-protocol/src/server.rs`: `env_list` validates `params` as an object only when it is not null; `snapshot_list` reads `env_id` only from a present object (`Value::Null` means no filter). Params that are present and not an object (`false`, a string, an array) still return -32602, and an explicit `"params": null` is treated like an omitted one (the dispatcher already cannot tell them apart). New test `server::tests::list_methods_accept_omitted_params` sends `{"jsonrpc":"2.0","id":1,"method":"env/list"}` and the same for `snapshot/list` with no `params` key against a server holding 2 envs and 1 snapshot, asserts counts 2 and 1, asserts the result equals the `{}` and `null` forms, and asserts `false`, `"x"` and `[1]` still give -32602. Mutation check: with the two old lines restored the test fails with `env/list: {"error":{"code":-32602,"message":"params must be a JSON object"},...}`; fix then restored from a byte copy. Real-binary probe (debug engine-server): `env/list` and `snapshot/list` without params -> `{count:0,...}` results; `env/list` with `params:false` -> -32602; `snapshot/list` with unknown `env_id` 7 -> -32002. `docs/ARCHITECTURE.md` method table now notes that `params` may be omitted for both. No existing test was changed. All 7 CI gates re-run on the final tree: fmt, clippy default, clippy vision-cpu, `cargo test --workspace` (134 passed), `--features vision-cpu` (139 passed), `check_headless_deps.py` (83 crates), `cargo build -p engine-ffi` + `scripts/test_ffi.py` (hashes unchanged), all exit 0.
- **Linux:** unverified locally (no WSL distro, Docker daemon down); pending CI. No golden fixtures involved.
- **Not run:** benchmarks (no simulation or hash code changed; protocol-only), the churn test on a release binary.
- **Commit:** not committed (orchestrator commits)
