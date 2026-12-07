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
