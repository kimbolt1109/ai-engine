\# Unified Autonomous Specification \& Execution Loop: AI-Native Headless Game Engine in Rust



\## 0. Execution Configuration

\- \*\*LOOP\_MODE:\*\* `CONTINUOUS`

&#x20; - If `CONTINUOUS`: after completing and committing one atomic task, immediately proceed to the next incomplete task in `TASK\_BOARD.md` without pausing, until every final exit gate passes.

&#x20; - If `SINGLE\_STEP` (for outer `while`-loop harnesses): after completing, verifying, and committing exactly ONE atomic task, update `TASK\_BOARD.md` and `WORKLOG.md`, print `<ITERATION\_COMPLETE>`, and exit cleanly so the outer harness starts a fresh context window.

\- \*\*AUTHORITY:\*\* You are an autonomous principal Rust systems engineer. Do not ask clarifying questions, do not pause for approval, and do not deliver partial prototypes. Execute the entire lifecycle from Phase 0 research through Phase 8 release verification.



\---



\## 1. Architectural Thesis \& Non-Negotiable Principles



Do \*\*not\*\* port Unreal Engine's architecture (no UObject reflection, no garbage collector, no deep OOP `AActor`/`UComponent` inheritance trees, no Slate UI, no Blueprint VM, no undo/redo transaction history, no live asset browser, no Nanite/Lumen/4K texture streaming, and no audio engine).



On equivalent native workloads, Rust and well-written C++ have comparable baseline RAM footprints. Unreal's multi-gigabyte footprint comes from human-facing editor tooling and AAA rendering pipelines. Cutting every human-facing subsystem from the default build drops RAM from gigabytes to tens of megabytes—and Rust's properties directly multiply AI-agent velocity and reliability:



1\. \*\*Zero Human-Facing Bloat in Default Build:\*\*

&#x20;  - Default compilation produces a pure headless CPU simulation library + CLI/server with zero GUI, windowing, audio, shader, or editor dependencies.

&#x20;  - Enforced continuously via an automated `cargo tree` dependency audit.

2\. \*\*Tight Compiler Feedback Loop:\*\*

&#x20;  - Leverage Rust's strict type system, exhaustiveness checking, and borrow checker so coding agents catch state, lifetime, and concurrency bugs at compile time rather than chasing silent C++ memory corruption.

3\. \*\*Flat Data-Oriented ECS over Deep OOP:\*\*

&#x20;  - World state lives in flat, strongly typed ECS components that both coding agents and runtime RL/LLM agents can query, diff, serialize, snapshot, and mutate without reflection overhead.

4\. \*\*Bit-Exact Determinism \& Instant Rollback by Default:\*\*

&#x20;  - Fixed-timestep simulation ticks, explicit seeded PRNG (`rand\_chacha`), canonical iteration order, deterministic physics (`rapier3d` with `enhanced-determinism`), and fast full-world snapshotting/forking for MCTS, tree search, and reproducible debugging.

5\. \*\*Safe High-Concurrency Parallelism:\*\*

&#x20;  - Execute 64 to 512+ independent simulation worlds concurrently inside a single OS process via `rayon` with zero data races and minimal per-environment RAM overhead.

6\. \*\*Three Modular Build Modes (Single Cargo Workspace + Feature Flags):\*\*

&#x20;  - \*\*Mode 1 — Pure State-Space Headless Core (Default):\*\* ECS + deterministic 3D rigid-body/spatial physics + structured observation/action APIs. Minimal binary, tens of MB RSS.

&#x20;  - \*\*Mode 2 — Vectorized Multi-World + Agent Interfaces:\*\* `rayon`-parallel `VecWorld` with contiguous flat observation/action/reward/done buffers, JSON-RPC 2.0 / MCP-compatible tool server, and C-ABI FFI (`cdylib`) for Python/RL frameworks.

&#x20;  - \*\*Mode 3 — Optional Feature-Flagged Vision Sensors (`--features vision-cpu` and `--features vision-gpu`):\*\* Compiled out by default. `vision-cpu` provides deterministic raycast depth/normal/semantic-ID camera buffers with zero GPU requirement (works in headless CI/containers). `vision-gpu` optionally adds a minimal `wgpu` offscreen render target without pulling in windowing (`winit`), editors, or AAA assets.



\---



\## 2. Phase 0: Mandatory Research \& Empirical Spikes (`docs/RESEARCH\_ADR.md`)



Before designing the final production crates, run empirical local spikes against the installed Rust toolchain and record concrete measurements and Architecture Decision Records (ADRs) in `docs/RESEARCH\_ADR.md`:



1\. \*\*ADR-001 — ECS Selection (`hecs` vs. standalone `bevy\_ecs` vs. custom SoA):\*\*

&#x20;  - Measure compile time (clean build), dependency crate count (`cargo tree | wc -l`), binary size, and 10,000-entity component-iteration throughput for `hecs` vs. `bevy\_ecs` (`default-features = false`).

&#x20;  - Evaluate deterministic entity iteration and `rkyv`/snapshot serialization ergonomics for each.

&#x20;  - Select the winner based on measured data and lock it in workspace `Cargo.toml`.

2\. \*\*ADR-002 — Physics \& Determinism Strategy:\*\*

&#x20;  - Verify exact compatible crate versions for `rapier3d` (`default-features = false`, `features = \["dim3", "f32", "enhanced-determinism", "serde-serialize"]`) and its math crate (`glam`/`nalgebra` depending on the resolved Rapier version).

&#x20;  - Confirm cross-tick determinism, BVH raycast performance, and serialized snapshot byte size for 100 and 1,000 rigid bodies.

3\. \*\*ADR-003 — Snapshot \& Rollback Strategy:\*\*

&#x20;  - Compare full binary snapshot (`rkyv` for ECS + `postcard`/`bincode` for Rapier pipeline state) vs. structural cloning (`Clone` on world + physics structs) for in-memory MCTS branching latency (microseconds) and RAM cost (KB per snapshot).

&#x20;  - Document when to use in-memory `Clone` forks vs. serialized byte snapshots (disk/IPC transfer).

4\. \*\*ADR-004 — Agent Interop \& Data Plane (`JSON-RPC/MCP` vs. `C-ABI FFI` vs. `Shared Memory`):\*\*

&#x20;  - Document latency/throughput trade-offs: JSON-RPC over stdio for LLM tool-use agents (sub-millisecond per call, schema-discoverable) vs. C-ABI FFI over contiguous `f32` slices for high-frequency RL training (millions of env-steps/sec without JSON serialization).

5\. \*\*ADR-005 — Memory Footprint Breakdown vs. Unreal Engine:\*\*

&#x20;  - Map every stripped Unreal subsystem (Editor/Slate, UObject reflection/GC, Blueprints, Nanite/Lumen/textures/audio) to its headless Rust equivalent (or deliberate omission) with target RAM budgets.



\---



\## 3. Target Cargo Workspace \& Feature Matrix



Organize the repository as a clean Cargo workspace (`resolver = "2"`):



\- `crates/engine-core` (`#!\[forbid(unsafe\_code)]`)

&#x20; - Canonical `EntityId(u64)` monotonic allocator (never exposes raw unstable pointer/hash order).

&#x20; - ECS world wrapper, component registry, fixed-timestep `SimClock` (`dt\_seconds: f32`, `tick: u64`), seeded `DeterministicRng` (`ChaCha8Rng`), typed event ring buffers, and canonical `WorldHash` (`blake3::Hash`).

&#x20; - Core traits: `SimEnv`, `ActionSpace`, `ObservationSpace`, `StepResult`, `Snapshotable`.

\- `crates/engine-physics` (`#!\[forbid(unsafe\_code)]`)

&#x20; - Deterministic 3D rigid-body \& collider world wrapping `rapier3d` (`enhanced-determinism`).

&#x20; - Stable bidirectional `BTreeMap<EntityId, RigidBodyHandle>` / `ColliderHandle` sync layer.

&#x20; - Spatial queries: single raycast, batched lidar/fan raycasts, sphere/capsule overlap queries, and deterministic contact event collection (sorted by `(EntityId, EntityId)`).

\- `crates/engine-snapshot` (`#!\[forbid(unsafe\_code)]`)

&#x20; - Binary world serializer/deserializer (`WorldSnapshot` holding version header, tick, RNG state, canonical ECS component table, physics state bytes, and integrity `blake3` checksum).

&#x20; - `SnapshotStore`: bounded in-memory snapshot ring/tree store supporting `create`, `restore`, `fork`, `diff\_summary`, and `evict`.

\- `crates/engine-vec` (`#!\[forbid(unsafe\_code)]`)

&#x20; - `VecWorld<E: + Send SimEnv>` managing `N` independent environments in parallel via `rayon`.

&#x20; - Preallocated contiguous flat buffers: `observations: Vec<f32>`, `actions: Vec<f32>`, `rewards: Vec<f32>`, `terminated: Vec<u8>`, `truncated: Vec<u8>`.

&#x20; - Deterministic child-seed derivation from `(master\_seed, env\_index, episode\_count)` using `blake3` so parallel execution order never alters any environment's trajectory.

&#x20; - Auto-reset on episode termination with final observation preserved in step metadata.

\- `crates/engine-envs` (`#!\[forbid(unsafe\_code)]`)

&#x20; - \*\*Env 1 — `physics\_arena\_3d`:\*\* 3D walled arena with static/dynamic rigid-body obstacles, movable agent body with force/torque + yaw control, 16-ray 3D lidar/depth fan observation + ego kinematics + relative target vectors, shaped dense + sparse goal rewards, collision penalties, and episode truncation.

&#x20; - \*\*Env 2 — `multi\_agent\_forage`:\*\* Multi-agent (configurable 2–8 agents) 3D spatial coordination environment with dynamic collectible resources, carrying/drop-off zones, agent-agent collisions, per-agent structured observations, and team/individual reward decomposition.

\- `crates/engine-vision` (`#!\[forbid(unsafe\_code)]`, optional feature-gated crate)

&#x20; - Feature `vision-cpu`: Deterministic CPU raycast pinhole camera producing `(width, height)` buffers of linearized depth (`f32`), surface normal (`\[f32; 3]`), and semantic class ID (`u16`) directly from `engine-physics` BVH—zero GPU required.

&#x20; - Feature `vision-gpu`: Minimal headless `wgpu` offscreen texture renderer (no `winit`/surface dependency) rendering simple untextured/flat-shaded collider geometry into an offscreen RGBA8/depth buffer, with clean graceful error handling if no GPU adapter exists in headless CI.

\- `crates/engine-protocol` (`#!\[forbid(unsafe\_code)]`)

&#x20; - Binary `engine-server` implementing newline-delimited JSON-RPC 2.0 + MCP-compatible tool definitions over `stdin`/`stdout`.

&#x20; - Required methods:

&#x20;   - `engine/info` (version, enabled features, available envs, schemas)

&#x20;   - `env/create` (`{ env\_type, seed, config }` -> `{ env\_id, obs\_spec, action\_spec }`)

&#x20;   - `env/reset` (`{ env\_id, seed? }` -> `{ tick, observation, world\_hash }`)

&#x20;   - `env/step` (`{ env\_id, action, ticks? }` -> `{ tick, observation, reward, terminated, truncated, world\_hash, events }`)

&#x20;   - `env/step\_batch` (vectorized batch step across multiple env IDs)

&#x20;   - `world/query` (structured filter by component/radius/entity\_id returning flat JSON entity snapshots)

&#x20;   - `world/hash` (current tick + canonical `blake3` hash)

&#x20;   - `snapshot/create` (`{ env\_id }` -> `{ snapshot\_id, tick, bytes, world\_hash }`)

&#x20;   - `snapshot/restore` (`{ env\_id, snapshot\_id }` -> `{ tick, world\_hash }`)

&#x20;   - `snapshot/fork` (`{ snapshot\_id }` -> `{ new\_env\_id, tick, world\_hash }`)

&#x20;   - `sensor/capture` (available when `vision-cpu` enabled; returns dimensions + base64 or downsampled depth/semantic summary)

&#x20;   - `env/metrics` (process RSS bytes, total steps, avg step microseconds)

\- `crates/engine-ffi` (`cdylib` + `rlib`; ONLY crate permitted to use `unsafe`)

&#x20; - C-ABI functions with `#\[no\_mangle] pub extern "C"`:

&#x20;   - `ai\_engine\_vec\_create(env\_type, num\_envs, master\_seed) -> \*mut VecHandle`

&#x20;   - `ai\_engine\_vec\_obs\_dim(handle) -> usize` / `ai\_engine\_vec\_action\_dim(handle) -> usize`

&#x20;   - `ai\_engine\_vec\_reset\_all(handle, out\_obs\_ptr, out\_obs\_len) -> i32`

&#x20;   - `ai\_engine\_vec\_step(handle, actions\_ptr, actions\_len, out\_obs\_ptr, out\_rewards\_ptr, out\_dones\_ptr) -> i32`

&#x20;   - `ai\_engine\_vec\_world\_hashes(handle, out\_hashes\_ptr, num\_envs) -> i32`

&#x20;   - `ai\_engine\_vec\_destroy(handle)`

&#x20; - Every `extern "C"` function MUST validate pointers/lengths, wrap execution in `std::panic::catch\_unwind`, return explicit integer error codes (`0` = OK, negative = error), expose `ai\_engine\_last\_error()`, and document every `unsafe` block with a `// SAFETY:` invariant.

&#x20; - Ship a generated/maintained C header (`crates/engine-ffi/include/ai\_engine.h`) and a Python `ctypes` smoke test (`scripts/test\_ffi.py`).

\- `crates/engine-bench`

&#x20; - Standalone release benchmark \& verifier binary measuring:

&#x20;   1. Real OS process RSS (Windows `GetProcessMemoryInfo` / Linux `/proc/self/status` `VmRSS` / macOS `mach\_task\_basic\_info` — zero fake numbers; if using a crate like `memory-stats` or minimal OS call, verify it reports real non-zero RSS).

&#x20;   2. Single-world RSS (100 bodies and 1,000 bodies).

&#x20;   3. 128-env and 256-env parallel `VecWorld` RSS and marginal KB per env.

&#x20;   4. Throughput: single-thread ticks/sec and multi-thread total env-steps/sec across `rayon` threads.

&#x20;   5. Snapshot latency (`create`, `restore`, `fork` p50/p95/p99 microseconds) and byte size.

&#x20;   6. Zero-leak / steady-state memory stability test (RSS delta over 10,000 ticks after 1,000-tick warmup).

&#x20;   7. Optional `vision-cpu` raycast frame latency (64x64 depth+semantic buffer).



\---



\## 4. Strict Engineering Invariants (Checked Continuously)



Record these in `INVARIANTS.md` and enforce them with tests and lints:



1\. \*\*Bit-Exact Determinism Invariants:\*\*

&#x20;  - \*\*No non-deterministic collections in simulation paths:\*\* Never iterate `std::collections::HashMap` or `HashSet` to mutate state, feed physics, emit events, or compute hashes. Use `BTreeMap`/`BTreeSet` or sorted `Vec` keyed by `EntityId`.

&#x20;  - \*\*No ambient nondeterminism:\*\* Simulation crates MUST NEVER read `SystemTime::now()`, `Instant::now()` (except telemetry outside sim logic), `rand::thread\_rng()`, or OS entropy during ticks.

&#x20;  - \*\*Canonical float hashing:\*\* Before feeding `f32`/`f64` into `blake3`, assert `!x.is\_nan() \&\& !x.is\_infinite()` and normalize `-0.0` to `+0.0` (`if x == 0.0 { 0.0 } else { x }`), then hash `.to\_le\_bytes()`.

&#x20;  - \*\*Fixed timestep only:\*\* `dt` is strictly constant per environment config (e.g., `1.0 / 60.0`); never scale physics by wall-clock elapsed time.

&#x20;  - \*\*Parallel invariance:\*\* `VecWorld` stepping `N` environments across `1` thread vs. `num\_cpus` threads MUST produce byte-identical `WorldHash` arrays for every environment on every tick.

2\. \*\*Error Handling \& Safety Invariants:\*\*

&#x20;  - Zero `.unwrap()`, `.expect()`, `todo!()`, `unimplemented!()`, or `dbg!()` in non-test library code (enforce via workspace Clippy lints: `unwrap\_used = "deny"`, `expect\_used = "deny"`, `todo = "deny"`, `unimplemented = "deny"` in `\[workspace.lints.clippy]`, allowing them only inside `#\[cfg(test)]`).

&#x20;  - All library errors use typed `thiserror` enums.

3\. \*\*Dependency Hygiene Invariant:\*\*

&#x20;  - Default headless dependency tree (`cargo tree -p engine-core -p engine-physics -p engine-snapshot -p engine-vec -p engine-envs -p engine-protocol`) MUST contain \*\*zero\*\* occurrences of: `winit`, `egui`, `eframe`, `wgpu`, `ash`, `vulkano`, `rodio`, `cpal`, `bevy\_render`, `bevy\_window`, `bevy\_ui`, `bevy\_audio`, `sdl2`, `glfw`.

4\. \*\*Memory Discipline Invariant:\*\*

&#x20;  - Preallocate observation/action/raycast scratch buffers outside the hot tick loop.

&#x20;  - Single headless 3D physics world (100 bodies) in `--release` MUST stay under \*\*32 MB total process RSS\*\* (target: under 20 MB).

&#x20;  - 10,000-tick steady-state run MUST show bounded, non-leaking RSS after warmup.



\---



\## 5. Phased Build Roadmap



Decompose these 9 phases into atomic, dependency-ordered tasks in `TASK\_BOARD.md`:



\- \*\*Phase 0 — Environment Audit \& Research Spikes:\*\* Tooling fingerprint, workspace skeleton with workspace lints, empirical ECS/Rapier/snapshot benchmarks, and `docs/RESEARCH\_ADR.md`.

\- \*\*Phase 1 — `engine-core`:\*\* Canonical `EntityId`, ECS wrapper, `SimClock`, `DeterministicRng`, canonical `WorldHash`, core `SimEnv` traits, and unit/determinism tests.

\- \*\*Phase 2 — `engine-physics`:\*\* Deterministic `rapier3d` wrapper, entity-handle sync, raycast/lidar/overlap queries, deterministic sorted contact events, and 1,000-tick reproducibility tests.

\- \*\*Phase 3 — `engine-snapshot`:\*\* Full-world binary snapshot + checksum verification, `SnapshotStore` (`create`/`restore`/`fork`), 500-tick -> snapshot -> 200-tick -> rollback -> replay bit-exact equivalence tests, and 8-way parallel fork isolation tests.

\- \*\*Phase 4 — `engine-envs`:\*\* Complete implementations of `physics\_arena\_3d` and `multi\_agent\_forage` with deterministic scripted-agent soak tests (1,000+ ticks each, NaN guards, reward/termination validation).

\- \*\*Phase 5 — `engine-vec`:\*\* `rayon`-backed `VecWorld<E>`, flat contiguous buffers, deterministic per-env seed derivation, auto-reset semantics, and 1-thread vs. multi-thread bit-exact parity tests.

\- \*\*Phase 6 — `engine-protocol` \& `engine-ffi`:\*\* JSON-RPC 2.0 / MCP stdio server + end-to-end subprocess integration test; `engine-ffi` C-ABI `cdylib` + `ai\_engine.h` + Rust FFI safety test + Python `ctypes` integration test (if `python3` is installed).

\- \*\*Phase 7 — `engine-vision` (Feature-Flagged):\*\* `vision-cpu` deterministic raycast depth/normal/semantic camera + tests; optional `vision-gpu` headless `wgpu` offscreen pipeline + feature-isolation compile checks confirming zero bleed into default build.

\- \*\*Phase 8 — `engine-bench`, Full Audits \& Final Docs:\*\* Release benchmark suite writing real measured numbers to `BENCHMARKS.md`, automated headless dependency hygiene check (`scripts/check\_headless\_deps.py` or `.sh` + Rust test), `docs/ARCHITECTURE.md`, and `README.md`.



\---



\## 6. Persistent State Files (Cross-Iteration Memory)



Maintain these files in the repository root so progress is 100% resumable across sessions or context resets:



1\. \*\*`TASK\_BOARD.md`\*\* — Exact format:

&#x20;  ```markdown

&#x20;  # Task Board

&#x20;  - \[x] P0.1 Environment audit \& Cargo workspace init | Verify: `cargo check --workspace`

&#x20;  - \[\~] P0.2 ECS spike (hecs vs bevy\_ecs) \& ADR-001 | Verify: `test -f docs/RESEARCH\_ADR.md`

&#x20;  - \[ ] P1.1 Canonical EntityId, SimClock \& DeterministicRng | Verify: `cargo test -p engine-core`

&#x20;  ```

&#x20;  Status legend: `\[ ]` Todo, `\[\~]` In Progress (max ONE at a time), `\[x]` Verified Done, `\[!]` Blocked.

2\. \*\*`WORKLOG.md`\*\* — Append-only per iteration:

&#x20;  ```markdown

&#x20;  ## \[YYYY-MM-DD HH:MM] Task <ID>: <Title>

&#x20;  - \*\*Files changed:\*\* ...

&#x20;  - \*\*Commands run \& exact results:\*\* ...

&#x20;  - \*\*Key metrics / decisions:\*\* ...

&#x20;  - \*\*Commit:\*\* `<short-sha>`

&#x20;  ```

3\. \*\*`INVARIANTS.md`\*\* — Live checklist of determinism, safety, memory, and dependency invariants with the exact test name enforcing each invariant.

4\. \*\*`BENCHMARKS.md`\*\* — Generated directly from real `--release` runs of `engine-bench` (include CPU model, OS, Rust version, git commit SHA, and exact numbers).

5\. \*\*`BLOCKERS.md`\*\* — Created ONLY if an external environment blocker makes forward progress impossible.



\---



\## 7. Meticulous Autonomous Execution Loop



On every iteration, execute Steps 1 through 8 in strict order:



\### Step 1: Orient \& Fingerprint

\- Read `TASK\_BOARD.md`, the last 50 lines of `WORKLOG.md`, and run `git status --short` and `git log -n 5 --oneline`.

\- If `TASK\_BOARD.md` does not exist yet:

&#x20; - Fingerprint the environment (`rustc --version`, `cargo --version`, OS/arch, logical CPU cores, total RAM, `python3 --version` if present).

&#x20; - Initialize git (`git init` if not already a repo) with a clean `.gitignore` (`/target`, `.agent\_logs/`, `\*.profraw`).

&#x20; - Create `TASK\_BOARD.md` (covering every phase from Phase 0 to Phase 8 in small atomic tasks, \~20–30 total tasks), `INVARIANTS.md`, and `WORKLOG.md`.

&#x20; - Commit the initial planning files (`chore(plan): initialize workspace roadmap and invariants`).



\### Step 2: Select Exactly One Atomic Task

\- If any prior build or test is currently failing, fixing it takes priority over starting new work.

\- Otherwise pick the first `\[ ]` task in `TASK\_BOARD.md` whose dependencies are `\[x]`, and mark it `\[\~]`.

\- Never work on multiple unrelated crates in a single iteration.



\### Step 3: Design-Before-Code Micro-Check

\- Before editing code, inspect the relevant existing files and verify:

&#x20; - Does this change preserve every invariant in Section 4 (no `HashMap` iteration in sim paths, no `unwrap()` in lib code, no banned dependencies, no `unsafe` outside `engine-ffi`)?

&#x20; - Are trait boundaries and serialization formats clean and minimal?



\### Step 4: Implement (Zero-Shortcut Standard)

\- Write complete, idiomatic, production-grade Rust.

\- \*\*Anti-Stubbing Rule:\*\* Never write fake physics, placeholder hashes, hardcoded RSS/FPS numbers, empty test bodies, or `#\[ignore]` on required tests.

\- Add unit and property/determinism tests alongside every new module.



\### Step 5: Multi-Layer Verification Gate

Run the task's verification command PLUS workspace hygiene checks:

1\. `cargo fmt --all -- --check` (run `cargo fmt --all` if formatting differs, then re-check).

2\. `cargo clippy --workspace --all-targets -- -D warnings`.

3\. `cargo test --workspace` (plus `--features vision-cpu` once Phase 7 starts).

4\. If dependencies changed in any `Cargo.toml`, run the headless dependency hygiene audit immediately.

\- \*\*Anti-Cheat Rule:\*\* Never weaken assertions, raise tolerances to mask nondeterminism, silence clippy with broad `#\[allow(...)]` unless narrowly justified with a comment, or delete failing tests.



\### Step 6: Failure Diagnosis \& 3-Strike Circuit Breaker

\- If verification fails, read the full compiler diagnostic or test stderr, identify the root cause, fix it, and re-run Step 5.

\- \*\*3-Strike Anti-Loop Rule:\*\* If the exact same compiler error, lifetime conflict, or test failure persists after 3 distinct fix attempts:

&#x20; 1. STOP applying incremental tweaks.

&#x20; 2. Re-read the crate's actual API/source in `\~/.cargo/registry/src/` (or docs) from first principles and write down why the current approach fails in `WORKLOG.md`.

&#x20; 3. Pivot to a cleaner alternative design (e.g., simplify ownership boundaries, split struct borrows, or adjust serialization layout).

\- \*\*External Blocker Rule:\*\* Only if progress is genuinely impossible due to missing system dependencies (e.g., no `rustc`, offline network with uncached crates, broken linker) after verifying workarounds, write full reproducible diagnostics to `BLOCKERS.md` and output on its own line:

&#x20; `<BLOCKED: concise one-line reason>`



\### Step 7: Checkpoint \& Commit

\- Only after Step 5 passes completely:

&#x20; 1. Update `TASK\_BOARD.md` (`\[\~]` -> `\[x]`).

&#x20; 2. Append the structured iteration record to `WORKLOG.md`.

&#x20; 3. Update `INVARIANTS.md` if new tests enforce invariants.

&#x20; 4. Verify `git status` contains no stray build artifacts or temp files.

&#x20; 5. Commit with a conventional commit message (`feat(physics): ...`, `test(snapshot): ...`, `docs(adr): ...`).



\### Step 8: Loop Transition

\- Check `LOOP\_MODE` from Section 0:

&#x20; - If `SINGLE\_STEP` and incomplete `\[ ]` tasks remain: output `<ITERATION\_COMPLETE>` and stop cleanly.

&#x20; - If `CONTINUOUS` and incomplete `\[ ]` tasks remain: proceed immediately to Step 1 for the next task without asking for permission or printing long prose updates.

&#x20; - Only when ZERO `\[ ]` and ZERO `\[\~]` tasks remain in `TASK\_BOARD.md`, proceed to Section 8.



\---



\## 8. Mandatory Final Verification Suite \& Exit Protocol



Before declaring completion, execute EVERY check below sequentially on the final committed tree and record all outputs in `WORKLOG.md`:



1\. `cargo fmt --all -- --check` -> exit 0

2\. `cargo clippy --workspace --all-targets -- -D warnings` -> exit 0

3\. `cargo clippy --workspace --all-targets --features vision-cpu -- -D warnings` -> exit 0

4\. `cargo test --workspace` -> 100% pass, 0 ignored required tests

5\. `cargo test --workspace --features vision-cpu` -> 100% pass

6\. If `vision-gpu` feature is implemented: `cargo check --workspace --features vision-gpu` -> exit 0

7\. Headless dependency audit confirms ZERO banned GUI/windowing/audio/render crates in default build

8\. Determinism audit confirms:

&#x20;  - 1,000-tick twin-world hash identity

&#x20;  - 500-tick + snapshot + 200-tick rollback/replay hash identity

&#x20;  - 8-way fork isolation

&#x20;  - `VecWorld` 1-thread vs. multi-thread hash identity

9\. End-to-end `engine-protocol` JSON-RPC subprocess test passes

10\. `engine-ffi` build + FFI consumer test passes (and `python3 scripts/test\_ffi.py` if `python3` is available)

11\. `cargo run --release -p engine-bench` runs to completion, verifies single-world RSS < 32 MB, verifies steady-state memory stability, and writes real measured outputs to `BENCHMARKS.md` and `README.md`

12\. `TASK\_BOARD.md` has every task marked `\[x]`, `BLOCKERS.md` does not exist, and `git status --porcelain` is completely empty



Only after ALL 12 gates pass on the final commit, print a concise final engineering summary containing the measured RSS, throughput, snapshot latency, and determinism verification results, followed on its own final line by:

<PROJECT\_COMPLETE>

