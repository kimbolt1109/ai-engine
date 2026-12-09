# Research ADRs

All numbers below were measured locally on the host recorded in
[`BENCHMARKS.md`](../BENCHMARKS.md) (Windows 10, x86_64, 8 logical cores,
rustc 1.95.0). Spike sources live under `spikes/` and are excluded from the
workspace.

## ADR-001 — ECS selection: `hecs` vs `bevy_ecs` vs custom typed maps

**Measurements (10,000 entities, release unless stated):**

| Option | Dependency-tree lines | Build cost | Iteration cost | Binary size |
|---|---:|---:|---:|---:|
| `hecs` | 6 | ~0.9 s incremental | 1.14 ns/entity | 198,144 B |
| `bevy_ecs` (`default-features = false`) | 92 | 46.2 s clean | 2.087 ns/entity | 380,416 B |
| custom `BTreeMap` per component | 0 | 719 ms `rustc` build of probe | 44.3 ns/entity | 163,328 B |

**Decision:** custom typed ECS.

**Why:** `hecs` is fastest and small, but it does not provide a stable,
serialization-ready entity order without archetype-aware reflection, and its
archetype iteration order is an implementation detail. This engine's primary
invariant is bit-exact snapshot/rollback and canonical hashing, not maximum ECS
throughput. Per-component `BTreeMap<EntityId, T>` gives exact, sorted iteration
and a direct canonical encoding with zero dependencies. The measured cost
(44.3 ns/entity) is irrelevant at the 100–1,000 body scale used by the
benchmarked worlds; a 1,000-entity sweep remains microseconds.

**Trade-off accepted:** slower component iteration and no automatic query
optimization. If later workloads need 100k+ entities, `hecs` remains the
documented upgrade path, with an explicit canonicalization layer.

## ADR-002 — Physics and determinism

**Versions resolved:** `rapier3d 0.36.1`, `parry3d 0.31.1`, `nalgebra 0.35.0`,
`glamx 0.3.1`, with `dim3, f32, std, enhanced-determinism, serde-serialize`.
`enhanced-determinism` is mandatory; without it Rapier may use nondeterministic
SIMD/reduction orders.

**Evidence:**
- `engine-physics::tests::twin_worlds_are_bit_identical_for_1000_ticks` passes.
- `engine-physics::tests::snapshot_rollback_replays_bit_exactly` passes.
- `engine-envs` twin-world tests pass for both environments.
- A sealed arena snapshot at tick 100 measured **19,509 bytes** (release).
- Snapshot create p50 **38.0 µs**, restore p50 **66.0 µs**, fork p50 **84.1 µs**
  on the arena (release, 200 iterations).

**Decision:** full Rapier world serialization with bincode; no descriptor
reconstruction. Rapier's broad phase is part of the serialized state, so a
restored world can raycast immediately.

**Constraint discovered:** calling `CollisionPipeline::detect_collisions`
before the first real step can leave Rapier's island manager with dynamic
bodies outside active islands, tripping a debug assertion on a later contact.
The engine therefore does not pre-sync queries via `detect_collisions`; raycasts
before the first tick use direct per-collider shape casts, and after the first
step the query pipeline is valid.

## ADR-003 — Snapshot and rollback strategy

Full binary snapshots were selected over structural cloning:

- **Serialized envelope:** exact, checksummable, transferable over stdin or the
  C ABI, versioned, and able to survive a process restart.
- **Measured in-memory cost:** 19.5 KB per arena snapshot; create/restore/fork
  p50 latencies of 38/66/84 µs. That is cheap enough for MCTS loops at this
  scale.
- **Clone alternative:** not implemented or benchmarked. A structural clone
  would likely be faster for in-memory branching, but it cannot cross a process
  boundary and would need a second, independently maintained correctness path.
  The store's `fork` provides in-process isolation with one code path.

**Decision:** every branch uses the serialized envelope. If profiling later
shows fork latency dominating, add an in-memory clone path behind the same
`Snapshotable` interface and prove hash equality against the envelope path.

**Amended by ADR-007 (P2-M2):** the in-memory clone path this decision
anticipated now exists. The envelope stays the only path that crosses process
boundaries and survives restarts, and it stays the reference the clone path is
proven equal to.

## ADR-004 — Agent interop: JSON-RPC/MCP vs C ABI

| Interface | Latency profile | Throughput profile | Best use |
|---|---|---|---|
| JSON-RPC over stdio | one parse + one write per call; measured step cost is dominated by the simulation (arena ≈ 19 µs/step at 52.7k ticks/s single-thread) | bounded by JSON encoding of observations/actions | LLM tool use, MCP clients, debugging, schema discovery |
| C ABI over contiguous `f32` | function call plus validation; no serialization | observation/action buffers are copied flat; suitable for millions of env-steps | Python/RL trainers, high-frequency loops |
| Shared memory | lowest latency | highest, but needs platform IPC and lifetime management | deliberately out of scope for the first release |

**Decision:** ship both JSON-RPC/MCP and a C ABI. Observation and action vectors
are flat and documented so the C ABI copies them directly. Shared memory is
not implemented; `VecWorld` inside the caller's process covers the same need
without an IPC protocol.

**Amendment (P2-M4, 2026-12-08): the MCP contract.** The JSON-RPC/MCP side is now
a typed contract rather than a pass-through:

- Hand-written Draft 2020-12 `inputSchema`/`outputSchema` for every tool
  (`crates/engine-protocol/src/tools.rs`), with no schema-generation dependency.
  `tools/list` is sent whole, so the schemas are budgeted to 16 KiB (24 KiB since the
  Phase 3 decision recorded in docs/ROADMAP.md; INVARIANTS.md I11); the output
  schemas therefore name the fields clients rely on and allow extras, and `until`
  is typed in full only in `env_step` (`env_step_batch` and `search_rollout` type
  its outline and the parsers check the rest). No input schema has a root
  `oneOf`/`anyOf`/`allOf`, because Anthropic's API rejects such a tool definition
  with a 400 that fails the whole request; the root-level exclusions live in the
  descriptions and the parsers, and `env_create` pairs `config` with `env_type`
  by parser. Schema validity is necessary, not sufficient (INVARIANTS.md I11).
- `tools/call` returns `structuredContent` and a matching text block; every failure
  after the tool name resolves is an `isError` result whose text is the JSON error
  object. Unknown tools remain JSON-RPC `-32602`.
- `initialize` negotiates within `{2025-06-18, 2025-11-25}` and answers
  `2025-11-25` otherwise. The 2026-07-28 revision is published on
  modelcontextprotocol.io (checked 2026-12-08; it describes stateless requests,
  `server/discover` and per-request `_meta`), so the server is dual-era: a request
  whose `params._meta` carries `io.modelcontextprotocol/protocolVersion` is served
  statelessly (`resultType`, caching hints, `-32022` for an unsupported version);
  everything else follows the handshake. Only the MCP-defined methods gain
  era-specific fields; engine methods are identical in both eras.
- The conformance script (`scripts/check_mcp_conformance.py`) is the guard against
  schema drift: a schema-driven generator, output validation, schema-invalid
  mutations, a drift table and a sweep that breaks a valid call of every tool one
  place at a time (the server must refuse each break except the documented
  leniencies) all run in CI against the default release server and a `vision-cpu`
  server.

## ADR-005 — Memory footprint vs Unreal Engine

| Unreal subsystem | Headless equivalent | Budget / status |
|---|---|---|
| Editor + Slate UI | omitted | 0 MB |
| UObject reflection + GC | typed ECS components, no reflection | 0 MB |
| Blueprints VM | Rust functions / JSON-RPC actions | 0 MB |
| Nanite + Lumen + texture streaming | omitted; optional raycast semantic camera | 0 MB default |
| Audio engine | omitted | 0 MB |
| Renderer + windowing | omitted; `vision-gpu` optional and not implemented | 0 MB default |
| World/physics | Rapier 3D + ECS | measured **5.14 MB RSS** for a 100-body world |
| 1,000 rigid bodies | same | measured **9.67 MB RSS** |
| 128 → 256 vectorized arena envs | Rayon worlds | 13.66 → 22.26 MB; **68.8 KB marginal/env** |
| Snapshot state | sealed bincode envelope | 19.5 KB per arena snapshot; 64-slot store ≈ 1.25 MB |

The measured 100-body process is far below the 32 MB gate and the 20 MB target.
The gap to Unreal is not a micro-optimization: it is the removal of every
human-facing subsystem from the default dependency graph.

**Verification:** `cargo run --release -p engine-bench` writes these numbers
from fresh OS processes; the 10,000-tick stability check measured a **0-byte**
RSS delta after warmup.

## ADR-006 — Cross-OS determinism lock: libm, exact pins, golden fixtures

**Status:** accepted (P1-M4, 2026-12-08). Extends ADR-002; invariants D12, D13
and P3 in `INVARIANTS.md`.

**Context.** ADR-002 made Rapier's `enhanced-determinism` mandatory, and Rapier
then computes its own trigonometry with the pure-Rust `libm` crate. The
environments and the camera still called `std` `sin`/`cos`/`atan2`/`tan`, which
resolve to the platform C runtime (MSVC CRT, glibc, ...) and are not guaranteed
to agree in the last bit across operating systems. A correctness audit measured
`std` and `libm` disagreeing on 16.13% of `atan2` inputs, and a 1-ULP change to
one action alters the world hash at tick 1. Rapier was a caret requirement
(`"0.36"`) although its bincode image is the physics snapshot format, and the
repository held zero golden constants, so cross-OS equality was an unchecked
assumption.

**Decision.**

1. **libm only.** `engine-core`, `engine-physics`, `engine-envs` and
   `engine-vision` call no `std` transcendental. They use `libm::sinf`,
   `cosf`, `atan2f` and `tanf`. The `hygiene.rs` source scan
   (`no_std_transcendentals_in_sim_paths`) and the workspace `clippy.toml`
   (`disallowed-methods` for every `f32::`/`f64::` transcendental) enforce it.
   Square roots are exempt because IEEE 754 requires them to be correctly
   rounded.
2. **Exact pins.** The workspace pins `rapier3d = "=0.36.1"`, `bincode =
   "=1.3.3"` and `libm = "=0.2.16"` (all already in `Cargo.lock`; no new crate).
   A `libm` point release may change a rounding, a `bincode` release may change
   the layout, so none of the three floats. The physics snapshot header
   (version 3) records the Rapier version; restoring a payload recorded under
   another version returns `PhysicsError::RapierVersionMismatch` before any
   state is touched. A Rapier upgrade needs a migration ADR, a snapshot version
   bump and a deliberate golden regeneration.
3. **Golden fixtures.** `crates/engine-envs/tests/golden.rs` pins the
   `WorldHash` and a BLAKE3 digest of the observation bytes (f32 little-endian)
   at ticks 0, 1, 100 and 1000 for seeds 1, 2 and 3 of both environments. The
   action table is integer-only (a splitmix64 mix mapped to multiples of 1/8,
   held for 20 ticks), so no floating-point library function can leak into the
   fixtures. One sealed snapshot per environment (seed 1, tick 100) is
   committed; the test decodes it, replays 900 ticks and must land on the
   committed tick-1000 values, and a freshly captured snapshot must equal the
   committed bytes. The same files run in the existing `ubuntu-latest` and
   `windows-latest` CI jobs with no `cfg(target_os)` branch
   (`hygiene.rs::golden_test_has_no_os_branches`).
4. **Regeneration policy.** Fixtures are never created or updated implicitly: a
   missing or stale fixture fails the test. They are rewritten only by
   `GOLDEN_REGEN=1 cargo test -p engine-envs --test golden`, and only when a
   change to the hash definition, observation layout, snapshot format, Rapier
   or `libm` is intended. The same commit must carry a WORKLOG entry naming the
   reason, a version bump where a format changed (`SNAPSHOT_VERSION`, env
   `PAYLOAD_VERSION` or the hash layout version) and a reviewer note. CI
   re-checks with `git diff --exit-code` that the tests left the fixture
   directory untouched, so a stray `GOLDEN_REGEN=1` cannot pass vacuously.
   Never regenerate to make a single OS green: a Windows/Ubuntu disagreement is
   a finding about the engine, not about the fixture (deeper reasoning, a
   `/deep-dive` candidate), and neither OS may be skipped.

**Evidence (Windows host).** The std-to-libm swap changes the arena trajectory
at tick 1, and reverting `util.rs` to `std` math makes
`golden_trajectories_match_fixtures` fail at `physics_arena_3d seed 1 tick 1`.
Fixtures generated twice are byte-identical, and a release build reproduces the
fixtures written by a debug build. Cross-OS equality is **unverified** until the
Ubuntu and Windows CI jobs both pass the same committed files.

**Consequences.** Rapier, `bincode` and `libm` upgrades are blocked until a
migration ADR exists. Later hash-definition changes (entity roles, collider
breadth, scene specs) must regenerate the fixtures deliberately. The `libm`
calls cost throughput; the milestone gates `st.arena.scripted.ticks_per_sec`
at 0.95x of the same-session pre-change run. The fixtures do not cover other
CPU architectures, and `-C target-cpu=native` stays out of scope because fused
multiply-add contraction could change trajectories. Rapier's private narrow-phase
caches remain unhashed (D11 gap); the committed-snapshot replay exercises them
indirectly.

**Amendment (P3-M2, 2026-12-09): first deliberate regeneration.** Entity roles are
now part of the hash definition (INVARIANTS.md D11), exactly the case the
Consequences paragraph above anticipated. Reviewer note for the one regeneration:

- Reason: every entity of both environments carries `envs::Role`, so the world
  encoding gained a column and `PAYLOAD_VERSION` went 2 -> 3. The role is hashed on
  purpose: it decides what `world/query`, `world/describe` and the spatial tools
  report, so two worlds that differ only in a role must not hash equal.
- Files rewritten by `GOLDEN_REGEN=1 cargo test -p engine-envs --test golden`
  (once): `trajectories.txt`, `physics_arena_3d_seed1_tick100.snap` (20,113 ->
  20,257 bytes) and `multi_agent_forage_seed1_tick100.snap` (23,035 -> 23,224
  bytes). Nothing else under the fixture directory exists.
- What did not move: in all 24 rows the environment, seed, tick, observation count
  and observation BLAKE3 are byte-identical to the old file; only the 24
  `world_hash` values differ. The observation layouts and the physics trajectories
  are therefore unchanged, and the regenerated file is a pure function of the new
  hash definition.
- The old version 2 snapshots are rejected with `snapshot envelope error: unsupported env payload version 2`
  (arena and forage alike) instead of being misread; there is no compatibility
  mode (pre-1.0, approved in docs/ROADMAP.md "Decisions taken").
- The FFI first hashes printed by `scripts/test_ffi.py` changed with it
  (`0x535ba4f3a14ccd97`, `0xf79c4735e934723b` -> `0x3f113f9f31c6d19a`,
  `0x244b66126728ab14`); the script hard-codes none of them.
- Cross-OS equality of the new fixtures is **unverified** until the Ubuntu and
  Windows CI jobs both pass the same committed files, as for the first set.

## ADR-007 — In-memory clone fork and on-demand hashing

**Status:** accepted for implementation by the orchestrator (P2-M2, 2026-12-08;
decide-and-flag, see `docs/ROADMAP.md` "Decisions taken"); owner sign-off
pending. Amends ADR-003; adds invariant D14 and extends D6, D8 and I6 in
`INVARIANTS.md`.

**Context.** ADR-003 chose envelope-only branching and sanctioned a clone path
"if profiling later shows fork latency dominating", on condition that hash
equality was proven. Branch search (P2-M3) forks an environment many times per
decision, and an arena tick costs about 18 us, so a 57 us fork (63 us before this
milestone) is three ticks of overhead per branch, while the canonical world hash
(6.8 us over 7,694 bytes since P1-M2) is about 40% of every tick even for
callers that never read it. Rapier's own `PhysicsWorld` does not derive `Clone`,
and `World` could only produce empty column clones.

**Decision.**

1. **A second, in-memory branch path** behind the same trait.
   `Snapshotable::fork_in_memory(&self)` and `restore_from(&mut self, &Self)` are
   provided methods that default to the envelope path, so an environment that
   never overrides them stays correct. `snapshot` therefore takes `&self`
   (it never mutated), which also lets one immutable root serve many threads.
   Arena and forage override both with a field-by-field copy: `World` through the
   new `ColumnAccess::clone_box` (components must be `Clone`, which `Component`
   already requires), `PhysicsWorld` through a `SimState` holding exactly the
   Rapier sets that bincode serializes (bodies, colliders, islands, broad
   phase, narrow phase, impulse and multibody joints, soft bodies, integration
   parameters, gravity) plus the entity records, and the clock, RNG, specs and
   buffers. The pipeline, collision pipeline and CCD solver are workspaces, not
   state, so a fork starts with fresh ones, exactly as a decode does. A fork
   carries no pending contact or environment events, again as a restore.
2. **Equivalence is a CI contract (D14).** Both paths must give the same
   `world_hash` and bitwise-equal observations at the fork point and the same
   rewards, flags, events, hashes and observation bits on each of the next 1,000
   ticks of the golden action table, for arena and forage, forked at ticks 0, 1 and
   100, through `from_snapshot`, `fork_in_memory`, an in-place `restore` into a
   used environment and `restore_from` into a used environment
   (`clone_fork_matches_envelope_fork`). A temporary mutation that replaced the
   copied narrow phase with an empty one passed the fork-point hash comparison (the
   narrow phase is not hashed, D11) and made the test fail on the first replayed
   tick (reward bits differ), so the replay does observe hidden-state drift. Rapier state that bincode drops but `Clone`
   keeps (workspaces and derived caches) is the residual risk; it is covered only
   by that equivalence over 1,000 ticks, not by the hash (D11 gap).
3. **Envelope fixes.** `AnyEnv::from_snapshot` verified the BLAKE3 checksum twice
   (once to read the tag, once in the environment); it now opens the envelope
   once and passes it on. Environment `restore` stays transactional (decode,
   validate and hash-check into a detached environment, then install), and
   `PhysicsWorld::restore` moves the decoded sets into the existing Rapier world
   so the pipeline and CCD workspaces survive; the CCD fixed-target cache is
   invalidated because the colliders changed. `restore_from` replaces the
   pipeline when the installed state contains joints, because Rapier memoizes
   joint selection against a pipeline-owned buffer and a cloned memo would trust
   a buffer another world filled.
4. **`HashPolicy { EveryTick (default), OnDemand }` and `SimEnv::advance`.**
   `advance` runs the identical tick and returns an `AdvanceOutcome`, which has
   no hash field, so a caller that skipped the hash cannot read a stale one.
   `step` is `advance` plus the hash. `VecWorld::set_hash_policy(OnDemand)` makes
   steps skip the per-tick hash (an auto-reset still computes the one hash
   `reset` returns, which is discarded); `world_hashes()` is then empty (never stale) until
   `compute_world_hashes(&mut self)` derives the hashes from the current state
   (in parallel on the world's pool, independent of the thread count), and
   switching back to `EveryTick` refreshes them. The same rule covers every
   other way an environment can change without its hash being refreshed: a
   failed step or reset, and a mutable borrow through `env_mut` / `envs_mut`,
   leave `world_hashes()` empty under either policy until
   `compute_world_hashes()` runs. The protocol's multi-tick
   `env/step` advances every tick without hashing and hashes the final state
   once. `OnDemand` is opt-in for `VecWorld` and search and is never the policy
   behind the protocol's `world_hash` field.

**Evidence (Windows host, release build, same-session ratios).** Uncontended
snapshot run (max host load 16%): `snapshot.arena.clone_fork_us` 10.3 us against
`fork_us` 57.1 us, ratio **0.180** (target <= 0.35; the envelope fork was 63.5 us
before the single checksum). `st.arena.zero.ondemand` 98.8k against
`st.arena.zero` 57.6k ticks/s, ratio **1.715** (target >= 1.12; uncontended gate
PASS). First tick after a restore against the steady tick: envelope restore
**1.183** (was 1.263 in the same session; target <= 1.10, **not met**), in-memory
`restore_from` **1.089** (1.098-1.104 on contended runs). The envelope figure is
not closed by workspace reuse: Rapier's persistent-island `bootstrapped` flag and
the solver contact graph are serialized (no `serde(skip)` in rapier3d-0.36.1), so
they are not rebuilt; what bincode drops are workspaces and per-step buffers, worth
about 0.3-0.4 us of the roughly 3 us extra first tick. The larger share (about
0.7-1.0 us) is the cache and allocator footprint of decoding the envelope (verify,
copy, decode, hash check): a decode followed by a restore that carries every cache
still measures 1.24-1.29 at the environment level (WORKLOG P2-M2 follow-up).

**Consequences.** Two correctness paths exist and can drift; D14's equivalence
test runs on every change and must be extended for every new environment, joint
type or Rapier cache that bincode omits. Rapier upgrades must re-prove D14 as
well as regenerate goldens (ADR-006). A clone fork cannot leave the process, so
protocol snapshots (`snapshot/create`, `snapshot/fork`) keep using the envelope.
`Snapshotable::snapshot` and the provided methods are the only trait API change;
the hash definition, snapshot bytes and goldens are unchanged.

## ADR-008 — Open env registry, object-safe DynEnv and a shared SimCore

**Context.** `Snapshotable: Sized` (engine-core `env.rs`) made trait objects
impossible (`E0038`): every env had to be enumerated somewhere, so `AnyEnv`
was a closed two-variant enum with 30 `match` dispatch sites in
`engine-envs/src/lib.rs` alone, construction was hand-wired in the protocol
server, the FFI (`EnvConfig::build`) and the bench, and adding an env meant
editing matches in several crates. Arena and forage also duplicated their
snapshot payload, restore, fork and hash mechanics (~250 lines structurally
identical), and their JSON configs were parsed by hand-rolled walkers whose
range checks duplicated each config's `validate`.

**Decision.**

1. **Object-safe `DynEnv` (engine-core).** A blanket impl gives every
   `SimEnv + Sync + 'static` type the object-safe surface (the `SimEnv`
   methods plus `snapshot`/`restore`, `fork_box`, `restore_from_dyn`,
   `as_any` for downcasting). `Box<dyn DynEnv>` itself implements
   `SimEnv`/`Snapshotable` by delegation, so `VecWorld<Box<dyn DynEnv>>` and
   the branch runner work unchanged; its `from_snapshot` is a typed error
   because a boxed env can only be rebuilt by its factory. `fork_box` uses
   the concrete in-memory fork, and the blanket `restore_from_dyn` downcasts
   same-type sources to the concrete `restore_from` (no envelope round trip,
   preserving the zero-envelope-open in-memory path pinned by tests).
2. **`EnvFactory` + `Registry` (engine-envs).** A factory is
   `{name, describe, create(&Value), restore(&[u8]), restore_opened}` — the
   brief's four fields plus `restore_opened`, which exists so registry
   restore keeps the verify-the-envelope-exactly-once property: the registry
   opens the envelope, peeks the payload's string tag, and hands the opened
   envelope to the factory. Factories are kept in registration order in a
   `Vec` (deterministic; built-ins first); duplicate registration is an
   error. The process-wide `default_registry()` holds the two built-ins.
   Registry-restorable snapshot payloads must start with the shared header
   (payload version byte + env tag string), then the env's own body.
3. **`SimCore` (engine-envs `core.rs`).** The shared world/physics/clock/RNG/
   done/config-hash state and the payload seal/decode/install/fork/restore
   mechanics move here, with `build_room`, `spawn_agent_capsule`,
   `collect_descriptions`, a config binary-codec macro and shared `SimEnv`
   getters. Arena and forage keep scene, observation, action and reward
   logic. Combined `arena.rs`+`forage.rs` drops from 3,044 to 2,728 lines.
4. **Payload v4, frozen hash layout.** The payload env tag becomes a string
   (the registry name), version 3 -> 4. The world hash deliberately does
   not follow: it still writes the v3 layout byte and the u8 hash tag, so
   every world hash and observation digest is unchanged and
   `trajectories.txt` stays byte-identical. Only the two sealed snapshot
   fixtures regenerate (arena 20,257 -> 20,276 bytes, forage 23,224 ->
   23,245), once, under ADR-006. Older payloads are rejected by name.
5. **Serde configs.** `ArenaConfig`/`ForageConfig` derive
   `Serialize`/`Deserialize` (`deny_unknown_fields`, struct defaults).
   Unknown keys are still listed with the same error data before parsing,
   integral floats for integer fields are normalized to integers first, and
   ranges/cross-field rules stay in `validate`. The protocol's hand-rolled
   config parsers are deleted; construction everywhere goes through the
   registry (`EngineServer` holds one, `register_env` adds third-party
   factories; the FFI builds via `EnvConfig::build` into the default
   registry; the bench's `dyn64` workload creates through a registry).

**Evidence (Windows, this host).** `tests/registry.rs`: a third-party
`CountingEnv` defined in the test file (59 lines, struct through its
`Snapshotable` impl) registers with one call and is creatable through
`EngineServer::handle_line` `env/create`, `Registry::create` and
`VecWorld<Box<dyn DynEnv>>`; `registry_snapshot_round_trip` restores
arena, forage and the probe env through the string tag with equal hashes.
`grep -c "match "` on `engine-envs/src/lib.rs` is 2 (`EnvKind::parse`/`label`;
the `AnyEnv` enum and its dispatch matches are gone — `AnyEnv` is now a
wrapper over `Box<dyn DynEnv>`). Golden trajectories pass unchanged before
and after the one snapshot-fixture regeneration. Same-run bench
(`engine-bench --child dyn64`, release, 64 envs, 4 threads, median of 3):
concrete 41,745 env-steps/s, boxed 48,128, ratio **1.153** on the final tree (a first run on this host gave 94,241 vs 94,960, ratio 1.008; target >= 0.97).
Verify-once restore tests still pass (envelope opened exactly once on
`from_snapshot`/`restore`, zero times on the in-memory paths).

**Consequences.** Third-party envs implement only `SimEnv`/`Snapshotable`
(the blanket impl boxes them) and register one factory; to be
registry-restorable their sealed payload must carry the shared
version+tag header. `VecWorld<Box<dyn DynEnv>>::restore_env` cannot rebuild
a boxed env from bytes (no factory in scope in engine-vec) and returns the
typed `from_snapshot` error — use a concrete `E`, the `AnyEnv` wrapper
(default registry), or `Registry::restore`. Snapshot payloads from v3 and
earlier are rejected (pre-1.0, documented). Mistyped config fields now
report serde's message (`invalid config: ...`) instead of the hand-rolled
`key must be ...` text; unknown-key and validation errors keep their
structured data. No existing ADR is reversed; ADR-003's envelope and
ADR-007's two branch paths are unchanged in behaviour.

## ADR-009 — SceneSpec v1: worlds as data, proven against the arena oracle

**Context.** After P4-M1, new env *types* register in one line, but a new
*task* still needed a new Rust env. The roadmap's generality goal is tasks
as data: a hashed JSON spec that builds a generic env, with the
hand-written arena as a bit-exact oracle so the generic machinery cannot
drift from the proven behaviour.

**Decision.**

1. **Closed term set, no expression language.** `SceneSpec`
   (`ai-engine/scene@1`, `deny_unknown_fields` everywhere) composes a room,
   agents (shape/spawn/controller), spawners (fixed, uniform-box and
   rejection placement with origin/occupied avoidance and spiral/point
   fallbacks, size draws), observations (lidar rings, ego pose, linvel,
   yaw sin/cos, angular-velocity axis, relative vector), rewards
   (distance potential, per-tick, contact penalty, reach bonus) and
   terminations (within-distance, tick limit, below height). Anything
   outside the set is a serde parse error, not a new feature.
2. **Validation with JSON pointers.** `engine-scene::validate` bounds
   every numeric leaf and checks cross-references (room vs agent radius,
   marker radii, target roles, spawner-name uniqueness). Rejections carry
   the exact pointer (`/spawners/1/placement/attempts`).
3. **Canonical spec hash in the world hash (D16).** `canonical.rs` encodes
   every field in declaration order; the hash occupies the `SimCore`
   config-hash slot, so any numeric leaf change — 1 ULP included — changes
   the reset world hash. Spec bytes (JSON) are embedded in the snapshot
   payload header under a `scene:<name>` tag, making snapshots
   self-describing and restorable without external state.
4. **Parity is the acceptance test.** `SceneEnv` mirrors the arena's build
   operation for operation (entity allocation, Rapier insertion, RNG draw
   order including fallbacks, float op order, component names/encodings
   reused from the arena types). The parity test compares observation
   bits, reward bits, flags, events and the physics digest on every tick
   for seeds 0..64 x 900 ticks and is never loosened.
5. **Protocol surface.** `env/create {scene}` (exclusive with
   `env_type`/`config`, enforced by the parser — the schema cannot state
   it at the root), `scene/validate` (answers `valid` + pointer errors as
   data; malformed objects are `valid: false`, non-objects stay protocol
   errors) and `scene/schema` (the checked-in `scene.schema.json`, kept
   honest by a cross-check test). Scene snapshots restore through a
   `scene:`-tag fallback in the server (`restore_any`); named env types
   still restore through the registry. Scenes are data, not registry
   types, so the registry itself is unchanged by this milestone
   (`crates/engine-envs/src/lib.rs` gained only the stage-1 visibility
   widening `pub mod core`/`pub mod util` that the new crate needs).
6. **Perf guards.** Buffers are preallocated at construction (parsing the
   spec once, never per reset); the counting-allocator test asserts
   `SceneEnv(arena)` allocates no more per tick than `PhysicsArena`
   (measured identical: 5.778 scripted / 5.000 zero per tick in release,
   budget 9). The same-run bench (`--child scene_bench`): ticks ratio
   1.045-1.104 (two runs), reset ratio 0.58-0.75, KB/env ratio 1.06 —
   targets >= 0.90 / <= 1.2 / <= 1.10 all met. Spawner counts are bounded
   ([1, 4096], 100,000 total spawns) so fuzzed specs error instead of
   hanging a reset.

**Evidence.** Parity: 57,600 ticks bit-identical (first run, unloosed).
Leaf hashing: 87 canonical numeric leaves / 80 JSON leaves all change
the hash. Validation: 32 mutated specs rejected at exact pointers.
Mutation fuzz: 10,000 deterministic mutations, 0 panics (8,373 rejected,
1,627 ran 100 finite ticks). Protocol: `new_env_from_json_only` runs
push_box to 1,000 executed ticks twin-identically (20 batches of 50) and
a scene snapshot fork restores hash-equal. Conformance: 28 tools
(29 vision-cpu), 2,994 checks, drift 25/116/13/37, sweep lenient set
unchanged at 14 (24); `tools/list` fits the 24,576 cap in both eras and
builds (vision-cpu stateless headroom 191 bytes after trimming tool
description text only — no schema constraint was dropped).

**Consequences.** New tasks are JSON files (`scenes/*.scene.json`) until
they outgrow the closed term set; growing the set is a format decision
(a new `scene@2`), not an additive tweak, because the canonical hash
covers every leaf. `PhysicsArena` stays the reference oracle and the
golden fixtures are untouched by this milestone. Scene snapshots are
only restorable through `SceneEnv` loading (registry restore alone
cannot know a scene), which the protocol's `restore_any` handles.
Previous-distance state for reward terms beyond the first potential
term is not persisted in snapshots (it re-derives from current distance
on load); the arena's single-term case is exact.

## ADR-010 — Kinematic bodies, new shapes, removal and collision groups (P4-M3 PR-a)

**Context.** P4-M2's scene system can only place the three v1 shapes and
fixed/dynamic bodies. Game-like tasks need cylinders, convex hulls,
heightfields and half-spaces; kinematic bodies for scripted movers
(platforms, doors driven kinematically before joints arrive in PR-b);
body removal for spawning/despawning tasks; and collision groups for
layered interaction filtering. The physics doc comment said kinematic
bodies were "intentionally unsupported" — this ADR reverses that stance
for kinematic position and velocity bodies. Sleeping stays disabled
everywhere, and no `PhysicsPipeline` is ever shared across worlds.

**Decision.**

1. **Shapes.** `ColliderShape` gains `Cylinder` (Y-axis, positive
   half-height/radius), `ConvexHull` (4..=65,536 finite vertices spanning
   a non-degenerate volume), `Heightfield` (at least 2x2 finite heights
   in parry `Array2` column-major order, positive cell size) and
   `HalfSpace` (finite non-zero normal, canonicalised to unit length at
   insert). All validation happens *before* any parry constructor runs:
   parry constructors assert their preconditions, and degenerate input
   (collinear/coplanar hulls, NaN, mismatched heightfield lengths) is a
   typed `InvalidShape` error, never a panic. Insert canonicalises the
   stored shape (hull points as parry stored them, half-space normal
   normalised) so records, hashes and snapshot rebuilds agree byte for
   byte. Direct (pre-first-step) raycasts dispatch to the new shapes too.
2. **Hash extension without moving existing hashes.** Existing shape tags
   0/1/2 and their encodings are untouched; new shapes append tags 3-6.
   Collision groups were already hashed from the live collider, so they
   needed no layout change. Kinematic-position bodies append one
   extension block (marker + next-pose floats) that only those bodies
   write. Result: arenas/forages (default groups, fixed/dynamic, v1
   shapes) hash identically and the golden fixtures did not move — no
   regeneration and no snapshot-version bump in this PR (rapier's own
   bincode carries the new shapes/groups/kinematic types at the same
   pinned rapier version). PR-b (joints) may still need its one bump.
3. **Kinematic bodies.** `BodyKind::KinematicPosition` /
   `KinematicVelocity` map to rapier's builders. Position bodies follow
   `set_kinematic_position` targets (validated finite; wrong-kind calls
   error); velocity bodies follow their linvel/angvel through the
   existing setters. Snapshot rebuild maps `RigidBodyType` back
   (soft-frame bodies in crafted snapshots are rejected by name).
4. **Removal.** `remove_body` removes the body through rapier's sets
   (attached colliders included), clears its pending contact events and
   retires the `EntityId` for the episode (`PhysicsWorld.removed`):
   reinsertion is an error, duplicates were already errors. Canonical
   `BTreeMap` record order is the only iteration order; rapier handle
   reuse is invisible. The removed set is not persisted in snapshot
   bytes (a restore rewinds the episode timeline, consistently for all
   state).
5. **Collision groups.** `BodyDesc.groups: CollisionGroups{memberships,
   filter}` (u32 bitmasks, `And` test mode, default ALL) applied at
   insert and already covered by the hash via the live collider.

**Evidence.** New tests: shape raycasts (direct + BVH paths) and snapshot
round trips for all four shapes; 16 degenerate-shape rejections with no
panics; kinematic position/velocity motion, 1-ULP target hash change,
wrong-kind setter rejection; `remove_body_is_canonical` (twin worlds,
500 ticks after removing 5 of 20 bodies, identical hashes, removed ids
never raycastable or reusable); collision-group filtering (0 contacts
for non-interacting groups over 120 ticks, groups hashed). Golden
fixtures pass byte-identical (trajectories and both sealed snapshots),
proving the hash extension left existing layouts untouched. Arena
single-thread throughput interleaved same-session vs the pre-PR commit:
scripted 36,306 / 31,149 (current) vs 31,949 (baseline) ticks/s — parity
within host-load noise (target >= 0.97x), no tick-path regression.

**Consequences.** `BodyDesc`/`BodyInfo`/`ColliderShape` are no longer
`Copy` (hull/heightfield data is owned). SceneSpec shapes are unchanged
in this PR (physics-level shapes only; scene terms for the new shapes
are a later format decision). Kinematic bodies are the building block
PR-b's joints and PR-c's world edits stand on; edits made through
future protocol tools will need the same validation-before-parry rule.

**PR-b addendum (compounds and impulse joints).** Multi-collider bodies
arrive as `BodyDesc.colliders` (empty = the single-collider wrapper): each
collider carries its own shape, local pose, material, sensor flag,
semantic and collision groups, validated and built before the body is
inserted so a bad collider cannot orphan a body. Records store every
collider's canonical shape; the hash writes the primary collider exactly
as before and appends an extension block (marker 0xE2) only for bodies
with more than one collider. Impulse joints (`JointId`, session-local)
cover fixed/revolute/prismatic/spherical/spring with PD position motors
and limits on the revolute/prismatic axes; descs are validated (finite
anchors/axes/params, motor/limits only where rapier motors exist,
stiffness/damping/max_force nonnegative, spring rest/stiffness
positive) and *canonicalised from the live `GenericJoint` data* at insert
(anchors from frames, axis from `local_axis1`, motor/limits from their
axis slots), which is what makes snapshot rebuilds hash-identical
without a payload format change: rapier's bincode already carries the
joint sets, joint records rebuild by extracting the same canonical descs
(sorting by the hash key to assign ids), and the hash (marker 0xE3, only
when joints exist) sorts by that same key. Worlds with no compounds and
no joints hash byte-identically to PR-a, so no golden regeneration and
no snapshot bump were needed in PR-b either. The physics module split
remains deferred (compounds/joints landed in the single file behind the
same wrapper API).

**PR-c addendum (sensor force summaries and runtime edits).** Contact
forces are opt-in per world (`set_contact_force_events`): enabling sets
rapier's `CONTACT_FORCE_EVENTS` active event (threshold included) on
every collider, and each step then reports a canonical summary - raw
rapier reports sorted by entity pair and summed per pair - through
`contact_force_summary()`. Disabled worlds collect nothing and their
hashes/snapshots are byte-identical to PR-b (the opt-in writes hash
extension 0xE4 only while enabled). Runtime edits go through recorded
physics APIs (`insert_body_edit`, `remove_body_edit`, `set_body_edit`,
`apply_impulse_edit`): each appends a canonical encoding of the edit
(spawn desc / entity / present set-fields with the normalised rotation
actually applied / impulses) to an in-world digest that the hash covers
(extension 0xE5, only when non-empty) and that snapshots append as
presence-gated trailing bytes after the rapier payload, so payloads
written before PR-c still decode and unedited snapshots are unchanged -
no version bump and no golden regeneration in PR-c either. Only
protocol edits are recorded: the `SimEnv` edit surface
(`spawn_body`/`despawn_body`/`set_body`/`apply_body_impulse`, default
"unsupported") is implemented once in `SimCore` for arena, forage and
scene envs, while env-internal teleports, respawns and action forces
keep using the unrecorded physics calls. Traces record each successful
edit with its full arguments and replay it through the same strict
parsers, which is what makes an edited session verify bit-exactly.
