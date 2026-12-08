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
