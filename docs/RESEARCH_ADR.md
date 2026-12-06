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
