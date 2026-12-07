# Architecture

## Shape of the system

```text
                 ┌─────────────────────────────────────────────┐
 tool agents ──► │ engine-protocol  (JSON-RPC 2.0 / MCP stdio) │
 RL trainers ──► │ engine-ffi       (C ABI, contig. f32 slices) │
 Rust apps ────► │ engine-vec       (rayon VecWorld<E>)         │
                 └──────────────────────┬──────────────────────┘
                                        │ SimEnv / Snapshotable
                 ┌──────────────────────▼──────────────────────┐
                 │ engine-envs   arena / forage                │
                 │ engine-snapshot  envelope + store           │
                 │ engine-physics   rapier3d wrapper           │
                 │ engine-core      ECS, clock, RNG, hashing   │
                 └─────────────────────────────────────────────┘
                 engine-vision: optional raycast camera
```

Dependencies point downward only. `engine-core` has no Rapier dependency;
`engine-physics` depends on Rapier and core; environments compose both; the
protocol, FFI and vectorizer sit on top. `engine-vision` reads a `PhysicsWorld`
and is compiled only with `vision-cpu`.

## Entity model

`EntityId(u64)` is a monotonic, never-zero identifier. The ECS is deliberately
small: each registered component type owns a `BTreeMap<EntityId, T>`, so
iteration is deterministic and snapshots are exact. There is no reflection, no
GC and no pointer identity. `World::encode` writes each component column in
entity order, with the columns themselves ordered by component name, through
`CanonicalWriter`; `World::decode` is transactional and rejects orphan or
unknown components.

`PhysicsWorld` mirrors each entity's single body and collider. Rapier
`user_data` packs `entity_raw | (semantic << 64)`, so query results map back to
entities without handle tables. Bodies are explicitly non-sleeping to avoid a
second, hard-to-snapshot activity state.

## Tick pipeline

One environment tick:

1. `SimEnv::step` validates the action against `ActionSpec` (finite values and
   clamping), applies forces/torques.
2. `PhysicsWorld::step` advances Rapier by exactly the configured `dt`.
3. Contacts are collected, mapped to entities, sorted and deduplicated by
   `(EntityId, EntityId)`.
4. Environment logic reads body state, updates gameplay components, computes
   rewards and termination.
5. Observations are written into a preallocated flat `Vec<f32>`.
6. The clock advances and `world_hash` is recomputed from canonical bytes.

No step allocates per-tick Rayon pools, observation vectors or ray directions;
these live in the environment and are filled in place.

## Snapshot format

`WorldSnapshot` is a sealed envelope:

```text
magic "AIENGSNP" | version u16 | tick u64 | world_hash[32] |
payload_len u32 | payload | blake3 checksum[32]
```

The payload is the environment tag, config, clock, RNG state, canonical ECS
bytes, bincode Rapier bytes and small extra fields (`done`). Decoding verifies
magic, version, length and checksum before exposing bytes. The physics world's
broad phase is part of the bincode image, so a restored world can raycast
immediately without re-running collision detection.

`SnapshotStore` is a bounded FIFO with monotonically increasing ids; eviction is
explicit and `fork_payload` clones the envelope for an independent world.

## Determinism

- `SimClock` rejects non-finite or non-positive `dt` and never reads the clock.
- `DeterministicRng` is ChaCha8 seeded through BLAKE3; its full state is
  serialized into snapshots.
- `CanonicalHasher` rejects NaN/infinity and normalises `-0.0`.
- Environments and `VecWorld` never iterate hash collections.
- `VecWorld` derives each child seed from
  `BLAKE3(master_seed ‖ env_index ‖ episode_count)`, so thread scheduling is
  irrelevant. The sequential and parallel paths share `step_one`.

## Concurrency

`VecWorld<E: SimEnv + Send>` owns one Rayon thread pool and steps environments
through nested `par_iter` zips over preallocated flat buffers. Episodes that end
are reset inside their own slot with the next derived seed, preserving the final
observation for training. A one-thread configuration bypasses Rayon entirely.

## Protocol

`engine-server` reads one JSON object per line and writes one response per line
(no batch framing beyond `env/step_batch`). Requests are handled synchronously
on one thread; environments are independent, so parallelism is available
through `VecWorld` or multiple server processes. Errors use JSON-RPC codes plus
engine-specific codes (`-32001` feature disabled, `-32002` unknown env, `-32003`
unknown snapshot). MCP `tools/list` exposes the same surface as tool calls.

## FFI

`engine-ffi` is the only crate allowed to use `unsafe`. It exposes an opaque
`VecHandle`, validates every pointer and length, wraps every call in
`catch_unwind`, returns `0`/negative codes, and keeps a thread-local error
string. Observation and action buffers are contiguous `f32` slices so Python
and RL trainers avoid JSON overhead.

## Release benchmark harness

`engine-bench` runs suites in fresh child processes and aggregates repeated
measurements into the `engine-bench/v2` JSON report. Its optional parent flags
are `--reps N` (1 through 100, default 5), `--suite S` (`throughput`, `snapshot`,
`memory`, `vision`, or the default `all`), `--json PATH`, `--no-write`, and
`--help`/`-h`. Flags can appear in any order. Invalid arguments print an error
and usage, then exit 2 before running a workload. The private `--child` protocol
prints one JSON object to stdout.

The parent runs every selected suite for rep 1 before starting rep 2, and so on.
Fixed seeds repeat the same workloads; each memory scenario has its own fresh
child in every rep so allocator history cannot carry across RSS readings.
The throughput suite contains:

- Four `st.<env>.<action>.ticks_per_sec` metrics: `arena` and `forage`, each
  with `zero` and `scripted` actions, using `VecWorld` with one environment and
  one thread. Each warms up for 300 ticks and times exactly 3,000 ticks with one
  timer pair. Scripted actions use a fixed 64-row flat table built before
  warmup from bounded constants, with no RNG or allocation in the table lookup.
- Twenty-four `vec.<env>.zero.e<num_envs>.t<threads>.env_steps_per_sec` metrics:
  both environments, 64/256/1,024 environments, and 1/2/4/8 threads. Each warms
  up for 10 ticks, then measures `max(16, 32768 / num_envs)` ticks. Eight threads
  are used even on hosts with fewer logical CPUs.
- `micro.hash.arena_us` and `micro.lidar16.arena_us`: mean microseconds over
  2,000 calls on an arena after 100 zero-action ticks. The lidar uses the arena
  observation's two rings of eight directions and agent position plus
  `[0, 0.25, 0]`, with directions and output preallocated outside timing.

The `snapshot` suite uses the existing arena setup (seed 42, 100 ticks with
`[0.1, 0.0, 0.05]`) and 200 inner timings per rep. Each operation's inner median
is one sample of `snapshot.arena.<create|restore|fork>_us`; its inner p99 is one
sample of the corresponding `snapshot.arena.<operation>_p99_us` metric.
`snapshot.arena.bytes` reports sealed snapshot size. The `memory` suite reports
`memory.single100.rss_mb`, `memory.single1000.rss_mb`, `memory.vec128.rss_mb`,
`memory.vec256.rss_mb`, `memory.marginal_kb_per_env` (the same rep's
`(vec256_bytes - vec128_bytes) / 128 / 1024`), and
`memory.stability.delta_bytes` (10,000 ticks after a
1,000-tick warmup). Historical MB/KB labels use binary divisors: 1,048,576 and
1,024 bytes. The `vision` suite resets arena with seed 5, advances 100 zero-action
ticks, then measures the mean of 20 64x64 captures after three warmup captures
as `vision.arena.frame_us` (60-degree vertical FOV, 50 m range, pitch 0.3).
Without `vision-cpu`, it records the skip reason
`build with --features vision-cpu` and emits no vision metric.

Metric maps use `BTreeMap` for canonical JSON key order. Every metric carries
all rep samples, `unit`, `better` (`higher` for throughput, `lower` for latency,
size and memory), and p10/median/p90. Units are ticks/s, env-steps/s,
microseconds, bytes, MB, or KB/env as indicated by the metric name.
Percentiles interpolate at
`pos = (n - 1) * q` between the values at floor/ceil ranks; one sample yields
that value. Spread is `p90 / p10 - 1` for positive p10. For p10 <= 0 it is zero
when p90 equals p10 and JSON null otherwise. Snapshot metrics therefore report
percentiles across rep medians or rep p99s, rather than pooling inner timings.

Whole-system CPU load is sampled before rep 1 and after every rep, while no
benchmark child runs. Windows invokes `powershell.exe -NoProfile
-NonInteractive -Command` with `Get-Counter` for
`\Processor(_Total)\% Processor Time` at a one-second interval; failure falls
back to the average `Win32_Processor.LoadPercentage` from `Get-CimInstance`.
The method used is recorded. Linux reports `/proc/loadavg`'s one-minute value
as `loadavg_1m` and its percentage of logical CPUs, but determines contention
from a one-second `/proc/stat` busy-time delta (`busy = total - idle - iowait`).
The load average
contains the benchmark's just-finished work, so using it as the contention
signal would falsely flag Linux runs. The host block records logical CPU count.
Load samples carry labels such as `before_rep_1` and `after_rep_1`; the load
block records the method, samples, threshold (25.0 percent), and maximum CPU
percentage. Any sample above 25.0 percent sets `contended: true`. Unsupported
platforms or failure of every sample record `available: false` with error text
and conservatively mark the run contended. Contention does not change the
benchmark's exit code. Memory checks must hold in every rep: 100-body RSS below
32 MB, absolute stability delta below 4 MiB, and all RSS readings nonzero.
The harness exits 1 if a check fails, otherwise 0.

`--json PATH` writes the full pretty-printed report and creates parent
directories. `--no-write` writes only that requested JSON path. A normal
`--suite all` run regenerates `BENCHMARKS.md` and the marked README benchmark
section from the same report; a partial suite leaves those docs untouched and
prints that they were not written. The report includes the 24-cell grid,
checks, skipped suites, host/toolchain/commit/profile, and load evidence.
`bench/baseline.json` is a measured, report-only reference, not a CI performance
threshold. Scripted-action baselines must be recorded again after P1-M2 changes
the dynamics.

The stdlib-only Python gate compares medians with `--compare A.json B.json
--metric M --max-delta D`, or accepts positional `RUN.json` or `--run RUN.json`
with repeatable absolute `--require "M>=V"`/`"M<=V"` thresholds and
`--ratio "M1/M2>=V"`/`"M1/M2<=V"` checks. Baseline-relative requirements use
`--baseline BASE.json --require "M>=Vx"`/`"M<=Vx"` to compare run/baseline
median ratios; the operator sets direction, cross-checked against either report's
`better` field when present (`higher`: `>=`, `lower`: `<=`). `--baseline` requires
at least one `Vx` requirement, and `Vx` requires a baseline. `--max-spread` defaults
to 0.15. Evaluation order is input/usage errors (exit 1), any involved report
contended (inconclusive, exit 2), any referenced run or baseline metric's spread
above the limit or null (inconclusive, exit 2), then comparison results (all pass:
exit 0; otherwise exit 1). Compare uses absolute relative change. Each comparison
prints its input numbers.

## Testing strategy

- Unit tests per module, including canonical encoding round-trips and
  transactional decode failures.
- Twin-world 1,000-tick hash identity for both environments.
- 500-tick plus snapshot plus 200-tick rollback/replay identity.
- 8-way fork isolation and 1-thread vs 4-thread `VecWorld` parity.
- Source hygiene scans for hash collections, ambient time/entropy and unsafe.
- End-to-end subprocess tests for JSON-RPC/MCP and ctypes for the C ABI.
- Release benchmark repeats throughput, snapshot, memory and optional vision
  suites, verifies RSS (<32 MB for 100 bodies) and 10k-tick stability in every
  rep, and reports interpolated p10/median/p90 plus CPU contention. The Python
  gate distinguishes pass, failure and inconclusive measurements.

## P1-M2 amendments (2026-12-08)

These details supersede the corresponding tick, snapshot and determinism
descriptions above. This milestone deliberately changes trajectories, hashes
and snapshot formats once; there is no legacy mode.

After `step_with_events`, `PhysicsWorld::step` resets user forces and torques
on every dynamic body in canonical entity order. An action therefore acts for
one fixed tick. Gameplay updates termination and the `done` flag before the
environment computes the returned `world_hash`.

Environment payload version 2 retains the config, clock, RNG, ECS, physics and
environment extras in the sealed envelope. Its physics section has version 2:
`version u8 | queries_ready bool | bincode_len u32 | bincode Rapier bytes`.
The readiness flag preserves the direct query path before the first physics
step, including tick-0 restore and fork; a populated broad phase uses the BVH
path. Version 1 payloads and physics snapshots are rejected. Environment loaders
build a fresh environment from the decoded config, fill and verify its state,
then write observations. `restore` swaps that fresh environment into place only
after the whole load succeeds. Physics restore validates every floating-point
value used by canonical physics hashing before committing decoded state, so a
non-finite value returns a typed physics error mapped to `CoreError::Snapshot`.

The physics hash starts with a fixed layout version and writes bodies in entity
order. In addition to pose, velocity, shape and enabled state, it covers pending
user force and torque, damping, locked axes, gravity scale, dominance, mass and
CCD settings; collider friction, restitution, combine rules and density; gravity
and all accessible scalar integration settings, including contact softness,
solver iterations, contact recycling and soft-body settings. Environment hashes
also include canonical config identity cached when the config is applied and
the `done` flag. Hashing does not re-encode config or allocate new per-tick sensor
or action buffers.

Physics hashing batches that same canonical byte stream in a fixed 1 KiB stack
buffer before raw BLAKE3 updates, preserving field order, float encoding and the
digest without allocating. A shared generic emitter also supports the per-field
reference path used by equivalence tests.

Raycasts, lidar, sphere/capsule overlaps and raycast camera capture accept an
optional observer entity. Direct queries and overlaps skip that entity's record;
BVH queries use Rapier's rigid-body exclusion alongside the enabled-body filter.
An entity without a physics record excludes nothing. Arena lidar supplies its
agent entity, and protocol camera capture supplies the entity at `agent_index`
(only index 0 is valid in the arena). The arena lidar and camera benchmarks use
the same observer exclusion.
