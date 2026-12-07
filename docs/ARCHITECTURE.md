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

## Testing strategy

- Unit tests per module, including canonical encoding round-trips and
  transactional decode failures.
- Twin-world 1,000-tick hash identity for both environments.
- 500-tick plus snapshot plus 200-tick rollback/replay identity.
- 8-way fork isolation and 1-thread vs 4-thread `VecWorld` parity.
- Source hygiene scans for hash collections, ambient time/entropy and unsafe.
- End-to-end subprocess tests for JSON-RPC/MCP and ctypes for the C ABI.
- Release benchmark verifies RSS (<32 MB for 100 bodies), 10k-tick stability and
  writes measured latency percentiles.
