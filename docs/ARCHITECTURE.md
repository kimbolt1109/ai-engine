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
                 │ engine-envs   arena / forage + registry     │
                 │ engine-scene  SceneEnv from JSON specs      │
                 │ engine-snapshot  envelope + store           │
                 │ engine-physics   rapier3d wrapper           │
                 │ engine-core      ECS, clock, RNG, hashing   │
                 └─────────────────────────────────────────────┘
                 engine-vision: optional raycast camera
```

Dependencies point downward only. `engine-core` has no Rapier dependency;
`engine-physics` depends on Rapier and core; environments compose both; the
protocol, FFI and vectorizer sit on top. `engine-bench` sits outside this
runtime shape (benchmarks and verification only). `engine-vision` reads a `PhysicsWorld`
and is compiled only with `vision-cpu`.

## Entity model

`EntityId(u64)` is a monotonic, never-zero identifier. The ECS is deliberately
small: each registered component type owns a `BTreeMap<EntityId, T>`, so
iteration is deterministic and snapshots are exact. There is no reflection, no
GC and no pointer identity. `World::encode` writes each component column in
entity order, with the columns themselves ordered by component name, through
`CanonicalSink` (a writer for snapshots or a hashing adapter); `World::decode`
is transactional and rejects orphan or unknown components.

`PhysicsWorld` mirrors each entity's body and its collider(s) (compound
bodies carry several). Rapier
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
6. The clock advances. Under the default `HashPolicy::EveryTick`, `step`
   recomputes `world_hash` from canonical bytes every tick. `SimEnv::advance`
   runs the identical tick without the hash (and without a hash field in its
   `AdvanceOutcome`), and `world_hash()` computes it from the current state on
   request, so a hash can never be stale. `VecWorld::set_hash_policy(OnDemand)`
   and the protocol's multi-tick `env/step` use that: steps skip the per-tick
   hash and only the state a caller actually receives is hashed (an auto-reset
   inside an `OnDemand` step still computes the hash `reset` returns, which is
   discarded).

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

### Two branch paths (ADR-007)

`Snapshotable` has two interchangeable ways to branch:

- **Envelope path** (`snapshot`, `restore`, `from_snapshot`, `fork`): sealed
  bytes that cross process boundaries and survive restarts. `Registry::restore`
  (which `AnyEnv::from_snapshot` delegates to) opens the envelope (and verifies
  its checksum) once, reads the string env tag from the payload, and hands the
  opened envelope to that env's factory. `restore` is transactional: the snapshot is decoded,
  validated and hash-checked into a detached environment first, then moved into
  the existing one, and `PhysicsWorld::restore` moves the decoded Rapier sets
  into the existing Rapier world, so the pipeline and CCD workspaces survive.
- **In-memory path** (`fork_in_memory(&self)`, `restore_from(&mut self,
  &Self)`): a field-by-field copy without encoding. The provided trait methods
  take the envelope path; arena and forage override them. `World` is cloned
  through `ColumnAccess::clone_box`, `PhysicsWorld` copies the Rapier
  bodies, colliders, islands, broad phase, narrow phase, joints and integration
  parameters (Rapier's own `PhysicsWorld` is not `Clone`; its pipelines and CCD
  solver are workspaces, never snapshot state), and clock, RNG and records are
  copied. `restore_from` keeps the target's warm workspaces; if the source holds
  joints it starts a fresh pipeline, because Rapier memoizes joint selection
  against a pipeline-owned buffer. Pending events are not carried over, exactly
  as after an envelope restore.

Invariant D14 requires the two paths to agree: equal `world_hash` and
bitwise-equal observations at the fork point and for every later tick. CI proves
it for both environments on every change (`clone_fork_matches_envelope_fork`), so
the two code paths cannot drift apart silently. The in-memory path also has the
cheaper first tick. Measured split (WORKLOG P2-M2 follow-up): the Rapier
workspaces and caches that bincode does not store account for about a tenth of
the envelope path's extra first-tick cost; most of the rest is the cache and
allocator footprint of the decode itself, which no state-level change removes.

## Determinism

- `SimClock` rejects non-finite or non-positive `dt` and never reads the clock.
- `DeterministicRng` is ChaCha8 seeded through BLAKE3; its full state is
  serialized into snapshots.
- `CanonicalHasher` rejects NaN/infinity, normalises `-0.0`, and batches raw
  writes in its own fixed 4 KiB inline buffer before updating BLAKE3.
- Environments and `VecWorld` never iterate hash collections.
- `VecWorld` derives each child seed from
  `BLAKE3(master_seed ‖ env_index ‖ episode_count)`, so thread scheduling is
  irrelevant. The sequential and parallel paths share `step_one`.

## Concurrency

`VecWorld<E: SimEnv + Send>` owns one Rayon thread pool and steps environments
through nested `par_iter` zips over preallocated flat buffers. Episodes that end
are reset inside their own slot with the next derived seed, preserving the final
observation for training. A one-thread configuration bypasses Rayon entirely.

`BranchRunner<E: SimEnv + Sync>` owns a separate lazy pool and
reusable per-worker scratch environments. Every rollout validates all branches
before touching scratch state. The first branch on a worker uses
`fork_in_memory`; later branches and later requests use `restore_from(root)`.
Workers call `advance` and compute final hashes only when requested or needed
for kept snapshots. Indexed collection preserves branch order, and every
reward reduction is confined to one branch; there is no cross-branch float
reduction. One thread runs inline without creating a pool. The public runner
accepts thread counts 1 through 256 and branch counts 1 through 4,096.

## Protocol

`engine-server` reads one JSON object per line and writes one response per line
(no batch framing beyond `env/step_batch`). Requests are dispatched
synchronously on one thread. A server-owned `BranchRunner<AnyEnv>` provides
one shared pool for `search/rollout` and validated `env/step_batch` work; each
batch task exclusively borrows one environment. No parallel dispatcher or
additional transport is involved. Each request must contain
`"jsonrpc": "2.0"`. An id-less request is a notification only when its method
starts with `notifications/`; it receives no response. Other id-less requests
return `-32600` with a null id and `data.method`, without dispatch or side
effects. `notifications/initialized` remains a no-op. MCP clients use
`initialize`, `ping`, `tools/list` and `tools/call`; tool names use underscores
in place of the methods' slashes. The MCP surface is described in "MCP tools" below.

The simulation methods are `engine/info`, `env/create`, `env/reset`, `env/step`,
`env/step_batch`, `env/close`, `env/list`, `env/metrics`, `world/query`,
`world/hash`, `snapshot/create`, `snapshot/restore`, `snapshot/fork`,
`snapshot/list`, `snapshot/delete`, `snapshot/diff`, `search/rollout`,
`world/describe`, `world/raycast`, `world/overlap`, `world/nearest`,
`world/line_of_sight` (P3-M2), `events/poll`, `trace/start`,
`trace/export`, `trace/verify` (P3-M3), `scene/validate`, `scene/schema`
(P4-M2), `world/spawn`, `world/despawn`, `world/set`,
`world/apply_impulse` (P4-M3 PR-c) and `sensor/capture` (requires
`vision-cpu`).
The four lifecycle and listing additions are also available as MCP tools
`env_close`, `env_list`, `snapshot_list` and `snapshot_delete`.

| Method | Parameters | Result |
|---|---|---|
| `env/close` | `{env_id}` | `{env_id, closed: true, snapshots_released, env_count}`; releases the slot and its snapshot registry entries |
| `env/list` | none (`params` may be omitted or `{}`) | `{count, envs: [{env_id, env_type, tick, done, snapshots, snapshot_bytes}]}`, ordered by `env_id` |
| `snapshot/list` | `{env_id?}` (`params` may be omitted) | `{count, total_bytes, snapshots: [{snapshot_id, env_id, tick, bytes, world_hash}]}`, ordered by `snapshot_id`; a supplied unknown environment is an error |
| `snapshot/delete` | `{snapshot_id}` | `{snapshot_id, env_id, deleted: true, bytes_released}`; evicts the stored snapshot and its registry entry |

Listing and accounting use snapshot payload bytes from `StoredSnapshot.bytes`
and `SnapshotStore::total_bytes`. The existing `snapshot/create` result's
`bytes` field continues to report the sealed snapshot length.

| Code | Meaning and error data |
|---|---|
| `-32700` | Parse error, including a non-UTF-8 input line |
| `-32600` | Invalid JSON-RPC request or version, id-less non-notification, or oversized line (`data: {limit}`) |
| `-32601` | Unknown method |
| `-32602` | Invalid parameters, configuration, action or zero ticks; typed failures carry `expected` and `got`, config field failures also carry `key`, non-finite action failures also carry `index`; unknown config keys carry sorted `unknown` and `allowed` arrays |
| `-32603` | Internal error; a contained panic includes its string payload when available and `data: {env_dropped}` identifying the dropped environment or null when constructing a new environment |
| `-32001` | Feature disabled |
| `-32002` | Unknown environment |
| `-32003` | Unknown snapshot |
| `-32004` | Resource limit exceeded; `data: {limit, current}` |
| `-32005` | Episode finished; call `env/reset`; `data: {env_id, tick}` |
| `-32022` | Unsupported MCP protocol version in `params._meta`; `data: {supported, requested}` |

### MCP tools

`crates/engine-protocol/src/tools.rs` holds the tool catalogue: the tool name, the
JSON-RPC method it calls, a title and description, and hand-written Draft 2020-12
`inputSchema` and `outputSchema` values built with `serde_json::json!` (no schema
generator and no new dependency). Schemas have no `$schema` keyword; MCP defaults
to 2020-12. `tools/list` is sent whole, so the schemas are budgeted to 24 KiB (raised from 16 KiB in Phase 3):
output schemas name the fields clients rely on (required, except
`env_create`, `env_step` and `sensor_capture`, whose required lists were
shortened to `partial` in P4-M3 PR-c to fit the budget, and a few others
that predated it (`world_describe`, `world_raycast`, `world_line_of_sight`,
`events_poll`, `trace_verify`, `scene_validate`); their properties
are unchanged) and allow extra
fields, `env_step` types the whole `until` grammar (four closed condition shapes),
`search_rollout` types `schedule` but only the outline of `until`, and
`env_step_batch` types its entries but only the outline of `until` and `schedule`
(the parsers validate those nested grammars in full). The default build lists 32 tools
in 23,461 bytes (handshake era); `vision-cpu` adds `sensor_capture` (33 tools, 24,270
bytes). The bound covers both eras: the stateless 2026-07-28 `tools/list` also
carries `resultType`, the serverInfo `_meta`, `ttlMs` and `cacheScope` (about 148
bytes more: 23,609 and 24,418 bytes, which leaves 158 bytes under `vision-cpu`
stateless - the tightest case, after the P4-M3 PR-c description compaction), and
that test, the stdio test and the conformance script measure both.

`tools/call` resolves the tool, then runs its method:

- an unknown tool or a missing `name` is a JSON-RPC `-32602` error;
- `arguments` must be an object (absent or `null` means `{}`), and a tool whose
  input schema sets `additionalProperties: false` rejects any other top-level
  key, listing `unknown` and `allowed` keys in the error data;
- success returns `{content: [{type: "text", text}], structuredContent, isError: false}`
  where `text` is the exact JSON of `structuredContent`;
- every error after that point (parameters, limits, unknown handles, finished
  episodes, disabled features) returns `{content: [{type: "text", text}], isError: true}`
  where `text` is the JSON `{code, message, data}` of the corresponding direct
  method error, so the numeric codes and `data.expected`/`data.got` keep their
  meaning. A contained panic is still a `-32603` JSON-RPC error (server fault).

Read-only tools (`engine_info`, `env_list`, `world_query`, `world_describe`,
`world_raycast`, `world_overlap`, `world_nearest`, `world_line_of_sight`,
`world_hash`, `snapshot_list`, `snapshot_diff`, `sensor_capture`, `env_metrics`,
`events_poll`, `trace_export`, `trace_verify`, `scene_validate`, `scene_schema`) carry
`annotations.readOnlyHint`. Action layout, handle lifetimes and configuration
bounds are in the schemas' descriptions; the cross-field configuration rules the
schemas cannot express (arena `arena_half_extent > wall_thickness + agent_radius`;
forage `dropoff_radius > agent_radius` and `arena_half_extent > dropoff_radius + 1`)
are reported by the server as `-32602` with `expected`.

No `inputSchema` has a root `oneOf`, `anyOf` or `allOf`. Anthropic's API rejects a
tool definition that has one with a 400 that fails the whole request (reported
against Claude Code for MCP servers in 2026), and the MCP revisions the handshake
negotiates define only `type`, `properties` and `required` for an `inputSchema`, so
one such tool can break every model request of a Claude-based host. The rules that
would need a root combinator are therefore written in the descriptions and enforced
by the parsers: `env_step` takes exactly one of `action` and `schedule` and
`schedule` excludes `ticks`, `search_rollout` takes exactly one of `env_id` and
`snapshot_id`. `env_create` keeps its per-env sub-schemas inside `config` as an
`anyOf` of the closed arena and forage schemas (`anyOf`, not `oneOf`: `{}` and the
keys both families share match both), and which keys belong to which `env_type` is
a parser rule. Combinators below the root (the four `until` condition shapes, a
batch entry's action-or-schedule, a branch's schedule-or-actions) are unaffected.
`every_tool_has_typed_schemas`, the stdio test and the conformance script check it.

Schema validity is necessary, not sufficient (INVARIANTS.md I11). Schema and parser
agree on every syntactic shape both state, except the four lenient places below
(types, bounds, enums, required and unknown keys, non-negative integer handles, the
closed `until` condition shapes, schedule segments, the `world_query` filters and the
P3-M2 tools and parameters, a batch entry's action-or-schedule); an integral float such as `2.0` is an integer to
both. A `world_query` `component` that is not a string and a `radius` that is not a
finite number of at least 0 are refused with or without `center`: a filter is never
ignored. Only the parsers enforce the root exclusions above, `config` keys per
`env_type` and the per-`env_type` bounds on keys both families share
(`arena_half_extent` is at least 4 for the arena and 5 for forage, and the `config`
`anyOf` takes either), the action length, finite f32 numbers, distinct `env_id`s in
one batch, live handles, finished episodes, limits, `keep` indices and the nested
`until`/`schedule` grammar inside `env_step_batch` entries and `search_rollout`
branches. The parsers are more lenient than the schema in exactly four places:
`null` means absent for the optional scalars `seed`, `config`, `ticks` (also in a
batch entry), `limit`, `entity_id`, `radius`, `component`, the `env_id` of
`snapshot_list`, `snapshot_restore` and `env_metrics`, and the six `sensor_capture`
options (the other arguments, `until`, `schedule`, `action`, `center`, `gamma`,
`return`, `keep`, `branches` and every required handle, refuse `null`); `world_query.limit` is clamped
to 1..4096 and `sensor_capture` `width` and `height` to 1..256 (the result states
the size used); `world_query.component` also takes the component names
`arena::Agent`, `forage::Resource` and the like next to the eight roles; and the
direct `env/step` ignores unknown top-level keys. An empty `env_step_batch` batch is
accepted by both and steps nothing. The conformance script pins every one of these.

Versions. `initialize` echoes `2025-06-18` or `2025-11-25` when requested and
otherwise answers `2025-11-25`. The server is dual-era for the stateless revision
`2026-07-28`: when `params._meta` has `io.modelcontextprotocol/protocolVersion`, the
request is served statelessly. The version must be `2026-07-28` (anything else is
`-32022` with `data: {supported, requested}`), `io.modelcontextprotocol/clientCapabilities`
must be an object (otherwise `-32602`), and the MCP-defined results (`tools/list`,
`tools/call`, `ping`, `server/discover`) gain `resultType: "complete"` and
`_meta["io.modelcontextprotocol/serverInfo"]`; `tools/list` and `server/discover`
add `ttlMs` and `cacheScope`. `server/discover` is the version probe and is
answered even without `_meta`. An object-valued `_meta` is removed from the params of every method
before dispatch, in both eras, so engine methods are identical in both. The
server keeps no per-connection protocol state either way.

`scripts/check_mcp_conformance.py` (stdlib plus `jsonschema`, run in CI against the
release server) is the guard against the schemas drifting from the parsers: its
generator, its schema-invalid mutations, its drift table (inputs both sides
reject, inputs only the parser rejects, inputs where the parser is lenient) and its
sweep fail the run when a gap opens or closes. The sweep takes a fully populated
valid call of every tool and breaks it at one node at a time (a wrong type, bound,
enum, key or item count the schema rules out); the server must refuse each break
except the ones in the script's `SWEEP_LENIENT` table, and the set it accepts must
equal that table, so a leniency nobody wrote down fails the run. CI runs the script
against the default release server and against a `vision-cpu` server, which is the
only one that lists `sensor_capture`.

`EngineServer::new()` uses `ServerLimits::default()`; embedders may supply
`EngineServer::with_limits(ServerLimits)` or choose a worker count with
`EngineServer::with_threads(limits, threads)`. The default worker count is
available parallelism capped at eight. Pool construction is lazy, so servers
that never execute parallel work do not spawn worker threads. Thread count is
not part of the limits JSON or any simulation response. Defaults are:

| Limit | Default |
|---|---:|
| `max_envs` | 1,024 |
| `snapshot_byte_budget` | 268,435,456 bytes (256 MiB) |
| `max_ticks_per_request` | 100,000 |
| `max_batch_len` | 1,024 |
| `max_events` | 4,096 |
| `max_line_bytes` | 16,777,216 bytes (16 MiB) |

Environment creation and snapshot forks check the environment cap before
construction. Snapshot creation checks the global payload-byte total plus the
new payload before storing anything. `env/metrics` retains its existing fields
and adds all six configured `limits`, global `snapshot_bytes` and global
`snapshot_count`. Each environment's snapshot store still holds at most 64
snapshots. The generic `serve` loop buffers at most `max_line_bytes` of one line,
discards an oversized line through its newline, replies with `-32600`, and
continues. Invalid UTF-8 produces `-32700` and also leaves the loop running;
EOF exits with 0 and an I/O error exits with 1.

Dispatch runs inside `catch_unwind`. A panic removes the environment whose
state was being accessed and all of its snapshot registry entries. A panic
while constructing an environment for `env/create` or `snapshot/fork` reports
`env_dropped: null`; fork construction never drops the source environment.

`env/step` defaults to one tick, rejects zero ticks and requests above the tick
budget, and rejects an already finished episode with `-32005`. Actions must
match the environment's dimension and contain numbers finite after conversion
to `f32`. `env/step_batch` accepts a bare array, `{batch: [...]}` or
`{requests: [...]}`. It validates every entry before stepping any environment:
an invalid entry, duplicate `env_id`, oversized batch or excessive summed tick
budget rejects the whole batch without advancing any environment. Empty
batches return `{results: []}`. This validation atomicity does not roll back
steps if an internal error or panic occurs during execution.

Each step result's `events` includes events from every executed tick, stamped
with that step's outcome `tick`, in tick order and the environment's canonical
event order. Execution stops at episode end. The first `max_events` events are
retained; `events_truncated` is always present and is true if any event was
omitted. This applies to `env/step` and each batch result; `env/reset` is
unchanged. Forage step results also include `per_agent: {rewards: [...]}`,
accumulated as `f32` sums in executed tick order alongside the aggregate
`reward`; arena results omit `per_agent`.

### Search and scheduled stepping (P2-M3)

`search/rollout` accepts exactly one `env_id` or `snapshot_id`, `branches`,
optional `gamma` (finite, in `[0,1]`), optional `return`, and optional `keep`.
Unknown keys are invalid parameters. A snapshot root is materialized temporarily
and never inserted into the environment table; an environment root is read
only. Neither path creates persistent branch environments. The source
environment's tick, observations and hash remain unchanged.

Each branch has either `schedule: [{action, ticks}, ...]` or
`actions: [[...], ...]`, plus optional `until: {any_of: [...]}`. Every action
must have the correct length and finite `f32` values; each segment executes at
least one tick. Validation checks every branch, the root's done state and the
sum of all requested ticks before executing any branch. More than 4,096
branches or a request above `max_ticks_per_request` returns `-32004`; invalid
shapes, actions or conditions return `-32602`; a finished root returns
`-32005`. Error details identify an invalid branch index.

An `until.any_of` list holds at most `MAX_UNTIL_CONDITIONS` (64) conditions,
and an empty list is invalid. The cap is checked in the protocol parser
(`-32602`, `data: {limit, got}`) and again in `engine_vec::validate_until` for
library callers, both before any tick runs, for `search/rollout`, `env/step`
and every `env/step_batch` entry. The reason is cost accounting: every
condition is evaluated after every tick (a distance condition does two entity
lookups) and `max_ticks_per_request` counts ticks, not condition checks, so an
uncapped list let a 143 KB request hold the single-threaded dispatcher for
24.1 s where the same ticks without conditions took 1.0 s (4,096 distance
conditions, 100,000 ticks, release build). With the cap, the measured cost of
a 100,000-tick `env/step` is 1.37x the cost of none (1.37 s against 1.00 s with
64 distance conditions), and the rejected 4,096-condition request answers in
about 7 ms.

The shared stopping grammar is:

| Condition | Meaning |
|---|---|
| `{"event":"collision","entity":1}` | An event with that serialized snake-case tag; optional `entity` restricts it to events involving that entity |
| `{"distance":{"a":1,"b":2,"lte":3}}` | Entity positions are at most `lte` apart; `b` can instead be a fixed `[x,y,z]`; squared distances are compared. A position is the rigid-body translation, or the marker position `world/query` reports for the body-less arena goal and forage drop site (`SimEnv::entity_translation`); an unknown entity or one with no position at all (forage team score) is `-32602` |
| `{"reward_sum":{"gte":1,"lte":10}}` | Running reward satisfies every supplied bound (an inclusive interval when both are present); at least one bound is required and `gte` must not exceed `lte` |
| `{"tick":100}` | Absolute environment tick is at least the supplied tick |

Conditions are tested after every executed tick. The first matching tick is
included. Reason precedence is fixed independently of condition-list order:
`until_event`, `until_distance`, `until_reward_sum`, `until_tick`, `terminated`,
`truncated`, `ticks_exhausted`. Environments stop at termination or truncation
even without a matching condition.

Results follow branch-index order. `return` selects from `reward_sum`,
`discounted_return`, `steps`, `tick`, `terminated`, `truncated`, `stop_reason`,
`final_hash`, `events`, and `final_obs`, each at most once: a repeated field or
a list of more than ten entries returns `-32602` before any branch steps, so
response-building work stays proportional to branches times ten. When omitted
it returns all scalar fields, including `final_hash`, and omits events and
observations. Events carry
their outcome tick and obey `max_events`, with `events_truncated` indicating
omissions. No timing, thread count or scheduling details appear in responses.

For exact sequential reproduction, each segment starts an `f32` reward sum at
`0.0` and folds per-tick rewards left to right. The branch's `reward_sum` is a
second `f32` left fold of segment sums starting at `0.0`. Each per-tick action
is a separate segment. `discounted_return` starts at `0.0f64` and adds
`g_k * f64::from(r_k)` in tick order; `g_0 = 1.0f64` and
`g_(k+1) = g_k * gamma` after each executed tick. Branches never reduce rewards
across workers.

`keep` is a list of unique, in-range branch indices. Their final states are
sealed as snapshots in the root environment's store, or the snapshot root's
owning environment's store. All requested snapshots are constructed and their
payload bytes and available store slots checked before any insertion. A group
that cannot fit without eviction returns `-32004` and creates none. Hashing is
required only for a selected `final_hash` or a kept branch. The response's
`kept` list contains `{branch, snapshot_id, tick, world_hash}`.

`env/step` accepts the same `until` (same 64-condition cap) and a `schedule`
replacing `action` and `ticks`, with at most 4,096 segments; naming both
`schedule` and `action` or `ticks` is `-32602`. It reports `stop_reason` and schedules
report per-segment `{ticks_executed, reward}`. Aggregate reward and forage
per-agent rewards use the nested `f32` fold described above, exactly matching
consecutive segment calls. Before truncation, events retain the same tick tags
and order. I6's `max_events` remains a request-wide cap: a schedule can return
fewer events than concatenating separate calls, each with its own cap. The
final state is hashed once. `env/step_batch` keeps validation atomicity, then
executes disjoint slots on the same pool and restores request order before
serialization. A task panic becomes `-32603`; the affected batch environment
is dropped, while search scratch failure leaves its read-only root usable.

Unknown top-level request keys keep their pre-P2-M3 behaviour on `env/step` and
on every `env/step_batch` entry: they are ignored, so a misspelt `untill` runs
without a condition rather than failing. Only the nested `until` condition
objects, `schedule` segments and the whole `search/rollout` and `snapshot/diff`
requests reject unknown keys with `-32602` (config maps already did). P2-M3
introduced no breaking change here; whether the top level of `env/step` should
become strict belongs with the typed request schemas of P2-M4
(`env_step_and_batch_ignore_unknown_request_keys` pins the current contract).

### Entity snapshot differences

`snapshot/diff {snapshot_a, snapshot_b}` materializes both snapshots and rejects
different environment kinds with `-32602`; missing ids use `-32003`. The
response contains `tick_a`, `tick_b`, `hash_equal`, `bytes_a`, `bytes_b`, and
entity-id-sorted `moved`, `spawned`, `despawned`, and `velocity_changed` lists.
The lists cover every entity `world/query` describes, with or without a rigid
body. Pose and linear velocity comparisons use raw float bits. Movement
includes rotation-only changes and reports a component-wise `f32` position
delta `to - from` (`null` unless both sides have a position); unchanged static
geometry is absent from every list. Scalar flags (`carrying`, `held`,
`deposits`) are not compared.

The pure `engine_snapshot::store::diff_entities` comparison works on plain
`EntityState` values: an id plus optional position, rotation and linear
velocity. Arena goals and forage drop sites carry a position only and the
forage team score carries none, so a field that is `None` on both sides counts
as equal, a field present on one side only counts as a change, and an entity
present on one side only is `spawned` or `despawned` whatever fields it has.
The snapshot crate has no dependency on environment implementations. The existing
`SnapshotStore::diff_summary` API remains available. MCP exposes the new methods
as `search_rollout` and `snapshot_diff`.

Configuration rejects unknown keys, listing allowed names in the error message
and sorted `data.allowed` and `data.unknown` arrays. Lengths are measured in
metres and must remain normal after conversion to `f32` (subnormals and values
that underflow to zero are rejected where positivity is required):

| Environment | Field | Bound |
|---|---|---|
| Arena | `arena_half_extent` | `[4, 10000]` |
| Arena | `wall_height`, `wall_thickness`, `lidar_max_distance`, `agent_radius`, `agent_half_height`, `goal_radius` | `(0, 10000]` |
| Forage | `arena_half_extent` | `[5, 10000]` |
| Forage | `agent_radius`, `agent_half_height`, `resource_radius` | `(0, 10000]` |
| Forage | `pickup_margin` | `[0, 10000]`, zero or normal |
| Forage | `dropoff_radius` | `(agent_radius, 10000]` |

Existing scene constraints also apply: arena obstacle and lidar bounds, forage
agent/resource counts, positive episode lengths and deposit targets, and enough
arena space for the agent or drop-off zone. `target_deposits` must fit `u32`;
out-of-range integers return `-32602` instead of wrapping.

## FFI

`engine-ffi` is the only crate allowed to use `unsafe`. It exposes an opaque
`VecHandle`, validates every pointer and length, wraps every call in
`catch_unwind`, returns `0`/negative codes, and keeps a thread-local error
string. Observation and action buffers are contiguous `f32` slices so Python
and RL trainers avoid JSON overhead.

ABI v2 (P3-M1) is additive: see "P3-M1 amendments" below and the header's
conventions block. `python/ai_engine` wraps it with ctypes and numpy.

## Release benchmark harness

`engine-bench` runs suites in fresh child processes and aggregates repeated
measurements into the `engine-bench/v2` JSON report. Its optional parent flags
are `--reps N` (1 through 100, default 5), `--suite S` (`throughput`, `snapshot`,
`memory`, `vision`, `search`, or the default `all`), `--json PATH`, `--no-write`, and
`--help`/`-h`. Flags can appear in any order. Invalid arguments print an error
and usage, then exit 2 before running a workload. The private `--child` protocol
prints one JSON object to stdout.

The parent runs every selected suite for rep 1 before starting rep 2, and so on.
Fixed seeds repeat the same workloads; each memory scenario has its own fresh
child in every rep so allocator history cannot carry across RSS readings.
The throughput suite contains:

- Six `st.<env>.<action>.ticks_per_sec` metrics: `arena` and `forage`, each
  with `zero` and `scripted` actions plus `zero.ondemand` (the zero schedule under
  `HashPolicy::OnDemand`, which skips the per-tick hash), using `VecWorld` with
  one environment and one thread. Each warms up for 300 ticks and times exactly
  3,000 ticks with one timer pair. Scripted actions use a fixed 64-row flat table built before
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
sample of the corresponding `snapshot.arena.<operation>_p99_us` metric; the
operations are `create`, `restore`, `fork` (envelope path) and `clone_fork`
(`fork_in_memory`). Three more metrics come from one long-lived environment that
is restored from the same tick-100 state 200 times: `snapshot.arena.first_step_after_restore_us`
(first tick after an envelope `restore`), `snapshot.arena.first_step_after_clone_restore_us`
(first tick after `restore_from`) and `snapshot.arena.steady_step_us` (median of
the next three ticks). `snapshot.arena.bytes` reports sealed snapshot size. The `memory` suite reports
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

The `search` suite drives an eight-thread `EngineServer` through JSON strings
passed to `handle_line`, with both paths in the same child process. From a
root arena snapshot it compares 64 sequential `snapshot/fork` plus
`env/step ticks=60` pairs (128 timed calls) against one `search/rollout` with
the same actions and `return: ["reward_sum", "final_hash"]`. Both paths warm
up outside timing. Fork cleanup is untimed. Every measured rollout hash and
reward bit pattern must match its sequential counterpart or the suite fails.
Per-rep `search.arena.*` metrics include `sequential_ms`, `rollout_ms`, both
`*_calls`, both `*_response_bytes`, and both `*_env_delta`. The sequential
environment delta is measured before cleanup (64); rollout adds none. Latency
uses milliseconds, calls use calls, sizes use bytes, and deltas use
environments; lower values are better. `--no-write` keeps benchmark tables
unchanged while `--json` records the report for `scripts/bench_gate.py`.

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
- Protocol safety: a seeded fuzz of 10,000 random requests plus 2,000
  extreme-float config creates (each stepped 120 ticks) must let no panic escape
  `handle_line`; a 500-cycle fork/close subprocess test bounds env count and RSS;
  batch atomicity, budget and event-equivalence tests live in `server::tests`.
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

Physics hashing emits that same canonical byte stream straight into the
`CanonicalHasher` 4 KiB inline buffer (P2-M1; P1-M2 used a separate 1 KiB stack
buffer), preserving field order, float encoding and the digest without
allocating. A shared generic emitter also supports the per-field reference path
used by equivalence tests.

Raycasts, lidar, sphere/capsule overlaps and raycast camera capture accept an
optional observer entity. Direct queries and overlaps skip that entity's record;
BVH queries use Rapier's rigid-body exclusion alongside the enabled-body filter.
An entity without a physics record excludes nothing. Arena lidar supplies its
agent entity, and protocol camera capture supplies the entity at `agent_index`
(only index 0 is valid in the arena). The arena lidar and camera benchmarks use
the same observer exclusion.

## P1-M4 amendments (2026-12-08)

These details supersede the corresponding snapshot and determinism descriptions
above. Trajectories, hashes and physics snapshot bytes changed once more and are
now frozen by golden fixtures (ADR-006, invariants D12, D13, P3).

Simulation crates (`engine-core`, `engine-physics`, `engine-envs`,
`engine-vision`) call `libm::sinf`, `cosf`, `atan2f` and `tanf` instead of the
`std` methods, so trigonometry no longer depends on the platform C runtime. The
workspace `clippy.toml` disallows every `f32::`/`f64::` transcendental and
`hygiene.rs` scans the four crates' sources for them.

`rapier3d`, `bincode` and `libm` are pinned to exact versions (`=0.36.1`,
`=1.3.3`, `=0.2.16`). The physics section of a snapshot is now version 3:
`version u8 | rapier_version (u32 length + UTF-8) | queries_ready bool |
bincode_len u32 | bincode Rapier bytes`. Restore compares the recorded Rapier
version with `engine_physics::RAPIER_VERSION` and returns
`PhysicsError::RapierVersionMismatch` on any difference, before decoding the
bincode image or touching the world. Version 2 physics snapshots are rejected
(`SnapshotVersion`); there is no legacy reader.

`crates/engine-envs/tests/golden.rs` and `tests/golden/` hold the frozen
fixtures: `trajectories.txt` (world hash, observation length and BLAKE3
observation digest at ticks 0, 1, 100 and 1000 for seeds 1-3 of both
environments, with the recorded Rapier version) and one sealed snapshot per
environment at seed 1, tick 100 (`*.snap`, marked `-text` in `.gitattributes`
so no checkout rewrites the bytes). The action table is integer-only. The CI
matrix runs the test on `ubuntu-latest` and `windows-latest` from the same
files; `GOLDEN_REGEN=1` is the only way to rewrite them.

## P2-M1 amendments (2026-12-08)

Hashing preserves the existing byte stream and D13 fixtures. `CanonicalHasher`
owns a 4 KiB inline buffer, flushes before a write would overflow it and at
`finish`, and can feed larger slices directly to BLAKE3 after flushing. Its
public `write_bytes` remains raw. `binio::CanonicalSink` supplies the shared
typed encoding and u32 length prefixes for byte/string fields; both
`CanonicalWriter` and `hash::HashingSink` implement it. Clock, RNG and ECS
encoders use that sink, with an object-safe sink boundary for component columns.

Both environments' `util::hash_state` now sends clock, RNG and ECS encoding
directly through `HashingSink`, without an intermediate writer or heap scratch
buffer. The header remains payload version, environment tag, raw 32-byte config
hash and done flag, followed by the same clock/RNG/ECS bytes and physics hash.
RNG seeds and ECS column names retain their u32 length prefixes. Snapshot
writers and envelope framing are unchanged. VecWorld auto-reset uses the
`world_hash` returned by `reset` instead of hashing the reset state a second time.

`PhysicsWorld::cast_rays_distance(origin, directions, max_distance, exclude, out)`
validates the origin, maximum distance and output length once, constructs the
enabled-body predicate and observer filter once, and normalizes each direction
with the same arithmetic as `raycast`. It uses solid no-normal casts and writes
`max_distance` for misses. Before the first step or after insertion, direct
shape casts preserve the distance-then-EntityId tie-break; later queries use the
BVH. `lidar_distances` delegates to this path. Parity with
`raycast(..., solid=true).distance` is tested on 1,000 random rays at ticks 0 and
100 (bit-identical, including disabled bodies and origins inside shapes) and on
axis-aligned, horizontal (`dir.y == 0`) and lattice directions from origins on and
inside cuboid, ground, ball, capsule and rotated-cuboid surfaces (equal values,
bit-identical when non-zero). The one bit-level difference: a zero distance is
always `+0.0`, whereas `raycast` returns `-0.0` when the origin lies exactly on a
cuboid face and the ray points into it (parry's cuboid-with-normal path versus
`Aabb::cast_local_ray`). Parity is tested out to 10,000 units; beyond about
100,000 units parry's `f32` BVH slab test can miss a face that `raycast` still
reports for a ray that grazes it, and the distance-only path then writes
`max_distance` (the arena lidar range is 20). INVARIANTS.md I8 has the details.

The allocation test in `engine-ffi` counts only the measuring thread's
alloc/alloc_zeroed/realloc calls. The budget is <= 9/tick in release (CI runs
`cargo test --release -p engine-ffi --test alloc_budget`; measured 5.778
scripted / 5.000 zero) and <= 14/tick in debug (measured 10.778 / 10.000), the
difference being the 5/tick that Rapier's `cfg(debug_assertions)` validators
`debug_validate_solver_graph` and `debug_validate_body_qualify_info` add.
Debug assertions stay on for rapier3d/parry3d. All remaining measured
allocations originate in Rapier/Parry; no engine-owned allocations were observed
in either measured window. WORKLOG records the exact source/count breakdown.

Hash-path tuning (P2-M1 round 2) keeps the byte stream identical: body, collider,
mass-property and integration floats are gathered into fixed arrays and appended
with one `CanonicalHasher::write_f32s` call per group (one finiteness check, then
packed little-endian bits with `-0.0` folded; any non-finite value falls back to
scalar `write_f32`, so the panic message and the already-written prefix are
unchanged). The hasher fills its buffer completely before each BLAKE3 update, so
updates stay 4 KiB-aligned and BLAKE3 can batch four chunks per update. An arena
`world_hash` covers 7,694 bytes (556 environment/ECS + 7,138 physics); BLAKE3 over
those bytes alone measures about 3.8-4.1 us on the reference host, which bounds
how far hashing can drop without changing the hash definition.

## P3-M1 amendments (2026-12-08)

### FFI v2

The v1 symbols and `scripts/test_ffi.py` are untouched. v2 adds ten entry points
(`ai_engine_vec_create_ex`, `_step2`, `_spec_json`, `_reset_env`, `_reseed`,
`_snapshot_env`, `_restore_env`, `_world_hashes32`, `_set_hash_policy` and
`ai_engine_branch_rollout`) with these conventions, all in `engine-ffi`:

- Every buffer travels with its length in elements. `check_buffer` validates null,
  length, alignment and address-space overflow; `ensure_disjoint` rejects
  overlapping buffers (two live slices over one allocation, one of them mutable,
  would be undefined behaviour); both run before the world is touched, so a
  rejected call changes nothing. An optional buffer is `NULL` with length 0.
- Variable-size outputs (`spec_json`, `snapshot_env`) write the needed size to
  `*out_len` on every call, so `NULL` with capacity 0 is a size query and an
  undersized buffer is `-1` with the size still reported.
- `step2` reports `terminated` and `truncated` as separate byte arrays. The
  optional `final_obs` holds the observation an ended episode ended on and, for
  every other row, the returned observation (never stale data). The optional
  per-agent rewards come from `VecWorld::agent_rewards`, read inside `step_one`
  before the auto-reset clears the environment's own copy.
- `ai_engine_vec_create_ex` takes the protocol's `config` object and an explicit
  thread count. The validation lives in `engine_envs::config` and is shared with
  the stdio protocol (its `parse_*_config` are now thin wrappers that map
  `ConfigError` onto the unchanged `-32602` error), so both surfaces accept and
  reject exactly the same configurations. One thread steps inline with no pool.
- `ai_engine_branch_rollout` runs `BranchRunner` over `BranchInput::Actions` from
  one environment of the handle, root read-only, on a runner cached in the handle
  (rebuilt only when the thread count changes). `AiBranchOutputs` is a `repr(C)`
  struct with a `struct_size` field so a layout change is detected, not misread.
- `reset_env(handle, index, seed, ...)` is `VecWorld::reset_env_with_seed`: an
  explicit seed that leaves the `(master_seed, env_index, episode_count)` sequence
  of `reset_all`, `reset_env` and the auto-resets untouched. `reseed(handle,
  master_seed)` is the other half: it replaces the master seed and restarts every
  episode count at 0 (states, observations and hashes are untouched), so the
  seeds of all later derived resets, auto-resets included, depend on that seed
  alone. `reseed` plus an explicit `reset_env` per environment is what makes a
  seeded run reproducible. `restore_env` decodes and checks the snapshot (kind,
  observation and action sizes, per-agent width, and that its episode has not
  ended) before `restore_from` adopts it, so a bad snapshot changes nothing. A
  finished-episode snapshot, which only a standalone environment can produce
  (the world auto-resets its own), is refused: an environment will not step again
  until it is reset and the world only auto-resets after a step, so adopting it
  would fail every later `step`/`step2` with `-2` until that index was reset,
  while the failed calls still advanced the other environments. Use `reset_env`
  to start a new episode.

`SimEnv::agent_rewards` (provided, `None`) lets `VecWorld` size a per-agent reward
buffer once from the freshly reset environments (`agents_per_env`, 0 for the
arena, 4 for forage by default); the buffer is `num_envs * max(1, agents)` so the
parallel step can zip it by chunks.

### Python package

`python/ai_engine` is ctypes plus numpy; Gymnasium and PettingZoo are optional
extras and are imported only when `make_vec`, `make` or `make_parallel` is used.
`VecEngine` owns one handle and persistent numpy buffers whose addresses are
computed once, so `step_into()` allocates nothing and costs one 15-argument ctypes
call. Because the library holds those raw addresses, the buffer attributes (`obs`,
`rewards`, `terminated`, `truncated`, `final_obs`, `agent_rewards`, `actions`) are
read-only descriptors over private arrays that the engine keeps referenced for its
whole life: assigning or deleting one raises `AttributeError` (rebinding would have
left the library writing to, or `actions` reading from, an array numpy had freed),
and assigning `actions` copies into the existing array. A read costs one
descriptor call; `step_into()` itself uses only the cached address tuple, so the
measured call path is unchanged. `make_vec` returns a `gymnasium.vector.VectorEnv` with `SAME_STEP`
autoreset: `info["final_obs"]` (with the `_final_obs` mask) is the observation
the old episode ended on. Spaces come from `ai_engine_vec_spec_json`: a float32
action `Box` with the environment's bounds and an unbounded observation `Box` (the
engine reports no observation bounds). A seeded reset makes the whole run a
function of the seed, as Gymnasium's own vector envs do: `reset(seed=s)` calls
`VecEngine.reseed(s)` (master seed `s`, episode counts back to 0), seeds
environment `i` with `s + i` through `reset_env`, and re-seeds the env's
`np_random` with `s`, so the seeds of every later `SAME_STEP` auto-reset are
`(s, i, episodes since the reset)` and not a function of `make_vec(seed=...)` or
of how long the object has run. A list of per-environment seeds starts
environment `i` from `seeds[i]`; the engine keeps one master seed, so the
auto-reset seeds then depend on a hash of the whole list. An unseeded reset draws
seeds from `np_random` (seeded by `make_vec(seed=...)` or by the last seeded
reset) and leaves the derived sequence running, so unseeded runs are reproducible
as well. `make_parallel` is a PettingZoo `ParallelEnv` for forage (one team
episode: all agents end together, then `agents` is empty until `reset()`).

### Benchmarks

`vec_inproc` (an `engine-ffi` example) steps the same `VecWorld` with no FFI and
no Python, and in `serve` mode stays alive so `scripts/bench_ffi.py` can alternate
short windows of `ai_engine_vec_step2` and the in-process loop in one run. In
`ffi` mode it calls `ai_engine_vec_step2` from Rust, which isolates the cost of
the Rust FFI layer (measured equal to the in-process loop within noise: 17.9 vs
17.9 us per call at one environment) from the cost of ctypes and Python (about
4 us per call, the remainder of the gap). The gate compares the median of
per-round paired ratios, because two windows of one round share the host's state
while two separate medians do not, and single-thread comparisons pin both
processes to one logical CPU: without it a long-lived process parked on a core
shared with a busy neighbour measured up to 2.1x slower than a fresh one (same
code, same session; WORKLOG P3-M1).

## P3-M2 amendments (2026-12-09)

### Roles, self-describing specs and the semantic surface

Every entity the environments spawn carries `envs::Role` (`engine-envs`
`describe.rs`): `floor`, `wall`, `obstacle`, `agent`, `goal`, `resource`,
`drop_site` or `team_score`, stored as one byte (tags 1 to 8; an unknown tag is
refused on decode). The floor and the four walls of both environments are now
bodies with a role, so `world/query` and the spatial tools see them (the forage
floor and walls were invisible before; the arena's used to be reported as static
obstacles). `entity_descriptions` reads the stored role instead of probing for a
type, and `EntityDesc` gains `body`, which is false for the markers without a rigid
body (arena goal, forage drop site and scoreboard). The role is hashed and
snapshotted, so the world encoding changed once: `PAYLOAD_VERSION` is 3 and a
version 2 payload is refused by name (INVARIANTS.md D11, ADR-006 amendment).

Specs describe themselves. `FieldSpec` gains `low`, `high`, `unit` and `labels`
(the labels name every element of a field, with the unit as a suffix such as
`vx_mps`); `ActionSpec` gains `names` and `units`. The old JSON still reads (every
new key defaults), and a plain `(name, length)` spec serializes without `unit` and
`labels` (`low` and `high` are `null`). The arena keeps `lidar` (bounded 0 to 1),
`ego` (9 labelled elements) and `target`; the forage observation is now one field
`agent_i` per agent of 23 labelled elements over exactly the flat layout that
`agents_flat` had (same order, same offsets, 92 floats for four agents), and the
action names are `forward`, `strafe`, `yaw` (arena) or `agent_i.forward` and so on
(forage), with units such as `frac of 12 N`. `engine/info` adds `roles` and, per
environment, `semantic_labels`: the table from the physics `semantic` id to its
name (`1 structure`, `2 static_obstacle`, `3 dynamic_obstacle`, `4` or `6 agent`,
`5 resource`; `0 none` for entities without a body). The C ABI's `spec_json`
builds its own action names with the same strings and keeps its null top-level
observation bounds; it carries the new per-field keys through `serde` and no
action units.

### world/describe and the spatial tools

`world/describe {env_id, format: json|text, frame: world|agent, agent_index?, k?}`
returns a bounded summary for one agent: its pose and speed, the goal or drop
site, the score, the `k` nearest non-structure entities (default 4, at most 16),
and what lies 20 m ahead (an observer-excluding ray). The text template is fixed
(one fact per line, metres to two decimals, bearings in whole degrees) and the
JSON uses the same rounding (metres 2 decimals, radians 3). Bearings run from +Z
toward +X in the world frame; in the agent frame positions are `[right, up,
forward]` and the bearing is measured from the heading, positive to the right.
Everything is a pure function of the state (INVARIANTS.md I12): angles go through
`libm`, numbers are rounded to fixed decimals before printing, and no ordering
depends on hash iteration. On the arena at seed 7 the tool result is 673 bytes as
JSON and 579 as text.

The four spatial tools are thin, strict wrappers over `PhysicsWorld`:
`world/raycast` (`origin`, `direction`, `max_distance` in (0, 10,000], optional
`exclude`; solid, observer-excluding; a miss is `hit: false`),
`world/overlap` (a sphere, or an upright capsule with `half_height`; `limit`
1 to 4,096), `world/nearest` (`from` an entity id or a point, optional `component`
role, `k` 1 to 64, never the origin entity; distances are to body centres, so a
large floor or wall can rank near) and `world/line_of_sight` (`from` and
`to` entity ids or points; the source is excluded, a blocker that is the target does
not count, and the segment is open by 1 mm at both ends, so the answer is the same
from either end and a marker lying on the floor is in contact with it, not behind it; measured, not proved: a long line that grazes a surface can differ between its ends, see INVARIANTS I8). A point (`origin`, `center`, `from`, `to`, `sort_by_distance_from`) has every coordinate within 100,000 m and a line of sight is at most 10,000 m long: past that `f32` cannot resolve the geometry, so the tools refuse instead of answering wrongly, and the JSON schemas leave both bounds out to stay inside the `tools/list` budget (`parser only` rows in the conformance drift table). They refuse what they cannot honour (`-32602`: bad shapes, ranges,
unknown entities, `null`) and never clamp. `world/query` gains `fields` (a
projection of `id`, `role`, `position`, `rotation`, `linvel`, `semantic`, `flags`,
`body`, `distance`), `semantic` (a label filter), and `sort_by_distance_from` (an
entity id or a point; ties by id, entities without a position last, `distance` in
each entry); with none of these the output is the seven keys it always had.

### float_format

`env/reset`, `env/step`, `env/step_batch` (top level) and `world/query` accept
`float_format: "f32"`. Every number in the result that is exactly an `f32` is
printed with the shortest decimal that reads back to the same `f32` (`0.3`
instead of `0.30000001192092896`). It is lossless for an `f32` client and for a
client that parses the number as an `f64` and then narrows it: the short form is
used only when both readers get the same bits (one magnitude, 7.038531e-26,
would not, and keeps its exact digits). The hash and events are identical, and
integers and strings are untouched. Measured on the
arena at seed 7, one `env/step`: 699 bytes by default (700 on the wire) and 523 with
`f32` (25.2% smaller). The roadmap's 350-byte target (against 463 bytes before P1-M2 made the
lidar real) is not reachable without dropping fields or precision: the 29-value
observation alone is 260 bytes in shortest `f32` digits and the other fields (the
66-byte hash, the keys, the flags) add 263, so 350 bytes would mean dropping fields;
the test keeps the ratio the target states (a cut of at least 24.4%).

## P4-M1 amendments (2026-12-09)

### Open registry, shared SimCore, serde configs (ADR-008)

All env construction goes through `engine_envs::Registry` (I14): factories
(`EnvFactory{name, describe, create, restore, restore_opened}`) in
registration order, the two built-ins first. The protocol server holds a
registry (`EngineServer::register_env` adds third-party envs; `env/create`,
`engine/info`, snapshot fork/diff/search restore and trace verify all go
through it), the FFI builds through `EnvConfig::build` into the default
registry, and the bench creates through it in the `dyn64` workload. `AnyEnv`
is now a wrapper over `Box<dyn DynEnv>` (downcast accessors `arena()`/`forage()`
for the reference introspection surface; `physics()` is `Option` because
third-party envs have no Rapier world to share). The generic `VecWorld<E>`
path is unchanged, and `VecWorld<Box<dyn DynEnv>>` works over the delegating
`SimEnv`/`Snapshotable` impls for boxed envs.

`SimCore` (`engine-envs/src/core.rs`) owns the fields and mechanics both
reference envs share (world, physics, clock, RNG, done, config hash; payload
seal/decode; transactional install; in-memory fork/restore; room and agent
spawning; entity-description collection; the config binary codec macro),
cutting `arena.rs`+`forage.rs` from 3,044 to 2,728 lines.

Snapshot payload v4 carries the env tag as a string instead of the u8 tag;
the world-hash layout stays at its frozen v3 bytes, so every world hash and
observation is unchanged (`trajectories.txt` byte-identical) while the two
sealed snapshot fixtures grew by the tag string (arena 20,257 -> 20,276
bytes, forage 23,224 -> 23,245) and were regenerated once. Version 3 (and
earlier) payloads are rejected with `unsupported env payload version N`.

Configs derive serde `Serialize`/`Deserialize` with `deny_unknown_fields`
and struct defaults; unknown keys are still listed before parsing, integral
floats still count as integers for integer fields, and range/cross-field
rules remain in each config's `validate`. The protocol's hand-rolled
`parse_arena_config`/`parse_forage_config` wrappers are gone.

## P4-M2 amendments (2026-12-09)

### SceneSpec v1 and SceneEnv (ADR-009)

`engine-scene` holds the closed `SceneSpec` v1 types (`spec.rs`, serde
with `deny_unknown_fields`), JSON-pointer validation (`validate.rs`) and
the canonical spec encoding/hash (`canonical.rs`). `SceneEnv` (`env.rs`,
`build.rs`, `terms/`) builds on `SimCore` with preallocated buffers: the
factory parses and validates the spec once, resets only rebuild the
scene. Placement (fixed/uniform/rejection with spiral/point fallbacks),
controllers, observations, rewards and terminations mirror the arena's
hand-written mechanics operation for operation, and the parity test
(`crates/engine-scene/tests/parity_arena.rs`) pins the arena scene to
`PhysicsArena` bit-for-bit over 57,600 ticks. The spec hash occupies the
SimCore config-hash slot (D16), and snapshot payloads embed the spec JSON
under a `scene:<name>` tag.

Protocol: `env/create {scene}` (exclusive with `env_type`/`config`),
`scene/validate` (validation as data: `valid` plus pointer errors) and
`scene/schema` (the checked-in `scene.schema.json`, cross-checked against
the types in `tests/schema.rs`). Scene snapshots restore through the
server's `scene:`-tag fallback; named env types still restore through the
registry. Two scenes are checked in: `scenes/physics_arena_3d.scene.json`
(the arena) and `scenes/push_box.scene.json` (agent + pushable box +
goal).

## P4-M3 amendments (2026-12-09)

### Physics breadth, sensor forces and runtime edits (ADR-010)

`PhysicsWorld` gained cylinder/convex-hull/heightfield/half-space
shapes (validated before construction, hulls canonicalised at insert),
kinematic-position/velocity bodies, canonical `remove_body` (entity ids
retired for the episode), collision groups, compound multi-collider
bodies (`BodyDesc.colliders`, each with local pose/material/groups),
and impulse joints (fixed/revolute/prismatic/spherical/spring, PD
position motors, limits) canonicalised from the live `GenericJoint`
data. Hash extensions are written only by features in use (kinematic
targets, extra colliders, joints), so pre-existing worlds hash
byte-identically and no golden fixture regenerated. Contact-force
reporting is opt-in (`set_contact_force_events`); summaries are
per-pair summed magnitudes sorted by `(a, b)`, empty while disabled.

Runtime edits (`world/spawn`, `world/despawn`, `world/set`,
`world/apply_impulse`) go through `SimEnv::spawn_body`/`despawn_body`/
`set_body`/`apply_body_impulse` (default unsupported; `SimCore`
implements them for arena, forage and scene envs) into recorded
physics calls. Each recorded edit appends a canonical encoding to a
per-world digest covered by the hash (extension only when non-empty)
and to the snapshot as presence-gated trailing bytes, so payloads
written before P4-M3 still decode and the snapshot version did not
bump. Internal env teleports/respawns stay unrecorded. Traces record
successful edits with their full arguments and `trace/verify` replays
them through the same strict parsers, so edited sessions verify
bit-exactly (I13).
