# AI-Native Headless Game Engine

A deterministic, headless 3D simulation engine in Rust, built for machine-learning
and tool-use agents rather than human players. There is no editor, no window, no
renderer and no audio device in the default build — just a small, fast,
snapshotable state machine that agents can drive over JSON-RPC, C ABI or Rust.

```text
cargo test --workspace                 # 100% deterministic test suite
cargo run -p engine-protocol --bin engine-server   # JSON-RPC / MCP on stdio
cargo run --release -p engine-bench    # real RSS, throughput and latency
```

## Use it from an AI agent

Hand an AI agent this repository's link and ask it to use the engine: it finds
[AGENTS.md](AGENTS.md), installs the MCP server, connects to it and drives it. The short version:

```bash
cargo install --git https://github.com/kimbolt1109/ai-engine --locked engine-protocol   # installs `engine-server`
claude mcp add ai-engine -- engine-server     # or any MCP host: command `engine-server`, stdio, no arguments
```

From a clone, `python scripts/install.py` builds the server, verifies it over MCP (two identical runs must end on
the same world hash) and prints the exact settings to paste. Needs a Rust toolchain ([rustup.rs](https://rustup.rs)).
No Rust? `python scripts/install.py --prebuilt` downloads the release binary for your machine (Linux x86_64/aarch64, Windows
x86_64, macOS Apple Silicon), checks its SHA-256 and verifies it the same way. CI runs the full suite on Linux, Windows and macOS.

## Why this exists

Unreal-scale memory comes from human-facing tooling: the editor, Slate, UObject
reflection and GC, Blueprints, Nanite/Lumen and texture streaming. Remove those
and a 3D simulation is tens of megabytes. What remains is a good substrate for
agents: canonical entities, fixed-step physics, seeded RNG, verifiable hashes,
and snapshots cheap enough for tree search.

## Crates

| Crate | Responsibility |
|---|---|
| `engine-core` | `EntityId`, typed ECS with canonical `BTreeMap` ordering, `SimClock`, `DeterministicRng` (ChaCha8), canonical `WorldHash`, `SimEnv` traits |
| `engine-physics` | Rapier 3D with `enhanced-determinism`; entity↔handle sync, raycast/lidar/overlap queries, sorted contact events, binary snapshots; cylinder/convex-hull/heightfield/half-space shapes, compound bodies, impulse joints, kinematic bodies, collision groups, `remove_body` |
| `engine-scene` | `SceneSpec` v1 JSON specs: validation, canonical spec hash, and the generic `SceneEnv` built from them |
| `engine-snapshot` | Checksummed `WorldSnapshot` envelope, bounded `SnapshotStore` and pure entity-state comparison |
| `engine-envs` | `physics_arena_3d` (16-ray lidar, goal, obstacles) and `multi_agent_forage` (2–8 agents, resources, drop-off; direct-RPC alias
`multi_agent_forage_3d`); open env registry and the shared `SimCore` |
| `engine-vec` | Rayon-backed `VecWorld<E>` with flat buffers and child seeds; `BranchRunner<E>` for independent deterministic rollouts |
| `engine-vision` | Optional `vision-cpu` 64×64 raycast depth/normal/semantic camera (feature-gated, no GPU) |
| `engine-protocol` | Newline-delimited JSON-RPC 2.0 + MCP tool server (`engine-server`) |
| `engine-ffi` | C ABI `cdylib` for Python/RL consumers, with a maintained C header |
| `engine-bench` | Release benchmark/verifier writing real OS RSS and latency numbers |

## Determinism contract

- Fixed timestep only (`1/60 s`); physics is never scaled by wall time.
- No `HashMap`/`HashSet` iteration in simulation paths; state lives in typed
  `BTreeMap` collections keyed by `EntityId`.
- No wall-clock or OS entropy inside ticks; every random draw comes from a
  seeded ChaCha8 state that is part of the snapshot.
- Floats are hashed canonically: NaN/infinity rejected, `-0.0` normalised to
  `+0.0`, little-endian bytes.
- Twin worlds, snapshot rollback/replay, 8-way forks and 1-vs-N Rayon threads
  must produce identical BLAKE3 world hashes. The test suite enforces all four.
- Simulation code uses the pure-Rust `libm` crate for trigonometry (never the
  platform C runtime), and `rapier3d`, `bincode` and `libm` are pinned to exact
  versions. Golden world-hash and observation fixtures are asserted on every CI
  operating system (`crates/engine-envs/tests/golden.rs`, ADR-006); the
  Windows run is verified locally, the Ubuntu run is pending its first CI pass.

## JSON-RPC / MCP server

One JSON object per stdin line, one response per stdout line:

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"engine/info"}' \
  '{"jsonrpc":"2.0","id":2,"method":"env/create","params":{"env_type":"physics_arena_3d","seed":42}}' \
  '{"jsonrpc":"2.0","id":3,"method":"env/step","params":{"env_id":1,"action":[0.5,0.0,0.1],"ticks":10}}' \
  | cargo run -q -p engine-protocol --bin engine-server
```

Methods: `engine/info`, `env/create`, `env/reset`, `env/step`, `env/step_batch`,
`env/close`, `env/list`, `world/query`, `world/hash`, `snapshot/create`,
`snapshot/restore`, `snapshot/fork`, `snapshot/list`, `snapshot/delete`, `snapshot/diff`,
`search/rollout`,
`world/describe`, `world/raycast`, `world/overlap`, `world/nearest`, `world/line_of_sight`,
`events/poll`, `trace/start`, `trace/export`, `trace/verify`,
`scene/validate`, `scene/schema`,
`world/spawn`, `world/despawn`, `world/set`, `world/apply_impulse`,
`sensor/capture` (with `--features vision-cpu`), `env/metrics`.
MCP clients use `initialize`, `server/discover`, `tools/list`, `tools/call`, `ping` and `notifications/initialized`.

### MCP tools: typed schemas, structured results, versions

Every method above is also an MCP tool (`env_step`, `search_rollout`, ...; slashes
become underscores). `tools/list` returns a hand-written Draft 2020-12
`inputSchema` and `outputSchema` per tool (23,461 bytes handshake / 23,609 stateless for all 32 tools; 24,270 / 24,418 bytes
with `--features vision-cpu` for 33 tools; both eras stay under the 24 KiB cap in both builds, 158 bytes of headroom in the tightest `vision-cpu` stateless case), with the action layout, the `until` grammar, the
per-env `config` options and handle lifetimes described in the schemas. No input
schema has a root `oneOf`/`anyOf`/`allOf` (Anthropic's API rejects those with a 400
that fails the whole request), so rules such as "give `action` or `schedule`, not
both" are in the descriptions and enforced by the server.

- `tools/call` returns `structuredContent` (an object matching the tool's
  `outputSchema`) plus the same JSON as a text block. A tool failure (bad
  arguments, unknown env, finished episode, limit) is a result with
  `isError: true` whose text is the JSON error `{code, message, data}`, for
  example `data: {expected: 3, got: 2}` for a wrong-length action. An unknown tool
  name or a missing `name` is still a JSON-RPC `-32602` error. Tool input schemas
  are closed: an argument they do not declare is rejected (the direct JSON-RPC
  methods keep ignoring extra top-level keys on `env/step`). Schema validity is
  necessary, not sufficient: the server also checks what a schema cannot state
  (action length, exclusive arguments, live handles), so a schema-valid call can
  still return `isError: true`.
- `initialize` answers `2025-06-18` or `2025-11-25` when the client asks for one
  of them, and `2025-11-25` for anything else (it no longer echoes unknown
  versions). `engine/info` reports `mcp.supported_versions`.
- The server is also dual-era for MCP `2026-07-28`: `server/discover` lists the
  supported versions, and a request whose `params._meta` has
  `io.modelcontextprotocol/protocolVersion` is served statelessly (`resultType`,
  `ttlMs`/`cacheScope` on `tools/list` and `server/discover`). A `_meta` version the
  server does not speak gets `-32022` with `data.supported` and `data.requested`.
- Check it: `cargo build --release -p engine-protocol` then
  `python -I scripts/check_mcp_conformance.py target/release/engine-server`
  (needs `pip install jsonschema`; CI runs it on both operating systems, against the
  default server and a `vision-cpu` one). It also breaks a valid call of every tool
  one place at a time and requires the server to refuse each break the schema
  rules out, except the few documented leniencies (INVARIANTS.md I11).

### Semantic world surface for LLM planners (P3-M2)

- Every entity has a role (`floor`, `wall`, `obstacle`, `agent`, `goal`, `resource`,
  `drop_site`, `team_score`), so `world/query` now lists the floor and the walls of
  both environments (the arena used to call them static obstacles). `engine/info`
  adds `roles` and a per-environment `semantic_labels` table; the observation spec
  has bounds, units and element labels (the forage observation is one field
  `agent_i` per agent, same 23-float layout as before), and the action spec has
  `names` and `units`.
- `world/describe {env_id, format: "json"|"text", frame: "world"|"agent",
  agent_index?, k?}` is a deterministic planner summary (about 670 bytes as JSON,
  580 as text on the arena, against 3.5 KB for `world/query` of everything): the
  agent's pose, the goal or drop site with distance and bearing, the `k` nearest
  entities and what lies ahead. The text is byte-reproducible (INVARIANTS.md I12).
- `world/raycast`, `world/overlap`, `world/nearest` and `world/line_of_sight` ask
  the physics world directly and refuse out-of-range arguments instead of clamping
  them. `world/line_of_sight` gives the same answer from either end, so a marker
  lying on the floor sees the points above it. A point may lie up to 100,000 m from
  the origin on each axis and a line of sight is at most 10,000 m long; past that
  the tools refuse instead of answering from coordinates `f32` cannot resolve. `world/query` accepts `fields` (projection), `semantic` (label filter) and
  `sort_by_distance_from`.
- `float_format: "f32"` on `env/reset`, `env/step`, `env/step_batch` and
  `world/query` prints each `f32` with the fewest digits that read back exactly,
  whether a client parses the number as an `f32` or as an `f64` and narrows it
  (an arena step result shrinks from about 700 to 523 bytes; the values are identical).
- The role is part of the world hash and the snapshot payload (payload v4 since P4-M1, with the hash layout frozen at its v3 bytes): world
  hashes and the golden fixtures changed once, observations and trajectories did
  not, and old snapshots are rejected with an error that names the version.

### Traces, event log and agent scorecard (P3-M3)

- Events gain `contact_stopped`, `sensor_enter`/`sensor_exit` and `custom`
  variants (the domain variants stay); physics now reports stopped contacts as
  well as started ones. Events change no hash or observation.
- `events/poll {env_id, after_seq?, max?}` reads the per-env event ring
  (65,536 entries, monotonic `seq` from 1) and reports `dropped_before_seq`
  and `last_seq`.
- `trace/start {env_id, checkpoint_every?}` records every successful reset,
  step/schedule call and runtime world edit plus a hash checkpoint every `checkpoint_every` ticks
  (default 100, 0 disables); `trace/export` returns the JSON-lines trace;
  `trace/verify {trace}` replays it in a fresh env and answers `ok` or the
  `divergent_tick` where replay first disagrees (INVARIANTS.md I13).
- `python -I scripts/agent_eval.py target/release/engine-server.exe --seeds 20`
  drives naive, describe+until and search agents, writes `AGENT_SCORECARD.md`,
  and gates only on replay parity (60/60 in a fresh process) and zero leaked
  envs; calls, bytes, wall time and solve rates are report-only.

### Scenes, physics breadth and runtime world edits (P4)

- `env/create` also takes `{scene}`: a whole `SceneSpec` v1 JSON object
  (exclusive with `env_type`/`config`) builds a generic `SceneEnv` whose
  world hash covers every numeric spec leaf (INVARIANTS.md D16);
  `scene/validate {scene}` checks a spec without building it and
  `scene/schema` returns the checked-in JSON Schema. Two scenes are
  checked in under `scenes/` (`physics_arena_3d`, bit-identical to the
  hand-written arena over 57,600 ticks, and `push_box`).
- Physics gained cylinder, convex-hull, heightfield and half-space
  shapes, compound multi-collider bodies, fixed/revolute/prismatic/
  spherical/spring impulse joints (PD motors on the revolute/prismatic
axes), kinematic-position
  and kinematic-velocity bodies, collision groups and canonical
  `remove_body` (no `EntityId` reuse within an episode). Every collider,
  joint and kinematic target is covered by the hash; worlds that use
  none of the new features hash and snapshot exactly as before, so the
  golden fixtures never moved in P4-M3. `PhysicsWorld` also reports a
  canonical per-pair contact-force summary, opt-in via
  `set_contact_force_events` (empty while disabled).
- `world/spawn {env_id, shape, size, kind?, at?, linvel?, sensor?, semantic?}`,
  `world/despawn {env_id, entity}`, `world/set {env_id, entity,
  translation?, rotation?, linvel?, angvel?, enabled?}` (at least one
  update field) and `world/apply_impulse {env_id, entity, impulse,
  angular_impulse?}` edit a live world at runtime. Each successful edit
  is validated before anything changes, recorded in the trace, and
  folded into the world hash as an edit digest, so an edited session
  replays bit-exactly through `trace/verify`.

### Protocol changes in P2-M4 (breaking for MCP clients)

- `tools/call` failures are `isError: true` results, no longer JSON-RPC errors
  (unknown tools stay `-32602`). Tool arguments outside the declared schema are
  rejected.
- `initialize` no longer echoes an unsupported `protocolVersion`; it answers
  `2025-11-25`. `engine/info`'s `mcp.protocol_version` is now `2025-11-25` (was
  `2024-11-05`) and `mcp.supported_versions` lists the real set.
- `server/discover` exists and `-32022` reports an unsupported `_meta` version.

### Protocol changes in P1-M3 (breaking)

- Parameter, limit and finished-episode errors move from `-32603` to
  `-32602`, `-32004` and `-32005`, with structured error data.
- Unknown configuration keys are rejected. Lengths and extents have tighter
  bounds (at most 10,000 m), subnormal dimensions are rejected, and
  `agent_half_height` must be positive in both environments.
- `ticks=0` and `ticks>100000` are rejected instead of clamped. Batches reject
  duplicate environment ids and validate all entries before stepping any.
- `jsonrpc` must be `"2.0"`. Id-less methods outside `notifications/` are
  rejected without side effects.
- Event objects now carry `tick` and cover every executed tick, with
  `events_truncated` indicating omissions at the configured event cap.

See [Protocol architecture](docs/ARCHITECTURE.md#protocol) for limits,
configuration bounds and the full error-code table.

### Branch search, stopping and schedules

`search/rollout` expands independent branches from exactly one `env_id` or
`snapshot_id`, leaving the source environment unchanged and creating no
persistent environments. A branch supplies either a `schedule` of
`{action, ticks}` segments or per-tick `actions`. For example:

```json
{"jsonrpc":"2.0","id":4,"method":"search/rollout","params":{"env_id":1,"branches":[{"schedule":[{"action":[1,0,0],"ticks":60}],"until":{"any_of":[{"event":"collision"}]}}],"gamma":0.99,"return":["reward_sum","final_hash"],"keep":[0]}}
```

The result array follows branch order. `return` selects `reward_sum`,
`discounted_return`, `steps`, `tick`, `terminated`, `truncated`, `stop_reason`,
`final_hash`, `events` and `final_obs`, each at most once (a repeated field or
more than ten entries returns `-32602` before anything steps); omitting it
returns every scalar field (including `final_hash`), with events and
observations omitted. Selected events
carry tick tags and an `events_truncated` flag. `keep` saves selected final
states as snapshots in the source owner's store, atomically: every selected
state must fit the byte budget and available capacity without eviction.

`env/step` also accepts `until` and `schedule`, with `schedule` replacing
`action`/`ticks`. Every step result reports `stop_reason`; schedules also report
each segment's executed ticks and reward. As before, other top-level keys on
`env/step` and on each `env/step_batch` entry are ignored (a misspelt `untill`
is not an error); only the nested `until` and `schedule` grammars and
`search/rollout` reject unknown keys. An `until.any_of` list holds 1 to 64
conditions (more is `-32602` before anything steps) and accepts
`{"event":"collision","entity":1}` (entity optional),
`{"distance":{"a":1,"b":[0,0,0],"lte":2}}` (`b` may be an entity id; an entity's
position is its rigid-body translation, or for the arena goal and the forage
drop site, which have no body, the position `world/query` reports; an entity
with no position at all, such as the forage team score, or an unknown id is
`-32602`),
`{"reward_sum":{"gte":1,"lte":10}}` (both supplied bounds form an inclusive
interval; either bound may be omitted), and
`{"tick":100}`. Conditions are checked after each tick, including the stopping
tick. Simultaneous reasons have fixed precedence: `until_event`,
`until_distance`, `until_reward_sum`, `until_tick`, `terminated`, `truncated`,
`ticks_exhausted`.

Scheduled events match consecutive segment calls before truncation. The
existing `max_events` cap applies once to the whole schedule; separate calls
each receive their own cap, so concatenating their capped lists may be longer.

Rewards use an `f32` left fold inside each segment, followed by an `f32` left
fold of segment rewards, both starting at zero. A per-tick action is one
segment. Discounted return adds `g * f64::from(reward)` in executed tick order,
starting with `g = 1` and multiplying it by `gamma` after every tick. These
definitions let a sequential loop reproduce rollout values bit for bit.

`BranchRunner<E>` owns a lazy Rayon pool and reusable worker environments,
restored from the root for each branch through `restore_from`; ticks use
`advance` and only returned or kept final states are hashed. One thread runs
inline. `env/step_batch` validates the whole request before using the same
server pool to step disjoint environments. Branch and batch responses are
identical across thread counts. There are at most 4,096 branches or schedule
segments, and the existing request tick budget bounds all requested ticks. The
64-condition `until` cap keeps the work per tick within a small constant of a
step with no conditions (a 100,000-tick `env/step` measured 1.00 s without
conditions and 1.37 s with 64 distance conditions; 4,096 of them took 24 s
before the cap), so the tick budget still bounds how long one request occupies
the single-threaded dispatcher.

`snapshot/diff {snapshot_a, snapshot_b}` compares snapshots of the same
environment kind. It reports ticks, payload sizes, hash equality and
entity-id-sorted lists that cover every entity `world/query` lists, whether or
not it has a rigid body: `moved` (position or rotation bits changed),
`spawned` and `despawned` (the id is in one snapshot only), and
`velocity_changed` (linear velocity bits changed). The arena goal and the forage
drop site have a position only, so they can appear in `moved`; the forage team
score has no pose, so it can appear only in `spawned` or `despawned`. A state's
`position`, `rotation` and `linvel` are `null` where the entity has none, and
`velocity_changed` omits an entity unless a velocity is present on at least one
side. A moved entry carries a component-wise `f32` `delta` (`to - from`), `null`
unless both sides have a position. Unchanged entities, such as static walls,
are omitted. Only pose and linear velocity are compared; scalar flags such as
`carrying`, `held` and `deposits` are not (read them with `world/query`). The
new methods are also MCP tools `search_rollout` and `snapshot_diff`.

Run the same-process 64-branch, 60-tick comparison against 128 sequential
fork/step calls with:

```text
cargo run --release -p engine-bench -- --no-write --suite search --reps 5 --json target/bench/search.json
```

The suite verifies matching reward bits and hashes and reports latency,
response bytes, call counts and persistent environment deltas.

## C ABI / Python

```bash
cargo build -p engine-ffi
python scripts/test_ffi.py                 # ABI v1 smoke test (unchanged)
python -I -m pytest python/tests           # package tests: numpy + pytest only
```

The header is `crates/engine-ffi/include/ai_engine.h`. Every function validates
pointers and lengths, catches panics, and returns `0` or a negative code;
`ai_engine_last_error()` carries a thread-local message.

### ABI v2 (additive; every v1 symbol is unchanged)

| Function | What it adds |
|---|---|
| `ai_engine_vec_create_ex(env_type, config_json, num_envs, seed, num_threads)` | the protocol's `config` object (same validation, so `1e20` is an error, not a crash) and a thread count; `1` steps inline with no pool |
| `ai_engine_vec_step2(...)` | `terminated` and `truncated` as separate byte arrays, an optional `final_obs` (the observation an episode ended on, before the auto-reset) and optional per-agent rewards; every buffer carries its length |
| `ai_engine_vec_spec_json` | dimensions, action bounds and names, observation field layout, `num_agents`, `max_episode_ticks` |
| `ai_engine_vec_reset_env(handle, index, seed, out_obs, len)` | an explicit-seed reset of one environment |
| `ai_engine_vec_reseed(handle, master_seed)` | sets the master seed and restarts the episode counts, so later derived resets (auto-resets included) depend on that seed alone |
| `ai_engine_vec_snapshot_env`, `ai_engine_vec_restore_env` | sealed snapshots with a size query; restore is atomic and refuses a corrupt, mismatching or finished-episode snapshot |
| `ai_engine_vec_world_hashes32`, `ai_engine_vec_set_hash_policy` | the full 32-byte BLAKE3 hashes; `OnDemand` hashing |
| `ai_engine_branch_rollout` | parallel what-if rollouts from one environment, root untouched, results independent of the thread count |

Buffers are passed with their length in elements; a null pointer, a wrong length,
an out-of-range index or overlapping buffers return `-1` before anything is
touched. Variable-size outputs use a size query (`NULL` with capacity `0`).

### Python (`python/`, ctypes + numpy)

```bash
cargo build --release -p engine-ffi
pip install -e "python[gymnasium]"         # or python[pettingzoo]; numpy alone gives ai_engine.VecEngine
```

```python
import ai_engine

envs = ai_engine.make_vec("physics_arena_3d", num_envs=8, seed=0)   # gymnasium.vector.VectorEnv
obs, info = envs.reset(seed=0)
obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
# autoreset_mode SAME_STEP: info["final_obs"][i] (mask info["_final_obs"]) is the
# observation the finished episode ended on; terminated and truncated are separate.

env = ai_engine.make_parallel(seed=0)      # PettingZoo ParallelEnv for multi_agent_forage
```

Gymnasium and PettingZoo are optional extras (`pyproject.toml`); `import ai_engine`
and `ai_engine.VecEngine` need only numpy. `examples/ppo_cleanrl_style.py` is a
CleanRL-style PPO that bootstraps truncated episodes from `final_obs`.

`python scripts/bench_ffi.py` (and `python python/tests/bench_vec.py`, its gate
suite) times `ai_engine_vec_step2` from Python against the in-process
`VecWorld` in the same run (alternating windows against a live baseline
process; single-thread runs pin both to one CPU). Gates: 256 environments on 8 threads reach at least 0.90x of the
in-process env-steps/s, and one environment on 1 thread costs at most 1.30x the
in-process per-call time. Build with `cargo build --release -p engine-ffi
--example vec_inproc` first. On a loaded host the harness reports `INCONCLUSIVE`
(exit 2) instead of a verdict; see WORKLOG P3-M1 for the measured ratios.

## Build modes

| Mode | Command | Contents |
|---|---|---|
| 1 — headless core | `cargo build` | ECS, physics, snapshots, environments |
| 2 — agents | `cargo build -p engine-protocol -p engine-ffi` | vectorized worlds, JSON-RPC/MCP, C ABI |
| 3 — vision | `cargo build --features vision-cpu` | deterministic CPU raycast camera |

`vision-gpu` is intentionally not implemented; the spec marks it optional and
the default build must stay GPU- and window-free.

<!-- BENCHMARKS:START -->
## Benchmarks

Measured on windows (Intel64 Family 6 Model 158 Stepping 13, GenuineIntel, 8 logical CPUs), 7 reps; contended: true.

| Metric | Median |
|---|---:|
| Single world, 100 bodies RSS | 5.35 MB |
| 128 -> 256 env marginal RSS | 74.2 KB/env |
| `st.arena.zero` ticks/s | 40180 (p10-p90: 36289-43740) |
| `vec.arena.zero.e64.t8` env-steps/s | 138827 |
| Snapshot create | 49.6 us |
| Snapshot restore | 110.0 us |

Full details, reproduction commands and result JSON: [BENCHMARKS.md](BENCHMARKS.md).
<!-- BENCHMARKS:END -->

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Research ADRs](docs/RESEARCH_ADR.md)
- [Invariants](INVARIANTS.md)
- [Task board](TASK_BOARD.md)
- [Worklog](WORKLOG.md)
- [Benchmarks](BENCHMARKS.md)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
