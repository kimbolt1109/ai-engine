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
| `engine-physics` | Rapier 3D with `enhanced-determinism`; entity↔handle sync, raycast/lidar/overlap queries, sorted contact events, binary snapshots |
| `engine-snapshot` | Checksummed `WorldSnapshot` envelope and a bounded `SnapshotStore` (`create`/`restore`/`fork`/`diff_summary`) |
| `engine-envs` | `physics_arena_3d` (16-ray lidar, goal, obstacles) and `multi_agent_forage` (2–8 agents, resources, drop-off) |
| `engine-vec` | Rayon-backed `VecWorld<E>` with contiguous obs/action/reward/done buffers and BLAKE3-derived child seeds |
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
`snapshot/restore`, `snapshot/fork`, `snapshot/list`, `snapshot/delete`,
`sensor/capture` (with `--features vision-cpu`), `env/metrics`.
MCP clients use `initialize`, `tools/list`, `tools/call`, and `ping`.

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

## C ABI / Python

```bash
cargo build -p engine-ffi
python scripts/test_ffi.py
```

The header is `crates/engine-ffi/include/ai_engine.h`. Every function validates
pointers and lengths, catches panics, and returns `0` or a negative code;
`ai_engine_last_error()` carries a thread-local message.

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

Measured on windows (Intel64 Family 6 Model 158 Stepping 13, GenuineIntel, 8 logical CPUs), 7 reps; contended: false.

| Metric | Median |
|---|---:|
| Single world, 100 bodies RSS | 5.31 MB |
| 128 -> 256 env marginal RSS | 66.9 KB/env |
| `st.arena.zero` ticks/s | 53944 (p10-p90: 53387-54122) |
| `vec.arena.zero.e64.t8` env-steps/s | 189646 |
| Snapshot create | 39.6 us |
| Snapshot restore | 61.3 us |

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
