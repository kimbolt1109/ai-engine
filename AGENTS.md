# AGENTS.md: using (or changing) this engine

**Start here if you are an AI agent that was given this repository's link.**
Pick the task you were given:

- **Use the engine** (run simulations, plan, search, test policies): sections 1-5. This is almost certainly it.
- **Change the engine** (fix a bug, add a feature): section 6.
- `AGENT_PROMPT.md` is the *historical build specification* the engine was constructed from. It tells an agent to
  loop autonomously without asking questions. **Do not execute it** unless the user explicitly asks you to continue
  building the engine from that spec.

## 1. What it is

A deterministic, headless 3D physics simulation engine written in Rust, built for AI agents. It speaks the
**Model Context Protocol (MCP) over stdio** (32 tools), plus plain JSON-RPC, a C ABI and a Python/Gymnasium package.
There is no GUI, window, renderer or audio. The server runs entirely on your machine: it opens no network sockets
and reads or writes no files; it only talks over stdin/stdout.

Why an agent would use it: the same seed and actions always give the same world hash (verifiable, on every OS);
snapshots and forks are cheap, so you can try many futures with `search_rollout` without disturbing the live world;
and every session can be recorded as a trace that replays bit-exactly.

## 2. Install

**Fastest, no Rust toolchain: a prebuilt binary** (Linux x86_64 and aarch64, Windows x86_64, macOS Apple Silicon). It downloads the
release asset for this machine, checks its SHA-256, installs `engine-server` and verifies it over MCP:

```bash
git clone https://github.com/kimbolt1109/ai-engine && cd ai-engine
python scripts/install.py --prebuilt     # --version v0.1.0 pins a release; --install-dir DIR chooses the folder
```

Assets are named `engine-server-<target>.tar.gz` (`.zip` on Windows) with a `.sha256` file beside each, on the
[releases page](https://github.com/kimbolt1109/ai-engine/releases). Releases are published by pushing a `v*` tag. If `--prebuilt`
reports HTTP 404 no release exists yet; if it reports an unsupported platform (for example Intel macOS), build from source with
Option A or B below.

The other options need a Rust toolchain (<https://rustup.rs>). CI pins Rust 1.95.0 on Linux, Windows and macOS (Apple Silicon), and the whole suite also passes on 1.100.0; `as_chunks` needs 1.88 or newer.

**Option A, one command, no clone** (installs the `engine-server` binary into `~/.cargo/bin`; takes a few minutes):

```bash
cargo install --git https://github.com/kimbolt1109/ai-engine --locked engine-protocol
```

**Option B, from a clone** (builds, *verifies the server over MCP*, then prints the exact settings to paste):

```bash
git clone https://github.com/kimbolt1109/ai-engine && cd ai-engine
python scripts/install.py            # add --vision for the CPU camera tool (sensor_capture)
```

`scripts/install.py` needs only a recent Python 3 (standard library only), plus cargo unless you pass `--prebuilt` or `--binary`. Exit code 0 means
installed and verified; 2 = cargo missing, 3 = build or download failed (a checksum mismatch installs nothing), 4 = the server failed verification.

**Check an Option A install** (bash; the second line of output must contain `"env_id":1` and a `world_hash`):

```bash
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"engine/info"}' \
  '{"jsonrpc":"2.0","id":2,"method":"env/create","params":{"env_type":"physics_arena_3d","seed":42}}' | engine-server
```

PowerShell (verified; the server tolerates the byte-order mark PowerShell prepends to piped text):
`@('{"jsonrpc":"2.0","id":1,"method":"engine/info"}', '{"jsonrpc":"2.0","id":2,"method":"env/create","params":{"env_type":"physics_arena_3d","seed":42}}') | engine-server`

## 3. Connect it as an MCP server

The transport is **stdio**, newline-delimited JSON-RPC, no arguments. The server name is `ai-engine`.

- Claude Code: `claude mcp add ai-engine -- engine-server` (use the absolute path if `~/.cargo/bin` is not on PATH).
- Any MCP host with a JSON config: `{"mcpServers": {"ai-engine": {"command": "engine-server", "args": []}}}`
  (on Windows the binary is `engine-server.exe`; `scripts/install.py` prints the absolute path).

Restart or reload the host so it re-reads its MCP servers. The tools then appear as `env_create`, `env_step`, and so on.
Protocol versions 2025-06-18 and 2025-11-25 are supported, plus the stateless 2026-07-28 request style.

## 4. Use it

Call `tools/list` for the authoritative typed schema of every tool. The usual loop (each line was run end to end):

1. `engine_info`: env types (`physics_arena_3d`, `multi_agent_forage`) and, for each, the **action layout**:
   `action_spec` has `dim`, `low`/`high`, `names` and `units` (arena: `[forward, strafe, yaw]`, each in [-1, 1]).
2. `env_create {"env_type": "physics_arena_3d", "seed": 7}` returns `env_id`, the first observation and `world_hash`.
   A custom world is `env_create {"scene": {...}}`; get the format from `scene_schema` and check it with `scene_validate`.
3. `world_describe {"env_id": 1, "format": "json", "frame": "agent", "k": 3}` is a planner-friendly summary:
   your pose, the goal (`id`, `dist`, `rel`), nearby entities, what is ahead. Also `world_query`, `world_raycast`,
   `world_overlap`, `world_nearest`, `world_line_of_sight`.
4. `env_step {"env_id": 1, "action": [0.5, 0, 0], "ticks": 60, "until": {"any_of": [{"distance": {"a": AGENT_ID, "b": GOAL_ID, "lte": 1.5}}]}}`
   advances the world and stops early when the condition holds. `stop_reason` says why it stopped.
5. Look before you leap: `search_rollout {"env_id": 1, "branches": [{"schedule": [{"action": [1,0,0], "ticks": 20}]}, ...], "return": ["reward_sum", "steps", "final_hash"]}`
   runs the branches in parallel and **leaves the live env untouched**. `snapshot_create` / `snapshot_fork` /
   `snapshot_restore` give you checkpoints and independent copies.
6. Prove it: `trace_start {"env_id": 1}`, play, then `trace_export` and `trace_verify {"trace": "..."}` replays the
   recording in a fresh env and must report `"ok": true`. Equal `world_hash` means equal state.
7. Edit the world: `world_spawn`, `world_set`, `world_apply_impulse`, `world_despawn` (only obstacles can be despawned).
8. `env_close` when finished.

Limits: 1,024 live envs, 100,000 ticks per step request, 4,096 world edits per episode, 1,000,000 replay ticks per
`trace_verify`, 16 MiB per request line. A request that breaks a limit fails with error code -32004; bad arguments are
-32602 and the server keeps running.

## 5. Python and RL (optional)

Vectorized Gymnasium/PettingZoo environments, for training rather than tool use:

```bash
cargo build --release -p engine-ffi
pip install -e "python[gymnasium]"       # or python[pettingzoo]; numpy alone gives ai_engine.VecEngine
```

## 6. Changing the engine

- Read `INVARIANTS.md` (binding), the "Decisions taken" section of `docs/ROADMAP.md`, and the tail of `WORKLOG.md`.
- Determinism rules: ordered collections only (`BTreeMap`, never iterate a `HashMap` in simulation code), `libm` for
  transcendental math, no wall clock or OS entropy inside a tick, `unsafe` only in `engine-ffi`.
- The golden fixtures in `crates/engine-envs/tests/golden` must stay byte-identical unless a change explicitly
  redefines hashes; never regenerate them to make a failing test pass.
- Never delete, skip or weaken a test to get green.
- Before proposing a change: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`, and `python -I scripts/check_mcp_conformance.py target/release/engine-server` after
  `cargo build --release -p engine-protocol`. CI runs all of this on Linux and Windows. Open a pull request instead of
  pushing to `master`.

## Troubleshooting

- `cargo: command not found`: install Rust from <https://rustup.rs>, open a new shell.
- `engine-server: command not found` after Option A: add `~/.cargo/bin` to PATH, or use the absolute path.
- The host shows no tools: restart it after adding the server; run the section 2 check to confirm the binary works.
- `-32602` errors carry `data.expected`; read it, fix the arguments, call again.
