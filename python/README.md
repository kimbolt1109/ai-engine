# ai-engine (Python)

ctypes + numpy bindings for the engine's C ABI (`crates/engine-ffi`, ABI v2),
with optional Gymnasium and PettingZoo adapters.

```text
cargo build --release -p engine-ffi        # builds target/release/engine_ffi.dll | libengine_ffi.so
pip install -e "python[gymnasium]"         # or "python[pettingzoo]"; numpy alone gives ai_engine.VecEngine
```

The library is found next to the package, through `AI_ENGINE_LIB`, or in the
source tree's `target/release` and `target/debug` (the newest build wins).

```python
import ai_engine

envs = ai_engine.make_vec("physics_arena_3d", num_envs=8, seed=0)   # gymnasium.vector.VectorEnv
obs, info = envs.reset(seed=0)
obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
# SAME_STEP autoreset: info["final_obs"][i] is the observation the old episode ended on
# (where info["_final_obs"][i] is True); terminated and truncated are separate.

env = ai_engine.make_parallel(seed=0)                                # PettingZoo ParallelEnv (forage)
```

`ai_engine.VecEngine` is the numpy-only core: persistent buffers, `step_into()`
without a staging copy, per-environment `reset_env(index, seed)`, `reseed(seed)`,
`snapshot_env` / `restore_env`, `world_hashes()` (32-byte BLAKE3), `set_hash_policy`
and `branch_rollout` (parallel what-if rollouts that leave the world unchanged).
Its buffers (`obs`, `actions`, `rewards`, ...) are fixed arrays the library writes
into: read them or fill `actions` in place (`engine.actions[...] = a`); assigning
`actions` copies into the same array and assigning any other buffer raises
`AttributeError`.

Seeding: `reset(seed=s)` on the Gymnasium and PettingZoo wrappers makes the whole
run a function of `s`, auto-resets included (`reseed(s)` plus an explicit seed
`s + i` per environment); two seeded resets given the same actions are
bit-identical. `restore_env` refuses a snapshot of a finished episode (it could not
be stepped); use `reset_env` for a new episode.

Tests (numpy and pytest only): `python -I -m pytest python/tests`.
Benchmark against the in-process Rust world: `python python/tests/bench_vec.py`.
