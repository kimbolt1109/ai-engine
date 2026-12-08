"""Numpy-only tests of the ai_engine package and the engine-ffi ABI v2.

Run with `python -I -m pytest python/tests`. They need the shared library
(`cargo build -p engine-ffi`, or `--release`) and neither Gymnasium nor
PettingZoo; the adapters are tested in `test_gym.py` when those are installed.
"""

from __future__ import annotations

import gc
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import ai_engine
from ai_engine import AIEngineError, VecEngine
from ai_engine._ffi import load_library

ROOT = pathlib.Path(__file__).resolve().parents[2]
PYTHON_DIR = ROOT / "python"
GOLDEN_TABLE = ROOT / "crates" / "engine-envs" / "tests" / "golden" / "trajectories.txt"

ARENA = "physics_arena_3d"
FORAGE = "multi_agent_forage"
MASK64 = (1 << 64) - 1


def bits(array: np.ndarray) -> np.ndarray:
    """The raw bit patterns of a float32 array, so -0.0 and 0.0 differ."""
    return np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)


def scripted(step: int, count: int) -> np.ndarray:
    """Deterministic actions in [-1, 1] from integers only."""
    return np.array([((step * 7 + slot * 3) % 17) / 8.0 - 1.0 for slot in range(count)], dtype=np.float32)


# --------------------------------------------------------------------------- spec


def test_importing_the_package_does_not_import_gymnasium():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import ai_engine; "
        "assert 'gymnasium' not in sys.modules and 'pettingzoo' not in sys.modules; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(PYTHON_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_spec_reports_dimensions_bounds_and_names():
    with VecEngine(ARENA, 2, seed=1) as arena:
        spec = arena.spec
        assert spec["abi_version"] == 2
        assert (arena.obs_dim, arena.action_dim, arena.num_agents) == (29, 3, 1)
        assert arena.agents_per_env == 0 and arena.agent_rewards is None
        assert spec["action"]["low"] == [-1.0, -1.0, -1.0]
        assert spec["action"]["high"] == [1.0, 1.0, 1.0]
        assert spec["action"]["names"] == ["forward", "strafe", "yaw"]
        assert spec["observation"]["low"] is None and spec["observation"]["high"] is None
        assert [field["name"] for field in spec["observation"]["fields"]] == ["lidar", "ego", "target"]
        assert arena.max_episode_ticks == 900
    with VecEngine(FORAGE, 2, seed=1) as forage:
        assert (forage.obs_dim, forage.action_dim, forage.num_agents) == (92, 12, 4)
        assert forage.agents_per_env == 4
        assert forage.agent_rewards.shape == (2, 4)
        assert forage.spec["agent_obs_dim"] == 23 and forage.spec["agent_action_dim"] == 3
        assert forage.spec["action"]["names"][:3] == ["agent_0.forward", "agent_0.strafe", "agent_0.yaw"]


def test_config_and_thread_count_reach_the_engine():
    with VecEngine(ARENA, 1, config={"max_episode_ticks": 30, "lidar_rays": 8}, num_threads=1) as engine:
        assert engine.max_episode_ticks == 30
        assert engine.obs_dim == 8 + 9 + 4
        assert engine.num_threads == 1
    with VecEngine(FORAGE, 1, config='{"num_agents": 3}') as engine:
        assert engine.num_agents == 3 and engine.action_dim == 9
    for config, needle in [
        ({"num_agent": 8}, "unknown config keys"),
        ({"arena_half_extent": 1e20}, "arena_half_extent"),
        ({"lidar_rays": 7}, "lidar_rays"),
        ("{not json", "JSON"),
    ]:
        with pytest.raises(AIEngineError, match=needle):
            VecEngine(ARENA, 1, config=config)
    with pytest.raises(AIEngineError, match="unknown env_type"):
        VecEngine("not_an_env", 1)
    with pytest.raises(AIEngineError):
        VecEngine(ARENA, 0)
    with pytest.raises(AIEngineError, match="num_threads"):
        VecEngine(ARENA, 1, num_threads=257)


# ------------------------------------------------------------------ v1 compatibility


def test_v1_abi_matches_v2_on_a_twin_world():
    lib = load_library()
    n = 3
    v1 = lib.ai_engine_vec_create(ARENA.encode(), n, 77)
    assert v1
    try:
        obs_dim = lib.ai_engine_vec_obs_dim(v1)
        action_dim = lib.ai_engine_vec_action_dim(v1)
        obs1 = np.zeros((n, obs_dim), dtype=np.float32)
        rewards1 = np.zeros(n, dtype=np.float32)
        done1 = np.zeros(n, dtype=np.uint8)
        hashes1 = np.zeros(n, dtype=np.uint64)
        with VecEngine(ARENA, n, seed=77, num_threads=1) as v2:
            assert (obs_dim, action_dim) == (v2.obs_dim, v2.action_dim)
            # VecEngine resets once more after construction so `obs` is valid;
            # bring the v1 twin to the same point.
            assert lib.ai_engine_vec_reset_all(v1, obs1.ctypes.data, obs1.size) == 0
            assert np.array_equal(bits(obs1), bits(v2.obs))
            actions = np.zeros((n, action_dim), dtype=np.float32)
            for step in range(300):
                for env in range(n):
                    actions[env] = scripted(step + env, action_dim)
                code = lib.ai_engine_vec_step(
                    v1, actions.ctypes.data, actions.size, obs1.ctypes.data,
                    rewards1.ctypes.data, done1.ctypes.data,
                )
                assert code == 0
                v2.step(actions)
                assert np.array_equal(bits(obs1), bits(v2.obs)), step
                assert np.array_equal(bits(rewards1), bits(v2.rewards)), step
                assert np.array_equal(done1, (v2.terminated | v2.truncated)), step
            assert lib.ai_engine_vec_world_hashes(v1, hashes1.ctypes.data, n) == 0
            expected = v2.world_hashes()[:, :8].copy().view("<u8").reshape(n)
            assert np.array_equal(hashes1, expected)
    finally:
        lib.ai_engine_vec_destroy(v1)


# ------------------------------------------------------------- golden hash bytes


def splitmix64(value: int) -> int:
    x = (value + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def golden_action(salt: int, seed: int, from_tick: int, count: int) -> np.ndarray:
    """The action table of crates/engine-envs/tests/golden.rs (pure integers)."""
    phase = from_tick // 20
    values = []
    for slot in range(count):
        mixed = splitmix64(salt ^ splitmix64(seed ^ splitmix64((phase << 16) | slot)))
        values.append(((mixed >> 33) % 17 - 8) / 8.0)
    return np.array(values, dtype=np.float32)


def read_golden_rows():
    rows = {}
    for line in GOLDEN_TABLE.read_text().splitlines():
        parts = line.split()
        if len(parts) == 6 and parts[0] in (ARENA, FORAGE):
            rows[(parts[0], int(parts[1]), int(parts[2]))] = parts[3]
    return rows


@pytest.mark.parametrize("env_type,salt", [(ARENA, 0xA2), (FORAGE, 0xF0)])
def test_world_hashes32_equal_the_committed_rust_world_hash_bytes(env_type, salt):
    """Drive the golden action table through the Python API and compare the
    32-byte hashes with the ones the Rust golden test committed (D13)."""
    rows = read_golden_rows()
    with VecEngine(env_type, 1, config={"max_episode_ticks": 100_000}, num_threads=1) as engine:
        for seed in (1, 2, 3):
            engine.reset_env(0, seed)
            assert engine.world_hashes()[0].tobytes().hex() == rows[(env_type, seed, 0)], (seed, 0)
            for from_tick in range(1000):
                engine.actions[0] = golden_action(salt, seed, from_tick, engine.action_dim)
                engine.step_into()
                tick = from_tick + 1
                if tick in (1, 100, 1000):
                    assert engine.world_hashes()[0].tobytes().hex() == rows[(env_type, seed, tick)], (seed, tick)
                assert not engine.terminated[0] and not engine.truncated[0]


# ------------------------------------------------- flags and final observations


def test_flags_and_final_obs_over_10000_steps_arena_truncation_at_tick_900():
    """Zero actions never reach the goal, so every episode is truncated at tick
    900. A twin world, rolled forward one tick without any auto-reset through
    `branch_rollout`, supplies the pre-reset observation independently."""
    zero = np.zeros((1, 1, 3), dtype=np.float32)
    truncations = []
    with VecEngine(ARENA, 1, seed=20261206) as engine, VecEngine(ARENA, 1, seed=20261206) as twin:
        episode_tick = 0
        for step in range(10_000):
            expect_end = episode_tick == 899
            oracle = twin.branch_rollout(0, zero, num_threads=1, final_obs=True, final_hash=True)
            engine.actions[...] = 0.0
            engine.step_into()
            twin.actions[...] = 0.0
            twin.step_into()
            assert not engine.terminated[0] and not oracle["terminated"][0], step
            assert bool(engine.truncated[0]) == bool(oracle["truncated"][0]) == expect_end, step
            assert engine.rewards[0].tobytes() == oracle["reward_sum"][0].tobytes()
            if expect_end:
                truncations.append(step + 1)
                assert np.array_equal(bits(engine.final_obs[0]), bits(oracle["final_obs"][0]))
                assert not np.array_equal(bits(engine.final_obs[0]), bits(engine.obs[0]))
                episode_tick = 0
            else:
                assert np.array_equal(bits(engine.final_obs[0]), bits(engine.obs[0]))
                episode_tick += 1
        assert np.array_equal(engine.world_hashes(), twin.world_hashes())
    assert truncations == [900 * episode for episode in range(1, 12)]


def test_terminated_and_truncated_are_separate_and_match_an_independent_oracle():
    config = {"max_episode_ticks": 60, "arena_half_extent": 4, "goal_radius": 1.6}
    n, steps = 2, 500
    seen_terminated = seen_truncated = 0
    with VecEngine(ARENA, n, seed=7, config=config) as engine, VecEngine(ARENA, n, seed=7, config=config) as twin:
        for step in range(steps):
            actions = np.stack([scripted(step * 5 + env, 3) for env in range(n)])
            oracle = [
                twin.branch_rollout(env, actions[env].reshape(1, 1, 3), num_threads=1, final_obs=True)
                for env in range(n)
            ]
            engine.step(actions)
            twin.step(actions)
            for env in range(n):
                assert bool(engine.terminated[env]) == bool(oracle[env]["terminated"][0]), (step, env)
                assert bool(engine.truncated[env]) == bool(oracle[env]["truncated"][0]), (step, env)
                assert engine.rewards[env].tobytes() == oracle[env]["reward_sum"][0].tobytes()
                ended = engine.terminated[env] or engine.truncated[env]
                expected = oracle[env]["final_obs"][0] if ended else engine.obs[env]
                assert np.array_equal(bits(engine.final_obs[env]), bits(expected)), (step, env)
                seen_terminated += int(engine.terminated[env])
                seen_truncated += int(engine.truncated[env])
    assert seen_terminated > 0 and seen_truncated > 0, (seen_terminated, seen_truncated)


def test_agent_rewards_are_per_agent_and_sum_to_the_reward():
    with VecEngine(FORAGE, 3, seed=5, config={"max_episode_ticks": 40}) as engine:
        ended = 0
        for step in range(200):
            actions = np.stack([scripted(step + env, engine.action_dim) for env in range(3)])
            engine.step(actions)
            for env in range(3):
                total = np.float32(0.0)
                for value in engine.agent_rewards[env]:
                    total = np.float32(total + value)
                assert total.tobytes() == engine.rewards[env].tobytes(), (step, env)
            ended += int(engine.truncated.sum())
        assert ended >= 15
    with VecEngine(ARENA, 1) as arena:
        assert arena.agent_rewards is None


# ------------------------------------------------------- state: reset / snapshot


def test_explicit_seed_reset_is_deterministic_and_local():
    with VecEngine(ARENA, 2, seed=3) as engine:
        for step in range(5):
            engine.step(np.stack([scripted(step, 3), scripted(step + 1, 3)]))
        other = engine.obs[1].copy()
        first = engine.reset_env(0, 99).copy()
        for step in range(7):
            engine.step(np.stack([scripted(step, 3), scripted(step + 1, 3)]))
        second = engine.reset_env(0, 99).copy()
        assert np.array_equal(bits(first), bits(second))
        assert not np.array_equal(bits(engine.obs[1]), bits(other))
        assert engine.reset_env(0, 100).tobytes() != first.tobytes()
        with pytest.raises(AIEngineError, match="out of range"):
            engine.reset_env(2, 1)


def test_snapshot_restore_round_trip_and_atomic_rejection():
    with VecEngine(ARENA, 2, seed=21) as engine:
        for step in range(30):
            engine.step(np.stack([scripted(step, 3), scripted(step + 4, 3)]))
        snapshot = engine.snapshot_env(1)
        assert 1_000 < len(snapshot) < 100_000
        hash_then = engine.world_hashes()[1].copy()
        obs_then = engine.obs[1].copy()
        continued = []
        for step in range(30, 50):
            engine.step(np.stack([scripted(step, 3), scripted(step + 4, 3)]))
            continued.append(engine.obs[1].copy())
        assert not np.array_equal(engine.world_hashes()[1], hash_then)

        restored = engine.restore_env(1, snapshot)
        assert np.array_equal(bits(restored), bits(obs_then))
        assert np.array_equal(engine.world_hashes()[1], hash_then)
        for offset, step in enumerate(range(30, 50)):
            engine.step(np.stack([scripted(step, 3), scripted(step + 4, 3)]))
            assert np.array_equal(bits(engine.obs[1]), bits(continued[offset])), step

        before = engine.world_hashes().copy()
        corrupt = bytearray(snapshot)
        corrupt[len(corrupt) // 2] ^= 0x40
        for label, bad in (("corrupt", bytes(corrupt)), ("truncated", snapshot[:-9]), ("garbage", b"\x01\x02\x03")):
            with pytest.raises(AIEngineError):
                engine.restore_env(0, bad)
            assert np.array_equal(engine.world_hashes(), before), label
        with VecEngine(FORAGE, 1) as forage:
            with pytest.raises(AIEngineError):
                engine.restore_env(0, forage.snapshot_env(0))
        assert np.array_equal(engine.world_hashes(), before)


def test_branch_rollout_is_thread_independent_and_leaves_the_world_unchanged():
    with VecEngine(ARENA, 2, seed=33, config={"max_episode_ticks": 45}, num_threads=2) as engine:
        for step in range(20):
            engine.step(np.stack([scripted(step, 3), scripted(step + 1, 3)]))
        before = engine.world_hashes().copy()
        branches, ticks = 6, 40
        actions = np.stack(
            [np.stack([scripted(branch * ticks + tick, 3) for tick in range(ticks)]) for branch in range(branches)]
        )
        one = engine.branch_rollout(1, actions, num_threads=1, final_hash=True, final_obs=True)
        many = engine.branch_rollout(1, actions, num_threads=4, final_hash=True, final_obs=True)
        for key in one:
            assert np.array_equal(one[key], many[key]), key
        assert np.array_equal(engine.world_hashes(), before)
        assert (one["steps"] < ticks).all(), "a 45-tick episode that is 20 ticks in ends first"
        assert (one["terminated"] | one["truncated"]).all()
        # One tick of a rollout is exactly one real step of the same action.
        probe = engine.branch_rollout(1, actions[:1, :1], final_obs=True)
        engine.step(np.stack([np.zeros(3, dtype=np.float32), actions[0, 0]]))
        assert np.array_equal(bits(engine.obs[1]), bits(probe["final_obs"][0]))
        with pytest.raises(AIEngineError, match="actions must have shape"):
            engine.branch_rollout(1, np.zeros((2, 3, 5), dtype=np.float32))
        with pytest.raises(AIEngineError, match="gamma"):
            engine.branch_rollout(1, actions, gamma=2.0)


# ------------------------------------------------------ policy, threads, errors


def test_on_demand_hash_policy_returns_the_same_hashes():
    with VecEngine(ARENA, 3, seed=11, num_threads=2) as every, VecEngine(ARENA, 3, seed=11, num_threads=2) as lazy:
        lazy.set_hash_policy("on_demand")
        for step in range(120):
            actions = np.stack([scripted(step + env, 3) for env in range(3)])
            every.step(actions)
            lazy.step(actions)
            if step % 40 == 39:
                assert np.array_equal(every.world_hashes(), lazy.world_hashes()), step
        assert np.array_equal(bits(every.obs), bits(lazy.obs))
        with pytest.raises(AIEngineError, match="hash policy"):
            lazy.set_hash_policy(7)
        with pytest.raises(KeyError):
            lazy.set_hash_policy("sometimes")


def test_thread_count_does_not_change_trajectories():
    n = 6
    with VecEngine(ARENA, n, seed=5, num_threads=1) as one, VecEngine(ARENA, n, seed=5, num_threads=8) as many:
        for step in range(150):
            actions = np.stack([scripted(step + env, 3) for env in range(n)])
            one.step(actions)
            many.step(actions)
            assert np.array_equal(bits(one.obs), bits(many.obs)), step
            assert np.array_equal(bits(one.rewards), bits(many.rewards)), step
        assert np.array_equal(one.world_hashes(), many.world_hashes())


def test_bad_arguments_raise_instead_of_crashing_and_change_nothing():
    engine = VecEngine(ARENA, 2, seed=1)
    before = engine.world_hashes().copy()
    with pytest.raises(AIEngineError, match="shape"):
        engine.step(np.zeros((2, 5), dtype=np.float32))
    engine.actions[0, 0] = float("nan")
    with pytest.raises(AIEngineError, match="finite"):
        engine.step_into()
    assert np.array_equal(engine.world_hashes(), before), "a rejected step must not advance the world"
    engine.close()
    engine.close()
    assert engine.closed
    for call in (engine.step_into, engine.reset_all, engine.world_hashes):
        with pytest.raises(AIEngineError, match="closed"):
            call()


def test_library_is_the_abi_v2_build():
    lib = load_library()
    assert lib.ai_engine_version().decode().count(".") == 2
    # The v1 symbols are still exported next to the v2 ones.
    for name in (
        "ai_engine_vec_create", "ai_engine_vec_step", "ai_engine_vec_world_hashes",
        "ai_engine_vec_create_ex", "ai_engine_vec_step2", "ai_engine_vec_spec_json",
        "ai_engine_vec_reset_env", "ai_engine_vec_snapshot_env", "ai_engine_vec_restore_env",
        "ai_engine_vec_world_hashes32", "ai_engine_vec_set_hash_policy", "ai_engine_branch_rollout",
        "ai_engine_vec_reseed",
    ):
        assert hasattr(lib, name), name
    assert ai_engine.find_library().is_file()


# ------------------------------------------------------------ buffer lifetimes


def assert_native_addresses_are_the_attributes(engine):
    """The addresses the library was given are those of the arrays the public
    attributes return, so a step writes exactly where the caller reads."""
    args = engine._step_args
    expected = [
        engine.actions, engine.obs, engine.rewards, engine.terminated, engine.truncated, engine.final_obs,
    ]
    assert [args[index] for index in (1, 3, 5, 7, 9, 11)] == [array.ctypes.data for array in expected]
    agent = engine.agent_rewards
    assert args[13] == (agent.ctypes.data if agent is not None else None)


def test_buffers_cannot_be_rebound_so_the_native_pointers_never_go_stale():
    # The library keeps the raw addresses of these arrays. Rebinding an attribute
    # would leave it reading or writing the old array, which numpy frees as soon
    # as nothing else references it. The attributes are read-only instead.
    for env_type in (ARENA, FORAGE):
        with VecEngine(env_type, 2, seed=1) as engine:
            names = ["obs", "rewards", "terminated", "truncated", "final_obs", "agent_rewards"]
            for name in names:
                original = getattr(engine, name)
                replacement = None if original is None else np.zeros_like(original)
                with pytest.raises(AttributeError, match="fixed buffer"):
                    setattr(engine, name, replacement)
                with pytest.raises(AttributeError, match="fixed buffer"):
                    delattr(engine, name)
                assert getattr(engine, name) is original, name
            assert_native_addresses_are_the_attributes(engine)

            # A step still lands in the arrays the attributes return.
            before = engine.obs.copy()
            for step in range(3):
                engine.step(np.stack([scripted(step + env, engine.action_dim) for env in range(2)]))
            assert not np.array_equal(bits(engine.obs), bits(before))
            assert_native_addresses_are_the_attributes(engine)
            gc.collect()
            engine.step_into()


def test_assigning_actions_copies_into_the_fixed_buffer_and_takes_effect():
    with VecEngine(ARENA, 2, seed=5) as engine, VecEngine(ARENA, 2, seed=5) as twin:
        buffer = engine.actions
        for step in range(5):
            wanted = np.stack([scripted(step, 3), scripted(step + 1, 3)])
            engine.actions = wanted
            assert engine.actions is buffer, "assignment copies in; the array stays the same object"
            assert np.array_equal(buffer, wanted)
            engine.step_into()
            twin.step(wanted)
            assert np.array_equal(bits(engine.obs), bits(twin.obs)), step
            assert np.array_equal(bits(engine.rewards), bits(twin.rewards)), step
            assert_native_addresses_are_the_attributes(engine)
        assert np.array_equal(engine.world_hashes(), twin.world_hashes())

        engine.actions += 0.25  # the augmented form goes through the setter too
        assert engine.actions is buffer and np.array_equal(buffer, wanted + np.float32(0.25))
        engine.actions = 0.0  # broadcasts, like `engine.actions[...] = 0.0`
        assert engine.actions is buffer and not buffer.any()
        with pytest.raises(ValueError):
            engine.actions = np.zeros((3, 3), dtype=np.float32)
        assert engine.actions is buffer and not buffer.any()
        assert_native_addresses_are_the_attributes(engine)


# ----------------------------------------------------------------------- seeding


def seeded_trace(master, warmup, reseed, threads=1):
    """Observations, flags and final hashes of 40 steps of 7-tick episodes after
    an optional `reseed` and an explicit reset of every environment."""
    with VecEngine(ARENA, 3, seed=master, config={"max_episode_ticks": 7}, num_threads=threads) as engine:
        def actions(step):
            return np.stack([scripted(step + env, 3) for env in range(3)])

        for step in range(warmup):
            engine.step(actions(step))
        if reseed is not None:
            engine.reseed(reseed)
        for index in range(3):
            engine.reset_env(index, 1000 + index)
        trace, ends = [], 0
        for step in range(40):
            engine.step(actions(step))
            ends += int(engine.truncated.sum())
            trace.append(
                (
                    bits(engine.obs).tobytes(),
                    engine.rewards.tobytes(),
                    engine.terminated.tobytes(),
                    engine.truncated.tobytes(),
                    bits(engine.final_obs).tobytes(),
                )
            )
        return trace, engine.world_hashes().tobytes(), ends


def test_reseed_makes_auto_resets_a_function_of_the_new_seed_only():
    reference = seeded_trace(1, 3, 77)
    assert reference[2] >= 3 * 5, "40 steps of 7-tick episodes cross at least 5 auto-resets per env"
    # Other construction seeds, histories and thread counts, same reseed: the
    # same bytes at every step, across every auto-reset.
    for master, warmup, threads in [(2, 11, 1), (99, 0, 2), (2**64 - 1, 20, 4)]:
        assert seeded_trace(master, warmup, 77, threads) == reference, (master, warmup, threads)
    # Controls: without the reseed the same histories diverge at the first
    # auto-reset, and another reseed value gives another run.
    assert seeded_trace(1, 3, None)[0] != seeded_trace(2, 11, None)[0]
    assert seeded_trace(1, 3, 78)[0] != reference[0]

    with VecEngine(ARENA, 2, seed=1) as first, VecEngine(ARENA, 2, seed=2) as second:
        first.reseed(9)
        second.reseed(9)
        assert np.array_equal(bits(first.reset_all()), bits(second.reset_all()))
        first.close()
        with pytest.raises(AIEngineError, match="closed"):
            first.reseed(1)
