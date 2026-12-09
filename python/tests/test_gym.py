"""Gymnasium and PettingZoo adapter tests.

They are skipped when the optional extras are not installed, so the numpy-only
suite (`python -I -m pytest python/tests`) stays green without them. With the
extras installed they run the official conformance tools:
`gymnasium.utils.env_checker.check_env` and `pettingzoo.test.parallel_api_test`.
"""

from __future__ import annotations

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

import ai_engine  # noqa: E402  (after the skip so a missing extra skips cleanly)
from gymnasium.utils.env_checker import check_env  # noqa: E402
from gymnasium.vector import AutoresetMode, VectorEnv  # noqa: E402


def test_single_env_passes_gymnasium_check_env():
    for env_type in ("physics_arena_3d", "multi_agent_forage"):
        env = ai_engine.make(env_type, seed=3)
        try:
            check_env(env.unwrapped, skip_render_check=True)
        finally:
            env.close()


def test_vector_env_declares_same_step_autoreset_and_box_spaces():
    envs = ai_engine.make_vec("physics_arena_3d", num_envs=4, seed=1)
    try:
        assert isinstance(envs, VectorEnv)
        assert envs.metadata["autoreset_mode"] == AutoresetMode.SAME_STEP
        assert envs.autoreset_mode == AutoresetMode.SAME_STEP
        single = envs.single_action_space
        assert single.shape == (3,) and single.dtype == np.float32
        assert (single.low == -1.0).all() and (single.high == 1.0).all()
        assert envs.single_observation_space.shape == (29,)
        assert envs.observation_space.shape == (4, 29)
        assert envs.action_space.shape == (4, 3)
    finally:
        envs.close()


def test_reset_seed_is_deterministic_and_seeds_each_env_differently():
    first = ai_engine.make_vec("physics_arena_3d", num_envs=3, seed=0)
    second = ai_engine.make_vec("physics_arena_3d", num_envs=3, seed=99)
    try:
        a, _ = first.reset(seed=42)
        b, _ = second.reset(seed=42)
        assert np.array_equal(a, b), "same reset seed, same observations"
        assert not np.array_equal(a[0], a[1]), "env i gets seed + i"
        c, _ = first.reset(seed=43)
        assert not np.array_equal(a, c)
        # Unseeded resets are reproducible from the construction seed.
        x = ai_engine.make_vec("physics_arena_3d", num_envs=2, seed=5)
        y = ai_engine.make_vec("physics_arena_3d", num_envs=2, seed=5)
        assert np.array_equal(x.reset()[0], y.reset()[0])
        x.close()
        y.close()
    finally:
        first.close()
        second.close()


def test_info_final_obs_flags_and_separate_terminated_truncated():
    config = {"max_episode_ticks": 25}
    envs = ai_engine.make_vec("physics_arena_3d", num_envs=3, seed=2, config=config)
    try:
        envs.reset(seed=0)
        zero = np.zeros(envs.action_space.shape, dtype=np.float32)
        previous = None
        for step in range(1, 76):
            obs, reward, terminated, truncated, info = envs.step(zero)
            assert terminated.dtype == np.bool_ and truncated.dtype == np.bool_
            assert reward.dtype == np.float32 and obs.dtype == np.float32
            if step % 25 != 0:
                assert not truncated.any() and "final_obs" not in info, step
                assert not terminated.any()
            else:
                assert truncated.all() and not terminated.any(), step
                assert info["_final_obs"].all()
                final = np.stack(list(info["final_obs"]))
                assert final.shape == obs.shape and final.dtype == np.float32
                assert not np.array_equal(final, obs), "final_obs is the pre-reset observation"
                # The observation the episode ended on follows the previous step's.
                assert not np.array_equal(final, previous)
            previous = obs
    finally:
        envs.close()


def test_forage_vector_env_reports_per_agent_rewards_in_info():
    envs = ai_engine.make_vec(
        "multi_agent_forage", num_envs=2, seed=1, config={"max_episode_ticks": 30}
    )
    try:
        envs.reset(seed=0)
        zero = np.zeros(envs.action_space.shape, dtype=np.float32)
        for _ in range(35):
            _, reward, _, _, info = envs.step(zero)
            rewards = info["agent_rewards"]
            assert rewards.shape == (2, 4)
            assert np.allclose(rewards.sum(axis=1), reward, atol=1e-6)
    finally:
        envs.close()


def test_parallel_env_passes_the_pettingzoo_api_test():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    env = ai_engine.make_parallel(seed=0)
    try:
        parallel_api_test(env, num_cycles=1_000)
    finally:
        env.close()
    # A short horizon makes the episode end inside the test, so the "agents is
    # empty after the final step" part of the contract is exercised too.
    short = ai_engine.make_parallel(seed=0, config={"max_episode_ticks": 50})
    try:
        parallel_api_test(short, num_cycles=200)
        observations, _ = short.reset(seed=1)
        assert set(observations) == set(short.possible_agents)
        for _ in range(50):
            assert short.agents
            actions = {agent: short.action_space(agent).sample() for agent in short.agents}
            observations, rewards, terminated, truncated, infos = short.step(actions)
        assert not short.agents, "the episode ended at tick 50"
        assert all(truncated.values()) and not any(terminated.values())
        assert set(rewards) == set(short.possible_agents)
    finally:
        short.close()


def _run_vector(envs, seed, actions):
    """Reset with `seed`, then step every row of `actions`; the bytes of every
    returned value, the final observations included."""
    observations, _ = envs.reset(seed=seed)
    trace, ends = [observations.tobytes()], 0
    for step_actions in actions:
        obs, reward, terminated, truncated, info = envs.step(step_actions)
        finals = [np.asarray(row).tobytes() for row in info.get("final_obs", []) if row is not None]
        ends += int(terminated.sum() + truncated.sum())
        trace.append((obs.tobytes(), reward.tobytes(), terminated.tobytes(), truncated.tobytes(), finals))
    return trace, ends


def test_seeded_reset_makes_the_whole_run_reproducible_across_auto_resets():
    # reset(seed=s) must determine the auto-resets too, as Gymnasium's own
    # vector envs do: the same object run twice, and objects built with other
    # master seeds, give the same bytes at every step.
    config = {"max_episode_ticks": 8}
    actions = np.random.default_rng(0).uniform(-1, 1, size=(60, 3, 3)).astype(np.float32)
    first = ai_engine.make_vec("physics_arena_3d", num_envs=3, seed=0, config=config)
    second = ai_engine.make_vec("physics_arena_3d", num_envs=3, seed=99, config=config)
    try:
        run_a, ends = _run_vector(first, 42, actions)
        assert ends >= 3 * 7, "60 steps of 8-tick episodes cross at least 7 auto-resets per env"
        run_b, _ = _run_vector(first, 42, actions)
        run_c, _ = _run_vector(second, 42, actions)
        assert run_a == run_b == run_c
        assert _run_vector(first, 43, actions)[0] != run_a

        # One seed per environment: the whole list determines the run.
        listed, _ = _run_vector(first, [5, 6, 7], actions)
        assert _run_vector(second, [5, 6, 7], actions)[0] == listed
        assert _run_vector(first, [5, 6, 8], actions)[0] != listed
        with pytest.raises(ValueError, match="expected 3 seeds"):
            first.reset(seed=[1, 2])
        # An unseeded reset leaves the derived sequence running and stays reproducible.
        x = ai_engine.make_vec("physics_arena_3d", num_envs=3, seed=5, config=config)
        y = ai_engine.make_vec("physics_arena_3d", num_envs=3, seed=5, config=config)
        try:
            assert _run_vector(x, None, actions)[0] == _run_vector(y, None, actions)[0]
        finally:
            x.close()
            y.close()
    finally:
        first.close()
        second.close()


def test_single_env_seeded_reset_is_reproducible_when_stepping_past_the_end():
    config = {"max_episode_ticks": 6}
    actions = np.random.default_rng(1).uniform(-1, 1, size=(25, 3)).astype(np.float32)

    def run(env, seed):
        observation, _ = env.reset(seed=seed)
        trace = [observation.tobytes()]
        for action in actions:  # keeps going after the episode ends: the engine auto-resets
            observation, reward, terminated, truncated, _ = env.step(action)
            trace.append((observation.tobytes(), reward, terminated, truncated))
        return trace

    first = ai_engine.make("physics_arena_3d", seed=0, config=config)
    second = ai_engine.make("physics_arena_3d", seed=99, config=config)
    try:
        reference = run(first, 3)
        assert sum(item[3] for item in reference[1:]) >= 4, "several truncations"
        assert run(first, 3) == reference
        assert run(second, 3) == reference
        assert run(first, 4) != reference
    finally:
        first.close()
        second.close()


def test_parallel_env_seeded_reset_is_reproducible_through_state_after_the_end():
    pytest.importorskip("pettingzoo")
    config = {"max_episode_ticks": 15}

    def run(env, seed):
        observations, _ = env.reset(seed=seed)
        trace = [observations["agent_0"].tobytes()]
        while env.agents:
            actions = {agent: np.full(3, 0.3, dtype=np.float32) for agent in env.agents}
            observations, rewards, _, _, _ = env.step(actions)
            trace.append((observations["agent_0"].tobytes(), tuple(rewards.values())))
        trace.append(env.state().tobytes())  # the engine's auto-reset episode
        return trace

    first = ai_engine.make_parallel(seed=0, config=config)
    second = ai_engine.make_parallel(seed=99, config=config)
    try:
        reference = run(first, 8)
        assert run(first, 8) == reference
        assert run(second, 8) == reference
        assert run(first, 9) != reference
    finally:
        first.close()
        second.close()
