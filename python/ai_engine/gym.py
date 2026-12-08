"""Gymnasium adapters: a `VectorEnv` (SAME_STEP autoreset) and a single `Env`.

Spaces come from the library's spec: actions are a float32 `Box` with the
environment's bounds; observations are an unbounded float32 `Box` (the engine
reports no observation bounds).

Seeding follows Gymnasium: a seeded reset makes the whole run a function of the
seed, auto-resets included. `reset(seed=s)` starts environment `i` from engine
seed `s + i`, re-seeds the vector env's `np_random` with `s`, and re-seeds the
engine's own derived sequence (`VecEngine.reseed(s)`: master seed `s`, episode
counts back to 0), so the seeds of every later `SAME_STEP` auto-reset depend on
`(s, environment index, episodes since this reset)` and on nothing that came
before, not on `make_vec(seed=...)` and not on how long the object has run. Two
`reset(seed=s)` runs given the same actions are bit-identical, in the same object
or in another one. `reset(seed=[s_0, ...])` (one seed per environment) starts
environment `i` from `s_i`; the engine keeps one master seed, so the auto-reset
seeds are then a function of the whole list (an auto-reset of environment `i`
depends on every entry, not only on `s_i`). `reset()` without a seed draws each
environment's seed from `np_random` (itself seeded by `make_vec(seed=...)` or the
last seeded reset) and leaves the derived sequence running, so an unseeded run is
reproducible too.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    from gymnasium.utils import seeding
    from gymnasium.vector import AutoresetMode, VectorEnv
    from gymnasium.vector.utils import batch_space
except ImportError as error:  # pragma: no cover - exercised without the extra
    raise ImportError(
        "ai_engine.gym needs Gymnasium: pip install 'ai-engine[gymnasium]'"
    ) from error

from ._ffi import VecEngine

__all__ = ["AIEngineEnv", "AIEngineVectorEnv"]

_SEED_BOUND = 2**63 - 1
_U64_MASK = (1 << 64) - 1


def _master_seed(seed: Union[int, Sequence[int]]) -> int:
    """The engine master seed for a seeded reset: the seed itself for an integer,
    and a fixed hash of the whole sequence otherwise (a pure function of the
    values, so it is the same on every platform and Python version)."""
    if isinstance(seed, (int, np.integer)):
        return int(seed) & _U64_MASK
    digest = hashlib.blake2b(digest_size=8)
    for value in seed:
        digest.update((int(value) & _U64_MASK).to_bytes(8, "little"))
    return int.from_bytes(digest.digest(), "little")


def _bound(values: Optional[Sequence[Optional[float]]], size: int, default: float) -> np.ndarray:
    """A spec bound as a float32 array: `null` (None) means `default` (+-inf)."""
    if values is None:
        return np.full(size, default, dtype=np.float32)
    return np.array([default if v is None else v for v in values], dtype=np.float32)


def _spaces(engine: VecEngine) -> Tuple[spaces.Box, spaces.Box]:
    spec = engine.spec
    action = spec["action"]
    action_space = spaces.Box(
        low=_bound(action["low"], engine.action_dim, -np.inf),
        high=_bound(action["high"], engine.action_dim, np.inf),
        dtype=np.float32,
    )
    observation = spec["observation"]
    observation_space = spaces.Box(
        low=_bound(observation.get("low"), engine.obs_dim, -np.inf),
        high=_bound(observation.get("high"), engine.obs_dim, np.inf),
        dtype=np.float32,
    )
    return observation_space, action_space


class AIEngineVectorEnv(VectorEnv):
    """`num_envs` engine environments behind the Gymnasium vector API.

    `step()` returns `(obs, reward, terminated, truncated, info)` with separate
    `terminated` and `truncated` boolean arrays. Under the `SAME_STEP` autoreset
    mode (`metadata["autoreset_mode"]`) an environment that ended is reset in the
    same call: `obs[i]` is the first observation of the new episode and
    `info["final_obs"][i]` is the observation the old one ended on, with the usual
    `info["_final_obs"]` mask. Multi-agent environments also report
    `info["agent_rewards"]`, shape `(num_envs, agents)`, taken before the reset.
    """

    metadata: Dict[str, Any] = {"render_modes": [], "autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(
        self,
        env_type: str = "physics_arena_3d",
        num_envs: int = 1,
        *,
        seed: int = 0,
        config: Union[None, str, Dict[str, Any]] = None,
        num_threads: int = 1,
        copy: bool = True,
        library: Union[None, str, os.PathLike] = None,
    ) -> None:
        self.engine = VecEngine(
            env_type,
            num_envs,
            seed=seed,
            config=config,
            num_threads=num_threads,
            library=library,
        )
        self.num_envs = self.engine.num_envs
        self.copy = copy
        self.autoreset_mode = AutoresetMode.SAME_STEP
        self.metadata = dict(type(self).metadata)
        self.metadata["autoreset_mode"] = AutoresetMode.SAME_STEP
        self.render_mode = None
        self.single_observation_space, self.single_action_space = _spaces(self.engine)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self._np_random, self._np_random_seed = seeding.np_random(seed)
        self.closed = False

    def _seeds(self, seed: Union[None, int, Sequence[int]]) -> Sequence[int]:
        if seed is None:
            return [int(s) for s in self.np_random.integers(0, _SEED_BOUND, size=self.num_envs)]
        if isinstance(seed, (int, np.integer)):
            return [int(seed) + index for index in range(self.num_envs)]
        seeds = [int(value) for value in seed]
        if len(seeds) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} seeds, got {len(seeds)}")
        return seeds

    def reset(
        self,
        *,
        seed: Union[None, int, Sequence[int]] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        seeds = self._seeds(seed)
        if seed is not None:
            master = _master_seed(seed)
            if isinstance(seed, (int, np.integer)):
                super().reset(seed=int(seed))
            else:
                self._np_random, self._np_random_seed = seeding.np_random(master)
            self.engine.reseed(master)
        for index, env_seed in enumerate(seeds):
            self.engine.reset_env(index, env_seed)
        return (self.engine.obs.copy() if self.copy else self.engine.obs), {}

    def step(
        self, actions: Any
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        engine = self.engine
        engine.step(actions)
        terminated = engine.terminated.view(np.bool_)
        truncated = engine.truncated.view(np.bool_)
        infos: Dict[str, Any] = {}
        for index in np.flatnonzero(terminated | truncated):
            infos = self._add_info(infos, {"final_obs": engine.final_obs[index].copy()}, int(index))
        if engine.agent_rewards is not None:
            infos["agent_rewards"] = engine.agent_rewards.copy()
            infos["_agent_rewards"] = np.ones(self.num_envs, dtype=np.bool_)
        return (
            engine.obs.copy() if self.copy else engine.obs,
            engine.rewards.copy(),
            terminated.copy(),
            truncated.copy(),
            infos,
        )

    def close_extras(self, **kwargs: Any) -> None:
        self.engine.close()


class AIEngineEnv(gym.Env):
    """One engine environment as a plain `gymnasium.Env`.

    The engine auto-resets inside `step()`; to keep the single-environment
    contract the step that ends an episode returns the terminal observation, and
    the next `reset()` starts the new episode.
    """

    metadata: Dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        env_type: str = "physics_arena_3d",
        *,
        seed: int = 0,
        config: Union[None, str, Dict[str, Any]] = None,
        library: Union[None, str, os.PathLike] = None,
    ) -> None:
        self.engine = VecEngine(
            env_type, 1, seed=seed, config=config, num_threads=1, library=library
        )
        self.observation_space, self.action_space = _spaces(self.engine)
        self.render_mode = None
        self._np_random, self._np_random_seed = seeding.np_random(seed)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            # The engine auto-resets inside step(); make that sequence depend on
            # the seed too, like the vector env does.
            self.engine.reseed(_master_seed(seed))
        engine_seed = seed if seed is not None else int(self.np_random.integers(0, _SEED_BOUND))
        return self.engine.reset_env(0, engine_seed).copy(), {}

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        engine = self.engine
        engine.actions[0] = action
        engine.step_into()
        terminated = bool(engine.terminated[0])
        truncated = bool(engine.truncated[0])
        observation = engine.final_obs[0] if (terminated or truncated) else engine.obs[0]
        info: Dict[str, Any] = {}
        if engine.agent_rewards is not None:
            info["agent_rewards"] = engine.agent_rewards[0].copy()
        return observation.copy(), float(engine.rewards[0]), terminated, truncated, info

    def close(self) -> None:
        self.engine.close()
