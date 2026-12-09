"""PettingZoo `ParallelEnv` for the `multi_agent_forage` environment.

All agents share one team episode, so they terminate and truncate together.
Following the PettingZoo contract, the step that ends the episode returns the
terminal observations and then `agents` is empty until `reset()`. Rewards are
the individual per-agent rewards of that step (their sum is the team reward).
"""

from __future__ import annotations

import functools
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    from gymnasium import spaces
    from gymnasium.utils import seeding
    from pettingzoo import ParallelEnv
except ImportError as error:  # pragma: no cover - exercised without the extra
    raise ImportError(
        "ai_engine.pettingzoo needs PettingZoo: pip install 'ai-engine[pettingzoo]'"
    ) from error

from ._ffi import VecEngine
from .gym import _bound, _master_seed

__all__ = ["ForageParallelEnv"]

_SEED_BOUND = 2**63 - 1


class ForageParallelEnv(ParallelEnv):
    """`multi_agent_forage` as a PettingZoo parallel environment.

    Agents are named `agent_0` ... `agent_{n-1}`. Each observes its own 23-float
    row of the engine observation and acts with 3 floats in `[-1, 1]` (forward,
    strafe, yaw).
    """

    metadata: Dict[str, Any] = {"name": "multi_agent_forage_v0", "render_modes": []}

    def __init__(
        self,
        *,
        seed: int = 0,
        config: Union[None, str, Dict[str, Any]] = None,
        library: Union[None, str, os.PathLike] = None,
    ) -> None:
        self.engine = VecEngine(
            "multi_agent_forage", 1, seed=seed, config=config, num_threads=1, library=library
        )
        spec = self.engine.spec
        count = self.engine.num_agents
        self._obs_per_agent: int = spec["agent_obs_dim"]
        self._act_per_agent: int = spec["agent_action_dim"]
        self.possible_agents: List[str] = [f"agent_{index}" for index in range(count)]
        self.agents: List[str] = []
        action = spec["action"]
        self._action_low = _bound(action["low"], self.engine.action_dim, -np.inf)
        self._action_high = _bound(action["high"], self.engine.action_dim, np.inf)
        self._np_random, self._np_random_seed = seeding.np_random(seed)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Box:
        return spaces.Box(-np.inf, np.inf, (self._obs_per_agent,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Box:
        index = self.possible_agents.index(agent)
        span = slice(index * self._act_per_agent, (index + 1) * self._act_per_agent)
        return spaces.Box(self._action_low[span], self._action_high[span], dtype=np.float32)

    def _observations(self, flat: np.ndarray) -> Dict[str, np.ndarray]:
        rows = flat.reshape(len(self.possible_agents), self._obs_per_agent)
        return {agent: rows[index].copy() for index, agent in enumerate(self.possible_agents)}

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
        if seed is not None:
            self._np_random, self._np_random_seed = seeding.np_random(seed)
            # The engine auto-resets inside step() (state() then shows that new
            # episode), so make its derived sequence depend on the seed too.
            self.engine.reseed(_master_seed(seed))
        engine_seed = seed if seed is not None else int(self._np_random.integers(0, _SEED_BOUND))
        self.agents = list(self.possible_agents)
        flat = self.engine.reset_env(0, engine_seed)
        return self._observations(flat), {agent: {} for agent in self.agents}

    def step(
        self, actions: Dict[str, Any]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]],
    ]:
        if not self.agents:
            raise RuntimeError("the episode has ended: call reset() before step()")
        engine = self.engine
        for index, agent in enumerate(self.possible_agents):
            span = slice(index * self._act_per_agent, (index + 1) * self._act_per_agent)
            engine.actions[0, span] = actions[agent] if agent in actions else 0.0
        engine.step_into()
        terminated = bool(engine.terminated[0])
        truncated = bool(engine.truncated[0])
        ended = terminated or truncated
        observations = self._observations(engine.final_obs[0] if ended else engine.obs[0])
        per_agent = engine.agent_rewards[0] if engine.agent_rewards is not None else None
        agents = list(self.agents)
        rewards = {
            agent: float(per_agent[index]) if per_agent is not None else 0.0
            for index, agent in enumerate(self.possible_agents)
            if agent in agents
        }
        observations = {agent: observations[agent] for agent in agents}
        terminations = {agent: terminated for agent in agents}
        truncations = {agent: truncated for agent in agents}
        infos: Dict[str, Dict[str, Any]] = {agent: {} for agent in agents}
        if ended:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def state(self) -> np.ndarray:
        return self.engine.obs[0].copy()

    def close(self) -> None:
        self.engine.close()
