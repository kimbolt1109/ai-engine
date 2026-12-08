"""Python bindings for the headless, deterministic AI engine.

The core (`VecEngine`) needs only numpy. Gymnasium and PettingZoo are optional
extras (`pip install "ai-engine[gymnasium]"`, `"ai-engine[pettingzoo]"`); their
adapters are imported on first use, so `import ai_engine` never requires them.

    >>> import ai_engine
    >>> envs = ai_engine.make_vec("physics_arena_3d", num_envs=8, seed=0)
    >>> obs, info = envs.reset(seed=0)
    >>> obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Union

from ._ffi import AIEngineError, VecEngine, find_library, load_library

__version__ = "0.1.0"

__all__ = [
    "AIEngineError",
    "VecEngine",
    "__version__",
    "default_threads",
    "find_library",
    "load_library",
    "make",
    "make_parallel",
    "make_vec",
]


def default_threads(num_envs: int) -> int:
    """A thread count for `num_envs` environments: one thread steps a handful of
    environments inline (a worker pool costs more than it saves), and larger
    batches use up to 8 threads."""
    if num_envs < 8:
        return 1
    return max(1, min(8, os.cpu_count() or 1))


def make_vec(
    env_type: str = "physics_arena_3d",
    num_envs: int = 1,
    *,
    seed: int = 0,
    config: Union[None, str, Dict[str, Any]] = None,
    num_threads: Optional[int] = None,
    copy: bool = True,
):
    """A `gymnasium.vector.VectorEnv` over `num_envs` environments.

    The autoreset mode is `SAME_STEP`: an environment that ends is reset inside
    the same `step()` call, so the returned observation is the first one of its
    new episode and `info["final_obs"][i]` holds the observation the old episode
    ended on (use it to bootstrap a truncated episode). `terminated` and
    `truncated` are reported separately. Needs the `gymnasium` extra.
    """
    from .gym import AIEngineVectorEnv

    threads = default_threads(num_envs) if num_threads is None else num_threads
    return AIEngineVectorEnv(
        env_type, num_envs, seed=seed, config=config, num_threads=threads, copy=copy
    )


def make(
    env_type: str = "physics_arena_3d",
    *,
    seed: int = 0,
    config: Union[None, str, Dict[str, Any]] = None,
):
    """A single `gymnasium.Env` (one environment, one thread). Needs the
    `gymnasium` extra."""
    from .gym import AIEngineEnv

    return AIEngineEnv(env_type, seed=seed, config=config)


def make_parallel(
    *,
    seed: int = 0,
    config: Union[None, str, Dict[str, Any]] = None,
):
    """A PettingZoo `ParallelEnv` for `multi_agent_forage` (4 agents unless
    `config` sets `num_agents`). Needs the `pettingzoo` extra."""
    from .pettingzoo import ForageParallelEnv

    return ForageParallelEnv(seed=seed, config=config)
