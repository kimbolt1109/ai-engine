"""ctypes bindings for the engine-ffi C ABI (v2) and the numpy-facing `VecEngine`.

Only ctypes and numpy are needed here; Gymnasium and PettingZoo live in
`ai_engine.gym` and `ai_engine.pettingzoo` and are optional.

`VecEngine` owns one native handle and a fixed set of numpy buffers. Every call
into the library reads and writes those buffers in place, so a step allocates
nothing: pointers are computed once and passed as plain integers.
"""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import sys
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

__all__ = [
    "AIEngineError",
    "VecEngine",
    "find_library",
    "load_library",
]

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_U64_MASK = (1 << 64) - 1

_P = ctypes.c_void_p
_S = ctypes.c_size_t
_I32 = ctypes.c_int32
_U64 = ctypes.c_uint64
_F64 = ctypes.c_double


class AIEngineError(RuntimeError):
    """A native call failed. `code` is the library's negative return code:
    -1 invalid argument, -2 engine failure, -3 panic inside the engine."""

    def __init__(self, message: str, code: int = -1) -> None:
        super().__init__(message)
        self.code = code


class _BranchOutputs(ctypes.Structure):
    """Mirror of `AiBranchOutputs` in ai_engine.h."""

    _fields_ = [
        ("struct_size", _S),
        ("reward_sum", _P),
        ("reward_sum_len", _S),
        ("steps", _P),
        ("steps_len", _S),
        ("terminated", _P),
        ("terminated_len", _S),
        ("truncated", _P),
        ("truncated_len", _S),
        ("final_hash", _P),
        ("final_hash_len", _S),
        ("final_obs", _P),
        ("final_obs_len", _S),
    ]


def _library_names() -> Sequence[str]:
    if sys.platform == "win32":
        return ("engine_ffi.dll",)
    if sys.platform == "darwin":
        return ("libengine_ffi.dylib",)
    return ("libengine_ffi.so",)


def find_library(explicit: Union[None, str, os.PathLike] = None) -> pathlib.Path:
    """Locate the engine-ffi shared library.

    Order: the `explicit` argument, the `AI_ENGINE_LIB` environment variable, a
    copy next to this package, then `target/release` and `target/debug` of the
    source tree (the newest build wins, so a stale release build never shadows a
    fresh debug one).
    """
    if explicit is not None:
        path = pathlib.Path(explicit)
        if not path.is_file():
            raise AIEngineError(f"engine-ffi library not found at {path}")
        return path.resolve()
    from_env = os.environ.get("AI_ENGINE_LIB")
    if from_env:
        path = pathlib.Path(from_env)
        if not path.is_file():
            raise AIEngineError(f"AI_ENGINE_LIB points at {path}, which is not a file")
        return path.resolve()
    here = pathlib.Path(__file__).resolve().parent
    candidates = [here / name for name in _library_names()]
    candidates += [
        _ROOT / "target" / profile / name
        for profile in ("release", "debug")
        for name in _library_names()
    ]
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        raise AIEngineError(
            "engine-ffi library not found; run `cargo build --release -p engine-ffi` "
            "or set AI_ENGINE_LIB to its path"
        )
    return max(existing, key=lambda path: path.stat().st_mtime).resolve()


_LIBRARIES: Dict[pathlib.Path, ctypes.CDLL] = {}


def _declare(lib: ctypes.CDLL) -> None:
    """Attach argument and result types. Pointers are `c_void_p`, so callers pass
    integers (numpy `.ctypes.data`) with no per-call conversion objects."""
    lib.ai_engine_vec_create.argtypes = [ctypes.c_char_p, _S, _U64]
    lib.ai_engine_vec_create.restype = _P
    lib.ai_engine_vec_create_ex.argtypes = [ctypes.c_char_p, ctypes.c_char_p, _S, _U64, _S]
    lib.ai_engine_vec_create_ex.restype = _P
    lib.ai_engine_vec_obs_dim.argtypes = [_P]
    lib.ai_engine_vec_obs_dim.restype = _S
    lib.ai_engine_vec_action_dim.argtypes = [_P]
    lib.ai_engine_vec_action_dim.restype = _S
    lib.ai_engine_vec_reset_all.argtypes = [_P, _P, _S]
    lib.ai_engine_vec_reset_all.restype = _I32
    lib.ai_engine_vec_step.argtypes = [_P, _P, _S, _P, _P, _P]
    lib.ai_engine_vec_step.restype = _I32
    lib.ai_engine_vec_world_hashes.argtypes = [_P, _P, _S]
    lib.ai_engine_vec_world_hashes.restype = _I32
    lib.ai_engine_vec_step2.argtypes = [_P, _P, _S] + [_P, _S] * 6
    lib.ai_engine_vec_step2.restype = _I32
    lib.ai_engine_vec_spec_json.argtypes = [_P, _P, _S, _P]
    lib.ai_engine_vec_spec_json.restype = _I32
    lib.ai_engine_vec_reset_env.argtypes = [_P, _S, _U64, _P, _S]
    lib.ai_engine_vec_reset_env.restype = _I32
    lib.ai_engine_vec_reseed.argtypes = [_P, _U64]
    lib.ai_engine_vec_reseed.restype = _I32
    lib.ai_engine_vec_snapshot_env.argtypes = [_P, _S, _P, _S, _P]
    lib.ai_engine_vec_snapshot_env.restype = _I32
    lib.ai_engine_vec_restore_env.argtypes = [_P, _S, _P, _S, _P, _S]
    lib.ai_engine_vec_restore_env.restype = _I32
    lib.ai_engine_vec_world_hashes32.argtypes = [_P, _P, _S]
    lib.ai_engine_vec_world_hashes32.restype = _I32
    lib.ai_engine_vec_set_hash_policy.argtypes = [_P, _I32]
    lib.ai_engine_vec_set_hash_policy.restype = _I32
    lib.ai_engine_branch_rollout.argtypes = [_P, _S, _P, _S, _S, _S, _F64, _S, _P]
    lib.ai_engine_branch_rollout.restype = _I32
    lib.ai_engine_vec_destroy.argtypes = [_P]
    lib.ai_engine_vec_destroy.restype = None
    lib.ai_engine_last_error.argtypes = []
    lib.ai_engine_last_error.restype = ctypes.c_char_p
    lib.ai_engine_version.argtypes = []
    lib.ai_engine_version.restype = ctypes.c_char_p


def load_library(path: Union[None, str, os.PathLike] = None) -> ctypes.CDLL:
    """Load (once per path) and declare the engine-ffi library."""
    resolved = find_library(path)
    lib = _LIBRARIES.get(resolved)
    if lib is None:
        lib = ctypes.CDLL(str(resolved))
        missing = [
            name
            for name in ("ai_engine_vec_step2", "ai_engine_vec_reseed")
            if not hasattr(lib, name)
        ]
        if missing:
            raise AIEngineError(
                f"{resolved} predates this package's ABI v2 (no {', '.join(missing)}); "
                "rebuild it with `cargo build --release -p engine-ffi`"
            )
        _declare(lib)
        _LIBRARIES[resolved] = lib
    return lib


def _last_error(lib: ctypes.CDLL) -> str:
    message = lib.ai_engine_last_error()
    return message.decode("utf-8", "replace") if message else ""


_HASH_POLICIES = {"every_tick": 0, "on_demand": 1}


class _FixedBuffer:
    """A numpy buffer whose address the native library holds.

    `VecEngine` hands the library the raw address of each buffer once, so the
    attribute can never be rebound: the library would keep writing (or, for
    `actions`, reading) the old array, and once nothing else referenced it that is
    freed memory. Reads return the live array. Assigning raises, except where
    `copies` is true (`actions`), where the value is copied into the existing
    array so the assignment takes effect and the address stays valid.
    """

    def __init__(self, private: str, *, copies: bool = False) -> None:
        self._private = private
        self._copies = copies
        self.__doc__ = f"The persistent `{private[1:]}` buffer (read-only attribute)."

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, obj: Optional["VecEngine"], objtype: Optional[type] = None) -> Any:
        if obj is None:
            return self
        return getattr(obj, self._private)

    def __set__(self, obj: "VecEngine", value: Any) -> None:
        if not self._copies:
            raise AttributeError(
                f"VecEngine.{self._name} is a fixed buffer the native library writes into; "
                f"it cannot be reassigned. Read it, or copy out of it (engine.{self._name}.copy())."
            )
        getattr(obj, self._private)[...] = value

    def __delete__(self, obj: "VecEngine") -> None:
        raise AttributeError(f"VecEngine.{self._name} is a fixed buffer and cannot be deleted")


class VecEngine:
    """`num_envs` environments stepped together, with persistent numpy buffers.

    After `step_into()` (or `step()`):

    - `obs`           (num_envs, obs_dim) float32: the observation to act on next.
      An environment that just ended is already reset, so its row is the first
      observation of its new episode.
    - `rewards`       (num_envs,) float32.
    - `terminated`    (num_envs,) uint8: the episode reached its goal.
    - `truncated`     (num_envs,) uint8: the episode hit its tick limit.
    - `final_obs`     (num_envs, obs_dim) float32: for an environment that just
      ended, the observation the episode ended on (the value to bootstrap a
      truncated episode from); for the others, their `obs` row.
    - `agent_rewards` (num_envs, agents_per_env) float32, or None for an
      environment type with one scalar reward.

    The arrays are views of memory the library writes: copy what you keep. They are
    fixed for the life of the engine: the attributes are read-only (assigning one
    raises `AttributeError`), because the library holds their addresses. Fill
    `actions` in place (`engine.actions[...] = a`), or assign to it, which copies
    into the same array. Use one thread per engine. The constructor resets every
    environment once more (on top of the reset the native world does when it is
    created) so that `obs` is valid before the first step.
    """

    obs = _FixedBuffer("_obs")
    rewards = _FixedBuffer("_rewards")
    terminated = _FixedBuffer("_terminated")
    truncated = _FixedBuffer("_truncated")
    final_obs = _FixedBuffer("_final_obs")
    agent_rewards = _FixedBuffer("_agent_rewards")
    #: Fill this in place (or assign: the value is copied in) and call `step_into()`
    #: to skip a staging copy.
    actions = _FixedBuffer("_actions", copies=True)

    def __init__(
        self,
        env_type: str = "physics_arena_3d",
        num_envs: int = 1,
        *,
        seed: int = 0,
        config: Union[None, str, Dict[str, Any]] = None,
        num_threads: int = 1,
        library: Union[None, str, os.PathLike] = None,
    ) -> None:
        self._handle: Optional[int] = None
        self._lib = load_library(library)
        if isinstance(config, (dict, list)):
            config = json.dumps(config)
        config_bytes = None if config is None else str(config).encode("utf-8")
        handle = self._lib.ai_engine_vec_create_ex(
            env_type.encode("utf-8"),
            config_bytes,
            int(num_envs),
            int(seed) & _U64_MASK,
            int(num_threads),
        )
        if not handle:
            raise AIEngineError(_last_error(self._lib) or "ai_engine_vec_create_ex failed", -1)
        self._handle = handle
        self.spec: Dict[str, Any] = self._read_spec()
        self.env_type: str = self.spec["env_type"]
        self.num_envs: int = self.spec["num_envs"]
        self.obs_dim: int = self.spec["obs_dim"]
        self.action_dim: int = self.spec["action_dim"]
        self.num_agents: int = self.spec["num_agents"]
        self.agents_per_env: int = self.spec["agent_rewards_per_env"]
        self.num_threads: int = self.spec["num_threads"]
        self.max_episode_ticks: int = self.spec["max_episode_ticks"]
        n, od, ad, agents = self.num_envs, self.obs_dim, self.action_dim, self.agents_per_env
        self._obs = np.zeros((n, od), dtype=np.float32)
        self._rewards = np.zeros(n, dtype=np.float32)
        self._terminated = np.zeros(n, dtype=np.uint8)
        self._truncated = np.zeros(n, dtype=np.uint8)
        self._final_obs = np.zeros((n, od), dtype=np.float32)
        self._agent_rewards: Optional[np.ndarray] = (
            np.zeros((n, agents), dtype=np.float32) if agents else None
        )
        self._actions = np.zeros((n, ad), dtype=np.float32)
        # `_step_args` holds the buffers' raw addresses as plain integers, so these
        # references are what keeps the memory alive for as long as the engine is.
        # They are never rebound (the public attributes are read-only).
        self._buffers = (
            self._actions,
            self._obs,
            self._rewards,
            self._terminated,
            self._truncated,
            self._final_obs,
            self._agent_rewards,
        )
        agent_ptr = self._agent_rewards.ctypes.data if agents else None
        self._step2 = self._lib.ai_engine_vec_step2
        self._step_args = (
            handle,
            self._actions.ctypes.data,
            n * ad,
            self._obs.ctypes.data,
            n * od,
            self._rewards.ctypes.data,
            n,
            self._terminated.ctypes.data,
            n,
            self._truncated.ctypes.data,
            n,
            self._final_obs.ctypes.data,
            n * od,
            agent_ptr,
            n * agents,
        )
        self.reset_all()

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Free the native handle. Safe to call twice."""
        handle, self._handle = self._handle, None
        if handle:
            self._step_args = None
            self._lib.ai_engine_vec_destroy(handle)

    def __enter__(self) -> "VecEngine":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # interpreter shutdown: the library may be gone
            pass

    @property
    def closed(self) -> bool:
        return self._handle is None

    def _live(self) -> int:
        if self._handle is None:
            raise AIEngineError("the engine is closed")
        return self._handle

    def _check_index(self, index: int) -> int:
        if not 0 <= index < self.num_envs:
            raise AIEngineError(
                f"env index {index} is out of range for {self.num_envs} environments"
            )
        return int(index)

    def _fail(self, code: int) -> "AIEngineError":
        return AIEngineError(_last_error(self._lib) or f"native call failed ({code})", code)

    # -- spec ----------------------------------------------------------------

    def _read_spec(self) -> Dict[str, Any]:
        length = ctypes.c_size_t(0)
        handle = self._handle
        code = self._lib.ai_engine_vec_spec_json(handle, None, 0, ctypes.addressof(length))
        if code:
            raise self._fail(code)
        buffer = ctypes.create_string_buffer(length.value)
        code = self._lib.ai_engine_vec_spec_json(
            handle, ctypes.addressof(buffer), length.value, ctypes.addressof(length)
        )
        if code:
            raise self._fail(code)
        return json.loads(buffer.raw[: length.value].decode("utf-8"))

    # -- stepping ------------------------------------------------------------

    def reset_all(self) -> np.ndarray:
        """Reset every environment with the seeds derived from the master seed
        and each environment's episode count. Returns `obs` (a view)."""
        code = self._lib.ai_engine_vec_reset_all(
            self._live(), self._obs.ctypes.data, self._obs.size
        )
        if code:
            raise self._fail(code)
        self._rewards.fill(0.0)
        self._terminated.fill(0)
        self._truncated.fill(0)
        self._final_obs[...] = self._obs
        if self._agent_rewards is not None:
            self._agent_rewards.fill(0.0)
        return self._obs

    def reset_env(self, index: int, seed: int) -> np.ndarray:
        """Reset one environment with an explicit seed. Returns its `obs` row (a
        view). The same seed always gives the same first observation."""
        index = self._check_index(index)
        code = self._lib.ai_engine_vec_reset_env(
            self._live(), index, int(seed) & _U64_MASK, self._obs[index].ctypes.data, self.obs_dim
        )
        if code:
            raise self._fail(code)
        self._clear_row(index)
        return self._obs[index]

    def reseed(self, master_seed: int) -> None:
        """Set the master seed and restart every environment's episode count at 0.

        From then on the seeds of `reset_all` and of the auto-resets inside
        `step()` are a function of `master_seed` alone (and the environment index
        and the number of episodes since this call), whatever ran before. Combined
        with `reset_env(i, seed)` for every environment, a run is reproducible
        from the seeds you passed, across engines built with other master seeds
        and across earlier history. States and observations are unchanged."""
        code = self._lib.ai_engine_vec_reseed(self._live(), int(master_seed) & _U64_MASK)
        if code:
            raise self._fail(code)

    def _clear_row(self, index: int) -> None:
        self._rewards[index] = 0.0
        self._terminated[index] = 0
        self._truncated[index] = 0
        self._final_obs[index] = self._obs[index]
        if self._agent_rewards is not None:
            self._agent_rewards[index] = 0.0

    def step_into(self) -> None:
        """Step with the contents of `self.actions`. The cheapest call: no
        staging copy, no allocation."""
        args = self._step_args
        if args is None:
            raise AIEngineError("the engine is closed")
        code = self._step2(*args)
        if code:
            raise self._fail(code)

    def step(self, actions: Any) -> "VecEngine":
        """Copy `actions` (shape `(num_envs, action_dim)`) in and step. Returns
        self so the result buffers read naturally: `engine.step(a).obs`."""
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != self._actions.shape:
            raise AIEngineError(
                f"actions must have shape {self._actions.shape}, got {actions.shape}"
            )
        self._actions[...] = actions
        self.step_into()
        return self

    # -- state ---------------------------------------------------------------

    def snapshot_env(self, index: int) -> bytes:
        """The sealed, checksummed snapshot of one environment."""
        handle = self._live()
        index = self._check_index(index)
        capacity = 32 * 1024
        for _ in range(2):
            buffer = ctypes.create_string_buffer(capacity)
            length = ctypes.c_size_t(0)
            code = self._lib.ai_engine_vec_snapshot_env(
                handle, index, ctypes.addressof(buffer), capacity, ctypes.addressof(length)
            )
            if code == 0:
                return buffer.raw[: length.value]
            if length.value <= capacity:
                raise self._fail(code)
            capacity = length.value
        raise AIEngineError("snapshot size kept changing")

    def restore_env(self, index: int, snapshot: bytes) -> np.ndarray:
        """Replace one environment with a snapshot (atomic: a bad snapshot raises
        and changes nothing). A snapshot of a finished episode is refused too (it
        could not be stepped): use `reset_env` for a new episode. Returns its `obs`
        row (a view)."""
        index = self._check_index(index)
        data = bytes(snapshot)
        buffer = ctypes.create_string_buffer(data, len(data))
        code = self._lib.ai_engine_vec_restore_env(
            self._live(),
            index,
            ctypes.addressof(buffer),
            len(data),
            self._obs[index].ctypes.data,
            self.obs_dim,
        )
        if code:
            raise self._fail(code)
        self._clear_row(index)
        return self._obs[index]

    def world_hashes(self) -> np.ndarray:
        """The canonical 32-byte BLAKE3 world hash of every environment, as a
        `(num_envs, 32)` uint8 array."""
        out = np.zeros((self.num_envs, 32), dtype=np.uint8)
        code = self._lib.ai_engine_vec_world_hashes32(self._live(), out.ctypes.data, out.size)
        if code:
            raise self._fail(code)
        return out

    def set_hash_policy(self, policy: Union[str, int]) -> None:
        """`"every_tick"` (default) or `"on_demand"` (steps skip the hash; the
        hashes are computed from the current state when asked). Same values."""
        value = _HASH_POLICIES[policy] if isinstance(policy, str) else int(policy)
        code = self._lib.ai_engine_vec_set_hash_policy(self._live(), value)
        if code:
            raise self._fail(code)

    def branch_rollout(
        self,
        env_index: int,
        actions: Any,
        *,
        gamma: float = 1.0,
        num_threads: int = 0,
        final_hash: bool = False,
        final_obs: bool = False,
    ) -> Dict[str, np.ndarray]:
        """What-if rollouts from the current state of one environment, in
        parallel and without changing it.

        `actions` has shape `(branches, ticks, action_dim)`. A branch stops early
        when its episode ends (no auto-reset). Returns arrays indexed by branch:
        `reward_sum`, `steps`, `terminated`, `truncated` (bool) and, when asked,
        `final_hash` `(branches, 32)` uint8 and `final_obs` `(branches, obs_dim)`.
        The result does not depend on `num_threads`.
        """
        actions = np.ascontiguousarray(actions, dtype=np.float32)
        if actions.ndim != 3 or actions.shape[2] != self.action_dim:
            raise AIEngineError(
                f"actions must have shape (branches, ticks, {self.action_dim}), got {actions.shape}"
            )
        branches, ticks = actions.shape[0], actions.shape[1]
        reward_sum = np.zeros(branches, dtype=np.float32)
        steps = np.zeros(branches, dtype=np.uint64)
        terminated = np.zeros(branches, dtype=np.uint8)
        truncated = np.zeros(branches, dtype=np.uint8)
        hashes = np.zeros((branches, 32), dtype=np.uint8) if final_hash else None
        observations = np.zeros((branches, self.obs_dim), dtype=np.float32) if final_obs else None
        outputs = _BranchOutputs(
            ctypes.sizeof(_BranchOutputs),
            reward_sum.ctypes.data,
            reward_sum.size,
            steps.ctypes.data,
            steps.size,
            terminated.ctypes.data,
            terminated.size,
            truncated.ctypes.data,
            truncated.size,
            hashes.ctypes.data if hashes is not None else None,
            hashes.size if hashes is not None else 0,
            observations.ctypes.data if observations is not None else None,
            observations.size if observations is not None else 0,
        )
        code = self._lib.ai_engine_branch_rollout(
            self._live(),
            env_index,
            actions.ctypes.data,
            actions.size,
            branches,
            ticks,
            float(gamma),
            int(num_threads),
            ctypes.addressof(outputs),
        )
        if code:
            raise self._fail(code)
        result = {
            "reward_sum": reward_sum,
            "steps": steps,
            "terminated": terminated.astype(np.bool_),
            "truncated": truncated.astype(np.bool_),
        }
        if hashes is not None:
            result["final_hash"] = hashes
        if observations is not None:
            result["final_obs"] = observations
        return result
