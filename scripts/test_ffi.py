"""ctypes smoke test for the engine-ffi cdylib.

Build first:  cargo build -p engine-ffi
Run:          python scripts/test_ffi.py [path/to/library]
"""

from __future__ import annotations

import ctypes
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def find_library() -> pathlib.Path:
    if len(sys.argv) > 1:
        return pathlib.Path(sys.argv[1]).resolve()
    names = [
        "engine_ffi.dll",
        "libengine_ffi.so",
        "libengine_ffi.dylib",
    ]
    for profile in ("release", "debug"):
        for name in names:
            candidate = ROOT / "target" / profile / name
            if candidate.is_file():
                return candidate
    raise SystemExit("engine-ffi library not found; run `cargo build -p engine-ffi`")


def main() -> int:
    library_path = find_library()
    lib = ctypes.CDLL(str(library_path))

    lib.ai_engine_vec_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]
    lib.ai_engine_vec_create.restype = ctypes.c_void_p
    lib.ai_engine_vec_obs_dim.argtypes = [ctypes.c_void_p]
    lib.ai_engine_vec_obs_dim.restype = ctypes.c_size_t
    lib.ai_engine_vec_action_dim.argtypes = [ctypes.c_void_p]
    lib.ai_engine_vec_action_dim.restype = ctypes.c_size_t
    lib.ai_engine_vec_reset_all.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.ai_engine_vec_reset_all.restype = ctypes.c_int32
    lib.ai_engine_vec_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ai_engine_vec_step.restype = ctypes.c_int32
    lib.ai_engine_vec_world_hashes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    lib.ai_engine_vec_world_hashes.restype = ctypes.c_int32
    lib.ai_engine_vec_destroy.argtypes = [ctypes.c_void_p]
    lib.ai_engine_vec_destroy.restype = None
    lib.ai_engine_last_error.restype = ctypes.c_char_p
    lib.ai_engine_version.restype = ctypes.c_char_p

    print(f"library: {library_path}")
    print(f"version: {lib.ai_engine_version().decode()}")

    num_envs = 4
    handle = lib.ai_engine_vec_create(b"physics_arena_3d", num_envs, 20261206)
    assert handle, lib.ai_engine_last_error().decode()

    obs_dim = lib.ai_engine_vec_obs_dim(handle)
    action_dim = lib.ai_engine_vec_action_dim(handle)
    assert (obs_dim, action_dim) == (29, 3), (obs_dim, action_dim)
    print(f"obs_dim={obs_dim} action_dim={action_dim}")

    observations = (ctypes.c_float * (num_envs * obs_dim))()
    assert lib.ai_engine_vec_reset_all(handle, observations, len(observations)) == 0
    assert all(value == value for value in observations), "NaN observation"

    actions = (ctypes.c_float * (num_envs * action_dim))()
    for index in range(num_envs):
        actions[index * action_dim] = 0.25
        actions[index * action_dim + 2] = 0.1
    rewards = (ctypes.c_float * num_envs)()
    dones = (ctypes.c_uint8 * num_envs)()
    assert (
        lib.ai_engine_vec_step(
            handle, actions, len(actions), observations, rewards, dones
        )
        == 0
    ), lib.ai_engine_last_error().decode()

    hashes = (ctypes.c_uint64 * num_envs)()
    assert lib.ai_engine_vec_world_hashes(handle, hashes, num_envs) == 0
    assert len(set(hashes)) == num_envs, "environments share a world hash"

    # Error paths: null handle and wrong buffer length.
    assert lib.ai_engine_vec_reset_all(None, None, 0) < 0
    assert b"null" in lib.ai_engine_last_error()
    assert lib.ai_engine_vec_reset_all(handle, observations, 1) < 0
    assert b"expected" in lib.ai_engine_last_error()

    lib.ai_engine_vec_destroy(handle)
    print(f"first hashes: {[hex(value) for value in hashes[:2]]}")
    print("ffi smoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
