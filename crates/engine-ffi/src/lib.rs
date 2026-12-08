//! C ABI over the vectorized engine. This is the only crate permitted to use
//! `unsafe` (the crate root deliberately does not forbid it).
//!
//! Every entry point validates pointers and lengths, catches panics and returns
//! `0` on success or a negative error code. `ai_engine_last_error` returns the
//! last error message for the calling thread.
//!
//! Pointer contract:
//! - A `VecHandle` returned by `ai_engine_vec_create` stays valid until it is
//!   passed to `ai_engine_vec_destroy` exactly once.
//! - Output buffers must be writable for exactly the documented element counts.
//! - `env_type` must be a NUL-terminated UTF-8 string.

#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
// The C ABI entry points stay `extern "C"` (not `unsafe fn`) so the shipped
// header and ctypes bindings match the spec; every pointer is validated before
// use and each function documents its safety contract.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::any::Any;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::null_mut;
use std::slice;

use engine_envs::{AnyEnv, EnvKind};
use engine_vec::VecWorld;

const CODE_INVALID_ARGUMENT: i32 = -1;
const CODE_ENGINE_FAILURE: i32 = -2;
const CODE_PANIC: i32 = -3;

/// Opaque handle exposed to C as `VecHandle *`.
pub struct VecHandle {
    world: VecWorld<AnyEnv>,
}

enum FfiError {
    Invalid(String),
    Engine(String),
}

impl FfiError {
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    fn engine(message: impl Into<String>) -> Self {
        Self::Engine(message.into())
    }
}

thread_local! {
    static LAST_ERROR: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

static EMPTY_ERROR: [u8; 1] = [0];

fn set_error(message: &str) {
    let mut buffer: Vec<u8> = message
        .bytes()
        .filter(|byte| *byte != 0)
        .take(2_048)
        .collect();
    buffer.push(0);
    LAST_ERROR.with(|slot| *slot.borrow_mut() = buffer);
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        return (*message).to_string();
    }
    if let Some(message) = payload.downcast_ref::<String>() {
        return message.clone();
    }
    "panic inside engine-ffi".to_string()
}

/// Last error message for this thread. The pointer is valid until the next FFI
/// call on the same thread. Returns an empty string when no error occurred.
///
/// # Safety
/// The returned pointer is owned by this thread's error slot; never free it.
#[no_mangle]
pub extern "C" fn ai_engine_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| {
        let buffer = slot.borrow();
        if buffer.is_empty() {
            EMPTY_ERROR.as_ptr().cast()
        } else {
            buffer.as_ptr().cast()
        }
    })
}

fn catch_ffi(operation: impl FnOnce() -> Result<(), FfiError>) -> i32 {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(())) => 0,
        Ok(Err(FfiError::Invalid(message))) => {
            set_error(&message);
            CODE_INVALID_ARGUMENT
        }
        Ok(Err(FfiError::Engine(message))) => {
            set_error(&message);
            CODE_ENGINE_FAILURE
        }
        Err(payload) => {
            set_error(&panic_message(payload));
            CODE_PANIC
        }
    }
}

/// Creates a vectorized world of `num_envs` environments.
///
/// Returns `NULL` on failure; call [`ai_engine_last_error`] for the reason.
///
/// # Safety
/// `env_type` must point to a NUL-terminated UTF-8 string, or be null (which
/// produces an error).
#[no_mangle]
pub extern "C" fn ai_engine_vec_create(
    env_type: *const c_char,
    num_envs: usize,
    master_seed: u64,
) -> *mut VecHandle {
    set_error("");
    let created = catch_unwind(AssertUnwindSafe(|| -> Result<*mut VecHandle, FfiError> {
        if env_type.is_null() {
            return Err(FfiError::invalid("env_type pointer is null"));
        }
        // SAFETY: the caller guarantees a NUL-terminated string for the
        // duration of this call.
        let name = unsafe { CStr::from_ptr(env_type) }
            .to_str()
            .map_err(|_| FfiError::invalid("env_type is not valid UTF-8"))?;
        let kind = EnvKind::parse(name)
            .ok_or_else(|| FfiError::invalid(format!("unknown env_type `{name}`")))?;
        let threads = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1)
            .clamp(1, 256);
        let world = VecWorld::new(num_envs, master_seed, threads, || AnyEnv::new(kind))
            .map_err(|error| FfiError::engine(error.to_string()))?;
        Ok(Box::into_raw(Box::new(VecHandle { world })))
    }));
    match created {
        Ok(Ok(handle)) => handle,
        Ok(Err(FfiError::Invalid(message))) => {
            set_error(&message);
            null_mut()
        }
        Ok(Err(FfiError::Engine(message))) => {
            set_error(&message);
            null_mut()
        }
        Err(payload) => {
            set_error(&panic_message(payload));
            null_mut()
        }
    }
}

/// Observation length per environment. Returns `0` for a null handle.
///
/// # Safety
/// `handle` must be null or a live pointer from [`ai_engine_vec_create`].
#[no_mangle]
pub extern "C" fn ai_engine_vec_obs_dim(handle: *const VecHandle) -> usize {
    if handle.is_null() {
        set_error("handle is null");
        return 0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: non-null handle created by `ai_engine_vec_create`.
        unsafe { &*handle }.world.obs_dim()
    }));
    match result {
        Ok(value) => value,
        Err(payload) => {
            set_error(&panic_message(payload));
            0
        }
    }
}

/// Action length per environment. Returns `0` for a null handle.
///
/// # Safety
/// `handle` must be null or a live pointer from [`ai_engine_vec_create`].
#[no_mangle]
pub extern "C" fn ai_engine_vec_action_dim(handle: *const VecHandle) -> usize {
    if handle.is_null() {
        set_error("handle is null");
        return 0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: non-null handle created by `ai_engine_vec_create`.
        unsafe { &*handle }.world.action_dim()
    }));
    match result {
        Ok(value) => value,
        Err(payload) => {
            set_error(&panic_message(payload));
            0
        }
    }
}

/// Resets every environment and writes `num_envs * obs_dim` observations.
///
/// # Safety
/// `out_obs` must be writable for `out_obs_len` floats and `handle` must be
/// a live pointer from [`ai_engine_vec_create`].
#[no_mangle]
pub extern "C" fn ai_engine_vec_reset_all(
    handle: *mut VecHandle,
    out_obs: *mut f32,
    out_obs_len: usize,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: null is rejected; otherwise the caller guarantees a live handle.
        let handle =
            unsafe { handle.as_mut() }.ok_or_else(|| FfiError::invalid("handle is null"))?;
        let expected = handle.world.num_envs() * handle.world.obs_dim();
        if out_obs.is_null() {
            return Err(FfiError::invalid("out_obs pointer is null"));
        }
        if out_obs_len != expected {
            return Err(FfiError::invalid(format!(
                "out_obs_len is {out_obs_len}, expected {expected}"
            )));
        }
        handle
            .world
            .reset_all()
            .map_err(|error| FfiError::engine(error.to_string()))?;
        // SAFETY: non-null and exactly `expected` writable floats.
        let out = unsafe { slice::from_raw_parts_mut(out_obs, expected) };
        out.copy_from_slice(handle.world.observations());
        Ok(())
    })
}

/// Steps every environment once.
///
/// `actions` holds `num_envs * action_dim` floats, `out_obs` the same shape as
/// the observation buffer, and `out_rewards` / `out_dones` hold `num_envs`
/// entries each. `out_dones[i]` is 1 when the episode terminated or truncated.
///
/// # Safety
/// All pointers must be non-null, writable/readable for the documented element
/// counts, and `handle` must be a live pointer from [`ai_engine_vec_create`].
#[no_mangle]
pub extern "C" fn ai_engine_vec_step(
    handle: *mut VecHandle,
    actions: *const f32,
    actions_len: usize,
    out_obs: *mut f32,
    out_rewards: *mut f32,
    out_dones: *mut u8,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: null is rejected; otherwise the caller guarantees a live handle.
        let handle =
            unsafe { handle.as_mut() }.ok_or_else(|| FfiError::invalid("handle is null"))?;
        let num_envs = handle.world.num_envs();
        let expected_actions = num_envs * handle.world.action_dim();
        let expected_obs = num_envs * handle.world.obs_dim();
        if actions.is_null() {
            return Err(FfiError::invalid("actions pointer is null"));
        }
        if actions_len != expected_actions {
            return Err(FfiError::invalid(format!(
                "actions_len is {actions_len}, expected {expected_actions}"
            )));
        }
        if out_obs.is_null() || out_rewards.is_null() || out_dones.is_null() {
            return Err(FfiError::invalid("an output pointer is null"));
        }
        // SAFETY: non-null with exactly `expected_actions` readable floats.
        let actions = unsafe { slice::from_raw_parts(actions, expected_actions) };
        handle
            .world
            .step(actions)
            .map_err(|error| FfiError::engine(error.to_string()))?;
        // SAFETY: each output pointer is non-null and the caller guarantees the
        // documented writable element counts.
        let observations = unsafe { slice::from_raw_parts_mut(out_obs, expected_obs) };
        observations.copy_from_slice(handle.world.observations());
        // SAFETY: see above.
        let rewards = unsafe { slice::from_raw_parts_mut(out_rewards, num_envs) };
        rewards.copy_from_slice(handle.world.rewards());
        // SAFETY: see above.
        let dones = unsafe { slice::from_raw_parts_mut(out_dones, num_envs) };
        for (index, done) in dones.iter_mut().enumerate() {
            let terminated = handle.world.terminated().get(index).copied().unwrap_or(1);
            let truncated = handle.world.truncated().get(index).copied().unwrap_or(1);
            *done = u8::from(terminated != 0 || truncated != 0);
        }
        Ok(())
    })
}

/// Writes the first 8 bytes of each canonical BLAKE3 world hash as a
/// little-endian `u64`.
///
/// # Safety
/// `out_hashes` must be writable for `num_envs` entries and `handle` must be a
/// live pointer from [`ai_engine_vec_create`].
#[no_mangle]
pub extern "C" fn ai_engine_vec_world_hashes(
    handle: *mut VecHandle,
    out_hashes: *mut u64,
    num_envs: usize,
) -> i32 {
    catch_ffi(|| {
        // SAFETY: null is rejected; otherwise the caller guarantees a live handle.
        let handle =
            unsafe { handle.as_mut() }.ok_or_else(|| FfiError::invalid("handle is null"))?;
        let expected = handle.world.num_envs();
        if num_envs != expected {
            return Err(FfiError::invalid(format!(
                "num_envs is {num_envs}, expected {expected}"
            )));
        }
        if out_hashes.is_null() {
            return Err(FfiError::invalid("out_hashes pointer is null"));
        }
        // SAFETY: non-null and exactly `num_envs` writable u64 slots.
        let out = unsafe { slice::from_raw_parts_mut(out_hashes, num_envs) };
        // Computes only when a failed step or reset left the cache stale, so the
        // out buffer always receives the current hashes.
        for (slot, hash) in out.iter_mut().zip(handle.world.compute_world_hashes()) {
            let bytes = hash.as_bytes();
            *slot = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
        }
        Ok(())
    })
}

/// Destroys a handle created by [`ai_engine_vec_create`]. Null is ignored.
///
/// # Safety
/// `handle` must come from [`ai_engine_vec_create`] and must not be used again
/// after this call.
#[no_mangle]
pub extern "C" fn ai_engine_vec_destroy(handle: *mut VecHandle) {
    if handle.is_null() {
        return;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: created by `Box::into_raw` and destroyed exactly once.
        drop(unsafe { Box::from_raw(handle) });
    }));
    if let Err(payload) = result {
        set_error(&panic_message(payload));
    }
}

/// Returns true when the native library loaded correctly (diagnostic helper).
#[no_mangle]
pub extern "C" fn ai_engine_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::path::Path;
    use std::ptr::null;

    fn last_error() -> String {
        // SAFETY: the pointer is owned by this thread's error slot.
        unsafe { CStr::from_ptr(ai_engine_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    fn create(env_type: &str, num_envs: usize, seed: u64) -> *mut VecHandle {
        let name = CString::new(env_type).unwrap();
        // SAFETY: `name` is a valid NUL-terminated string.
        let handle = ai_engine_vec_create(name.as_ptr(), num_envs, seed);
        assert!(!handle.is_null(), "create failed: {}", last_error());
        handle
    }

    #[test]
    fn vec_world_round_trip() {
        let handle = create("physics_arena_3d", 2, 1234);
        assert_eq!(last_error(), "");
        let obs_dim = ai_engine_vec_obs_dim(handle);
        let action_dim = ai_engine_vec_action_dim(handle);
        assert_eq!((obs_dim, action_dim), (29, 3));

        let mut observations = vec![0.0f32; obs_dim * 2];
        assert_eq!(
            ai_engine_vec_reset_all(handle, observations.as_mut_ptr(), observations.len()),
            0
        );
        assert!(observations.iter().all(|value| value.is_finite()));

        let actions = vec![0.0f32; action_dim * 2];
        let mut rewards = vec![0.0f32; 2];
        let mut dones = vec![0u8; 2];
        assert_eq!(
            ai_engine_vec_step(
                handle,
                actions.as_ptr(),
                actions.len(),
                observations.as_mut_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr(),
            ),
            0
        );
        assert!(observations.iter().all(|value| value.is_finite()));
        assert!(dones.iter().all(|done| *done <= 1));

        let mut hashes = vec![0u64; 2];
        assert_eq!(
            ai_engine_vec_world_hashes(handle, hashes.as_mut_ptr(), hashes.len()),
            0
        );
        assert_ne!(hashes[0], hashes[1]);
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn both_environment_types_are_supported() {
        for (name, obs_dim, action_dim) in [
            ("physics_arena_3d", 29usize, 3usize),
            ("multi_agent_forage", 92usize, 12usize),
        ] {
            let handle = create(name, 1, 9);
            assert_eq!(ai_engine_vec_obs_dim(handle), obs_dim);
            assert_eq!(ai_engine_vec_action_dim(handle), action_dim);
            ai_engine_vec_destroy(handle);
        }
    }

    #[test]
    fn invalid_arguments_return_negative_codes() {
        let handle = create("physics_arena_3d", 2, 1);
        let mut observations = vec![0.0f32; 29 * 2];
        assert_eq!(
            ai_engine_vec_reset_all(handle, observations.as_mut_ptr(), 1),
            CODE_INVALID_ARGUMENT
        );
        assert!(last_error().contains("out_obs_len"));
        assert_eq!(
            ai_engine_vec_reset_all(handle, null_mut(), observations.len()),
            CODE_INVALID_ARGUMENT
        );
        assert_eq!(
            ai_engine_vec_reset_all(null_mut(), observations.as_mut_ptr(), observations.len()),
            CODE_INVALID_ARGUMENT
        );
        assert!(last_error().contains("handle is null"));
        assert_eq!(
            ai_engine_vec_step(handle, null(), 0, null_mut(), null_mut(), null_mut()),
            CODE_INVALID_ARGUMENT
        );
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn unknown_env_type_returns_null_with_error() {
        let name = CString::new("not_an_env").unwrap();
        // SAFETY: valid NUL-terminated string.
        let handle = ai_engine_vec_create(name.as_ptr(), 1, 1);
        assert!(handle.is_null());
        assert!(last_error().contains("unknown env_type"));
        let null_name = ai_engine_vec_create(null(), 1, 1);
        assert!(null_name.is_null());
        assert!(last_error().contains("null"));
    }

    #[test]
    fn version_is_reported() {
        // SAFETY: static NUL-terminated string owned by this library.
        let version = unsafe { CStr::from_ptr(ai_engine_version()) };
        assert_eq!(version.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
        assert!(Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("include/ai_engine.h")
            .is_file());
    }
}
