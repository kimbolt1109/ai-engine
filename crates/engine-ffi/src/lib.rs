//! C ABI over the vectorized engine. This is the only crate permitted to use
//! `unsafe` (the crate root deliberately does not forbid it).
//!
//! Every entry point validates pointers and lengths, catches panics and returns
//! `0` on success or a negative error code. `ai_engine_last_error` returns the
//! last error message for the calling thread.
//!
//! Pointer contract:
//! - A `VecHandle` returned by `ai_engine_vec_create` or
//!   `ai_engine_vec_create_ex` stays valid until it is passed to
//!   `ai_engine_vec_destroy` exactly once.
//! - Output buffers must be writable for exactly the documented element counts.
//! - `env_type` and `config_json` must be NUL-terminated UTF-8 strings.
//!
//! ABI v2 is additive: every v1 symbol keeps its signature and behaviour. The v2
//! entry points (`*_ex`, `*2`, `*32`, `ai_engine_vec_spec_json`, reset, snapshot
//! and restore of one environment, the hash policy and the branch rollout) take
//! an explicit length next to every buffer, so a wrong length is rejected with
//! a negative code instead of being trusted. Buffers handed to one call must
//! not overlap. A handle is not thread-safe: one thread at a time.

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

use engine_core::{HashPolicy, Snapshotable};
use engine_envs::{AnyEnv, EnvConfig, EnvKind};
use engine_vec::{Branch, BranchError, BranchInput, BranchRunner, RolloutOptions, VecWorld};
use serde_json::{json, Value};

const CODE_INVALID_ARGUMENT: i32 = -1;
const CODE_ENGINE_FAILURE: i32 = -2;
const CODE_PANIC: i32 = -3;

/// Opaque handle exposed to C as `VecHandle *`.
pub struct VecHandle {
    world: VecWorld<AnyEnv>,
    config: EnvConfig,
    /// Agents per environment: 1 for the arena, the configured count for forage.
    num_agents: usize,
    /// Branch workers, created on the first `ai_engine_branch_rollout` call and
    /// rebuilt only when the requested thread count changes.
    runner: Option<(usize, BranchRunner<AnyEnv>)>,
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

/// Threads used when the caller does not choose: every logical CPU, at most 256.
fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .clamp(1, 256)
}

/// Builds a handle for `config`, shared by the v1 and v2 constructors.
fn build_handle(
    config: EnvConfig,
    num_envs: usize,
    master_seed: u64,
    threads: usize,
) -> Result<*mut VecHandle, FfiError> {
    let world = VecWorld::new(num_envs, master_seed, threads, || config.build())
        .map_err(|error| FfiError::engine(error.to_string()))?;
    let num_agents = match config {
        EnvConfig::Arena(_) => 1,
        EnvConfig::Forage(forage) => forage.num_agents,
    };
    Ok(Box::into_raw(Box::new(VecHandle {
        world,
        config,
        num_agents,
        runner: None,
    })))
}

/// Maps the result of a handle constructor onto the C return value.
fn finish_create(created: std::thread::Result<Result<*mut VecHandle, FfiError>>) -> *mut VecHandle {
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

fn parse_env_type(env_type: *const c_char) -> Result<EnvKind, FfiError> {
    if env_type.is_null() {
        return Err(FfiError::invalid("env_type pointer is null"));
    }
    // SAFETY: the caller guarantees a NUL-terminated string for the duration of
    // this call.
    let name = unsafe { CStr::from_ptr(env_type) }
        .to_str()
        .map_err(|_| FfiError::invalid("env_type is not valid UTF-8"))?;
    EnvKind::parse(name).ok_or_else(|| FfiError::invalid(format!("unknown env_type `{name}`")))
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
        let kind = parse_env_type(env_type)?;
        build_handle(
            EnvConfig::default_for(kind),
            num_envs,
            master_seed,
            default_threads(),
        )
    }));
    finish_create(created)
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

// ---------------------------------------------------------------------------
// ABI v2 (additive). Every function below validates its pointers, lengths and
// indices before it touches the world, so a rejected call changes nothing.
// ---------------------------------------------------------------------------

/// A validated caller buffer: where it starts and how many bytes it spans.
struct Buf {
    name: &'static str,
    addr: usize,
    bytes: usize,
}

/// Checks that `ptr` is non-null, aligned and exactly `expected` elements long.
fn check_buffer<T>(
    name: &'static str,
    ptr: *const T,
    len: usize,
    expected: usize,
) -> Result<Buf, FfiError> {
    if ptr.is_null() {
        return Err(FfiError::invalid(format!("{name} pointer is null")));
    }
    if len != expected {
        return Err(FfiError::invalid(format!(
            "{name}_len is {len}, expected {expected}"
        )));
    }
    let addr = ptr as usize;
    if !addr.is_multiple_of(std::mem::align_of::<T>()) {
        return Err(FfiError::invalid(format!("{name} pointer is misaligned")));
    }
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .filter(|bytes| addr.checked_add(*bytes).is_some())
        .ok_or_else(|| FfiError::invalid(format!("{name} spans the address space")))?;
    Ok(Buf { name, addr, bytes })
}

/// An optional buffer: a null pointer with length 0 means "not requested".
fn check_optional<T>(
    name: &'static str,
    ptr: *const T,
    len: usize,
    expected: usize,
) -> Result<Option<Buf>, FfiError> {
    if ptr.is_null() {
        if len == 0 {
            return Ok(None);
        }
        return Err(FfiError::invalid(format!(
            "{name} is null but {name}_len is {len}; pass length 0 to skip it"
        )));
    }
    check_buffer(name, ptr, len, expected).map(Some)
}

/// Rejects overlapping buffers: two live slices over the same bytes (one of
/// them mutable) would be undefined behaviour in Rust.
fn ensure_disjoint(buffers: &[Option<&Buf>]) -> Result<(), FfiError> {
    for (position, first) in buffers.iter().enumerate() {
        let Some(first) = first else { continue };
        for second in buffers[position + 1..].iter().flatten() {
            if first.bytes > 0
                && second.bytes > 0
                && first.addr < second.addr + second.bytes
                && second.addr < first.addr + first.bytes
            {
                return Err(FfiError::invalid(format!(
                    "buffers {} and {} overlap",
                    first.name, second.name
                )));
            }
        }
    }
    Ok(())
}

/// Writes `bytes` with the size-query convention shared by every variable-size
/// output: `*out_len` always receives the required length; a NULL buffer with
/// capacity 0 is a pure size query; a buffer smaller than required is rejected.
fn write_sized(
    bytes: &[u8],
    out: *mut u8,
    capacity: usize,
    out_len: *mut usize,
) -> Result<(), FfiError> {
    if out_len.is_null() {
        return Err(FfiError::invalid("out_len pointer is null"));
    }
    // SAFETY: non-null; the caller guarantees one writable `size_t`.
    unsafe { out_len.write_unaligned(bytes.len()) };
    if out.is_null() {
        if capacity != 0 {
            return Err(FfiError::invalid(
                "output pointer is null but its capacity is not 0; pass capacity 0 to query the size",
            ));
        }
        return Ok(());
    }
    if capacity < bytes.len() {
        return Err(FfiError::invalid(format!(
            "buffer too small: need {} bytes, capacity is {capacity}",
            bytes.len()
        )));
    }
    // SAFETY: non-null and at least `bytes.len()` writable bytes (capacity was
    // checked above); the source is an owned slice, so they cannot overlap.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
    Ok(())
}

fn handle_ref<'a>(handle: *const VecHandle) -> Result<&'a VecHandle, FfiError> {
    // SAFETY: null is rejected; otherwise the caller guarantees a live handle.
    unsafe { handle.as_ref() }.ok_or_else(|| FfiError::invalid("handle is null"))
}

fn handle_mut<'a>(handle: *mut VecHandle) -> Result<&'a mut VecHandle, FfiError> {
    // SAFETY: null is rejected; otherwise the caller guarantees a live handle
    // that no other thread uses during this call.
    unsafe { handle.as_mut() }.ok_or_else(|| FfiError::invalid("handle is null"))
}

fn check_index(handle: &VecHandle, index: usize) -> Result<(), FfiError> {
    let num_envs = handle.world.num_envs();
    if index >= num_envs {
        return Err(FfiError::invalid(format!(
            "env index {index} is out of range for {num_envs} environments"
        )));
    }
    Ok(())
}

/// Like [`ai_engine_vec_create`], with a JSON configuration and an explicit
/// thread count.
///
/// `config_json` is the `config` object of the protocol's `env/create` (the same
/// validation: unknown keys and out-of-range values are rejected). NULL, an empty
/// string or `null` select the defaults. `num_threads` 0 means every logical CPU
/// (at most 256), otherwise it must be in `[1, 256]`; 1 steps inline without a
/// thread pool, which is the cheapest choice for a handful of environments.
///
/// Returns `NULL` on failure; call [`ai_engine_last_error`] for the reason.
///
/// # Safety
/// `env_type` must point to a NUL-terminated UTF-8 string and `config_json` must
/// be NULL or point to one.
#[no_mangle]
pub extern "C" fn ai_engine_vec_create_ex(
    env_type: *const c_char,
    config_json: *const c_char,
    num_envs: usize,
    master_seed: u64,
    num_threads: usize,
) -> *mut VecHandle {
    set_error("");
    let created = catch_unwind(AssertUnwindSafe(|| -> Result<*mut VecHandle, FfiError> {
        let kind = parse_env_type(env_type)?;
        let config = if config_json.is_null() {
            EnvConfig::default_for(kind)
        } else {
            // SAFETY: non-null and NUL-terminated for the duration of this call.
            let text = unsafe { CStr::from_ptr(config_json) }
                .to_str()
                .map_err(|_| FfiError::invalid("config_json is not valid UTF-8"))?;
            if text.trim().is_empty() {
                EnvConfig::default_for(kind)
            } else {
                let value: Value = serde_json::from_str(text).map_err(|error| {
                    FfiError::invalid(format!("config_json is not valid JSON: {error}"))
                })?;
                EnvConfig::parse(kind, &value).map_err(|error| {
                    FfiError::invalid(format!("invalid config: {} {}", error.message, error.data))
                })?
            }
        };
        if num_threads > 256 {
            return Err(FfiError::invalid(format!(
                "num_threads is {num_threads}, expected 0 (auto) or 1..=256"
            )));
        }
        let threads = if num_threads == 0 {
            default_threads()
        } else {
            num_threads
        };
        build_handle(config, num_envs, master_seed, threads)
    }));
    finish_create(created)
}

/// Steps every environment once and reports the two end-of-episode flags
/// separately, plus the terminal observation of every environment that ended.
///
/// Environments that end are auto-reset inside the call, so `out_obs` already
/// holds the next episode's first observation. `out_final_obs` (optional: NULL
/// with length 0) receives, row by row, the observation the episode ended on for
/// each environment whose `out_terminated` or `out_truncated` is 1, and the
/// returned observation for every other row, so it never holds stale data.
/// `out_agent_rewards` (optional) receives `num_envs * agents_per_env` per-agent
/// rewards of the step that just ran (read before any auto-reset); it is an error
/// to request it for an environment type that reports none. Lengths count
/// elements, not bytes. Nothing is stepped when any argument is rejected.
///
/// # Safety
/// Every non-null pointer must be valid for the length passed next to it, the
/// buffers must not overlap, and `handle` must be a live pointer from
/// [`ai_engine_vec_create`] or [`ai_engine_vec_create_ex`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ai_engine_vec_step2(
    handle: *mut VecHandle,
    actions: *const f32,
    actions_len: usize,
    out_obs: *mut f32,
    out_obs_len: usize,
    out_rewards: *mut f32,
    out_rewards_len: usize,
    out_terminated: *mut u8,
    out_terminated_len: usize,
    out_truncated: *mut u8,
    out_truncated_len: usize,
    out_final_obs: *mut f32,
    out_final_obs_len: usize,
    out_agent_rewards: *mut f32,
    out_agent_rewards_len: usize,
) -> i32 {
    catch_ffi(|| {
        let handle = handle_mut(handle)?;
        let num_envs = handle.world.num_envs();
        let obs_dim = handle.world.obs_dim();
        let agents = handle.world.agents_per_env();
        let actions_buf = check_buffer(
            "actions",
            actions,
            actions_len,
            num_envs * handle.world.action_dim(),
        )?;
        let obs_buf = check_buffer("out_obs", out_obs, out_obs_len, num_envs * obs_dim)?;
        let rewards_buf = check_buffer("out_rewards", out_rewards, out_rewards_len, num_envs)?;
        let terminated_buf = check_buffer(
            "out_terminated",
            out_terminated,
            out_terminated_len,
            num_envs,
        )?;
        let truncated_buf =
            check_buffer("out_truncated", out_truncated, out_truncated_len, num_envs)?;
        let final_buf = check_optional(
            "out_final_obs",
            out_final_obs,
            out_final_obs_len,
            num_envs * obs_dim,
        )?;
        let agent_buf = check_optional(
            "out_agent_rewards",
            out_agent_rewards,
            out_agent_rewards_len,
            num_envs * agents,
        )?;
        if agent_buf.is_some() && agents == 0 {
            return Err(FfiError::invalid(
                "this environment type reports no per-agent rewards; pass out_agent_rewards NULL",
            ));
        }
        ensure_disjoint(&[
            Some(&actions_buf),
            Some(&obs_buf),
            Some(&rewards_buf),
            Some(&terminated_buf),
            Some(&truncated_buf),
            final_buf.as_ref(),
            agent_buf.as_ref(),
        ])?;
        // SAFETY: validated non-null, aligned, exactly `actions_len` elements,
        // and disjoint from every output buffer.
        let actions = unsafe { slice::from_raw_parts(actions, actions_len) };
        handle
            .world
            .step(actions)
            .map_err(|error| FfiError::engine(error.to_string()))?;
        // SAFETY: each output was validated above (non-null, aligned, exact
        // length) and the buffers are pairwise disjoint.
        let observations = unsafe { slice::from_raw_parts_mut(out_obs, out_obs_len) };
        observations.copy_from_slice(handle.world.observations());
        // SAFETY: see above.
        let rewards = unsafe { slice::from_raw_parts_mut(out_rewards, out_rewards_len) };
        rewards.copy_from_slice(handle.world.rewards());
        // SAFETY: see above.
        let terminated = unsafe { slice::from_raw_parts_mut(out_terminated, out_terminated_len) };
        terminated.copy_from_slice(handle.world.terminated());
        // SAFETY: see above.
        let truncated = unsafe { slice::from_raw_parts_mut(out_truncated, out_truncated_len) };
        truncated.copy_from_slice(handle.world.truncated());
        if final_buf.is_some() {
            // SAFETY: see above.
            let rows = unsafe { slice::from_raw_parts_mut(out_final_obs, out_final_obs_len) };
            let ended = terminated.iter().zip(truncated.iter());
            for ((row, (term, trunc)), index) in rows.chunks_exact_mut(obs_dim).zip(ended).zip(0..)
            {
                let range = index * obs_dim..(index + 1) * obs_dim;
                let source = if *term != 0 || *trunc != 0 {
                    handle.world.final_observations()
                } else {
                    handle.world.observations()
                };
                row.copy_from_slice(&source[range]);
            }
        }
        if agent_buf.is_some() {
            // SAFETY: see above.
            let per_agent =
                unsafe { slice::from_raw_parts_mut(out_agent_rewards, out_agent_rewards_len) };
            per_agent.copy_from_slice(handle.world.agent_rewards());
        }
        Ok(())
    })
}

/// Resets environment `index` with an explicit seed and writes its first
/// observation (`obs_dim` floats). The seeds `reset_all` and the auto-resets
/// derive from `(master_seed, env_index, episode_count)` are not affected.
///
/// # Safety
/// `out_obs` must be writable for `out_obs_len` floats and `handle` must be a
/// live pointer from [`ai_engine_vec_create`] or [`ai_engine_vec_create_ex`].
#[no_mangle]
pub extern "C" fn ai_engine_vec_reset_env(
    handle: *mut VecHandle,
    index: usize,
    seed: u64,
    out_obs: *mut f32,
    out_obs_len: usize,
) -> i32 {
    catch_ffi(|| {
        let handle = handle_mut(handle)?;
        check_index(handle, index)?;
        let obs_dim = handle.world.obs_dim();
        check_buffer("out_obs", out_obs, out_obs_len, obs_dim)?;
        handle
            .world
            .reset_env_with_seed(index, seed)
            .map_err(|error| FfiError::engine(error.to_string()))?;
        // SAFETY: validated non-null, aligned and exactly `obs_dim` elements.
        let out = unsafe { slice::from_raw_parts_mut(out_obs, obs_dim) };
        out.copy_from_slice(&handle.world.observations()[index * obs_dim..(index + 1) * obs_dim]);
        Ok(())
    })
}

/// Sets the master seed and restarts every environment's episode count at 0, so
/// the seeds of every later derived reset (`reset_all` and the auto-resets inside
/// `step`/`step2`) depend on `master_seed` alone, whatever ran before. A seeded
/// reset sequence is then reproducible: reseed, reset the environments with
/// explicit seeds through [`ai_engine_vec_reset_env`], and feed the same actions.
/// Environment states, observations, step outputs and hashes are unchanged.
///
/// # Safety
/// `handle` must be a live pointer from [`ai_engine_vec_create`] or
/// [`ai_engine_vec_create_ex`].
#[no_mangle]
pub extern "C" fn ai_engine_vec_reseed(handle: *mut VecHandle, master_seed: u64) -> i32 {
    catch_ffi(|| {
        handle_mut(handle)?.world.reseed(master_seed);
        Ok(())
    })
}

/// Writes the sealed snapshot of environment `index` (the envelope that
/// `snapshot/create` returns, checksummed and self-contained).
///
/// Size query: `*out_len` always receives the snapshot length. Call once with
/// `out_bytes = NULL, out_capacity = 0` to learn it, or with a buffer that may be
/// too small (then the call returns a negative code and `*out_len` still holds
/// the required length).
///
/// # Safety
/// `out_bytes` must be NULL or writable for `out_capacity` bytes, `out_len` must
/// be writable, and `handle` must be a live pointer from this library.
#[no_mangle]
pub extern "C" fn ai_engine_vec_snapshot_env(
    handle: *const VecHandle,
    index: usize,
    out_bytes: *mut u8,
    out_capacity: usize,
    out_len: *mut usize,
) -> i32 {
    catch_ffi(|| {
        let handle = handle_ref(handle)?;
        check_index(handle, index)?;
        let env = handle
            .world
            .env(index)
            .ok_or_else(|| FfiError::invalid("env index is out of range"))?;
        let bytes = env
            .snapshot()
            .map_err(|error| FfiError::engine(error.to_string()))?;
        write_sized(&bytes, out_bytes, out_capacity, out_len)
    })
}

/// Replaces environment `index` with a sealed snapshot of the same environment
/// kind and observation/action sizes, taken from any handle (the snapshot adopts
/// its own configuration, so `max_episode_ticks` and the like come from it). The
/// call is atomic: a corrupt, truncated or mismatching snapshot is rejected and
/// the environment is unchanged. A snapshot of a finished episode (a standalone
/// environment that ended; a handle's own environments auto-reset, so
/// `ai_engine_vec_snapshot_env` never produces one) is rejected as well, because
/// the environment would refuse every later step until it is reset; use
/// [`ai_engine_vec_reset_env`] to start a new episode. Its reward and flags read 0
/// afterwards and `out_obs` (optional: NULL with length 0, else `obs_dim` floats)
/// receives its observation.
///
/// # Safety
/// `bytes` must be readable for `len` bytes, `out_obs` NULL or writable for
/// `out_obs_len` floats, and `handle` a live pointer from this library.
#[no_mangle]
pub extern "C" fn ai_engine_vec_restore_env(
    handle: *mut VecHandle,
    index: usize,
    bytes: *const u8,
    len: usize,
    out_obs: *mut f32,
    out_obs_len: usize,
) -> i32 {
    catch_ffi(|| {
        let handle = handle_mut(handle)?;
        check_index(handle, index)?;
        let obs_dim = handle.world.obs_dim();
        if bytes.is_null() {
            return Err(FfiError::invalid("bytes pointer is null"));
        }
        if len == 0 {
            return Err(FfiError::invalid("snapshot length is 0"));
        }
        let obs_buf = check_optional("out_obs", out_obs, out_obs_len, obs_dim)?;
        // The input is only read and the output only written, but both are
        // caller memory: refuse to alias them.
        if let Some(obs_buf) = &obs_buf {
            let input = Buf {
                name: "bytes",
                addr: bytes as usize,
                bytes: len,
            };
            ensure_disjoint(&[Some(&input), Some(obs_buf)])?;
        }
        // SAFETY: non-null and the caller guarantees `len` readable bytes.
        let snapshot = unsafe { slice::from_raw_parts(bytes, len) };
        handle
            .world
            .restore_env(index, snapshot)
            .map_err(|error| FfiError::engine(error.to_string()))?;
        if obs_buf.is_some() {
            // SAFETY: validated non-null, aligned and exactly `obs_dim` elements.
            let out = unsafe { slice::from_raw_parts_mut(out_obs, obs_dim) };
            out.copy_from_slice(
                &handle.world.observations()[index * obs_dim..(index + 1) * obs_dim],
            );
        }
        Ok(())
    })
}

/// Writes a UTF-8 JSON description of the vectorized world (no terminating NUL),
/// using the size-query convention of [`ai_engine_vec_snapshot_env`].
///
/// Keys: `abi_version`, `env_type`, `num_envs`, `num_threads`, `num_agents`,
/// `agent_rewards_per_env` (0 when the environment has one scalar reward),
/// `obs_dim`, `action_dim`, `agent_obs_dim`, `agent_action_dim`,
/// `max_episode_ticks`, `observation` (`dim`, `fields[{name, offset, len}]`,
/// `low` and `high` as `null` for unbounded) and `action` (`dim`, `low`, `high`,
/// `names`).
///
/// # Safety
/// `out_json` must be NULL or writable for `out_capacity` bytes, `out_len` must
/// be writable, and `handle` must be a live pointer from this library.
#[no_mangle]
pub extern "C" fn ai_engine_vec_spec_json(
    handle: *const VecHandle,
    out_json: *mut u8,
    out_capacity: usize,
    out_len: *mut usize,
) -> i32 {
    catch_ffi(|| {
        let handle = handle_ref(handle)?;
        let text = spec_json(handle)?;
        write_sized(text.as_bytes(), out_json, out_capacity, out_len)
    })
}

fn action_names(kind: EnvKind, num_agents: usize) -> Vec<String> {
    let per_agent = ["forward", "strafe", "yaw"];
    match kind {
        EnvKind::PhysicsArena3d => per_agent.iter().map(|name| (*name).to_string()).collect(),
        EnvKind::MultiAgentForage => (0..num_agents)
            .flat_map(|agent| {
                per_agent
                    .iter()
                    .map(move |name| format!("agent_{agent}.{name}"))
            })
            .collect(),
    }
}

fn spec_json(handle: &VecHandle) -> Result<String, FfiError> {
    let world = &handle.world;
    let (Some(observation), Some(action)) = (world.observation_spec(), world.action_spec()) else {
        return Err(FfiError::engine("the world has no environments"));
    };
    let kind = handle.config.kind();
    let max_episode_ticks = match handle.config {
        EnvConfig::Arena(config) => config.max_episode_ticks,
        EnvConfig::Forage(config) => config.max_episode_ticks,
    };
    let agents = handle.num_agents;
    let mut observation_json =
        serde_json::to_value(observation).map_err(|error| FfiError::engine(error.to_string()))?;
    // The observation spec carries no bounds: unbounded is `null`.
    observation_json["low"] = Value::Null;
    observation_json["high"] = Value::Null;
    let spec = json!({
        "abi_version": 2,
        "env_type": kind.label(),
        "num_envs": world.num_envs(),
        "num_threads": world.num_threads(),
        "num_agents": agents,
        "agent_rewards_per_env": world.agents_per_env(),
        "obs_dim": world.obs_dim(),
        "action_dim": world.action_dim(),
        "agent_obs_dim": world.obs_dim() / agents,
        "agent_action_dim": world.action_dim() / agents,
        "max_episode_ticks": max_episode_ticks,
        "observation": observation_json,
        "action": {
            "dim": action.dim,
            "low": action.low,
            "high": action.high,
            "names": action_names(kind, agents),
        },
    });
    serde_json::to_string(&spec).map_err(|error| FfiError::engine(error.to_string()))
}

/// Writes every environment's canonical 32-byte BLAKE3 world hash, in order
/// (`num_envs * 32` bytes). Under the on-demand policy the hashes are computed
/// now from the current state, so they are never stale.
///
/// # Safety
/// `out_hashes` must be writable for `out_len` bytes and `handle` must be a
/// live pointer from this library.
#[no_mangle]
pub extern "C" fn ai_engine_vec_world_hashes32(
    handle: *mut VecHandle,
    out_hashes: *mut u8,
    out_len: usize,
) -> i32 {
    catch_ffi(|| {
        let handle = handle_mut(handle)?;
        let expected = handle.world.num_envs() * 32;
        check_buffer("out_hashes", out_hashes, out_len, expected)?;
        let hashes = handle.world.compute_world_hashes();
        // SAFETY: validated non-null and exactly `expected` writable bytes.
        let out = unsafe { slice::from_raw_parts_mut(out_hashes, expected) };
        // `expected` is `num_envs * 32`, so the slice splits into whole slots.
        for (slot, hash) in out.as_chunks_mut::<32>().0.iter_mut().zip(hashes) {
            *slot = *hash.as_bytes();
        }
        Ok(())
    })
}

/// Chooses whether `ai_engine_vec_step` and `ai_engine_vec_step2` compute each
/// environment's world hash: 0 = every tick (the default), 1 = on demand, where
/// steps skip the hash and `ai_engine_vec_world_hashes*` computes it from the
/// current state when asked. Both policies return identical hashes.
///
/// # Safety
/// `handle` must be a live pointer from this library.
#[no_mangle]
pub extern "C" fn ai_engine_vec_set_hash_policy(handle: *mut VecHandle, policy: i32) -> i32 {
    catch_ffi(|| {
        let handle = handle_mut(handle)?;
        let policy = match policy {
            0 => HashPolicy::EveryTick,
            1 => HashPolicy::OnDemand,
            other => {
                return Err(FfiError::invalid(format!(
                    "hash policy {other} is not 0 (every tick) or 1 (on demand)"
                )))
            }
        };
        handle.world.set_hash_policy(policy);
        Ok(())
    })
}

/// Output arrays of [`ai_engine_branch_rollout`]. Every length counts elements.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AiBranchOutputs {
    /// `sizeof(AiBranchOutputs)` as the caller compiled it; must equal the
    /// library's, so a layout change is detected instead of misread.
    pub struct_size: usize,
    /// Sum of each branch's rewards (`num_branches` floats).
    pub reward_sum: *mut f32,
    pub reward_sum_len: usize,
    /// Ticks each branch actually ran (`num_branches` values): fewer than
    /// `ticks` when the episode ended first.
    pub steps: *mut u64,
    pub steps_len: usize,
    /// 1 when a branch's episode terminated (`num_branches` bytes).
    pub terminated: *mut u8,
    pub terminated_len: usize,
    /// 1 when a branch's episode was truncated (`num_branches` bytes).
    pub truncated: *mut u8,
    pub truncated_len: usize,
    /// Optional (NULL with length 0): each branch's final 32-byte world hash
    /// (`num_branches * 32` bytes).
    pub final_hash: *mut u8,
    pub final_hash_len: usize,
    /// Optional (NULL with length 0): each branch's final observation
    /// (`num_branches * obs_dim` floats), taken before any reset.
    pub final_obs: *mut f32,
    pub final_obs_len: usize,
}

fn branch_error(error: BranchError) -> FfiError {
    match error {
        BranchError::Invalid { .. } | BranchError::Limit { .. } | BranchError::Config(_) => {
            FfiError::invalid(error.to_string())
        }
        BranchError::Done { .. } | BranchError::Execution { .. } => {
            FfiError::engine(error.to_string())
        }
    }
}

/// Runs `num_branches` independent what-if rollouts from the current state of
/// environment `env_index`, `ticks` ticks each, without changing the world.
///
/// `actions` holds `num_branches * ticks * action_dim` floats, laid out
/// `[branch][tick][action]`. Branches run on a worker pool of `num_threads`
/// (0 = the handle's thread count) from in-memory forks; a branch ends early
/// when its episode terminates or is truncated (no auto-reset: the outputs
/// describe the ending state). `gamma` must be in `[0, 1]`; it only discounts a
/// return that this call does not report, so pass 1.0. Results do not depend on
/// `num_threads`. At most 4,096 branches.
///
/// # Safety
/// `actions` must be readable for `actions_len` floats, `outputs` must point to a
/// valid [`AiBranchOutputs`] whose non-null pointers are writable for the lengths
/// beside them (and do not overlap), and `handle` must be a live pointer from
/// this library.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ai_engine_branch_rollout(
    handle: *mut VecHandle,
    env_index: usize,
    actions: *const f32,
    actions_len: usize,
    num_branches: usize,
    ticks: usize,
    gamma: f64,
    num_threads: usize,
    outputs: *const AiBranchOutputs,
) -> i32 {
    catch_ffi(|| {
        let handle = handle_mut(handle)?;
        check_index(handle, env_index)?;
        // SAFETY: null is rejected; otherwise the caller guarantees a valid struct.
        let outputs = unsafe { outputs.as_ref() }
            .ok_or_else(|| FfiError::invalid("outputs pointer is null"))?;
        if outputs.struct_size != std::mem::size_of::<AiBranchOutputs>() {
            return Err(FfiError::invalid(format!(
                "outputs.struct_size is {}, expected {}",
                outputs.struct_size,
                std::mem::size_of::<AiBranchOutputs>()
            )));
        }
        if num_branches == 0 || num_branches > 4_096 {
            return Err(FfiError::invalid(format!(
                "num_branches is {num_branches}, expected 1..=4096"
            )));
        }
        if ticks == 0 {
            return Err(FfiError::invalid("ticks must be at least 1"));
        }
        if num_threads > 256 {
            return Err(FfiError::invalid(format!(
                "num_threads is {num_threads}, expected 0 (handle default) or 1..=256"
            )));
        }
        let obs_dim = handle.world.obs_dim();
        let action_dim = handle.world.action_dim();
        let expected_actions = num_branches
            .checked_mul(ticks)
            .and_then(|count| count.checked_mul(action_dim))
            .ok_or_else(|| FfiError::invalid("num_branches * ticks * action_dim overflows"))?;
        let total_ticks = num_branches as u64 * ticks as u64;
        let actions_buf = check_buffer("actions", actions, actions_len, expected_actions)?;
        let reward_buf = check_buffer(
            "reward_sum",
            outputs.reward_sum,
            outputs.reward_sum_len,
            num_branches,
        )?;
        let steps_buf = check_buffer("steps", outputs.steps, outputs.steps_len, num_branches)?;
        let terminated_buf = check_buffer(
            "terminated",
            outputs.terminated,
            outputs.terminated_len,
            num_branches,
        )?;
        let truncated_buf = check_buffer(
            "truncated",
            outputs.truncated,
            outputs.truncated_len,
            num_branches,
        )?;
        let hash_buf = check_optional(
            "final_hash",
            outputs.final_hash,
            outputs.final_hash_len,
            num_branches * 32,
        )?;
        let obs_buf = check_optional(
            "final_obs",
            outputs.final_obs,
            outputs.final_obs_len,
            num_branches * obs_dim,
        )?;
        ensure_disjoint(&[
            Some(&actions_buf),
            Some(&reward_buf),
            Some(&steps_buf),
            Some(&terminated_buf),
            Some(&truncated_buf),
            hash_buf.as_ref(),
            obs_buf.as_ref(),
        ])?;
        // SAFETY: validated non-null, aligned, exact length, disjoint from the outputs.
        let actions = unsafe { slice::from_raw_parts(actions, actions_len) };
        let branches: Vec<Branch> = actions
            .chunks_exact(ticks * action_dim)
            .map(|branch| Branch {
                input: BranchInput::Actions(
                    branch
                        .chunks_exact(action_dim)
                        .map(<[f32]>::to_vec)
                        .collect(),
                ),
                until: Vec::new(),
            })
            .collect();
        let options = RolloutOptions {
            gamma,
            max_total_ticks: total_ticks,
            return_final_hash: hash_buf.is_some(),
            return_final_obs: obs_buf.is_some(),
            ..RolloutOptions::default()
        };
        let threads = if num_threads == 0 {
            handle.world.num_threads()
        } else {
            num_threads
        };
        let VecHandle { world, runner, .. } = handle;
        if runner.as_ref().map(|(existing, _)| *existing) != Some(threads) {
            let created = BranchRunner::new(threads).map_err(branch_error)?;
            *runner = Some((threads, created));
        }
        let root = world
            .env(env_index)
            .ok_or_else(|| FfiError::invalid("env index is out of range"))?;
        let results = match runner.as_mut() {
            Some((_, runner)) => runner.rollout(root, &branches, &options),
            None => return Err(FfiError::engine("branch runner is missing")),
        }
        .map_err(branch_error)?;
        // SAFETY: each output was validated above (non-null, aligned, exact
        // length) and the buffers are pairwise disjoint.
        let reward_sum = unsafe { slice::from_raw_parts_mut(outputs.reward_sum, num_branches) };
        // SAFETY: see above.
        let steps = unsafe { slice::from_raw_parts_mut(outputs.steps, num_branches) };
        // SAFETY: see above.
        let terminated = unsafe { slice::from_raw_parts_mut(outputs.terminated, num_branches) };
        // SAFETY: see above.
        let truncated = unsafe { slice::from_raw_parts_mut(outputs.truncated, num_branches) };
        for (index, result) in results.iter().enumerate() {
            reward_sum[index] = result.reward_sum;
            steps[index] = result.steps;
            terminated[index] = u8::from(result.terminated);
            truncated[index] = u8::from(result.truncated);
        }
        if hash_buf.is_some() {
            // SAFETY: see above.
            let hashes =
                unsafe { slice::from_raw_parts_mut(outputs.final_hash, num_branches * 32) };
            for (slot, result) in hashes.as_chunks_mut::<32>().0.iter_mut().zip(&results) {
                let hash = result
                    .final_hash
                    .ok_or_else(|| FfiError::engine("rollout omitted a requested hash"))?;
                *slot = *hash.as_bytes();
            }
        }
        if obs_buf.is_some() {
            // SAFETY: see above.
            let observations =
                unsafe { slice::from_raw_parts_mut(outputs.final_obs, num_branches * obs_dim) };
            for (slot, result) in observations.chunks_exact_mut(obs_dim).zip(&results) {
                let observation = result
                    .final_obs
                    .as_deref()
                    .filter(|observation| observation.len() == obs_dim)
                    .ok_or_else(|| FfiError::engine("rollout omitted a requested observation"))?;
                slot.copy_from_slice(observation);
            }
        }
        Ok(())
    })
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

#[cfg(test)]
mod v2_tests {
    use super::*;
    use engine_core::SimEnv;
    use std::ffi::CString;
    use std::ptr::{null, null_mut};

    fn last_error() -> String {
        // SAFETY: the pointer is owned by this thread's error slot.
        unsafe { CStr::from_ptr(ai_engine_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    fn create_ex(
        env_type: &str,
        config: Option<&str>,
        num_envs: usize,
        seed: u64,
        threads: usize,
    ) -> *mut VecHandle {
        let name = CString::new(env_type).unwrap();
        let config = config.map(|text| CString::new(text).unwrap());
        let handle = ai_engine_vec_create_ex(
            name.as_ptr(),
            config.as_ref().map_or(null(), |text| text.as_ptr()),
            num_envs,
            seed,
            threads,
        );
        assert!(!handle.is_null(), "create_ex failed: {}", last_error());
        handle
    }

    fn world<'a>(handle: *mut VecHandle) -> &'a mut VecHandle {
        // SAFETY: tests only pass live handles from `create_ex`.
        unsafe { &mut *handle }
    }

    /// Caller-side buffers of one handle.
    struct Out {
        obs: Vec<f32>,
        rewards: Vec<f32>,
        terminated: Vec<u8>,
        truncated: Vec<u8>,
        final_obs: Vec<f32>,
        agent_rewards: Vec<f32>,
    }

    impl Out {
        fn new(handle: *mut VecHandle) -> Self {
            let world = &world(handle).world;
            let envs = world.num_envs();
            Self {
                obs: vec![0.0; envs * world.obs_dim()],
                rewards: vec![0.0; envs],
                terminated: vec![0; envs],
                truncated: vec![0; envs],
                final_obs: vec![0.0; envs * world.obs_dim()],
                agent_rewards: vec![0.0; envs * world.agents_per_env()],
            }
        }
    }

    fn ptr_or_null<T>(values: &mut [T]) -> *mut T {
        if values.is_empty() {
            null_mut()
        } else {
            values.as_mut_ptr()
        }
    }

    /// Every argument of `ai_engine_vec_step2`, so a test can corrupt one.
    #[derive(Clone, Copy)]
    struct Step2Args {
        handle: *mut VecHandle,
        actions: *const f32,
        actions_len: usize,
        obs: *mut f32,
        obs_len: usize,
        rewards: *mut f32,
        rewards_len: usize,
        terminated: *mut u8,
        terminated_len: usize,
        truncated: *mut u8,
        truncated_len: usize,
        final_obs: *mut f32,
        final_obs_len: usize,
        agent_rewards: *mut f32,
        agent_rewards_len: usize,
    }

    impl Step2Args {
        fn new(handle: *mut VecHandle, actions: &[f32], out: &mut Out) -> Self {
            Self {
                handle,
                actions: actions.as_ptr(),
                actions_len: actions.len(),
                obs: out.obs.as_mut_ptr(),
                obs_len: out.obs.len(),
                rewards: out.rewards.as_mut_ptr(),
                rewards_len: out.rewards.len(),
                terminated: out.terminated.as_mut_ptr(),
                terminated_len: out.terminated.len(),
                truncated: out.truncated.as_mut_ptr(),
                truncated_len: out.truncated.len(),
                final_obs: ptr_or_null(&mut out.final_obs),
                final_obs_len: out.final_obs.len(),
                agent_rewards: ptr_or_null(&mut out.agent_rewards),
                agent_rewards_len: out.agent_rewards.len(),
            }
        }

        fn call(&self) -> i32 {
            ai_engine_vec_step2(
                self.handle,
                self.actions,
                self.actions_len,
                self.obs,
                self.obs_len,
                self.rewards,
                self.rewards_len,
                self.terminated,
                self.terminated_len,
                self.truncated,
                self.truncated_len,
                self.final_obs,
                self.final_obs_len,
                self.agent_rewards,
                self.agent_rewards_len,
            )
        }
    }

    fn step2(handle: *mut VecHandle, actions: &[f32], out: &mut Out) -> i32 {
        Step2Args::new(handle, actions, out).call()
    }

    /// Deterministic actions from integers only (no `std` transcendentals).
    fn scripted(tick: usize, count: usize) -> Vec<f32> {
        (0..count)
            .map(|slot| ((tick * 7 + slot * 3) % 17) as f32 / 8.0 - 1.0)
            .collect()
    }

    fn spec_of(handle: *mut VecHandle) -> Value {
        let mut length = 0usize;
        assert_eq!(
            ai_engine_vec_spec_json(handle, null_mut(), 0, &mut length),
            0,
            "{}",
            last_error()
        );
        let mut bytes = vec![0u8; length];
        assert_eq!(
            ai_engine_vec_spec_json(handle, bytes.as_mut_ptr(), bytes.len(), &mut length),
            0
        );
        assert_eq!(length, bytes.len());
        serde_json::from_slice(&bytes).unwrap()
    }

    fn hashes32(handle: *mut VecHandle) -> Vec<u8> {
        let mut out = vec![0u8; world(handle).world.num_envs() * 32];
        assert_eq!(
            ai_engine_vec_world_hashes32(handle, out.as_mut_ptr(), out.len()),
            0,
            "{}",
            last_error()
        );
        out
    }

    fn snapshot(handle: *mut VecHandle, index: usize) -> Vec<u8> {
        let mut length = 0usize;
        assert_eq!(
            ai_engine_vec_snapshot_env(handle, index, null_mut(), 0, &mut length),
            0,
            "{}",
            last_error()
        );
        let mut bytes = vec![0u8; length];
        assert_eq!(
            ai_engine_vec_snapshot_env(handle, index, bytes.as_mut_ptr(), bytes.len(), &mut length),
            0
        );
        bytes
    }

    #[test]
    fn v1_signatures_are_unchanged() {
        // Compile-time pins: any change to a v1 symbol's signature breaks these.
        let _: extern "C" fn(*const c_char, usize, u64) -> *mut VecHandle = ai_engine_vec_create;
        let _: extern "C" fn(*const VecHandle) -> usize = ai_engine_vec_obs_dim;
        let _: extern "C" fn(*const VecHandle) -> usize = ai_engine_vec_action_dim;
        let _: extern "C" fn(*mut VecHandle, *mut f32, usize) -> i32 = ai_engine_vec_reset_all;
        let _: extern "C" fn(
            *mut VecHandle,
            *const f32,
            usize,
            *mut f32,
            *mut f32,
            *mut u8,
        ) -> i32 = ai_engine_vec_step;
        let _: extern "C" fn(*mut VecHandle, *mut u64, usize) -> i32 = ai_engine_vec_world_hashes;
        let _: extern "C" fn(*mut VecHandle) = ai_engine_vec_destroy;
        let _: extern "C" fn() -> *const c_char = ai_engine_last_error;
        let _: extern "C" fn() -> *const c_char = ai_engine_version;
    }

    #[test]
    fn create_ex_applies_the_config_and_thread_count() {
        let handle = create_ex(
            "physics_arena_3d",
            Some(r#"{"max_episode_ticks": 30, "lidar_rays": 8}"#),
            3,
            5,
            1,
        );
        let spec = spec_of(handle);
        assert_eq!(spec["abi_version"], 2);
        assert_eq!(spec["max_episode_ticks"], 30);
        assert_eq!(spec["num_threads"], 1);
        assert_eq!(spec["num_envs"], 3);
        assert_eq!(spec["obs_dim"], 8 + 9 + 4);
        ai_engine_vec_destroy(handle);

        // NULL, empty and `null` all mean the default configuration.
        for config in [None, Some(""), Some("  "), Some("null")] {
            let handle = create_ex("multi_agent_forage", config, 1, 1, 0);
            assert_eq!(spec_of(handle)["num_agents"], 4);
            ai_engine_vec_destroy(handle);
        }

        let name = CString::new("physics_arena_3d").unwrap();
        for (config, needle) in [
            (r#"{"num_agent": 8}"#, "unknown config keys"),
            (r#"{"arena_half_extent": 1e20}"#, "arena_half_extent"),
            (r#"{"lidar_rays": 7}"#, "lidar_rays"),
            ("[1, 2]", "config"),
            ("{not json", "not valid JSON"),
        ] {
            let text = CString::new(config).unwrap();
            let handle = ai_engine_vec_create_ex(name.as_ptr(), text.as_ptr(), 1, 1, 1);
            assert!(handle.is_null(), "{config} must be rejected");
            assert!(last_error().contains(needle), "{config}: {}", last_error());
        }
        for (envs, threads) in [(0usize, 1usize), (4_097, 1), (1, 257)] {
            let handle = ai_engine_vec_create_ex(name.as_ptr(), null(), envs, 1, threads);
            assert!(handle.is_null(), "{envs} envs / {threads} threads");
            assert!(!last_error().is_empty());
        }

        // The only required pointer is `env_type`: NULL is an error, not a crash,
        // and so is a string that is not UTF-8 (in either string argument).
        assert!(ai_engine_vec_create_ex(null(), null(), 1, 1, 1).is_null());
        assert!(
            last_error().contains("env_type pointer is null"),
            "{}",
            last_error()
        );
        let not_utf8 = CString::new(vec![0xffu8, 0xfe]).unwrap();
        assert!(ai_engine_vec_create_ex(not_utf8.as_ptr(), null(), 1, 1, 1).is_null());
        assert!(last_error().contains("UTF-8"), "{}", last_error());
        assert!(ai_engine_vec_create_ex(name.as_ptr(), not_utf8.as_ptr(), 1, 1, 1).is_null());
        assert!(last_error().contains("UTF-8"), "{}", last_error());
        // A successful call clears the message of the failed one.
        let handle = create_ex("physics_arena_3d", None, 1, 1, 1);
        assert!(last_error().is_empty(), "{}", last_error());
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn spec_json_reports_bounds_and_names() {
        let arena = create_ex("physics_arena_3d", None, 2, 1, 1);
        let spec = spec_of(arena);
        assert_eq!(spec["env_type"], "physics_arena_3d");
        assert_eq!(spec["obs_dim"], 29);
        assert_eq!(spec["action_dim"], 3);
        assert_eq!(spec["num_agents"], 1);
        assert_eq!(spec["agent_rewards_per_env"], 0);
        assert_eq!(spec["action"]["low"], json!([-1.0, -1.0, -1.0]));
        assert_eq!(spec["action"]["high"], json!([1.0, 1.0, 1.0]));
        assert_eq!(spec["action"]["names"], json!(["forward", "strafe", "yaw"]));
        assert_eq!(spec["observation"]["low"], Value::Null);
        assert_eq!(spec["observation"]["high"], Value::Null);
        assert_eq!(spec["observation"]["fields"][0]["name"], "lidar");
        assert_eq!(spec["observation"]["fields"][0]["len"], 16);
        ai_engine_vec_destroy(arena);

        let forage = create_ex("multi_agent_forage", None, 2, 1, 1);
        let spec = spec_of(forage);
        assert_eq!(spec["obs_dim"], 92);
        assert_eq!(spec["action_dim"], 12);
        assert_eq!(spec["num_agents"], 4);
        assert_eq!(spec["agent_rewards_per_env"], 4);
        assert_eq!(spec["agent_obs_dim"], 23);
        assert_eq!(spec["agent_action_dim"], 3);
        assert_eq!(spec["action"]["names"][4], "agent_1.strafe");
        assert_eq!(spec["action"]["low"].as_array().unwrap().len(), 12);
        ai_engine_vec_destroy(forage);
    }

    #[test]
    fn step2_matches_in_process_vecworld_over_10000_steps() {
        const STEPS: usize = 10_000;
        let handle = create_ex("physics_arena_3d", None, 1, 20_261_206, 1);
        let mut reference =
            VecWorld::new(1, 20_261_206, 1, || AnyEnv::new(EnvKind::PhysicsArena3d)).unwrap();
        let mut out = Out::new(handle);
        let action_dim = reference.action_dim();
        let mut truncations = Vec::new();
        for step in 0..STEPS {
            // Zero actions: the agent never reaches the goal, so every episode
            // is truncated at tick 900 (the arena default).
            let actions = vec![0.0f32; action_dim];
            assert_eq!(step2(handle, &actions, &mut out), 0, "{}", last_error());
            reference.step(&actions).unwrap();
            assert_eq!(out.terminated, reference.terminated(), "step {step}");
            assert_eq!(out.truncated, reference.truncated(), "step {step}");
            assert_eq!(out.obs, reference.observations(), "step {step}");
            assert_eq!(out.rewards, reference.rewards(), "step {step}");
            if out.truncated[0] == 1 {
                truncations.push(step + 1);
                assert_eq!(out.terminated[0], 0);
                assert_eq!(out.final_obs, reference.final_observations());
                assert_ne!(out.final_obs, out.obs, "final obs is the pre-reset one");
            } else {
                assert_eq!(
                    out.final_obs, out.obs,
                    "non-ended rows echo the observation"
                );
            }
        }
        assert_eq!(
            truncations,
            (1..=11).map(|episode| episode * 900).collect::<Vec<_>>(),
            "arena truncates at tick 900, 11 times in 10,000 steps"
        );
        assert_eq!(
            hashes32(handle),
            reference.compute_world_hashes()[0].as_bytes().to_vec()
        );
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn step2_flags_agent_rewards_and_final_obs_match_vecworld_for_forage_and_scripted_arena() {
        for (env_type, config, steps) in [
            (
                "multi_agent_forage",
                r#"{"max_episode_ticks": 40}"#,
                400usize,
            ),
            (
                "physics_arena_3d",
                r#"{"max_episode_ticks": 60, "arena_half_extent": 4, "goal_radius": 1.6}"#,
                600usize,
            ),
        ] {
            let handle = create_ex(env_type, Some(config), 3, 7, 2);
            let kind = EnvKind::parse(env_type).unwrap();
            let parsed: Value = serde_json::from_str(config).unwrap();
            let env_config = EnvConfig::parse(kind, &parsed).unwrap();
            let mut reference = VecWorld::new(3, 7, 2, || env_config.build()).unwrap();
            let mut out = Out::new(handle);
            let (mut terminations, mut truncations) = (0usize, 0usize);
            for step in 0..steps {
                let actions = scripted(step, 3 * reference.action_dim());
                assert_eq!(step2(handle, &actions, &mut out), 0, "{}", last_error());
                reference.step(&actions).unwrap();
                assert_eq!(out.terminated, reference.terminated(), "{env_type} {step}");
                assert_eq!(out.truncated, reference.truncated(), "{env_type} {step}");
                assert_eq!(out.obs, reference.observations());
                assert_eq!(out.rewards, reference.rewards());
                assert_eq!(out.agent_rewards, reference.agent_rewards());
                for env in 0..3 {
                    let row = env * reference.obs_dim()..(env + 1) * reference.obs_dim();
                    let ended = out.terminated[env] != 0 || out.truncated[env] != 0;
                    let expected = if ended {
                        reference.final_observations()
                    } else {
                        reference.observations()
                    };
                    assert_eq!(
                        out.final_obs[row.clone()],
                        expected[row],
                        "{env_type} {step}"
                    );
                    terminations += usize::from(out.terminated[env]);
                    truncations += usize::from(out.truncated[env]);
                }
                if env_type == "multi_agent_forage" {
                    for env in 0..3 {
                        let agents = &out.agent_rewards[env * 4..(env + 1) * 4];
                        let sum: f32 = agents.iter().sum();
                        assert_eq!(sum.to_bits(), out.rewards[env].to_bits(), "{step}");
                    }
                }
            }
            assert!(
                truncations + terminations > 0,
                "{env_type}: no episode ended in {steps} steps"
            );
            if env_type == "physics_arena_3d" {
                assert!(
                    terminations > 0,
                    "a goal radius of 1.6 m is reached sometimes"
                );
                assert!(truncations > 0, "the short horizon must truncate");
            }
            ai_engine_vec_destroy(handle);
        }
    }

    #[test]
    fn world_hashes32_equals_the_rust_world_hash_bytes_under_both_policies() {
        let every = create_ex("physics_arena_3d", None, 3, 11, 2);
        let on_demand = create_ex("physics_arena_3d", None, 3, 11, 2);
        assert_eq!(ai_engine_vec_set_hash_policy(on_demand, 1), 0);
        let mut first = Out::new(every);
        let mut second = Out::new(on_demand);
        let action_dim = world(every).world.action_dim();
        for step in 0..120 {
            let actions = scripted(step, 3 * action_dim);
            assert_eq!(step2(every, &actions, &mut first), 0);
            assert_eq!(step2(on_demand, &actions, &mut second), 0);
            if step % 40 == 39 {
                let bytes = hashes32(every);
                let truth: Vec<u8> = world(every)
                    .world
                    .envs()
                    .iter()
                    .flat_map(|env| env.world_hash().as_bytes().to_vec())
                    .collect();
                assert_eq!(bytes, truth, "step {step}");
                assert_eq!(hashes32(on_demand), bytes, "on-demand at step {step}");
            }
        }
        assert_eq!(first.obs, second.obs);
        ai_engine_vec_destroy(every);
        ai_engine_vec_destroy(on_demand);
    }

    #[test]
    fn explicit_seed_reset_is_reproducible_and_leaves_other_envs_alone() {
        let handle = create_ex("physics_arena_3d", None, 2, 3, 1);
        let mut out = Out::new(handle);
        let action_dim = world(handle).world.action_dim();
        for step in 0..5 {
            assert_eq!(step2(handle, &scripted(step, 2 * action_dim), &mut out), 0);
        }
        let other_before = out.obs[29..58].to_vec();
        let (mut first, mut second) = (vec![0.0f32; 29], vec![0.0f32; 29]);
        assert_eq!(
            ai_engine_vec_reset_env(handle, 0, 99, first.as_mut_ptr(), first.len()),
            0
        );
        for step in 0..7 {
            assert_eq!(step2(handle, &scripted(step, 2 * action_dim), &mut out), 0);
        }
        assert_eq!(
            ai_engine_vec_reset_env(handle, 0, 99, second.as_mut_ptr(), second.len()),
            0
        );
        assert_eq!(
            first, second,
            "the same seed gives the same first observation"
        );
        assert_eq!(world(handle).world.observations()[..29], second[..]);
        assert_ne!(
            other_before[..],
            world(handle).world.observations()[29..58],
            "env 1 kept stepping"
        );
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn snapshot_and_restore_round_trip_with_a_size_query() {
        let handle = create_ex("physics_arena_3d", None, 2, 21, 1);
        let mut out = Out::new(handle);
        let action_dim = world(handle).world.action_dim();
        for step in 0..30 {
            assert_eq!(step2(handle, &scripted(step, 2 * action_dim), &mut out), 0);
        }
        let mut length = 0usize;
        assert_eq!(
            ai_engine_vec_snapshot_env(handle, 1, null_mut(), 0, &mut length),
            0
        );
        assert!(length > 1_000, "a sealed snapshot is kilobytes: {length}");
        let mut small = vec![0u8; length - 1];
        length = 0;
        assert!(
            ai_engine_vec_snapshot_env(handle, 1, small.as_mut_ptr(), small.len(), &mut length) < 0
        );
        assert!(last_error().contains("buffer too small"));
        assert_eq!(length, small.len() + 1, "out_len still reports the size");
        let bytes = snapshot(handle, 1);
        assert_eq!(bytes.len(), length);

        let hash_at_snapshot = hashes32(handle)[32..].to_vec();
        let observation_at_snapshot = out.obs[29..58].to_vec();
        let mut continued = Vec::new();
        for step in 30..50 {
            assert_eq!(step2(handle, &scripted(step, 2 * action_dim), &mut out), 0);
            continued.push(out.obs[29..58].to_vec());
        }
        assert_ne!(hashes32(handle)[32..], hash_at_snapshot[..]);

        // Restore into the same handle: state and observation return, and the
        // replay of the same actions matches the first pass bit for bit.
        let mut restored_obs = vec![0.0f32; 29];
        assert_eq!(
            ai_engine_vec_restore_env(
                handle,
                1,
                bytes.as_ptr(),
                bytes.len(),
                restored_obs.as_mut_ptr(),
                restored_obs.len()
            ),
            0,
            "{}",
            last_error()
        );
        assert_eq!(restored_obs, observation_at_snapshot);
        assert_eq!(hashes32(handle)[32..], hash_at_snapshot[..]);
        for (offset, step) in (30..50).enumerate() {
            assert_eq!(step2(handle, &scripted(step, 2 * action_dim), &mut out), 0);
            assert_eq!(out.obs[29..58], continued[offset][..], "replay step {step}");
        }

        // A snapshot restores into a different handle of the same kind.
        let other = create_ex("physics_arena_3d", None, 1, 99, 1);
        assert_eq!(
            ai_engine_vec_restore_env(other, 0, bytes.as_ptr(), bytes.len(), null_mut(), 0),
            0
        );
        assert_eq!(hashes32(other), hash_at_snapshot);
        ai_engine_vec_destroy(other);
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn restore_rejects_corrupt_foreign_and_mismatching_snapshots_atomically() {
        let handle = create_ex("physics_arena_3d", None, 1, 5, 1);
        let mut out = Out::new(handle);
        for step in 0..10 {
            assert_eq!(step2(handle, &scripted(step, 3), &mut out), 0);
        }
        let before = hashes32(handle);
        let good = snapshot(handle, 0);
        let mut corrupt = good.clone();
        let middle = corrupt.len() / 2;
        corrupt[middle] ^= 0x40;
        let forage = create_ex("multi_agent_forage", None, 1, 5, 1);
        let foreign = snapshot(forage, 0);
        let lidar8 = create_ex("physics_arena_3d", Some(r#"{"lidar_rays": 8}"#), 1, 5, 1);
        let resized = snapshot(lidar8, 0);
        for (label, bytes) in [
            ("corrupt", &corrupt[..]),
            ("truncated", &good[..good.len() - 7]),
            ("garbage", &[1u8, 2, 3][..]),
            ("forage into arena", &foreign[..]),
            ("different observation size", &resized[..]),
        ] {
            assert!(
                ai_engine_vec_restore_env(handle, 0, bytes.as_ptr(), bytes.len(), null_mut(), 0)
                    < 0,
                "{label} must be rejected"
            );
            assert!(!last_error().is_empty(), "{label}");
            assert_eq!(hashes32(handle), before, "{label} left the env unchanged");
        }
        assert_eq!(step2(handle, &scripted(10, 3), &mut out), 0);
        for other in [forage, lidar8, handle] {
            ai_engine_vec_destroy(other);
        }
    }

    #[test]
    fn restore_rejects_a_finished_episode_snapshot_and_the_world_keeps_stepping() {
        let config = r#"{"max_episode_ticks": 12}"#;
        for (env_type, threads) in [
            ("physics_arena_3d", 1usize),
            ("physics_arena_3d", 2),
            ("multi_agent_forage", 1),
        ] {
            let what = format!("{env_type} on {threads} thread(s)");
            let handle = create_ex(env_type, Some(config), 3, 4, threads);
            let mut out = Out::new(handle);
            let (action_dim, obs_dim) = {
                let world = &world(handle).world;
                (world.action_dim(), world.obs_dim())
            };

            // A standalone environment (a handle's own environments auto-reset,
            // so only these produce one) stepped until its episode has ended.
            let kind = EnvKind::parse(env_type).unwrap();
            let parsed: Value = serde_json::from_str(config).unwrap();
            let mut standalone = EnvConfig::parse(kind, &parsed).unwrap().build().unwrap();
            standalone.reset(7).unwrap();
            let live = standalone.snapshot().unwrap();
            let zero = vec![0.0f32; action_dim];
            for _ in 0..12 {
                standalone.step(&zero).unwrap();
            }
            assert!(standalone.is_done(), "{what}");
            assert!(standalone.step(&zero).is_err(), "{what}: refuses to step");
            let finished = standalone.snapshot().unwrap();

            for step in 0..4 {
                assert_eq!(step2(handle, &scripted(step, 3 * action_dim), &mut out), 0);
            }
            let before = hashes32(handle);
            let total = world(handle).world.total_steps();
            let counts = world(handle).world.episode_counts().to_vec();
            let mut row = vec![0.0f32; obs_dim];
            rejected(
                ai_engine_vec_restore_env(
                    handle,
                    1,
                    finished.as_ptr(),
                    finished.len(),
                    row.as_mut_ptr(),
                    row.len(),
                ),
                &what,
            );
            assert!(last_error().contains("ended"), "{what}: {}", last_error());
            assert_eq!(hashes32(handle), before, "{what}: nothing changed");
            assert_eq!(world(handle).world.total_steps(), total, "{what}");
            assert_eq!(world(handle).world.episode_counts(), counts.as_slice());
            assert!(
                row.iter().all(|value| *value == 0.0),
                "{what}: out_obs untouched"
            );

            // Every later step succeeds and advances all three environments.
            for step in 4..8 {
                assert_eq!(
                    step2(handle, &scripted(step, 3 * action_dim), &mut out),
                    0,
                    "{what}: step {step}: {}",
                    last_error()
                );
            }
            assert_eq!(world(handle).world.total_steps(), total + 4 * 3, "{what}");

            // Positive control: the same environment before it ended restores.
            assert_eq!(
                ai_engine_vec_restore_env(
                    handle,
                    1,
                    live.as_ptr(),
                    live.len(),
                    row.as_mut_ptr(),
                    row.len()
                ),
                0,
                "{what}: {}",
                last_error()
            );
            assert_eq!(world(handle).world.env(1).unwrap().tick(), 0, "{what}");
            assert_eq!(
                step2(handle, &scripted(8, 3 * action_dim), &mut out),
                0,
                "{what}: {}",
                last_error()
            );
            ai_engine_vec_destroy(handle);
        }
    }

    /// Observation bits, end flags and final hashes of `steps` scripted steps.
    fn run_scripted(handle: *mut VecHandle, steps: usize) -> (Vec<u32>, Vec<u8>, Vec<u8>) {
        let mut out = Out::new(handle);
        let count = world(handle).world.num_envs() * world(handle).world.action_dim();
        let (mut observations, mut flags) = (Vec::new(), Vec::new());
        for step in 0..steps {
            let code = step2(handle, &scripted(step, count), &mut out);
            assert_eq!(code, 0, "{}", last_error());
            observations.extend(out.obs.iter().map(|value| value.to_bits()));
            flags.extend_from_slice(&out.terminated);
            flags.extend_from_slice(&out.truncated);
        }
        (observations, flags, hashes32(handle))
    }

    /// A world with its own master seed, thread count and history, optionally
    /// reseeded, then every environment reset with an explicit seed and stepped.
    fn seeded_run(
        master: u64,
        threads: usize,
        warmup: usize,
        reseed: Option<u64>,
    ) -> (Vec<u32>, Vec<u8>, Vec<u8>) {
        let config = r#"{"max_episode_ticks": 7}"#;
        let handle = create_ex("physics_arena_3d", Some(config), 3, master, threads);
        run_scripted(handle, warmup);
        if let Some(seed) = reseed {
            assert_eq!(ai_engine_vec_reseed(handle, seed), 0, "{}", last_error());
        }
        let mut row = vec![0.0f32; world(handle).world.obs_dim()];
        for index in 0..3 {
            let seed = 1_000 + index as u64;
            let code = ai_engine_vec_reset_env(handle, index, seed, row.as_mut_ptr(), row.len());
            assert_eq!(code, 0, "{}", last_error());
        }
        let result = run_scripted(handle, 40);
        ai_engine_vec_destroy(handle);
        result
    }

    #[test]
    fn reseed_makes_every_later_derived_reset_a_function_of_the_new_seed() {
        let reference = seeded_run(1, 1, 3, Some(77));
        let truncations: usize = reference
            .1
            .chunks(6)
            .map(|step| {
                step[3..]
                    .iter()
                    .map(|flag| usize::from(*flag))
                    .sum::<usize>()
            })
            .sum();
        assert!(
            truncations >= 3 * 5,
            "40 steps of 7-tick episodes cross at least 5 auto-resets per env: {truncations}"
        );

        // Another master seed, thread count and history, but the same reseed:
        // the same observations and flags at every step, and the same hashes.
        for (master, threads, warmup) in [(2u64, 1usize, 11usize), (99, 2, 0), (u64::MAX, 4, 20)] {
            assert_eq!(
                seeded_run(master, threads, warmup, Some(77)),
                reference,
                "master {master}, {threads} thread(s), {warmup} warm-up steps"
            );
        }
        // Without the reseed those histories diverge at the first auto-reset
        // (the control that shows the test can fail), and another reseed value
        // gives another run.
        assert_ne!(
            seeded_run(1, 1, 3, None).0,
            seeded_run(2, 1, 11, None).0,
            "no reseed: the derived sequence still depends on the history"
        );
        assert_ne!(seeded_run(1, 1, 3, Some(78)).0, reference.0);
    }

    #[test]
    fn branch_rollout_matches_manual_stepping_for_any_thread_count() {
        let config = r#"{"max_episode_ticks": 45}"#;
        let handle = create_ex("physics_arena_3d", Some(config), 2, 33, 2);
        let mut out = Out::new(handle);
        let (action_dim, obs_dim) = {
            let world = &world(handle).world;
            (world.action_dim(), world.obs_dim())
        };
        for step in 0..20 {
            assert_eq!(step2(handle, &scripted(step, 2 * action_dim), &mut out), 0);
        }
        let (branches, ticks) = (6usize, 40usize);
        let actions: Vec<f32> = (0..branches * ticks)
            .flat_map(|index| scripted(index * 5 + 1, action_dim))
            .collect();
        let root_hash = hashes32(handle);

        type Results = (Vec<u32>, Vec<u64>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u32>);
        let run = |threads: usize| -> Results {
            let mut reward_sum = vec![0.0f32; branches];
            let mut steps = vec![0u64; branches];
            let mut terminated = vec![0u8; branches];
            let mut truncated = vec![0u8; branches];
            let mut final_hash = vec![0u8; branches * 32];
            let mut final_obs = vec![0.0f32; branches * obs_dim];
            let outputs = AiBranchOutputs {
                struct_size: std::mem::size_of::<AiBranchOutputs>(),
                reward_sum: reward_sum.as_mut_ptr(),
                reward_sum_len: branches,
                steps: steps.as_mut_ptr(),
                steps_len: branches,
                terminated: terminated.as_mut_ptr(),
                terminated_len: branches,
                truncated: truncated.as_mut_ptr(),
                truncated_len: branches,
                final_hash: final_hash.as_mut_ptr(),
                final_hash_len: final_hash.len(),
                final_obs: final_obs.as_mut_ptr(),
                final_obs_len: final_obs.len(),
            };
            let code = ai_engine_branch_rollout(
                handle,
                1,
                actions.as_ptr(),
                actions.len(),
                branches,
                ticks,
                1.0,
                threads,
                &outputs,
            );
            assert_eq!(code, 0, "{}", last_error());
            (
                reward_sum.iter().map(|value| value.to_bits()).collect(),
                steps,
                terminated,
                truncated,
                final_hash,
                final_obs.iter().map(|value| value.to_bits()).collect(),
            )
        };
        let one = run(1);
        let many = run(4);
        assert_eq!(one, many, "results do not depend on the thread count");
        assert_eq!(hashes32(handle), root_hash, "the root is never advanced");

        // Manual replay of every branch on an envelope fork of the same root.
        let root_bytes = world(handle).world.env(1).unwrap().snapshot().unwrap();
        for branch in 0..branches {
            let mut env = AnyEnv::from_snapshot(&root_bytes).unwrap();
            let mut sum = 0.0f32;
            let mut ran = 0u64;
            let (mut ended_terminated, mut ended_truncated) = (false, false);
            for tick in 0..ticks {
                let start = (branch * ticks + tick) * action_dim;
                let outcome = env.advance(&actions[start..start + action_dim]).unwrap();
                sum += outcome.reward;
                ran += 1;
                ended_terminated = outcome.terminated;
                ended_truncated = outcome.truncated;
                if outcome.terminated || outcome.truncated {
                    break;
                }
            }
            assert_eq!(one.0[branch], sum.to_bits(), "branch {branch}");
            assert_eq!(one.1[branch], ran, "branch {branch}");
            assert_eq!(one.2[branch] != 0, ended_terminated);
            assert_eq!(one.3[branch] != 0, ended_truncated);
            assert_eq!(
                &one.4[branch * 32..(branch + 1) * 32],
                env.world_hash().as_bytes()
            );
            let expected: Vec<u32> = env.observation().iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                one.5[branch * obs_dim..(branch + 1) * obs_dim],
                expected[..]
            );
        }
        assert!(
            one.1.iter().all(|steps| *steps < ticks as u64),
            "a 45-tick episode that is 20 ticks in ends before 40 more ticks"
        );
        ai_engine_vec_destroy(handle);
    }

    fn rejected(code: i32, what: &str) {
        assert!(code < 0, "{what}: expected a negative code, got {code}");
        assert!(!last_error().is_empty(), "{what}: no error message");
    }

    #[test]
    fn step2_rejects_null_pointers_wrong_lengths_and_overlaps_without_stepping() {
        let handle = create_ex("physics_arena_3d", None, 2, 1, 1);
        let mut out = Out::new(handle);
        let actions = vec![0.0f32; 6];
        let good = Step2Args::new(handle, &actions, &mut out);
        assert_eq!(good.call(), 0, "positive control: {}", last_error());
        let steps_before = world(handle).world.total_steps();
        let before = hashes32(handle);

        let mut agent_on_arena = good;
        agent_on_arena.agent_rewards = good.final_obs;
        agent_on_arena.agent_rewards_len = 2;
        let mut overlap = good;
        overlap.final_obs = good.obs;
        let cases = [
            (
                "null handle",
                Step2Args {
                    handle: null_mut(),
                    ..good
                },
            ),
            (
                "null actions",
                Step2Args {
                    actions: null(),
                    ..good
                },
            ),
            (
                "wrong actions_len",
                Step2Args {
                    actions_len: 5,
                    ..good
                },
            ),
            (
                "null out_obs",
                Step2Args {
                    obs: null_mut(),
                    ..good
                },
            ),
            (
                "wrong out_obs_len",
                Step2Args {
                    obs_len: 59,
                    ..good
                },
            ),
            (
                "null out_rewards",
                Step2Args {
                    rewards: null_mut(),
                    ..good
                },
            ),
            (
                "wrong out_rewards_len",
                Step2Args {
                    rewards_len: 1,
                    ..good
                },
            ),
            (
                "null out_terminated",
                Step2Args {
                    terminated: null_mut(),
                    ..good
                },
            ),
            (
                "wrong out_terminated_len",
                Step2Args {
                    terminated_len: 3,
                    ..good
                },
            ),
            (
                "null out_truncated",
                Step2Args {
                    truncated: null_mut(),
                    ..good
                },
            ),
            (
                "wrong out_truncated_len",
                Step2Args {
                    truncated_len: 0,
                    ..good
                },
            ),
            (
                "null out_final_obs with a length",
                Step2Args {
                    final_obs: null_mut(),
                    ..good
                },
            ),
            (
                "wrong out_final_obs_len",
                Step2Args {
                    final_obs_len: 57,
                    ..good
                },
            ),
            ("agent rewards requested on an arena", agent_on_arena),
            ("overlapping out_obs and out_final_obs", overlap),
        ];
        for (what, args) in cases {
            rejected(args.call(), what);
        }

        // The case above ("agent rewards requested on an arena", length 2) is
        // stopped by the generic length check. A non-null pointer with length 0
        // passes that check (an arena needs 0), so this one reaches the
        // dedicated "no per-agent rewards" branch.
        let mut zero_length_pointer = good;
        zero_length_pointer.agent_rewards = good.final_obs;
        zero_length_pointer.agent_rewards_len = 0;
        rejected(
            zero_length_pointer.call(),
            "agent rewards pointer on an arena",
        );
        assert!(
            last_error().contains("reports no per-agent rewards"),
            "{}",
            last_error()
        );

        assert_eq!(
            world(handle).world.total_steps(),
            steps_before,
            "no rejected call stepped the world"
        );
        assert_eq!(hashes32(handle), before);
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn step2_validates_the_per_agent_reward_buffer_on_an_environment_with_agents() {
        // 2 forage environments x 4 agents: the buffer must hold exactly 8 floats.
        let handle = create_ex("multi_agent_forage", None, 2, 1, 1);
        assert_eq!(world(handle).world.agents_per_env(), 4);
        let mut out = Out::new(handle);
        let actions = vec![0.0f32; 2 * world(handle).world.action_dim()];
        let good = Step2Args::new(handle, &actions, &mut out);
        assert_eq!(good.call(), 0, "positive control: {}", last_error());
        let steps_before = world(handle).world.total_steps();
        let before = hashes32(handle);

        let cases = [
            (
                "NULL out_agent_rewards with a length",
                Step2Args {
                    agent_rewards: null_mut(),
                    ..good
                },
                "out_agent_rewards is null",
            ),
            (
                "out_agent_rewards_len one short",
                Step2Args {
                    agent_rewards_len: 7,
                    ..good
                },
                "out_agent_rewards_len is 7, expected 8",
            ),
            (
                "out_agent_rewards_len one too many",
                Step2Args {
                    agent_rewards_len: 9,
                    ..good
                },
                "out_agent_rewards_len is 9, expected 8",
            ),
            (
                "out_agent_rewards pointer with length 0",
                Step2Args {
                    agent_rewards_len: 0,
                    ..good
                },
                "out_agent_rewards_len is 0, expected 8",
            ),
            (
                "out_agent_rewards overlapping out_final_obs",
                Step2Args {
                    agent_rewards: good.final_obs,
                    ..good
                },
                "overlap",
            ),
        ];
        for (what, args, needle) in cases {
            rejected(args.call(), what);
            assert!(
                last_error().contains(needle),
                "{what}: expected `{needle}`, got `{}`",
                last_error()
            );
        }
        assert_eq!(
            world(handle).world.total_steps(),
            steps_before,
            "no rejected call stepped the world"
        );
        assert_eq!(hashes32(handle), before);

        // NULL with length 0 is the documented way to skip the buffer.
        let skipped = Step2Args {
            agent_rewards: null_mut(),
            agent_rewards_len: 0,
            ..good
        };
        assert_eq!(skipped.call(), 0, "{}", last_error());
        assert_eq!(world(handle).world.total_steps(), steps_before + 2);
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn single_env_entry_points_reject_bad_arguments_without_changing_state() {
        let handle = create_ex("physics_arena_3d", None, 2, 1, 1);
        let before = hashes32(handle);
        let mut row = vec![0.0f32; 29];
        let mut length = 0usize;
        let mut bytes = vec![0u8; 16];

        rejected(
            ai_engine_vec_reset_env(null_mut(), 0, 1, row.as_mut_ptr(), 29),
            "reset_env null handle",
        );
        rejected(
            ai_engine_vec_reset_env(handle, 2, 1, row.as_mut_ptr(), 29),
            "reset_env index out of range",
        );
        rejected(
            ai_engine_vec_reset_env(handle, 0, 1, null_mut(), 29),
            "reset_env null out_obs",
        );
        rejected(
            ai_engine_vec_reset_env(handle, 0, 1, row.as_mut_ptr(), 28),
            "reset_env wrong length",
        );
        rejected(ai_engine_vec_reseed(null_mut(), 1), "reseed null handle");

        rejected(
            ai_engine_vec_snapshot_env(null(), 0, null_mut(), 0, &mut length),
            "snapshot_env null handle",
        );
        rejected(
            ai_engine_vec_snapshot_env(handle, 2, null_mut(), 0, &mut length),
            "snapshot_env index out of range",
        );
        rejected(
            ai_engine_vec_snapshot_env(handle, 0, null_mut(), 0, null_mut()),
            "snapshot_env null out_len",
        );
        rejected(
            ai_engine_vec_snapshot_env(handle, 0, null_mut(), 16, &mut length),
            "snapshot_env null buffer with capacity",
        );
        rejected(
            ai_engine_vec_snapshot_env(handle, 0, bytes.as_mut_ptr(), 16, &mut length),
            "snapshot_env capacity too small",
        );

        let good = snapshot(handle, 0);
        let restore = |handle: *mut VecHandle,
                       index: usize,
                       bytes: *const u8,
                       len: usize,
                       out: *mut f32,
                       out_len: usize| {
            ai_engine_vec_restore_env(handle, index, bytes, len, out, out_len)
        };
        rejected(
            restore(null_mut(), 0, good.as_ptr(), good.len(), null_mut(), 0),
            "restore_env null handle",
        );
        rejected(
            restore(handle, 2, good.as_ptr(), good.len(), null_mut(), 0),
            "restore_env index out of range",
        );
        rejected(
            restore(handle, 0, null(), 10, null_mut(), 0),
            "restore_env null bytes",
        );
        rejected(
            restore(handle, 0, good.as_ptr(), 0, null_mut(), 0),
            "restore_env empty snapshot",
        );
        rejected(
            restore(handle, 0, good.as_ptr(), good.len(), row.as_mut_ptr(), 28),
            "restore_env wrong out_obs_len",
        );
        rejected(
            restore(handle, 0, good.as_ptr(), good.len(), null_mut(), 29),
            "restore_env null out_obs with a length",
        );
        assert_eq!(hashes32(handle), before, "rejected calls change nothing");

        rejected(
            ai_engine_vec_spec_json(null(), null_mut(), 0, &mut length),
            "spec_json null handle",
        );
        rejected(
            ai_engine_vec_spec_json(handle, null_mut(), 0, null_mut()),
            "spec_json null out_len",
        );
        rejected(
            ai_engine_vec_spec_json(handle, bytes.as_mut_ptr(), 16, &mut length),
            "spec_json capacity too small",
        );
        assert!(length > 16, "out_len reports the required size");

        let mut hashes = vec![0u8; 64];
        rejected(
            ai_engine_vec_world_hashes32(null_mut(), hashes.as_mut_ptr(), 64),
            "world_hashes32 null handle",
        );
        rejected(
            ai_engine_vec_world_hashes32(handle, null_mut(), 64),
            "world_hashes32 null buffer",
        );
        rejected(
            ai_engine_vec_world_hashes32(handle, hashes.as_mut_ptr(), 63),
            "world_hashes32 wrong length",
        );
        rejected(
            ai_engine_vec_set_hash_policy(null_mut(), 0),
            "set_hash_policy null handle",
        );
        rejected(ai_engine_vec_set_hash_policy(handle, 2), "policy 2");
        rejected(ai_engine_vec_set_hash_policy(handle, -1), "policy -1");
        ai_engine_vec_destroy(handle);
    }

    #[test]
    fn branch_rollout_rejects_bad_arguments_without_changing_state() {
        let handle = create_ex("physics_arena_3d", None, 2, 1, 1);
        let before = hashes32(handle);
        let (branches, ticks) = (2usize, 3usize);
        let actions = vec![0.0f32; branches * ticks * 3];
        let mut reward_sum = vec![0.0f32; branches];
        let mut steps = vec![0u64; branches];
        let mut terminated = vec![0u8; branches];
        let mut truncated = vec![0u8; branches];
        let good = AiBranchOutputs {
            struct_size: std::mem::size_of::<AiBranchOutputs>(),
            reward_sum: reward_sum.as_mut_ptr(),
            reward_sum_len: branches,
            steps: steps.as_mut_ptr(),
            steps_len: branches,
            terminated: terminated.as_mut_ptr(),
            terminated_len: branches,
            truncated: truncated.as_mut_ptr(),
            truncated_len: branches,
            final_hash: null_mut(),
            final_hash_len: 0,
            final_obs: null_mut(),
            final_obs_len: 0,
        };
        let variant = |change: &dyn Fn(&mut AiBranchOutputs)| {
            let mut copy = good;
            change(&mut copy);
            copy
        };
        let run = |index: usize,
                   actions_ptr: *const f32,
                   actions_len: usize,
                   branches: usize,
                   ticks: usize,
                   gamma: f64,
                   threads: usize,
                   outputs: *const AiBranchOutputs| {
            ai_engine_branch_rollout(
                handle,
                index,
                actions_ptr,
                actions_len,
                branches,
                ticks,
                gamma,
                threads,
                outputs,
            )
        };
        let (a, n) = (actions.as_ptr(), actions.len());
        assert_eq!(run(0, a, n, 2, 3, 1.0, 1, &good), 0, "{}", last_error());
        assert_eq!(run(1, a, n, 2, 3, 1.0, 0, &good), 0, "threads 0 = default");

        rejected(
            ai_engine_branch_rollout(null_mut(), 0, a, n, 2, 3, 1.0, 1, &good),
            "null handle",
        );
        rejected(run(2, a, n, 2, 3, 1.0, 1, &good), "index out of range");
        rejected(run(0, a, n, 2, 3, 1.0, 1, null()), "null outputs");
        rejected(run(0, null(), n, 2, 3, 1.0, 1, &good), "null actions");
        rejected(run(0, a, n - 1, 2, 3, 1.0, 1, &good), "wrong actions_len");
        rejected(run(0, a, 0, 0, 3, 1.0, 1, &good), "zero branches");
        rejected(run(0, a, 0, 4_097, 3, 1.0, 1, &good), "too many branches");
        rejected(run(0, a, 0, 2, 0, 1.0, 1, &good), "zero ticks");
        rejected(run(0, a, n, 2, 3, 1.0, 257, &good), "too many threads");
        rejected(run(0, a, n, 2, 3, 2.0, 1, &good), "gamma above 1");
        rejected(run(0, a, n, 2, 3, f64::NAN, 1, &good), "NaN gamma");
        let wrong_size = variant(&|outputs| outputs.struct_size += 8);
        rejected(run(0, a, n, 2, 3, 1.0, 1, &wrong_size), "wrong struct_size");
        let null_steps = variant(&|outputs| outputs.steps = null_mut());
        rejected(run(0, a, n, 2, 3, 1.0, 1, &null_steps), "null steps");
        let short = variant(&|outputs| outputs.truncated_len = 1);
        rejected(run(0, a, n, 2, 3, 1.0, 1, &short), "wrong truncated_len");
        let stray = variant(&|outputs| outputs.final_hash_len = 64);
        rejected(run(0, a, n, 2, 3, 1.0, 1, &stray), "null hash with length");
        let overlap = variant(&|outputs| {
            outputs.terminated = outputs.truncated;
        });
        rejected(run(0, a, n, 2, 3, 1.0, 1, &overlap), "overlapping outputs");
        assert_eq!(hashes32(handle), before, "rejected rollouts change nothing");
        ai_engine_vec_destroy(handle);
    }
}
