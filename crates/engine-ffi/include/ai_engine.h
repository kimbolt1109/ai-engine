/* ai_engine.h - C ABI for the headless deterministic engine.
 *
 * All functions validate their arguments. Integer-returning functions return
 * 0 on success and a negative code on failure (-1 invalid argument, -2 engine
 * failure, -3 panic). Call ai_engine_last_error() for the message; the returned
 * pointer is owned by the calling thread and stays valid until the next call.
 */
#ifndef AI_ENGINE_H
#define AI_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VecHandle VecHandle;

/* env_type: "physics_arena_3d" or "multi_agent_forage". NULL on failure. */
VecHandle *ai_engine_vec_create(const char *env_type, size_t num_envs,
                                uint64_t master_seed);

/* Per-environment observation and action lengths. 0 for a NULL handle. */
size_t ai_engine_vec_obs_dim(const VecHandle *handle);
size_t ai_engine_vec_action_dim(const VecHandle *handle);

/* out_obs must hold num_envs * obs_dim floats. */
int32_t ai_engine_vec_reset_all(VecHandle *handle, float *out_obs,
                                size_t out_obs_len);

/* actions holds num_envs * action_dim floats. out_obs holds
 * num_envs * obs_dim floats; out_rewards and out_dones hold num_envs entries.
 * out_dones[i] is 1 when the episode terminated or truncated. */
int32_t ai_engine_vec_step(VecHandle *handle, const float *actions,
                           size_t actions_len, float *out_obs,
                           float *out_rewards, uint8_t *out_dones);

/* Writes the first 8 bytes of each BLAKE3 world hash as a little-endian u64. */
int32_t ai_engine_vec_world_hashes(VecHandle *handle, uint64_t *out_hashes,
                                   size_t num_envs);

/* Frees a handle. NULL is ignored. */
void ai_engine_vec_destroy(VecHandle *handle);

/* Last error for this thread; never free the pointer. */
const char *ai_engine_last_error(void);

/* Native library version string. */
const char *ai_engine_version(void);

/* ------------------------------------------------------------------------
 * ABI v2: additive. Every v1 symbol above keeps its signature and behaviour.
 *
 * Conventions of the v2 functions:
 *  - Every buffer travels with its length, counted in ELEMENTS (floats, bytes,
 *    u64s), not bytes of the element type. A wrong length or a NULL pointer where
 *    a buffer is required is rejected with -1 before anything is touched.
 *  - An "optional" buffer is skipped by passing NULL with length 0.
 *  - Buffers handed to one call must not overlap.
 *  - Variable-size outputs use a size query: the call always writes the needed
 *    size to *out_len; pass NULL with capacity 0 to learn it first. A buffer
 *    that is too small returns -1 (and *out_len still holds the needed size).
 *  - A VecHandle is not thread-safe: use one thread at a time.
 * ---------------------------------------------------------------------- */

/* Like ai_engine_vec_create, plus a JSON `config` object (the one the protocol's
 * env/create takes; unknown keys and out-of-range values are rejected) and an
 * explicit thread count. config_json may be NULL, "" or "null" for the defaults.
 * num_threads: 0 = every logical CPU (at most 256), else 1..=256; 1 steps inline
 * with no thread pool, the cheapest choice for a handful of environments. */
VecHandle *ai_engine_vec_create_ex(const char *env_type, const char *config_json,
                                   size_t num_envs, uint64_t master_seed,
                                   size_t num_threads);

/* Steps every environment once and reports terminated and truncated separately.
 * Ended environments are auto-reset inside the call, so out_obs holds the next
 * episode's first observation.
 *  actions            num_envs * action_dim floats
 *  out_obs            num_envs * obs_dim floats
 *  out_rewards        num_envs floats
 *  out_terminated     num_envs bytes, 1 when the episode reached its goal
 *  out_truncated      num_envs bytes, 1 when it hit its tick limit
 *  out_final_obs      optional, num_envs * obs_dim floats: for an environment
 *                     that ended this step, the observation the episode ended on
 *                     (before the reset); for the others, their out_obs row.
 *  out_agent_rewards  optional, num_envs * agents_per_env floats (see
 *                     ai_engine_vec_spec_json), read before any auto-reset. An
 *                     error for environment types that report none. */
int32_t ai_engine_vec_step2(VecHandle *handle, const float *actions,
                            size_t actions_len, float *out_obs,
                            size_t out_obs_len, float *out_rewards,
                            size_t out_rewards_len, uint8_t *out_terminated,
                            size_t out_terminated_len, uint8_t *out_truncated,
                            size_t out_truncated_len, float *out_final_obs,
                            size_t out_final_obs_len, float *out_agent_rewards,
                            size_t out_agent_rewards_len);

/* UTF-8 JSON (no NUL) describing the world: abi_version, env_type, num_envs,
 * num_threads, num_agents, agent_rewards_per_env, obs_dim, action_dim,
 * agent_obs_dim, agent_action_dim, max_episode_ticks, observation {dim,
 * fields[{name,offset,len}], low:null, high:null (unbounded)} and action {dim,
 * low, high, names}. Size-query convention. */
int32_t ai_engine_vec_spec_json(const VecHandle *handle, uint8_t *out_json,
                                size_t out_capacity, size_t *out_len);

/* Resets environment `index` with an explicit seed and writes its first
 * observation (obs_dim floats). The derived seeds of reset_all and the
 * auto-resets are not affected. */
int32_t ai_engine_vec_reset_env(VecHandle *handle, size_t index, uint64_t seed,
                                float *out_obs, size_t out_obs_len);

/* Sets the master seed and restarts every environment's episode count at 0, so
 * the seeds of every later derived reset (reset_all and the auto-resets inside
 * step/step2) depend on master_seed alone. For a reproducible seeded run: reseed,
 * reset each environment with ai_engine_vec_reset_env, then feed the same
 * actions. States, observations, step outputs and hashes are unchanged. */
int32_t ai_engine_vec_reseed(VecHandle *handle, uint64_t master_seed);

/* Sealed, checksummed, self-contained snapshot of environment `index`
 * (the envelope of the protocol's snapshot/create). Size-query convention. */
int32_t ai_engine_vec_snapshot_env(const VecHandle *handle, size_t index,
                                   uint8_t *out_bytes, size_t out_capacity,
                                   size_t *out_len);

/* Replaces environment `index` with a snapshot of the same environment kind and
 * the same observation/action sizes (from any handle; the snapshot brings its own
 * configuration). Atomic: a corrupt or mismatching snapshot is rejected and the
 * environment is unchanged. A snapshot of a finished episode (only a standalone
 * environment can produce one; the environments of a handle auto-reset) is also
 * rejected, since the environment would refuse every later step until it is
 * reset: use ai_engine_vec_reset_env to start a new episode. out_obs is optional
 * (obs_dim floats). */
int32_t ai_engine_vec_restore_env(VecHandle *handle, size_t index,
                                  const uint8_t *bytes, size_t len,
                                  float *out_obs, size_t out_obs_len);

/* Every environment's canonical 32-byte BLAKE3 world hash, in order
 * (out_len = num_envs * 32 bytes). Computed on demand when the policy is 1. */
int32_t ai_engine_vec_world_hashes32(VecHandle *handle, uint8_t *out_hashes,
                                     size_t out_len);

/* 0 = hash every tick (default), 1 = on demand: steps skip the hash and
 * world_hashes* computes it from the current state when asked. Same hashes. */
int32_t ai_engine_vec_set_hash_policy(VecHandle *handle, int32_t policy);

/* Output arrays of ai_engine_branch_rollout; lengths count elements. Set
 * struct_size to sizeof(AiBranchOutputs); optional arrays are NULL with length 0.
 *  reward_sum   num_branches floats     steps       num_branches u64s
 *  terminated   num_branches bytes      truncated   num_branches bytes
 *  final_hash   optional, num_branches * 32 bytes
 *  final_obs    optional, num_branches * obs_dim floats (before any reset) */
typedef struct AiBranchOutputs {
  size_t struct_size;
  float *reward_sum;
  size_t reward_sum_len;
  uint64_t *steps;
  size_t steps_len;
  uint8_t *terminated;
  size_t terminated_len;
  uint8_t *truncated;
  size_t truncated_len;
  uint8_t *final_hash;
  size_t final_hash_len;
  float *final_obs;
  size_t final_obs_len;
} AiBranchOutputs;

/* num_branches independent what-if rollouts of `ticks` ticks each from the
 * current state of environment env_index, without changing the world. actions
 * holds num_branches * ticks * action_dim floats laid out [branch][tick][action].
 * A branch ends early when its episode terminates or is truncated (no
 * auto-reset). num_threads 0 = the handle's thread count; results do not depend
 * on it. gamma must be in [0, 1] (pass 1.0). At most 4096 branches. */
int32_t ai_engine_branch_rollout(VecHandle *handle, size_t env_index,
                                 const float *actions, size_t actions_len,
                                 size_t num_branches, size_t ticks, double gamma,
                                 size_t num_threads,
                                 const AiBranchOutputs *outputs);

#ifdef __cplusplus
}
#endif

#endif /* AI_ENGINE_H */
