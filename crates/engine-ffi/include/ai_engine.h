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

#ifdef __cplusplus
}
#endif

#endif /* AI_ENGINE_H */
