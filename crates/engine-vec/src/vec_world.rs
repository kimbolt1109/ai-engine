//! Vectorized multi-environment world.
//!
//! `VecWorld` owns `N` independent environments, keeps every per-environment
//! buffer in one contiguous allocation, and steps them on a dedicated Rayon
//! pool. Each environment's seed is derived from
//! `(master_seed, env_index, episode_count)` with BLAKE3, so scheduling order
//! can never change a trajectory.
//!
//! By default every step also computes each environment's canonical world hash
//! ([`HashPolicy::EveryTick`]). Callers that only need hashes now and then can
//! switch to [`HashPolicy::OnDemand`]: steps skip the hash, and
//! [`VecWorld::compute_world_hashes`] derives it from the current state when
//! asked, so a stale hash is never handed out.

use std::sync::Arc;

use engine_core::{
    ActionSpec, AdvanceOutcome, CanonicalWriter, EnvError, HashPolicy, ObservationSpec, SimEnv,
    WorldHash,
};
use rayon::prelude::*;
use rayon::ThreadPool;

/// Errors raised by the vectorized layer.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum VecError {
    #[error(transparent)]
    Env(#[from] EnvError),
    #[error("invalid VecWorld configuration: {0}")]
    Config(String),
    #[error("action buffer shape mismatch: expected {expected}, got {got}")]
    ActionShape { expected: usize, got: usize },
    #[error("action[{index}] is not finite")]
    NonFiniteAction { index: usize },
    #[error(
        "environment {index} reports observation dim {actual}, but environment 0 reports {expected}"
    )]
    ObservationDim {
        index: usize,
        expected: usize,
        actual: usize,
    },
    #[error("environment {index} returned an observation of length {actual}, expected {expected}")]
    ObservationLen {
        index: usize,
        expected: usize,
        actual: usize,
    },
    #[error(
        "environment {index} reports action dim {actual}, but environment 0 reports {expected}"
    )]
    ActionDim {
        index: usize,
        expected: usize,
        actual: usize,
    },
    #[error(
        "environment {index} reports {actual} per-agent rewards, but environment 0 reports {expected}"
    )]
    AgentRewardLen {
        index: usize,
        expected: usize,
        actual: usize,
    },
}

/// Derives the deterministic child seed for one environment episode.
pub fn child_seed(master_seed: u64, env_index: usize, episode_count: u64) -> u64 {
    let mut writer = CanonicalWriter::with_capacity(24);
    writer.write_u64(master_seed);
    writer.write_u64(env_index as u64);
    writer.write_u64(episode_count);
    let digest = blake3::hash(writer.as_bytes());
    let mut seed = [0u8; 8];
    seed.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(seed)
}

/// N environments stepped in parallel with flat buffers.
pub struct VecWorld<E: SimEnv> {
    envs: Vec<E>,
    observations: Vec<f32>,
    final_observations: Vec<f32>,
    actions: Vec<f32>,
    rewards: Vec<f32>,
    /// `num_envs * agent_stride` per-agent rewards of the last step, taken before
    /// any auto-reset. Empty-width (`agents_per_env == 0`) for single-agent
    /// environments, whose buffer is then never read or exposed.
    agent_rewards: Vec<f32>,
    agents_per_env: usize,
    terminated: Vec<u8>,
    truncated: Vec<u8>,
    hashes: Vec<WorldHash>,
    hash_policy: HashPolicy,
    /// True only while every entry of `hashes` is the hash of its environment's
    /// current state. Anything that can change an environment without also
    /// refreshing its hash (an `OnDemand` step, a failed step or reset, and the
    /// `env_mut`/`envs_mut` accessors) clears it until `compute_world_hashes`
    /// runs; while false, `hashes` is never exposed.
    hashes_fresh: bool,
    obs_dim: usize,
    action_dim: usize,
    master_seed: u64,
    episode_counts: Vec<u64>,
    num_threads: usize,
    pool: Option<Arc<ThreadPool>>,
    total_steps: u64,
    steps: u64,
}

impl<E: SimEnv> VecWorld<E> {
    /// Creates `num_envs` environments with a factory, resets every one of them
    /// and preallocates all flat buffers.
    pub fn new<F>(
        num_envs: usize,
        master_seed: u64,
        num_threads: usize,
        factory: F,
    ) -> Result<Self, VecError>
    where
        F: Fn() -> Result<E, EnvError>,
    {
        if num_envs == 0 || num_envs > 4_096 {
            return Err(VecError::Config(
                "num_envs must be in [1, 4096]".to_string(),
            ));
        }
        if num_threads == 0 || num_threads > 256 {
            return Err(VecError::Config(
                "num_threads must be in [1, 256]".to_string(),
            ));
        }
        let pool = if num_threads == 1 {
            None
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .thread_name(|index| format!("engine-vec-{index}"))
                .build()
                .map_err(|error| VecError::Config(error.to_string()))?;
            Some(Arc::new(pool))
        };

        let mut envs = Vec::with_capacity(num_envs);
        for _ in 0..num_envs {
            envs.push(factory()?);
        }
        let obs_dim = envs
            .first()
            .map(|env| env.observation_spec().dim)
            .ok_or_else(|| VecError::Config("no environments were created".to_string()))?;
        let action_dim = envs
            .first()
            .map(|env| env.action_spec().dim)
            .ok_or_else(|| VecError::Config("no environments were created".to_string()))?;
        for (index, env) in envs.iter().enumerate() {
            let actual = env.observation_spec().dim;
            if actual != obs_dim {
                return Err(VecError::ObservationDim {
                    index,
                    expected: obs_dim,
                    actual,
                });
            }
            let actual = env.action_spec().dim;
            if actual != action_dim {
                return Err(VecError::ActionDim {
                    index,
                    expected: action_dim,
                    actual,
                });
            }
        }

        let mut world = Self {
            envs,
            observations: vec![0.0; num_envs * obs_dim],
            final_observations: vec![0.0; num_envs * obs_dim],
            actions: vec![0.0; num_envs * action_dim],
            rewards: vec![0.0; num_envs],
            agent_rewards: Vec::new(),
            agents_per_env: 0,
            terminated: vec![0; num_envs],
            truncated: vec![0; num_envs],
            hashes: vec![WorldHash::of_bytes(b"uninitialized"); num_envs],
            hash_policy: HashPolicy::EveryTick,
            hashes_fresh: true,
            obs_dim,
            action_dim,
            master_seed,
            episode_counts: vec![0; num_envs],
            num_threads,
            pool,
            total_steps: 0,
            steps: 0,
        };
        world.reset_all()?;
        world.size_agent_rewards()?;
        Ok(world)
    }

    /// Learns the per-agent reward width from the freshly reset environments
    /// (a multi-agent environment only knows its agent count after `reset`) and
    /// allocates the per-agent buffer once.
    fn size_agent_rewards(&mut self) -> Result<(), VecError> {
        let width = |env: &E| env.agent_rewards().map_or(0, <[f32]>::len);
        let agents = self.envs.first().map_or(0, width);
        for (index, env) in self.envs.iter().enumerate() {
            let actual = width(env);
            if actual != agents {
                return Err(VecError::AgentRewardLen {
                    index,
                    expected: agents,
                    actual,
                });
            }
        }
        self.agents_per_env = agents;
        self.agent_rewards = vec![0.0; self.envs.len() * agents.max(1)];
        Ok(())
    }

    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn master_seed(&self) -> u64 {
        self.master_seed
    }

    /// Total environment steps executed since construction.
    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }

    /// Steps executed in the most recent `step` call (one per environment).
    pub fn steps_last_call(&self) -> u64 {
        self.steps
    }

    pub fn observation_spec(&self) -> Option<&ObservationSpec> {
        self.envs.first().map(|env| env.observation_spec())
    }

    pub fn action_spec(&self) -> Option<&ActionSpec> {
        self.envs.first().map(|env| env.action_spec())
    }

    pub fn observations(&self) -> &[f32] {
        &self.observations
    }

    /// Terminal observation of every environment whose last step ended an
    /// episode. Entries for other environments are stale from an earlier end.
    pub fn final_observations(&self) -> &[f32] {
        &self.final_observations
    }

    pub fn rewards(&self) -> &[f32] {
        &self.rewards
    }

    /// Agents per environment that report an individual reward, or `0` for
    /// environments with a single scalar reward.
    pub fn agents_per_env(&self) -> usize {
        self.agents_per_env
    }

    /// Per-agent rewards of the last step as `[env0_agent0, env0_agent1, ...,
    /// env1_agent0, ...]`, read before any auto-reset, so they belong to the
    /// transition that ended the episode. Empty when `agents_per_env` is `0`.
    pub fn agent_rewards(&self) -> &[f32] {
        &self.agent_rewards[..self.envs.len() * self.agents_per_env]
    }

    pub fn terminated(&self) -> &[u8] {
        &self.terminated
    }

    pub fn truncated(&self) -> &[u8] {
        &self.truncated
    }

    /// The canonical hash of every environment's current state, or an empty
    /// slice when they are not known to be current.
    ///
    /// Under [`HashPolicy::EveryTick`] every successful step leaves it current.
    /// Under [`HashPolicy::OnDemand`] it is current only until the next step.
    /// It is also empty after a failed step or reset and after an environment
    /// was borrowed mutably through [`Self::env_mut`] or [`Self::envs_mut`];
    /// [`Self::compute_world_hashes`] fills it. It never returns a stale hash.
    pub fn world_hashes(&self) -> &[WorldHash] {
        if self.hashes_fresh {
            &self.hashes
        } else {
            &[]
        }
    }

    pub fn hash_policy(&self) -> HashPolicy {
        self.hash_policy
    }

    /// Chooses whether steps compute the world hash. Switching back to
    /// `EveryTick` first brings any stale hashes up to date.
    pub fn set_hash_policy(&mut self, policy: HashPolicy) {
        self.hash_policy = policy;
        if policy == HashPolicy::EveryTick {
            self.compute_world_hashes();
        }
    }

    /// Computes (when stale) and returns the hash of every environment's
    /// current state, byte for byte what `EveryTick` stepping would have
    /// returned. The result never depends on the thread count.
    pub fn compute_world_hashes(&mut self) -> &[WorldHash] {
        if !self.hashes_fresh {
            let pool = self.pool.clone();
            let Self { envs, hashes, .. } = self;
            let refresh = |envs: &mut [E], hashes: &mut [WorldHash]| {
                envs.par_iter_mut()
                    .zip(hashes.par_iter_mut())
                    .for_each(|(env, hash)| *hash = env.world_hash());
            };
            match pool {
                Some(pool) => pool.install(|| refresh(envs, hashes)),
                None => {
                    for (env, hash) in envs.iter().zip(hashes.iter_mut()) {
                        *hash = env.world_hash();
                    }
                }
            }
            self.hashes_fresh = true;
        }
        &self.hashes
    }

    pub fn episode_counts(&self) -> &[u64] {
        &self.episode_counts
    }

    pub fn env(&self, index: usize) -> Option<&E> {
        self.envs.get(index)
    }

    /// Mutable access to one environment. The caller may change its state, so
    /// the stored hashes are marked stale until [`Self::compute_world_hashes`].
    pub fn env_mut(&mut self, index: usize) -> Option<&mut E> {
        let env = self.envs.get_mut(index)?;
        self.hashes_fresh = false;
        Some(env)
    }

    pub fn envs(&self) -> &[E] {
        &self.envs
    }

    /// Mutable access to every environment. The caller may change any of their
    /// states, so the stored hashes are marked stale until
    /// [`Self::compute_world_hashes`].
    pub fn envs_mut(&mut self) -> &mut [E] {
        self.hashes_fresh = false;
        &mut self.envs
    }

    /// Resets every environment with a freshly derived seed.
    pub fn reset_all(&mut self) -> Result<(), VecError> {
        // A reset that fails part-way leaves earlier environments reset and
        // later ones untouched, and a failing one reset but not yet hashed.
        self.hashes_fresh = false;
        let obs_dim = self.obs_dim;
        let master_seed = self.master_seed;
        for index in 0..self.envs.len() {
            let seed = child_seed(master_seed, index, self.episode_counts[index]);
            self.episode_counts[index] = self.episode_counts[index].saturating_add(1);
            let _ = self.envs[index].reset(seed)?;
            let observation = self.envs[index].observation();
            if observation.len() != obs_dim {
                return Err(VecError::ObservationLen {
                    index,
                    expected: obs_dim,
                    actual: observation.len(),
                });
            }
            let start = index * obs_dim;
            self.observations[start..start + obs_dim].copy_from_slice(observation);
            self.clear_step_row(index);
            self.hashes[index] = self.envs[index].world_hash();
        }
        self.hashes_fresh = true;
        self.steps = 0;
        Ok(())
    }

    /// Resets one environment with a freshly derived seed.
    pub fn reset_env(&mut self, index: usize) -> Result<(), VecError> {
        if index >= self.envs.len() {
            return Err(VecError::Config(format!(
                "env index {index} is out of range"
            )));
        }
        let seed = child_seed(self.master_seed, index, self.episode_counts[index]);
        self.episode_counts[index] = self.episode_counts[index].saturating_add(1);
        self.reset_env_to(index, seed)
    }

    /// Resets one environment with an explicit seed. The derived seed sequence
    /// used by `reset_all`, `reset_env` and auto-resets is left untouched, so
    /// this call changes nothing about any later derived reset.
    pub fn reset_env_with_seed(&mut self, index: usize, seed: u64) -> Result<(), VecError> {
        self.reset_env_to(index, seed)
    }

    fn reset_env_to(&mut self, index: usize, seed: u64) -> Result<(), VecError> {
        let env = self
            .envs
            .get_mut(index)
            .ok_or_else(|| VecError::Config(format!("env index {index} is out of range")))?;
        // Only this environment's hash is refreshed on success, so the flag
        // returns to its previous value then; a failure after `reset` ran
        // leaves it cleared.
        let hashes_were_fresh = self.hashes_fresh;
        self.hashes_fresh = false;
        let _ = env.reset(seed)?;
        if env.observation().len() != self.obs_dim {
            return Err(VecError::ObservationLen {
                index,
                expected: self.obs_dim,
                actual: env.observation().len(),
            });
        }
        let start = index * self.obs_dim;
        self.observations[start..start + self.obs_dim].copy_from_slice(env.observation());
        self.hashes[index] = env.world_hash();
        self.clear_step_row(index);
        self.hashes_fresh = hashes_were_fresh;
        Ok(())
    }

    /// Replaces the master seed and restarts every environment's episode count
    /// at 0, so every later derived reset (`reset_all`, `reset_env` and the
    /// auto-resets) is a function of the new seed alone, whatever ran before.
    /// Environment states, observations, step outputs and hashes are untouched;
    /// only the seeds of future derived resets change.
    pub fn reseed(&mut self, master_seed: u64) {
        self.master_seed = master_seed;
        self.episode_counts.fill(0);
    }

    /// Replaces one environment's state with a sealed snapshot of the same kind
    /// whose observation size, action size and per-agent reward width match this
    /// world's. The snapshot is decoded and checked first and only then adopted,
    /// so a corrupt or mismatching snapshot leaves the environment unchanged. A
    /// snapshot carries its own configuration (episode length and so on), which
    /// the environment adopts. Its observation row is refreshed and its step
    /// outputs are cleared; the derived seed sequence is untouched.
    ///
    /// A snapshot of a finished episode is rejected too: an environment refuses
    /// to step once its episode has ended, and this world only auto-resets after
    /// a step, so adopting it would make every later `step` fail until the caller
    /// reset that index (each failed call still advancing the other
    /// environments). Use `reset_env` to start a new episode instead.
    pub fn restore_env(&mut self, index: usize, bytes: &[u8]) -> Result<(), VecError> {
        let obs_dim = self.obs_dim;
        let action_dim = self.action_dim;
        let agents = self.agents_per_env;
        let env = self
            .envs
            .get_mut(index)
            .ok_or_else(|| VecError::Config(format!("env index {index} is out of range")))?;
        let decoded =
            E::from_snapshot(bytes).map_err(|error| VecError::Env(EnvError::Core(error)))?;
        if decoded.observation_spec().dim != obs_dim || decoded.action_spec().dim != action_dim {
            return Err(VecError::Config(format!(
                "snapshot has observation/action sizes {}/{}, this world uses {obs_dim}/{action_dim}",
                decoded.observation_spec().dim,
                decoded.action_spec().dim
            )));
        }
        let decoded_agents = decoded.agent_rewards().map_or(0, <[f32]>::len);
        if decoded_agents != agents {
            return Err(VecError::AgentRewardLen {
                index,
                expected: agents,
                actual: decoded_agents,
            });
        }
        if decoded.is_done() {
            return Err(VecError::Config(
                "snapshot's episode has ended; use reset_env to start a new episode".to_string(),
            ));
        }
        let hashes_were_fresh = self.hashes_fresh;
        self.hashes_fresh = false;
        env.restore_from(&decoded)
            .map_err(|error| VecError::Env(EnvError::Core(error)))?;
        if env.observation().len() != obs_dim {
            return Err(VecError::ObservationLen {
                index,
                expected: obs_dim,
                actual: env.observation().len(),
            });
        }
        let start = index * obs_dim;
        self.observations[start..start + obs_dim].copy_from_slice(env.observation());
        self.hashes[index] = env.world_hash();
        self.clear_step_row(index);
        self.hashes_fresh = hashes_were_fresh;
        Ok(())
    }

    /// Zeroes the reward, flags and per-agent rewards of one environment, as a
    /// reset or restore leaves them.
    fn clear_step_row(&mut self, index: usize) {
        self.rewards[index] = 0.0;
        self.terminated[index] = 0;
        self.truncated[index] = 0;
        let agents = self.agents_per_env;
        if agents > 0 {
            self.agent_rewards[index * agents..(index + 1) * agents].fill(0.0);
        }
    }

    /// Steps every environment once. Actions are laid out as
    /// `[env0_action..., env1_action...]`.
    pub fn step(&mut self, actions: &[f32]) -> Result<(), VecError> {
        let expected = self.envs.len() * self.action_dim;
        if actions.len() != expected {
            return Err(VecError::ActionShape {
                expected,
                got: actions.len(),
            });
        }
        if let Some((index, _)) = actions
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(VecError::NonFiniteAction { index });
        }
        self.actions.copy_from_slice(actions);
        // Even a failed step may have advanced some environments past their
        // stored hash, under either policy.
        self.hashes_fresh = false;
        let pool = self.pool.clone();
        if let Some(pool) = pool {
            pool.install(|| self.step_parallel())?;
        } else {
            self.step_sequential()?;
        }
        self.hashes_fresh = self.hash_policy == HashPolicy::EveryTick;
        self.steps = self.envs.len() as u64;
        self.total_steps = self.total_steps.saturating_add(self.steps);
        Ok(())
    }

    fn step_sequential(&mut self) -> Result<(), VecError> {
        let obs_dim = self.obs_dim;
        let action_dim = self.action_dim;
        let master_seed = self.master_seed;
        let policy = self.hash_policy;
        let agents = self.agents_per_env;
        let stride = agents.max(1);
        let Self {
            envs,
            observations,
            final_observations,
            actions,
            rewards,
            agent_rewards,
            terminated,
            truncated,
            hashes,
            episode_counts,
            ..
        } = self;
        for index in 0..envs.len() {
            let obs_start = index * obs_dim;
            let act_start = index * action_dim;
            step_one(
                &mut envs[index],
                &actions[act_start..act_start + action_dim],
                &mut observations[obs_start..obs_start + obs_dim],
                &mut final_observations[obs_start..obs_start + obs_dim],
                &mut rewards[index],
                &mut agent_rewards[index * stride..(index + 1) * stride],
                agents,
                &mut terminated[index],
                &mut truncated[index],
                &mut hashes[index],
                &mut episode_counts[index],
                master_seed,
                index,
                policy,
            )?;
        }
        Ok(())
    }

    fn step_parallel(&mut self) -> Result<(), VecError> {
        let obs_dim = self.obs_dim;
        let action_dim = self.action_dim;
        let master_seed = self.master_seed;
        let policy = self.hash_policy;
        let agents = self.agents_per_env;
        let stride = agents.max(1);
        let Self {
            envs,
            observations,
            final_observations,
            actions,
            rewards,
            agent_rewards,
            terminated,
            truncated,
            hashes,
            episode_counts,
            ..
        } = self;
        envs.par_iter_mut()
            .zip(observations.par_chunks_mut(obs_dim))
            .zip(final_observations.par_chunks_mut(obs_dim))
            .zip(rewards.par_iter_mut())
            .zip(agent_rewards.par_chunks_mut(stride))
            .zip(terminated.par_iter_mut())
            .zip(truncated.par_iter_mut())
            .zip(hashes.par_iter_mut())
            .zip(episode_counts.par_iter_mut())
            .zip(actions.par_chunks(action_dim))
            .enumerate()
            .try_for_each(
                |(
                    index,
                    (
                        (
                            (
                                ((((((env, obs), final_obs), reward), agent_reward), term), trunc),
                                hash,
                            ),
                            episodes,
                        ),
                        action,
                    ),
                )| {
                    step_one(
                        env,
                        action,
                        obs,
                        final_obs,
                        reward,
                        agent_reward,
                        agents,
                        term,
                        trunc,
                        hash,
                        episodes,
                        master_seed,
                        index,
                        policy,
                    )
                },
            )
    }
}

#[allow(clippy::too_many_arguments)] // one flat-buffer slot per environment
fn step_one<E: SimEnv>(
    env: &mut E,
    action: &[f32],
    observation: &mut [f32],
    final_observation: &mut [f32],
    reward: &mut f32,
    agent_rewards: &mut [f32],
    agents: usize,
    terminated: &mut u8,
    truncated: &mut u8,
    hash: &mut WorldHash,
    episode_count: &mut u64,
    master_seed: u64,
    index: usize,
    policy: HashPolicy,
) -> Result<(), VecError> {
    let (outcome, stepped_hash) = match policy {
        HashPolicy::EveryTick => {
            let outcome = env.step(action)?;
            let stepped_hash = outcome.world_hash;
            (AdvanceOutcome::from(outcome), Some(stepped_hash))
        }
        HashPolicy::OnDemand => (env.advance(action)?, None),
    };
    copy_observation(env.observation(), observation, index)?;
    *reward = outcome.reward;
    if agents > 0 {
        // Read before the auto-reset below clears the environment's own copy.
        let per_agent = env.agent_rewards().unwrap_or(&[]);
        if per_agent.len() != agents {
            return Err(VecError::AgentRewardLen {
                index,
                expected: agents,
                actual: per_agent.len(),
            });
        }
        agent_rewards[..agents].copy_from_slice(per_agent);
    }
    *terminated = u8::from(outcome.terminated);
    *truncated = u8::from(outcome.truncated);
    if let Some(stepped_hash) = stepped_hash {
        *hash = stepped_hash;
    }
    if outcome.terminated || outcome.truncated {
        copy_observation(env.observation(), final_observation, index)?;
        let seed = child_seed(master_seed, index, *episode_count);
        *episode_count = episode_count.saturating_add(1);
        let reset_outcome = env.reset(seed)?;
        copy_observation(env.observation(), observation, index)?;
        if policy == HashPolicy::EveryTick {
            *hash = reset_outcome.world_hash;
        }
    }
    Ok(())
}

fn copy_observation(source: &[f32], target: &mut [f32], index: usize) -> Result<(), VecError> {
    if source.len() != target.len() {
        return Err(VecError::ObservationLen {
            index,
            expected: target.len(),
            actual: source.len(),
        });
    }
    target.copy_from_slice(source);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{
        ActionSpec, CoreError, ObservationSpec, SimEvent, Snapshotable, StepOutcome, WorldHash,
    };

    #[test]
    fn child_seed_is_stable_and_distinct() {
        let a = child_seed(7, 0, 0);
        let b = child_seed(7, 0, 0);
        let c = child_seed(7, 1, 0);
        let d = child_seed(7, 0, 1);
        let e = child_seed(8, 0, 0);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
        assert_ne!(a, e);
    }

    struct CountingEnv {
        tick: u64,
        seed: u64,
        obs_spec: ObservationSpec,
        action_spec: ActionSpec,
        obs: Vec<f32>,
        events: Vec<SimEvent>,
        observation_len: Option<usize>,
    }

    impl CountingEnv {
        fn new() -> Self {
            let obs_spec = ObservationSpec::new(&[("tick", 1)]);
            Self {
                tick: 0,
                seed: 0,
                obs_spec: obs_spec.clone(),
                action_spec: ActionSpec::symmetric(1, 1.0),
                obs: vec![0.0],
                events: Vec::new(),
                observation_len: None,
            }
        }
    }

    impl Snapshotable for CountingEnv {
        fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
            Ok(self.tick.to_le_bytes().to_vec())
        }
        fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
            let mut raw = [0u8; 8];
            if bytes.len() != 8 {
                return Err(CoreError::InvalidData("bad counting snapshot".to_string()));
            }
            raw.copy_from_slice(bytes);
            self.tick = u64::from_le_bytes(raw);
            Ok(())
        }
        fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
            let mut env = Self::new();
            env.restore(bytes)?;
            Ok(env)
        }
    }

    impl SimEnv for CountingEnv {
        fn kind(&self) -> &'static str {
            "counting"
        }
        fn observation_spec(&self) -> &ObservationSpec {
            &self.obs_spec
        }
        fn action_spec(&self) -> &ActionSpec {
            &self.action_spec
        }
        fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
            self.seed = seed;
            self.tick = 0;
            self.obs[0] = 0.0;
            self.events.clear();
            Ok(StepOutcome {
                tick: 0,
                reward: 0.0,
                terminated: false,
                truncated: false,
                world_hash: WorldHash::of_bytes(&seed.to_le_bytes()),
            })
        }
        fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
            self.action_spec.sanitize_into(action, &mut [0.0])?;
            self.tick += 1;
            self.obs[0] = self.tick as f32;
            let terminated = self.tick >= 3;
            Ok(StepOutcome {
                tick: self.tick,
                reward: 1.0,
                terminated,
                truncated: false,
                world_hash: WorldHash::of_bytes(&self.tick.to_le_bytes()),
            })
        }
        fn observation(&self) -> &[f32] {
            match self.observation_len {
                Some(len) => &self.obs[..len.min(self.obs.len())],
                None => &self.obs,
            }
        }
        fn events(&self) -> &[SimEvent] {
            &self.events
        }
        fn tick(&self) -> u64 {
            self.tick
        }
        fn world_hash(&self) -> WorldHash {
            WorldHash::of_bytes(&self.tick.to_le_bytes())
        }
    }

    #[test]
    fn auto_reset_preserves_the_final_observation() {
        let mut world = VecWorld::new(1, 5, 1, || Ok(CountingEnv::new())).unwrap();
        assert_eq!(world.episode_counts()[0], 1);
        world.step(&[0.0]).unwrap();
        world.step(&[0.0]).unwrap();
        assert_eq!(world.observations()[0], 2.0);
        assert_eq!(world.terminated()[0], 0);
        world.step(&[0.0]).unwrap();
        assert_eq!(world.terminated()[0], 1);
        assert_eq!(world.final_observations()[0], 3.0);
        assert_eq!(world.observations()[0], 0.0);
        assert_eq!(world.episode_counts()[0], 2);
        world.step(&[0.0]).unwrap();
        assert_eq!(world.observations()[0], 1.0);
        assert_eq!(world.episode_counts()[0], 2);
    }

    #[test]
    fn action_shape_and_finiteness_are_validated() {
        let mut world = VecWorld::new(2, 1, 1, || Ok(CountingEnv::new())).unwrap();
        assert!(matches!(
            world.step(&[0.0]),
            Err(VecError::ActionShape { .. })
        ));
        assert!(matches!(
            world.step(&[0.0, f32::NAN]),
            Err(VecError::NonFiniteAction { index: 1 })
        ));
    }

    #[test]
    fn snapshot_of_test_env_roundtrips_through_buffers() {
        let mut world = VecWorld::new(3, 11, 2, || Ok(CountingEnv::new())).unwrap();
        world.step(&[0.0, 0.0, 0.0]).unwrap();
        let bytes = world.env_mut(1).unwrap().snapshot().unwrap();
        let restored = CountingEnv::from_snapshot(&bytes).unwrap();
        assert_eq!(restored.tick(), 1);
        assert_eq!(bytes, 1u64.to_le_bytes().to_vec());
    }

    #[test]
    fn observation_length_mismatch_is_an_error_not_a_panic() {
        let mut world = VecWorld::new(1, 5, 1, || Ok(CountingEnv::new())).unwrap();
        world.env_mut(0).unwrap().observation_len = Some(0);
        assert!(matches!(
            world.step(&[0.0]),
            Err(VecError::ObservationLen {
                index: 0,
                expected: 1,
                actual: 0
            })
        ));
        assert!(matches!(
            world.reset_all(),
            Err(VecError::ObservationLen {
                index: 0,
                expected: 1,
                actual: 0
            })
        ));
    }

    #[test]
    fn provided_in_memory_methods_default_to_the_envelope_path() {
        let mut env = CountingEnv::new();
        env.reset(3).unwrap();
        env.step(&[0.0]).unwrap();
        env.step(&[0.0]).unwrap();
        let fork = env.fork_in_memory().unwrap();
        assert_eq!(fork.tick(), 2);
        let mut target = CountingEnv::new();
        target.restore_from(&env).unwrap();
        assert_eq!(target.tick(), 2);
        // The provided `advance` is `step` without the hash field.
        let advanced = env.advance(&[0.0]).unwrap();
        assert_eq!(advanced.tick, 3);
        assert!(advanced.terminated);
        assert_eq!(advanced.reward, 1.0);
    }

    #[test]
    fn hash_policy_switches_never_expose_stale_hashes() {
        let mut world = VecWorld::new(2, 5, 1, || Ok(CountingEnv::new())).unwrap();
        assert_eq!(world.hash_policy(), HashPolicy::EveryTick);
        let initial = world.world_hashes().to_vec();
        assert_eq!(initial.len(), 2);

        world.set_hash_policy(HashPolicy::OnDemand);
        assert_eq!(
            world.world_hashes(),
            initial.as_slice(),
            "nothing stepped yet"
        );
        world.step(&[0.0, 0.0]).unwrap();
        assert!(world.world_hashes().is_empty());
        let expected = WorldHash::of_bytes(&1u64.to_le_bytes());
        assert_eq!(world.compute_world_hashes(), [expected, expected]);
        assert_eq!(world.world_hashes(), [expected, expected]);

        world.step(&[0.0, 0.0]).unwrap();
        assert!(world.world_hashes().is_empty());
        world.set_hash_policy(HashPolicy::EveryTick);
        let second = WorldHash::of_bytes(&2u64.to_le_bytes());
        assert_eq!(world.world_hashes(), [second, second]);

        // A failed OnDemand step must not leave claimed-fresh hashes behind.
        world.set_hash_policy(HashPolicy::OnDemand);
        assert!(world.step(&[0.0]).is_err());
        world.env_mut(0).unwrap().observation_len = Some(0);
        assert!(world.step(&[0.0, 0.0]).is_err());
        assert!(world.world_hashes().is_empty());
        world.env_mut(0).unwrap().observation_len = None;
        assert_eq!(world.compute_world_hashes().len(), 2);
    }

    fn assert_hashes_match_the_environments(world: &mut VecWorld<CountingEnv>, context: &str) {
        let truth: Vec<WorldHash> = world.envs().iter().map(|env| env.world_hash()).collect();
        assert_eq!(world.compute_world_hashes(), truth.as_slice(), "{context}");
        assert_eq!(world.world_hashes(), truth.as_slice(), "{context}");
    }

    #[test]
    fn mutable_environment_access_never_leaves_stale_hashes() {
        for policy in [HashPolicy::EveryTick, HashPolicy::OnDemand] {
            let mut world = VecWorld::new(3, 5, 1, || Ok(CountingEnv::new())).unwrap();
            world.set_hash_policy(policy);
            world.step(&[0.0; 3]).unwrap();
            assert_hashes_match_the_environments(&mut world, "after a step");

            // One environment advanced through `env_mut`.
            world.env_mut(1).unwrap().step(&[0.0]).unwrap();
            assert!(
                world.world_hashes().is_empty(),
                "{policy:?}: env_mut must invalidate the hashes"
            );
            assert_hashes_match_the_environments(&mut world, "after env_mut");
            assert_eq!(
                world.env(1).unwrap().tick(),
                2,
                "the hash must reflect the mutated environment"
            );

            // Every environment rewound through `envs_mut`.
            for env in world.envs_mut() {
                env.reset(9).unwrap();
            }
            assert!(
                world.world_hashes().is_empty(),
                "{policy:?}: envs_mut must invalidate the hashes"
            );
            assert_hashes_match_the_environments(&mut world, "after envs_mut");
            assert!(world.envs().iter().all(|env| env.tick() == 0));

            // An out-of-range index borrows nothing and keeps the hashes.
            assert!(world.env_mut(3).is_none());
            assert_eq!(world.world_hashes().len(), 3);

            // A step makes an EveryTick world current again by itself; an
            // OnDemand world stays empty until asked.
            world.step(&[0.0; 3]).unwrap();
            match policy {
                HashPolicy::EveryTick => assert_hashes_match_the_environments(&mut world, "step"),
                HashPolicy::OnDemand => {
                    assert!(world.world_hashes().is_empty());
                    assert_hashes_match_the_environments(&mut world, "OnDemand step");
                }
            }
        }
    }

    #[test]
    fn failed_steps_and_resets_never_leave_stale_hashes() {
        let mut world = VecWorld::new(2, 5, 1, || Ok(CountingEnv::new())).unwrap();
        world.step(&[0.0, 0.0]).unwrap();
        world.env_mut(0).unwrap().observation_len = Some(0);
        assert_hashes_match_the_environments(&mut world, "before the failure");

        // Environment 0 advances, then its observation is rejected, so the
        // default EveryTick policy never stored its new hash.
        assert!(world.step(&[0.0, 0.0]).is_err());
        assert!(world.world_hashes().is_empty(), "failed EveryTick step");
        assert_eq!(world.env(0).unwrap().tick(), 2);
        assert_hashes_match_the_environments(&mut world, "after the failed step");

        // `reset` runs on environment 0 before its observation is rejected.
        assert!(world.reset_all().is_err());
        assert!(world.world_hashes().is_empty(), "failed reset_all");
        assert_eq!(world.env(0).unwrap().tick(), 0);
        assert_hashes_match_the_environments(&mut world, "after the failed reset_all");

        world.env_mut(0).unwrap().tick = 2;
        assert_hashes_match_the_environments(&mut world, "before the failed reset_env");
        assert!(world.reset_env(0).is_err());
        assert!(world.world_hashes().is_empty(), "failed reset_env");
        assert_hashes_match_the_environments(&mut world, "after the failed reset_env");

        // A successful single reset keeps current hashes current and leaves
        // stale ones stale.
        world.env_mut(0).unwrap().observation_len = None;
        assert_hashes_match_the_environments(&mut world, "before reset_env");
        world.step(&[0.0, 0.0]).unwrap();
        world.reset_env(1).unwrap();
        assert_hashes_match_the_environments(&mut world, "after reset_env");
        world.set_hash_policy(HashPolicy::OnDemand);
        world.step(&[0.0, 0.0]).unwrap();
        world.reset_env(1).unwrap();
        assert!(world.world_hashes().is_empty(), "reset_env on stale hashes");
        assert_hashes_match_the_environments(&mut world, "after reset_env on stale hashes");
    }

    #[test]
    fn explicit_seed_reset_leaves_the_derived_sequence_alone() {
        let mut world = VecWorld::new(2, 5, 1, || Ok(CountingEnv::new())).unwrap();
        let counts = world.episode_counts().to_vec();
        world.step(&[0.0, 0.0]).unwrap();
        world.reset_env_with_seed(1, 777).unwrap();
        assert_eq!(world.env(1).unwrap().seed, 777);
        assert_eq!(world.env(1).unwrap().tick(), 0);
        assert_eq!(world.episode_counts(), counts.as_slice());
        assert_eq!(world.observations(), [1.0, 0.0]);
        assert_eq!(world.rewards(), [1.0, 0.0], "only the reset row is cleared");
        assert!(world.reset_env_with_seed(2, 1).is_err());

        // The next derived reset still uses (master, index, episode_count).
        world.reset_env(1).unwrap();
        assert_eq!(world.env(1).unwrap().seed, child_seed(5, 1, counts[1]));
        assert_eq!(world.episode_counts()[1], counts[1] + 1);
    }

    #[test]
    fn reseed_restarts_the_derived_sequence_without_touching_state() {
        let mut world = VecWorld::new(2, 5, 1, || Ok(CountingEnv::new())).unwrap();
        for _ in 0..4 {
            world.step(&[0.0, 0.0]).unwrap();
        }
        assert_eq!(world.episode_counts(), [2, 2], "one auto-reset each");
        let hashes = world.world_hashes().to_vec();
        let observations = world.observations().to_vec();
        let ticks = [world.env(0).unwrap().tick(), world.env(1).unwrap().tick()];

        world.reseed(9);
        assert_eq!(world.master_seed(), 9);
        assert_eq!(world.episode_counts(), [0, 0]);
        assert_eq!(world.world_hashes(), hashes.as_slice());
        assert_eq!(world.observations(), observations.as_slice());
        assert_eq!(
            [world.env(0).unwrap().tick(), world.env(1).unwrap().tick()],
            ticks
        );

        // Derived resets now come from the new master seed, counting from 0.
        world.reset_all().unwrap();
        assert_eq!(world.env(0).unwrap().seed, child_seed(9, 0, 0));
        assert_eq!(world.env(1).unwrap().seed, child_seed(9, 1, 0));
        assert_eq!(world.episode_counts(), [1, 1]);
        for _ in 0..3 {
            world.step(&[0.0, 0.0]).unwrap();
        }
        assert_eq!(
            world.env(0).unwrap().seed,
            child_seed(9, 0, 1),
            "the auto-reset used (new master, env, count 1)"
        );
        assert_eq!(world.episode_counts(), [2, 2]);
    }

    #[test]
    fn restore_env_adopts_a_snapshot_atomically_and_refreshes_its_row() {
        let mut world = VecWorld::new(2, 5, 1, || Ok(CountingEnv::new())).unwrap();
        world.step(&[0.0, 0.0]).unwrap();
        world.step(&[0.0, 0.0]).unwrap();
        let bytes = world.env(0).unwrap().snapshot().unwrap();
        let at_two = WorldHash::of_bytes(&2u64.to_le_bytes());
        world.reset_env(0).unwrap();
        assert_eq!(world.env(0).unwrap().tick(), 0);

        world.restore_env(0, &bytes).unwrap();
        assert_eq!(world.env(0).unwrap().tick(), 2);
        assert_eq!(world.rewards()[0], 0.0);
        assert_eq!(world.terminated()[0], 0);
        assert_eq!(world.truncated()[0], 0);
        assert_eq!(world.world_hashes()[0], at_two);
        assert_eq!(
            world.env(1).unwrap().tick(),
            2,
            "the other env is untouched"
        );

        // A snapshot that does not decode leaves the environment as it was.
        assert!(matches!(
            world.restore_env(0, &[1, 2, 3]),
            Err(VecError::Env(_))
        ));
        assert_eq!(world.env(0).unwrap().tick(), 2);
        assert_eq!(world.world_hashes()[0], at_two);
        assert!(matches!(
            world.restore_env(2, &bytes),
            Err(VecError::Config(_))
        ));
    }
}
