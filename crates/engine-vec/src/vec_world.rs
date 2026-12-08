//! Vectorized multi-environment world.
//!
//! `VecWorld` owns `N` independent environments, keeps every per-environment
//! buffer in one contiguous allocation, and steps them on a dedicated Rayon
//! pool. Each environment's seed is derived from
//! `(master_seed, env_index, episode_count)` with BLAKE3, so scheduling order
//! can never change a trajectory.

use std::sync::Arc;

use engine_core::{ActionSpec, CanonicalWriter, EnvError, ObservationSpec, SimEnv, WorldHash};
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
    terminated: Vec<u8>,
    truncated: Vec<u8>,
    hashes: Vec<WorldHash>,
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
            terminated: vec![0; num_envs],
            truncated: vec![0; num_envs],
            hashes: vec![WorldHash::of_bytes(b"uninitialized"); num_envs],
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
        Ok(world)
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

    pub fn terminated(&self) -> &[u8] {
        &self.terminated
    }

    pub fn truncated(&self) -> &[u8] {
        &self.truncated
    }

    pub fn world_hashes(&self) -> &[WorldHash] {
        &self.hashes
    }

    pub fn episode_counts(&self) -> &[u64] {
        &self.episode_counts
    }

    pub fn env(&self, index: usize) -> Option<&E> {
        self.envs.get(index)
    }

    pub fn env_mut(&mut self, index: usize) -> Option<&mut E> {
        self.envs.get_mut(index)
    }

    pub fn envs(&self) -> &[E] {
        &self.envs
    }

    pub fn envs_mut(&mut self) -> &mut [E] {
        &mut self.envs
    }

    /// Resets every environment with a freshly derived seed.
    pub fn reset_all(&mut self) -> Result<(), VecError> {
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
            self.rewards[index] = 0.0;
            self.terminated[index] = 0;
            self.truncated[index] = 0;
            self.hashes[index] = self.envs[index].world_hash();
        }
        self.steps = 0;
        Ok(())
    }

    /// Resets one environment with a freshly derived seed.
    pub fn reset_env(&mut self, index: usize) -> Result<(), VecError> {
        let env = self
            .envs
            .get_mut(index)
            .ok_or_else(|| VecError::Config(format!("env index {index} is out of range")))?;
        let seed = child_seed(self.master_seed, index, self.episode_counts[index]);
        self.episode_counts[index] = self.episode_counts[index].saturating_add(1);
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
        self.rewards[index] = 0.0;
        self.terminated[index] = 0;
        self.truncated[index] = 0;
        self.hashes[index] = env.world_hash();
        Ok(())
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
        let pool = self.pool.clone();
        if let Some(pool) = pool {
            pool.install(|| self.step_parallel())?;
        } else {
            self.step_sequential()?;
        }
        self.steps = self.envs.len() as u64;
        self.total_steps = self.total_steps.saturating_add(self.steps);
        Ok(())
    }

    fn step_sequential(&mut self) -> Result<(), VecError> {
        let obs_dim = self.obs_dim;
        let action_dim = self.action_dim;
        let master_seed = self.master_seed;
        let Self {
            envs,
            observations,
            final_observations,
            actions,
            rewards,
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
                &mut terminated[index],
                &mut truncated[index],
                &mut hashes[index],
                &mut episode_counts[index],
                master_seed,
                index,
            )?;
        }
        Ok(())
    }

    fn step_parallel(&mut self) -> Result<(), VecError> {
        let obs_dim = self.obs_dim;
        let action_dim = self.action_dim;
        let master_seed = self.master_seed;
        let Self {
            envs,
            observations,
            final_observations,
            actions,
            rewards,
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
                        (((((((env, obs), final_obs), reward), term), trunc), hash), episodes),
                        action,
                    ),
                )| {
                    step_one(
                        env,
                        action,
                        obs,
                        final_obs,
                        reward,
                        term,
                        trunc,
                        hash,
                        episodes,
                        master_seed,
                        index,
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
    terminated: &mut u8,
    truncated: &mut u8,
    hash: &mut WorldHash,
    episode_count: &mut u64,
    master_seed: u64,
    index: usize,
) -> Result<(), VecError> {
    let outcome = env.step(action)?;
    copy_observation(env.observation(), observation, index)?;
    *reward = outcome.reward;
    *terminated = u8::from(outcome.terminated);
    *truncated = u8::from(outcome.truncated);
    *hash = outcome.world_hash;
    if outcome.terminated || outcome.truncated {
        copy_observation(env.observation(), final_observation, index)?;
        let seed = child_seed(master_seed, index, *episode_count);
        *episode_count = episode_count.saturating_add(1);
        let reset_outcome = env.reset(seed)?;
        copy_observation(env.observation(), observation, index)?;
        *hash = reset_outcome.world_hash;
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
        fn snapshot(&mut self) -> Result<Vec<u8>, CoreError> {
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
}
