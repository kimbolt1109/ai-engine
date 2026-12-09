#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Invariant D8: stepping N environments on one thread and on many threads
//! must produce byte-identical observations, rewards, flags and hashes. The
//! on-demand hash policy must produce the same hashes as hashing every tick.

use engine_core::{EnvError, HashPolicy, SimEnv, Snapshotable, WorldHash};
use engine_envs::{
    world_hash_computations, AnyEnv, ArenaConfig, EnvKind, ForageConfig, MultiAgentForage,
    PhysicsArena,
};
use engine_vec::{VecError, VecWorld};

fn arena() -> Result<AnyEnv, EnvError> {
    AnyEnv::new(EnvKind::PhysicsArena3d)
}

fn forage() -> Result<AnyEnv, EnvError> {
    AnyEnv::new(EnvKind::MultiAgentForage)
}

// Both runs being compared receive the same bits, so std math is acceptable in this test.
#[allow(clippy::disallowed_methods)]
fn scripted_actions(envs: usize, action_dim: usize, tick: u64) -> Vec<f32> {
    let mut actions = vec![0.0f32; envs * action_dim];
    for env in 0..envs {
        for slot in 0..action_dim {
            let phase = tick as f32 * 0.03 + env as f32 * 0.7 + slot as f32 * 0.11;
            actions[env * action_dim + slot] = 0.6 * phase.sin();
        }
    }
    actions
}

#[test]
fn one_thread_matches_multi_thread() {
    for (label, factory) in [
        ("arena", arena as fn() -> Result<AnyEnv, EnvError>),
        ("forage", forage as fn() -> Result<AnyEnv, EnvError>),
    ] {
        let envs = 6;
        let mut single = VecWorld::new(envs, 20_261_206, 1, factory).unwrap();
        let mut multi = VecWorld::new(envs, 20_261_206, 4, factory).unwrap();
        assert_eq!(single.obs_dim(), multi.obs_dim(), "{label}");
        assert_eq!(single.action_dim(), multi.action_dim(), "{label}");
        let action_dim = single.action_dim();
        for tick in 0..120 {
            let actions = scripted_actions(envs, action_dim, tick);
            eprintln!("stepping {label} tick {tick}");
            single.step(&actions).unwrap();
            multi.step(&actions).unwrap();
            assert_eq!(
                single.observations(),
                multi.observations(),
                "{label} tick {tick}"
            );
            assert_eq!(
                single.final_observations(),
                multi.final_observations(),
                "{label} tick {tick}"
            );
            assert_eq!(single.rewards(), multi.rewards(), "{label} tick {tick}");
            assert_eq!(
                single.terminated(),
                multi.terminated(),
                "{label} tick {tick}"
            );
            assert_eq!(single.truncated(), multi.truncated(), "{label} tick {tick}");
            assert_eq!(
                single.world_hashes(),
                multi.world_hashes(),
                "{label} tick {tick}"
            );
        }
    }
}

#[test]
fn different_master_seeds_produce_different_trajectories() {
    let mut first = VecWorld::new(2, 1, 1, arena).unwrap();
    let mut second = VecWorld::new(2, 2, 1, arena).unwrap();
    let actions = scripted_actions(2, first.action_dim(), 0);
    first.step(&actions).unwrap();
    second.step(&actions).unwrap();
    assert_ne!(first.world_hashes(), second.world_hashes());
}

type Factory = fn() -> Result<AnyEnv, EnvError>;

/// Episodes of 60 ticks, so 500 steps cross several auto-resets per env.
fn short_arena() -> Result<AnyEnv, EnvError> {
    Ok(AnyEnv::from_dyn(Box::new(PhysicsArena::new(
        ArenaConfig {
            max_episode_ticks: 60,
            ..ArenaConfig::default()
        },
    )?)))
}

#[test]
fn ondemand_matches_everytick() {
    const ENVS: usize = 6;
    const STEPS: u64 = 500;
    for (label, factory) in [
        ("arena", arena as Factory),
        ("forage", forage as Factory),
        ("short-episode arena", short_arena as Factory),
    ] {
        // Reference: every tick hashed, one thread.
        let mut every = VecWorld::new(ENVS, 20_261_206, 1, factory).unwrap();
        let action_dim = every.action_dim();
        let mut every_hashes: Vec<Vec<WorldHash>> = Vec::new();
        let mut episode_ends = 0u64;
        let before = world_hash_computations();
        for tick in 0..STEPS {
            every
                .step(&scripted_actions(ENVS, action_dim, tick))
                .unwrap();
            episode_ends += every
                .terminated()
                .iter()
                .zip(every.truncated())
                .filter(|(terminated, truncated)| **terminated != 0 || **truncated != 0)
                .count() as u64;
            every_hashes.push(every.world_hashes().to_vec());
        }
        if label == "short-episode arena" {
            assert!(episode_ends >= 20, "auto-reset must be exercised");
        }
        assert_eq!(
            world_hash_computations() - before,
            STEPS * ENVS as u64 + episode_ends,
            "{label}: EveryTick hashes once per env step, plus once per auto-reset"
        );

        for threads in [1usize, 8] {
            let mut lazy = VecWorld::new(ENVS, 20_261_206, threads, factory).unwrap();
            lazy.set_hash_policy(HashPolicy::OnDemand);
            assert_eq!(lazy.hash_policy(), HashPolicy::OnDemand);
            let mut lazy_step_hashes = 0u64;
            let mut asked = 0u64;
            for tick in 0..STEPS {
                let actions = scripted_actions(ENVS, action_dim, tick);
                let before = world_hash_computations();
                lazy.step(&actions).unwrap();
                lazy_step_hashes += world_hash_computations() - before;
                assert!(
                    lazy.world_hashes().is_empty(),
                    "{label} threads {threads} tick {tick}: stale hashes must never be exposed"
                );
                if [0u64, 99, 250].contains(&tick) {
                    // Asking mid-run must not perturb the run, and must match.
                    let before = world_hash_computations();
                    assert_eq!(
                        lazy.compute_world_hashes(),
                        every_hashes[tick as usize].as_slice(),
                        "{label} threads {threads} tick {tick}"
                    );
                    asked += world_hash_computations() - before;
                    assert_eq!(lazy.world_hashes(), every_hashes[tick as usize].as_slice());
                }
            }
            assert_eq!(
                lazy.observations(),
                every.observations(),
                "{label} {threads}"
            );
            assert_eq!(lazy.rewards(), every.rewards(), "{label} {threads}");
            assert_eq!(lazy.terminated(), every.terminated(), "{label} {threads}");
            assert_eq!(lazy.truncated(), every.truncated(), "{label} {threads}");
            assert_eq!(
                lazy.final_observations(),
                every.final_observations(),
                "{label} {threads}"
            );
            let hashes = lazy.compute_world_hashes().to_vec();
            assert_eq!(
                hashes,
                every_hashes[STEPS as usize - 1],
                "{label} threads {threads}: OnDemand + compute_world_hashes != EveryTick"
            );
            let bytes = |hashes: &[WorldHash]| -> Vec<u8> {
                hashes.iter().flat_map(|hash| *hash.as_bytes()).collect()
            };
            assert_eq!(bytes(&hashes), bytes(&every_hashes[STEPS as usize - 1]));
            assert_eq!(lazy.world_hashes(), hashes.as_slice());
            // Switching back to EveryTick leaves current hashes in place.
            lazy.set_hash_policy(HashPolicy::EveryTick);
            assert_eq!(lazy.world_hashes(), hashes.as_slice());
            if threads == 1 {
                // Steps hash only on an auto-reset (`reset` hashes); asking
                // hashes every environment once per call.
                assert_eq!(lazy_step_hashes, episode_ends, "{label}: OnDemand steps");
                assert_eq!(asked, 3 * ENVS as u64, "{label}: mid-run requests");
            }
        }
    }
}

#[test]
fn ondemand_steps_skip_the_hash_and_hash_only_when_asked() {
    const ENVS: usize = 4;
    let mut world = VecWorld::new(ENVS, 99, 1, arena).unwrap();
    let zero = vec![0.0f32; ENVS * world.action_dim()];
    world.set_hash_policy(HashPolicy::OnDemand);
    let before = world_hash_computations();
    for _ in 0..50 {
        world.step(&zero).unwrap();
    }
    assert_eq!(
        world_hash_computations() - before,
        0,
        "OnDemand steps must not hash (no auto-reset happens in 50 zero-action ticks)"
    );
    assert!(world.world_hashes().is_empty());
    world.compute_world_hashes();
    assert_eq!(world_hash_computations() - before, ENVS as u64);
    world.compute_world_hashes();
    assert_eq!(
        world_hash_computations() - before,
        ENVS as u64,
        "fresh hashes are not recomputed"
    );
    assert_eq!(world.world_hashes().len(), ENVS);
}

/// Environments changed through `env_mut` / `envs_mut` bypass `VecWorld::step`,
/// so a cached hash would be stale. The world must recompute instead of
/// returning it, under both policies and at any thread count.
#[test]
fn hashes_follow_direct_environment_mutation() {
    const ENVS: usize = 3;
    for policy in [HashPolicy::EveryTick, HashPolicy::OnDemand] {
        for threads in [1usize, 8] {
            let context = format!("{policy:?} threads {threads}");
            let mut world = VecWorld::new(ENVS, 77, threads, arena).unwrap();
            world.set_hash_policy(policy);
            let actions = vec![0.0f32; ENVS * world.action_dim()];
            for _ in 0..5 {
                world.step(&actions).unwrap();
            }
            let before = world.compute_world_hashes().to_vec();
            assert_eq!(before.len(), ENVS, "{context}");

            world.env_mut(0).unwrap().step(&[0.5, 0.0, 0.5]).unwrap();
            assert!(world.world_hashes().is_empty(), "{context}: env_mut");
            let after = world.compute_world_hashes().to_vec();
            assert_ne!(after[0], before[0], "{context}: env 0 moved");
            assert_eq!(after[1], before[1], "{context}: env 1 untouched");
            assert_eq!(after[2], before[2], "{context}: env 2 untouched");
            for (index, hash) in after.iter().enumerate() {
                assert_eq!(
                    *hash,
                    world.env(index).unwrap().world_hash(),
                    "{context}: env {index}"
                );
            }
            assert_eq!(world.world_hashes(), after.as_slice(), "{context}");

            for env in world.envs_mut() {
                env.step(&[0.0, 0.5, 0.0]).unwrap();
            }
            assert!(world.world_hashes().is_empty(), "{context}: envs_mut");
            let truth: Vec<WorldHash> = world.envs().iter().map(|env| env.world_hash()).collect();
            assert_eq!(world.compute_world_hashes(), truth.as_slice(), "{context}");
            assert_ne!(truth, after, "{context}: every env moved");
        }
    }
}

/// Forage with a 30-tick horizon, so a few hundred steps cross many auto-resets.
fn short_forage() -> Result<AnyEnv, EnvError> {
    Ok(AnyEnv::from_dyn(Box::new(MultiAgentForage::new(
        ForageConfig {
            max_episode_ticks: 30,
            ..ForageConfig::default()
        },
    )?)))
}

/// D8 extension: the per-agent rewards and the final observations are part of
/// the byte-identical state, so they must not depend on the thread count either,
/// across auto-resets.
#[test]
fn agent_rewards_and_final_obs_are_thread_independent() {
    const ENVS: usize = 5;
    for (label, factory, agents, min_ends) in [
        ("short forage", short_forage as Factory, 4usize, ENVS * 4),
        ("short arena", short_arena as Factory, 0usize, ENVS * 2),
    ] {
        let mut single = VecWorld::new(ENVS, 20_261_206, 1, factory).unwrap();
        let mut multi = VecWorld::new(ENVS, 20_261_206, 8, factory).unwrap();
        assert_eq!(single.agents_per_env(), agents, "{label}");
        assert_eq!(multi.agents_per_env(), agents, "{label}");
        let action_dim = single.action_dim();
        let mut ended = 0usize;
        for tick in 0..150 {
            let actions = scripted_actions(ENVS, action_dim, tick);
            single.step(&actions).unwrap();
            multi.step(&actions).unwrap();
            assert_eq!(
                single.agent_rewards().len(),
                ENVS * agents,
                "{label} tick {tick}"
            );
            assert_eq!(
                single.agent_rewards(),
                multi.agent_rewards(),
                "{label} tick {tick}"
            );
            assert_eq!(
                single.final_observations(),
                multi.final_observations(),
                "{label} tick {tick}"
            );
            assert_eq!(single.terminated(), multi.terminated(), "{label} {tick}");
            assert_eq!(single.truncated(), multi.truncated(), "{label} {tick}");
            ended += single
                .truncated()
                .iter()
                .zip(single.terminated())
                .filter(|(truncated, terminated)| **truncated != 0 || **terminated != 0)
                .count();
        }
        assert!(ended >= min_ends, "{label}: only {ended} episode ends");
    }
}

/// Forage whose episodes end exactly after `horizon` ticks.
fn forage_with_horizon(horizon: u64) -> Result<AnyEnv, EnvError> {
    Ok(AnyEnv::from_dyn(Box::new(MultiAgentForage::new(
        ForageConfig {
            max_episode_ticks: horizon,
            ..ForageConfig::default()
        },
    )?)))
}

const FORAGE_OBS_PER_AGENT: usize = 23;

/// Drives every agent straight at its nearest free resource (or, while carrying
/// one, at the drop site) using only the observation, so scripted runs earn real
/// pickups and deposits instead of drifting. Forward is `(sin yaw, cos yaw)` and
/// right is `(cos yaw, -sin yaw)` in the horizontal plane.
fn seek_actions(observation: &[f32]) -> Vec<f32> {
    let mut actions = Vec::new();
    for row in observation.as_chunks::<FORAGE_OBS_PER_AGENT>().0 {
        let (dx, dz) = if row[8] > 0.5 {
            (row[13], row[15])
        } else {
            (row[9], row[11])
        };
        let norm = (dx * dx + dz * dz).sqrt().max(1e-6);
        let (sin, cos) = (row[6], row[7]);
        actions.extend([
            (dx * sin + dz * cos) / norm,
            (dx * cos - dz * sin) / norm,
            0.0,
        ]);
    }
    actions
}

/// The tick (1-based) of the first step of environment 0's first episode on
/// which some agent earns a non-zero reward when driven by [`seek_actions`].
fn first_reward_tick(master: u64) -> u64 {
    let mut twin = forage().unwrap();
    twin.reset(engine_vec::child_seed(master, 0, 0)).unwrap();
    for tick in 0..1_100u64 {
        let actions = seek_actions(twin.observation());
        twin.step(&actions).unwrap();
        if twin
            .agent_rewards()
            .unwrap()
            .iter()
            .any(|reward| *reward != 0.0)
        {
            return tick + 1;
        }
    }
    panic!("no agent reward within 1,100 seeking ticks");
}

/// The per-agent rewards and the final observation belong to the step that ended
/// the episode: they are read before the auto-reset overwrites the environment's
/// own copies. A twin environment that is stepped without any auto-reset gives
/// the expected values. The horizon is the tick of environment 0's first non-zero
/// agent reward, so at least one episode ends on a step whose per-agent rewards
/// are not all zero (a reset would have cleared them).
#[test]
fn per_agent_rewards_and_final_obs_are_taken_before_the_auto_reset() {
    const ENVS: usize = 3;
    const MASTER: u64 = 4_242;
    let horizon = first_reward_tick(MASTER);
    let factory = move || forage_with_horizon(horizon);
    let mut world = VecWorld::new(ENVS, MASTER, 2, factory).unwrap();
    let mut twins: Vec<AnyEnv> = (0..ENVS).map(|_| factory().unwrap()).collect();
    let mut episodes = [0u64; ENVS];
    for (index, twin) in twins.iter_mut().enumerate() {
        twin.reset(engine_vec::child_seed(MASTER, index, 0))
            .unwrap();
        episodes[index] = 1;
    }
    let action_dim = world.action_dim();
    let agents = world.agents_per_env();
    assert_eq!(agents, 4);
    let obs_dim = world.obs_dim();
    let (mut ends, mut nonzero_at_end) = (0usize, 0usize);
    for tick in 0..(3 * horizon + 1) {
        let actions: Vec<f32> = world
            .observations()
            .chunks_exact(obs_dim)
            .flat_map(seek_actions)
            .collect();
        assert_eq!(actions.len(), ENVS * action_dim);
        world.step(&actions).unwrap();
        for (index, twin) in twins.iter_mut().enumerate() {
            let outcome = twin
                .step(&actions[index * action_dim..(index + 1) * action_dim])
                .unwrap();
            assert_eq!(
                world.rewards()[index].to_bits(),
                outcome.reward.to_bits(),
                "env {index} tick {tick}"
            );
            assert_eq!(
                &world.agent_rewards()[index * agents..(index + 1) * agents],
                twin.agent_rewards().unwrap(),
                "env {index} tick {tick}: per-agent rewards of the step that ran"
            );
            let sum: f32 = twin.agent_rewards().unwrap().iter().sum();
            assert_eq!(sum.to_bits(), outcome.reward.to_bits());
            if outcome.terminated || outcome.truncated {
                ends += 1;
                nonzero_at_end += usize::from(
                    twin.agent_rewards()
                        .unwrap()
                        .iter()
                        .any(|reward| *reward != 0.0),
                );
                assert_eq!(
                    &world.final_observations()[index * obs_dim..(index + 1) * obs_dim],
                    twin.observation(),
                    "env {index} tick {tick}: the terminal observation, not the reset one"
                );
                assert_ne!(
                    &world.observations()[index * obs_dim..(index + 1) * obs_dim],
                    twin.observation()
                );
                twin.reset(engine_vec::child_seed(MASTER, index, episodes[index]))
                    .unwrap();
                episodes[index] += 1;
            }
            assert_eq!(
                &world.observations()[index * obs_dim..(index + 1) * obs_dim],
                twin.observation(),
                "env {index} tick {tick}"
            );
        }
    }
    assert!(
        ends >= ENVS * 2,
        "{ends} episode ends is too few to prove it"
    );
    assert!(
        nonzero_at_end > 0,
        "at least one episode must end on a step with a non-zero agent reward"
    );
}

/// A snapshot of an episode that has already ended must be refused: the
/// environment will not step again until it is reset, the world only
/// auto-resets after a step, so adopting it would make every later `step` fail
/// while still advancing the other environments (which siblings depends on the
/// scheduling in parallel mode). The refusal changes nothing, and the world keeps
/// stepping.
#[test]
fn restore_env_rejects_a_finished_episode_and_the_world_keeps_stepping() {
    for (label, factory) in [
        ("short arena", short_arena as Factory),
        ("short forage", short_forage as Factory),
    ] {
        for threads in [1usize, 2] {
            let what = format!("{label}, {threads} thread(s)");
            let mut world = VecWorld::new(3, 20_261_208, threads, factory).unwrap();
            let action_dim = world.action_dim();

            // A standalone twin of one environment, stepped until it has ended.
            let mut standalone = factory().unwrap();
            standalone.reset(11).unwrap();
            let zero = vec![0.0f32; action_dim];
            let live = standalone.snapshot().unwrap();
            let mut ticks = 0;
            while !standalone.is_done() {
                standalone.step(&zero).unwrap();
                ticks += 1;
                assert!(ticks <= 200, "{what}: the episode never ended");
            }
            let finished = standalone.snapshot().unwrap();
            let mut decoded = AnyEnv::from_snapshot(&finished).unwrap();
            assert!(
                decoded.is_done(),
                "{what}: the snapshot keeps the finished flag"
            );
            assert!(
                decoded.step(&zero).is_err(),
                "{what}: a finished environment refuses to step"
            );

            for tick in 0..5 {
                world.step(&scripted_actions(3, action_dim, tick)).unwrap();
            }
            let hashes = world.world_hashes().to_vec();
            let observations = world.observations().to_vec();
            let rewards = world.rewards().to_vec();
            let counts = world.episode_counts().to_vec();
            let total = world.total_steps();
            let env_ticks: Vec<u64> = world.envs().iter().map(|env| env.tick()).collect();

            match world.restore_env(1, &finished) {
                Err(VecError::Config(message)) => assert!(
                    message.contains("ended"),
                    "{what}: the error says why: {message}"
                ),
                other => panic!("{what}: expected a rejection, got {other:?}"),
            }
            assert_eq!(world.world_hashes(), hashes.as_slice(), "{what}");
            assert_eq!(world.observations(), observations.as_slice(), "{what}");
            assert_eq!(world.rewards(), rewards.as_slice(), "{what}");
            assert_eq!(world.episode_counts(), counts.as_slice(), "{what}");
            assert_eq!(world.total_steps(), total, "{what}");
            assert_eq!(
                world
                    .envs()
                    .iter()
                    .map(|env| env.tick())
                    .collect::<Vec<_>>(),
                env_ticks,
                "{what}: a rejected restore changes nothing"
            );

            // The world is still fully steppable, step after step.
            for tick in 5..10 {
                world
                    .step(&scripted_actions(3, action_dim, tick))
                    .unwrap_or_else(|error| panic!("{what}: step {tick} failed: {error}"));
            }
            assert_eq!(world.total_steps(), total + 5 * 3, "{what}");

            // Positive control: the same environment before it ended restores.
            world.restore_env(1, &live).unwrap();
            assert_eq!(world.env(1).unwrap().tick(), 0, "{what}");
            world
                .step(&scripted_actions(3, action_dim, 10))
                .unwrap_or_else(|error| panic!("{what}: step after a live restore: {error}"));
        }
    }
}
