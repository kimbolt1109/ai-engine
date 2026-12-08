#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Invariant D8: stepping N environments on one thread and on many threads
//! must produce byte-identical observations, rewards, flags and hashes. The
//! on-demand hash policy must produce the same hashes as hashing every tick.

use engine_core::{EnvError, HashPolicy, SimEnv, WorldHash};
use engine_envs::{world_hash_computations, AnyEnv, ArenaConfig, EnvKind, PhysicsArena};
use engine_vec::VecWorld;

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
    Ok(AnyEnv::Arena(PhysicsArena::new(ArenaConfig {
        max_episode_ticks: 60,
        ..ArenaConfig::default()
    })?))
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
