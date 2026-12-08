#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Invariant D8: stepping N environments on one thread and on many threads
//! must produce byte-identical observations, rewards, flags and hashes.

use engine_core::EnvError;
use engine_envs::{AnyEnv, EnvKind};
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
