#![allow(clippy::unwrap_used, clippy::expect_used)]
// Action streams here are compared between runs inside one process, never against a
// committed value, so std math is acceptable (cross-OS values live in tests/golden.rs).
#![allow(clippy::disallowed_methods)]
//! Invariants D5-D7: twin-world identity, rollback replay identity and 8-way
//! fork isolation, exercised through the public environment interface.

use engine_core::{SimEnv, Snapshotable};
use engine_envs::{ArenaConfig, ForageConfig, MultiAgentForage, PhysicsArena};

fn arena_actions(tick: u64) -> [f32; 3] {
    let t = tick as f32;
    [
        0.9 * (t * 0.05).sin(),
        0.5 * (t * 0.033).cos(),
        0.6 * (t * 0.021).sin(),
    ]
}

fn fork_actions(fork: usize, tick: u64) -> [f32; 3] {
    let phase = tick as f32 * 0.04 + fork as f32 * 1.3;
    [
        0.85 * phase.sin(),
        0.45 * (phase * 0.7).cos(),
        0.5 * (phase * 0.3).sin(),
    ]
}

#[test]
fn twin_world_1000_ticks_hash_identity() {
    let config = ArenaConfig {
        max_episode_ticks: 100_000,
        ..ArenaConfig::default()
    };
    let mut first = PhysicsArena::new(config).unwrap();
    let mut second = PhysicsArena::new(config).unwrap();
    let mut seed = 2026u64;
    first.reset(seed).unwrap();
    second.reset(seed).unwrap();
    assert_eq!(first.world_hash(), second.world_hash());
    for tick in 0..1_000 {
        let action = arena_actions(tick);
        let a = first.step(&action).unwrap();
        let b = second.step(&action).unwrap();
        assert_eq!(a.world_hash, b.world_hash, "arena diverged at tick {tick}");
        assert_eq!(a.reward.to_bits(), b.reward.to_bits());
        assert_eq!(a.terminated, b.terminated);
        assert_eq!(a.truncated, b.truncated);
        if a.terminated || a.truncated {
            seed = seed.wrapping_add(1);
            first.reset(seed).unwrap();
            second.reset(seed).unwrap();
            assert_eq!(first.world_hash(), second.world_hash());
        }
    }
}

#[test]
fn multi_agent_twin_world_is_identical() {
    let mut first = MultiAgentForage::new(ForageConfig::default()).unwrap();
    let mut second = MultiAgentForage::new(ForageConfig::default()).unwrap();
    first.reset(31).unwrap();
    second.reset(31).unwrap();
    let agents = first.num_agents();
    for tick in 0..400 {
        let mut actions = vec![0.0f32; agents * 3];
        for index in 0..agents {
            actions[index * 3] = 0.7 * (tick as f32 * 0.04 + index as f32).sin();
            actions[index * 3 + 1] = 0.3 * (tick as f32 * 0.02).cos();
            actions[index * 3 + 2] = 0.4 * (tick as f32 * 0.05 + index as f32).sin();
        }
        let a = first.step(&actions).unwrap();
        let b = second.step(&actions).unwrap();
        assert_eq!(a.world_hash, b.world_hash, "forage diverged at tick {tick}");
        assert_eq!(first.observation(), second.observation());
        if a.terminated || a.truncated {
            break;
        }
    }
}

#[test]
fn rollback_replay_identity() {
    let mut env = PhysicsArena::new(ArenaConfig::default()).unwrap();
    env.reset(500).unwrap();
    for tick in 0..500 {
        let _ = env.step(&arena_actions(tick)).unwrap();
    }
    let snapshot = env.snapshot().unwrap();
    for tick in 500..700 {
        let _ = env.step(&arena_actions(tick)).unwrap();
    }
    let expected = env.world_hash();
    env.restore(&snapshot).unwrap();
    assert_eq!(env.tick(), 500);
    for tick in 500..700 {
        let _ = env.step(&arena_actions(tick)).unwrap();
    }
    assert_eq!(env.world_hash(), expected);
}

#[test]
fn eight_way_fork_isolation() {
    let mut base = PhysicsArena::new(ArenaConfig::default()).unwrap();
    base.reset(808).unwrap();
    for tick in 0..300 {
        let _ = base.step(&arena_actions(tick)).unwrap();
    }
    let snapshot = base.snapshot().unwrap();

    let mut fork_hashes = Vec::new();
    for fork in 0..8 {
        let mut env = PhysicsArena::from_snapshot(&snapshot).unwrap();
        assert_eq!(env.tick(), 300);
        for tick in 0..100 {
            let _ = env.step(&fork_actions(fork, tick)).unwrap();
        }
        fork_hashes.push(env.world_hash());
    }

    for (fork, expected) in fork_hashes.iter().enumerate() {
        let mut replay = PhysicsArena::from_snapshot(&snapshot).unwrap();
        for tick in 0..100 {
            let _ = replay.step(&fork_actions(fork, tick)).unwrap();
        }
        assert_eq!(
            replay.world_hash(),
            *expected,
            "fork {fork} is not isolated"
        );
    }

    for (a, hash_a) in fork_hashes.iter().enumerate() {
        for (b, hash_b) in fork_hashes.iter().enumerate().skip(a + 1) {
            assert_ne!(
                hash_a, hash_b,
                "forks {a} and {b} collapsed to the same trajectory"
            );
        }
    }
}
