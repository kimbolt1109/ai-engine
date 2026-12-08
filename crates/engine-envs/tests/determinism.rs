#![allow(clippy::unwrap_used, clippy::expect_used)]
// Action streams here are compared between runs inside one process, never against a
// committed value, so std math is acceptable (cross-OS values live in tests/golden.rs).
#![allow(clippy::disallowed_methods)]
//! Invariants D5-D7: twin-world identity, rollback replay identity and 8-way
//! fork isolation, exercised through the public environment interface. Invariant
//! D14: the in-memory clone fork is equivalent to the envelope fork.

use engine_core::{SimEnv, Snapshotable};
use engine_envs::{AnyEnv, ArenaConfig, EnvKind, ForageConfig, MultiAgentForage, PhysicsArena};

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

// D14: clone fork versus envelope fork.

/// Same table as `tests/golden.rs` (pure integer mixing, multiples of 1/8, each
/// level held for 20 ticks), repeated here because integration tests cannot
/// share code. It stays independent of any float library function.
const GOLDEN_HOLD_TICKS: u64 = 20;
const GOLDEN_ARENA_SALT: u64 = 0xA2;
const GOLDEN_FORAGE_SALT: u64 = 0xF0;
const REPLAY_TICKS: u64 = 1_000;

fn splitmix64(value: u64) -> u64 {
    let mut x = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn golden_action(salt: u64, seed: u64, from_tick: u64, action: &mut [f32]) {
    let phase = from_tick / GOLDEN_HOLD_TICKS;
    for (slot, value) in action.iter_mut().enumerate() {
        let mixed = splitmix64(salt ^ splitmix64(seed ^ splitmix64((phase << 16) | slot as u64)));
        let level = i32::try_from((mixed >> 33) % 17).unwrap() - 8;
        *value = level as f32 / 8.0;
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn assert_same_state<E: SimEnv>(context: &str, reference: &E, other: &E) {
    assert_eq!(reference.tick(), other.tick(), "{context}: tick");
    assert_eq!(
        reference.world_hash(),
        other.world_hash(),
        "{context}: world_hash"
    );
    assert_eq!(
        bits(reference.observation()),
        bits(other.observation()),
        "{context}: observation bits"
    );
}

/// A scratch environment that has already lived another life, so that restoring
/// into it exercises reuse of its workspaces.
fn warm_scratch<E: SimEnv>(make: &impl Fn() -> E) -> E {
    let mut env = make();
    env.reset(777).unwrap();
    let zero = vec![0.0f32; env.action_spec().dim];
    for _ in 0..37 {
        env.step(&zero).unwrap();
    }
    env
}

fn check_clone_fork_equivalence<E: SimEnv + Snapshotable>(
    label: &str,
    salt: u64,
    make: impl Fn() -> E,
) {
    for (seed, start) in [(1u64, 0u64), (1, 1), (1, 100), (2, 100)] {
        let mut env = make();
        env.reset(seed).unwrap();
        let mut action = vec![0.0f32; env.action_spec().dim];
        for from_tick in 0..start {
            golden_action(salt, seed, from_tick, &mut action);
            env.step(&action).unwrap();
        }
        assert_eq!(env.tick(), start);

        let sealed = env.snapshot().unwrap();
        let mut variants: Vec<(&str, E)> = Vec::new();
        variants.push(("envelope fork", E::from_snapshot(&sealed).unwrap()));
        variants.push(("clone fork", env.fork_in_memory().unwrap()));
        let mut restored = warm_scratch(&make);
        restored.restore(&sealed).unwrap();
        variants.push(("envelope restore in place", restored));
        let mut restored_from = warm_scratch(&make);
        restored_from.restore_from(&env).unwrap();
        variants.push(("restore_from", restored_from));

        for (name, variant) in &variants {
            assert_same_state(
                &format!("{label} seed {seed} tick {start} {name} at the fork point"),
                &env,
                variant,
            );
        }

        for from_tick in start..start + REPLAY_TICKS {
            golden_action(salt, seed, from_tick, &mut action);
            let expected = env.step(&action).unwrap();
            for (name, variant) in &mut variants {
                let context = format!("{label} seed {seed} start {start} {name} tick {from_tick}");
                let got = variant.step(&action).unwrap();
                assert_eq!(got.tick, expected.tick, "{context}");
                assert_eq!(got.reward.to_bits(), expected.reward.to_bits(), "{context}");
                assert_eq!(got.terminated, expected.terminated, "{context}");
                assert_eq!(got.truncated, expected.truncated, "{context}");
                assert_eq!(got.world_hash, expected.world_hash, "{context}");
                assert_eq!(variant.events(), env.events(), "{context}: events");
                assert_same_state(&context, &env, variant);
            }
            if expected.terminated || expected.truncated {
                break;
            }
        }
    }
}

#[test]
fn clone_fork_matches_envelope_fork() {
    check_clone_fork_equivalence("arena", GOLDEN_ARENA_SALT, || {
        PhysicsArena::new(ArenaConfig {
            max_episode_ticks: 100_000,
            ..ArenaConfig::default()
        })
        .unwrap()
    });
    check_clone_fork_equivalence("forage", GOLDEN_FORAGE_SALT, || {
        MultiAgentForage::new(ForageConfig {
            max_episode_ticks: 100_000,
            ..ForageConfig::default()
        })
        .unwrap()
    });
}

#[test]
fn clone_fork_is_independent_of_its_source() {
    let mut source = PhysicsArena::new(ArenaConfig::default()).unwrap();
    source.reset(11).unwrap();
    let mut action = [0.0f32; 3];
    for from_tick in 0..50 {
        golden_action(GOLDEN_ARENA_SALT, 11, from_tick, &mut action);
        source.step(&action).unwrap();
    }
    let hash = source.world_hash();
    let mut fork = source.fork_in_memory().unwrap();
    for from_tick in 50..150 {
        golden_action(GOLDEN_ARENA_SALT, 11, from_tick, &mut action);
        fork.step(&action).unwrap();
    }
    assert_eq!(
        source.world_hash(),
        hash,
        "stepping the fork moved the source"
    );
    assert_eq!(source.tick(), 50);
    let source_after = {
        golden_action(GOLDEN_ARENA_SALT, 11, 50, &mut action);
        source.step(&action).unwrap().world_hash
    };
    let mut replay = PhysicsArena::from_snapshot(&source.snapshot().unwrap()).unwrap();
    assert_eq!(replay.tick(), 51);
    assert_eq!(replay.world_hash(), source_after);
    golden_action(GOLDEN_ARENA_SALT, 11, 51, &mut action);
    assert_eq!(
        replay.step(&action).unwrap().world_hash,
        source.step(&action).unwrap().world_hash
    );
}

#[test]
fn restore_from_adopts_the_source_configuration() {
    let narrow = ArenaConfig {
        lidar_rays: 8,
        num_static_obstacles: 2,
        ..ArenaConfig::default()
    };
    let mut scratch = PhysicsArena::new(narrow).unwrap();
    scratch.reset(5).unwrap();
    let wide = ArenaConfig::default();
    let mut source = PhysicsArena::new(wide).unwrap();
    source.reset(6).unwrap();
    let zero = [0.0f32; 3];
    for _ in 0..20 {
        source.step(&zero).unwrap();
    }
    let mut envelope = PhysicsArena::from_snapshot(&source.snapshot().unwrap()).unwrap();
    scratch.restore_from(&source).unwrap();
    assert_eq!(scratch.config(), &wide);
    assert_eq!(
        scratch.observation_spec().dim,
        source.observation_spec().dim
    );
    for tick in 0..60 {
        let a = envelope.step(&zero).unwrap();
        let b = scratch.step(&zero).unwrap();
        assert_eq!(a.world_hash, b.world_hash, "tick {tick}");
        assert_eq!(bits(envelope.observation()), bits(scratch.observation()));
    }
}

#[test]
fn any_env_restore_from_rejects_a_different_kind() {
    let mut arena = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
    arena.reset(3).unwrap();
    let mut forage = AnyEnv::new(EnvKind::MultiAgentForage).unwrap();
    forage.reset(3).unwrap();
    let before = arena.world_hash();
    assert!(arena.restore_from(&forage).is_err());
    assert_eq!(
        arena.world_hash(),
        before,
        "a failed restore_from must not mutate"
    );
    for kind in EnvKind::all() {
        let mut env = AnyEnv::new(kind).unwrap();
        env.reset(9).unwrap();
        let fork = env.fork_in_memory().unwrap();
        assert_eq!(fork.kind(), env.kind());
        assert_eq!(fork.world_hash(), env.world_hash());
    }
}

#[test]
fn advance_matches_step_without_hashing() {
    for kind in EnvKind::all() {
        let mut stepped = AnyEnv::new(kind).unwrap();
        let mut advanced = AnyEnv::new(kind).unwrap();
        stepped.reset(21).unwrap();
        advanced.reset(21).unwrap();
        let mut action = vec![0.0f32; stepped.action_spec().dim];
        let salt = if kind == EnvKind::PhysicsArena3d {
            GOLDEN_ARENA_SALT
        } else {
            GOLDEN_FORAGE_SALT
        };
        let start = engine_envs::world_hash_computations();
        for from_tick in 0..200 {
            golden_action(salt, 21, from_tick, &mut action);
            let full = stepped.step(&action).unwrap();
            let light = advanced.advance(&action).unwrap();
            assert_eq!(light.tick, full.tick);
            assert_eq!(light.reward.to_bits(), full.reward.to_bits());
            assert_eq!(light.terminated, full.terminated);
            assert_eq!(light.truncated, full.truncated);
            assert_eq!(bits(stepped.observation()), bits(advanced.observation()));
            assert_eq!(stepped.events(), advanced.events());
            if from_tick % 50 == 0 {
                assert_eq!(stepped.world_hash(), advanced.world_hash());
            }
            if full.terminated || full.truncated {
                break;
            }
        }
        assert_eq!(stepped.world_hash(), advanced.world_hash());
        // `stepped` hashed every tick, `advanced` never did on its own.
        assert!(engine_envs::world_hash_computations() > start);
    }
}
