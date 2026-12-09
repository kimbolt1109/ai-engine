#![allow(clippy::unwrap_used, clippy::expect_used)]
//! P4-M2 parity acceptance: a `SceneEnv` built from
//! `scenes/physics_arena_3d.scene.json` must match the hand-written
//! `PhysicsArena` bit for bit — observation bits, reward bits, flags,
//! events and the `PhysicsWorld::hash_into` digest — on every tick, for
//! seeds 0..64 over 900 ticks under a fixed action script. No tolerance.

use engine_core::{CanonicalHasher, SimEnv};
use engine_envs::{ArenaConfig, PhysicsArena};
use engine_scene::{SceneEnv, SceneSpec};

fn arena_spec() -> SceneSpec {
    let text = include_str!("../../../scenes/physics_arena_3d.scene.json");
    serde_json::from_str(text).expect("arena scene parses")
}

fn physics_digest(physics: &engine_physics::PhysicsWorld) -> engine_core::WorldHash {
    let mut hasher = CanonicalHasher::new();
    physics.hash_into(&mut hasher);
    hasher.finish()
}

fn scripted_action(tick: u64) -> [f32; 3] {
    match tick % 5 {
        0 => [1.0, 0.0, 0.0],
        1 => [0.5, -0.25, 0.1],
        2 => [0.0, 0.0, 0.0],
        3 => [-0.5, 0.25, -0.1],
        _ => [0.25, 0.0, 0.0],
    }
}

#[test]
fn arena_scene_matches_legacy_env() {
    let spec = arena_spec();
    let mut compared_ticks = 0u64;
    for seed in 0..64u64 {
        let mut legacy = PhysicsArena::new(ArenaConfig::default()).expect("legacy arena");
        legacy.reset(seed).expect("legacy reset");
        let mut scene = SceneEnv::new(spec.clone()).expect("scene env");
        scene.reset(seed).expect("scene reset");

        let legacy_obs: Vec<u32> = legacy.observation().iter().map(|v| v.to_bits()).collect();
        let scene_obs: Vec<u32> = scene.observation().iter().map(|v| v.to_bits()).collect();
        assert_eq!(scene_obs, legacy_obs, "seed {seed} tick 0 observation");
        assert_eq!(
            physics_digest(scene.physics()),
            physics_digest(legacy.physics()),
            "seed {seed} tick 0 physics digest"
        );

        for tick in 1..=900u64 {
            let action = scripted_action(tick);
            let a = legacy.step(&action).expect("legacy step");
            let b = scene.step(&action).expect("scene step");
            compared_ticks += 1;
            let legacy_obs: Vec<u32> = legacy.observation().iter().map(|v| v.to_bits()).collect();
            let scene_obs: Vec<u32> = scene.observation().iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                scene_obs, legacy_obs,
                "seed {seed} tick {tick} observation bits"
            );
            assert_eq!(
                b.reward.to_bits(),
                a.reward.to_bits(),
                "seed {seed} tick {tick} reward bits (legacy {} scene {})",
                a.reward,
                b.reward
            );
            assert_eq!(
                (b.terminated, b.truncated),
                (a.terminated, a.truncated),
                "seed {seed} tick {tick} flags"
            );
            assert_eq!(
                scene.events(),
                legacy.events(),
                "seed {seed} tick {tick} events (legacy {:?} scene {:?})",
                legacy.events(),
                scene.events()
            );
            assert_eq!(
                physics_digest(scene.physics()),
                physics_digest(legacy.physics()),
                "seed {seed} tick {tick} physics digest"
            );
            if a.terminated || a.truncated {
                break;
            }
        }
    }
    println!("arena_scene_matches_legacy_env ticks compared: {compared_ticks}");
}

fn collect_numbers(value: &serde_json::Value, path: String, out: &mut Vec<String>) {
    match value {
        serde_json::Value::Number(_) => out.push(path),
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                collect_numbers(child, format!("{path}/{key}"), out);
            }
        }
        serde_json::Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                collect_numbers(child, format!("{path}/{index}"), out);
            }
        }
        _ => {}
    }
}

fn slot<'a>(root: &'a mut serde_json::Value, pointer: &str) -> &'a mut serde_json::Value {
    let mut cursor = root;
    for part in pointer
        .trim_start_matches('/')
        .split('/')
        .filter(|p| !p.is_empty())
    {
        cursor = match cursor {
            serde_json::Value::Object(map) => map.get_mut(part).expect("key"),
            serde_json::Value::Array(items) => &mut items[part.parse::<usize>().expect("index")],
            _ => panic!("bad pointer {pointer}"),
        };
    }
    cursor
}

/// Stage-2 form of the leaf acceptance: every numeric leaf of the arena
/// scene changes the *reset world hash* of the built `SceneEnv` (the spec
/// hash is the core config hash, D16).
#[test]
fn every_numeric_leaf_is_hashed() {
    let text = include_str!("../../../scenes/physics_arena_3d.scene.json");
    let base_value: serde_json::Value = serde_json::from_str(text).expect("arena scene parses");
    let base_spec: SceneSpec = serde_json::from_value(base_value.clone()).expect("typed spec");
    let mut base_env = SceneEnv::new(base_spec).expect("base env");
    base_env.reset(7).expect("base reset");
    let base_hash = base_env.world_hash();

    let mut leaves = Vec::new();
    collect_numbers(&base_value, String::new(), &mut leaves);
    for pointer in &leaves {
        let mut mutated = base_value.clone();
        {
            let leaf = slot(&mut mutated, pointer);
            *leaf = match leaf.as_u64() {
                // `rays` must stay even to remain a valid spec.
                Some(number) if pointer.ends_with("/rays") => serde_json::json!(number + 2),
                Some(number) => serde_json::json!(number + 1),
                None => {
                    let number = leaf.as_f64().expect("number") as f32;
                    serde_json::json!(f64::from(f32::from_bits(number.to_bits().wrapping_add(1))))
                }
            };
        }
        let spec: SceneSpec = serde_json::from_value(mutated)
            .unwrap_or_else(|error| panic!("{pointer}: mutated spec must parse: {error}"));
        let mut env = SceneEnv::new(spec)
            .unwrap_or_else(|error| panic!("{pointer}: mutated spec must build: {error}"));
        env.reset(7).expect("mutated reset");
        assert_ne!(
            env.world_hash(),
            base_hash,
            "numeric leaf {pointer} does not affect the reset world hash"
        );
    }
    println!(
        "every_numeric_leaf_is_hashed (world hash) leaves={}",
        leaves.len()
    );
}
