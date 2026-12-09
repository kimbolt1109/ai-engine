#![allow(clippy::unwrap_used, clippy::expect_used)]
//! P4-M2 mutation fuzz: 10,000 deterministic mutations of the arena scene
//! must each fail cleanly (parse error, validation error, or build error)
//! or run 100 ticks with finite observations — never panic, never hang.

use engine_core::SimEnv;
use engine_scene::{validate, SceneEnv, SceneSpec};
use serde_json::Value;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn pick(&mut self, bound: usize) -> usize {
        (self.next() % bound.max(1) as u64) as usize
    }
}

fn collect_pointers(value: &Value, path: String, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let child_path = format!("{path}/{key}");
                out.push(child_path.clone());
                collect_pointers(child, child_path, out);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                let child_path = format!("{path}/{index}");
                out.push(child_path.clone());
                collect_pointers(child, child_path, out);
            }
        }
        _ => {}
    }
}

fn slot<'a>(root: &'a mut Value, pointer: &str) -> Option<&'a mut Value> {
    let mut cursor = root;
    for part in pointer
        .trim_start_matches('/')
        .split('/')
        .filter(|p| !p.is_empty())
    {
        cursor = match cursor {
            Value::Object(map) => map.get_mut(part)?,
            Value::Array(items) => items.get_mut(part.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(cursor)
}

fn parent_slot<'a>(root: &'a mut Value, pointer: &str) -> Option<(&'a mut Value, String)> {
    let parts: Vec<&str> = pointer
        .trim_start_matches('/')
        .split('/')
        .filter(|p| !p.is_empty())
        .collect();
    let (last, parents) = parts.split_last()?;
    let mut cursor = root;
    for part in parents {
        cursor = match cursor {
            Value::Object(map) => map.get_mut(*part)?,
            Value::Array(items) => items.get_mut(part.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some((cursor, (*last).to_string()))
}

fn mutate(rng: &mut SplitMix64, root: &mut Value, pointers: &[String]) {
    let pointer = &pointers[rng.pick(pointers.len())];
    // Every mutation is effective (no no-op arm): the distribution is
    // biased destructive so most iterations end in a clean rejection,
    // with mild numeric nudges (op 0) still exercising the run path.
    match rng.pick(10) {
        // Mild numeric nudges (often still valid).
        0 => {
            if let Some(leaf) = slot(root, pointer) {
                if let Some(number) = leaf.as_f64() {
                    let bumped = f32::from_bits((number as f32).to_bits().wrapping_add(1));
                    *leaf = serde_json::json!(f64::from(bumped));
                } else if let Some(number) = leaf.as_u64() {
                    *leaf = serde_json::json!(number.wrapping_add(1));
                }
            }
        }
        // Extreme numbers (usually validation rejects).
        1 | 7 => {
            if let Some(leaf) = slot(root, pointer) {
                *leaf = serde_json::json!(match rng.pick(4) {
                    0 => 1e300,
                    1 => -1.0,
                    2 => 0.0,
                    _ => 4294967296.0,
                });
            }
        }
        // Delete a key / shorten an array.
        2 | 6 | 8 => {
            if let Some((parent, last)) = parent_slot(root, pointer) {
                match parent {
                    Value::Object(map) => {
                        map.remove(&last);
                    }
                    Value::Array(items) => {
                        if let Ok(index) = last.parse::<usize>() {
                            if index < items.len() {
                                items.remove(index);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Replace with null / a bogus string / a wrong-typed value.
        3 | 9 => {
            if let Some(leaf) = slot(root, pointer) {
                *leaf = match rng.pick(3) {
                    0 => Value::Null,
                    1 => serde_json::json!("bogus!!"),
                    _ => serde_json::json!(true),
                };
            }
        }
        // Duplicate an array element (bounded growth).
        4 => {
            if let Some((parent, last)) = parent_slot(root, pointer) {
                if let (Ok(index), Value::Array(items)) = (last.parse::<usize>(), &mut *parent) {
                    if index < items.len() && items.len() < 64 {
                        let dup = items[index].clone();
                        items.push(dup);
                    }
                }
            }
        }
        // String edits.
        5 => {
            if let Some(leaf) = slot(root, pointer) {
                if let Some(text) = leaf.as_str() {
                    let edited = if rng.pick(2) == 0 {
                        text.chars().take(text.len() / 2).collect::<String>()
                    } else {
                        format!("{text}!")
                    };
                    *leaf = serde_json::json!(edited);
                }
            }
        }
        // pick(10) only yields 0..=9, all covered above.
        _ => {}
    }
}

#[test]
fn mutation_fuzz_never_panics() {
    let text = include_str!("../../../scenes/physics_arena_3d.scene.json");
    let base: Value = serde_json::from_str(text).expect("arena scene parses");
    let mut pointers = Vec::new();
    collect_pointers(&base, String::new(), &mut pointers);
    let mut rng = SplitMix64(0x5eed_5eed_5eed_5eed);
    let (mut rejected, mut ran) = (0u64, 0u64);
    for iteration in 0..10_000u64 {
        let mut mutated = base.clone();
        for _ in 0..(1 + rng.pick(3)) {
            mutate(&mut rng, &mut mutated, &pointers);
        }
        let spec: SceneSpec = match serde_json::from_value(mutated) {
            Ok(spec) => spec,
            Err(_) => {
                rejected += 1;
                continue;
            }
        };
        if validate(&spec).is_err() {
            rejected += 1;
            continue;
        }
        let mut env = match SceneEnv::new(spec) {
            Ok(env) => env,
            Err(_) => {
                rejected += 1;
                continue;
            }
        };
        if env.reset(1000 + iteration).is_err() {
            rejected += 1;
            continue;
        }
        let dim = env.action_spec().dim;
        let zero = vec![0.0; dim];
        for _ in 0..100 {
            let outcome = env.step(&zero).expect("mutated-but-valid spec must step");
            assert!(
                env.observation().iter().all(|value| value.is_finite()),
                "iteration {iteration}: non-finite observation"
            );
            if outcome.terminated || outcome.truncated {
                break;
            }
        }
        ran += 1;
    }
    println!("mutation_fuzz_never_panics rejected={rejected} ran={ran} total=10000");
}
