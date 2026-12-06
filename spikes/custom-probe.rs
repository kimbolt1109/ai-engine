//! Custom ordered-storage ECS probe: one BTreeMap<u64, T> per component type,
//! iterated in entity order. Compiled directly with `rustc -O`.

use std::collections::BTreeMap;
use std::time::Instant;

struct Position {
    x: f32,
    y: f32,
    z: f32,
}
struct Velocity {
    x: f32,
    y: f32,
    z: f32,
}

fn main() {
    let entities: u64 = 10_000;
    let iterations: u64 = 200;
    let mut positions: BTreeMap<u64, Position> = BTreeMap::new();
    let mut velocities: BTreeMap<u64, Velocity> = BTreeMap::new();
    for index in 1..=entities {
        positions.insert(
            index,
            Position {
                x: index as f32,
                y: 0.5,
                z: -0.5,
            },
        );
        velocities.insert(
            index,
            Velocity {
                x: 1.0,
                y: 0.0,
                z: 0.25,
            },
        );
    }

    let start = Instant::now();
    let mut checksum = 0.0f64;
    for _ in 0..iterations {
        for (entity, position) in &positions {
            if let Some(velocity) = velocities.get(entity) {
                checksum += f64::from(position.x + velocity.x);
            }
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let samples = (entities * iterations) as f64;
    println!(
        "custom entities={entities} iterations={iterations} seconds={seconds:.6} ns_per_entity={:.3} checksum={checksum:.1}",
        seconds * 1e9 / samples
    );
}
