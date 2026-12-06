use std::time::Instant;

#[derive(Clone, Copy)]
struct Position(f32, f32, f32);
#[derive(Clone, Copy)]
struct Velocity(f32, f32, f32);
#[derive(Clone, Copy)]
struct Team(u32);

fn main() {
    let entities: usize = 10_000;
    let iterations: usize = 200;
    let mut world = hecs::World::new();
    for index in 0..entities {
        let _ = world.spawn((
            Position(index as f32, 0.5, -0.5),
            Velocity(1.0, 0.0, 0.25),
            Team((index % 8) as u32),
        ));
    }

    let start = Instant::now();
    let mut checksum = 0.0f64;
    for _ in 0..iterations {
        for (_entity, position, velocity) in world
            .query::<(hecs::Entity, &Position, &Velocity)>()
            .iter()
        {
            checksum += f64::from(position.0 + velocity.0);
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let samples = (entities * iterations) as f64;
    println!(
        "hecs entities={entities} iterations={iterations} seconds={seconds:.6} ns_per_entity={:.3} checksum={checksum:.1}",
        seconds * 1e9 / samples
    );
}
