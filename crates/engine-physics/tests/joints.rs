#![allow(clippy::unwrap_used, clippy::expect_used)]
//! P4-M3 PR-b acceptance: impulse joints (door + chain) are twin- and
//! rollback-bit-exact, every joint parameter is hashed, threaded twins
//! agree, and compound bodies move/hash as one.

use engine_core::{CanonicalHasher, EntityId, WorldHash};
use engine_physics::{
    BodyDesc, BodyKind, ColliderDesc, ColliderShape, JointDesc, JointKindSpec, JointMotorSpec,
    PhysicsWorld,
};

fn entity(raw: u64) -> EntityId {
    EntityId::from_raw(raw).unwrap()
}

fn hash(world: &PhysicsWorld) -> WorldHash {
    let mut hasher = CanonicalHasher::new();
    world.hash_into(&mut hasher);
    hasher.finish()
}

/// `sin(yaw)` of a Y-up rotation quaternion without transcendentals:
/// the forward vector's x component (see `forward_from_yaw`).
fn sin_yaw_of(rotation: [f32; 4]) -> f32 {
    let [x, y, z, w] = rotation;
    2.0 * (x * z + w * y)
}

struct DoorSpec {
    motor_target: f32,
    stiffness: f32,
    limit_min: f32,
    anchor_a_x: f32,
}

fn build_door(spec: &DoorSpec) -> (PhysicsWorld, EntityId) {
    let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
    let post = entity(1);
    world
        .insert_body(
            BodyDesc::new(post, BodyKind::Fixed, ColliderShape::cuboid(0.2, 1.0, 0.2))
                .at([-1.2, 1.0, 0.0]),
        )
        .unwrap();
    let door = entity(2);
    let mut door_desc = BodyDesc::new(
        door,
        BodyKind::Dynamic,
        ColliderShape::cuboid(1.0, 1.0, 0.05),
    )
    .at([0.0, 1.0, 0.0]);
    door_desc.linear_damping = 0.1;
    world.insert_body(door_desc).unwrap();
    let mut joint = JointDesc::new(
        post,
        door,
        JointKindSpec::Revolute {
            axis: [0.0, 1.0, 0.0],
        },
    )
    .anchors([spec.anchor_a_x, 0.0, 0.0], [-1.0, 0.0, 0.0])
    .with_limits([spec.limit_min, 1.5])
    .with_motor(JointMotorSpec {
        target_pos: spec.motor_target,
        stiffness: spec.stiffness,
        damping: 8.0,
        max_force: 500.0,
    });
    joint.contacts_enabled = false;
    world.insert_joint(joint).unwrap();
    (world, door)
}

fn base_spec() -> DoorSpec {
    DoorSpec {
        motor_target: 1.2,
        stiffness: 50.0,
        limit_min: -0.1,
        anchor_a_x: 0.2,
    }
}

fn build_chain() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
    let anchor = entity(1);
    world
        .insert_body(
            BodyDesc::new(anchor, BodyKind::Fixed, ColliderShape::ball(0.2)).at([0.0, 3.0, 0.0]),
        )
        .unwrap();
    let mut previous = anchor;
    for i in 0..3u64 {
        let link = entity(2 + i);
        world
            .insert_body(
                BodyDesc::new(link, BodyKind::Dynamic, ColliderShape::ball(0.3)).at([
                    0.3 * (i as f32 + 1.0),
                    3.0 - 0.65 * (i as f32),
                    0.0,
                ]),
            )
            .unwrap();
        let joint = JointDesc::new(previous, link, JointKindSpec::Spherical).anchors(
            if i == 0 { [0.0; 3] } else { [0.0, -0.3, 0.0] },
            [0.0, 0.3, 0.0],
        );
        world.insert_joint(joint).unwrap();
        previous = link;
    }
    world
}

#[test]
fn twin_and_rollback_bit_exact() {
    // Door: twins identical for 1,000 ticks, snapshot at 300 replays exactly.
    let (mut a, door_a) = build_door(&base_spec());
    let (mut b, door_b) = build_door(&base_spec());
    let mut snapshot = None;
    for tick in 0..1000 {
        a.step().unwrap();
        b.step().unwrap();
        if tick == 299 {
            snapshot = Some(a.snapshot().unwrap());
        }
        if tick % 100 == 99 {
            assert_eq!(
                hash(&a),
                hash(&b),
                "door twins diverged at tick {}",
                tick + 1
            );
        }
    }
    let end = hash(&a);
    assert_eq!(end, hash(&b));
    let sin_yaw = sin_yaw_of(a.body_state(door_a).unwrap().rotation);
    assert!(
        sin_yaw > 0.7 && sin_yaw <= 1.0,
        "motor should have opened the door toward 1.2 rad, sin(yaw)={sin_yaw}"
    );
    let _ = door_b;
    a.restore(&snapshot.unwrap()).unwrap();
    for _ in 300..1000 {
        a.step().unwrap();
    }
    assert_eq!(hash(&a), end, "rollback replay diverged");

    // Four-joint chain (anchor + 3 spherical links): twins + rollback.
    let (mut c, mut d) = (build_chain(), build_chain());
    let mut chain_snapshot = None;
    for tick in 0..1000 {
        c.step().unwrap();
        d.step().unwrap();
        if tick == 299 {
            chain_snapshot = Some(c.snapshot().unwrap());
        }
        if tick % 100 == 99 {
            assert_eq!(
                hash(&c),
                hash(&d),
                "chain twins diverged at tick {}",
                tick + 1
            );
        }
    }
    let chain_end = hash(&c);
    c.restore(&chain_snapshot.unwrap()).unwrap();
    for _ in 300..1000 {
        c.step().unwrap();
    }
    assert_eq!(hash(&c), chain_end, "chain rollback diverged");
}

#[test]
fn hash_covers_joint_state() {
    let (base, _) = build_door(&base_spec());
    let base_hash = hash(&base);
    let bump = |value: f32| f32::from_bits(value.to_bits().wrapping_add(1));
    let variants = [
        DoorSpec {
            motor_target: bump(1.2),
            ..base_spec()
        },
        DoorSpec {
            stiffness: bump(50.0),
            ..base_spec()
        },
        DoorSpec {
            limit_min: bump(-0.1),
            ..base_spec()
        },
        DoorSpec {
            anchor_a_x: bump(0.2),
            ..base_spec()
        },
    ];
    for (index, variant) in variants.iter().enumerate() {
        let (world, _) = build_door(variant);
        assert_ne!(hash(&world), base_hash, "joint variant {index} not hashed");
    }
    // A spring joint also changes the hash vs the same bodies unjointed.
    let mut plain = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
    plain
        .insert_body(
            BodyDesc::new(entity(1), BodyKind::Fixed, ColliderShape::ball(0.2)).at([0.0, 2.0, 0.0]),
        )
        .unwrap();
    plain
        .insert_body(
            BodyDesc::new(entity(2), BodyKind::Dynamic, ColliderShape::ball(0.3))
                .at([0.0, 1.0, 0.0]),
        )
        .unwrap();
    let unjointed = hash(&plain);
    plain
        .insert_joint(
            JointDesc::new(
                entity(1),
                entity(2),
                JointKindSpec::Spring {
                    rest_length: 1.0,
                    stiffness: 20.0,
                    damping: 1.0,
                },
            )
            .anchors([0.0, 0.0, 0.0], [0.0, 0.3, 0.0]),
        )
        .unwrap();
    assert_ne!(hash(&plain), unjointed, "spring joint not hashed");
}

#[test]
fn removing_a_jointed_body_prunes_its_joints() {
    // anchor(1) - link(2) - link(3) - link(4); removing link 3 takes both of
    // its joints with it and leaves only (1, 2).
    let mut live = build_chain();
    for _ in 0..30 {
        live.step().unwrap();
    }
    live.remove_body(entity(3)).unwrap();
    assert_eq!(live.joints().len(), 1, "only the (1, 2) joint survives");

    let bytes = live.snapshot().unwrap();
    let mut restored = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
    restored.restore(&bytes).unwrap();
    let mut fork = live.fork_in_memory();
    assert_eq!(restored.joints().len(), 1);
    assert_eq!(hash(&live), hash(&restored), "restore must hash like live");
    assert_eq!(hash(&live), hash(&fork), "fork must hash like live");

    for _ in 0..60 {
        live.step().unwrap();
        restored.step().unwrap();
        fork.step().unwrap();
    }
    assert_eq!(hash(&live), hash(&restored));
    assert_eq!(hash(&live), hash(&fork));
}

#[test]
fn joint_thread_parity() {
    let run = |builder: fn() -> PhysicsWorld| {
        let mut world = builder();
        for _ in 0..1000 {
            world.step().unwrap();
        }
        hash(&world)
    };
    let sequential = run(|| build_door(&base_spec()).0);
    let handles: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                let (mut world, _) = build_door(&base_spec());
                for _ in 0..1000 {
                    world.step().unwrap();
                }
                hash(&world)
            })
        })
        .collect();
    for handle in handles {
        assert_eq!(handle.join().unwrap(), sequential);
    }
}

#[test]
fn compound_body_moves_as_one_and_hashes_every_collider() {
    fn build(with_second: bool) -> (PhysicsWorld, EntityId) {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        world
            .insert_body(
                BodyDesc::new(
                    entity(100),
                    BodyKind::Fixed,
                    ColliderShape::cuboid(10.0, 0.1, 10.0),
                )
                .at([0.0, -0.1, 0.0]),
            )
            .unwrap();
        let body = entity(1);
        let mut colliders = vec![ColliderDesc::new(ColliderShape::ball(0.5)).at([-1.0, 0.0, 0.0])];
        if with_second {
            colliders.push(ColliderDesc::new(ColliderShape::ball(0.5)).at([1.0, 0.0, 0.0]));
        }
        world
            .insert_body(BodyDesc::compound(body, BodyKind::Dynamic, colliders).at([0.0, 3.0, 0.0]))
            .unwrap();
        (world, body)
    }
    let (mut world, body) = build(true);
    // Pre-step direct raycast at the second collider only.
    let hit = world
        .raycast([1.0, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0, true, None)
        .unwrap()
        .expect("second collider raycastable before first step");
    assert_eq!(hit.entity, body);
    for _ in 0..300 {
        world.step().unwrap();
    }
    let rest = world.translation(body).unwrap();
    assert!(
        (rest[1] - 0.5).abs() < 0.05,
        "compound should rest on both balls, y={}",
        rest[1]
    );
    let before = hash(&world);
    let snapshot = world.snapshot().unwrap();
    world.restore(&snapshot).unwrap();
    assert_eq!(hash(&world), before, "compound snapshot round trip");
    let (single, _) = build(false);
    assert_ne!(hash(&single), before, "second collider must be hashed");
    world.remove_body(body).unwrap();
    let hit = world
        .raycast([1.0, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0, true, None)
        .unwrap();
    assert_ne!(
        hit.map(|hit| hit.entity),
        Some(body),
        "removed compound still raycastable"
    );
    // Invalid compound descriptions are errors, not panics.
    let mut bad = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
    assert!(bad
        .insert_body(BodyDesc::compound(
            entity(1),
            BodyKind::Dynamic,
            vec![ColliderDesc::new(ColliderShape::ball(-1.0))],
        ))
        .is_err());
    assert!(bad
        .insert_body(BodyDesc::compound(
            entity(1),
            BodyKind::Dynamic,
            vec![ColliderDesc::new(ColliderShape::ball(0.5)).at([f32::NAN, 0.0, 0.0])],
        ))
        .is_err());
}
