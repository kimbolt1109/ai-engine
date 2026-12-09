//! Scene construction from a validated spec (stage 2).
//!
//! Build order is the parity contract: room (floor, walls), agents in spec
//! order, then spawners in list order — entity allocation, Rapier insertion
//! and RNG draws follow exactly that sequence, mirroring `PhysicsArena`'s
//! hand-written build (including its rejection-sampling fallbacks via
//! `terms::placement`).

use engine_core::{EnvError, World};
use engine_envs::arena::{Agent as ArenaAgent, DistanceState, Goal as ArenaGoal, Obstacle};
use engine_envs::describe::{Role, RoleKind};
use engine_physics::{BodyDesc, BodyKind, ColliderShape};

use crate::env::SceneEnv;
use crate::spec::{PlacementTerm, RewardTerm, RoleSpec, SceneSpec, ShapeSpec, SizeRandom};
use crate::terms::{horizontal_distance, placement::resolve_placement};

fn physics_error(error: engine_physics::PhysicsError) -> EnvError {
    engine_envs::core::physics_error(error)
}

/// Registers the component set for `spec` (see `SceneEnv::new`).
pub(crate) fn fresh_world_for(spec: &SceneSpec) -> World {
    engine_envs::core::fresh_world_with(|world| {
        world.register::<ArenaAgent>();
        world.register::<ArenaGoal>();
        world.register::<Obstacle>();
        world.register::<DistanceState>();
        if spec
            .spawners
            .iter()
            .any(|spawner| spawner.role == RoleSpec::Resource)
        {
            world.register::<engine_envs::forage::ResourceTag>();
        }
        if spec
            .spawners
            .iter()
            .any(|spawner| spawner.role == RoleSpec::DropSite)
        {
            world.register::<engine_envs::forage::DropSite>();
        }
    })
}

fn role_kind(role: RoleSpec) -> RoleKind {
    match role {
        RoleSpec::Floor => RoleKind::Floor,
        RoleSpec::Wall => RoleKind::Wall,
        RoleSpec::Obstacle => RoleKind::Obstacle,
        RoleSpec::Agent => RoleKind::Agent,
        RoleSpec::Goal => RoleKind::Goal,
        RoleSpec::Resource => RoleKind::Resource,
        RoleSpec::DropSite => RoleKind::DropSite,
        RoleSpec::TeamScore => RoleKind::TeamScore,
    }
}

fn shape_to_collider(shape: &ShapeSpec) -> ColliderShape {
    match shape {
        ShapeSpec::Cuboid { half_extents } => {
            ColliderShape::cuboid(half_extents[0], half_extents[1], half_extents[2])
        }
        ShapeSpec::Ball { radius } => ColliderShape::ball(*radius),
        ShapeSpec::CapsuleY {
            half_height,
            radius,
        } => ColliderShape::capsule_y(*half_height, *radius),
    }
}

/// Centre height for a rejection-placed body of `shape` (the arena's agent
/// formula for capsules, the collider half-extent otherwise).
fn shape_centre_y(shape: &ShapeSpec) -> f32 {
    match shape {
        ShapeSpec::Cuboid { half_extents } => half_extents[1],
        ShapeSpec::Ball { radius } => *radius,
        ShapeSpec::CapsuleY {
            half_height,
            radius,
        } => half_height + radius + 0.05,
    }
}

/// Builds the whole scene into the env's fresh core (called by reset).
pub(crate) fn build_scene(env: &mut SceneEnv) -> Result<(), EnvError> {
    let spec = env.spec.clone();
    let half = spec.room.half_extent;
    {
        let core = &mut env.core;
        engine_envs::core::build_room(
            &mut core.world,
            &mut core.physics,
            half,
            spec.room.wall_height,
            spec.room.wall_thickness,
        )?;
    }
    let mut occupied: Vec<[f32; 2]> = Vec::new();

    // Agents, in spec order.
    for index in 0..env.spec.agents.len() {
        let agent_spec = env.spec.agents[index].clone();
        if index > u8::MAX as usize {
            return Err(EnvError::Config("too many agents".to_string()));
        }
        let entity = env.core.world.spawn();
        env.core.world.insert(entity, Role(RoleKind::Agent))?;
        env.core
            .world
            .insert(entity, ArenaAgent { index: index as u8 })?;
        let placed = resolve_placement(
            &agent_spec.spawn,
            &mut env.core.rng,
            &occupied,
            half,
            index as u32,
        );
        let position = if matches!(agent_spec.spawn, PlacementTerm::Rejection { .. }) {
            [placed[0], shape_centre_y(&agent_spec.shape), placed[2]]
        } else {
            placed
        };
        occupied.push([position[0], position[2]]);
        let mut desc = BodyDesc::new(
            entity,
            BodyKind::Dynamic,
            shape_to_collider(&agent_spec.shape),
        )
        .at(position)
        .with_damping(agent_spec.damping[0], agent_spec.damping[1])
        .with_friction(agent_spec.friction)
        .with_semantic(agent_spec.semantic);
        desc.lock_rotation_xz = agent_spec.lock_rotation_xz;
        env.core.physics.insert_body(desc).map_err(physics_error)?;
        env.agents.push(entity);
        env.role_entities.push((RoleSpec::Agent, entity));
    }

    // Spawners, in list order. Total spawns are bounded so a spec that
    // passes validation cannot make a reset run unbounded (the mutation
    // fuzz relies on build either succeeding finitely or erroring).
    for spawner_index in 0..env.spec.spawners.len() {
        let spawner = env.spec.spawners[spawner_index].clone();
        if env.role_entities.len() + spawner.count as usize > 100_000 {
            return Err(EnvError::Config(
                "scene spawns more than 100000 entities".to_string(),
            ));
        }
        if matches!(
            spawner.role,
            RoleSpec::Floor | RoleSpec::Wall | RoleSpec::TeamScore
        ) {
            return Err(EnvError::Config(format!(
                "spawner `{}`: role {:?} is built by the room, not a spawner",
                spawner.name, spawner.role
            )));
        }
        if spawner.count > 256 && spawner.role == RoleSpec::Resource {
            return Err(EnvError::Config(format!(
                "spawner `{}`: resource count above 256",
                spawner.name
            )));
        }
        for index in 0..spawner.count {
            let placed = resolve_placement(
                &spawner.placement,
                &mut env.core.rng,
                &occupied,
                half,
                index,
            );
            // Size draws happen after placement, in term order.
            let (shape, size_y): (Option<ColliderShape>, Option<f32>) = match &spawner.size_random {
                Some(SizeRandom::CuboidHalfExtents { min, max }) => {
                    let hx = env.core.rng.range_f32(min[0], max[0]);
                    let hy = env.core.rng.range_f32(min[1], max[1]);
                    let hz = env.core.rng.range_f32(min[2], max[2]);
                    (Some(ColliderShape::cuboid(hx, hy, hz)), Some(hy))
                }
                Some(SizeRandom::BallRadius {
                    radius_min,
                    radius_max,
                    height_min,
                    height_max,
                }) => {
                    let radius = env.core.rng.range_f32(*radius_min, *radius_max);
                    let height = env.core.rng.range_f32(*height_min, *height_max);
                    (Some(ColliderShape::ball(radius)), Some(height))
                }
                None => (spawner.shape.as_ref().map(shape_to_collider), None),
            };
            let position = if matches!(spawner.placement, PlacementTerm::Rejection { .. }) {
                let y = match (size_y, &spawner.shape) {
                    (Some(y), _) => y,
                    (None, Some(shape)) => shape_centre_y(shape),
                    (None, None) => 0.0,
                };
                [placed[0], y, placed[2]]
            } else {
                placed
            };
            occupied.push([position[0], position[2]]);
            let entity = env.core.world.spawn();
            env.core
                .world
                .insert(entity, Role(role_kind(spawner.role)))?;
            match spawner.role {
                RoleSpec::Goal => {
                    env.core.world.insert(
                        entity,
                        ArenaGoal {
                            position,
                            radius: spawner.marker_radius.unwrap_or(0.0),
                        },
                    )?;
                }
                RoleSpec::DropSite => {
                    env.core.world.insert(
                        entity,
                        engine_envs::forage::DropSite {
                            position: [position[0], position[2]],
                            radius: spawner.marker_radius.unwrap_or(0.0),
                        },
                    )?;
                }
                RoleSpec::Obstacle => {
                    let dynamic = matches!(
                        spawner.body.map(|body| body.kind),
                        Some(crate::spec::BodyKindSpec::Dynamic)
                    );
                    env.core.world.insert(entity, Obstacle { dynamic })?;
                }
                RoleSpec::Resource => {
                    env.core.world.insert(
                        entity,
                        engine_envs::forage::ResourceTag { index: index as u8 },
                    )?;
                }
                RoleSpec::Agent => {
                    env.core.world.insert(
                        entity,
                        ArenaAgent {
                            index: env.agents.len() as u8,
                        },
                    )?;
                }
                // Rejected at the top of the spawner loop.
                RoleSpec::Floor | RoleSpec::Wall | RoleSpec::TeamScore => {}
            }
            if let Some(body) = &spawner.body {
                let shape = shape.ok_or_else(|| {
                    EnvError::Config(format!(
                        "spawner `{}`: body without shape or size_random",
                        spawner.name
                    ))
                })?;
                let mut desc = BodyDesc::new(
                    entity,
                    match body.kind {
                        crate::spec::BodyKindSpec::Fixed => BodyKind::Fixed,
                        crate::spec::BodyKindSpec::Dynamic => BodyKind::Dynamic,
                    },
                    shape,
                )
                .at(position)
                .with_friction(body.friction)
                .with_damping(body.damping[0], body.damping[1])
                .with_semantic(body.semantic);
                desc.restitution = body.restitution;
                desc.density = body.density;
                desc.lock_rotation_xz = body.lock_rotation_xz;
                env.core.physics.insert_body(desc).map_err(physics_error)?;
            }
            env.role_entities.push((spawner.role, entity));
        }
    }

    // DistanceState for the first DistancePotential term (arena parity:
    // inserted after all spawns, previous = current horizontal distance).
    if let Some(target_role) = env.spec.rewards.iter().find_map(|term| match term {
        RewardTerm::DistancePotential { target_role, .. } => Some(*target_role),
        _ => None,
    }) {
        let target = env
            .first_of_role(target_role)
            .ok_or_else(|| EnvError::BadState("reward target role not built".to_string()))?;
        let target_pos = env
            .entity_position(target)
            .ok_or_else(|| EnvError::BadState("reward target has no position".to_string()))?;
        let agents = env.agents.clone();
        for agent in agents {
            let pos = env
                .core
                .physics
                .translation(agent)
                .ok_or_else(|| EnvError::BadState("agent body missing".to_string()))?;
            env.core.world.insert(
                agent,
                DistanceState {
                    previous: horizontal_distance(pos, target_pos),
                },
            )?;
        }
    }
    Ok(())
}
