//! Canonical spec encoding and hash (P4-M1's D16 groundwork).
//!
//! The spec hash covers every field of the spec in declaration order —
//! strings, floats (canonical `f32` bytes), integers, booleans, option
//! presence and enum discriminants (declaration order). Stage 2 mixes this
//! hash into the world hash (via `SimCore`'s config hash) and embeds the
//! spec bytes in snapshots, so any numeric leaf change — even 1 ULP —
//! changes the reset world hash (`every_numeric_leaf_is_hashed`).

use engine_core::{CanonicalHasher, CanonicalWriter, WorldHash};

use crate::spec::{
    AgentSpec, AvoidTerm, AxisSpec, BodySpec, ControllerTerm, FallbackRadius, FallbackTerm,
    ObservationTerm, PlacementTerm, RewardTerm, RoleSpec, RoomSpec, SceneSpec, ShapeSpec,
    SizeRandom, SpawnerSpec, TerminationTerm,
};

fn write_shape(writer: &mut CanonicalWriter, shape: &ShapeSpec) {
    match shape {
        ShapeSpec::Cuboid { half_extents } => {
            writer.write_u8(0);
            for value in half_extents {
                writer.write_f32(*value);
            }
        }
        ShapeSpec::Ball { radius } => {
            writer.write_u8(1);
            writer.write_f32(*radius);
        }
        ShapeSpec::CapsuleY {
            half_height,
            radius,
        } => {
            writer.write_u8(2);
            writer.write_f32(*half_height);
            writer.write_f32(*radius);
        }
    }
}

fn write_placement(writer: &mut CanonicalWriter, placement: &PlacementTerm) {
    match placement {
        PlacementTerm::Fixed { position } => {
            writer.write_u8(0);
            for value in position {
                writer.write_f32(*value);
            }
        }
        PlacementTerm::UniformBox {
            center,
            half_extents,
        } => {
            writer.write_u8(1);
            for value in center.iter().chain(half_extents.iter()) {
                writer.write_f32(*value);
            }
        }
        PlacementTerm::Rejection {
            min,
            max,
            avoid,
            attempts,
            fallback,
        } => {
            writer.write_u8(2);
            for value in min.iter().chain(max.iter()) {
                writer.write_f32(*value);
            }
            match avoid {
                AvoidTerm::OriginDistance { min_distance } => {
                    writer.write_u8(0);
                    writer.write_f32(*min_distance);
                }
                AvoidTerm::Occupied { clearance_sq } => {
                    writer.write_u8(1);
                    writer.write_f32(*clearance_sq);
                }
                AvoidTerm::None => writer.write_u8(2),
            }
            writer.write_u32(*attempts);
            match fallback {
                FallbackTerm::Spiral {
                    angle_per_index,
                    angle_offset,
                    radius,
                } => {
                    writer.write_u8(0);
                    writer.write_f32(*angle_per_index);
                    writer.write_f32(*angle_offset);
                    match radius {
                        FallbackRadius::HalfMinus { amount } => {
                            writer.write_u8(0);
                            writer.write_f32(*amount);
                        }
                        FallbackRadius::HalfScale { scale } => {
                            writer.write_u8(1);
                            writer.write_f32(*scale);
                        }
                    }
                }
                FallbackTerm::Point { position } => {
                    writer.write_u8(1);
                    for value in position {
                        writer.write_f32(*value);
                    }
                }
            }
        }
    }
}

fn write_role(writer: &mut CanonicalWriter, role: RoleSpec) {
    writer.write_u8(match role {
        RoleSpec::Floor => 0,
        RoleSpec::Wall => 1,
        RoleSpec::Obstacle => 2,
        RoleSpec::Agent => 3,
        RoleSpec::Goal => 4,
        RoleSpec::Resource => 5,
        RoleSpec::DropSite => 6,
        RoleSpec::TeamScore => 7,
    });
}

fn write_body(writer: &mut CanonicalWriter, body: &BodySpec) {
    writer.write_u8(match body.kind {
        crate::spec::BodyKindSpec::Fixed => 0,
        crate::spec::BodyKindSpec::Dynamic => 1,
    });
    writer.write_f32(body.friction);
    writer.write_f32(body.restitution);
    writer.write_f32(body.density);
    for value in &body.damping {
        writer.write_f32(*value);
    }
    writer.write_u16(body.semantic);
    writer.write_bool(body.lock_rotation_xz);
}

fn write_spawner(writer: &mut CanonicalWriter, spawner: &SpawnerSpec) {
    writer.write_str(&spawner.name);
    write_role(writer, spawner.role);
    match &spawner.shape {
        Some(shape) => {
            writer.write_bool(true);
            write_shape(writer, shape);
        }
        None => writer.write_bool(false),
    }
    match &spawner.body {
        Some(body) => {
            writer.write_bool(true);
            write_body(writer, body);
        }
        None => writer.write_bool(false),
    }
    write_placement(writer, &spawner.placement);
    writer.write_u32(spawner.count);
    match &spawner.size_random {
        Some(SizeRandom::CuboidHalfExtents { min, max }) => {
            writer.write_u8(0);
            for value in min.iter().chain(max.iter()) {
                writer.write_f32(*value);
            }
        }
        Some(SizeRandom::BallRadius {
            radius_min,
            radius_max,
            height_min,
            height_max,
        }) => {
            writer.write_u8(1);
            writer.write_f32(*radius_min);
            writer.write_f32(*radius_max);
            writer.write_f32(*height_min);
            writer.write_f32(*height_max);
        }
        None => writer.write_u8(2),
    }
    match spawner.marker_radius {
        Some(radius) => {
            writer.write_bool(true);
            writer.write_f32(radius);
        }
        None => writer.write_bool(false),
    }
}

/// Deterministic byte encoding of the whole spec (see module docs).
pub fn canonical_bytes(spec: &SceneSpec) -> Vec<u8> {
    let mut writer = CanonicalWriter::new();
    writer.write_str(&spec.format);
    writer.write_str(&spec.name);
    writer.write_f32(spec.dt);
    for value in &spec.gravity {
        writer.write_f32(*value);
    }
    let RoomSpec {
        half_extent,
        wall_height,
        wall_thickness,
    } = &spec.room;
    writer.write_f32(*half_extent);
    writer.write_f32(*wall_height);
    writer.write_f32(*wall_thickness);

    writer.write_u64(spec.agents.len() as u64);
    for agent in &spec.agents {
        let AgentSpec {
            shape,
            spawn,
            controller,
            semantic,
            friction,
            damping,
            lock_rotation_xz,
        } = agent;
        write_shape(&mut writer, shape);
        write_placement(&mut writer, spawn);
        match controller {
            ControllerTerm::YawForce {
                forward_force,
                strafe_force,
                yaw_torque,
            } => {
                writer.write_u8(0);
                writer.write_f32(*forward_force);
                writer.write_f32(*strafe_force);
                writer.write_f32(*yaw_torque);
            }
            ControllerTerm::DirectForce { scale, yaw_torque } => {
                writer.write_u8(1);
                writer.write_f32(*scale);
                writer.write_f32(*yaw_torque);
            }
        }
        writer.write_u16(*semantic);
        writer.write_f32(*friction);
        for value in damping {
            writer.write_f32(*value);
        }
        writer.write_bool(*lock_rotation_xz);
    }

    writer.write_u64(spec.spawners.len() as u64);
    for spawner in &spec.spawners {
        write_spawner(&mut writer, spawner);
    }

    writer.write_u64(spec.observations.len() as u64);
    for term in &spec.observations {
        match term {
            ObservationTerm::LidarRings {
                rays,
                max_distance,
                ring_elevation_step,
                origin_height_offset,
            } => {
                writer.write_u8(0);
                writer.write_u32(*rays);
                writer.write_f32(*max_distance);
                writer.write_f32(*ring_elevation_step);
                writer.write_f32(*origin_height_offset);
            }
            ObservationTerm::EgoPose => writer.write_u8(1),
            ObservationTerm::Linvel => writer.write_u8(2),
            ObservationTerm::YawSincos => writer.write_u8(3),
            ObservationTerm::AngvelAxis { axis } => {
                writer.write_u8(4);
                writer.write_u8(match axis {
                    AxisSpec::X => 0,
                    AxisSpec::Y => 1,
                    AxisSpec::Z => 2,
                });
            }
            ObservationTerm::RelativeVector { target_role } => {
                writer.write_u8(5);
                write_role(&mut writer, *target_role);
            }
        }
    }

    writer.write_u64(spec.rewards.len() as u64);
    for term in &spec.rewards {
        match term {
            RewardTerm::DistancePotential { target_role, scale } => {
                writer.write_u8(0);
                write_role(&mut writer, *target_role);
                writer.write_f32(*scale);
            }
            RewardTerm::PerTick { reward } => {
                writer.write_u8(1);
                writer.write_f32(*reward);
            }
            RewardTerm::ContactPenalty { amount } => {
                writer.write_u8(2);
                writer.write_f32(*amount);
            }
            RewardTerm::ReachBonus { amount } => {
                writer.write_u8(3);
                writer.write_f32(*amount);
            }
        }
    }

    writer.write_u64(spec.terminations.len() as u64);
    for term in &spec.terminations {
        match term {
            TerminationTerm::WithinDistance {
                target_role,
                margin,
            } => {
                writer.write_u8(0);
                write_role(&mut writer, *target_role);
                writer.write_f32(*margin);
            }
            TerminationTerm::TickLimit { ticks } => {
                writer.write_u8(1);
                writer.write_u64(*ticks);
            }
            TerminationTerm::BelowHeight { height } => {
                writer.write_u8(2);
                writer.write_f32(*height);
            }
        }
    }

    writer.into_bytes()
}

/// BLAKE3 world-hash-form digest of the canonical spec bytes.
pub fn spec_hash(spec: &SceneSpec) -> WorldHash {
    let mut hasher = CanonicalHasher::new();
    hasher.write_bytes(&canonical_bytes(spec));
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn collect_numbers(value: &Value, path: String, out: &mut Vec<String>) {
        match value {
            Value::Number(_) => out.push(path),
            Value::Object(map) => {
                for (key, child) in map {
                    collect_numbers(child, format!("{path}/{key}"), out);
                }
            }
            Value::Array(items) => {
                for (index, child) in items.iter().enumerate() {
                    collect_numbers(child, format!("{path}/{index}"), out);
                }
            }
            _ => {}
        }
    }

    fn slot<'a>(root: &'a mut Value, pointer: &str) -> &'a mut Value {
        let mut cursor = root;
        for part in pointer
            .trim_start_matches('/')
            .split('/')
            .filter(|p| !p.is_empty())
        {
            cursor = match cursor {
                Value::Object(map) => map.get_mut(part).expect("key"),
                Value::Array(items) => &mut items[part.parse::<usize>().expect("index")],
                _ => panic!("bad pointer {pointer}"),
            };
        }
        cursor
    }

    #[test]
    fn every_numeric_leaf_is_hashed() {
        let spec = crate::spec::tests::arena_spec();
        let base_hash = spec_hash(&spec);
        let value = serde_json::to_value(&spec).expect("value");
        let mut leaves = Vec::new();
        collect_numbers(&value, String::new(), &mut leaves);
        assert!(leaves.len() >= 40, "only {} numeric leaves", leaves.len());
        for pointer in &leaves {
            let mut mutated = value.clone();
            {
                let leaf = slot(&mut mutated, pointer);
                let bumped = match leaf.as_u64() {
                    Some(number) => serde_json::json!(number + 1),
                    None => {
                        let number = leaf.as_f64().expect("number") as f32;
                        serde_json::json!(f64::from(f32::from_bits(
                            number.to_bits().wrapping_add(1)
                        )))
                    }
                };
                *leaf = bumped;
            }
            let mutated_spec: SceneSpec = serde_json::from_value(mutated)
                .unwrap_or_else(|error| panic!("{pointer}: {error}"));
            assert_ne!(
                spec_hash(&mutated_spec),
                base_hash,
                "numeric leaf {pointer} is not hashed"
            );
        }
        println!("every_numeric_leaf_is_hashed leaves={}", leaves.len());
    }

    #[test]
    fn canonical_bytes_are_deterministic_and_sensitive() {
        let spec = crate::spec::tests::arena_spec();
        assert_eq!(canonical_bytes(&spec), canonical_bytes(&spec));
        let mut renamed = spec.clone();
        renamed.name = "physics_arena_3d_v2".into();
        assert_ne!(spec_hash(&renamed), spec_hash(&spec));
    }
}
