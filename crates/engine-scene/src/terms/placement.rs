//! Placement resolution: deterministic position draws for spawners.
//! Draw order and float operations mirror the hand-written arena exactly
//! (x then z per rejection attempt, `sqrt` comparison for the origin rule,
//! squared comparison for occupied clearance, libm spiral fallback).

use engine_core::DeterministicRng;

use crate::spec::{AvoidTerm, FallbackRadius, FallbackTerm, PlacementTerm};

/// Resolves one placement to a position. For `Rejection` the y component is
/// 0 (the spawner decides y from shape/size draws); for the other terms it
/// is the placed position verbatim. `index` is the entity's index within
/// its spawner (the spiral fallback's per-index angle). `occupied` holds
/// xz points already placed (agent spawns first, then each spawner in
/// build order); the caller appends this placement after resolving.
pub(crate) fn resolve_placement(
    placement: &PlacementTerm,
    rng: &mut DeterministicRng,
    occupied: &[[f32; 2]],
    half: f32,
    index: u32,
) -> [f32; 3] {
    match placement {
        PlacementTerm::Fixed { position } => *position,
        PlacementTerm::UniformBox {
            center,
            half_extents,
        } => [
            rng.range_f32(center[0] - half_extents[0], center[0] + half_extents[0]),
            rng.range_f32(center[1] - half_extents[1], center[1] + half_extents[1]),
            rng.range_f32(center[2] - half_extents[2], center[2] + half_extents[2]),
        ],
        PlacementTerm::Rejection {
            min,
            max,
            avoid,
            attempts,
            fallback,
        } => {
            for _ in 0..*attempts {
                let x = rng.range_f32(min[0], max[0]);
                let z = rng.range_f32(min[1], max[1]);
                let accepted = match avoid {
                    AvoidTerm::OriginDistance { min_distance } => {
                        (x * x + z * z).sqrt() >= *min_distance
                    }
                    AvoidTerm::Occupied { clearance_sq } => occupied.iter().all(|other| {
                        let dx = x - other[0];
                        let dz = z - other[1];
                        dx * dx + dz * dz > *clearance_sq
                    }),
                    AvoidTerm::None => true,
                };
                if accepted {
                    return [x, 0.0, z];
                }
            }
            match fallback {
                FallbackTerm::Spiral {
                    angle_per_index,
                    angle_offset,
                    radius,
                } => {
                    let angle = index as f32 * angle_per_index + angle_offset;
                    let radius = match radius {
                        FallbackRadius::HalfMinus { amount } => half - amount,
                        FallbackRadius::HalfScale { scale } => half * scale,
                    };
                    [libm::cosf(angle) * radius, 0.0, libm::sinf(angle) * radius]
                }
                FallbackTerm::Point { position } => *position,
            }
        }
    }
}
