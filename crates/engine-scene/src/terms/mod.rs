//! Closed term implementations: placement, controllers, observations.
//! Each submodule mirrors the corresponding hand-written arena mechanics
//! operation for operation (see the per-file docs).

pub(crate) mod controller;
pub(crate) mod observation;
pub(crate) mod placement;

/// Yaw of a body's +Z axis (mirrors `engine_envs::util::yaw_from_rotation`).
pub(crate) fn yaw_from_rotation(rotation: [f32; 4]) -> f32 {
    let [x, y, z, w] = rotation;
    let forward_x = 2.0 * (x * z + w * y);
    let forward_z = 1.0 - 2.0 * (x * x + y * y);
    libm::atan2f(forward_x, forward_z)
}

/// Forward unit vector for a yaw (mirrors `engine_envs::util`).
pub(crate) fn forward_from_yaw(yaw: f32) -> [f32; 3] {
    [libm::sinf(yaw), 0.0, libm::cosf(yaw)]
}

/// Right unit vector for a yaw (mirrors `engine_envs::util`).
pub(crate) fn right_from_yaw(yaw: f32) -> [f32; 3] {
    [libm::cosf(yaw), 0.0, -libm::sinf(yaw)]
}

/// Horizontal (xz) distance (mirrors `engine_envs::util::horizontal_distance`).
pub(crate) fn horizontal_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dz = a[2] - b[2];
    (dx * dx + dz * dz).sqrt()
}
