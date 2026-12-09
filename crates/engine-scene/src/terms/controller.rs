//! Controller terms: one action slice -> one force + torque for one tick.
//! Arithmetic order mirrors the arena's hand-written controller exactly
//! (`forward * a0 * F + right * a1 * S` with the same association).

use engine_physics::BodyState;

use super::{forward_from_yaw, right_from_yaw, yaw_from_rotation};
use crate::spec::ControllerTerm;

/// Computes `(force, torque)` for `action` (length 3, already sanitised
/// against the action spec) given the agent's current body state.
pub(crate) fn apply_controller(
    controller: &ControllerTerm,
    state: &BodyState,
    action: &[f32],
) -> ([f32; 3], [f32; 3]) {
    match controller {
        ControllerTerm::YawForce {
            forward_force,
            strafe_force,
            yaw_torque,
        } => {
            let yaw = yaw_from_rotation(state.rotation);
            let forward = forward_from_yaw(yaw);
            let right = right_from_yaw(yaw);
            let force = [
                forward[0] * action[0] * forward_force + right[0] * action[1] * strafe_force,
                0.0,
                forward[2] * action[0] * forward_force + right[2] * action[1] * strafe_force,
            ];
            (force, [0.0, action[2] * *yaw_torque, 0.0])
        }
        ControllerTerm::DirectForce { scale, yaw_torque } => (
            [action[0] * scale, 0.0, action[1] * scale],
            [0.0, action[2] * *yaw_torque, 0.0],
        ),
    }
}
