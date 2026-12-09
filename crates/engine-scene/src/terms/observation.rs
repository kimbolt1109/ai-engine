//! Observation term builders: lidar direction fan (arena-identical math),
//! observation/action spec construction from the term list.

use engine_core::{ActionSpec, EnvError, FieldSpec, ObservationSpec};

use crate::spec::{ControllerTerm, ObservationTerm, SceneSpec};

/// The arena lidar fan: two rings (half the rays each), ring elevation
/// `ring * ring_elevation_step`, rebuilt from the current yaw every call.
pub(crate) fn lidar_dirs(rays: u32, yaw: f32, ring_elevation_step: f32, out: &mut Vec<[f32; 3]>) {
    let rays = rays as usize;
    let per_ring = rays / 2;
    out.clear();
    for index in 0..rays {
        let ring = index / per_ring;
        let slot = index % per_ring;
        let angle = yaw + slot as f32 * (std::f32::consts::TAU / per_ring as f32);
        let elevation = ring as f32 * ring_elevation_step;
        let (sin_elevation, cos_elevation) = (libm::sinf(elevation), libm::cosf(elevation));
        out.push([
            libm::sinf(angle) * cos_elevation,
            sin_elevation,
            libm::cosf(angle) * cos_elevation,
        ]);
    }
}

/// Observation spec whose fields follow the observation terms in order
/// (arena labels for the arena terms).
pub(crate) fn observation_spec_for(spec: &SceneSpec) -> Result<ObservationSpec, EnvError> {
    let mut fields = Vec::with_capacity(spec.observations.len());
    for term in &spec.observations {
        fields.push(match term {
            ObservationTerm::LidarRings { rays, .. } => FieldSpec::new("lidar", *rays as usize)
                .bounded(0.0, 1.0)
                .unit("frac"),
            ObservationTerm::EgoPose => FieldSpec::new("ego", 9).unit("mixed").labeled(&[
                "x_frac",
                "y_m",
                "z_frac",
                "vx_mps",
                "vy_mps",
                "vz_mps",
                "sin_yaw",
                "cos_yaw",
                "yaw_rate_rps",
            ]),
            ObservationTerm::Linvel => FieldSpec::new("linvel", 3)
                .unit("mps")
                .labeled(&["vx", "vy", "vz"]),
            ObservationTerm::YawSincos => FieldSpec::new("yaw", 2)
                .bounded(-1.0, 1.0)
                .unit("ratio")
                .labeled(&["sin_yaw", "cos_yaw"]),
            ObservationTerm::AngvelAxis { .. } => FieldSpec::new("angvel", 1)
                .unit("rad/s")
                .labeled(&["angvel"]),
            ObservationTerm::RelativeVector { .. } => FieldSpec::new("target", 4)
                .unit("frac")
                .labeled(&["dx", "dy", "dz", "dist"]),
        });
    }
    ObservationSpec::from_fields(fields)
}

/// Action spec: three action slots per agent, labelled by its controller.
pub(crate) fn action_spec_for(spec: &SceneSpec) -> Result<ActionSpec, EnvError> {
    let mut names = Vec::new();
    let mut units = Vec::new();
    for agent in &spec.agents {
        match &agent.controller {
            ControllerTerm::YawForce {
                forward_force,
                strafe_force,
                yaw_torque,
            } => {
                names.extend(["forward", "strafe", "yaw"]);
                units.push(format!("frac of {forward_force} N"));
                units.push(format!("frac of {strafe_force} N"));
                units.push(format!("frac of {yaw_torque} N*m"));
            }
            ControllerTerm::DirectForce { scale, yaw_torque } => {
                names.extend(["x", "z", "yaw"]);
                units.push(format!("frac of {scale} N"));
                units.push(format!("frac of {scale} N"));
                units.push(format!("frac of {yaw_torque} N*m"));
            }
        }
    }
    ActionSpec::symmetric(3 * spec.agents.len(), 1.0)
        .labeled(names.iter().map(|name| name.to_string()).collect(), units)
}
