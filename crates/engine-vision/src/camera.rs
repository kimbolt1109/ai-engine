//! Deterministic pinhole raycast camera.
//!
//! Every pixel is one ray cast against the physics world's colliders. There is
//! no GPU, no windowing and no shader stage: the same `(origin, yaw, pitch)`
//! always produces byte-identical depth, normal and semantic buffers.

use engine_core::EntityId;
use engine_physics::{PhysicsError, PhysicsWorld};

/// Camera failures.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum VisionError {
    #[error(transparent)]
    Physics(#[from] PhysicsError),
    #[error("invalid camera configuration: {0}")]
    Config(String),
}

/// Pinhole camera configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraConfig {
    pub width: usize,
    pub height: usize,
    /// Vertical field of view in degrees.
    pub fov_y_degrees: f32,
    pub max_distance: f32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            width: 64,
            height: 64,
            fov_y_degrees: 60.0,
            max_distance: 50.0,
        }
    }
}

impl CameraConfig {
    fn validate(&self) -> Result<(), VisionError> {
        if self.width == 0 || self.height == 0 {
            return Err(VisionError::Config(
                "camera width and height must be non-zero".to_string(),
            ));
        }
        if self.width > 1_024 || self.height > 1_024 {
            return Err(VisionError::Config(
                "camera dimensions are capped at 1024x1024".to_string(),
            ));
        }
        if !self.fov_y_degrees.is_finite()
            || self.fov_y_degrees <= 1.0
            || self.fov_y_degrees >= 179.0
        {
            return Err(VisionError::Config(
                "fov_y_degrees must be in (1, 179)".to_string(),
            ));
        }
        if !self.max_distance.is_finite() || self.max_distance <= 0.0 {
            return Err(VisionError::Config(
                "max_distance must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

/// Depth, normal and semantic buffers for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct SensorFrame {
    pub width: usize,
    pub height: usize,
    /// Distance along the ray in metres; `max_distance` for a miss.
    pub depth: Vec<f32>,
    /// World-space surface normal, zero for a miss.
    pub normals: Vec<[f32; 3]>,
    /// Semantic class id, 0 for a miss.
    pub semantic: Vec<u16>,
    /// Number of rays that hit geometry.
    pub hits: usize,
}

impl SensorFrame {
    fn new(width: usize, height: usize) -> Self {
        let pixels = width * height;
        Self {
            width,
            height,
            depth: vec![0.0; pixels],
            normals: vec![[0.0; 3]; pixels],
            semantic: vec![0; pixels],
            hits: 0,
        }
    }

    pub fn pixels(&self) -> usize {
        self.width * self.height
    }

    /// Minimum depth over all rays, or infinity when the frame has no rays.
    pub fn min_depth(&self) -> f32 {
        self.depth.iter().copied().fold(f32::INFINITY, f32::min)
    }

    /// Mean depth over all rays.
    pub fn mean_depth(&self) -> f32 {
        if self.depth.is_empty() {
            return 0.0;
        }
        self.depth.iter().sum::<f32>() / self.depth.len() as f32
    }

    /// Fraction of rays that hit geometry.
    pub fn hit_ratio(&self) -> f32 {
        if self.depth.is_empty() {
            return 0.0;
        }
        self.hits as f32 / self.depth.len() as f32
    }
}

/// Pre-allocated raycast camera. Camera space looks down `+Z`; positive pitch
/// looks downward.
pub struct RaycastCamera {
    config: CameraConfig,
    local_rays: Vec<[f32; 3]>,
    frame: SensorFrame,
}

impl RaycastCamera {
    pub fn new(config: CameraConfig) -> Result<Self, VisionError> {
        config.validate()?;
        let mut local_rays = Vec::with_capacity(config.width * config.height);
        let aspect = config.width as f32 / config.height as f32;
        let half_height = libm::tanf(config.fov_y_degrees.to_radians() * 0.5);
        let half_width = half_height * aspect;
        for y in 0..config.height {
            for x in 0..config.width {
                let ndc_x = (2.0 * (x as f32 + 0.5) / config.width as f32 - 1.0) * half_width;
                let ndc_y = (1.0 - 2.0 * (y as f32 + 0.5) / config.height as f32) * half_height;
                local_rays.push([ndc_x, ndc_y, 1.0]);
            }
        }
        Ok(Self {
            config,
            local_rays,
            frame: SensorFrame::new(config.width, config.height),
        })
    }

    pub fn config(&self) -> &CameraConfig {
        &self.config
    }

    pub fn frame(&self) -> &SensorFrame {
        &self.frame
    }

    /// Renders one frame from `origin` with `yaw` around Y and `pitch` around
    /// the camera's local X axis (positive pitch looks down), excluding the
    /// observer entity when supplied.
    pub fn capture(
        &mut self,
        physics: &PhysicsWorld,
        origin: [f32; 3],
        yaw: f32,
        pitch: f32,
        exclude: Option<EntityId>,
    ) -> Result<&SensorFrame, VisionError> {
        if !origin.iter().all(|value| value.is_finite()) {
            return Err(VisionError::Config(
                "camera origin must be finite".to_string(),
            ));
        }
        if !yaw.is_finite() || !pitch.is_finite() {
            return Err(VisionError::Config(
                "camera angles must be finite".to_string(),
            ));
        }
        let (sin_yaw, cos_yaw) = (libm::sinf(yaw), libm::cosf(yaw));
        let (sin_pitch, cos_pitch) = (libm::sinf(pitch), libm::cosf(pitch));
        let max_distance = self.config.max_distance;
        self.frame.hits = 0;

        for (index, local) in self.local_rays.iter().enumerate() {
            let pitched_y = local[1] * cos_pitch - local[2] * sin_pitch;
            let pitched_z = local[1] * sin_pitch + local[2] * cos_pitch;
            let direction = [
                local[0] * cos_yaw + pitched_z * sin_yaw,
                pitched_y,
                -local[0] * sin_yaw + pitched_z * cos_yaw,
            ];
            match physics.raycast(origin, direction, max_distance, true, exclude)? {
                Some(hit) => {
                    self.frame.depth[index] = hit.distance;
                    self.frame.normals[index] = hit.normal;
                    self.frame.semantic[index] = hit.semantic;
                    self.frame.hits += 1;
                }
                None => {
                    self.frame.depth[index] = max_distance;
                    self.frame.normals[index] = [0.0; 3];
                    self.frame.semantic[index] = 0;
                }
            }
        }
        Ok(&self.frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::EntityId;
    use engine_physics::{BodyDesc, BodyKind, ColliderShape};

    fn world() -> (PhysicsWorld, EntityId) {
        let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0]).unwrap();
        let floor = EntityId::from_raw(1).unwrap();
        world
            .insert_body(
                BodyDesc::new(
                    floor,
                    BodyKind::Fixed,
                    ColliderShape::cuboid(20.0, 0.1, 20.0),
                )
                .at([0.0, -0.1, 0.0])
                .with_semantic(1),
            )
            .unwrap();
        let wall = EntityId::from_raw(2).unwrap();
        world
            .insert_body(
                BodyDesc::new(wall, BodyKind::Fixed, ColliderShape::cuboid(0.5, 2.0, 0.5))
                    .at([0.0, 2.0, 5.0])
                    .with_semantic(2),
            )
            .unwrap();
        (world, floor)
    }

    #[test]
    fn camera_config_is_validated() {
        assert!(RaycastCamera::new(CameraConfig {
            width: 0,
            ..CameraConfig::default()
        })
        .is_err());
        assert!(RaycastCamera::new(CameraConfig {
            fov_y_degrees: 200.0,
            ..CameraConfig::default()
        })
        .is_err());
    }

    #[test]
    fn downward_center_ray_hits_the_floor() {
        let (physics, _) = world();
        let mut camera = RaycastCamera::new(CameraConfig {
            width: 16,
            height: 16,
            fov_y_degrees: 60.0,
            max_distance: 50.0,
        })
        .unwrap();
        let frame = camera
            .capture(
                &physics,
                [0.0, 1.0, 0.0],
                0.0,
                std::f32::consts::FRAC_PI_2,
                None,
            )
            .unwrap();
        let center = (frame.height / 2) * frame.width + frame.width / 2;
        assert!((frame.depth[center] - 1.0).abs() < 0.05);
        assert_eq!(frame.semantic[center], 1);
        assert!(frame.hits > 0);
        assert!(frame.depth.iter().all(|value| value.is_finite()));
        assert!(frame.normals[center][1] > 0.9);
    }

    #[test]
    fn capture_is_byte_exact_across_runs() {
        let (physics, _) = world();
        let config = CameraConfig {
            width: 24,
            height: 18,
            fov_y_degrees: 75.0,
            max_distance: 30.0,
        };
        let mut first = RaycastCamera::new(config).unwrap();
        let mut second = RaycastCamera::new(config).unwrap();
        let a = first
            .capture(&physics, [0.5, 1.5, 0.5], 0.3, 0.2, None)
            .unwrap()
            .clone();
        let b = second
            .capture(&physics, [0.5, 1.5, 0.5], 0.3, 0.2, None)
            .unwrap()
            .clone();
        assert_eq!(a, b);
        assert_eq!(a.depth.len(), 24 * 18);
    }

    #[test]
    fn look_forward_sees_the_wall() {
        let (physics, _) = world();
        let mut camera = RaycastCamera::new(CameraConfig {
            width: 32,
            height: 32,
            fov_y_degrees: 60.0,
            max_distance: 50.0,
        })
        .unwrap();
        let frame = camera
            .capture(&physics, [0.0, 1.0, 0.0], 0.0, 0.0, None)
            .unwrap();
        let center = (frame.height / 2) * frame.width + frame.width / 2;
        assert_eq!(frame.semantic[center], 2);
        assert!((frame.depth[center] - 4.5).abs() < 0.2);
    }
}
