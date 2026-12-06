#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! Optional deterministic CPU raycast vision sensors.
//!
//! Everything here is feature gated behind `vision-cpu` so the default build
//! carries no sensor code at all. `VISION_CPU_ENABLED` lets server code decide
//! at runtime whether the feature was compiled in.

/// Whether the `vision-cpu` feature is compiled into this build.
pub const VISION_CPU_ENABLED: bool = cfg!(feature = "vision-cpu");

/// Deterministic pinhole raycast camera.
#[cfg(feature = "vision-cpu")]
pub mod camera;

#[cfg(feature = "vision-cpu")]
pub use camera::{CameraConfig, RaycastCamera, SensorFrame, VisionError};
