//! Observation and action space descriptions.

use serde::{Deserialize, Serialize};

use crate::error::EnvError;

/// One named slice of a flat observation vector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldSpec {
    pub name: String,
    pub offset: usize,
    pub len: usize,
}

/// Layout of a flat `Vec<f32>` observation.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ObservationSpec {
    pub dim: usize,
    pub fields: Vec<FieldSpec>,
}

impl ObservationSpec {
    /// Builds a spec from `(field_name, length)` pairs, assigning offsets.
    pub fn new(fields: &[(&str, usize)]) -> Self {
        let mut offset = 0;
        let mut specs = Vec::with_capacity(fields.len());
        for (name, len) in fields {
            specs.push(FieldSpec {
                name: (*name).to_string(),
                offset,
                len: *len,
            });
            offset += *len;
        }
        Self {
            dim: offset,
            fields: specs,
        }
    }

    /// Byte size of one observation when stored as `f32`.
    pub fn byte_len(&self) -> usize {
        self.dim * core::mem::size_of::<f32>()
    }

    /// Panics in tests if the descriptor and a produced observation disagree.
    pub fn validate(&self, observation: &[f32]) -> Result<(), EnvError> {
        if observation.len() != self.dim {
            return Err(EnvError::BadState(format!(
                "observation length {} does not match spec dim {}",
                observation.len(),
                self.dim
            )));
        }
        Ok(())
    }
}

/// Continuous action bounds for a flat action vector.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct ActionSpec {
    pub dim: usize,
    pub low: Vec<f32>,
    pub high: Vec<f32>,
}

impl ActionSpec {
    /// Symmetric bounds `[-limit, +limit]` for every dimension.
    pub fn symmetric(dim: usize, limit: f32) -> Self {
        Self {
            dim,
            low: vec![-limit; dim],
            high: vec![limit; dim],
        }
    }

    /// Copies `source` into `target`, validating every value and clamping it to
    /// the declared bounds. `target` must be at least `dim` long.
    pub fn sanitize_into(&self, source: &[f32], target: &mut [f32]) -> Result<(), EnvError> {
        if source.len() != self.dim {
            return Err(EnvError::ActionShape {
                expected: self.dim,
                got: source.len(),
            });
        }
        if target.len() < self.dim {
            return Err(EnvError::BadState(format!(
                "scratch action buffer has {} slots, need {}",
                target.len(),
                self.dim
            )));
        }
        for (index, value) in source.iter().enumerate() {
            if !value.is_finite() {
                return Err(EnvError::NonFiniteAction { index });
            }
            let low = self.low.get(index).copied().unwrap_or(f32::NEG_INFINITY);
            let high = self.high.get(index).copied().unwrap_or(f32::INFINITY);
            target[index] = value.clamp(low, high);
        }
        Ok(())
    }
}

/// Anything that describes a flat action vector.
pub trait ActionSpace {
    fn dim(&self) -> usize;
    fn sanitize_into(&self, source: &[f32], target: &mut [f32]) -> Result<(), EnvError>;
}

impl ActionSpace for ActionSpec {
    fn dim(&self) -> usize {
        self.dim
    }

    fn sanitize_into(&self, source: &[f32], target: &mut [f32]) -> Result<(), EnvError> {
        ActionSpec::sanitize_into(self, source, target)
    }
}

/// Anything that describes a flat observation vector.
pub trait ObservationSpace {
    fn dim(&self) -> usize;
}

impl ObservationSpace for ObservationSpec {
    fn dim(&self) -> usize {
        self.dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_offsets_are_contiguous() {
        let spec = ObservationSpec::new(&[("ego", 9), ("lidar", 16), ("target", 3)]);
        assert_eq!(spec.dim, 28);
        assert_eq!(spec.fields[1].offset, 9);
        assert_eq!(spec.fields[2].offset, 25);
        assert_eq!(spec.byte_len(), 112);
    }

    #[test]
    fn action_sanitize_clamps_and_rejects_nan() {
        let spec = ActionSpec::symmetric(3, 1.0);
        let mut out = [0.0f32; 3];
        spec.sanitize_into(&[2.0, -3.0, 0.5], &mut out).unwrap();
        assert_eq!(out, [1.0, -1.0, 0.5]);
        assert!(matches!(
            spec.sanitize_into(&[0.0, f32::NAN, 0.0], &mut out),
            Err(EnvError::NonFiniteAction { index: 1 })
        ));
        assert!(matches!(
            spec.sanitize_into(&[0.0], &mut out),
            Err(EnvError::ActionShape { .. })
        ));
    }

    #[test]
    fn observation_validation_catches_shape_errors() {
        let spec = ObservationSpec::new(&[("a", 2)]);
        assert!(spec.validate(&[0.0, 1.0]).is_ok());
        assert!(spec.validate(&[0.0]).is_err());
    }
}
