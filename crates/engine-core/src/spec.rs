//! Observation and action space descriptions.

use serde::{Deserialize, Serialize};

use crate::error::EnvError;

/// One named slice of a flat observation vector.
///
/// `low` and `high` bound every element of the slice; `None` means unbounded.
/// `unit` names the physical or normalised unit (`"m/s"`, `"frac"`), or
/// `"mixed"` when the elements differ, in which case `labels` names each element
/// (and carries its unit as a suffix). Plain `(name, length)` specs leave all
/// four empty.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldSpec {
    pub name: String,
    pub offset: usize,
    pub len: usize,
    #[serde(default)]
    pub low: Option<f32>,
    #[serde(default)]
    pub high: Option<f32>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub unit: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
}

impl FieldSpec {
    /// A field of `len` elements with no bounds, unit or labels. The offset is
    /// assigned by [`ObservationSpec::from_fields`].
    pub fn new(name: &str, len: usize) -> Self {
        Self {
            name: name.to_string(),
            offset: 0,
            len,
            low: None,
            high: None,
            unit: String::new(),
            labels: Vec::new(),
        }
    }

    /// Bounds every element to `[low, high]`.
    pub fn bounded(mut self, low: f32, high: f32) -> Self {
        self.low = Some(low);
        self.high = Some(high);
        self
    }

    /// Bounds every element below at `low` only.
    pub fn at_least(mut self, low: f32) -> Self {
        self.low = Some(low);
        self
    }

    pub fn unit(mut self, unit: &str) -> Self {
        self.unit = unit.to_string();
        self
    }

    /// Names every element; the count must equal `len`.
    pub fn labeled(mut self, labels: &[&str]) -> Self {
        self.labels = labels.iter().map(|label| (*label).to_string()).collect();
        self
    }
}

/// Sets contiguous offsets and returns the total length.
fn assign_offsets(fields: &mut [FieldSpec]) -> usize {
    let mut offset = 0;
    for field in fields {
        field.offset = offset;
        offset += field.len;
    }
    offset
}

/// Layout of a flat `Vec<f32>` observation.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct ObservationSpec {
    pub dim: usize,
    pub fields: Vec<FieldSpec>,
}

impl ObservationSpec {
    /// Builds a spec from `(field_name, length)` pairs, assigning offsets.
    pub fn new(fields: &[(&str, usize)]) -> Self {
        let mut specs: Vec<FieldSpec> = fields
            .iter()
            .map(|(name, len)| FieldSpec::new(name, *len))
            .collect();
        let dim = assign_offsets(&mut specs);
        Self { dim, fields: specs }
    }

    /// Builds a spec from described fields, assigning contiguous offsets. A
    /// field whose labels do not match its length is a configuration error.
    pub fn from_fields(mut fields: Vec<FieldSpec>) -> Result<Self, EnvError> {
        if let Some(field) = fields
            .iter()
            .find(|field| !field.labels.is_empty() && field.labels.len() != field.len)
        {
            return Err(EnvError::Config(format!(
                "field `{}` has {} labels for {} elements",
                field.name,
                field.labels.len(),
                field.len
            )));
        }
        let dim = assign_offsets(&mut fields);
        Ok(Self { dim, fields })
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
///
/// `names` and `units` hold one entry per action dimension. A unit describes
/// what `1.0` means (`"frac of 12 N"`: full scale is 12 newtons).
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct ActionSpec {
    pub dim: usize,
    pub low: Vec<f32>,
    pub high: Vec<f32>,
    #[serde(default)]
    pub names: Vec<String>,
    #[serde(default)]
    pub units: Vec<String>,
}

impl ActionSpec {
    /// Symmetric bounds `[-limit, +limit]` for every dimension, named `a0`,
    /// `a1`, ... with the unit `norm`.
    pub fn symmetric(dim: usize, limit: f32) -> Self {
        Self {
            dim,
            low: vec![-limit; dim],
            high: vec![limit; dim],
            names: (0..dim).map(|index| format!("a{index}")).collect(),
            units: vec!["norm".to_string(); dim],
        }
    }

    /// Replaces the dimension names and units. Both lists must have `dim`
    /// entries.
    pub fn labeled(mut self, names: Vec<String>, units: Vec<String>) -> Result<Self, EnvError> {
        if names.len() != self.dim || units.len() != self.dim {
            return Err(EnvError::Config(format!(
                "action spec has {} names and {} units for {} dimensions",
                names.len(),
                units.len(),
                self.dim
            )));
        }
        self.names = names;
        self.units = units;
        Ok(self)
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
    fn described_fields_get_offsets_and_reject_label_mismatches() {
        let spec = ObservationSpec::from_fields(vec![
            FieldSpec::new("lidar", 4).bounded(0.0, 1.0).unit("frac"),
            FieldSpec::new("ego", 2)
                .unit("mixed")
                .labeled(&["x_m", "vx_mps"]),
        ])
        .unwrap();
        assert_eq!(spec.dim, 6);
        assert_eq!(spec.fields[1].offset, 4);
        assert_eq!(spec.fields[0].low, Some(0.0));
        assert_eq!(spec.fields[1].high, None);
        let bad = ObservationSpec::from_fields(vec![FieldSpec::new("ego", 3).labeled(&["x"])]);
        assert!(matches!(bad, Err(EnvError::Config(_))));
    }

    #[test]
    fn action_spec_names_and_units_match_the_dimension() {
        let spec = ActionSpec::symmetric(3, 1.0);
        assert_eq!(spec.names, ["a0", "a1", "a2"]);
        assert_eq!(spec.units.len(), 3);
        let named = spec
            .clone()
            .labeled(
                vec!["forward".into(), "strafe".into(), "yaw".into()],
                vec![
                    "frac of 12 N".into(),
                    "frac of 10 N".into(),
                    "frac of 3 N*m".into(),
                ],
            )
            .unwrap();
        assert_eq!(named.names[2], "yaw");
        assert!(spec.labeled(vec!["x".into()], vec!["y".into()]).is_err());
    }

    #[test]
    fn specs_serialize_new_keys_and_read_old_json() {
        let spec = ObservationSpec::from_fields(vec![FieldSpec::new("ego", 2)
            .bounded(-1.0, 1.0)
            .unit("m")
            .labeled(&["x", "y"])])
        .unwrap();
        let json = serde_json::to_value(&spec).unwrap();
        assert_eq!(json["fields"][0]["unit"], "m");
        assert_eq!(json["fields"][0]["labels"][1], "y");
        assert_eq!(json["fields"][0]["low"], -1.0);
        let plain = serde_json::to_value(ObservationSpec::new(&[("a", 1)])).unwrap();
        assert!(plain["fields"][0].get("unit").is_none());
        assert!(plain["fields"][0]["low"].is_null());
        let old: ObservationSpec =
            serde_json::from_str(r#"{"dim":2,"fields":[{"name":"a","offset":0,"len":2}]}"#)
                .unwrap();
        assert_eq!(old.fields[0].unit, "");
        let action: ActionSpec =
            serde_json::from_str(r#"{"dim":1,"low":[-1.0],"high":[1.0]}"#).unwrap();
        assert!(action.names.is_empty());
    }

    #[test]
    fn observation_validation_catches_shape_errors() {
        let spec = ObservationSpec::new(&[("a", 2)]);
        assert!(spec.validate(&[0.0, 1.0]).is_ok());
        assert!(spec.validate(&[0.0]).is_err());
    }
}
