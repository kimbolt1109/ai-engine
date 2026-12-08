//! Fixed-timestep simulation clock.

use crate::binio::{CanonicalReader, CanonicalSink};
use crate::error::CoreError;

/// A fixed-timestep clock. `dt` never varies after construction and is never
/// derived from wall-clock time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimClock {
    tick: u64,
    dt_seconds: f32,
}

impl SimClock {
    pub fn new(dt_seconds: f32) -> Result<Self, CoreError> {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return Err(CoreError::InvalidTimestep(dt_seconds));
        }
        Ok(Self {
            tick: 0,
            dt_seconds,
        })
    }

    /// 60 Hz fixed step, the default for both reference environments.
    pub fn fixed_60hz() -> Self {
        Self {
            tick: 0,
            dt_seconds: 1.0 / 60.0,
        }
    }

    pub const fn tick(&self) -> u64 {
        self.tick
    }

    pub const fn dt_seconds(&self) -> f32 {
        self.dt_seconds
    }

    pub fn time_seconds(&self) -> f64 {
        self.tick as f64 * f64::from(self.dt_seconds)
    }

    /// Advances exactly one tick and returns the new tick index.
    pub fn advance(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    pub fn set_tick(&mut self, tick: u64) {
        self.tick = tick;
    }

    pub fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_u64(self.tick);
        writer.write_f32(self.dt_seconds);
    }

    pub fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        let tick = reader.read_u64()?;
        let dt_seconds = reader.read_f32()?;
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return Err(CoreError::InvalidTimestep(dt_seconds));
        }
        Ok(Self { tick, dt_seconds })
    }
}

impl Default for SimClock {
    fn default() -> Self {
        Self::fixed_60hz()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binio::CanonicalWriter;

    #[test]
    fn sim_clock_is_fixed_step() {
        let mut clock = SimClock::fixed_60hz();
        for _ in 0..600 {
            clock.advance();
        }
        assert_eq!(clock.tick(), 600);
        // `dt` is f32, so 600 steps of 1/60 accumulate f32 rounding error.
        assert!((clock.time_seconds() - 10.0).abs() < 1e-4);
        assert_eq!(clock.dt_seconds(), 1.0 / 60.0);
    }

    #[test]
    fn invalid_steps_are_rejected() {
        assert!(SimClock::new(0.0).is_err());
        assert!(SimClock::new(-1.0).is_err());
        assert!(SimClock::new(f32::NAN).is_err());
        assert!(SimClock::new(f32::INFINITY).is_err());
    }

    #[test]
    fn clock_roundtrips() {
        let mut clock = SimClock::new(1.0 / 120.0).unwrap();
        for _ in 0..7 {
            clock.advance();
        }
        let mut writer = CanonicalWriter::new();
        clock.encode(&mut writer);
        let restored = SimClock::decode(&mut CanonicalReader::new(writer.as_bytes())).unwrap();
        assert_eq!(restored, clock);
    }
}
