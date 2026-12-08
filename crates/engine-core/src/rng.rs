//! Seeded deterministic PRNG.
//!
//! The simulation only ever draws randomness from this stream. The stream is
//! ChaCha8 seeded from a BLAKE3 expansion of a `u64` seed, and its state (seed
//! plus word position) is captured in every snapshot so a restored world
//! continues the exact same sequence.

use rand::RngCore;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::binio::{CanonicalReader, CanonicalSink};
use crate::error::CoreError;

/// Snapshot-safe RNG state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RngState {
    pub seed: [u8; 32],
    pub word_pos: u128,
}

impl RngState {
    pub fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
        writer.write_bytes(&self.seed);
        writer.write_u128(self.word_pos);
    }

    pub fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
        let seed_bytes = reader.read_bytes()?;
        if seed_bytes.len() != 32 {
            return Err(CoreError::InvalidRngState);
        }
        let mut seed = [0u8; 32];
        seed.copy_from_slice(seed_bytes);
        let word_pos = reader.read_u128()?;
        Ok(Self { seed, word_pos })
    }
}

/// The single deterministic random source available to simulation code.
#[derive(Clone, Debug)]
pub struct DeterministicRng {
    seed: [u8; 32],
    stream: ChaCha8Rng,
}

impl DeterministicRng {
    /// Derives a 32-byte key from a `u64` seed with BLAKE3 and starts ChaCha8.
    pub fn from_u64_seed(seed: u64) -> Self {
        let digest = blake3::hash(&seed.to_le_bytes());
        Self::from_seed_bytes(*digest.as_bytes())
    }

    pub fn from_seed_bytes(seed: [u8; 32]) -> Self {
        let stream = ChaCha8Rng::from_seed(seed);
        Self { seed, stream }
    }

    /// Restores an exact stream position from a snapshot.
    pub fn from_state(state: RngState) -> Result<Self, CoreError> {
        let mut stream = ChaCha8Rng::from_seed(state.seed);
        stream.set_word_pos(state.word_pos);
        Ok(Self {
            seed: state.seed,
            stream,
        })
    }

    pub fn state(&self) -> RngState {
        RngState {
            seed: self.seed,
            word_pos: self.stream.get_word_pos(),
        }
    }

    /// Reseeds the stream, resetting the position. Used on environment reset.
    pub fn reseed_u64(&mut self, seed: u64) {
        let digest = blake3::hash(&seed.to_le_bytes());
        self.seed = *digest.as_bytes();
        self.stream = ChaCha8Rng::from_seed(self.seed);
    }

    pub fn next_u32(&mut self) -> u32 {
        self.stream.next_u32()
    }

    pub fn next_u64(&mut self) -> u64 {
        self.stream.next_u64()
    }

    /// Uniform float in `[0, 1)` with 24 bits of entropy.
    pub fn next_unit_f32(&mut self) -> f32 {
        (self.stream.next_u32() >> 8) as f32 / 16_777_216.0
    }

    /// Uniform float in `[low, high)`.
    pub fn range_f32(&mut self, low: f32, high: f32) -> f32 {
        low + self.next_unit_f32() * (high - low)
    }

    /// Uniform integer in `[0, bound)`; returns 0 when `bound == 0`.
    pub fn range_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() % bound as u64) as usize
    }

    pub fn next_bool(&mut self, probability: f32) -> bool {
        self.next_unit_f32() < probability
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binio::CanonicalWriter;

    #[test]
    fn same_seed_same_stream() {
        let mut a = DeterministicRng::from_u64_seed(42);
        let mut b = DeterministicRng::from_u64_seed(42);
        for _ in 0..256 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn distinct_seeds_diverge() {
        let mut a = DeterministicRng::from_u64_seed(1);
        let mut b = DeterministicRng::from_u64_seed(2);
        let a_values: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let b_values: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        assert_ne!(a_values, b_values);
    }

    #[test]
    fn state_roundtrip_continues_stream() {
        let mut rng = DeterministicRng::from_u64_seed(7);
        for _ in 0..13 {
            let _ = rng.next_u64();
        }
        let mut writer = CanonicalWriter::new();
        rng.state().encode(&mut writer);
        let state = RngState::decode(&mut CanonicalReader::new(writer.as_bytes())).unwrap();
        let mut restored = DeterministicRng::from_state(state).unwrap();
        let mut original = rng;
        for _ in 0..64 {
            assert_eq!(original.next_u64(), restored.next_u64());
        }
    }

    #[test]
    fn unit_range_is_bounded() {
        let mut rng = DeterministicRng::from_u64_seed(99);
        for _ in 0..10_000 {
            let value = rng.next_unit_f32();
            assert!((0.0..1.0).contains(&value));
        }
    }
}
