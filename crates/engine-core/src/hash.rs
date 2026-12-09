//! Canonical world hashing and digest types.
//!
//! The hash of a world is a BLAKE3 digest over its canonical encoding. Because
//! the encoding is deterministic (sorted entity ids, normalised floats, no
//! pointers), two worlds in the same physical state always produce the same
//! digest on every platform and every run.

use crate::binio::{CanonicalSink, CanonicalWriter};
use crate::error::CoreError;

/// BLAKE3 digest of a canonical world encoding.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorldHash([u8; 32]);

impl WorldHash {
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn of_bytes(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    pub fn to_hex(&self) -> String {
        let mut encoded = String::with_capacity(64);
        for byte in self.0 {
            encoded.push(char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0'));
            encoded.push(char::from_digit(u32::from(byte & 0x0F), 16).unwrap_or('0'));
        }
        encoded
    }
}

impl core::fmt::Debug for WorldHash {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "WorldHash({})", self.to_hex())
    }
}

impl core::fmt::Display for WorldHash {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Buffered canonical hasher with the same float rules as the canonical
/// writer: finite values only, `-0.0` folded into `+0.0`.
#[derive(Clone, Debug)]
pub struct CanonicalHasher {
    inner: blake3::Hasher,
    buffer: [u8; 4096],
    len: usize,
}

impl CanonicalHasher {
    pub fn new() -> Self {
        Self {
            inner: blake3::Hasher::new(),
            buffer: [0; 4096],
            len: 0,
        }
    }

    pub fn write_bytes(&mut self, mut bytes: &[u8]) {
        let free = self.buffer.len() - self.len;
        if bytes.len() > free {
            self.buffer[self.len..].copy_from_slice(&bytes[..free]);
            self.len = self.buffer.len();
            self.flush();
            bytes = &bytes[free..];
            if bytes.len() >= self.buffer.len() {
                self.inner.update(bytes);
                return;
            }
        }
        let end = self.len + bytes.len();
        self.buffer[self.len..end].copy_from_slice(bytes);
        self.len = end;
    }

    fn flush(&mut self) {
        if self.len != 0 {
            self.inner.update(&self.buffer[..self.len]);
            self.len = 0;
        }
    }

    #[inline]
    fn write<const N: usize>(&mut self, bytes: [u8; N]) {
        if self.len + N > self.buffer.len() {
            self.write_bytes(&bytes);
            return;
        }
        let end = self.len + N;
        self.buffer[self.len..end].copy_from_slice(&bytes);
        self.len = end;
    }

    #[inline]
    pub fn write_u8(&mut self, value: u8) {
        self.write([value]);
    }

    #[inline]
    pub fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    #[inline]
    pub fn write_u16(&mut self, value: u16) {
        self.write(value.to_le_bytes());
    }

    #[inline]
    pub fn write_u32(&mut self, value: u32) {
        self.write(value.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, value: u64) {
        self.write(value.to_le_bytes());
    }

    #[inline]
    pub fn write_u128(&mut self, value: u128) {
        self.write(value.to_le_bytes());
    }

    #[inline]
    pub fn write_f32(&mut self, value: f32) {
        assert!(
            value.is_finite(),
            "canonical hashing rejects non-finite f32 values"
        );
        let normalised = if value == 0.0 { 0.0 } else { value };
        self.write(normalised.to_le_bytes());
    }

    #[inline]
    pub fn write_f64(&mut self, value: f64) {
        assert!(
            value.is_finite(),
            "canonical hashing rejects non-finite f64 values"
        );
        let normalised = if value == 0.0 { 0.0 } else { value };
        self.write(normalised.to_le_bytes());
    }

    /// Appends consecutive canonical f32 values as raw bytes, without a
    /// length prefix, exactly like repeated calls to `write_f32`.
    #[inline]
    pub fn write_f32s(&mut self, mut values: &[f32]) {
        if !values.iter().all(|value| value.is_finite()) {
            for value in values {
                self.write_f32(*value);
            }
            return;
        }
        while !values.is_empty() {
            let free = self.buffer.len() - self.len;
            if free < 4 {
                self.write_f32(values[0]);
                values = &values[1..];
                continue;
            }
            let count = values.len().min(free / 4);
            let end = self.len + count * 4;
            for (bytes, value) in self.buffer[self.len..end]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&values[..count])
            {
                let bits = value.to_bits();
                let canonical = if bits << 1 == 0 { 0 } else { bits };
                *bytes = canonical.to_le_bytes();
            }
            self.len = end;
            values = &values[count..];
        }
    }

    /// Hashes a canonical writer's buffer as raw bytes. Field framing is the
    /// caller's responsibility.
    pub fn write_writer(&mut self, writer: &CanonicalWriter) {
        self.write_bytes(writer.as_bytes());
    }

    pub fn finish(mut self) -> WorldHash {
        self.flush();
        WorldHash(*self.inner.finalize().as_bytes())
    }
}

impl Default for CanonicalHasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Canonical encoding sink over a hasher. Unlike the hasher's raw
/// `write_bytes`, sink byte and string fields carry a u32 length prefix.
pub struct HashingSink<'a> {
    hasher: &'a mut CanonicalHasher,
}

impl<'a> HashingSink<'a> {
    pub fn new(hasher: &'a mut CanonicalHasher) -> Self {
        Self { hasher }
    }
}

impl CanonicalSink for HashingSink<'_> {
    fn write_raw_bytes(&mut self, bytes: &[u8]) {
        self.hasher.write_bytes(bytes);
    }
}

/// Convenience: hash canonical bytes.
pub fn hash_bytes(bytes: &[u8]) -> WorldHash {
    WorldHash::of_bytes(bytes)
}

/// Decodes a 64-character lowercase hex digest.
pub fn hash_from_hex(hex: &str) -> Result<WorldHash, CoreError> {
    if hex.len() != 64 {
        return Err(CoreError::InvalidData(format!(
            "world hash must be 64 hex characters, got {}",
            hex.len()
        )));
    }
    let mut bytes = [0u8; 32];
    for (index, chunk) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let high = decode_nibble(chunk[0])?;
        let low = decode_nibble(chunk[1])?;
        bytes[index] = (high << 4) | low;
    }
    Ok(WorldHash(bytes))
}

fn decode_nibble(byte: u8) -> Result<u8, CoreError> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        other => Err(CoreError::InvalidData(format!(
            "invalid hex digit `{}`",
            char::from(other)
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_write_fills_buffer_before_flushing() {
        let prefix = [0x5a; 4093];
        let value = 0x0123_4567_89ab_cdef_u64;
        let value_bytes = value.to_le_bytes();
        let mut expected = prefix.to_vec();
        expected.extend_from_slice(&value_bytes);
        let reference = blake3::hash(&expected);

        let mut typed = CanonicalHasher::new();
        typed.write_bytes(&prefix);
        typed.write_u64(value);
        assert_eq!(typed.inner.count(), 4096);
        assert_eq!(typed.len, 5);
        assert_eq!(&typed.buffer[..typed.len], &value_bytes[3..]);
        assert_eq!(typed.finish().as_bytes(), reference.as_bytes());

        let mut raw = CanonicalHasher::new();
        raw.write_bytes(&prefix);
        raw.write_bytes(&value_bytes);
        assert_eq!(raw.inner.count(), 4096);
        assert_eq!(raw.len, 5);
        assert_eq!(&raw.buffer[..raw.len], &value_bytes[3..]);
        assert_eq!(raw.finish().as_bytes(), reference.as_bytes());
    }

    #[test]
    fn bulk_f32_hash_matches_scalar_and_streaming() {
        for len in [0, 1, 3, 1023, 1024, 1025, 2049, 5127] {
            let values: Vec<f32> = (0..len)
                .map(|index| match index % 7 {
                    0 => -0.0,
                    1 => f32::from_bits(1),
                    2 => f32::MIN,
                    3 => f32::MAX,
                    _ => (index as f32 - 2500.0) / 16.0,
                })
                .collect();
            for prefix_len in [0, 1, 3, 4093, 4095, 4096] {
                let prefix: Vec<u8> = (0..prefix_len).map(|index| index as u8).collect();
                let mut expected = prefix.clone();
                let mut scalar = CanonicalHasher::new();
                scalar.write_bytes(&prefix);
                for value in &values {
                    scalar.write_f32(*value);
                    let normalised = if *value == 0.0 { 0.0 } else { *value };
                    expected.extend_from_slice(&normalised.to_le_bytes());
                }
                scalar.write_u8(0xab);
                expected.push(0xab);
                let scalar_hash = scalar.finish();
                assert_eq!(scalar_hash.as_bytes(), blake3::hash(&expected).as_bytes());
                for chunk_size in [1, 7, 47, 1025, 8192] {
                    let mut bulk = CanonicalHasher::new();
                    bulk.write_bytes(&prefix);
                    bulk.write_f32s(&[]);
                    for chunk in values.chunks(chunk_size) {
                        bulk.write_f32s(chunk);
                    }
                    bulk.write_u8(0xab);
                    assert_eq!(bulk.clone().finish(), scalar_hash);
                    assert_eq!(bulk.finish(), scalar_hash);
                }
            }
        }
    }

    #[test]
    fn bulk_f32_hash_rejects_non_finite_and_preserves_prefix() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let prefix = [0x5a; 4093];
            let mut bulk = CanonicalHasher::new();
            let mut scalar = CanonicalHasher::new();
            bulk.write_bytes(&prefix);
            scalar.write_bytes(&prefix);
            scalar.write_f32(1.0);
            scalar.write_f32(-0.0);
            let error = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                bulk.write_f32s(&[1.0, -0.0, invalid, 2.0]);
            }))
            .expect_err("bulk hashing must reject a non-finite value");
            let message = error
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| error.downcast_ref::<String>().map(String::as_str));
            assert_eq!(
                message,
                Some("canonical hashing rejects non-finite f32 values")
            );
            assert_eq!(bulk.finish(), scalar.finish());
        }
    }

    #[test]
    fn buffered_hash_matches_streaming() {
        let mut state = 0x6a09_e667_f3bc_c909_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in [
            0, 1, 31, 4095, 4096, 4097, 8192, 8193, 12288, 16383, 20480, 20517,
        ] {
            let bytes: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            for chunk_size in [1, 3, 4, 7, 64, 1023, 4097] {
                let mut buffered = CanonicalHasher::new();
                let mut streaming = blake3::Hasher::new();
                for chunk in bytes.chunks(chunk_size) {
                    buffered.write_bytes(chunk);
                    streaming.update(chunk);
                }
                let actual = buffered.finish();
                assert_eq!(actual.as_bytes(), streaming.finalize().as_bytes());
                assert_eq!(actual.as_bytes(), blake3::hash(&bytes).as_bytes());
            }
        }

        let prefix: Vec<u8> = (0..4093).map(|_| next() as u8).collect();
        let mut expected = prefix.clone();
        let mut buffered = CanonicalHasher::default();
        buffered.write_bytes(&prefix);
        for index in 0..1000 {
            let u8_value = next() as u8;
            let bool_value = index % 2 == 0;
            let u16_value = next() as u16;
            let u32_value = next() as u32;
            let u64_value = next();
            let u128_value = (u128::from(next()) << 64) | u128::from(next());
            let f32_value = if index % 7 == 0 {
                -0.0
            } else {
                (index as f32 - 500.0) / 8.0
            };
            let f64_value = if index % 11 == 0 {
                -0.0
            } else {
                (index as f64 - 500.0) / 16.0
            };
            buffered.write_u8(u8_value);
            buffered.write_bool(bool_value);
            buffered.write_u16(u16_value);
            buffered.write_u32(u32_value);
            buffered.write_u64(u64_value);
            buffered.write_u128(u128_value);
            buffered.write_f32(f32_value);
            buffered.write_f64(f64_value);
            expected.push(u8_value);
            expected.push(u8::from(bool_value));
            expected.extend_from_slice(&u16_value.to_le_bytes());
            expected.extend_from_slice(&u32_value.to_le_bytes());
            expected.extend_from_slice(&u64_value.to_le_bytes());
            expected.extend_from_slice(&u128_value.to_le_bytes());
            let f32_canonical = if f32_value == 0.0 { 0.0 } else { f32_value };
            let f64_canonical = if f64_value == 0.0 { 0.0 } else { f64_value };
            expected.extend_from_slice(&f32_canonical.to_le_bytes());
            expected.extend_from_slice(&f64_canonical.to_le_bytes());
        }
        let mut streaming = blake3::Hasher::new();
        for chunk in expected.chunks(7) {
            streaming.update(chunk);
        }
        let cloned = buffered.clone().finish();
        let actual = buffered.finish();
        assert_eq!(actual, cloned);
        assert_eq!(actual.as_bytes(), streaming.finalize().as_bytes());
        assert_eq!(actual.as_bytes(), blake3::hash(&expected).as_bytes());
    }

    /// Invariant D3: -0.0 and +0.0 are the same physical state.
    #[test]
    fn hash_normalizes_negative_zero() {
        let mut positive = CanonicalHasher::new();
        positive.write_f32(0.0);
        let mut negative = CanonicalHasher::new();
        negative.write_f32(-0.0);
        assert_eq!(positive.finish(), negative.finish());
    }

    /// Invariant D3: NaN must never enter a hash.
    #[test]
    #[should_panic(expected = "non-finite")]
    fn hash_rejects_nan() {
        let mut hasher = CanonicalHasher::new();
        hasher.write_f32(f32::NAN);
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn hash_rejects_infinity() {
        let mut hasher = CanonicalHasher::new();
        hasher.write_f64(f64::INFINITY);
    }

    #[test]
    fn hex_roundtrip() {
        let hash = WorldHash::of_bytes(b"deterministic");
        let parsed = hash_from_hex(&hash.to_hex()).unwrap();
        assert_eq!(hash, parsed);
        assert!(hash_from_hex("not-a-hash").is_err());
    }

    #[test]
    fn distinct_bytes_hash_distinctly() {
        let a = WorldHash::of_bytes(b"a");
        let b = WorldHash::of_bytes(b"b");
        assert_ne!(a, b);
    }
}
