//! Canonical world hashing and digest types.
//!
//! The hash of a world is a BLAKE3 digest over its canonical encoding. Because
//! the encoding is deterministic (sorted entity ids, normalised floats, no
//! pointers), two worlds in the same physical state always produce the same
//! digest on every platform and every run.

use crate::binio::CanonicalWriter;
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

/// Streaming canonical hasher with the same float rules as the canonical
/// writer: finite values only, `-0.0` folded into `+0.0`.
#[derive(Clone, Debug)]
pub struct CanonicalHasher {
    inner: blake3::Hasher,
}

impl CanonicalHasher {
    pub fn new() -> Self {
        Self {
            inner: blake3::Hasher::new(),
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.inner.update(bytes);
    }

    pub fn write_u8(&mut self, value: u8) {
        self.inner.update(&[value]);
    }

    pub fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    pub fn write_u16(&mut self, value: u16) {
        self.inner.update(&value.to_le_bytes());
    }

    pub fn write_u32(&mut self, value: u32) {
        self.inner.update(&value.to_le_bytes());
    }

    pub fn write_u64(&mut self, value: u64) {
        self.inner.update(&value.to_le_bytes());
    }

    pub fn write_u128(&mut self, value: u128) {
        self.inner.update(&value.to_le_bytes());
    }

    pub fn write_f32(&mut self, value: f32) {
        assert!(
            value.is_finite(),
            "canonical hashing rejects non-finite f32 values"
        );
        let normalised = if value == 0.0 { 0.0 } else { value };
        self.inner.update(&normalised.to_le_bytes());
    }

    pub fn write_f64(&mut self, value: f64) {
        assert!(
            value.is_finite(),
            "canonical hashing rejects non-finite f64 values"
        );
        let normalised = if value == 0.0 { 0.0 } else { value };
        self.inner.update(&normalised.to_le_bytes());
    }

    /// Hashes a canonical writer's buffer as raw bytes. Field framing is the
    /// caller's responsibility.
    pub fn write_writer(&mut self, writer: &CanonicalWriter) {
        self.write_bytes(writer.as_bytes());
    }

    pub fn finish(self) -> WorldHash {
        WorldHash(*self.inner.finalize().as_bytes())
    }
}

impl Default for CanonicalHasher {
    fn default() -> Self {
        Self::new()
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
