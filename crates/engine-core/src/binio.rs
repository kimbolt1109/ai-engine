//! Canonical little-endian binary encoding used for snapshots and hashing.
//!
//! Floats are normalised before they are written: `-0.0` becomes `+0.0` and
//! non-finite values are rejected with an assertion, because a NaN or infinity
//! that reaches a hash makes two runs incomparable. Every snapshot byte stream
//! is therefore stable across runs and machines with the same crate version.

use crate::error::CoreError;

/// Canonical field encoding over an unframed byte sink.
pub trait CanonicalSink {
    /// Appends bytes without a length prefix.
    fn write_raw_bytes(&mut self, value: &[u8]);

    fn write_u8(&mut self, value: u8) {
        self.write_raw_bytes(&[value]);
    }

    fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    fn write_u16(&mut self, value: u16) {
        self.write_raw_bytes(&value.to_le_bytes());
    }

    fn write_u32(&mut self, value: u32) {
        self.write_raw_bytes(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write_raw_bytes(&value.to_le_bytes());
    }

    fn write_u128(&mut self, value: u128) {
        self.write_raw_bytes(&value.to_le_bytes());
    }

    fn write_i32(&mut self, value: i32) {
        self.write_raw_bytes(&value.to_le_bytes());
    }

    fn write_f32(&mut self, value: f32) {
        assert!(
            value.is_finite(),
            "canonical encoding rejects non-finite f32 values"
        );
        let normalised = if value == 0.0 { 0.0 } else { value };
        self.write_raw_bytes(&normalised.to_le_bytes());
    }

    fn write_f64(&mut self, value: f64) {
        assert!(
            value.is_finite(),
            "canonical encoding rejects non-finite f64 values"
        );
        let normalised = if value == 0.0 { 0.0 } else { value };
        self.write_raw_bytes(&normalised.to_le_bytes());
    }

    /// Length-prefixed UTF-8 string.
    fn write_str(&mut self, value: &str) {
        self.write_bytes(value.as_bytes());
    }

    /// Length-prefixed bytes, matching the snapshot field framing.
    fn write_bytes(&mut self, value: &[u8]) {
        assert!(
            value.len() <= u32::MAX as usize,
            "canonical field exceeds the u32 length limit"
        );
        self.write_u32(value.len() as u32);
        self.write_raw_bytes(value);
    }
}

/// Append-only canonical writer. All integers are little-endian.
#[derive(Clone, Debug, Default)]
pub struct CanonicalWriter {
    buffer: Vec<u8>,
}

impl CanonicalWriter {
    pub fn new() -> Self {
        Self { buffer: Vec::new() }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buffer: Vec::with_capacity(capacity),
        }
    }

    pub fn write_u8(&mut self, value: u8) {
        CanonicalSink::write_u8(self, value);
    }

    pub fn write_bool(&mut self, value: bool) {
        CanonicalSink::write_bool(self, value);
    }

    pub fn write_u16(&mut self, value: u16) {
        CanonicalSink::write_u16(self, value);
    }

    pub fn write_u32(&mut self, value: u32) {
        CanonicalSink::write_u32(self, value);
    }

    pub fn write_u64(&mut self, value: u64) {
        CanonicalSink::write_u64(self, value);
    }

    pub fn write_u128(&mut self, value: u128) {
        CanonicalSink::write_u128(self, value);
    }

    pub fn write_i32(&mut self, value: i32) {
        CanonicalSink::write_i32(self, value);
    }

    /// Writes a float canonically: rejects NaN/infinity and folds `-0.0` into
    /// `+0.0` so bitwise-identical physical states hash identically.
    pub fn write_f32(&mut self, value: f32) {
        CanonicalSink::write_f32(self, value);
    }

    pub fn write_f64(&mut self, value: f64) {
        CanonicalSink::write_f64(self, value);
    }

    /// Length-prefixed UTF-8 string.
    pub fn write_str(&mut self, value: &str) {
        CanonicalSink::write_str(self, value);
    }

    /// Length-prefixed byte slice. Panics if the slice is larger than
    /// `u32::MAX` bytes, because the length prefix is a `u32`.
    pub fn write_bytes(&mut self, value: &[u8]) {
        CanonicalSink::write_bytes(self, value);
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buffer
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buffer
    }

    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
}

impl CanonicalSink for CanonicalWriter {
    fn write_raw_bytes(&mut self, value: &[u8]) {
        self.buffer.extend_from_slice(value);
    }
}

/// Bounds-checked canonical reader.
#[derive(Clone, Debug)]
pub struct CanonicalReader<'a> {
    buffer: &'a [u8],
    position: usize,
}

impl<'a> CanonicalReader<'a> {
    pub fn new(buffer: &'a [u8]) -> Self {
        Self {
            buffer,
            position: 0,
        }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], CoreError> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(CoreError::Truncated {
                need: usize::MAX,
                have: self.remaining(),
            })?;
        if end > self.buffer.len() {
            return Err(CoreError::Truncated {
                need: count,
                have: self.remaining(),
            });
        }
        let slice = &self.buffer[self.position..end];
        self.position = end;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> Result<u8, CoreError> {
        Ok(self.take(1)?[0])
    }

    pub fn read_bool(&mut self) -> Result<bool, CoreError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(CoreError::InvalidData(format!(
                "invalid boolean byte {other}"
            ))),
        }
    }

    pub fn read_u16(&mut self) -> Result<u16, CoreError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    pub fn read_u32(&mut self) -> Result<u32, CoreError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn read_u64(&mut self) -> Result<u64, CoreError> {
        let bytes = self.take(8)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(array))
    }

    pub fn read_u128(&mut self) -> Result<u128, CoreError> {
        let bytes = self.take(16)?;
        let mut array = [0u8; 16];
        array.copy_from_slice(bytes);
        Ok(u128::from_le_bytes(array))
    }

    pub fn read_i32(&mut self) -> Result<i32, CoreError> {
        let bytes = self.take(4)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn read_f32(&mut self) -> Result<f32, CoreError> {
        let bytes = self.take(4)?;
        Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn read_f64(&mut self) -> Result<f64, CoreError> {
        let bytes = self.take(8)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(bytes);
        Ok(f64::from_le_bytes(array))
    }

    pub fn read_str(&mut self) -> Result<&'a str, CoreError> {
        let bytes = self.read_bytes()?;
        core::str::from_utf8(bytes)
            .map_err(|_| CoreError::InvalidData("string is not valid UTF-8".to_string()))
    }

    pub fn read_bytes(&mut self) -> Result<&'a [u8], CoreError> {
        let length = self.read_u32()? as usize;
        self.take(length)
    }

    pub fn remaining(&self) -> usize {
        self.buffer.len().saturating_sub(self.position)
    }

    pub fn ensure_end(&self) -> Result<(), CoreError> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(CoreError::TrailingBytes(self.remaining()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_every_primitive() {
        let mut writer = CanonicalWriter::new();
        writer.write_u8(7);
        writer.write_bool(true);
        writer.write_u16(1_234);
        writer.write_u32(99_999);
        writer.write_u64(u64::MAX - 3);
        writer.write_u128(0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF);
        writer.write_i32(-42);
        writer.write_f32(1.5);
        writer.write_f64(-2.25);
        writer.write_str("arena");
        writer.write_bytes(&[1, 2, 3]);
        let bytes = writer.into_bytes();

        let mut reader = CanonicalReader::new(&bytes);
        assert_eq!(reader.read_u8().unwrap(), 7);
        assert!(reader.read_bool().unwrap());
        assert_eq!(reader.read_u16().unwrap(), 1_234);
        assert_eq!(reader.read_u32().unwrap(), 99_999);
        assert_eq!(reader.read_u64().unwrap(), u64::MAX - 3);
        assert_eq!(
            reader.read_u128().unwrap(),
            0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF
        );
        assert_eq!(reader.read_i32().unwrap(), -42);
        assert_eq!(reader.read_f32().unwrap(), 1.5);
        assert_eq!(reader.read_f64().unwrap(), -2.25);
        assert_eq!(reader.read_str().unwrap(), "arena");
        assert_eq!(reader.read_bytes().unwrap(), &[1, 2, 3]);
        reader.ensure_end().unwrap();
    }

    #[test]
    fn negative_zero_is_normalised() {
        let mut writer = CanonicalWriter::new();
        writer.write_f32(-0.0);
        writer.write_f32(0.0);
        assert_eq!(writer.as_bytes()[0..4], writer.as_bytes()[4..8]);
    }

    #[test]
    fn truncated_buffers_are_rejected() {
        let bytes = [0u8; 2];
        let mut reader = CanonicalReader::new(&bytes);
        assert!(matches!(
            reader.read_u32(),
            Err(CoreError::Truncated { .. })
        ));
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn nan_is_rejected() {
        let mut writer = CanonicalWriter::new();
        writer.write_f32(f32::NAN);
    }
}
