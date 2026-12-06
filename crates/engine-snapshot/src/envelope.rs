//! Versioned, checksummed snapshot envelope.
//!
//! Layout (little-endian):
//!
//! ```text
//! magic[8] = b"AIENGSNP"
//! version  u16
//! tick     u64
//! hash     32 bytes   (canonical world hash at capture time)
//! len      u32        (payload length)
//! payload  [u8; len]
//! checksum 32 bytes   (BLAKE3 over every preceding byte)
//! ```

use engine_core::{CoreError, WorldHash};

/// Snapshot file magic.
pub const MAGIC: [u8; 8] = *b"AIENGSNP";
/// Current envelope version.
pub const VERSION: u16 = 1;

const FIXED_HEADER: usize = 8 + 2 + 8 + 32 + 4;
const CHECKSUM_LEN: usize = 32;

/// A sealed snapshot payload plus its identifying metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldSnapshot {
    pub tick: u64,
    pub world_hash: WorldHash,
    pub payload: Vec<u8>,
}

impl WorldSnapshot {
    pub fn new(tick: u64, world_hash: WorldHash, payload: Vec<u8>) -> Self {
        Self {
            tick,
            world_hash,
            payload,
        }
    }

    /// Total encoded size in bytes.
    pub fn encoded_len(&self) -> usize {
        FIXED_HEADER + self.payload.len() + CHECKSUM_LEN
    }

    /// Serialises the envelope and appends the BLAKE3 checksum.
    pub fn encode(&self) -> Result<Vec<u8>, SnapshotError> {
        if self.payload.len() > u32::MAX as usize {
            return Err(SnapshotError::PayloadTooLarge(self.payload.len()));
        }
        let mut buffer = Vec::with_capacity(self.encoded_len());
        buffer.extend_from_slice(&MAGIC);
        buffer.extend_from_slice(&VERSION.to_le_bytes());
        buffer.extend_from_slice(&self.tick.to_le_bytes());
        buffer.extend_from_slice(self.world_hash.as_bytes());
        buffer.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        buffer.extend_from_slice(&self.payload);
        let checksum = blake3::hash(&buffer);
        buffer.extend_from_slice(checksum.as_bytes());
        Ok(buffer)
    }

    /// Parses and verifies an envelope. Any corruption is rejected.
    pub fn decode(bytes: &[u8]) -> Result<Self, SnapshotError> {
        if bytes.len() < FIXED_HEADER + CHECKSUM_LEN {
            return Err(SnapshotError::Truncated {
                need: FIXED_HEADER + CHECKSUM_LEN,
                have: bytes.len(),
            });
        }
        if bytes[0..8] != MAGIC {
            return Err(SnapshotError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != VERSION {
            return Err(SnapshotError::UnsupportedVersion(version));
        }
        let mut tick_bytes = [0u8; 8];
        tick_bytes.copy_from_slice(&bytes[10..18]);
        let tick = u64::from_le_bytes(tick_bytes);

        let mut hash_bytes = [0u8; 32];
        hash_bytes.copy_from_slice(&bytes[18..50]);
        let world_hash = WorldHash::from_bytes(hash_bytes);

        let mut len_bytes = [0u8; 4];
        len_bytes.copy_from_slice(&bytes[50..54]);
        let payload_len = u32::from_le_bytes(len_bytes) as usize;

        let expected_len = FIXED_HEADER
            .checked_add(payload_len)
            .and_then(|value| value.checked_add(CHECKSUM_LEN))
            .ok_or(SnapshotError::PayloadTooLarge(payload_len))?;
        if bytes.len() < expected_len {
            return Err(SnapshotError::Truncated {
                need: expected_len,
                have: bytes.len(),
            });
        }
        if bytes.len() > expected_len {
            return Err(SnapshotError::TrailingBytes(bytes.len() - expected_len));
        }

        let body = &bytes[..expected_len - CHECKSUM_LEN];
        let actual = WorldHash::of_bytes(body);
        let stored = WorldHash::from_bytes({
            let mut array = [0u8; 32];
            array.copy_from_slice(&bytes[expected_len - CHECKSUM_LEN..]);
            array
        });
        if actual != stored {
            return Err(SnapshotError::ChecksumMismatch {
                expected: actual.to_hex(),
                actual: stored.to_hex(),
            });
        }

        Ok(Self {
            tick,
            world_hash,
            payload: bytes[FIXED_HEADER..FIXED_HEADER + payload_len].to_vec(),
        })
    }

    /// Re-verifies an already decoded snapshot (e.g. after transport).
    pub fn verify(&self) -> Result<(), SnapshotError> {
        let encoded = self.encode()?;
        let decoded = Self::decode(&encoded)?;
        if decoded == *self {
            Ok(())
        } else {
            Err(SnapshotError::ChecksumMismatch {
                expected: self.world_hash.to_hex(),
                actual: decoded.world_hash.to_hex(),
            })
        }
    }
}

/// Snapshot envelope failures.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SnapshotError {
    #[error("snapshot magic mismatch")]
    BadMagic,
    #[error("unsupported snapshot version {0}")]
    UnsupportedVersion(u16),
    #[error("truncated snapshot: need {need} bytes, have {have}")]
    Truncated { need: usize, have: usize },
    #[error("snapshot checksum mismatch (computed {expected}, stored {actual})")]
    ChecksumMismatch { expected: String, actual: String },
    #[error("snapshot payload too large: {0} bytes")]
    PayloadTooLarge(usize),
    #[error("{0} trailing bytes after snapshot envelope")]
    TrailingBytes(usize),
    #[error(transparent)]
    Core(#[from] CoreError),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo() -> WorldSnapshot {
        WorldSnapshot::new(42, WorldHash::of_bytes(b"world"), vec![1, 2, 3, 4])
    }

    #[test]
    fn encode_decode_roundtrip() {
        let snapshot = demo();
        let bytes = snapshot.encode().unwrap();
        assert_eq!(bytes.len(), snapshot.encoded_len());
        let decoded = WorldSnapshot::decode(&bytes).unwrap();
        assert_eq!(decoded, snapshot);
    }

    #[test]
    fn corruption_is_detected() {
        let snapshot = demo();
        let mut bytes = snapshot.encode().unwrap();
        let index = FIXED_HEADER + 1;
        bytes[index] ^= 0xFF;
        assert!(matches!(
            WorldSnapshot::decode(&bytes),
            Err(SnapshotError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn truncation_is_detected() {
        let snapshot = demo();
        let bytes = snapshot.encode().unwrap();
        assert!(matches!(
            WorldSnapshot::decode(&bytes[..bytes.len() - 1]),
            Err(SnapshotError::Truncated { .. })
        ));
    }

    #[test]
    fn bad_magic_is_rejected() {
        let mut bytes = demo().encode().unwrap();
        bytes[0] = b'X';
        assert!(matches!(
            WorldSnapshot::decode(&bytes),
            Err(SnapshotError::BadMagic)
        ));
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        let mut bytes = demo().encode().unwrap();
        bytes.push(0);
        assert!(matches!(
            WorldSnapshot::decode(&bytes),
            Err(SnapshotError::TrailingBytes(1))
        ));
    }

    #[test]
    fn verify_accepts_valid_snapshot() {
        assert!(demo().verify().is_ok());
    }
}
