//! Canonical, opaque entity identifiers.
//!
//! `EntityId` never exposes pointer addresses, hash-map bucket order or any
//! other unstable identity. Ids are allocated monotonically from 1; id 0 is
//! reserved as the invalid handle. Retired ids are never reused inside a
//! world, which makes entity identity a strictly increasing sequence and
//! removes every allocator-reuse ambiguity from snapshots.

use serde::Serialize;

/// A canonical entity handle. `EntityId(0)` is never valid.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct EntityId(u64);

impl EntityId {
    /// Constructs an id from raw bits, rejecting the reserved zero value.
    pub const fn from_raw(raw: u64) -> Option<Self> {
        if raw == 0 {
            None
        } else {
            Some(Self(raw))
        }
    }

    /// Constructs an id from raw bits. Callers must pass a non-zero value.
    pub(crate) const fn from_raw_unchecked(raw: u64) -> Self {
        debug_assert!(raw != 0, "EntityId(0) is reserved");
        Self(raw)
    }

    /// Raw 64-bit representation, used by the canonical encoder.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl core::fmt::Debug for EntityId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "EntityId({})", self.0)
    }
}

/// Monotonic entity allocator. The whole allocator state is one counter, so a
/// snapshot restores entity identity exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntityAllocator {
    next: u64,
}

impl EntityAllocator {
    /// A fresh allocator; the first entity receives id 1.
    pub const fn new() -> Self {
        Self { next: 1 }
    }

    /// Allocates the next id.
    pub fn allocate(&mut self) -> EntityId {
        let raw = self.next;
        self.next = self.next.saturating_add(1);
        EntityId::from_raw_unchecked(raw)
    }

    /// The next id that would be allocated. Encoded into every snapshot.
    pub const fn next_raw(&self) -> u64 {
        self.next
    }

    /// Restores allocator state from a snapshot.
    pub fn set_next_raw(&mut self, next: u64) -> Result<(), crate::error::CoreError> {
        if next == 0 {
            return Err(crate::error::CoreError::InvalidData(
                "entity allocator next id must be >= 1".to_string(),
            ));
        }
        self.next = next;
        Ok(())
    }
}

impl Default for EntityAllocator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_monotonic_and_never_zero() {
        let mut allocator = EntityAllocator::new();
        let mut previous = 0;
        for _ in 0..1_000 {
            let id = allocator.allocate();
            assert_ne!(id.raw(), 0);
            assert!(id.raw() > previous);
            previous = id.raw();
        }
        assert_eq!(allocator.next_raw(), 1_001);
    }

    #[test]
    fn zero_is_rejected() {
        assert!(EntityId::from_raw(0).is_none());
        assert!(EntityId::from_raw(7).is_some());
    }

    #[test]
    fn allocator_state_roundtrips() {
        let mut allocator = EntityAllocator::new();
        for _ in 0..17 {
            let _ = allocator.allocate();
        }
        let restored = allocator;
        assert_eq!(restored.next_raw(), 18);
    }
}
