//! Bounded in-memory snapshot store.
//!
//! Snapshots are identified by a monotonically increasing id. When the store
//! reaches capacity the oldest snapshot is evicted, which makes the store safe
//! to use inside a bounded MCTS rollout loop.

use std::collections::VecDeque;

use engine_core::WorldHash;

use crate::envelope::WorldSnapshot;

/// A snapshot stored with its id and metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredSnapshot {
    pub id: u64,
    pub tick: u64,
    pub world_hash: WorldHash,
    pub bytes: usize,
    pub snapshot: WorldSnapshot,
}

/// What changed between two snapshots in the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotDiff {
    pub id_a: u64,
    pub id_b: u64,
    pub tick_a: u64,
    pub tick_b: u64,
    pub hash_a: WorldHash,
    pub hash_b: WorldHash,
    pub same_hash: bool,
    pub bytes_a: usize,
    pub bytes_b: usize,
    pub bytes_delta: i64,
}

/// Bounded store of sealed snapshots, oldest first.
#[derive(Clone, Debug)]
pub struct SnapshotStore {
    capacity: usize,
    next_id: u64,
    entries: VecDeque<StoredSnapshot>,
}

impl SnapshotStore {
    /// `capacity` is clamped to at least one slot.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            next_id: 1,
            entries: VecDeque::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn next_id(&self) -> u64 {
        self.next_id
    }

    /// Stores a sealed snapshot, evicting the oldest entry if full.
    pub fn create(&mut self, snapshot: WorldSnapshot) -> u64 {
        while self.entries.len() >= self.capacity {
            let _ = self.entries.pop_front();
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.entries.push_back(StoredSnapshot {
            id,
            tick: snapshot.tick,
            world_hash: snapshot.world_hash,
            bytes: snapshot.payload.len(),
            snapshot,
        });
        id
    }

    pub fn get(&self, id: u64) -> Option<&StoredSnapshot> {
        self.entries.iter().find(|entry| entry.id == id)
    }

    /// The payload to restore, by id.
    pub fn restore_payload(&self, id: u64) -> Option<&WorldSnapshot> {
        self.get(id).map(|entry| &entry.snapshot)
    }

    /// An independent copy of a snapshot's payload, for forking.
    pub fn fork_payload(&self, id: u64) -> Option<WorldSnapshot> {
        self.get(id).map(|entry| entry.snapshot.clone())
    }

    pub fn evict(&mut self, id: u64) -> bool {
        let Some(index) = self.entries.iter().position(|entry| entry.id == id) else {
            return false;
        };
        let _ = self.entries.remove(index);
        true
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.entries.iter().map(|entry| entry.id)
    }

    /// Oldest first.
    pub fn snapshots(&self) -> impl Iterator<Item = &StoredSnapshot> + '_ {
        self.entries.iter()
    }

    /// Structural comparison of two stored snapshots.
    pub fn diff_summary(&self, id_a: u64, id_b: u64) -> Option<SnapshotDiff> {
        let a = self.get(id_a)?;
        let b = self.get(id_b)?;
        Some(SnapshotDiff {
            id_a: a.id,
            id_b: b.id,
            tick_a: a.tick,
            tick_b: b.tick,
            hash_a: a.world_hash,
            hash_b: b.world_hash,
            same_hash: a.world_hash == b.world_hash,
            bytes_a: a.bytes,
            bytes_b: b.bytes,
            bytes_delta: b.bytes as i64 - a.bytes as i64,
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.entries.iter().map(|entry| entry.bytes).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(tick: u64) -> WorldSnapshot {
        WorldSnapshot::new(
            tick,
            WorldHash::of_bytes(&tick.to_le_bytes()),
            vec![0u8; 64],
        )
    }

    #[test]
    fn ids_increase_and_old_entries_evict() {
        let mut store = SnapshotStore::new(3);
        let first = store.create(snapshot(1));
        let second = store.create(snapshot(2));
        let third = store.create(snapshot(3));
        assert_eq!((first, second, third), (1, 2, 3));
        assert_eq!(store.len(), 3);
        let fourth = store.create(snapshot(4));
        assert_eq!(fourth, 4);
        assert_eq!(store.len(), 3);
        assert!(store.get(first).is_none());
        assert!(store.get(fourth).is_some());
    }

    #[test]
    fn restore_and_fork_return_payloads() {
        let mut store = SnapshotStore::new(4);
        let id = store.create(snapshot(7));
        assert_eq!(store.restore_payload(id).unwrap().tick, 7);
        let forked = store.fork_payload(id).unwrap();
        assert_eq!(forked, *store.restore_payload(id).unwrap());
    }

    #[test]
    fn evict_removes_only_requested_id() {
        let mut store = SnapshotStore::new(4);
        let a = store.create(snapshot(1));
        let b = store.create(snapshot(2));
        assert!(store.evict(a));
        assert!(!store.evict(a));
        assert!(store.get(b).is_some());
    }

    #[test]
    fn diff_reports_hash_equality() {
        let mut store = SnapshotStore::new(4);
        let a = store.create(snapshot(1));
        let b = store.create(snapshot(1));
        let diff = store.diff_summary(a, b).unwrap();
        assert!(diff.same_hash);
        assert_eq!(diff.bytes_delta, 0);
        assert_eq!(diff.tick_a, 1);
    }

    #[test]
    fn capacity_zero_is_clamped() {
        let mut store = SnapshotStore::new(0);
        assert_eq!(store.capacity(), 1);
        let _ = store.create(snapshot(1));
        let _ = store.create(snapshot(2));
        assert_eq!(store.len(), 1);
    }
}
