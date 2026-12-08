//! Bounded in-memory snapshot store.
//!
//! Snapshots are identified by a monotonically increasing id. When the store
//! reaches capacity the oldest snapshot is evicted, which makes the store safe
//! to use inside a bounded MCTS rollout loop.

use std::collections::{BTreeMap, VecDeque};

use engine_core::{EntityId, WorldHash};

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

/// Environment-independent entity state for snapshot comparison.
///
/// Every entity has an id; each other field is `None` when the entity does not
/// have it. A rigid body has all three. A marker such as an arena goal or a
/// forage drop site has only a position, and a pure score entity has none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntityState {
    pub entity: EntityId,
    pub position: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub linvel: Option<[f32; 3]>,
}

/// A pose change, including rotation-only changes with a zero position delta.
///
/// `delta` is `to - from` and is `Some` only when both states have a position.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityMove {
    pub entity: EntityId,
    pub from: EntityState,
    pub to: EntityState,
    pub delta: Option<[f32; 3]>,
}

/// A bitwise change in an entity's linear velocity.
///
/// A side is `None` when that state has no velocity, so an entity that gains or
/// loses its body between the two states is reported with one `None` side.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityVelocityChange {
    pub entity: EntityId,
    pub from: Option<[f32; 3]>,
    pub to: Option<[f32; 3]>,
}

/// Entity changes in ascending entity-id order in every list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EntityDiff {
    pub moved: Vec<EntityMove>,
    pub spawned: Vec<EntityState>,
    pub despawned: Vec<EntityState>,
    pub velocity_changed: Vec<EntityVelocityChange>,
}

fn bits<const N: usize>(value: Option<[f32; N]>) -> Option<[u32; N]> {
    value.map(|array| array.map(f32::to_bits))
}

/// Compares plain entity states without depending on any environment type.
///
/// Inputs may be in any order. Entity ids identify states uniquely; if an input
/// repeats an id, its last state is used. Every entity is covered whatever
/// fields it has: one present in only one input is spawned or despawned, and a
/// shared one is compared field by field. Float comparisons preserve all bits,
/// including the distinction between positive and negative zero. A field that
/// is `None` on both sides is equal, so an entity without a rotation or
/// velocity never appears in `moved` for rotation or in `velocity_changed`; a
/// field present on one side only counts as a change.
pub fn diff_entities(a: &[EntityState], b: &[EntityState]) -> EntityDiff {
    let a: BTreeMap<_, _> = a.iter().map(|state| (state.entity, state)).collect();
    let b: BTreeMap<_, _> = b.iter().map(|state| (state.entity, state)).collect();
    let mut result = EntityDiff::default();
    for (&entity, &from) in &a {
        let Some(&to) = b.get(&entity) else {
            result.despawned.push(*from);
            continue;
        };
        if bits(from.position) != bits(to.position) || bits(from.rotation) != bits(to.rotation) {
            let delta = match (from.position, to.position) {
                (Some(from), Some(to)) => {
                    Some(std::array::from_fn(|index| to[index] - from[index]))
                }
                _ => None,
            };
            result.moved.push(EntityMove {
                entity,
                from: *from,
                to: *to,
                delta,
            });
        }
        if bits(from.linvel) != bits(to.linvel) {
            result.velocity_changed.push(EntityVelocityChange {
                entity,
                from: from.linvel,
                to: to.linvel,
            });
        }
    }
    for (&entity, &state) in &b {
        if !a.contains_key(&entity) {
            result.spawned.push(*state);
        }
    }
    result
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

    fn entity(raw: u64) -> EntityState {
        EntityState {
            entity: EntityId::from_raw(raw).unwrap(),
            position: Some([0.0; 3]),
            rotation: Some([0.0, 0.0, 0.0, 1.0]),
            linvel: Some([0.0; 3]),
        }
    }

    #[test]
    fn entity_diff_is_sorted_and_omits_unchanged_entities() {
        let wall = entity(1);
        let from = entity(3);
        let mut to = from;
        to.position = Some([1.25, -2.0, 0.5]);
        to.linvel = Some([-1.0, 0.0, 2.0]);
        let mut rotated = entity(2);
        rotated.rotation = Some([0.0, 1.0, 0.0, 0.0]);
        let diff = diff_entities(
            &[entity(7), from, wall, entity(2), entity(6)],
            &[entity(9), to, rotated, entity(8), wall],
        );
        assert_eq!(
            diff.moved
                .iter()
                .map(|entry| entry.entity.raw())
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(
            diff.moved[0].delta.map(|delta| delta.map(f32::to_bits)),
            Some([0.0f32.to_bits(); 3])
        );
        assert_eq!(diff.moved[1].from, from);
        assert_eq!(diff.moved[1].to, to);
        assert_eq!(diff.moved[1].delta, Some([1.25, -2.0, 0.5]));
        assert_eq!(
            diff.spawned
                .iter()
                .map(|entry| entry.entity.raw())
                .collect::<Vec<_>>(),
            vec![8, 9]
        );
        assert_eq!(
            diff.despawned
                .iter()
                .map(|entry| entry.entity.raw())
                .collect::<Vec<_>>(),
            vec![6, 7]
        );
        assert_eq!(
            diff.velocity_changed,
            vec![EntityVelocityChange {
                entity: from.entity,
                from: from.linvel,
                to: to.linvel,
            }]
        );
        assert_eq!(diff_entities(&[wall], &[wall]), EntityDiff::default());
    }

    #[test]
    fn entity_diff_compares_pose_and_velocity_bits() {
        let from = entity(1);
        let mut to = from;
        to.position = Some([-0.0, 0.0, 0.0]);
        to.rotation = Some([-0.0, 0.0, 0.0, 1.0]);
        to.linvel = Some([-0.0, 0.0, 0.0]);
        let diff = diff_entities(&[from], &[to]);
        assert_eq!(diff.moved.len(), 1);
        assert_eq!(
            diff.moved[0].from.position.unwrap()[0].to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(
            diff.moved[0].to.position.unwrap()[0].to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(diff.velocity_changed.len(), 1);
        assert!(diff.spawned.is_empty());
        assert!(diff.despawned.is_empty());
    }

    fn marker(raw: u64, position: [f32; 3]) -> EntityState {
        EntityState {
            entity: EntityId::from_raw(raw).unwrap(),
            position: Some(position),
            rotation: None,
            linvel: None,
        }
    }

    fn score(raw: u64) -> EntityState {
        EntityState {
            entity: EntityId::from_raw(raw).unwrap(),
            position: None,
            rotation: None,
            linvel: None,
        }
    }

    #[test]
    fn entity_diff_covers_entities_without_rigid_bodies() {
        let goal = marker(7, [-1.5, 0.0, -4.0]);
        let moved_goal = marker(7, [0.25, 0.0, -4.5]);
        let steady_marker = marker(8, [2.0, 0.0, 2.0]);
        let steady_score = score(9);

        let diff = diff_entities(
            &[steady_score, goal, steady_marker],
            &[steady_marker, moved_goal, steady_score],
        );
        assert_eq!(diff.moved.len(), 1);
        assert_eq!(diff.moved[0].entity, goal.entity);
        assert_eq!(diff.moved[0].from, goal);
        assert_eq!(diff.moved[0].to, moved_goal);
        assert_eq!(diff.moved[0].delta, Some([1.75, 0.0, -0.5]));
        assert!(diff.velocity_changed.is_empty());
        assert!(diff.spawned.is_empty());
        assert!(diff.despawned.is_empty());

        let diff = diff_entities(&[goal, steady_score], &[marker(10, [0.0; 3]), score(11)]);
        assert_eq!(
            diff.despawned
                .iter()
                .map(|entry| entry.entity.raw())
                .collect::<Vec<_>>(),
            vec![7, 9]
        );
        assert_eq!(
            diff.spawned
                .iter()
                .map(|entry| entry.entity.raw())
                .collect::<Vec<_>>(),
            vec![10, 11]
        );
        assert!(diff.moved.is_empty());
        assert!(diff.velocity_changed.is_empty());
    }

    #[test]
    fn entity_diff_reports_fields_gained_or_lost_between_states() {
        let body = entity(4);
        let lost = marker(4, [0.0; 3]);
        let diff = diff_entities(&[body], &[lost]);
        assert_eq!(diff.moved.len(), 1);
        assert_eq!(diff.moved[0].delta, Some([0.0; 3]));
        assert_eq!(
            diff.velocity_changed,
            vec![EntityVelocityChange {
                entity: body.entity,
                from: Some([0.0; 3]),
                to: None,
            }]
        );

        let positioned = marker(5, [1.0, 2.0, 3.0]);
        let diff = diff_entities(&[score(5)], &[positioned]);
        assert_eq!(diff.moved.len(), 1);
        assert_eq!(diff.moved[0].delta, None);
        assert!(diff.velocity_changed.is_empty());
    }
}
