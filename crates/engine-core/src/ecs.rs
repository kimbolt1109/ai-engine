//! Typed ECS with canonical, entity-ordered storage.
//!
//! Storage is one `BTreeMap<EntityId, T>` per component type. That choice is
//! deliberate: iteration is always ordered by `EntityId`, the same on every
//! run and every machine, and a snapshot can be encoded and restored exactly.
//! There is no hash map iteration anywhere in the simulation path.
//!
//! ```
//! use engine_core::{Component, World, CanonicalReader, CoreError};
//! use engine_core::binio::CanonicalSink;
//!
//! #[derive(Clone, Debug, PartialEq)]
//! struct Health(f32);
//!
//! impl Component for Health {
//!     const NAME: &'static str = "demo::Health";
//!     fn encode<S: CanonicalSink + ?Sized>(&self, w: &mut S) { w.write_f32(self.0); }
//!     fn decode(r: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
//!         Ok(Health(r.read_f32()?))
//!     }
//! }
//!
//! let mut world = World::new();
//! world.register::<Health>();
//! let entity = world.spawn();
//! world.insert(entity, Health(100.0)).unwrap();
//! assert_eq!(world.get::<Health>(entity), Some(&Health(100.0)));
//! ```

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};

use crate::binio::{CanonicalReader, CanonicalSink, CanonicalWriter};
use crate::entity::{EntityAllocator, EntityId};
use crate::error::CoreError;
use crate::hash::WorldHash;

/// Current binary layout of a canonical world encoding.
pub const WORLD_FORMAT_VERSION: u8 = 1;

/// A component is plain data with a canonical codec.
///
/// The codec is what makes bit-exact snapshots and hashes possible: floats go
/// through the canonical sink, which normalises `-0.0` and rejects NaN.
pub trait Component: Clone + Send + Sync + 'static {
    const NAME: &'static str;
    fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S);
    fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError>
    where
        Self: Sized;
}

#[derive(Clone)]
struct Column<T: Component> {
    entries: BTreeMap<EntityId, T>,
}

impl<T: Component> Default for Column<T> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }
}

trait ColumnAccess: Send + Sync {
    fn name(&self) -> &'static str;
    fn len(&self) -> usize;
    fn encode_entries(&self, writer: &mut dyn CanonicalSink);
    fn decode_entries(
        &mut self,
        reader: &mut CanonicalReader<'_>,
        count: usize,
    ) -> Result<(), CoreError>;
    fn remove(&mut self, entity: EntityId) -> bool;
    fn first_dead_entity(&self, alive: &BTreeSet<EntityId>) -> Option<EntityId>;
    fn empty_clone(&self) -> Box<dyn ColumnAccess>;
    /// Deep copy of the column, entries included.
    fn clone_box(&self) -> Box<dyn ColumnAccess>;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: Component> ColumnAccess for Column<T> {
    fn name(&self) -> &'static str {
        T::NAME
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn encode_entries(&self, writer: &mut dyn CanonicalSink) {
        for (entity, component) in &self.entries {
            writer.write_u64(entity.raw());
            component.encode(writer);
        }
    }

    fn decode_entries(
        &mut self,
        reader: &mut CanonicalReader<'_>,
        count: usize,
    ) -> Result<(), CoreError> {
        for _ in 0..count {
            let raw = reader.read_u64()?;
            let entity = EntityId::from_raw(raw).ok_or_else(|| {
                CoreError::InvalidData(format!("encoded entity id {raw} is invalid"))
            })?;
            if self.entries.contains_key(&entity) {
                return Err(CoreError::DuplicateEntity(entity));
            }
            let component = T::decode(reader)?;
            self.entries.insert(entity, component);
        }
        Ok(())
    }

    fn remove(&mut self, entity: EntityId) -> bool {
        self.entries.remove(&entity).is_some()
    }

    fn first_dead_entity(&self, alive: &BTreeSet<EntityId>) -> Option<EntityId> {
        self.entries
            .keys()
            .copied()
            .find(|entity| !alive.contains(entity))
    }

    fn empty_clone(&self) -> Box<dyn ColumnAccess> {
        Box::new(Self::default())
    }

    fn clone_box(&self) -> Box<dyn ColumnAccess> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Entity/component world with canonical ordering.
pub struct World {
    allocator: EntityAllocator,
    alive: BTreeSet<EntityId>,
    columns: BTreeMap<&'static str, Box<dyn ColumnAccess>>,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

/// Deep copy: allocator, live set and every component column. The copy encodes
/// to the same bytes and hashes to the same digest as the original, and the two
/// never share state.
impl Clone for World {
    fn clone(&self) -> Self {
        Self {
            allocator: self.allocator,
            alive: self.alive.clone(),
            columns: self
                .columns
                .iter()
                .map(|(name, column)| (*name, column.clone_box()))
                .collect(),
        }
    }
}

impl World {
    pub fn new() -> Self {
        Self {
            allocator: EntityAllocator::new(),
            alive: BTreeSet::new(),
            columns: BTreeMap::new(),
        }
    }

    /// Registers a component type. Idempotent. Every component type used by an
    /// environment must be registered before it is decoded from a snapshot.
    pub fn register<T: Component>(&mut self) {
        let name = T::NAME;
        let _ = self
            .columns
            .entry(name)
            .or_insert_with(|| Box::new(Column::<T>::default()));
    }

    pub fn is_registered<T: Component>(&self) -> bool {
        self.columns.contains_key(T::NAME)
    }

    pub fn component_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.columns.keys().copied()
    }

    /// Allocates a new live entity with no components.
    pub fn spawn(&mut self) -> EntityId {
        let entity = self.allocator.allocate();
        self.alive.insert(entity);
        entity
    }

    /// Removes an entity and all of its components.
    pub fn despawn(&mut self, entity: EntityId) -> bool {
        if !self.alive.remove(&entity) {
            return false;
        }
        for column in self.columns.values_mut() {
            let _ = column.remove(entity);
        }
        true
    }

    pub fn is_alive(&self, entity: EntityId) -> bool {
        self.alive.contains(&entity)
    }

    pub fn len(&self) -> usize {
        self.alive.len()
    }

    pub fn is_empty(&self) -> bool {
        self.alive.is_empty()
    }

    /// Live entities in canonical ascending order.
    pub fn entities(&self) -> impl Iterator<Item = EntityId> + '_ {
        self.alive.iter().copied()
    }

    pub fn insert<T: Component>(
        &mut self,
        entity: EntityId,
        component: T,
    ) -> Result<(), CoreError> {
        if !self.alive.contains(&entity) {
            return Err(CoreError::EntityNotAlive(entity));
        }
        match self.column_mut::<T>() {
            Some(column) => {
                column.entries.insert(entity, component);
                Ok(())
            }
            None => Err(CoreError::UnknownComponent(T::NAME.to_string())),
        }
    }

    pub fn get<T: Component>(&self, entity: EntityId) -> Option<&T> {
        self.column::<T>()?.entries.get(&entity)
    }

    pub fn get_mut<T: Component>(&mut self, entity: EntityId) -> Option<&mut T> {
        self.column_mut::<T>()?.entries.get_mut(&entity)
    }

    pub fn remove<T: Component>(&mut self, entity: EntityId) -> Option<T> {
        self.column_mut::<T>()?.entries.remove(&entity)
    }

    /// Entities carrying `T`, ascending by id.
    pub fn query<T: Component>(&self) -> impl Iterator<Item = (EntityId, &T)> + '_ {
        self.column::<T>().into_iter().flat_map(|column| {
            column
                .entries
                .iter()
                .map(|(entity, value)| (*entity, value))
        })
    }

    /// Mutable entities carrying `T`, ascending by id.
    pub fn query_mut<T: Component>(&mut self) -> impl Iterator<Item = (EntityId, &mut T)> + '_ {
        self.column_mut::<T>().into_iter().flat_map(|column| {
            column
                .entries
                .iter_mut()
                .map(|(entity, value)| (*entity, value))
        })
    }

    /// Entities carrying both `A` and `B`, ascending by `A`'s entity id.
    pub fn query2<A: Component, B: Component>(
        &self,
    ) -> impl Iterator<Item = (EntityId, &A, &B)> + '_ {
        self.query::<A>()
            .filter_map(move |(entity, a)| self.get::<B>(entity).map(|b| (entity, a, b)))
    }

    /// Aggregates an arbitrary field from every component of type `T`.
    pub fn reduce<T: Component, R>(&self, init: R, mut f: impl FnMut(R, EntityId, &T) -> R) -> R {
        let mut accumulator = init;
        for (entity, value) in self.query::<T>() {
            accumulator = f(accumulator, entity, value);
        }
        accumulator
    }

    fn column<T: Component>(&self) -> Option<&Column<T>> {
        self.columns
            .get(T::NAME)?
            .as_any()
            .downcast_ref::<Column<T>>()
    }

    fn column_mut<T: Component>(&mut self) -> Option<&mut Column<T>> {
        self.columns
            .get_mut(T::NAME)?
            .as_any_mut()
            .downcast_mut::<Column<T>>()
    }

    /// Canonical encoding of the whole world: format version, allocator state,
    /// live ids, then every registered column in name order.
    pub fn encode<S: CanonicalSink>(&self, writer: &mut S) {
        writer.write_u8(WORLD_FORMAT_VERSION);
        writer.write_u64(self.allocator.next_raw());
        writer.write_u32(self.alive.len() as u32);
        for entity in &self.alive {
            writer.write_u64(entity.raw());
        }
        writer.write_u32(self.columns.len() as u32);
        for (name, column) in &self.columns {
            writer.write_str(name);
            writer.write_u32(column.len() as u32);
            column.encode_entries(writer);
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut writer = CanonicalWriter::with_capacity(256 + self.len() * 64);
        self.encode(&mut writer);
        writer.into_bytes()
    }

    /// Replaces this world with the state in `reader`. Decoding is
    /// transactional: on any error the current world is left untouched.
    pub fn decode(&mut self, reader: &mut CanonicalReader<'_>) -> Result<(), CoreError> {
        let version = reader.read_u8()?;
        if version != WORLD_FORMAT_VERSION {
            return Err(CoreError::UnsupportedVersion(version));
        }
        let next = reader.read_u64()?;
        let alive_count = reader.read_u32()? as usize;
        let mut alive = BTreeSet::new();
        for _ in 0..alive_count {
            let raw = reader.read_u64()?;
            let entity = EntityId::from_raw(raw).ok_or_else(|| {
                CoreError::InvalidData(format!("encoded entity id {raw} is invalid"))
            })?;
            if !alive.insert(entity) {
                return Err(CoreError::DuplicateEntity(entity));
            }
        }
        let highest_alive = alive.iter().next_back().map(|entity| entity.raw());
        if let Some(highest) = highest_alive {
            if next <= highest {
                return Err(CoreError::InvalidData(format!(
                    "allocator next id {next} is not above live entity {highest}"
                )));
            }
        }

        let column_count = reader.read_u32()? as usize;
        let mut columns: BTreeMap<&'static str, Box<dyn ColumnAccess>> = BTreeMap::new();
        for _ in 0..column_count {
            let name = reader.read_str()?;
            let count = reader.read_u32()? as usize;
            let source = self
                .columns
                .get(name)
                .ok_or_else(|| CoreError::UnknownComponent(name.to_string()))?;
            if columns.contains_key(source.name()) {
                return Err(CoreError::InvalidData(format!(
                    "component `{name}` appears twice in the encoding"
                )));
            }
            let mut column = source.empty_clone();
            column.decode_entries(reader, count)?;
            if let Some(orphan) = column.first_dead_entity(&alive) {
                return Err(CoreError::OrphanComponent(name.to_string(), orphan));
            }
            columns.insert(source.name(), column);
        }

        let mut allocator = EntityAllocator::new();
        allocator.set_next_raw(next)?;
        self.allocator = allocator;
        self.alive = alive;
        self.columns = columns;
        Ok(())
    }

    /// Decodes a world from canonical bytes, rejecting trailing garbage.
    /// Transactional: on any error, including trailing bytes, `self` is
    /// unchanged.
    pub fn decode_from_slice(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let mut reader = CanonicalReader::new(bytes);
        let mut decoded = self.empty_like();
        decoded.decode(&mut reader)?;
        reader.ensure_end()?;
        *self = decoded;
        Ok(())
    }

    /// A world with the same registered component types but no entities.
    fn empty_like(&self) -> Self {
        Self {
            allocator: EntityAllocator::new(),
            alive: BTreeSet::new(),
            columns: self
                .columns
                .iter()
                .map(|(name, column)| (*name, column.empty_clone()))
                .collect(),
        }
    }

    /// Canonical BLAKE3 digest of this world.
    pub fn hash(&self) -> WorldHash {
        WorldHash::of_bytes(&self.encode_to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct Position {
        x: f32,
        y: f32,
        z: f32,
    }

    impl Component for Position {
        const NAME: &'static str = "test::Position";
        fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
            writer.write_f32(self.x);
            writer.write_f32(self.y);
            writer.write_f32(self.z);
        }
        fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
            Ok(Self {
                x: reader.read_f32()?,
                y: reader.read_f32()?,
                z: reader.read_f32()?,
            })
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    struct Label {
        name: String,
    }

    impl Component for Label {
        const NAME: &'static str = "test::Label";
        fn encode<S: CanonicalSink + ?Sized>(&self, writer: &mut S) {
            writer.write_str(&self.name);
        }
        fn decode(reader: &mut CanonicalReader<'_>) -> Result<Self, CoreError> {
            Ok(Self {
                name: reader.read_str()?.to_string(),
            })
        }
    }

    fn demo_world() -> (World, EntityId, EntityId) {
        let mut world = World::new();
        world.register::<Position>();
        world.register::<Label>();
        let a = world.spawn();
        let b = world.spawn();
        world
            .insert(
                a,
                Position {
                    x: 1.0,
                    y: 2.0,
                    z: 3.0,
                },
            )
            .unwrap();
        world
            .insert(
                b,
                Label {
                    name: "target".to_string(),
                },
            )
            .unwrap();
        world
            .insert(
                b,
                Position {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
            )
            .unwrap();
        (world, a, b)
    }

    #[test]
    fn query_is_sorted_by_entity_id() {
        let (world, a, b) = demo_world();
        let ids: Vec<EntityId> = world.query::<Position>().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![a, b]);
        assert!(a < b);
    }

    #[test]
    fn insert_requires_registered_component_and_live_entity() {
        let mut world = World::new();
        let entity = world.spawn();
        assert!(matches!(
            world.insert(entity, Label { name: "x".into() }),
            Err(CoreError::UnknownComponent(_))
        ));
        world.register::<Label>();
        let dead = world.spawn();
        assert!(world.despawn(dead));
        assert!(matches!(
            world.insert(dead, Label { name: "x".into() }),
            Err(CoreError::EntityNotAlive(_))
        ));
    }

    #[test]
    fn despawn_removes_components() {
        let (mut world, a, _) = demo_world();
        assert_eq!(world.len(), 2);
        assert!(world.despawn(a));
        assert_eq!(world.len(), 1);
        assert!(world.get::<Position>(a).is_none());
        assert!(!world.despawn(a));
    }

    #[test]
    fn encode_decode_roundtrip_is_hash_identical() {
        let (world, _, _) = demo_world();
        let bytes = world.encode_to_vec();
        let hash = world.hash();

        let mut restored = World::new();
        restored.register::<Position>();
        restored.register::<Label>();
        restored.decode_from_slice(&bytes).unwrap();

        assert_eq!(restored.hash(), hash);
        assert_eq!(restored.encode_to_vec(), bytes);
        assert_eq!(restored.len(), world.len());
    }

    #[test]
    fn decode_rejects_orphan_components() {
        let (world, _, _) = demo_world();
        let bytes = world.encode_to_vec();
        // Remove the two live ids, leaving components orphaned, and force the
        // allocator high enough that the encoding stays structurally valid.
        let mut writer = CanonicalWriter::new();
        writer.write_u8(WORLD_FORMAT_VERSION);
        writer.write_u64(99);
        writer.write_u32(0);
        writer.write_u32(world.component_names().count() as u32);
        for name in world.component_names() {
            writer.write_str(name);
            writer.write_u32(1);
            writer.write_u64(1);
            // Component payload for each registered type (Position then Label
            // in canonical name order): "test::Label" < "test::Position".
            if name == "test::Label" {
                writer.write_str("orphan");
            } else {
                writer.write_f32(0.0);
                writer.write_f32(0.0);
                writer.write_f32(0.0);
            }
        }
        let mut restored = World::new();
        restored.register::<Position>();
        restored.register::<Label>();
        assert!(matches!(
            restored.decode_from_slice(&writer.into_bytes()),
            Err(CoreError::OrphanComponent(_, _))
        ));
        // Original world untouched, and the valid encoding still decodes.
        assert!(restored.decode_from_slice(&bytes).is_ok());
    }

    #[test]
    fn decode_is_transactional_on_unknown_component() {
        let (world, _, _) = demo_world();
        let bytes = world.encode_to_vec();
        let mut target = World::new();
        target.register::<Position>();
        let before = target.hash();
        assert!(matches!(
            target.decode_from_slice(&bytes),
            Err(CoreError::UnknownComponent(_))
        ));
        assert_eq!(target.hash(), before);
    }

    #[test]
    fn decode_with_trailing_bytes_is_transactional() {
        let (world, _, _) = demo_world();
        let mut bytes = world.encode_to_vec();
        bytes.push(0);
        let mut target = World::new();
        target.register::<Position>();
        target.register::<Label>();
        let before = target.hash();
        assert!(matches!(
            target.decode_from_slice(&bytes),
            Err(CoreError::TrailingBytes(1))
        ));
        assert_eq!(target.hash(), before);
    }

    #[test]
    fn negative_zero_does_not_change_hash() {
        let mut world = World::new();
        world.register::<Position>();
        let entity = world.spawn();
        world
            .insert(
                entity,
                Position {
                    x: -0.0,
                    y: 0.0,
                    z: 0.0,
                },
            )
            .unwrap();
        let first = world.hash();
        world.get_mut::<Position>(entity).unwrap().x = 0.0;
        assert_eq!(world.hash(), first);
    }

    #[test]
    fn query_mut_updates_in_place() {
        let (mut world, a, _) = demo_world();
        for (_, position) in world.query_mut::<Position>() {
            position.y += 10.0;
        }
        assert_eq!(world.get::<Position>(a).unwrap().y, 12.0);
    }

    #[test]
    fn clone_is_deep_and_encodes_identically() {
        let (mut world, a, b) = demo_world();
        let copy = world.clone();
        assert_eq!(copy.encode_to_vec(), world.encode_to_vec());
        assert_eq!(copy.hash(), world.hash());
        assert!(copy.is_registered::<Position>() && copy.is_registered::<Label>());

        // Mutating the original in every way must leave the copy untouched.
        let before = copy.hash();
        world.get_mut::<Position>(a).unwrap().x = 99.0;
        assert!(world.despawn(b));
        let c = world.spawn();
        world
            .insert(
                c,
                Label {
                    name: "late".into(),
                },
            )
            .unwrap();
        assert_ne!(world.hash(), before);
        assert_eq!(copy.hash(), before);
        assert_eq!(copy.get::<Position>(a).unwrap().x, 1.0);
        assert!(copy.is_alive(b));

        // The copy allocates the same next entity id the original would have.
        let mut copy = copy;
        let (reference, _, _) = demo_world();
        let mut reference = reference;
        assert_eq!(copy.spawn(), reference.spawn());
    }
}
