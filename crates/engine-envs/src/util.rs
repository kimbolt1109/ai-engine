//! Shared deterministic helpers for the reference environments.

use std::cell::Cell;

use engine_core::hash::HashingSink;
use engine_core::{
    CanonicalHasher, CanonicalWriter, CoreError, DeterministicRng, SimClock, World, WorldHash,
};
use engine_physics::PhysicsWorld;
use engine_snapshot::envelope::WorldSnapshot;

/// Payload layout version shared by all environments. Version 3 added the
/// `envs::Role` component to every world (P3-M2). Version 4 (P4-M1) carries
/// the environment tag as a string (`"physics_arena_3d"`, …) instead of the
/// u8 tag, so third-party envs register by name; version 3 payloads are
/// rejected by name and never misread.
pub(crate) const PAYLOAD_VERSION: u8 = 4;
/// Frozen hash-layout version written by `hash_state`. The world hash must
/// not move when the payload encoding does (P4-M1), so this stays 3 and the
/// hash keeps the u8 tag bytes below.
const HASH_LAYOUT_VERSION: u8 = 3;
/// Hash tag byte for the arena (frozen hash layout, see above).
pub(crate) const ARENA_TAG: u8 = 1;
/// Hash tag byte for forage (frozen hash layout, see above).
pub(crate) const FORAGE_TAG: u8 = 2;

/// Rotation of the body's local +Z axis around the Y axis.
pub(crate) fn yaw_from_rotation(rotation: [f32; 4]) -> f32 {
    let [x, y, z, w] = rotation;
    let forward_x = 2.0 * (x * z + w * y);
    let forward_z = 1.0 - 2.0 * (x * x + y * y);
    libm::atan2f(forward_x, forward_z)
}

pub(crate) fn forward_from_yaw(yaw: f32) -> [f32; 3] {
    [libm::sinf(yaw), 0.0, libm::cosf(yaw)]
}

pub(crate) fn right_from_yaw(yaw: f32) -> [f32; 3] {
    [libm::cosf(yaw), 0.0, -libm::sinf(yaw)]
}

pub(crate) fn horizontal_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dz = a[2] - b[2];
    (dx * dx + dz * dz).sqrt()
}

pub(crate) fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

thread_local! {
    static WORLD_HASHES: Cell<u64> = const { Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// Envelope checksum verifications on this thread, for the tests that pin
    /// "verify once" on the restore paths.
    pub(crate) static ENVELOPE_OPENS: Cell<u64> = const { Cell::new(0) };
}

/// Number of canonical environment hashes computed on the calling thread since
/// it started. A diagnostic that never feeds back into a simulation: tests use
/// it to prove that skipped hashes really are skipped (`HashPolicy::OnDemand`,
/// multi-tick protocol steps).
pub fn world_hash_computations() -> u64 {
    WORLD_HASHES.with(Cell::get)
}

/// Canonical hash of one environment state.
pub(crate) fn hash_state(
    tag: u8,
    config_hash: WorldHash,
    done: bool,
    clock: &SimClock,
    rng: &DeterministicRng,
    world: &World,
    physics: &PhysicsWorld,
) -> WorldHash {
    WORLD_HASHES.with(|count| count.set(count.get().wrapping_add(1)));
    let mut hasher = CanonicalHasher::new();
    hasher.write_u8(HASH_LAYOUT_VERSION);
    hasher.write_u8(tag);
    hasher.write_bytes(config_hash.as_bytes());
    hasher.write_bool(done);
    let mut sink = HashingSink::new(&mut hasher);
    clock.encode(&mut sink);
    rng.state().encode(&mut sink);
    world.encode(&mut sink);
    physics.hash_into(&mut hasher);
    hasher.finish()
}

/// Builds the inner payload shared by every environment snapshot.
pub(crate) fn build_payload(
    tag: &str,
    header: impl FnOnce(&mut CanonicalWriter),
    clock: &SimClock,
    rng: &DeterministicRng,
    world: &World,
    physics: &PhysicsWorld,
    extra: impl FnOnce(&mut CanonicalWriter),
) -> Result<Vec<u8>, CoreError> {
    let physics_bytes = physics
        .snapshot()
        .map_err(|error| CoreError::Snapshot(error.to_string()))?;
    let mut writer = CanonicalWriter::with_capacity(256 + physics_bytes.len());
    writer.write_u8(PAYLOAD_VERSION);
    writer.write_str(tag);
    header(&mut writer);
    clock.encode(&mut writer);
    rng.state().encode(&mut writer);
    writer.write_bytes(&world.encode_to_vec());
    writer.write_bytes(&physics_bytes);
    extra(&mut writer);
    Ok(writer.into_bytes())
}

/// Seals a payload into a checksummed envelope.
pub(crate) fn seal(
    tick: u64,
    world_hash: WorldHash,
    payload: Vec<u8>,
) -> Result<Vec<u8>, CoreError> {
    WorldSnapshot::new(tick, world_hash, payload)
        .encode()
        .map_err(|error| CoreError::Snapshot(error.to_string()))
}

/// Decodes an envelope and verifies its checksum.
pub(crate) fn open(bytes: &[u8]) -> Result<WorldSnapshot, CoreError> {
    #[cfg(test)]
    ENVELOPE_OPENS.with(|count| count.set(count.get() + 1));
    WorldSnapshot::decode(bytes).map_err(|error| CoreError::Snapshot(error.to_string()))
}
