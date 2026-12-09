#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Invariant D13: golden world-hash and observation fixtures, asserted on every
//! CI operating system with the same committed files.
//!
//! For seeds 1, 2 and 3 of both reference environments the test runs a fixed
//! 1,000-tick episode under a deterministic action table and compares the
//! `WorldHash` and a BLAKE3 digest of the observation bytes at ticks 0, 1, 100
//! and 1000 with `tests/golden/trajectories.txt`. One sealed snapshot per
//! environment (seed 1, tick 100) is committed next to it; the test decodes it,
//! replays the remaining 900 ticks and must land on the committed tick-1000
//! values. There are no `cfg(target_os)` branches: Windows and Linux read the
//! same bytes and must produce the same answers.
//!
//! The fixtures change only through an explicit, reviewed act:
//!
//! ```text
//! GOLDEN_REGEN=1 cargo test -p engine-envs --test golden
//! ```
//!
//! Every regeneration needs a WORKLOG entry and a reviewer note (ADR-006).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use engine_core::SimEnv;
use engine_envs::{ArenaConfig, ForageConfig, MultiAgentForage, PhysicsArena};
use engine_snapshot::envelope::WorldSnapshot;

const ARENA: &str = "physics_arena_3d";
const FORAGE: &str = "multi_agent_forage";
const ENV_LABELS: [&str; 2] = [ARENA, FORAGE];
/// Salts pick the action table of each environment. They are chosen so that no seed
/// reaches the goal (or any other episode end) inside the 1,000-tick horizon.
const ARENA_SALT: u64 = 0xA2;
const FORAGE_SALT: u64 = 0xF0;

const SEEDS: [u64; 3] = [1, 2, 3];
const TICKS: [u64; 4] = [0, 1, 100, 1000];
const LAST_TICK: u64 = 1000;
const SNAPSHOT_SEED: u64 = 1;
const SNAPSHOT_TICK: u64 = 100;
/// Each action level is held for this many ticks so agents actually travel.
const HOLD_TICKS: u64 = 20;

const REGEN_VAR: &str = "GOLDEN_REGEN";
const TABLE_FILE: &str = "trajectories.txt";
const FORMAT_VERSION: u32 = 1;

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
}

fn snapshot_path(label: &str) -> PathBuf {
    golden_dir().join(format!(
        "{label}_seed{SNAPSHOT_SEED}_tick{SNAPSHOT_TICK}.snap"
    ))
}

/// Both environments run with an episode limit far beyond the golden horizon;
/// every other setting is the shipped default.
fn arena() -> PhysicsArena {
    PhysicsArena::new(ArenaConfig {
        max_episode_ticks: 100_000,
        ..ArenaConfig::default()
    })
    .unwrap()
}

fn forage() -> MultiAgentForage {
    MultiAgentForage::new(ForageConfig {
        max_episode_ticks: 100_000,
        ..ForageConfig::default()
    })
    .unwrap()
}

fn splitmix64(value: u64) -> u64 {
    let mut x = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Action table: pure integer mixing, then a division by 8, so every value is
/// an exact multiple of 1/8 in `[-1, 1]` and no floating-point library
/// function is involved. `from_tick` is the tick of the state being stepped.
fn fill_action(salt: u64, seed: u64, from_tick: u64, action: &mut [f32]) {
    let phase = from_tick / HOLD_TICKS;
    for (slot, value) in action.iter_mut().enumerate() {
        let mixed = splitmix64(salt ^ splitmix64(seed ^ splitmix64((phase << 16) | slot as u64)));
        let level = i32::try_from((mixed >> 33) % 17).unwrap() - 8;
        *value = level as f32 / 8.0;
    }
}

fn observation_digest(observation: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(observation.len() * 4);
    for value in observation {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    blake3::hash(&bytes).to_hex().to_string()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    env: String,
    seed: u64,
    tick: u64,
    world_hash: String,
    obs_len: usize,
    obs_blake3: String,
}

impl Row {
    fn of<E: SimEnv>(env: &E, label: &str, seed: u64) -> Self {
        Self {
            env: label.to_string(),
            seed,
            tick: env.tick(),
            world_hash: env.world_hash().to_hex(),
            obs_len: env.observation().len(),
            obs_blake3: observation_digest(env.observation()),
        }
    }

    fn line(&self) -> String {
        format!(
            "{} {} {} {} {} {}",
            self.env, self.seed, self.tick, self.world_hash, self.obs_len, self.obs_blake3
        )
    }

    fn parse(line: &str) -> Row {
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(fields.len(), 6, "malformed golden row `{line}`");
        Row {
            env: fields[0].to_string(),
            seed: fields[1].parse().unwrap(),
            tick: fields[2].parse().unwrap(),
            world_hash: fields[3].to_string(),
            obs_len: fields[4].parse().unwrap(),
            obs_blake3: fields[5].to_string(),
        }
    }
}

/// Runs one fixed 1,000-tick episode and records the checkpoint rows.
fn capture<E: SimEnv>(env: &mut E, label: &str, salt: u64, seed: u64) -> Vec<Row> {
    let mut action = vec![0.0f32; env.action_spec().dim];
    let outcome = env.reset(seed).unwrap();
    assert_eq!(outcome.tick, 0);
    let mut rows = vec![Row::of(env, label, seed)];
    for from_tick in 0..LAST_TICK {
        fill_action(salt, seed, from_tick, &mut action);
        let outcome = env.step(&action).unwrap();
        assert_eq!(outcome.tick, from_tick + 1);
        assert!(
            !outcome.terminated && !outcome.truncated,
            "{label} seed {seed} ended at tick {} (terminated {}, truncated {}): change the action salt",
            outcome.tick,
            outcome.terminated,
            outcome.truncated
        );
        if TICKS.contains(&outcome.tick) {
            rows.push(Row::of(env, label, seed));
        }
    }
    let ticks: Vec<u64> = rows.iter().map(|row| row.tick).collect();
    assert_eq!(ticks, TICKS, "checkpoint ticks");
    rows
}

fn generate_rows() -> Vec<Row> {
    let mut rows = Vec::new();
    for seed in SEEDS {
        rows.extend(capture(&mut arena(), ARENA, ARENA_SALT, seed));
    }
    for seed in SEEDS {
        rows.extend(capture(&mut forage(), FORAGE, FORAGE_SALT, seed));
    }
    rows
}

/// Sealed snapshot of one environment at the snapshot tick of the snapshot
/// seed, taken on a dedicated run so the trajectory rows never depend on a
/// `snapshot()` call.
fn capture_snapshot<E: SimEnv>(env: &mut E, salt: u64) -> Vec<u8> {
    let mut action = vec![0.0f32; env.action_spec().dim];
    env.reset(SNAPSHOT_SEED).unwrap();
    for from_tick in 0..SNAPSHOT_TICK {
        fill_action(salt, SNAPSHOT_SEED, from_tick, &mut action);
        env.step(&action).unwrap();
    }
    assert_eq!(env.tick(), SNAPSHOT_TICK);
    env.snapshot().unwrap()
}

fn render_table(rows: &[Row]) -> String {
    let mut text = String::new();
    writeln!(
        text,
        "# engine-envs golden trajectories (INVARIANTS.md D13). Do not edit by hand."
    )
    .unwrap();
    writeln!(
        text,
        "# Regenerate only with GOLDEN_REGEN=1 cargo test -p engine-envs --test golden,"
    )
    .unwrap();
    writeln!(
        text,
        "# then add a WORKLOG entry and a reviewer note (docs/RESEARCH_ADR.md ADR-006)."
    )
    .unwrap();
    writeln!(
        text,
        "# Rows: env seed tick world_hash obs_f32_count obs_blake3 (observation bytes are f32 little-endian)."
    )
    .unwrap();
    writeln!(text, "format {FORMAT_VERSION}").unwrap();
    writeln!(text, "rapier3d {}", engine_physics::RAPIER_VERSION).unwrap();
    for row in rows {
        writeln!(text, "{}", row.line()).unwrap();
    }
    text
}

struct Table {
    format: u32,
    rapier: String,
    rows: Vec<Row>,
}

fn load_table() -> Table {
    let path = golden_dir().join(TABLE_FILE);
    let text = fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "cannot read golden fixture {}: {error}. Fixtures are never created implicitly; \
             run `{REGEN_VAR}=1 cargo test -p engine-envs --test golden` and follow ADR-006",
            path.display()
        )
    });
    let mut format = 0;
    let mut rapier = String::new();
    let mut rows = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(value) = line.strip_prefix("format ") {
            format = value.trim().parse().unwrap();
        } else if let Some(value) = line.strip_prefix("rapier3d ") {
            rapier = value.trim().to_string();
        } else {
            rows.push(Row::parse(line));
        }
    }
    Table {
        format,
        rapier,
        rows,
    }
}

fn find<'a>(rows: &'a [Row], label: &str, seed: u64, tick: u64) -> &'a Row {
    rows.iter()
        .find(|row| row.env == label && row.seed == seed && row.tick == tick)
        .unwrap_or_else(|| panic!("no golden row for {label} seed {seed} tick {tick}"))
}

/// Rewrites every fixture when `GOLDEN_REGEN=1`; runs at most once per process
/// and before any test reads a fixture.
fn regenerate_if_requested() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        if std::env::var(REGEN_VAR).as_deref() != Ok("1") {
            return;
        }
        let dir = golden_dir();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(TABLE_FILE), render_table(&generate_rows())).unwrap();
        fs::write(
            snapshot_path(ARENA),
            capture_snapshot(&mut arena(), ARENA_SALT),
        )
        .unwrap();
        fs::write(
            snapshot_path(FORAGE),
            capture_snapshot(&mut forage(), FORAGE_SALT),
        )
        .unwrap();
        eprintln!(
            "{REGEN_VAR}=1: rewrote {}. Add a WORKLOG entry and a reviewer note before committing (ADR-006).",
            dir.display()
        );
    });
}

#[test]
fn golden_trajectories_match_fixtures() {
    regenerate_if_requested();
    let table = load_table();
    assert_eq!(table.format, FORMAT_VERSION, "golden format version");
    assert_eq!(
        table.rapier,
        engine_physics::RAPIER_VERSION,
        "fixtures were recorded under another rapier3d; regenerate deliberately (ADR-006)"
    );
    let actual = generate_rows();
    assert_eq!(actual.len(), table.rows.len(), "golden row count");
    for (got, want) in actual.iter().zip(&table.rows) {
        assert_eq!(
            got, want,
            "golden mismatch for {} seed {} tick {}: if this change is intended, regenerate with \
             {REGEN_VAR}=1 and follow ADR-006",
            want.env, want.seed, want.tick
        );
    }
}

#[test]
fn golden_fixture_is_complete_and_not_degenerate() {
    regenerate_if_requested();
    let table = load_table();
    assert_eq!(
        table.rows.len(),
        ENV_LABELS.len() * SEEDS.len() * TICKS.len()
    );
    let mut hashes = std::collections::BTreeSet::new();
    for label in ENV_LABELS {
        for seed in SEEDS {
            for tick in TICKS {
                let row = find(&table.rows, label, seed, tick);
                assert_eq!(row.world_hash.len(), 64, "{label} {seed} {tick}");
                assert_eq!(row.obs_blake3.len(), 64, "{label} {seed} {tick}");
                assert!(row.obs_len > 0, "{label} {seed} {tick}");
                assert!(
                    hashes.insert(row.world_hash.clone()),
                    "{label} seed {seed} tick {tick} repeats another row's world hash"
                );
            }
        }
    }
    for label in ENV_LABELS {
        let first = find(&table.rows, label, SEEDS[0], 1000);
        for seed in &SEEDS[1..] {
            let other = find(&table.rows, label, *seed, 1000);
            assert_ne!(first.obs_blake3, other.obs_blake3, "{label} seeds collapse");
        }
    }
}

fn replay_committed_snapshot<E: SimEnv>(label: &str, salt: u64) {
    let table = load_table();
    let path = snapshot_path(label);
    let bytes =
        fs::read(&path).unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let at_capture = find(&table.rows, label, SNAPSHOT_SEED, SNAPSHOT_TICK);
    let at_end = find(&table.rows, label, SNAPSHOT_SEED, LAST_TICK);

    let envelope = WorldSnapshot::decode(&bytes).unwrap();
    assert_eq!(envelope.tick, SNAPSHOT_TICK, "{label} envelope tick");
    assert_eq!(
        envelope.world_hash.to_hex(),
        at_capture.world_hash,
        "{label} envelope hash"
    );

    let mut env = E::from_snapshot(&bytes).unwrap();
    assert_eq!(env.tick(), SNAPSHOT_TICK);
    assert_eq!(Row::of(&env, label, SNAPSHOT_SEED), *at_capture);

    let mut action = vec![0.0f32; env.action_spec().dim];
    for from_tick in SNAPSHOT_TICK..LAST_TICK {
        fill_action(salt, SNAPSHOT_SEED, from_tick, &mut action);
        env.step(&action).unwrap();
    }
    assert_eq!(
        Row::of(&env, label, SNAPSHOT_SEED),
        *at_end,
        "{label}: the committed snapshot no longer replays to the committed tick-1000 hash"
    );
}

#[test]
fn golden_snapshot_replays() {
    regenerate_if_requested();
    replay_committed_snapshot::<PhysicsArena>(ARENA, ARENA_SALT);
    replay_committed_snapshot::<MultiAgentForage>(FORAGE, FORAGE_SALT);
}

#[test]
fn golden_snapshot_bytes_match_fresh_capture() {
    regenerate_if_requested();
    for (label, fresh) in [
        (ARENA, capture_snapshot(&mut arena(), ARENA_SALT)),
        (FORAGE, capture_snapshot(&mut forage(), FORAGE_SALT)),
    ] {
        let path = snapshot_path(label);
        let committed = fs::read(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        assert_eq!(
            fresh.len(),
            committed.len(),
            "{label}: sealed snapshot length changed"
        );
        assert!(
            fresh == committed,
            "{label}: a freshly captured sealed snapshot differs from the committed bytes; \
             the snapshot encoding is frozen (ADR-006)"
        );
    }
}
