//! Fixed-seed workloads. Every child returns one sample per metric; only the
//! parent aggregates across repetitions and decides which reports to write.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use engine_core::{EntityId, EnvError, HashPolicy, SimEnv, Snapshotable};
use engine_envs::{AnyEnv, ArenaConfig, EnvKind, PhysicsArena, Registry};
use engine_physics::{BodyDesc, BodyKind, ColliderShape, PhysicsWorld};
use engine_protocol::server::ServerLimits;
use engine_protocol::EngineServer;
use engine_scene::{SceneEnv, SceneSpec};
use engine_snapshot::envelope::WorldSnapshot;
use engine_snapshot::store::SnapshotStore;
use engine_vec::VecWorld;
use serde_json::{json, Value};

use crate::BenchResult;

const MB: f64 = 1_048_576.0;
const PERIOD: usize = 64;
const SCRIPT_VALUES: [f32; 32] = [
    0.0, 0.25, -0.5, 0.75, -1.0, 0.125, 0.5, -0.75, 1.0, -0.25, 0.375, -0.625, 0.875, -0.125,
    0.625, -0.375, -0.875, 0.5, 0.125, -0.25, 0.75, -0.5, 0.0, 1.0, -0.625, 0.375, -0.125, 0.875,
    -0.75, 0.625, -1.0, 0.25,
];

pub(crate) struct GridCell {
    pub(crate) env: &'static str,
    pub(crate) num_envs: usize,
    pub(crate) threads: usize,
    pub(crate) metric: String,
}

pub(crate) fn grid_cells() -> Vec<GridCell> {
    let mut cells = Vec::with_capacity(24);
    for env in ["arena", "forage"] {
        for num_envs in [64, 256, 1024] {
            for threads in [1, 2, 4, 8] {
                cells.push(GridCell {
                    env,
                    num_envs,
                    threads,
                    metric: format!("vec.{env}.zero.e{num_envs}.t{threads}.env_steps_per_sec"),
                });
            }
        }
    }
    cells
}

pub(crate) fn run(mode: &str) -> BenchResult<Value> {
    match mode {
        "throughput" => throughput(),
        "snapshot" => snapshots(),
        "search" => search(),
        "single100" => single_memory(100),
        "single1000" => single_memory(1_000),
        "vec128" => vector_memory(128),
        "vec256" => vector_memory(256),
        "stability" => stability(),
        "vision" => vision(),
        "dyn64" => dyn64(),
        "scene_bench" => scene_bench(),
        "door" => door_bench(),
        other => Err(format!("unknown child mode `{other}`").into()),
    }
}

fn response(metrics: BTreeMap<String, f64>) -> Value {
    json!({"metrics": metrics, "checks": []})
}

fn scripted_actions(columns: usize) -> Vec<f32> {
    (0..PERIOD)
        .flat_map(|row| {
            (0..columns).map(move |column| {
                SCRIPT_VALUES[(row * 7 + column * 11 + row * column) % SCRIPT_VALUES.len()]
            })
        })
        .collect()
}

struct SearchSample {
    elapsed_ms: f64,
    calls: u64,
    response_bytes: usize,
    env_delta: u64,
    outcomes: Vec<(String, u32)>,
}

fn protocol_call(
    server: &mut EngineServer,
    method: &str,
    params: Value,
) -> BenchResult<(Value, usize)> {
    let request = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
    let line = server
        .handle_line(&request.to_string())
        .ok_or_else(|| format!("{method} returned no response"))?;
    let bytes = line.len();
    let response: Value = serde_json::from_str(&line)?;
    if let Some(error) = response.get("error") {
        return Err(format!("{method} failed: {error}").into());
    }
    let result = response
        .get("result")
        .cloned()
        .ok_or_else(|| format!("{method} omitted its result"))?;
    Ok((result, bytes))
}

fn protocol_u64(value: &Value, key: &str) -> BenchResult<u64> {
    value[key]
        .as_u64()
        .ok_or_else(|| format!("protocol response omitted integer `{key}`").into())
}

fn protocol_env_count(server: &mut EngineServer) -> BenchResult<u64> {
    let (value, _) = protocol_call(server, "env/list", json!({}))?;
    protocol_u64(&value, "count")
}

fn search_outcome(value: &Value, hash_key: &str, reward_key: &str) -> BenchResult<(String, u32)> {
    let hash = value[hash_key]
        .as_str()
        .ok_or_else(|| format!("protocol response omitted `{hash_key}`"))?;
    let reward = value[reward_key]
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("protocol response omitted finite `{reward_key}`"))?;
    Ok((hash.to_string(), (reward as f32).to_bits()))
}

fn sequential_search(
    server: &mut EngineServer,
    snapshot_id: u64,
    actions: &[Vec<f32>],
) -> BenchResult<SearchSample> {
    let before = protocol_env_count(server)?;
    let mut forks = Vec::with_capacity(actions.len());
    let mut outcomes = Vec::with_capacity(actions.len());
    let mut response_bytes = 0;
    let mut calls = 0;
    let started = Instant::now();
    for action in actions {
        let (forked, bytes) =
            protocol_call(server, "snapshot/fork", json!({"snapshot_id": snapshot_id}))?;
        response_bytes += bytes;
        calls += 1;
        let env_id = protocol_u64(&forked, "new_env_id")?;
        forks.push(env_id);
        let (stepped, bytes) = protocol_call(
            server,
            "env/step",
            json!({"env_id": env_id, "action": action, "ticks": 60}),
        )?;
        response_bytes += bytes;
        calls += 1;
        outcomes.push(search_outcome(&stepped, "world_hash", "reward")?);
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let env_delta = protocol_env_count(server)?
        .checked_sub(before)
        .ok_or("sequential search unexpectedly removed an environment")?;
    for env_id in forks {
        protocol_call(server, "env/close", json!({"env_id": env_id}))?;
    }
    if protocol_env_count(server)? != before {
        return Err("sequential search cleanup did not restore the environment count".into());
    }
    Ok(SearchSample {
        elapsed_ms,
        calls,
        response_bytes,
        env_delta,
        outcomes,
    })
}

fn rollout_search(
    server: &mut EngineServer,
    snapshot_id: u64,
    actions: &[Vec<f32>],
) -> BenchResult<SearchSample> {
    let before = protocol_env_count(server)?;
    let branches: Vec<_> = actions
        .iter()
        .map(|action| json!({"schedule": [{"action": action, "ticks": 60}]}))
        .collect();
    let started = Instant::now();
    let (rolled, response_bytes) = protocol_call(
        server,
        "search/rollout",
        json!({"snapshot_id": snapshot_id, "branches": branches, "return": ["reward_sum", "final_hash"]}),
    )?;
    let results = rolled["results"]
        .as_array()
        .ok_or("rollout omitted results")?;
    let outcomes = results
        .iter()
        .map(|result| search_outcome(result, "final_hash", "reward_sum"))
        .collect::<BenchResult<Vec<_>>>()?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let env_delta = protocol_env_count(server)?
        .checked_sub(before)
        .ok_or("rollout unexpectedly removed an environment")?;
    Ok(SearchSample {
        elapsed_ms,
        calls: 1,
        response_bytes,
        env_delta,
        outcomes,
    })
}

fn verify_search(sequential: &SearchSample, rollout: &SearchSample) -> BenchResult<()> {
    if sequential.outcomes.len() != 64 || rollout.outcomes.len() != 64 {
        return Err("search benchmark did not return exactly 64 outcomes per path".into());
    }
    for (branch, (sequential, rollout)) in sequential
        .outcomes
        .iter()
        .zip(&rollout.outcomes)
        .enumerate()
    {
        if sequential != rollout {
            return Err(format!("search branch {branch} hash/reward bits differ: sequential={sequential:?}, rollout={rollout:?}").into());
        }
    }
    if sequential.calls != 128
        || rollout.calls != 1
        || sequential.env_delta != 64
        || rollout.env_delta != 0
    {
        return Err(
            "search benchmark call counts or environment deltas differ from 128/1 and 64/0".into(),
        );
    }
    Ok(())
}

fn search() -> BenchResult<Value> {
    let mut server = EngineServer::with_threads(ServerLimits::default(), 8)?;
    let (created, _) = protocol_call(
        &mut server,
        "env/create",
        json!({"env_type": "physics_arena_3d", "seed": 7}),
    )?;
    let env_id = protocol_u64(&created, "env_id")?;
    let (snapshot, _) = protocol_call(&mut server, "snapshot/create", json!({"env_id": env_id}))?;
    let snapshot_id = protocol_u64(&snapshot, "snapshot_id")?;
    let actions: Vec<Vec<f32>> = scripted_actions(3)
        .as_chunks::<3>()
        .0
        .iter()
        .map(|action| action.to_vec())
        .collect();
    let warm_sequential = sequential_search(&mut server, snapshot_id, &actions)?;
    let warm_rollout = rollout_search(&mut server, snapshot_id, &actions)?;
    verify_search(&warm_sequential, &warm_rollout)?;
    let sequential = sequential_search(&mut server, snapshot_id, &actions)?;
    let rollout = rollout_search(&mut server, snapshot_id, &actions)?;
    verify_search(&sequential, &rollout)?;
    let mut metrics = BTreeMap::new();
    for (label, sample) in [("sequential", sequential), ("rollout", rollout)] {
        metrics.insert(format!("search.arena.{label}_ms"), sample.elapsed_ms);
        metrics.insert(format!("search.arena.{label}_calls"), sample.calls as f64);
        metrics.insert(
            format!("search.arena.{label}_response_bytes"),
            sample.response_bytes as f64,
        );
        metrics.insert(
            format!("search.arena.{label}_env_delta"),
            sample.env_delta as f64,
        );
    }
    Ok(response(metrics))
}

fn throughput() -> BenchResult<Value> {
    let mut metrics = BTreeMap::new();
    for (label, kind) in [
        ("arena", EnvKind::PhysicsArena3d),
        ("forage", EnvKind::MultiAgentForage),
    ] {
        for (mode, policy) in [
            ("zero", HashPolicy::EveryTick),
            ("scripted", HashPolicy::EveryTick),
            ("zero.ondemand", HashPolicy::OnDemand),
        ] {
            let mut world = VecWorld::new(1, 7, 1, || AnyEnv::new(kind))?;
            world.set_hash_policy(policy);
            let columns = world.num_envs() * world.action_dim();
            let actions = if mode == "scripted" {
                scripted_actions(columns)
            } else {
                vec![0.0; PERIOD * columns]
            };
            for tick in 0..300 {
                let start = tick % PERIOD * columns;
                world.step(&actions[start..start + columns])?;
            }
            let started = Instant::now();
            for tick in 0..3_000 {
                let start = tick % PERIOD * columns;
                world.step(&actions[start..start + columns])?;
            }
            let elapsed = started.elapsed();
            metrics.insert(
                format!("st.{label}.{mode}.ticks_per_sec"),
                3_000.0 / elapsed.as_secs_f64(),
            );
        }
    }
    for cell in grid_cells() {
        let kind = if cell.env == "arena" {
            EnvKind::PhysicsArena3d
        } else {
            EnvKind::MultiAgentForage
        };
        let mut world = VecWorld::new(cell.num_envs, 8, cell.threads, || AnyEnv::new(kind))?;
        let actions = vec![0.0; cell.num_envs * world.action_dim()];
        for _ in 0..10 {
            world.step(&actions)?;
        }
        let ticks = (32_768 / cell.num_envs).max(16);
        let started = Instant::now();
        for _ in 0..ticks {
            world.step(&actions)?;
        }
        let elapsed = started.elapsed();
        metrics.insert(
            cell.metric,
            (cell.num_envs * ticks) as f64 / elapsed.as_secs_f64(),
        );
    }
    microbenchmarks(&mut metrics)?;
    Ok(response(metrics))
}

/// The public entity descriptions provide the agent's body position. Camera
/// pose supplies the same yaw used by arena observations; its origin is unused.
// The lidar ray directions are built once outside the timed loop and never feed simulation
// state, so std math is acceptable here (D12 covers the simulation crates).
#[allow(clippy::disallowed_methods)]
fn microbenchmarks(metrics: &mut BTreeMap<String, f64>) -> BenchResult<()> {
    let mut env = AnyEnv::new(EnvKind::PhysicsArena3d)?;
    env.reset(7)?;
    for _ in 0..100 {
        env.step(&[0.0; 3])?;
    }
    let started = Instant::now();
    for _ in 0..2_000 {
        black_box(env.world_hash());
    }
    let elapsed = started.elapsed();
    metrics.insert(
        "micro.hash.arena_us".into(),
        elapsed.as_secs_f64() * 1_000_000.0 / 2_000.0,
    );

    let position = env
        .entity_descriptions()
        .iter()
        .find(|entity| entity.role == "agent")
        .and_then(|entity| entity.position)
        .ok_or("arena has no agent body position")?;
    let (_, yaw) = env.camera_pose(0).ok_or("arena has no camera yaw")?;
    let origin = [position[0], position[1] + 0.25, position[2]];
    let mut dirs = Vec::with_capacity(16);
    for index in 0..16 {
        let ring = index / 8;
        let slot = index % 8;
        let angle = yaw + slot as f32 * (std::f32::consts::TAU / 8.0);
        let elevation = ring as f32 * 0.35;
        let (sin_elevation, cos_elevation) = elevation.sin_cos();
        dirs.push([
            angle.sin() * cos_elevation,
            sin_elevation,
            angle.cos() * cos_elevation,
        ]);
    }
    let mut out = vec![0.0; 16];
    let observer = env.agent_entity(0).ok_or("arena has no agent")?;
    let started = Instant::now();
    for _ in 0..2_000 {
        env.physics()
            .ok_or("arena has no physics world")?
            .lidar_distances(origin, &dirs, 20.0, &mut out, Some(observer))?;
        black_box(&out);
    }
    let elapsed = started.elapsed();
    metrics.insert(
        "micro.lidar16.arena_us".into(),
        elapsed.as_secs_f64() * 1_000_000.0 / 2_000.0,
    );
    Ok(())
}

fn snapshots() -> BenchResult<Value> {
    let mut env = AnyEnv::new(EnvKind::PhysicsArena3d)?;
    env.reset(42)?;
    for _ in 0..100 {
        env.step(&[0.1, 0.0, 0.05])?;
    }
    let mut store = SnapshotStore::new(256);
    let mut create = Vec::with_capacity(200);
    let mut restore = Vec::with_capacity(200);
    let mut fork = Vec::with_capacity(200);
    let mut clone_fork = Vec::with_capacity(200);
    let mut snapshot_bytes = 0;
    for _ in 0..200 {
        let started = Instant::now();
        let sealed = env.snapshot()?;
        let snapshot = WorldSnapshot::decode(&sealed)?;
        snapshot_bytes = sealed.len();
        let id = store.create(snapshot);
        create.push(started.elapsed().as_secs_f64() * 1_000_000.0);

        let sealed = store
            .restore_payload(id)
            .ok_or("snapshot disappeared from the store")?
            .encode()?;
        let started = Instant::now();
        env.restore(&sealed)?;
        restore.push(started.elapsed().as_secs_f64() * 1_000_000.0);

        let sealed = store
            .restore_payload(id)
            .ok_or("snapshot disappeared from the store")?
            .encode()?;
        let started = Instant::now();
        let forked = <AnyEnv as Snapshotable>::from_snapshot(&sealed)?;
        fork.push(started.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(forked);

        let started = Instant::now();
        let cloned = env.fork_in_memory()?;
        clone_fork.push(started.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(cloned);
    }
    let mut metrics = BTreeMap::new();
    for (operation, timings) in [
        ("create", create),
        ("restore", restore),
        ("fork", fork),
        ("clone_fork", clone_fork),
    ] {
        metrics.insert(
            format!("snapshot.arena.{operation}_us"),
            crate::percentile(&timings, 0.5),
        );
        metrics.insert(
            format!("snapshot.arena.{operation}_p99_us"),
            crate::percentile(&timings, 0.99),
        );
    }
    metrics.insert("snapshot.arena.bytes".into(), snapshot_bytes as f64);
    step_after_restore(&mut metrics)?;
    Ok(response(metrics))
}

/// Cost of the first tick after a restore against the following steady ticks.
/// Every iteration restores the same tick-100 snapshot into one long-lived env,
/// so the ratio isolates what a restore leaves cold (solver and CCD workspaces).
fn step_after_restore(metrics: &mut BTreeMap<String, f64>) -> BenchResult<()> {
    const ACTION: [f32; 3] = [0.1, 0.0, 0.05];
    const ITERATIONS: usize = 200;
    const STEADY_STEPS: usize = 3;
    let mut env = AnyEnv::new(EnvKind::PhysicsArena3d)?;
    env.reset(42)?;
    for _ in 0..100 {
        env.step(&ACTION)?;
    }
    let sealed = env.snapshot()?;
    let mut first = Vec::with_capacity(ITERATIONS);
    let mut steady = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        env.restore(&sealed)?;
        let started = Instant::now();
        env.step(&ACTION)?;
        first.push(started.elapsed().as_secs_f64() * 1_000_000.0);
        let mut later = [0.0; STEADY_STEPS];
        for slot in &mut later {
            let started = Instant::now();
            env.step(&ACTION)?;
            *slot = started.elapsed().as_secs_f64() * 1_000_000.0;
        }
        steady.push(crate::percentile(&later, 0.5));
    }
    metrics.insert(
        "snapshot.arena.first_step_after_restore_us".into(),
        crate::percentile(&first, 0.5),
    );
    metrics.insert(
        "snapshot.arena.steady_step_us".into(),
        crate::percentile(&steady, 0.5),
    );

    // The same measurement through the in-memory path: one long-lived scratch
    // env repeatedly restored from an immutable root at tick 100.
    let mut root = AnyEnv::new(EnvKind::PhysicsArena3d)?;
    root.reset(42)?;
    for _ in 0..100 {
        root.step(&ACTION)?;
    }
    let mut scratch = root.fork_in_memory()?;
    let mut clone_first = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        scratch.restore_from(&root)?;
        let started = Instant::now();
        scratch.step(&ACTION)?;
        clone_first.push(started.elapsed().as_secs_f64() * 1_000_000.0);
        for _ in 0..STEADY_STEPS {
            scratch.step(&ACTION)?;
        }
    }
    metrics.insert(
        "snapshot.arena.first_step_after_clone_restore_us".into(),
        crate::percentile(&clone_first, 0.5),
    );
    Ok(())
}

fn rss_bytes(label: &str) -> BenchResult<u64> {
    memory_stats::memory_stats()
        .map(|stats| stats.physical_mem as u64)
        .ok_or_else(|| format!("real OS RSS was unavailable during `{label}`").into())
}

fn build_world(bodies: usize) -> BenchResult<PhysicsWorld> {
    let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0])?;
    let floor = EntityId::from_raw(1).ok_or("invalid floor entity id")?;
    world.insert_body(
        BodyDesc::new(
            floor,
            BodyKind::Fixed,
            ColliderShape::cuboid(60.0, 0.1, 60.0),
        )
        .at([0.0, -0.1, 0.0])
        .with_semantic(1),
    )?;
    for index in 0..bodies {
        let entity = EntityId::from_raw(index as u64 + 2).ok_or("invalid body entity id")?;
        let x = (index % 10) as f32 * 0.7 - 3.0;
        let z = ((index / 10) % 10) as f32 * 0.7 - 3.0;
        let y = 0.4 + (index / 100) as f32 * 0.7;
        world.insert_body(
            BodyDesc::new(
                entity,
                BodyKind::Dynamic,
                ColliderShape::cuboid(0.25, 0.25, 0.25),
            )
            .at([x, y, z])
            .with_semantic(5),
        )?;
    }
    Ok(world)
}

fn single_memory(bodies: usize) -> BenchResult<Value> {
    let mut world = build_world(bodies)?;
    for _ in 0..60 {
        world.step()?;
    }
    let rss = rss_bytes("single world")?;
    let metrics = BTreeMap::from([(format!("memory.single{bodies}.rss_mb"), rss as f64 / MB)]);
    Ok(json!({"metrics": metrics, "checks": [], "rss_bytes": rss}))
}

fn vector_memory(envs: usize) -> BenchResult<Value> {
    let mut world = VecWorld::new(envs, 20_261_206, 1, || AnyEnv::new(EnvKind::PhysicsArena3d))?;
    let actions = vec![0.0; envs * world.action_dim()];
    world.step(&actions)?;
    let rss = rss_bytes("vectorized world")?;
    let metrics = BTreeMap::from([(format!("memory.vec{envs}.rss_mb"), rss as f64 / MB)]);
    Ok(json!({"metrics": metrics, "checks": [], "rss_bytes": rss}))
}

fn stability() -> BenchResult<Value> {
    let mut world = build_world(100)?;
    for _ in 0..1_000 {
        world.step()?;
    }
    let before = rss_bytes("stability warmup")?;
    for _ in 0..10_000 {
        world.step()?;
    }
    let after = rss_bytes("stability steady state")?;
    let delta = after as i64 - before as i64;
    let metrics = BTreeMap::from([("memory.stability.delta_bytes".to_string(), delta as f64)]);
    Ok(json!({
        "metrics": metrics, "checks": [], "rss_before_bytes": before,
        "rss_after_bytes": after, "delta_bytes": delta,
    }))
}

#[cfg(feature = "vision-cpu")]
fn vision() -> BenchResult<Value> {
    let mut env = AnyEnv::new(EnvKind::PhysicsArena3d)?;
    env.reset(5)?;
    for _ in 0..100 {
        env.step(&[0.0; 3])?;
    }
    let (origin, yaw) = env.camera_pose(0).ok_or("environment has no camera")?;
    let observer = env.agent_entity(0).ok_or("arena has no agent")?;
    let mut camera = engine_vision::RaycastCamera::new(engine_vision::CameraConfig {
        width: 64,
        height: 64,
        fov_y_degrees: 60.0,
        max_distance: 50.0,
    })?;
    for _ in 0..3 {
        camera.capture(
            env.physics().ok_or("arena has no physics world")?,
            origin,
            yaw,
            0.3,
            Some(observer),
        )?;
    }
    let started = Instant::now();
    for _ in 0..20 {
        black_box(camera.capture(
            env.physics().ok_or("arena has no physics world")?,
            origin,
            yaw,
            0.3,
            Some(observer),
        )?);
    }
    let elapsed = started.elapsed();
    Ok(response(BTreeMap::from([(
        "vision.arena.frame_us".into(),
        elapsed.as_secs_f64() * 1_000_000.0 / 20.0,
    )])))
}

#[cfg(not(feature = "vision-cpu"))]
fn vision() -> BenchResult<Value> {
    Ok(json!({"metrics": {}, "checks": [], "skipped": "build with --features vision-cpu"}))
}

/// P4-M1 same-run gate: `VecWorld<64>` over `Box<dyn DynEnv>` (created through
/// the registry) versus `VecWorld<64>` over concrete `PhysicsArena`, arena
/// defaults, scripted actions, 4 threads. Run: `--child dyn64`.
fn dyn64() -> BenchResult<Value> {
    fn measure<E>(factory: impl Fn() -> Result<E, EnvError>) -> BenchResult<f64>
    where
        E: SimEnv,
    {
        let mut world = VecWorld::new(64, 20_261_206, 4, factory)?;
        let columns = world.num_envs() * world.action_dim();
        let actions = scripted_actions(columns);
        for tick in 0..20 {
            let start = tick % PERIOD * columns;
            world.step(&actions[start..start + columns])?;
        }
        let started = Instant::now();
        for tick in 0..1_000 {
            let start = tick % PERIOD * columns;
            world.step(&actions[start..start + columns])?;
        }
        let elapsed = started.elapsed();
        Ok((64.0 * 1_000.0) / elapsed.as_secs_f64())
    }
    let registry = Registry::with_builtins();
    let (mut concrete, mut dyn_env) = (Vec::new(), Vec::new());
    for _ in 0..3 {
        concrete.push(measure(|| PhysicsArena::new(ArenaConfig::default()))?);
        dyn_env.push(measure(|| {
            registry
                .create("physics_arena_3d", &json!({}))
                .map_err(|error| EnvError::Config(error.message))
        })?);
    }
    let median = |values: &[f64]| {
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        sorted[sorted.len() / 2]
    };
    let (concrete_med, dyn_med) = (median(&concrete), median(&dyn_env));
    let mut metrics = BTreeMap::new();
    metrics.insert("vec64_dyn.concrete_env_steps_per_sec".into(), concrete_med);
    metrics.insert("vec64_dyn.dyn_env_steps_per_sec".into(), dyn_med);
    metrics.insert("vec64_dyn.ratio".into(), dyn_med / concrete_med);
    Ok(response(metrics))
}

/// P4-M2 stage-3 same-run comparison: the arena `SceneEnv` (from
/// `scenes/physics_arena_3d.scene.json`) against the hand-written
/// `PhysicsArena` — single-thread ticks/s, reset time, and marginal
/// RSS per env at 64 envs. Run: `--child scene_bench`.
fn scene_bench() -> BenchResult<Value> {
    let spec: SceneSpec =
        serde_json::from_str(include_str!("../../../scenes/physics_arena_3d.scene.json"))?;
    fn measure<E: SimEnv>(mut env: E) -> BenchResult<(f64, f64)> {
        let action = [0.5f32, -0.25, 0.1];
        env.reset(42)?;
        for _ in 0..100 {
            let out = env.step(&action)?;
            if out.terminated || out.truncated {
                env.reset(43)?;
            }
        }
        let started = Instant::now();
        let mut seed = 100u64;
        for _ in 0..3_000 {
            let out = env.step(&action)?;
            if out.terminated || out.truncated {
                seed += 1;
                env.reset(seed)?;
            }
        }
        let ticks_elapsed = started.elapsed();
        let started = Instant::now();
        for i in 0..100u64 {
            env.reset(1000 + i)?;
        }
        let resets_elapsed = started.elapsed();
        Ok((
            3_000.0 / ticks_elapsed.as_secs_f64(),
            resets_elapsed.as_secs_f64() * 1_000.0 / 100.0,
        ))
    }
    let baseline = rss_bytes("scene bench baseline")? as f64;
    let arena_rss = {
        let mut world = VecWorld::new(64, 20_261_206, 1, || AnyEnv::new(EnvKind::PhysicsArena3d))?;
        world.step(&[0.0; 64 * 3])?;
        rss_bytes("arena vec64")? as f64
    };
    let scene_rss = {
        let spec = spec.clone();
        let mut world = VecWorld::new(64, 20_261_206, 1, move || {
            Ok(Box::new(SceneEnv::new(spec.clone())?) as Box<dyn engine_core::DynEnv>)
        })?;
        world.step(&[0.0; 64 * 3])?;
        rss_bytes("scene vec64")? as f64
    };
    let (arena_ticks, arena_reset_ms) = measure(PhysicsArena::new(ArenaConfig::default())?)?;
    let (scene_ticks, scene_reset_ms) = measure(SceneEnv::new(spec)?)?;
    let arena_kb = (arena_rss - baseline).max(0.0) / 64.0 / 1024.0;
    let scene_kb = (scene_rss - baseline).max(0.0) / 64.0 / 1024.0;
    let mut metrics = BTreeMap::new();
    metrics.insert("scene.arena_ticks_per_sec".into(), arena_ticks);
    metrics.insert("scene.scene_ticks_per_sec".into(), scene_ticks);
    metrics.insert("scene.ticks_ratio".into(), scene_ticks / arena_ticks);
    metrics.insert("scene.arena_reset_ms".into(), arena_reset_ms);
    metrics.insert("scene.scene_reset_ms".into(), scene_reset_ms);
    metrics.insert("scene.reset_ratio".into(), scene_reset_ms / arena_reset_ms);
    metrics.insert("scene.arena_kb_per_env".into(), arena_kb);
    metrics.insert("scene.scene_kb_per_env".into(), scene_kb);
    metrics.insert(
        "scene.kb_ratio".into(),
        if arena_kb > 0.0 {
            scene_kb / arena_kb
        } else {
            0.0
        },
    );
    Ok(response(metrics))
}

/// P4-M3 PR-b door workload (report-only): a motorised revolute door
/// (post + panel, PD motor to 1.2 rad) stepped 10,000 ticks.
fn door_bench() -> BenchResult<Value> {
    use engine_core::EntityId as BenchEntityId;
    use engine_physics::{
        BodyDesc, BodyKind, ColliderShape, JointDesc, JointKindSpec, JointMotorSpec, PhysicsWorld,
    };
    fn entity(raw: u64) -> BenchResult<BenchEntityId> {
        BenchEntityId::from_raw(raw).ok_or_else(|| format!("invalid entity {raw}").into())
    }
    let mut world = PhysicsWorld::new(1.0 / 60.0, [0.0, -9.81, 0.0])?;
    let post = entity(1)?;
    world.insert_body(
        BodyDesc::new(post, BodyKind::Fixed, ColliderShape::cuboid(0.2, 1.0, 0.2))
            .at([-1.2, 1.0, 0.0]),
    )?;
    let door = entity(2)?;
    let mut door_desc = BodyDesc::new(
        door,
        BodyKind::Dynamic,
        ColliderShape::cuboid(1.0, 1.0, 0.05),
    )
    .at([0.0, 1.0, 0.0]);
    door_desc.linear_damping = 0.1;
    world.insert_body(door_desc)?;
    let mut joint = JointDesc::new(
        post,
        door,
        JointKindSpec::Revolute {
            axis: [0.0, 1.0, 0.0],
        },
    )
    .anchors([0.2, 0.0, 0.0], [-1.0, 0.0, 0.0])
    .with_limits([-0.1, 1.5])
    .with_motor(JointMotorSpec {
        target_pos: 1.2,
        stiffness: 50.0,
        damping: 8.0,
        max_force: 500.0,
    });
    joint.contacts_enabled = false;
    world.insert_joint(joint)?;
    let started = Instant::now();
    for _ in 0..10_000 {
        world.step()?;
    }
    let elapsed = started.elapsed();
    let rotation = world.body_state(door).ok_or("door body missing")?.rotation;
    let sin_yaw = 2.0 * (rotation[0] * rotation[2] + rotation[3] * rotation[1]);
    let mut metrics = BTreeMap::new();
    metrics.insert(
        "door.ticks_per_sec".into(),
        10_000.0 / elapsed.as_secs_f64(),
    );
    metrics.insert("door.final_sin_yaw".into(), sin_yaw as f64);
    Ok(response(metrics))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn scripted_table_is_deterministic_and_bounded() {
        for columns in [3, 12, 4 * 12] {
            let actions = scripted_actions(columns);
            assert_eq!(actions.len(), PERIOD * columns);
            assert_eq!(actions, scripted_actions(columns));
            assert!(actions.iter().all(|value| (-1.0..=1.0).contains(value)));
            assert!(actions.iter().any(|value| *value != 0.0));
        }
    }

    #[test]
    fn grid_has_exactly_24_distinct_metrics() {
        let cells = grid_cells();
        assert_eq!(cells.len(), 24);
        let names: BTreeSet<_> = cells.iter().map(|cell| &cell.metric).collect();
        assert_eq!(names.len(), 24);
        for env in ["arena", "forage"] {
            for num_envs in [64, 256, 1024] {
                for threads in [1, 2, 4, 8] {
                    assert!(cells.iter().any(|cell| {
                        cell.env == env
                            && cell.num_envs == num_envs
                            && cell.threads == threads
                            && cell.metric
                                == format!(
                                    "vec.{env}.zero.e{num_envs}.t{threads}.env_steps_per_sec"
                                )
                    }));
                }
            }
        }
    }
}
