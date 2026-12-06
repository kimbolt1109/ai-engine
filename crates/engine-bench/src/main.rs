#![forbid(unsafe_code)]
//! Release benchmark and verifier.
//!
//! The parent process re-runs itself once per measurement (`--child <mode>`) so
//! every RSS reading comes from a fresh OS process instead of inheriting the
//! allocator's high-water mark from an earlier benchmark. Results are written
//! to `BENCHMARKS.md` and to the marked section of `README.md`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use engine_core::{EntityId, SimEnv, Snapshotable};
use engine_envs::{AnyEnv, EnvKind};
use engine_physics::{BodyDesc, BodyKind, ColliderShape, PhysicsWorld};
use engine_snapshot::envelope::WorldSnapshot;
use engine_snapshot::store::SnapshotStore;
use engine_vec::VecWorld;
use serde_json::{json, Value};

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;

const MB: f64 = 1_048_576.0;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--child" {
        match run_child(&args[2]) {
            Ok(value) => println!("{value}"),
            Err(error) => {
                eprintln!("engine-bench child `{}` failed: {error}", args[2]);
                std::process::exit(1);
            }
        }
        return;
    }
    if let Err(error) = run_parent() {
        eprintln!("engine-bench failed: {error}");
        std::process::exit(1);
    }
}

fn run_child(mode: &str) -> BenchResult<Value> {
    match mode {
        "single100" => child_single(100),
        "single1000" => child_single(1_000),
        "vec128" => child_vec(128),
        "vec256" => child_vec(256),
        "throughput" => child_throughput(),
        "snapshots" => child_snapshots(),
        "stability" => child_stability(),
        "vision" => child_vision(),
        other => Err(format!("unknown child mode `{other}`").into()),
    }
}

fn rss_bytes(label: &str) -> BenchResult<u64> {
    match memory_stats::memory_stats() {
        Some(stats) if stats.physical_mem > 0 => Ok(stats.physical_mem as u64),
        _ => Err(format!("real OS RSS was unavailable during `{label}`").into()),
    }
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
        let entity = EntityId::from_raw(index as u64 + 2).ok_or("invalid entity id")?;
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

fn child_single(bodies: usize) -> BenchResult<Value> {
    let mut world = build_world(bodies)?;
    for _ in 0..60 {
        world.step()?;
    }
    Ok(json!({
        "bodies": bodies,
        "tick": 60,
        "rss_bytes": rss_bytes("single world")?,
    }))
}

fn child_vec(envs: usize) -> BenchResult<Value> {
    let mut world = VecWorld::new(envs, 20_261_206, 1, || AnyEnv::new(EnvKind::PhysicsArena3d))?;
    let actions = vec![0.0f32; envs * world.action_dim()];
    world.step(&actions)?;
    Ok(json!({
        "envs": envs,
        "rss_bytes": rss_bytes("vectorized world")?,
        "obs_dim": world.obs_dim(),
    }))
}

fn child_throughput() -> BenchResult<Value> {
    let mut single = VecWorld::new(1, 7, 1, || AnyEnv::new(EnvKind::PhysicsArena3d))?;
    let action_dim = single.action_dim();
    let actions = vec![0.0f32; single.num_envs() * action_dim];
    for _ in 0..30 {
        single.step(&actions)?;
    }
    let ticks = 300u64;
    let started = Instant::now();
    for _ in 0..ticks {
        single.step(&actions)?;
    }
    let single_ticks_per_sec = ticks as f64 / started.elapsed().as_secs_f64();
    drop(single);

    let threads = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .min(256);
    let num_envs = 64usize;
    let mut multi = VecWorld::new(num_envs, 8, threads, || {
        AnyEnv::new(EnvKind::PhysicsArena3d)
    })?;
    let actions = vec![0.0f32; num_envs * multi.action_dim()];
    for _ in 0..10 {
        multi.step(&actions)?;
    }
    let ticks = 60u64;
    let started = Instant::now();
    for _ in 0..ticks {
        multi.step(&actions)?;
    }
    let elapsed = started.elapsed().as_secs_f64();
    let env_steps_per_sec = (num_envs as u64 * ticks) as f64 / elapsed;
    Ok(json!({
        "single_thread_ticks_per_sec": single_ticks_per_sec,
        "multi_thread_env_steps_per_sec": env_steps_per_sec,
        "threads": threads,
        "num_envs": num_envs,
    }))
}

fn child_snapshots() -> BenchResult<Value> {
    let mut env = AnyEnv::new(EnvKind::PhysicsArena3d)?;
    env.reset(42)?;
    for _ in 0..100 {
        env.step(&[0.1, 0.0, 0.05])?;
    }
    let mut store = SnapshotStore::new(256);
    let iterations = 200usize;
    let mut create_micros = Vec::with_capacity(iterations);
    let mut restore_micros = Vec::with_capacity(iterations);
    let mut fork_micros = Vec::with_capacity(iterations);
    let mut snapshot_bytes = 0usize;

    for _ in 0..iterations {
        let started = Instant::now();
        let sealed = env.snapshot()?;
        let snapshot = WorldSnapshot::decode(&sealed)?;
        snapshot_bytes = sealed.len();
        let id = store.create(snapshot);
        create_micros.push(started.elapsed().as_nanos() as f64 / 1_000.0);

        let sealed = store
            .restore_payload(id)
            .ok_or("snapshot disappeared from the store")?
            .encode()?;
        let started = Instant::now();
        env.restore(&sealed)?;
        restore_micros.push(started.elapsed().as_nanos() as f64 / 1_000.0);

        let sealed = store
            .restore_payload(id)
            .ok_or("snapshot disappeared from the store")?
            .encode()?;
        let started = Instant::now();
        let forked = <AnyEnv as Snapshotable>::from_snapshot(&sealed)?;
        fork_micros.push(started.elapsed().as_nanos() as f64 / 1_000.0);
        std::hint::black_box(forked);
    }

    Ok(json!({
        "snapshot_bytes": snapshot_bytes,
        "iterations": iterations,
        "create": latency(create_micros),
        "restore": latency(restore_micros),
        "fork": latency(fork_micros),
    }))
}

fn latency(values: Vec<f64>) -> Value {
    json!({
        "p50_micros": percentile(&values, 0.50),
        "p95_micros": percentile(&values, 0.95),
        "p99_micros": percentile(&values, 0.99),
    })
}

fn percentile(values: &[f64], fraction: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn child_stability() -> BenchResult<Value> {
    let mut world = build_world(100)?;
    for _ in 0..1_000 {
        world.step()?;
    }
    let before = rss_bytes("stability warmup")?;
    for _ in 0..10_000 {
        world.step()?;
    }
    let after = rss_bytes("stability steady state")?;
    Ok(json!({
        "rss_before_bytes": before,
        "rss_after_bytes": after,
        "delta_bytes": after as i64 - before as i64,
        "ticks": 10_000,
    }))
}

#[cfg(feature = "vision-cpu")]
fn child_vision() -> BenchResult<Value> {
    let mut env = AnyEnv::new(EnvKind::PhysicsArena3d)?;
    env.reset(5)?;
    let (origin, yaw) = env.camera_pose(0).ok_or("environment has no camera")?;
    let mut camera = engine_vision::RaycastCamera::new(engine_vision::CameraConfig {
        width: 64,
        height: 64,
        fov_y_degrees: 60.0,
        max_distance: 50.0,
    })?;
    for _ in 0..3 {
        camera.capture(env.physics(), origin, yaw, 0.3)?;
    }
    let frames = 20u32;
    let started = Instant::now();
    for _ in 0..frames {
        camera.capture(env.physics(), origin, yaw, 0.3)?;
    }
    Ok(json!({
        "vision_frame_micros": started.elapsed().as_micros() as f64 / f64::from(frames),
        "width": 64,
        "height": 64,
    }))
}

#[cfg(not(feature = "vision-cpu"))]
fn child_vision() -> BenchResult<Value> {
    Ok(json!({"vision_frame_micros": Value::Null}))
}

fn run_parent() -> BenchResult<()> {
    let executable = env::current_exe()?;
    let run = |mode: &str| -> BenchResult<Value> {
        let output = Command::new(&executable)
            .arg("--child")
            .arg(mode)
            .output()?;
        if !output.status.success() {
            return Err(format!(
                "child `{mode}` failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )
            .into());
        }
        let text = String::from_utf8(output.stdout)?;
        Ok(serde_json::from_str(text.trim())?)
    };

    let single100 = run("single100")?;
    let single1000 = run("single1000")?;
    let vec128 = run("vec128")?;
    let vec256 = run("vec256")?;
    let throughput = run("throughput")?;
    let snapshots = run("snapshots")?;
    let stability = run("stability")?;
    let vision = run("vision")?;

    let single100_rss = as_u64(&single100, "rss_bytes")?;
    let single1000_rss = as_u64(&single1000, "rss_bytes")?;
    let vec128_rss = as_u64(&vec128, "rss_bytes")?;
    let vec256_rss = as_u64(&vec256, "rss_bytes")?;
    let marginal_kb = (vec256_rss as f64 - vec128_rss as f64) / 128.0 / 1024.0;
    let stability_delta = stability
        .get("delta_bytes")
        .and_then(Value::as_i64)
        .ok_or("missing stability delta")?;

    let checks = [
        (
            "single 100-body world RSS < 32 MB".to_string(),
            single100_rss < 32 * 1024 * 1024,
        ),
        (
            "steady-state RSS delta after 10,000 ticks < 4 MiB".to_string(),
            stability_delta.unsigned_abs() < 4 * 1024 * 1024,
        ),
        (
            "all RSS readings are real and non-zero".to_string(),
            single100_rss > 0 && single1000_rss > 0 && vec128_rss > 0 && vec256_rss > 0,
        ),
    ];
    let all_pass = checks.iter().all(|(_, passed)| *passed);

    let cpu = cpu_model();
    let rust = command_line("rustc", &["--version"]).unwrap_or_else(|| "unknown".to_string());
    let commit = command_line("git", &["rev-parse", "--short", "HEAD"])
        .unwrap_or_else(|| "uncommitted".into());
    let date = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);

    let raw = json!({
        "single100": single100,
        "single1000": single1000,
        "vec128": vec128,
        "vec256": vec256,
        "throughput": throughput,
        "snapshots": snapshots,
        "stability": stability,
        "vision": vision,
        "marginal_kb_per_env": marginal_kb,
        "checks": checks.iter().map(|(name, passed)| json!({"check": name, "passed": passed})).collect::<Vec<_>>(),
    });

    let markdown = format!(
        "# Benchmarks\n\n\
Generated by `cargo run --release -p engine-bench`.\n\n\
- **Date:** unix {date}\n\
- **Host:** {os} {arch}, {cpu}\n\
- **Rust:** {rust}\n\
- **Git commit:** `{commit}`\n\
- **Profile:** release (`lto = \"thin\"`, `codegen-units = 1`)\n\n\
## Memory (real OS process RSS, fresh process per row)\n\n\
| Scenario | RSS |\n|---|---|\n\
| Single physics world, 100 bodies | {single100_mb:.2} MB |\n\
| Single physics world, 1,000 bodies | {single1000_mb:.2} MB |\n\
| VecWorld, 128 arena envs | {vec128_mb:.2} MB |\n\
| VecWorld, 256 arena envs | {vec256_mb:.2} MB |\n\
| Marginal per environment (256 vs 128) | {marginal_kb:.1} KB |\n\n\
## Throughput\n\n\
| Measurement | Value |\n|---|---|\n\
| Single-thread `VecWorld<1>` ticks/sec | {single_tps:.0} |\n\
| {threads}-thread `VecWorld<{num_envs}>` env-steps/sec | {multi_eps:.0} |\n\n\
## Snapshot latency (arena at tick 100, 200 iterations)\n\n\
| Operation | p50 | p95 | p99 |\n|---|---:|---:|---:|\n\
| create | {create_p50:.1} µs | {create_p95:.1} µs | {create_p99:.1} µs |\n\
| restore | {restore_p50:.1} µs | {restore_p95:.1} µs | {restore_p99:.1} µs |\n\
| fork | {fork_p50:.1} µs | {fork_p95:.1} µs | {fork_p99:.1} µs |\n\n\
Sealed snapshot size: **{snapshot_bytes} bytes**.\n\n\
## Memory stability\n\n\
After a 1,000-tick warmup, 10,000 further ticks changed RSS by **{delta_mb:+.2} MB** \
({delta_bytes:+} bytes).\n\n\
## Vision (`vision-cpu`, 64x64 raycast frame)\n\n\
{vision_line}\n\n\
## Checks\n\n\
{checks_md}\n\n\
## Raw results\n\n\
```json\n{raw_pretty}\n```\n",
        os = env::consts::OS,
        arch = env::consts::ARCH,
        single100_mb = single100_rss as f64 / MB,
        single1000_mb = single1000_rss as f64 / MB,
        vec128_mb = vec128_rss as f64 / MB,
        vec256_mb = vec256_rss as f64 / MB,
        single_tps = as_f64(&throughput, "single_thread_ticks_per_sec")?,
        multi_eps = as_f64(&throughput, "multi_thread_env_steps_per_sec")?,
        threads = throughput
            .get("threads")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        num_envs = throughput
            .get("num_envs")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        create_p50 = as_f64(&snapshots["create"], "p50_micros")?,
        create_p95 = as_f64(&snapshots["create"], "p95_micros")?,
        create_p99 = as_f64(&snapshots["create"], "p99_micros")?,
        restore_p50 = as_f64(&snapshots["restore"], "p50_micros")?,
        restore_p95 = as_f64(&snapshots["restore"], "p95_micros")?,
        restore_p99 = as_f64(&snapshots["restore"], "p99_micros")?,
        fork_p50 = as_f64(&snapshots["fork"], "p50_micros")?,
        fork_p95 = as_f64(&snapshots["fork"], "p95_micros")?,
        fork_p99 = as_f64(&snapshots["fork"], "p99_micros")?,
        snapshot_bytes = snapshots
            .get("snapshot_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        delta_mb = stability_delta as f64 / MB,
        delta_bytes = stability_delta,
        vision_line = match vision.get("vision_frame_micros").and_then(Value::as_f64) {
            Some(micros) =>
                format!("Mean frame latency: **{micros:.1} µs** (64x64 depth + normal + semantic)."),
            None => "Not measured: build with `--features vision-cpu`.".to_string(),
        },
        checks_md = checks
            .iter()
            .map(|(name, passed)| format!("- [{}] {name}", if *passed { "x" } else { " " }))
            .collect::<Vec<_>>()
            .join("\n"),
        raw_pretty = serde_json::to_string_pretty(&raw)?,
    );

    let root = workspace_root()?;
    fs::write(root.join("BENCHMARKS.md"), &markdown)?;
    update_readme(
        &root,
        &format!(
            "## Benchmarks\n\n\
Measured on {os} ({cpu}) with `cargo run --release -p engine-bench`.\n\n\
| Metric | Value |\n|---|---|\n\
| Single world, 100 bodies RSS | {single100_mb:.2} MB |\n\
| 128 -> 256 env marginal RSS | {marginal_kb:.1} KB/env |\n\
| Single-thread ticks/sec | {single_tps:.0} |\n\
| Snapshot create p50 | {create_p50:.1} µs |\n\
| Snapshot restore p50 | {restore_p50:.1} µs |\n\n\
Full details and raw numbers: [BENCHMARKS.md](BENCHMARKS.md).",
            os = env::consts::OS,
            cpu = cpu,
            single100_mb = single100_rss as f64 / MB,
            marginal_kb = marginal_kb,
            single_tps = as_f64(&throughput, "single_thread_ticks_per_sec")?,
            create_p50 = as_f64(&snapshots["create"], "p50_micros")?,
            restore_p50 = as_f64(&snapshots["restore"], "p50_micros")?,
        ),
    )?;

    for (name, passed) in &checks {
        println!("[{}] {name}", if *passed { "x" } else { " " });
    }
    println!(
        "single100={:.2}MB single1000={:.2}MB vec128={:.2}MB vec256={:.2}MB marginal={:.1}KB/env",
        single100_rss as f64 / MB,
        single1000_rss as f64 / MB,
        vec128_rss as f64 / MB,
        vec256_rss as f64 / MB,
        marginal_kb
    );
    println!(
        "throughput: single={:.0} ticks/s multi={:.0} env-steps/s; snapshots create p50={:.1}us restore p50={:.1}us fork p50={:.1}us",
        as_f64(&throughput, "single_thread_ticks_per_sec")?,
        as_f64(&throughput, "multi_thread_env_steps_per_sec")?,
        as_f64(&snapshots["create"], "p50_micros")?,
        as_f64(&snapshots["restore"], "p50_micros")?,
        as_f64(&snapshots["fork"], "p50_micros")?,
    );
    println!("wrote BENCHMARKS.md and updated README.md");
    if !all_pass {
        return Err("one or more benchmark checks failed".into());
    }
    Ok(())
}

fn workspace_root() -> BenchResult<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "could not resolve the workspace root".into())
}

fn update_readme(root: &Path, section: &str) -> BenchResult<()> {
    let path = root.join("README.md");
    if !path.is_file() {
        return Ok(());
    }
    let text = fs::read_to_string(&path)?;
    const START: &str = "<!-- BENCHMARKS:START -->";
    const END: &str = "<!-- BENCHMARKS:END -->";
    let (Some(start), Some(end)) = (text.find(START), text.find(END)) else {
        return Ok(());
    };
    if end < start {
        return Ok(());
    }
    let mut updated = String::with_capacity(text.len() + section.len());
    updated.push_str(&text[..start + START.len()]);
    updated.push('\n');
    updated.push_str(section);
    updated.push('\n');
    updated.push_str(&text[end..]);
    fs::write(path, updated)?;
    Ok(())
}

fn as_u64(value: &Value, key: &str) -> BenchResult<u64> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing numeric field `{key}`").into())
}

fn as_f64(value: &Value, key: &str) -> BenchResult<f64> {
    value
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("missing numeric field `{key}`").into())
}

fn command_line(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let line = text.lines().next()?.trim().to_string();
    if line.is_empty() {
        None
    } else {
        Some(line)
    }
}

fn cpu_model() -> String {
    if let Ok(identifier) = env::var("PROCESSOR_IDENTIFIER") {
        if !identifier.trim().is_empty() {
            return identifier;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some(value) = rest.split(':').nth(1) {
                        return value.trim().to_string();
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(value) = command_line("sysctl", &["-n", "machdep.cpu.brand_string"]) {
            return value;
        }
    }
    "unknown CPU".to_string()
}
