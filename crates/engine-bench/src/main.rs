#![forbid(unsafe_code)]
//! Repeated, process-isolated benchmarks with explicit host-contention evidence.

mod workloads;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;
const LOAD_THRESHOLD: f64 = 25.0;
const USAGE: &str = "Usage: engine-bench [--no-write] [--json PATH] [--reps N] [--suite S]\n\
  --no-write   Write only the optional JSON path; leave reports unchanged\n\
  --json PATH  Write the full JSON report (creates parent directories)\n\
  --reps N     Repetitions, 1..=100 (default: 5)\n\
  --suite S    throughput, snapshot, search, memory, vision, all (default: all)\n\
  --help, -h   Print this help";
const ALL_SUITES: [&str; 5] = ["throughput", "snapshot", "search", "memory", "vision"];

#[derive(Debug, PartialEq, Eq)]
struct Config {
    no_write: bool,
    json_path: Option<PathBuf>,
    reps: usize,
    suites: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
enum Parsed {
    Help,
    Run(Config),
}

fn parse_cli(args: &[String]) -> Result<Parsed, String> {
    let mut no_write = false;
    let mut json_path = None;
    let mut reps = 5;
    let mut suite = "all".to_string();
    let mut help = false;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        match flag {
            "--help" | "-h" => help = true,
            "--no-write" => no_write = true,
            "--json" | "--reps" | "--suite" => {
                index += 1;
                let value = args
                    .get(index)
                    .filter(|value| !value.starts_with('-') && !value.is_empty())
                    .ok_or_else(|| format!("missing value for {flag}"))?;
                match flag {
                    "--json" => json_path = Some(PathBuf::from(value)),
                    "--reps" => {
                        reps = value
                            .parse::<usize>()
                            .ok()
                            .filter(|n| (1..=100).contains(n))
                            .ok_or_else(|| "--reps must be an integer in 1..=100".to_string())?;
                    }
                    _ => {
                        if value != "all" && !ALL_SUITES.contains(&value.as_str()) {
                            return Err(format!("unknown suite `{value}`"));
                        }
                        suite.clone_from(value);
                    }
                }
            }
            _ => return Err(format!("unknown flag `{flag}`")),
        }
        index += 1;
    }
    if help {
        return Ok(Parsed::Help);
    }
    let suites = if suite == "all" {
        ALL_SUITES.iter().map(|s| (*s).to_string()).collect()
    } else {
        vec![suite]
    };
    Ok(Parsed::Run(Config {
        no_write,
        json_path,
        reps,
        suites,
    }))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--child") {
        let result = match args.as_slice() {
            [_, mode] => workloads::run(mode),
            _ => Err("invalid private child invocation".into()),
        };
        match result {
            Ok(value) => println!("{value}"),
            Err(error) => {
                eprintln!("engine-bench child failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    match parse_cli(&args) {
        Ok(Parsed::Help) => println!("{USAGE}"),
        Ok(Parsed::Run(config)) => match run_parent(&config) {
            Ok(true) => {}
            Ok(false) => std::process::exit(1),
            Err(error) => {
                eprintln!("engine-bench failed: {error}");
                std::process::exit(1);
            }
        },
        Err(error) => {
            eprintln!("error: {error}\n\n{USAGE}");
            std::process::exit(2);
        }
    }
}

fn percentile(values: &[f64], fraction: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let pos = (sorted.len() - 1) as f64 * fraction;
    let lower = pos.floor() as usize;
    let upper = pos.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * (pos - lower as f64)
}

fn spread(p10: f64, p90: f64) -> Option<f64> {
    if p10 > 0.0 {
        Some(p90 / p10 - 1.0)
    } else if p90 == p10 {
        Some(0.0)
    } else {
        None
    }
}

fn metric_metadata(name: &str) -> (&'static str, &'static str) {
    if name.ends_with("ticks_per_sec") {
        ("ticks/s", "higher")
    } else if name.ends_with("env_steps_per_sec") {
        ("env-steps/s", "higher")
    } else if name.ends_with("rss_mb") {
        ("MB", "lower")
    } else if name.ends_with("kb_per_env") {
        ("KB/env", "lower")
    } else if name.ends_with("bytes") {
        ("bytes", "lower")
    } else if name.ends_with("_ms") {
        ("ms", "lower")
    } else if name.ends_with("_calls") {
        ("calls", "lower")
    } else if name.ends_with("_env_delta") {
        ("envs", "lower")
    } else {
        ("us", "lower")
    }
}

fn aggregate(samples: BTreeMap<String, Vec<f64>>) -> BTreeMap<String, Value> {
    samples
        .into_iter()
        .map(|(name, samples)| {
            let p10 = percentile(&samples, 0.1);
            let median = percentile(&samples, 0.5);
            let p90 = percentile(&samples, 0.9);
            let (unit, better) = metric_metadata(&name);
            let value = json!({
                "unit": unit, "better": better, "samples": samples,
                "p10": p10, "median": median, "p90": p90, "spread": spread(p10, p90),
            });
            (name, value)
        })
        .collect()
}

fn child(executable: &Path, mode: &str) -> BenchResult<Value> {
    let output = Command::new(executable).args(["--child", mode]).output()?;
    if !output.status.success() {
        return Err(format!(
            "child `{mode}` failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn collect_samples(raw: &Value, samples: &mut BTreeMap<String, Vec<f64>>) -> BenchResult<()> {
    let metrics = raw["metrics"].as_object().ok_or("child omitted metrics")?;
    for (name, value) in metrics {
        let number = value
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| format!("invalid child metric `{name}`"))?;
        samples.entry(name.clone()).or_default().push(number);
    }
    Ok(())
}

fn numeric(value: &Value, key: &str) -> BenchResult<f64> {
    value[key]
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("missing numeric field `{key}`").into())
}

fn memory_rep(
    executable: &Path,
    samples: &mut BTreeMap<String, Vec<f64>>,
    checks: &mut BTreeMap<String, bool>,
) -> BenchResult<()> {
    let mut readings = Vec::new();
    for mode in ["single100", "single1000", "vec128", "vec256"] {
        let raw = child(executable, mode)?;
        collect_samples(&raw, samples)?;
        readings.push(numeric(&raw, "rss_bytes")?);
    }
    let stability = child(executable, "stability")?;
    collect_samples(&stability, samples)?;
    let delta = numeric(&stability, "delta_bytes")?;
    let before = numeric(&stability, "rss_before_bytes")?;
    let after = numeric(&stability, "rss_after_bytes")?;
    samples
        .entry("memory.marginal_kb_per_env".to_string())
        .or_default()
        .push((readings[3] - readings[2]) / 128.0 / 1024.0);
    for (name, passed) in [
        (
            "single 100-body world RSS < 32 MB",
            readings[0] < 32.0 * 1_048_576.0,
        ),
        (
            "steady-state RSS delta after 10,000 ticks < 4 MiB",
            delta.abs() < 4.0 * 1_048_576.0,
        ),
        (
            "all RSS readings are real and non-zero",
            readings.iter().all(|rss| *rss > 0.0) && before > 0.0 && after > 0.0,
        ),
    ] {
        *checks.entry(name.to_string()).or_insert(true) &= passed;
    }
    Ok(())
}

fn run_parent(config: &Config) -> BenchResult<bool> {
    let executable = env::current_exe()?;
    let logical_cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut samples = BTreeMap::new();
    let mut checks = BTreeMap::new();
    let mut skipped = BTreeMap::new();
    let mut load_samples = vec![sample_load("before_rep_1", logical_cpus)];
    for rep in 1..=config.reps {
        eprintln!("rep {rep}/{}", config.reps);
        for suite in &config.suites {
            if suite == "memory" {
                memory_rep(&executable, &mut samples, &mut checks)?;
            } else {
                let raw = child(&executable, suite)?;
                collect_samples(&raw, &mut samples)?;
                if let Some(reason) = raw["skipped"].as_str() {
                    skipped.insert(suite.clone(), reason.to_string());
                }
            }
        }
        load_samples.push(sample_load(&format!("after_rep_{rep}"), logical_cpus));
    }
    if samples.values().any(|values| values.len() != config.reps) {
        return Err("a metric did not supply exactly one sample per repetition".into());
    }
    let metrics = aggregate(samples);
    let load = load_report(load_samples);
    let contended = !load["available"].as_bool().is_some_and(|v| v)
        || load["max_cpu_pct"]
            .as_f64()
            .is_some_and(|v| v > LOAD_THRESHOLD);
    let grid: Vec<Value> = if config.suites.iter().any(|s| s == "throughput") {
        workloads::grid_cells()
            .into_iter()
            .map(|cell| {
                let metric = &metrics[&cell.metric];
                json!({
                    "env": cell.env, "num_envs": cell.num_envs, "threads": cell.threads,
                    "metric": cell.metric, "p10": metric["p10"],
                    "median": metric["median"], "p90": metric["p90"],
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    let passed = checks.values().all(|passed| *passed);
    let raw = json!({
        "schema": "engine-bench/v2",
        "date_unix": SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        "host": {"os": env::consts::OS, "arch": env::consts::ARCH,
                 "cpu": cpu_model(), "logical_cpus": logical_cpus},
        "rust": command_line("rustc", &["--version"]).unwrap_or_else(|| "unknown".into()),
        "commit": command_line("git", &["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".into()),
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "reps": config.reps, "suites": config.suites, "skipped": skipped,
        "contended": contended, "load": load, "metrics": metrics, "vec_grid": grid,
        "checks": checks.iter().map(|(check, passed)| json!({"check": check, "passed": passed})).collect::<Vec<_>>(),
    });
    print_report(&raw)?;
    let mut written = Vec::new();
    if let Some(path) = &config.json_path {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, format!("{}\n", serde_json::to_string_pretty(&raw)?))?;
        written.push(path.display().to_string());
    }
    if !config.no_write && config.suites.len() == ALL_SUITES.len() {
        let root = workspace_root()?;
        let markdown = markdown_report(&raw)?;
        let section = readme_section(&raw)?;
        update_readme(&root, &section)?;
        fs::write(root.join("BENCHMARKS.md"), markdown)?;
        written.extend([
            "BENCHMARKS.md".to_string(),
            "README.md (marked section)".to_string(),
        ]);
    } else if !config.no_write {
        println!("docs were not written: partial suite run");
    }
    if written.is_empty() {
        println!("files written: none");
    } else {
        println!("files written: {}", written.join(", "));
    }
    Ok(passed)
}

fn sample_load(label: &str, logical_cpus: usize) -> Value {
    match platform_load(logical_cpus) {
        Ok(mut sample) => {
            sample["label"] = json!(label);
            sample["available"] = json!(true);
            sample
        }
        Err(error) => json!({"label": label, "available": false, "error": error.to_string()}),
    }
}

fn load_report(samples: Vec<Value>) -> Value {
    let max = samples
        .iter()
        .filter_map(|sample| sample["cpu_pct"].as_f64())
        .reduce(f64::max);
    let methods: BTreeSet<&str> = samples
        .iter()
        .filter_map(|sample| sample["method"].as_str())
        .collect();
    let errors: Vec<&str> = samples
        .iter()
        .filter_map(|sample| sample["error"].as_str())
        .collect();
    json!({
        "available": max.is_some(), "threshold_pct": LOAD_THRESHOLD,
        "method": methods.into_iter().collect::<Vec<_>>().join("; "),
        "error": if errors.is_empty() { None } else { Some(errors.join("; ")) },
        "max_cpu_pct": max, "samples": samples,
    })
}

#[cfg(target_os = "windows")]
fn platform_load(_logical_cpus: usize) -> BenchResult<Value> {
    let script = r#"$ErrorActionPreference = 'Stop'
try {
    $samples = Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 2 -ErrorAction Stop
    $value = [double]($samples[-1].CounterSamples[0].CookedValue)
    if ([double]::IsNaN($value) -or [double]::IsInfinity($value) -or $value -lt 0 -or $value -gt 100) { throw 'invalid CookedValue' }
    @{ method = 'Get-Counter'; cpu_pct = $value } | ConvertTo-Json -Compress
} catch {
    $counterError = $_.Exception.Message
    try {
        $value = (Get-CimInstance Win32_Processor -ErrorAction Stop | Measure-Object -Property LoadPercentage -Average).Average
        if ($null -eq $value) { throw 'no processor LoadPercentage' }
        @{ method = 'Get-CimInstance Win32_Processor'; cpu_pct = [double]$value; counter_error = $counterError } | ConvertTo-Json -Compress
    } catch { [Console]::Error.WriteLine("Get-Counter: $counterError; CIM: $($_.Exception.Message)"); exit 1 }
}"#;
    let output = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "Windows CPU load sampling failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    let sample: Value = serde_json::from_slice(&output.stdout)?;
    let cpu = numeric(&sample, "cpu_pct")?;
    if !(0.0..=100.0).contains(&cpu) {
        return Err("Windows CPU load was outside 0..=100".into());
    }
    Ok(sample)
}

#[cfg(target_os = "linux")]
fn platform_load(logical_cpus: usize) -> BenchResult<Value> {
    fn cpu_times() -> BenchResult<(u64, u64)> {
        let stat = fs::read_to_string("/proc/stat")?;
        let line = stat.lines().next().ok_or("empty /proc/stat")?;
        let mut fields = line.split_whitespace();
        if fields.next() != Some("cpu") {
            return Err("missing aggregate cpu row in /proc/stat".into());
        }
        // Guest times are already included in user/nice; only sum through steal.
        let times: Vec<u64> = fields.take(8).map(str::parse).collect::<Result<_, _>>()?;
        if times.len() < 5 {
            return Err("incomplete /proc/stat cpu counters".into());
        }
        Ok((times.iter().sum(), times[3] + times[4]))
    }
    let before = cpu_times()?;
    std::thread::sleep(std::time::Duration::from_secs(1));
    let after = cpu_times()?;
    let total = after
        .0
        .checked_sub(before.0)
        .filter(|n| *n > 0)
        .ok_or("invalid /proc/stat total delta")?;
    let idle = after
        .1
        .checked_sub(before.1)
        .filter(|n| *n <= total)
        .ok_or("invalid /proc/stat idle delta")?;
    let mut sample = json!({"method": "/proc/stat (1s busy delta)", "cpu_pct": (total - idle) as f64 / total as f64 * 100.0});
    let loadavg = fs::read_to_string("/proc/loadavg")
        .map_err(|error| error.to_string())
        .and_then(|text| {
            text.split_whitespace()
                .next()
                .ok_or_else(|| "empty /proc/loadavg".to_string())?
                .parse::<f64>()
                .map_err(|error| error.to_string())
        });
    match loadavg {
        Ok(value) if value.is_finite() && value >= 0.0 => {
            sample["loadavg_1m"] = json!(value);
            sample["loadavg_pct"] = json!(value / logical_cpus as f64 * 100.0);
        }
        other => sample["loadavg_error"] = json!(format!("{other:?}")),
    }
    Ok(sample)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn platform_load(_logical_cpus: usize) -> BenchResult<Value> {
    Err(format!("CPU load sampling is unsupported on {}", env::consts::OS).into())
}

fn print_report(raw: &Value) -> BenchResult<()> {
    let metrics = raw["metrics"].as_object().ok_or("missing metrics")?;
    for (name, metric) in metrics {
        println!(
            "{name}: median={:.3} p10={:.3} p90={:.3} {} spread={}",
            numeric(metric, "median")?,
            numeric(metric, "p10")?,
            numeric(metric, "p90")?,
            metric["unit"].as_str().unwrap_or(""),
            spread_text(metric)
        );
    }
    let max = raw["load"]["max_cpu_pct"]
        .as_f64()
        .map_or_else(|| "unavailable".to_string(), |v| format!("{v:.2}%"));
    println!(
        "contended={} max_cpu_load={max} (threshold > {LOAD_THRESHOLD:.1}%)",
        raw["contended"]
    );
    if let Some(skipped) = raw["skipped"].as_object() {
        for (suite, reason) in skipped {
            println!(
                "{suite}: skipped ({})",
                reason.as_str().unwrap_or("unknown")
            );
        }
    }
    if let Some(checks) = raw["checks"].as_array() {
        for check in checks {
            println!(
                "[{}] {}",
                if check["passed"] == true { "x" } else { " " },
                check["check"].as_str().unwrap_or("unknown")
            );
        }
    }
    Ok(())
}

fn spread_text(metric: &Value) -> String {
    metric["spread"]
        .as_f64()
        .map_or_else(|| "null".into(), |v| format!("{:.2}%", v * 100.0))
}

fn markdown_table(raw: &Value, prefix: &str) -> BenchResult<String> {
    let metrics = raw["metrics"].as_object().ok_or("missing metrics")?;
    let mut table =
        "| Metric | Unit | p10 | Median | p90 | Spread |\n|---|---|---:|---:|---:|---:|\n"
            .to_string();
    for (name, metric) in metrics.iter().filter(|(name, _)| name.starts_with(prefix)) {
        table.push_str(&format!(
            "| `{name}` | {} | {:.3} | {:.3} | {:.3} | {} |\n",
            metric["unit"].as_str().unwrap_or(""),
            numeric(metric, "p10")?,
            numeric(metric, "median")?,
            numeric(metric, "p90")?,
            spread_text(metric)
        ));
    }
    Ok(table)
}

fn markdown_report(raw: &Value) -> BenchResult<String> {
    let host = &raw["host"];
    let max = raw["load"]["max_cpu_pct"]
        .as_f64()
        .map_or_else(|| "unavailable".into(), |v| format!("{v:.2}%"));
    let mut text = format!(
        "# Benchmarks\n\nGenerated by `engine-bench` from the result JSON below.\n\n\
- **Date:** unix {}\n- **Host:** {} {}, {} ({} logical CPUs)\n\
- **Rust:** {}\n- **Git commit:** `{}`\n- **Profile:** {}\n\
- **Reps:** {}\n- **Suites:** {}\n- **Contended:** {} (max CPU load {max}; threshold > 25%)\n\n",
        raw["date_unix"],
        host["os"].as_str().unwrap_or("unknown"),
        host["arch"].as_str().unwrap_or("unknown"),
        host["cpu"].as_str().unwrap_or("unknown"),
        host["logical_cpus"],
        raw["rust"].as_str().unwrap_or("unknown"),
        raw["commit"].as_str().unwrap_or("unknown"),
        raw["profile"].as_str().unwrap_or("unknown"),
        raw["reps"],
        raw["suites"],
        raw["contended"]
    );
    text.push_str("## Single-thread throughput\n\n300 warmup ticks, then exactly 3,000 measured ticks per repetition. The `ondemand` rows run the same zero-action schedule under `HashPolicy::OnDemand`, which skips the per-tick world hash.\n\n");
    text.push_str(&markdown_table(raw, "st.")?);
    text.push_str("\n## VecWorld grid\n\nZero actions; 10 warmup ticks, then max(16, 32768 / num_envs) measured ticks. Cells show median env-steps/s.\n\n| Env | Envs | 1 thread | 2 threads | 4 threads | 8 threads |\n|---|---:|---:|---:|---:|---:|\n");
    for env_name in ["arena", "forage"] {
        for envs in [64, 256, 1024] {
            text.push_str(&format!("| {env_name} | {envs} |"));
            for threads in [1, 2, 4, 8] {
                let name = format!("vec.{env_name}.zero.e{envs}.t{threads}.env_steps_per_sec");
                text.push_str(&format!(
                    " {:.0} |",
                    numeric(&raw["metrics"][&name], "median")?
                ));
            }
            text.push('\n');
        }
    }
    text.push_str("\nGrid percentiles and spread:\n\n");
    text.push_str(&markdown_table(raw, "vec.")?);
    for (heading, prefix, description) in [
        ("Microbenchmarks", "micro.", "Arena at tick 100; means over 2,000 calls per repetition."),
        ("Snapshot", "snapshot.", "Arena at tick 100; each repetition contributes its inner median and p99 over 200 iterations, plus sealed bytes. `fork` is the envelope path, `clone_fork` the in-memory path. `first_step_after_restore` is the first tick after a restore (envelope or in-memory) and `steady_step` the median of the next three, over 200 iterations."),
        ("Search", "search.", "Arena, 64 branches of 60 ticks through an 8-thread protocol server. Sequential snapshot fork plus step uses 128 calls; rollout uses one. Both paths are warmed, final hashes and reward bits must match, and sequential forks are closed outside the timed interval."),
        ("Memory", "memory.", "Fresh process per RSS scenario per repetition. MB = bytes / 1,048,576; KB = bytes / 1,024. Stability: 1,000 warmup + 10,000 measured ticks."),
        ("Vision", "vision.", "Arena at tick 100, 64x64, FOV 60 degrees, range 50 m, pitch 0.3; 3 warmup captures + mean of 20 timed captures."),
    ] {
        text.push_str(&format!("\n## {heading}\n\n{description}\n\n"));
        if prefix == "vision." && raw["skipped"]["vision"].is_string() {
            text.push_str(&format!("Skipped: {}.\n", raw["skipped"]["vision"].as_str().unwrap_or("unknown")));
        } else {
            text.push_str(&markdown_table(raw, prefix)?);
        }
    }
    text.push_str("\n## Checks\n\n");
    if let Some(checks) = raw["checks"].as_array() {
        for check in checks {
            text.push_str(&format!(
                "- [{}] {}\n",
                if check["passed"] == true { "x" } else { " " },
                check["check"].as_str().unwrap_or("unknown")
            ));
        }
    }
    text.push_str("\nPercentiles use linear interpolation at (n - 1) * q. Spread = p90 / p10 - 1 for positive p10; equal nonpositive endpoints give 0, otherwise null. Contention is host CPU busy > 25% in any between-rep sample (or entirely unavailable sampling).\n\nScripted-action numbers must be re-recorded after P1-M2 changes the dynamics. `bench/baseline.json` is report-only.\n\n## Reproduce and gate\n\n```text\ncargo run --release -p engine-bench --features vision-cpu -- --reps 7\ncargo run --release -p engine-bench -- --no-write --json target/bench/a.json --reps 7\ncargo run --release -p engine-bench -- --no-write --json target/bench/b.json --reps 7\npython scripts/bench_gate.py --compare target/bench/a.json target/bench/b.json --metric st.arena.zero.ticks_per_sec --max-delta 0.07\n```\n\nGate exits: 0 pass, 1 input error or failed comparison, 2 inconclusive (contention or excessive/null spread).\n\n## Full result JSON\n\n```json\n");
    text.push_str(&serde_json::to_string_pretty(raw)?);
    text.push_str("\n```\n");
    Ok(text)
}

fn readme_section(raw: &Value) -> BenchResult<String> {
    let metrics = &raw["metrics"];
    let value = |name: &str| numeric(&metrics[name], "median");
    Ok(format!(
        "## Benchmarks\n\nMeasured on {} ({}, {} logical CPUs), {} reps; contended: {}.\n\n\
| Metric | Median |\n|---|---:|\n\
| Single world, 100 bodies RSS | {:.2} MB |\n\
| 128 -> 256 env marginal RSS | {:.1} KB/env |\n\
| `st.arena.zero` ticks/s | {:.0} (p10-p90: {:.0}-{:.0}) |\n\
| `vec.arena.zero.e64.t8` env-steps/s | {:.0} |\n\
| Snapshot create | {:.1} us |\n| Snapshot restore | {:.1} us |\n\n\
Full details, reproduction commands and result JSON: [BENCHMARKS.md](BENCHMARKS.md).",
        raw["host"]["os"].as_str().unwrap_or("unknown"),
        raw["host"]["cpu"].as_str().unwrap_or("unknown"),
        raw["host"]["logical_cpus"],
        raw["reps"],
        raw["contended"],
        value("memory.single100.rss_mb")?,
        value("memory.marginal_kb_per_env")?,
        value("st.arena.zero.ticks_per_sec")?,
        numeric(&metrics["st.arena.zero.ticks_per_sec"], "p10")?,
        numeric(&metrics["st.arena.zero.ticks_per_sec"], "p90")?,
        value("vec.arena.zero.e64.t8.env_steps_per_sec")?,
        value("snapshot.arena.create_us")?,
        value("snapshot.arena.restore_us")?
    ))
}

fn workspace_root() -> BenchResult<PathBuf> {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "could not resolve workspace root".into())
}

fn update_readme(root: &Path, section: &str) -> BenchResult<()> {
    let path = root.join("README.md");
    let bytes = fs::read(&path)?;
    let text = String::from_utf8(bytes)?;
    const START: &str = "<!-- BENCHMARKS:START -->";
    const END: &str = "<!-- BENCHMARKS:END -->";
    let start = text
        .find(START)
        .ok_or("README benchmark start marker missing")?
        + START.len();
    let end = text[start..]
        .find(END)
        .map(|pos| start + pos)
        .ok_or("README benchmark end marker missing")?;
    let newline = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let section = section.replace('\n', newline);
    fs::write(
        path,
        format!(
            "{}{newline}{section}{newline}{}",
            &text[..start],
            &text[end..]
        ),
    )?;
    Ok(())
}

fn command_line(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    text.lines()
        .next()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
}

fn cpu_model() -> String {
    if let Ok(identifier) = env::var("PROCESSOR_IDENTIFIER") {
        if !identifier.trim().is_empty() {
            return identifier;
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
        for line in text.lines() {
            if let Some((key, value)) = line.split_once(':') {
                if key.trim() == "model name" {
                    return value.trim().to_string();
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(value) = command_line("sysctl", &["-n", "machdep.cpu.brand_string"]) {
        return value;
    }
    "unknown CPU".to_string()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn percentile_interpolates_single_and_seven_samples() {
        assert_eq!(percentile(&[42.0], 0.1), 42.0);
        assert_eq!(percentile(&[42.0], 0.5), 42.0);
        assert_eq!(percentile(&[42.0], 0.9), 42.0);
        let values = [60.0, 0.0, 40.0, 20.0, 50.0, 10.0, 30.0];
        assert!((percentile(&values, 0.1) - 6.0).abs() < 1e-12);
        assert_eq!(percentile(&values, 0.5), 30.0);
        assert!((percentile(&values, 0.9) - 54.0).abs() < 1e-12);
    }

    #[test]
    fn spread_handles_nonpositive_endpoints() {
        assert_eq!(spread(10.0, 15.0), Some(0.5));
        assert_eq!(spread(0.0, 0.0), Some(0.0));
        assert_eq!(spread(-2.0, -2.0), Some(0.0));
        assert_eq!(spread(0.0, 1.0), None);
        assert_eq!(spread(-2.0, -1.0), None);
    }

    #[test]
    fn cli_accepts_valid_flags_in_any_order() {
        assert_eq!(
            parse_cli(&args(&[
                "--suite",
                "snapshot",
                "--json",
                "target/x.json",
                "--reps",
                "7",
                "--no-write"
            ]))
            .unwrap(),
            Parsed::Run(Config {
                no_write: true,
                json_path: Some(PathBuf::from("target/x.json")),
                reps: 7,
                suites: vec!["snapshot".into()]
            })
        );
        assert!(matches!(
            parse_cli(&[]),
            Ok(Parsed::Run(Config { reps: 5, .. }))
        ));
        assert_eq!(parse_cli(&args(&["-h"])).unwrap(), Parsed::Help);
    }

    #[test]
    fn cli_rejects_unknown_flags_zero_reps_and_unknown_suites() {
        for values in [
            &["--unknown"][..],
            &["--reps", "0"],
            &["--suite", "bogus"],
            &["--json"],
            &["--reps", "101"],
            &["--reps", "1.5"],
        ] {
            assert!(parse_cli(&args(values)).is_err(), "{values:?}");
        }
    }

    #[test]
    fn search_suite_and_metric_metadata_are_explicit() {
        assert!(matches!(
            parse_cli(&args(&["--suite", "search"])),
            Ok(Parsed::Run(Config { suites, .. })) if suites == ["search"]
        ));
        assert_eq!(metric_metadata("search.arena.rollout_ms"), ("ms", "lower"));
        assert_eq!(
            metric_metadata("search.arena.rollout_calls"),
            ("calls", "lower")
        );
        assert_eq!(
            metric_metadata("search.arena.rollout_response_bytes"),
            ("bytes", "lower")
        );
        assert_eq!(
            metric_metadata("search.arena.rollout_env_delta"),
            ("envs", "lower")
        );
    }
}
