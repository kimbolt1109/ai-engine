//! In-process `VecWorld` baseline for `python/tests/bench_vec.py` and
//! `scripts/bench_ffi.py`.
//!
//! Steps a vectorized world with zero actions straight through the Rust API (no
//! FFI, no Python) and prints one JSON line, so a Python benchmark can compare
//! its `ai_engine_vec_step2` throughput with what the same world does in-process
//! in the same run.
//!
//! ```text
//! cargo run --release -p engine-ffi --example vec_inproc -- \
//!     physics_arena_3d 256 8 40 5
//! ```
//!
//! Arguments: `env_type num_envs threads steps [warmup]`.

use std::error::Error;
use std::io::{BufRead, Write};
use std::time::Instant;

use std::ffi::CString;
use std::ptr::null_mut;

use engine_envs::{AnyEnv, EnvKind};
use engine_ffi::{ai_engine_vec_create_ex, ai_engine_vec_destroy, ai_engine_vec_step2};
use engine_vec::VecWorld;
use serde_json::json;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        return Err("usage: vec_inproc env_type num_envs threads steps [warmup]".into());
    }
    let kind = EnvKind::parse(&args[0]).ok_or("unknown env_type")?;
    let num_envs: usize = args[1].parse()?;
    let threads: usize = args[2].parse()?;
    let steps: u64 = args[3].parse()?;
    let warmup: u64 = match args.get(4) {
        Some(value) => value.parse()?,
        None => 5,
    };
    let mode = args.get(5).map_or("inproc", String::as_str);
    let through_ffi = mode == "ffi";
    let start;
    if through_ffi {
        let name = CString::new(kind.label())?;
        let handle = ai_engine_vec_create_ex(
            name.as_ptr(),
            std::ptr::null(),
            num_envs,
            20_261_206,
            threads,
        );
        if handle.is_null() {
            return Err("ai_engine_vec_create_ex failed".into());
        }
        let probe = VecWorld::new(1, 0, 1, || AnyEnv::new(kind))?;
        let (obs_dim, action_dim) = (probe.obs_dim(), probe.action_dim());
        let actions = vec![0.0f32; num_envs * action_dim];
        let mut obs = vec![0.0f32; num_envs * obs_dim];
        let mut final_obs = vec![0.0f32; num_envs * obs_dim];
        let mut rewards = vec![0.0f32; num_envs];
        let mut terminated = vec![0u8; num_envs];
        let mut truncated = vec![0u8; num_envs];
        let mut step = || {
            ai_engine_vec_step2(
                handle,
                actions.as_ptr(),
                actions.len(),
                obs.as_mut_ptr(),
                obs.len(),
                rewards.as_mut_ptr(),
                rewards.len(),
                terminated.as_mut_ptr(),
                terminated.len(),
                truncated.as_mut_ptr(),
                truncated.len(),
                final_obs.as_mut_ptr(),
                final_obs.len(),
                null_mut(),
                0,
            )
        };
        for _ in 0..warmup {
            if step() != 0 {
                return Err("ai_engine_vec_step2 failed".into());
            }
        }
        start = Instant::now();
        for _ in 0..steps {
            if step() != 0 {
                return Err("ai_engine_vec_step2 failed".into());
            }
        }
        ai_engine_vec_destroy(handle);
    } else {
        let mut world = VecWorld::new(num_envs, 20_261_206, threads, || AnyEnv::new(kind))?;
        let actions = vec![0.0f32; num_envs * world.action_dim()];
        for _ in 0..warmup {
            world.step(&actions)?;
        }
        if mode == "serve" {
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                let line = line?;
                let mut words = line.split_whitespace();
                match (words.next(), words.next()) {
                    (Some("run"), Some(count)) => {
                        let count: u64 = count.parse()?;
                        let window = Instant::now();
                        for _ in 0..count {
                            world.step(&actions)?;
                        }
                        let seconds = window.elapsed().as_secs_f64();
                        println!(
                            "{}",
                            report(kind, num_envs, threads, "serve", count, seconds)
                        );
                        std::io::stdout().flush()?;
                    }
                    _ => break,
                }
            }
            return Ok(());
        }
        start = Instant::now();
        for _ in 0..steps {
            world.step(&actions)?;
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    println!("{}", report(kind, num_envs, threads, mode, steps, seconds));
    Ok(())
}

fn report(
    kind: EnvKind,
    num_envs: usize,
    threads: usize,
    mode: &str,
    steps: u64,
    seconds: f64,
) -> serde_json::Value {
    let env_steps = (steps * num_envs as u64) as f64;
    json!({
        "env_type": kind.label(),
        "num_envs": num_envs,
        "threads": threads,
        "mode": mode,
        "steps": steps,
        "seconds": seconds,
        "env_steps_per_sec": env_steps / seconds,
        "us_per_call": seconds / steps as f64 * 1e6,
    })
}
