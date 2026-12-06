#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Invariants D1, D2 and S3 enforced by scanning the simulation sources.
//!
//! These are deliberately source-level checks: a `HashMap` compiled into a
//! simulation crate is a determinism bug even if the current test suite never
//! iterates it.

use std::fs;
use std::path::{Path, PathBuf};

fn crate_sources(crate_name: &str) -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join(crate_name)
        .join("src");
    let mut files = Vec::new();
    collect(&root, &mut files);
    files.sort();
    assert!(!files.is_empty(), "no sources found for {crate_name}");
    files
}

fn collect(directory: &Path, files: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(directory).unwrap();
    for entry in entries {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_dir() {
            collect(&path, files);
        } else if path.extension().map(|ext| ext == "rs").unwrap_or(false) {
            files.push(path);
        }
    }
}

fn code_lines(path: &Path) -> Vec<(usize, String)> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .enumerate()
        .map(|(index, line)| {
            let code = line.split("//").next().unwrap_or(line).to_string();
            (index + 1, code)
        })
        .collect()
}

#[test]
fn no_nondeterministic_collections_in_sim_paths() {
    for crate_name in [
        "engine-core",
        "engine-physics",
        "engine-snapshot",
        "engine-vec",
        "engine-envs",
    ] {
        for file in crate_sources(crate_name) {
            for (line, code) in code_lines(&file) {
                assert!(
                    !code.contains("HashMap") && !code.contains("HashSet"),
                    "{}:{} uses a nondeterministic collection: {}",
                    file.display(),
                    line,
                    code.trim()
                );
            }
        }
    }
}

#[test]
fn no_ambient_nondeterminism() {
    let banned = [
        "SystemTime::now",
        "Instant::now",
        "thread_rng(",
        "rand::random",
        "OsRng",
    ];
    for crate_name in [
        "engine-core",
        "engine-physics",
        "engine-snapshot",
        "engine-vec",
        "engine-envs",
    ] {
        for file in crate_sources(crate_name) {
            for (line, code) in code_lines(&file) {
                for pattern in banned {
                    assert!(
                        !code.contains(pattern),
                        "{}:{} uses ambient nondeterminism `{pattern}`",
                        file.display(),
                        line
                    );
                }
            }
        }
    }
}

#[test]
fn unsafe_is_confined_to_engine_ffi() {
    for crate_name in [
        "engine-core",
        "engine-physics",
        "engine-snapshot",
        "engine-vec",
        "engine-envs",
        "engine-vision",
        "engine-protocol",
        "engine-bench",
    ] {
        for file in crate_sources(crate_name) {
            for (line, code) in code_lines(&file) {
                let hazardous = code.contains("unsafe {")
                    || code.contains("unsafe fn")
                    || code.contains("unsafe impl")
                    || code.contains("unsafe trait");
                assert!(
                    !hazardous,
                    "{}:{} contains unsafe code outside engine-ffi",
                    file.display(),
                    line
                );
            }
        }
    }
}
