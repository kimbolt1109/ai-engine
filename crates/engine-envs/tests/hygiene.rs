#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Invariants D1, D2, D12 and S3 enforced by scanning the simulation sources.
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
        "engine-vision",
        "engine-scene",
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
        "engine-vision",
        "engine-scene",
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
        "engine-scene",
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

/// Float functions whose `std` implementations call the platform C runtime and
/// may differ in the last bit between operating systems. Simulation code must
/// call the pure-Rust `libm` equivalents (`libm::sinf`, `libm::atan2f`, ...).
const STD_TRANSCENDENTALS: [&str; 25] = [
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sin_cos", "sinh", "cosh", "tanh",
    "asinh", "acosh", "atanh", "exp", "exp2", "exp_m1", "ln", "ln_1p", "log", "log2", "log10",
    "powf", "cbrt", "hypot",
];

fn is_identifier_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// Returns the offending call (`.sin(` or `f32::sin`) when `code` uses a `std`
/// transcendental as a method or as a path.
fn std_transcendental_use(code: &str) -> Option<String> {
    for name in STD_TRANSCENDENTALS {
        let method = format!(".{name}(");
        if code.contains(&method) {
            return Some(method);
        }
        for primitive in ["f32", "f64"] {
            let path = format!("{primitive}::{name}");
            let mut rest = code;
            while let Some(position) = rest.find(&path) {
                let after = &rest[position + path.len()..];
                if !after.chars().next().is_some_and(is_identifier_char) {
                    return Some(path);
                }
                rest = after;
            }
        }
    }
    None
}

#[test]
fn std_transcendental_detector_flags_calls_and_paths() {
    for flagged in [
        "let a = yaw.sin();",
        "let a = (t * 0.05).cos();",
        "x.atan2(z)",
        "let (s, c) = angle.sin_cos();",
        "(fov * 0.5).tan()",
        "v.iter().map(f32::sin)",
        "f64::exp(1.0)",
        "value.powf(0.5)",
        "ratio.ln()",
    ] {
        assert!(
            std_transcendental_use(flagged).is_some(),
            "detector missed `{flagged}`"
        );
    }
    for allowed in [
        "let a = libm::sinf(yaw);",
        "let a = libm::atan2f(x, z);",
        "(x * x).sqrt()",
        "let _ = std::f32::consts::TAU;",
        "value.powi(2)",
        "let b = f32::sinh_like(x);",
        "result.expect(\"msg\")",
        "value.is_finite()",
    ] {
        assert!(
            std_transcendental_use(allowed).is_none(),
            "detector flagged `{allowed}`"
        );
    }
}

#[test]
fn no_std_transcendentals_in_sim_paths() {
    for crate_name in [
        "engine-core",
        "engine-physics",
        "engine-envs",
        "engine-vision",
        "engine-scene",
    ] {
        for file in crate_sources(crate_name) {
            for (line, code) in code_lines(&file) {
                if let Some(call) = std_transcendental_use(&code) {
                    panic!(
                        "{}:{} calls std `{call}`; simulation code must use libm (D12): {}",
                        file.display(),
                        line,
                        code.trim()
                    );
                }
            }
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap()
        .to_path_buf()
}

#[test]
fn clippy_toml_covers_every_std_transcendental() {
    let text = fs::read_to_string(workspace_root().join("clippy.toml")).unwrap();
    for name in STD_TRANSCENDENTALS {
        for primitive in ["f32", "f64"] {
            let entry = format!("path = \"{primitive}::{name}\"");
            assert!(
                text.contains(&entry),
                "clippy.toml must disallow {primitive}::{name} (D12)"
            );
        }
    }
}

#[test]
fn golden_test_has_no_os_branches() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden.rs");
    for (line, code) in code_lines(&path) {
        for pattern in [
            "target_os",
            "target_family",
            "cfg(windows",
            "cfg(unix",
            "cfg!(windows",
            "cfg!(unix",
        ] {
            assert!(
                !code.contains(pattern),
                "{}:{} branches on the operating system (`{pattern}`); golden fixtures must \
                 hold on every CI OS without special cases (D13)",
                path.display(),
                line
            );
        }
    }
}
