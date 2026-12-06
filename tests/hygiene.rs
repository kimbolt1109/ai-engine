#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Workspace-wide dependency and unsafe-code hygiene.

use std::fs;
use std::path::{Path, PathBuf};

const BANNED: &[&str] = &[
    "winit",
    "egui",
    "eframe",
    "wgpu",
    "ash",
    "vulkano",
    "rodio",
    "cpal",
    "bevy_render",
    "bevy_window",
    "bevy_ui",
    "bevy_audio",
    "sdl2",
    "glfw",
];

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn rust_files(directory: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|name| name == "target") {
                continue;
            }
            rust_files(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
}

#[test]
fn cargo_lock_has_no_banned_gui_windowing_audio_or_render_crates() {
    let lock = fs::read_to_string(workspace_root().join("Cargo.lock")).unwrap();
    for line in lock.lines() {
        let Some(rest) = line.trim().strip_prefix("name = \"") else {
            continue;
        };
        let Some(name) = rest.strip_suffix('"') else {
            continue;
        };
        assert!(
            !BANNED.contains(&name),
            "banned dependency `{name}` appears in Cargo.lock"
        );
    }
}

#[test]
fn unsafe_code_is_confined_to_engine_ffi() {
    let crates = workspace_root().join("crates");
    let mut checked = 0usize;
    for entry in fs::read_dir(&crates).unwrap().flatten() {
        let directory = entry.path();
        if !directory.is_dir() {
            continue;
        }
        let name = directory
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let src = directory.join("src");
        if !src.is_dir() {
            continue;
        }
        let mut files = Vec::new();
        rust_files(&src, &mut files);
        for file in files {
            let text = fs::read_to_string(&file).unwrap();
            if name == "engine-ffi" {
                assert!(
                    !text.contains("#![forbid(unsafe_code)]"),
                    "{} must keep the FFI unsafe surface available",
                    file.display()
                );
                continue;
            }
            let is_crate_root = file
                .file_name()
                .is_some_and(|name| name == "lib.rs" || name == "main.rs");
            if is_crate_root {
                assert!(
                    text.lines()
                        .take(4)
                        .any(|line| line.contains("#![forbid(unsafe_code)]")),
                    "{} must start with #![forbid(unsafe_code)]",
                    file.display()
                );
            }
            for pattern in ["unsafe {", "unsafe fn", "unsafe impl"] {
                assert!(
                    !text.contains(pattern),
                    "{} contains `{pattern}` outside engine-ffi",
                    file.display()
                );
            }
            checked += 1;
        }
    }
    assert!(checked >= 8, "expected to scan the workspace crates");
}

#[test]
fn root_crate_forbids_unsafe_code() {
    let text = fs::read_to_string(workspace_root().join("src/lib.rs")).unwrap();
    assert!(text.contains("#![forbid(unsafe_code)]"));
}
