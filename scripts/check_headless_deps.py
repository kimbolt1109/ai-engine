"""Fail if the default headless dependency tree contains a GUI/windowing/audio/render crate.

Run: python scripts/check_headless_deps.py
"""

from __future__ import annotations

import subprocess
import sys

BANNED = {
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
}

PACKAGES = [
    "engine-core",
    "engine-physics",
    "engine-snapshot",
    "engine-vec",
    "engine-envs",
    "engine-protocol",
]


def main() -> int:
    command = ["cargo", "tree", "--edges", "normal", "--prefix", "none"]
    for package in PACKAGES:
        command.extend(["-p", package])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        return 2

    names = set()
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("["):
            continue
        token = line.split(" v", 1)[0].strip()
        if token:
            names.add(token.split(" ", 1)[0])

    violations = sorted(names & BANNED)
    print(f"default headless dependency graph: {len(names)} unique crates")
    if violations:
        print("BANNED CRATES FOUND: " + ", ".join(violations), file=sys.stderr)
        return 1
    print("no banned GUI/windowing/audio/render crates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
