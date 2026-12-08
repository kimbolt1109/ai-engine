"""Same-run benchmark of `ai_engine_vec_step2` against the in-process `VecWorld`.

    cargo build --release -p engine-ffi --example vec_inproc
    python python/tests/bench_vec.py [--rounds 9] [--json PATH]

Gates (arena, zero actions; every round times Python and the in-process world
back to back):

- n=256, 8 threads: step2 env-steps/s >= 0.90x the in-process world's.
- n=1, 1 thread: step2 per-call cost <= 1.30x the in-process world's.

This is not a pytest module (the name does not start with `test_`); it is the
gate suite of `scripts/bench_ffi.py`, which holds the implementation and the
broader `--suite grid` report. Exit codes: 0 pass, 1 fail, 2 inconclusive (host
load above 25 percent or a spread above 15 percent).
"""

from __future__ import annotations

import pathlib
import sys

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import bench_ffi  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(bench_ffi.main(["--suite", "gate", *sys.argv[1:]]))
