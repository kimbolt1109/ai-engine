"""Benchmark the Python/FFI path against the in-process Rust `VecWorld`.

Every number is a same-run ratio: each round times a short window of
`ai_engine_vec_step2` calls through ctypes and then a window of the in-process
baseline (the `vec_inproc` example in `serve` mode, which steps the same
`VecWorld` with no FFI and no Python and stays alive between windows),
alternating which goes first, so slow drift and background load hit both sides
alike. Single-thread comparisons also pin both processes to one logical CPU
(`--cpu`, default the last; `--no-pin` disables it): a long-lived process that the
scheduler parks on a core shared with a busy neighbour otherwise looks up to 2x
slower than a freshly started one for reasons unrelated to the code. Absolute
numbers are reported but never gated.

Build once (release; the debug library is far slower and is refused):

    cargo build --release -p engine-ffi --example vec_inproc

Run:

    python scripts/bench_ffi.py                    # gate suite, then the grid
    python scripts/bench_ffi.py --suite gate --json target/bench/ffi.json
    python python/tests/bench_vec.py               # the gate suite only

Gate suite (P3-M1 acceptance), arena, zero actions:

    ffi.vec256.t8.paired_rate_ratio >= 0.90   (step2 env-steps/s over the in-process world's)
    ffi.vec1.t1.paired_cost_ratio   <= 1.30   (step2 per-call cost over the in-process world's)

A paired ratio is computed per round, from two windows that saw the same host
state; the gate uses its median. The JSON report has the same shape as
engine-bench's, so `python scripts/bench_gate.py --run ffi.json --ratio
'ffi.vec1.t1.step2_us/ffi.vec1.t1.inproc_us<=1.30'` works on it as well.
Exit codes: 0 gates pass, 1 a gate fails with a clean measurement, 2 inconclusive
(CPU load above 25 percent, or a metric's p90/p10 spread above 15 percent).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402

from ai_engine import VecEngine  # noqa: E402
from ai_engine._ffi import AIEngineError, load_library  # noqa: E402

CONTENTION_THRESHOLD_PCT = 25.0
MAX_SPREAD = 0.15
SEED = 20_261_206
EXE = ".exe" if sys.platform == "win32" else ""
RELEASE_LIB = {
    "win32": "engine_ffi.dll",
    "darwin": "libengine_ffi.dylib",
}.get(sys.platform, "libengine_ffi.so")


# ------------------------------------------------------------------ host load


def cpu_load_pct() -> Optional[float]:
    """Total CPU load over about one second, or None when it cannot be read."""
    try:
        if sys.platform == "win32":
            script = (
                "$s = Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 1 "
                "-MaxSamples 2 -ErrorAction Stop; "
                "[double]($s[-1].CounterSamples[0].CookedValue)"
            )
            out = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            return float(out.stdout.strip().replace(",", "."))
        if sys.platform.startswith("linux"):

            def times() -> Tuple[int, int]:
                fields = pathlib.Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
                values = [int(v) for v in fields]
                return sum(values), values[3] + values[4]

            total_a, idle_a = times()
            time.sleep(1.0)
            total_b, idle_b = times()
            return 100.0 * (1.0 - (idle_b - idle_a) / max(1, total_b - total_a))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


# --------------------------------------------------------------- CPU pinning


def logical_cpus() -> int:
    return os.cpu_count() or 1


def set_affinity(target: Any, mask: int) -> bool:
    """Restrict a process (a Popen object, or None for this one) to the logical
    CPUs in `mask`. Returns False when the platform offers no way to do it."""
    try:
        if sys.platform == "win32":
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            handle = kernel32.GetCurrentProcess() if target is None else int(target._handle)
            return bool(kernel32.SetProcessAffinityMask(handle, mask))
        if hasattr(os, "sched_setaffinity"):
            cpus = {cpu for cpu in range(logical_cpus()) if mask >> cpu & 1}
            os.sched_setaffinity(0 if target is None else target.pid, cpus)
            return True
    except (OSError, AttributeError, ValueError):
        return False
    return False


# ------------------------------------------------------------------ plumbing


def release_library() -> pathlib.Path:
    path = ROOT / "target" / "release" / RELEASE_LIB
    if not path.is_file():
        raise SystemExit(
            f"{path} not found: run `cargo build --release -p engine-ffi --example vec_inproc` "
            "(benchmarks need the release build)"
        )
    return path


def inproc_binary(explicit: Optional[str]) -> pathlib.Path:
    path = pathlib.Path(explicit) if explicit else ROOT / "target" / "release" / "examples" / f"vec_inproc{EXE}"
    if not path.is_file():
        raise SystemExit(
            f"{path} not found: run `cargo build --release -p engine-ffi --example vec_inproc`"
        )
    return path


class InprocServer:
    """The `vec_inproc` example in `serve` mode: one live world, timed windows."""

    def __init__(self, binary: pathlib.Path, env_type: str, num_envs: int, threads: int) -> None:
        self.process = subprocess.Popen(
            [str(binary), env_type, str(num_envs), str(threads), "1", "20", "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def window(self, steps: int) -> Dict[str, Any]:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(f"run {steps}\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise SystemExit("vec_inproc exited unexpectedly")
        return json.loads(line)

    def close(self) -> None:
        if self.process.stdin is not None:
            try:
                self.process.stdin.write("quit\n")
                self.process.stdin.flush()
            except OSError:
                pass
            self.process.stdin.close()
        self.process.wait(timeout=30)


def time_step2(engine: VecEngine, steps: int, warmup: int = 5) -> float:
    """Seconds for `steps` calls of `step_into()` (zero actions)."""
    engine.actions[...] = 0.0
    step = engine.step_into
    for _ in range(warmup):
        step()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    return time.perf_counter() - start


def time_raw_call(engine: VecEngine, steps: int) -> float:
    """Seconds for `steps` bare `ai_engine_vec_step2` calls with prebuilt args."""
    engine.actions[...] = 0.0
    call, args = engine._step2, engine._step_args
    for _ in range(5):
        call(*args)
    start = time.perf_counter()
    for _ in range(steps):
        call(*args)
    return time.perf_counter() - start


def summarize(samples: List[float], better: str, unit: str) -> Dict[str, Any]:
    ordered = sorted(samples)

    def quantile(q: float) -> float:
        position = q * (len(ordered) - 1)
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    median = statistics.median(ordered)
    p10, p90 = quantile(0.10), quantile(0.90)
    spread = (p90 - p10) / median if median else None
    return {
        "median": median,
        "p10": p10,
        "p90": p90,
        "spread": spread,
        "better": better,
        "unit": unit,
        "samples": samples,
    }


# --------------------------------------------------------------------- suites


def compare(
    label: str,
    env_type: str,
    num_envs: int,
    threads: int,
    steps: int,
    rounds: int,
    binary: pathlib.Path,
    metrics: Dict[str, Any],
    pin_cpu: Optional[int] = None,
) -> None:
    """Time step2 and the in-process world back to back, `rounds` times. With
    `pin_cpu`, single-thread comparisons pin both processes to that logical CPU."""
    server = InprocServer(binary, env_type, num_envs, threads)
    pinned = pin_cpu is not None and threads == 1
    try:
        if pinned:
            # Both sides run on one logical CPU: a long-lived process that the
            # scheduler parks on a core shared with a busy neighbour would otherwise
            # look slower than a freshly started one for reasons that have nothing
            # to do with the code under test.
            mask = 1 << (pin_cpu % logical_cpus())
            if not (set_affinity(server.process, mask) and set_affinity(None, mask)):
                pinned = False
        with VecEngine(env_type, num_envs, seed=SEED, num_threads=threads, library=release_library()) as engine:
            server.window(max(1, steps // 4))
            python_rate: List[float] = []
            python_us: List[float] = []
            raw_us: List[float] = []
            inproc_rate: List[float] = []
            inproc_us: List[float] = []
            for round_index in range(rounds):
                order = ("python", "inproc") if round_index % 2 == 0 else ("inproc", "python")
                for side in order:
                    if side == "python":
                        seconds = time_step2(engine, steps)
                        python_us.append(seconds / steps * 1e6)
                        python_rate.append(num_envs * steps / seconds)
                        raw_us.append(time_raw_call(engine, steps) / steps * 1e6)
                    else:
                        result = server.window(steps)
                        inproc_us.append(result["us_per_call"])
                        inproc_rate.append(result["env_steps_per_sec"])
    finally:
        if pinned:
            set_affinity(None, (1 << logical_cpus()) - 1)
        server.close()
    prefix = f"ffi.{label}"
    metrics[f"{prefix}.step2_env_steps_per_sec"] = summarize(python_rate, "higher", "env-steps/s")
    metrics[f"{prefix}.inproc_env_steps_per_sec"] = summarize(inproc_rate, "higher", "env-steps/s")
    metrics[f"{prefix}.step2_us"] = summarize(python_us, "lower", "us/call")
    metrics[f"{prefix}.step2_raw_call_us"] = summarize(raw_us, "lower", "us/call")
    metrics[f"{prefix}.inproc_us"] = summarize(inproc_us, "lower", "us/call")
    # One ratio per round: both windows of a round saw the same host state, so
    # the paired ratio cancels drift that the two medians do not.
    metrics[f"{prefix}.paired_rate_ratio"] = summarize(
        [a / b for a, b in zip(python_rate, inproc_rate)], "higher", "x"
    )
    metrics[f"{prefix}.paired_cost_ratio"] = summarize(
        [a / b for a, b in zip(python_us, inproc_us)], "lower", "x"
    )


def grid(binary: pathlib.Path, rounds: int, metrics: Dict[str, Any], pin_cpu: Optional[int] = None) -> None:
    """Report-only: v2 step2 against the v1 step (which uses every CPU thread)."""
    lib = load_library(release_library())
    for env_type, tag in (("physics_arena_3d", "arena"), ("multi_agent_forage", "forage")):
        for num_envs, threads in ((1, 1), (8, 1), (64, 8), (256, 8)):
            steps = max(10, min(2000, 1500 // max(1, num_envs // 4)))
            compare(f"grid.{tag}.e{num_envs}.t{threads}", env_type, num_envs, threads, steps, rounds, binary, metrics, pin_cpu)
        for num_envs in (1, 256):
            handle = lib.ai_engine_vec_create(env_type.encode(), num_envs, SEED)
            if not handle:
                raise AIEngineError("ai_engine_vec_create failed")
            try:
                od = lib.ai_engine_vec_obs_dim(handle)
                ad = lib.ai_engine_vec_action_dim(handle)
                actions = np.zeros((num_envs, ad), dtype=np.float32)
                obs = np.zeros((num_envs, od), dtype=np.float32)
                rewards = np.zeros(num_envs, dtype=np.float32)
                done = np.zeros(num_envs, dtype=np.uint8)
                args = (handle, actions.ctypes.data, actions.size, obs.ctypes.data, rewards.ctypes.data, done.ctypes.data)
                steps = 2000 if num_envs == 1 else 40
                samples = []
                for _ in range(rounds):
                    for _ in range(10):
                        lib.ai_engine_vec_step(*args)
                    start = time.perf_counter()
                    for _ in range(steps):
                        lib.ai_engine_vec_step(*args)
                    samples.append((time.perf_counter() - start) / steps * 1e6)
                metrics[f"ffi.grid.{tag}.e{num_envs}.v1_step_us"] = summarize(samples, "lower", "us/call")
            finally:
                lib.ai_engine_vec_destroy(handle)


def evaluate_gates(report: Dict[str, Any]) -> int:
    """Gate on the median of the per-round paired ratios and print the ratio of
    the two medians next to it (the form `bench_gate.py --ratio` computes)."""
    metrics = report["metrics"]
    gates = [
        ("ffi.vec256.t8.paired_rate_ratio", "ffi.vec256.t8.step2_env_steps_per_sec",
         "ffi.vec256.t8.inproc_env_steps_per_sec", ">=", 0.90),
        ("ffi.vec1.t1.paired_cost_ratio", "ffi.vec1.t1.step2_us",
         "ffi.vec1.t1.inproc_us", "<=", 1.30),
    ]
    verdict = 0
    noisy = []
    for paired, numerator, denominator, operator, threshold in gates:
        ratio = metrics[paired]["median"]
        of_medians = metrics[numerator]["median"] / metrics[denominator]["median"]
        passed = ratio >= threshold if operator == ">=" else ratio <= threshold
        print(
            f"{paired}: median paired ratio {ratio:.3f} (need {operator} {threshold:.2f}): "
            f"{'PASS' if passed else 'FAIL'}; ratio of medians {of_medians:.3f}"
        )
        if not passed:
            verdict = 1
        spread = metrics[paired]["spread"]
        if spread is None or spread > MAX_SPREAD:
            noisy.append(f"{paired} (spread {'n/a' if spread is None else format(spread, '.1%')})")
    if report["contended"] or noisy:
        reason = "CPU load above 25%" if report["contended"] else "spread above 15% on " + ", ".join(noisy)
        print(f"INCONCLUSIVE: {reason}")
        return 2
    return verdict


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=("gate", "grid", "all"), default="all")
    parser.add_argument("--rounds", type=int, default=21, help="paired windows per configuration (default 21)")
    parser.add_argument("--json", metavar="PATH", help="write a bench_gate-compatible report")
    parser.add_argument("--inproc", metavar="PATH", help="path of the vec_inproc example binary")
    parser.add_argument(
        "--cpu",
        type=int,
        default=logical_cpus() - 1,
        help="logical CPU both processes are pinned to for single-thread comparisons (default: the last one)",
    )
    parser.add_argument("--no-pin", action="store_true", help="do not pin single-thread comparisons to one CPU")
    args = parser.parse_args(argv)

    binary = inproc_binary(args.inproc)
    release_library()
    pin_cpu = None if args.no_pin else args.cpu
    loads: List[Optional[float]] = [cpu_load_pct()]
    metrics: Dict[str, Any] = {}
    if args.suite in ("gate", "all"):
        compare("vec256.t8", "physics_arena_3d", 256, 8, 60, args.rounds, binary, metrics, pin_cpu)
        loads.append(cpu_load_pct())
        compare("vec1.t1", "physics_arena_3d", 1, 1, 4_000, args.rounds, binary, metrics, pin_cpu)
    loads.append(cpu_load_pct())
    if args.suite in ("grid", "all"):
        grid(binary, max(3, args.rounds // 3), metrics, pin_cpu)
        loads.append(cpu_load_pct())
    known = [load for load in loads if load is not None]
    report = {
        "schema": "ai-engine-ffi-bench/v1",
        "contended": bool(known) and max(known) > CONTENTION_THRESHOLD_PCT,
        "load": {"samples_pct": loads, "max_cpu_pct": max(known) if known else None, "threshold_pct": CONTENTION_THRESHOLD_PCT},
        "rounds": args.rounds,
        "suite": args.suite,
        "pinned_cpu": pin_cpu,
        "metrics": metrics,
    }
    for name, metric in sorted(metrics.items()):
        spread = "n/a" if metric["spread"] is None else f"{metric['spread']:.1%}"
        print(f"{name:58s} median {metric['median']:14.3f} {metric['unit']:12s} spread {spread}")
    print(f"host load samples (%): {[None if v is None else round(v, 1) for v in loads]}; contended={report['contended']}")
    if args.json:
        path = pathlib.Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2))
        print(f"wrote {path}")
    if args.suite in ("gate", "all"):
        return evaluate_gates(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
