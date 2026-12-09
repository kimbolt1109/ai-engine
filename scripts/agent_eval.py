"""Scripted-agent scorecard for engine-server (P3-M3), stdlib only.

Run: python -I scripts/agent_eval.py target/release/engine-server.exe --seeds 20

Drives three scripted agents through MCP `tools/call` over buffered stdio
pipes (the subprocess stdin/stdout are buffered writers/readers, flushed per
request so neither side deadlocks):

- `naive`: one 900-tick `env_step` of the zero action.
- `describe_until`: repeatedly `world_describe` in the agent frame, steering
  holonomically (forward/strafe in that frame) toward the goal, in 25-tick
  `env_step` calls with a `distance` until condition on the goal.
- `search`: repeatedly `search_rollout` eight constant-action candidate
  branches for 20 ticks, then applies the branch with the highest
  `reward_sum` to the live env for those 20 ticks.

Every episode is recorded with `trace/start` right after `env_create` and
exported with `trace/export` before the env is closed (those harness calls
and `env_close` are not counted in the agents' call/byte totals; `env_create`
is). Hashes are recorded after create and after every `env_step`.

The gates (the only pass/fail criteria) are replay parity and leaked envs:
every exported trace is verified with `trace/verify` in a *fresh* server
process and must replay to the recorded hash sequence, and `env_count` after
the run must equal the baseline in both processes. Exit 0 iff both hold.

Tool calls, bytes, wall time and solve rates are report-only: they are
written to AGENT_SCORECARD.md as same-run numbers (ratios against the naive
agent in this run), never as gates.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

AGENTS = ("naive", "describe_until", "search")
SEARCH_CANDIDATES = (
    [1.0, 0.0, 0.0],
    [1.0, 0.7, 0.0],
    [1.0, -0.7, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [1.0, 0.0, 0.7],
    [1.0, 0.0, -0.7],
    [0.5, 0.5, 0.0],
)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class Server:
    """One engine-server subprocess speaking tools/call over buffered pipes."""

    def __init__(self, binary: str) -> None:
        self.proc = subprocess.Popen(
            [os.path.abspath(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=8192,
        )
        self.next_id = 1
        self.calls = 0
        self.byte_count = 0
        self.counting = False

    def call_tool(self, name: str, arguments: dict, counted: bool = False) -> dict:
        request = {
            "jsonrpc": "2.0",
            "id": self.next_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        self.next_id += 1
        line = json.dumps(request, separators=(",", ":")).encode("utf-8") + b"\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline()
        if not reply:
            raise RuntimeError(f"server closed stdout during {name}")
        if counted:
            self.calls += 1
            self.byte_count += len(line) + len(reply)
        response = json.loads(reply)
        result = response.get("result") or {}
        if result.get("isError"):
            text = result["content"][0]["text"] if result.get("content") else "?"
            raise RuntimeError(f"{name} failed: {text[:300]}")
        structured = result.get("structuredContent")
        if not isinstance(structured, dict):
            raise RuntimeError(f"{name} returned no structuredContent: {response}")
        return structured

    def env_count(self) -> int:
        return int(self.call_tool("env_metrics", {})["env_count"])

    def begin_episode(self) -> None:
        self.calls = 0
        self.byte_count = 0
        self.counting = True

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


# ---- agents: each returns (solved, final_tick) and appends step hashes ----


def run_naive(server: Server, env_id: int, hashes: list[str]) -> tuple[bool, int]:
    out = server.call_tool(
        "env_step", {"env_id": env_id, "action": [0.0, 0.0, 0.0], "ticks": 900}, counted=True
    )
    hashes.append(out["world_hash"])
    return bool(out["terminated"]), int(out["tick"])


def run_describe_until(server: Server, env_id: int, hashes: list[str]) -> tuple[bool, int]:
    tick = 0
    for _ in range(60):
        described = server.call_tool(
            "world_describe",
            {"env_id": env_id, "format": "json", "frame": "agent", "k": 4},
            counted=True,
        )
        description = described["description"]
        goal = description.get("goal") or {}
        agent = description.get("agent") or {}
        rel = goal.get("rel") or goal.get("pos") or [0.0, 0.0, 0.0]
        distance = float(goal.get("dist") or 0.0)
        if distance <= 0.0 or "id" not in goal or "id" not in agent:
            break
        forward = clamp(float(rel[2]) / distance, -1.0, 1.0)
        strafe = clamp(float(rel[0]) / distance, -1.0, 1.0)
        radius = goal.get("radius")
        threshold = (float(radius) if isinstance(radius, (int, float)) else 0.8) + 0.35
        out = server.call_tool(
            "env_step",
            {
                "env_id": env_id,
                "action": [forward, strafe, 0.0],
                "ticks": 25,
                "until": {
                    "any_of": [
                        {"distance": {"a": agent["id"], "b": goal["id"], "lte": threshold}}
                    ]
                },
            },
            counted=True,
        )
        hashes.append(out["world_hash"])
        tick = int(out["tick"])
        if out["terminated"]:
            return True, tick
        if out["truncated"]:
            return False, tick
    return False, tick


def run_search(server: Server, env_id: int, hashes: list[str]) -> tuple[bool, int]:
    tick = 0
    for _ in range(45):
        branches = [
            {"schedule": [{"action": list(candidate), "ticks": 20}]}
            for candidate in SEARCH_CANDIDATES
        ]
        rollout = server.call_tool(
            "search_rollout",
            {
                "env_id": env_id,
                "branches": branches,
                "return": ["reward_sum", "steps", "terminated", "truncated"],
            },
            counted=True,
        )
        results = rollout["results"]
        best = max(range(len(results)), key=lambda i: float(results[i]["reward_sum"]))
        out = server.call_tool(
            "env_step",
            {"env_id": env_id, "action": list(SEARCH_CANDIDATES[best]), "ticks": 20},
            counted=True,
        )
        hashes.append(out["world_hash"])
        tick = int(out["tick"])
        if out["terminated"]:
            return True, tick
        if out["truncated"]:
            return False, tick
    return False, tick


AGENT_FUNCS = {
    "naive": run_naive,
    "describe_until": run_describe_until,
    "search": run_search,
}


def run_episode(server: Server, agent: str, seed: int) -> dict:
    server.begin_episode()
    created = server.call_tool(
        "env_create", {"env_type": "physics_arena_3d", "seed": seed}, counted=True
    )
    env_id = int(created["env_id"])
    hashes = [created["world_hash"]]
    server.call_tool(
        "trace_start", {"env_id": env_id, "checkpoint_every": 100}, counted=False
    )
    started = time.monotonic()
    solved, tick = AGENT_FUNCS[agent](server, env_id, hashes)
    seconds = time.monotonic() - started
    exported = server.call_tool("trace_export", {"env_id": env_id}, counted=False)
    episode = {
        "agent": agent,
        "seed": seed,
        "solved": solved,
        "tick": tick,
        "hashes": hashes,
        "trace": exported["trace"],
        "calls": server.calls,
        "bytes": server.byte_count,
        "seconds": seconds,
    }
    server.call_tool("env_close", {"env_id": env_id}, counted=False)
    return episode


def ratio(numerator: float, denominator: float) -> str:
    if denominator <= 0:
        return "n/a"
    return f"{numerator / denominator:.2f}x"


def per_solved(episodes: list[dict], key: str) -> float | None:
    solved = [ep for ep in episodes if ep["solved"]]
    if not solved:
        return None
    return sum(ep[key] for ep in solved) / len(solved)


def write_scorecard(path: str, episodes: list[dict], gates: dict, seeds: int) -> None:
    lines = [
        "# Agent scorecard (P3-M3)",
        "",
        "Generated by `scripts/agent_eval.py` (stdlib only) driving scripted agents",
        "through MCP `tools/call` against a release `engine-server`. Gates are",
        "replay parity and zero leaked envs; calls, bytes, wall time and solve",
        "rates are report-only same-run numbers. `env_create` is counted in the",
        "agent totals; the harness `trace_start`/`trace_export`/`env_close` calls",
        "are not. Bytes count request + response line bytes.",
        "",
        f"- Seeds: {seeds} episodes per agent (seeds 1..={seeds}), agents: {', '.join(AGENTS)}",
        f"- Replay gate: {gates['replayed']}/{gates['total']} traces verify in a fresh "
        f"server process to the recorded hash sequence ({gates['replay_rate']:.0%})",
        f"- Leaked envs: first process {gates['leaked_first']}, fresh process {gates['leaked_fresh']} "
        "(env_count above baseline after the run)",
        "",
        "| Agent | Episodes | Solved | Solve rate | Calls/ep | Bytes/ep | Calls/solved | "
        "Bytes/solved | Mean wall s/ep |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    naive = [ep for ep in episodes if ep["agent"] == "naive"]
    naive_calls = per_solved(naive, "calls")
    naive_bytes = per_solved(naive, "bytes")
    # Ratio reference: naive when it solved anything, else the first solving
    # agent (a ratio against a zero denominator would be meaningless).
    reference = "naive"
    ref_calls, ref_bytes = naive_calls, naive_bytes
    if ref_calls is None or ref_bytes is None:
        for candidate in AGENTS:
            group = [ep for ep in episodes if ep["agent"] == candidate]
            ref_calls = per_solved(group, "calls")
            ref_bytes = per_solved(group, "bytes")
            if ref_calls is not None and ref_bytes is not None:
                reference = candidate
                break
    for agent in AGENTS:
        group = [ep for ep in episodes if ep["agent"] == agent]
        solved = sum(1 for ep in group if ep["solved"])
        calls_ep = statistics.mean(ep["calls"] for ep in group)
        bytes_ep = statistics.mean(ep["bytes"] for ep in group)
        seconds_ep = statistics.mean(ep["seconds"] for ep in group)
        calls_solved = per_solved(group, "calls")
        bytes_solved = per_solved(group, "bytes")
        lines.append(
            f"| {agent} | {len(group)} | {solved} | {solved / len(group):.0%} "
            f"| {calls_ep:.1f} | {bytes_ep:.0f} "
            f"| {f'{calls_solved:.1f}' if calls_solved is not None else 'n/a'} "
            f"| {f'{bytes_solved:.0f}' if bytes_solved is not None else 'n/a'} "
            f"| {seconds_ep:.3f} |"
        )
    lines += [
        "",
        f"Same-run ratios against the {reference} agent (calls and bytes per",
        "solved episode; `n/a` when either side solved nothing):",
        "",
    ]
    for agent in AGENTS:
        group = [ep for ep in episodes if ep["agent"] == agent]
        calls_solved = per_solved(group, "calls")
        bytes_solved = per_solved(group, "bytes")
        if calls_solved is None or ref_calls is None or bytes_solved is None or ref_bytes is None:
            lines.append(f"- {agent}: n/a")
        else:
            lines.append(
                f"- {agent}: calls/solved {ratio(calls_solved, ref_calls)}, "
                f"bytes/solved {ratio(bytes_solved, ref_bytes)} vs {reference}"
            )
    lines.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("server", nargs="?", default="target/release/engine-server.exe")
    parser.add_argument("--seeds", type=int, default=20, help="episodes per agent (default 20)")
    parser.add_argument("--out", default="AGENT_SCORECARD.md")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")

    episodes: list[dict] = []
    first = Server(args.server)
    try:
        baseline_first = first.env_count()
        for seed in range(1, args.seeds + 1):
            for agent in AGENTS:
                episode = run_episode(first, agent, seed)
                episodes.append(episode)
                print(
                    f"{agent} seed={seed} solved={episode['solved']} tick={episode['tick']} "
                    f"calls={episode['calls']} bytes={episode['bytes']} "
                    f"seconds={episode['seconds']:.3f}",
                    flush=True,
                )
        leaked_first = first.env_count() - baseline_first
    finally:
        first.close()

    fresh = Server(args.server)
    replayed = 0
    try:
        baseline_fresh = fresh.env_count()
        for episode in episodes:
            verified = fresh.call_tool("trace_verify", {"trace": episode["trace"]})
            if verified.get("ok") is True and verified.get("hashes") == episode["hashes"]:
                replayed += 1
            else:
                print(
                    f"REPLAY MISMATCH {episode['agent']} seed={episode['seed']}: {verified}",
                    flush=True,
                )
        leaked_fresh = fresh.env_count() - baseline_fresh
    finally:
        fresh.close()

    gates = {
        "replayed": replayed,
        "total": len(episodes),
        "replay_rate": replayed / len(episodes) if episodes else 0.0,
        "leaked_first": leaked_first,
        "leaked_fresh": leaked_fresh,
    }
    write_scorecard(args.out, episodes, gates, args.seeds)
    passed = replayed == len(episodes) and leaked_first == 0 and leaked_fresh == 0
    print(
        f"replay {replayed}/{len(episodes)} leaked_first={leaked_first} "
        f"leaked_fresh={leaked_fresh} scorecard={args.out} "
        f"result={'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
