"""Gate engine-bench/v2 reports using Python 3.8+ and only the standard library.

Examples:
  python scripts/bench_gate.py --compare a.json b.json --metric st.arena.zero.ticks_per_sec --max-delta 0.07
  python scripts/bench_gate.py --run run.json --require 'st.arena.zero.ticks_per_sec>=46000'
  python scripts/bench_gate.py --run run.json --ratio 'fast/slow>=1.1'
  python scripts/bench_gate.py post.json --baseline pre.json --require 'st.arena.scripted.ticks_per_sec>=0.90x'
  python scripts/bench_gate.py p2m1.json --baseline p1.json --require 'micro.hash.arena_us<=0.35x' --require 'micro.lidar16.arena_us<=0.55x' --require 'st.arena.zero.ticks_per_sec>=1.35x'

RUN.json is a positional alias for --run RUN.json. Absolute --require thresholds
check the run median; thresholds ending in x check the run/baseline median ratio.
For x requirements, the operator must agree with any metric's better field:
higher requires >= and lower requires <=.

Exit codes: 0 = all comparisons pass; 1 = failed comparison, usage error or
invalid input; 2 = inconclusive because any report is contended or a referenced
metric has null spread or spread above --max-spread (default 0.15).
Input validation takes precedence over contention, which precedes spread checks.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple


class GateError(Exception):
    pass


class GateParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise GateError(message)


class Metric(NamedTuple):
    path: str
    name: str
    median: float
    spread: Optional[float]


class Comparison(NamedTuple):
    description: str
    passed: bool


class Requirement(NamedTuple):
    name: str
    operator: str
    threshold: float
    relative: bool


NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
METRIC = r"[A-Za-z0-9_.:-]+"
REQUIRE = re.compile(r"\s*(" + METRIC + r")\s*(>=|<=)\s*(" + NUMBER + r")\s*(x)?\s*")
RATIO = re.compile(
    r"\s*(" + METRIC + r")\s*/\s*(" + METRIC + r")\s*(>=|<=)\s*(" + NUMBER + r")\s*"
)


def finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateError(label + " must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise GateError(label + " must be a finite number") from error
    if not math.isfinite(result):
        raise GateError(label + " must be a finite number")
    return result


def argument_number(value: str, label: str) -> float:
    try:
        return finite_number(float(value), label)
    except ValueError as error:
        raise GateError(label + " must be a finite number") from error


def read_report(path: str) -> Dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError("non-JSON numeric constant " + value)

    try:
        with Path(path).open(encoding="utf-8") as stream:
            report = json.load(stream, parse_constant=reject_constant)
    except (OSError, UnicodeError, ValueError) as error:
        raise GateError("cannot read " + path + ": " + str(error)) from error
    if not isinstance(report, dict):
        raise GateError(path + ": report must be an object")
    if type(report.get("contended")) is not bool:
        raise GateError(path + ": contended must be a boolean")
    if not isinstance(report.get("metrics"), dict):
        raise GateError(path + ": metrics must be an object")
    return report


def divide(numerator: float, denominator: float, label: str) -> float:
    if denominator == 0:
        raise GateError(label + ": denominator is zero")
    return finite_number(numerator / denominator, label)


def meets(value: float, operator: str, threshold: float) -> bool:
    return value >= threshold if operator == ">=" else value <= threshold


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = GateParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_report", nargs="?", metavar="RUN.json")
    parser.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    parser.add_argument("--run", metavar="R.json")
    parser.add_argument("--metric", action="append", default=[], metavar="M")
    parser.add_argument("--max-delta", metavar="D")
    parser.add_argument("--require", action="append", default=[], metavar="M>=V[x]")
    parser.add_argument("--ratio", action="append", default=[], metavar="M1/M2>=V")
    parser.add_argument("--baseline", metavar="BASE.json")
    parser.add_argument("--max-spread", default="0.15", metavar="S")
    args = parser.parse_args(argv)
    if args.run_report is not None:
        if args.run is not None:
            parser.error("positional RUN.json cannot be combined with --run")
        if args.compare is not None:
            parser.error("positional RUN.json cannot be combined with --compare")
        args.run = args.run_report
    if (args.compare is not None) == (args.run is not None):
        parser.error("choose exactly one of --compare or a positional/--run report")
    args.max_spread = argument_number(args.max_spread, "--max-spread")
    if args.max_spread < 0:
        parser.error("--max-spread must be non-negative")
    if args.compare:
        if args.require or args.ratio or args.baseline is not None:
            parser.error("--compare cannot be combined with --require, --ratio or --baseline")
        if not args.metric or args.max_delta is None:
            parser.error("--compare requires --metric and --max-delta")
        args.max_delta = argument_number(args.max_delta, "--max-delta")
        if args.max_delta < 0:
            parser.error("--max-delta must be non-negative")
    else:
        if args.max_delta is not None:
            parser.error("--max-delta requires --compare")
        if args.metric:
            parser.error("--metric requires --compare")
        requirements = []
        for expression in args.require:
            match = REQUIRE.fullmatch(expression)
            if match is None:
                parser.error("malformed --require expression: " + expression)
            name, operator, raw_threshold, suffix = match.groups()
            threshold = argument_number(raw_threshold, "--require threshold")
            relative = suffix is not None
            if relative and threshold <= 0:
                parser.error("--require x threshold must be greater than zero")
            requirements.append(Requirement(name, operator, threshold, relative))
        args.require = requirements
        has_relative = any(requirement.relative for requirement in requirements)
        if has_relative and args.baseline is None:
            parser.error("--require with an x threshold requires --baseline")
        if args.baseline is not None and not has_relative:
            parser.error("--baseline requires at least one --require with an x threshold")
        if not (args.require or args.ratio):
            parser.error("--run requires --require or --ratio")
    return args


def evaluate(args: argparse.Namespace) -> int:
    paths = list(args.compare) if args.compare else [args.run]
    if args.baseline is not None:
        paths.append(args.baseline)
    reports = {path: read_report(path) for path in paths}
    references: Dict[Tuple[str, str], Metric] = {}
    comparisons: List[Comparison] = []

    def metric(path: str, name: str) -> Metric:
        key = (path, name)
        if key in references:
            return references[key]
        raw = reports[path]["metrics"].get(name)
        if raw is None:
            raise GateError(path + ": unknown metric " + name)
        if not isinstance(raw, dict):
            raise GateError(path + ": metric " + name + " must be an object")
        value = finite_number(raw.get("median"), path + ": " + name + ".median")
        if "spread" not in raw:
            raise GateError(path + ": " + name + ".spread is missing")
        spread = raw["spread"]
        if spread is not None:
            spread = finite_number(spread, path + ": " + name + ".spread")
            if spread < 0:
                raise GateError(path + ": " + name + ".spread must be non-negative or null")
        result = Metric(path, name, value, spread)
        references[key] = result
        return result

    def check_direction(path: str, name: str, operator: str) -> None:
        raw = reports[path]["metrics"][name]
        if "better" not in raw:
            return
        better = raw["better"]
        label = path + ": metric " + name + " has better=" + repr(better)
        if not isinstance(better, str) or better not in ("higher", "lower"):
            raise GateError(label + "; expected 'higher' (operator >=) or 'lower' (operator <=)")
        expected = ">=" if better == "higher" else "<="
        if operator != expected:
            raise GateError(label + "; expected operator " + expected + ", got " + operator)

    if args.compare:
        path_a, path_b = args.compare
        for name in args.metric:
            a, b = metric(path_a, name), metric(path_b, name)
            delta = finite_number(divide(b.median, a.median, name + " B/A") - 1, name + " delta")
            comparisons.append(Comparison(
                "{}: median_A={:.12g} ({}) median_B={:.12g} ({}) delta={:+.12g}; |delta| <= {:.12g}".format(
                    name, a.median, path_a, b.median, path_b, delta, args.max_delta
                ), abs(delta) <= args.max_delta
            ))
    else:
        for name, operator, threshold, relative in args.require:
            value = metric(args.run, name)
            if relative:
                baseline = metric(args.baseline, name)
                check_direction(args.run, name, operator)
                check_direction(args.baseline, name, operator)
                ratio = divide(value.median, baseline.median, name + " run/baseline")
                comparisons.append(Comparison(
                    "{}: median_run={:.12g} ({}) median_baseline={:.12g} ({}) ratio={:.12g} {} {:.12g}x".format(
                        name, value.median, args.run, baseline.median, args.baseline, ratio, operator, threshold
                    ), meets(ratio, operator, threshold)
                ))
            else:
                comparisons.append(Comparison(
                    "{}: median={:.12g} ({}) {} {:.12g}".format(
                        name, value.median, args.run, operator, threshold
                    ), meets(value.median, operator, threshold)
                ))
        for expression in args.ratio:
            match = RATIO.fullmatch(expression)
            if match is None:
                raise GateError("malformed --ratio expression: " + expression)
            numerator, denominator, operator, raw_threshold = match.groups()
            threshold = argument_number(raw_threshold, "--ratio threshold")
            a, b = metric(args.run, numerator), metric(args.run, denominator)
            ratio = divide(a.median, b.median, numerator + "/" + denominator)
            comparisons.append(Comparison(
                "{}/{}: medians={:.12g}/{:.12g} ({}) ratio={:.12g} {} {:.12g}".format(
                    numerator, denominator, a.median, b.median, args.run, ratio, operator, threshold
                ), meets(ratio, operator, threshold)
            ))
    for comparison in comparisons:
        print(comparison.description)
    contended = [path for path, report in reports.items() if report["contended"]]
    if contended:
        print("INCONCLUSIVE: contended " + ", ".join(contended))
        return 2
    noisy = [
        "{}:{} spread={} (max={:.12g})".format(value.path, value.name, value.spread, args.max_spread)
        for value in references.values()
        if value.spread is None or value.spread > args.max_spread
    ]
    if noisy:
        print("INCONCLUSIVE: spread " + "; ".join(noisy))
        return 2
    passed = all(comparison.passed for comparison in comparisons)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        return evaluate(parse_args(argv))
    except GateError as error:
        print("error: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
