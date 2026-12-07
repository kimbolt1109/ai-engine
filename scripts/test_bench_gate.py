"""CLI regression tests for bench_gate.py; run with Python 3.8+ and the stdlib."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


GATE = Path(__file__).resolve().with_name("bench_gate.py")
HASH = "micro.hash.arena_us"
LIDAR = "micro.lidar16.arena_us"
SCRIPTED = "st.arena.scripted.ticks_per_sec"
TICKS = "st.arena.zero.ticks_per_sec"
MISSING = object()


class BenchGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")

    @staticmethod
    def metric(median, spread=0.01, better="lower"):
        value = {"median": median, "spread": spread}
        if better is not MISSING:
            value["better"] = better
        return value

    def report(self, name, metrics=None, contended=False):
        if metrics is None:
            metrics = {HASH: self.metric(7.0)}
        value = {"contended": contended, "metrics": metrics}
        (self.directory / name).write_text(json.dumps(value), encoding="utf-8")

    def check_gate(self, arguments, expected_code, expected_status):
        result = subprocess.run(
            [sys.executable, str(GATE)] + arguments,
            cwd=str(self.directory),
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, expected_code, output)
        self.assertIn(expected_status, output)
        if expected_status == "error:":
            self.assertIn("error:", result.stderr)
            self.assertNotIn("PASS", output)
            self.assertNotIn("FAIL", output)
            self.assertNotIn("INCONCLUSIVE", output)
        elif expected_status == "INCONCLUSIVE":
            self.assertIn("INCONCLUSIVE:", result.stdout)
            self.assertNotIn("PASS", output)
            self.assertNotIn("FAIL", output)
            self.assertEqual(result.stderr, "")
        else:
            self.assertEqual(result.stdout.splitlines()[-1], expected_status)
            self.assertEqual(result.stderr, "")
        return output

    def test_lower_is_better_regression_and_speedup(self):
        self.report("pre.json")
        for median, code, status in ((14.0, 1, "FAIL"), (3.5, 0, "PASS")):
            with self.subTest(median=median):
                self.report("post.json", {HASH: self.metric(median)})
                output = self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", HASH + "<=1.05x"],
                    code,
                    status,
                )
                self.assertIn(HASH + ": median_run=", output)
                self.assertIn("(post.json) median_baseline=7 (pre.json) ratio=", output)
                self.assertIn("<= 1.05x", output)

    def test_lower_direction_mismatch_is_input_error(self):
        self.report("pre.json")
        self.report("post.json")
        output = self.check_gate(
            ["post.json", "--baseline", "pre.json", "--require", HASH + ">=0.95x"],
            1,
            "error:",
        )
        for text in (HASH, "better", "lower", "<="):
            self.assertIn(text, output)

    def test_roadmap_p1_m2(self):
        self.report("pre.json", {SCRIPTED: self.metric(100, better="higher")})
        for median, code, status in ((95, 0, "PASS"), (85, 1, "FAIL")):
            with self.subTest(median=median):
                self.report("post.json", {SCRIPTED: self.metric(median, better="higher")})
                self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", SCRIPTED + ">=0.90x"],
                    code,
                    status,
                )

    def test_roadmap_p1_m4(self):
        self.report("pre.json", {SCRIPTED: self.metric(100, better="higher")})
        for median, code, status in ((96, 0, "PASS"), (94, 1, "FAIL")):
            with self.subTest(median=median):
                self.report("post.json", {SCRIPTED: self.metric(median, better="higher")})
                self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", SCRIPTED + ">=0.95x"],
                    code,
                    status,
                )

    def test_roadmap_p2_m1(self):
        baseline = {
            HASH: self.metric(7.0),
            LIDAR: self.metric(3.9),
            TICKS: self.metric(54000, better="higher"),
        }
        self.report("p1.json", baseline)
        improved = {
            HASH: self.metric(2.3),
            LIDAR: self.metric(2.0),
            TICKS: self.metric(75000, better="higher"),
        }
        for metrics, code, status in ((baseline, 1, "FAIL"), (improved, 0, "PASS")):
            with self.subTest(status=status):
                self.report("p2m1.json", metrics)
                output = self.check_gate(
                    [
                        "p2m1.json", "--baseline", "p1.json",
                        "--require", HASH + "<=0.35x",
                        "--require", LIDAR + "<=0.55x",
                        "--require", TICKS + ">=1.35x",
                    ],
                    code,
                    status,
                )
                for name in (HASH, LIDAR, TICKS):
                    self.assertIn(name + ": median_run=", output)

    def test_contended_run_or_baseline(self):
        for path in ("post.json", "pre.json"):
            with self.subTest(contended=path):
                for name in ("post.json", "pre.json"):
                    self.report(name, contended=name == path)
                output = self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", HASH + "<=1x"],
                    2,
                    "INCONCLUSIVE",
                )
                self.assertIn("contended " + path, output)

    def test_spread_in_run_and_baseline(self):
        for path in ("post.json", "pre.json"):
            for spread in (0.2, None):
                with self.subTest(path=path, spread=spread):
                    for name in ("post.json", "pre.json"):
                        self.report(name, {HASH: self.metric(7, spread if name == path else 0.01)})
                    output = self.check_gate(
                        ["post.json", "--baseline", "pre.json", "--require", HASH + "<=0.35x"],
                        2,
                        "INCONCLUSIVE",
                    )
                    self.assertIn("INCONCLUSIVE: spread", output)
                    self.assertIn(path + ":" + HASH, output)

    def test_max_spread_override_and_inclusive_boundary(self):
        for spread, extra in ((0.15, []), (0.2, ["--max-spread", "0.2"])):
            with self.subTest(spread=spread):
                self.report("post.json", {HASH: self.metric(7, spread)})
                self.report("pre.json", {HASH: self.metric(7, spread)})
                self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", HASH + "<=1x"] + extra,
                    0,
                    "PASS",
                )

    def test_usage_errors(self):
        self.report("post.json")
        self.report("pre.json")
        cases = [
            (["post.json", "--require", HASH + "<=1x"], "--baseline"),
            (["post.json", "--baseline", "pre.json", "--require", HASH + "<=8"], "--baseline"),
            (["post.json", "--min-ratio", "0.95", "--require", HASH + "<=8"], "unrecognized arguments"),
            (["post.json", "--run", "post.json", "--require", HASH + "<=8"], "--run"),
            (["post.json", "--compare", "pre.json", "post.json", "--metric", HASH, "--max-delta", "0.1"], "--compare"),
            (["post.json", "--baseline", "pre.json", "--require", HASH + "<=0x"], "threshold"),
            (["post.json", "--baseline", "pre.json", "--require", HASH + "<=-0.1x"], "threshold"),
            (["post.json", "--baseline", "pre.json", "--require", HASH + "<=1e999x"], "finite"),
            (["post.json", "--baseline", "pre.json", "--require", HASH + ">=x"], "malformed"),
            (["post.json", "--baseline", "pre.json", "--require", HASH + "<=1X"], "malformed"),
            (["post.json", "--metric", HASH, "--require", HASH + "<=8"], "--metric"),
            (["--compare", "pre.json", "post.json", "--metric", HASH, "--max-delta", "0.1", "--baseline", "pre.json"], "--baseline"),
            (["post.json", "--baseline", "pre.json", "--ratio", HASH + "/" + HASH + "<=1"], "--baseline"),
        ]
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                output = self.check_gate(arguments, 1, "error:")
                self.assertIn(message, output)

    def test_compare_pass_and_fail(self):
        self.report("pre.json")
        for median, code, status in ((7.2, 0, "PASS"), (8.0, 1, "FAIL")):
            with self.subTest(median=median):
                self.report("post.json", {HASH: self.metric(median)})
                output = self.check_gate(
                    ["--compare", "pre.json", "post.json", "--metric", HASH, "--max-delta", "0.05"],
                    code,
                    status,
                )
                self.assertIn("median_A=7 (pre.json) median_B=", output)
                self.assertIn("|delta| <= 0.05", output)

    def test_absolute_requirements_pass_and_fail(self):
        self.report("post.json")
        for expression, code, status in (
            (HASH + "<=8", 0, "PASS"),
            (HASH + "<=6", 1, "FAIL"),
            (HASH + ">=6", 0, "PASS"),
            (HASH + ">=8", 1, "FAIL"),
        ):
            with self.subTest(expression=expression):
                self.check_gate(["--run", "post.json", "--require", expression], code, status)

    def test_intra_run_ratio_pass_and_fail(self):
        self.report("post.json", {"fast": self.metric(100), "slow": self.metric(50)})
        for expression, code, status in (
            ("fast/slow>=1.9", 0, "PASS"),
            ("fast/slow>=2.1", 1, "FAIL"),
            ("fast/slow<=2.1", 0, "PASS"),
            ("fast/slow<=1.9", 1, "FAIL"),
        ):
            with self.subTest(expression=expression):
                self.check_gate(["--run", "post.json", "--ratio", expression], code, status)

    def test_absolute_with_baseline_uses_run_only(self):
        self.report("pre.json", {SCRIPTED: self.metric(100, better="higher")})
        self.report("post.json", {SCRIPTED: self.metric(95, better="higher"), HASH: self.metric(7)})
        for expression, code, status in ((HASH + "<=8", 0, "PASS"), (HASH + ">=8", 1, "FAIL")):
            with self.subTest(expression=expression):
                self.check_gate(
                    [
                        "post.json", "--baseline", "pre.json",
                        "--require", SCRIPTED + ">=0.90x", "--require", expression,
                    ],
                    code,
                    status,
                )

    def test_run_flag_accepts_baseline_requirements(self):
        self.report("pre.json")
        self.report("post.json")
        self.check_gate(
            ["--run", "post.json", "--baseline", "pre.json", "--require", HASH + "<=1x"],
            0,
            "PASS",
        )

    def test_whitespace_and_numeric_forms(self):
        self.report("pre.json")
        self.report("post.json", {HASH: self.metric(3.5)})
        for threshold in (".5", "+5e-1", "0.5"):
            with self.subTest(threshold=threshold):
                self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", "  " + HASH + "  <=  " + threshold + " \t x  "],
                    0,
                    "PASS",
                )

    def test_invalid_better_is_error_in_either_report(self):
        for path in ("post.json", "pre.json"):
            for better in (None, "unknown", "LOWER", 1, True, ["lower"], {"value": "lower"}):
                with self.subTest(path=path, better=better):
                    for name in ("post.json", "pre.json"):
                        self.report(name, {HASH: self.metric(7, better=better if name == path else "lower")})
                    output = self.check_gate(
                        ["post.json", "--baseline", "pre.json", "--require", HASH + "<=1x"],
                        1,
                        "error:",
                    )
                    self.assertIn(HASH, output)
                    self.assertIn("better", output)

    def test_disagreeing_directions_are_error(self):
        for run_better, baseline_better, operator, expected in (
            ("higher", "lower", ">=", "<="),
            ("lower", "higher", "<=", ">="),
        ):
            with self.subTest(run=run_better, baseline=baseline_better):
                self.report("post.json", {HASH: self.metric(7, better=run_better)})
                self.report("pre.json", {HASH: self.metric(7, better=baseline_better)})
                output = self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", HASH + operator + "1x"],
                    1,
                    "error:",
                )
                for text in (HASH, "better", baseline_better, expected):
                    self.assertIn(text, output)

    def test_missing_better_leaves_direction_to_operator(self):
        self.report("pre.json", {HASH: self.metric(7, better=MISSING)})
        self.report("post.json", {HASH: self.metric(7, better=MISSING)})
        for operator in (">=", "<="):
            with self.subTest(operator=operator):
                self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", HASH + operator + "1x"],
                    0,
                    "PASS",
                )

    def test_better_in_only_one_report_still_sets_direction(self):
        for path in ("post.json", "pre.json"):
            for better, correct, wrong in (("higher", ">=", "<="), ("lower", "<=", ">=")):
                with self.subTest(path=path, better=better):
                    for name in ("post.json", "pre.json"):
                        self.report(name, {HASH: self.metric(7, better=better if name == path else MISSING)})
                    self.check_gate(
                        ["post.json", "--baseline", "pre.json", "--require", HASH + correct + "1x"],
                        0,
                        "PASS",
                    )
                    output = self.check_gate(
                        ["post.json", "--baseline", "pre.json", "--require", HASH + wrong + "1x"],
                        1,
                        "error:",
                    )
                    for text in (HASH, better, correct):
                        self.assertIn(text, output)

    def test_absolute_and_ratio_ignore_better_metadata(self):
        self.report("post.json", {"fast": self.metric(100, better="invalid"), "slow": self.metric(50, better=None)})
        self.check_gate(["post.json", "--require", "fast>=90", "--ratio", "fast/slow>=1.9"], 0, "PASS")

    def test_input_errors_precede_contention_and_spread(self):
        self.report("pre.json", {HASH: self.metric(7, spread=0.2)})
        for metrics, expression, message in (
            ({HASH: self.metric(7, spread=None)}, HASH + ">=0.95x", "lower"),
            ({HASH: self.metric("invalid", spread=None)}, HASH + "<=1x", "median"),
            ({}, HASH + "<=1x", "unknown metric"),
            ({HASH: self.metric(7, spread=None)}, HASH + "<=0x", "threshold"),
        ):
            with self.subTest(message=message):
                self.report("post.json", metrics, contended=True)
                output = self.check_gate(
                    ["post.json", "--baseline", "pre.json", "--require", expression],
                    1,
                    "error:",
                )
                self.assertIn(message, output)

    def test_contention_precedes_spread_and_failed_comparisons(self):
        self.report("pre.json")
        self.report("post.json", {HASH: self.metric(14, spread=None)}, contended=True)
        output = self.check_gate(
            ["post.json", "--baseline", "pre.json", "--require", HASH + "<=1x"],
            2,
            "INCONCLUSIVE",
        )
        self.assertIn("INCONCLUSIVE: contended post.json", output)
        self.assertNotIn("INCONCLUSIVE: spread", output)

    def test_baseline_zero_denominator_is_input_error(self):
        self.report("pre.json", {HASH: self.metric(0)}, contended=True)
        self.report("post.json")
        output = self.check_gate(
            ["post.json", "--baseline", "pre.json", "--require", HASH + "<=1x"],
            1,
            "error:",
        )
        self.assertIn("denominator is zero", output)


if __name__ == "__main__":
    unittest.main()
