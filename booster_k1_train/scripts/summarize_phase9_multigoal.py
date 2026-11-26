#!/usr/bin/env python3
"""Aggregate fixed-target evaluations and test whether one policy uses its goal."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


TARGETS = (0.0, 0.025, 0.05)


def _load(path: Path, expected_target: float) -> dict:
    with path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    target = float(report["target_distance_m"])
    if not math.isclose(target, expected_target, abs_tol=1.0e-6):
        raise ValueError(f"{path}: expected target {expected_target}, got {target}")
    return report


def _metric(report: dict, name: str) -> float:
    return float(report["metrics"][name])


def _linear_stats(targets: tuple[float, ...], actual: tuple[float, ...]) -> tuple[float, float]:
    mean_x = sum(targets) / len(targets)
    mean_y = sum(actual) / len(actual)
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(targets, actual))
    variance_x = sum((x - mean_x) ** 2 for x in targets)
    variance_y = sum((y - mean_y) ** 2 for y in actual)
    slope = covariance / variance_x
    correlation = covariance / math.sqrt(variance_x * variance_y) if variance_y > 0.0 else 0.0
    return slope, correlation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_000", type=Path, required=True)
    parser.add_argument("--eval_025", type=Path, required=True)
    parser.add_argument("--eval_050", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_distance_error", type=float, default=0.015)
    parser.add_argument("--min_actual_span", type=float, default=0.025)
    parser.add_argument("--min_response_slope", type=float, default=0.5)
    args = parser.parse_args()

    paths = (args.eval_000, args.eval_025, args.eval_050)
    reports = tuple(_load(path, target) for path, target in zip(paths, TARGETS))
    actual = tuple(float(report["goal_distance"]["actual_distance_mean"]) for report in reports)
    slope, correlation = _linear_stats(TARGETS, actual)

    target_results = {}
    all_target_checks = True
    for target, report, actual_distance in zip(TARGETS, reports, actual):
        checks = {
            "qualified_takeoff_rate_ge_0.90": _metric(report, "qualified_takeoff_rate") >= 0.90,
            "landing_rate_ge_0.90": _metric(report, "landing_rate") >= 0.90,
            "stable_landing_rate_ge_0.90": _metric(report, "stable_landing_rate") >= 0.90,
            "fall_rate_lt_0.10": _metric(report, "fall_rate") < 0.10,
            "distance_error_lt_limit": abs(actual_distance - target) < args.max_distance_error,
        }
        all_target_checks &= all(checks.values())
        target_results[f"{target:.3f}"] = {
            "actual_distance_mean": actual_distance,
            "actual_distance_std": float(report["goal_distance"]["actual_distance_std"]),
            "distance_error": abs(actual_distance - target),
            "physical_jump_success_rate": _metric(report, "success_rate"),
            "goal_success_rate": _metric(report, "goal_success_rate"),
            "checks": checks,
        }

    conditioning_checks = {
        "actual_distance_strictly_increases": actual[0] < actual[1] < actual[2],
        "actual_distance_span_ge_limit": max(actual) - min(actual) >= args.min_actual_span,
        "response_slope_ge_limit": slope >= args.min_response_slope,
        "target_actual_correlation_ge_0.90": correlation >= 0.90,
    }
    summary = {
        "targets_m": list(TARGETS),
        "target_results": target_results,
        "conditioning": {
            "actual_distance_span": max(actual) - min(actual),
            "response_slope": slope,
            "target_actual_correlation": correlation,
            "checks": conditioning_checks,
        },
        "passed": all_target_checks and all(conditioning_checks.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
