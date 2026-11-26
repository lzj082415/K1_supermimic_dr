#!/usr/bin/env python3
"""Checkpoint-gated 0.25--1.50 m stable-jump capability frontier search."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import run_phase_l1_long_range as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs/phase_l1_distance_frontier"
INITIAL_CHECKPOINT = (
    ROOT
    / "logs/rsl_rl/long_range_l1_0200"
    / "2026-09-11_22-18-06_phase_l1_0200_seed42/model_4750.pt"
)


@dataclass(frozen=True)
class FrontierStage:
    suffix: str
    target_m: float
    iterations: int
    max_distance_error_m: float
    min_actual_distance_m: float

    @property
    def train_task(self) -> str:
        return f"Booster-K1-LongJump-Frontier-{self.suffix}-v0"

    @property
    def eval_task(self) -> str:
        return f"Booster-K1-LongJump-Frontier-{self.suffix}-Eval-v0"

    @property
    def experiment(self) -> str:
        # RSL-RL resolves checkpoints under the experiment name declared by
        # the registered runner config. Stage isolation is provided by the
        # target-specific run name.
        return "long_range_frontier"


def iteration_budget(target_m: float) -> int:
    if target_m <= 0.50:
        return 1500
    if target_m <= 0.80:
        return 2000
    if target_m <= 1.00:
        return 2500
    return 3000


def distance_tolerance(target_m: float) -> float:
    if target_m <= 0.50:
        return 0.025
    if target_m <= 1.00:
        return 0.040
    return 0.050


STAGES = tuple(
    FrontierStage(
        suffix=f"{target_mm:04d}",
        target_m=target_mm / 1000.0,
        iterations=iteration_budget(target_mm / 1000.0),
        max_distance_error_m=distance_tolerance(target_mm / 1000.0),
        # A 5 cm stage cannot pass by replaying the preceding checkpoint.
        min_actual_distance_m=target_mm / 1000.0 - 0.025,
    )
    for target_mm in range(250, 1501, 50)
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start_stage", choices=[s.suffix for s in STAGES], default=STAGES[0].suffix)
    parser.add_argument("--stop_stage", choices=[s.suffix for s in STAGES], default=STAGES[-1].suffix)
    parser.add_argument("--initial_checkpoint", type=Path, default=INITIAL_CHECKPOINT)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--screen_episodes", type=int, default=20)
    parser.add_argument("--screen_workers", type=int, default=1)
    parser.add_argument("--reuse_first_run_dir", type=Path, default=None)
    parser.add_argument("--strict_episodes", type=int, default=100)
    parser.add_argument("--gpu_memory_limit_mib", type=int, default=4096)
    parser.add_argument("--poll_seconds", type=int, default=60)
    parser.add_argument("--wait_for_gpu", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def selected_stages(start: str, stop: str) -> tuple[FrontierStage, ...]:
    indices = {stage.suffix: index for index, stage in enumerate(STAGES)}
    if indices[start] > indices[stop]:
        raise ValueError("start_stage must not follow stop_stage")
    return STAGES[indices[start] : indices[stop] + 1]


def progressed(stage: FrontierStage, report: dict) -> bool:
    return (
        float(report["goal_distance"]["actual_distance_mean"])
        >= stage.min_actual_distance_m
    )


def candidate_score(stage: FrontierStage, report: dict) -> tuple[int, int, float, float]:
    metrics = report["metrics"]
    safe = (
        metrics["qualified_takeoff_rate"] >= 0.95
        and metrics["landing_rate"] >= 0.95
        and metrics["stable_landing_rate"] >= 0.90
        and metrics["fall_rate"] <= 0.05
    )
    return (
        int(safe),
        int(progressed(stage, report)),
        -float(report["goal_distance"]["distance_error"]),
        float(metrics["stable_landing_rate"]),
    )


def main() -> int:
    cfg = parse_args()
    if cfg.screen_workers < 1:
        raise ValueError("screen_workers must be positive")
    source = cfg.initial_checkpoint.expanduser().resolve()
    if not base.PYTHON.is_file() or not base.TRAIN.is_file() or not base.EVALUATE.is_file():
        raise FileNotFoundError("Python/train/evaluation path is missing")
    if not source.is_file():
        raise FileNotFoundError(source)
    free_gib = shutil.disk_usage(ROOT).free / (1024**3)
    if free_gib < 20.0:
        raise RuntimeError(f"only {free_gib:.1f} GiB free; frontier search requires 20 GiB")

    stages = selected_stages(cfg.start_stage, cfg.stop_stage)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_ROOT / "frontier_manifest.json"
    created_at = base.utc_now()
    previous_runs = []
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        created_at = previous.get("created_at", created_at)
        previous_runs = [
            run for run in previous.get("runs", [])
            if float(run["target_m"]) < stages[0].target_m
        ]
    manifest = {
        "phase": "L1-stable-distance-capability-frontier-0250-to-1500",
        "initial_checkpoint": str(source),
        "initial_checkpoint_sha256": base.sha256(source),
        "created_at": created_at,
        "distance_definition": (
            "qualified-takeoff to first-valid-landing root XY displacement "
            "projected on takeoff heading"
        ),
        "gate": {
            "qualified_takeoff_min": 0.95,
            "landing_min": 0.95,
            "stable_landing_min": 0.90,
            "fall_max": 0.05,
            "minimum_actual_distance": "target_m - 0.025",
            "first_failed_stage_stops_search": True,
        },
        "stages": [asdict(stage) for stage in STAGES],
        "screen_workers": cfg.screen_workers,
        "runs": previous_runs,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    env = base.python_env()

    reuse_first_run_dir = (
        cfg.reuse_first_run_dir.expanduser().resolve()
        if cfg.reuse_first_run_dir is not None
        else None
    )

    for stage_index, stage in enumerate(stages):
        if not cfg.dry_run:
            base.wait_for_gpu(cfg)
        run_name = f"frontier_{stage.suffix}_seed{cfg.seed}"
        stage_output = OUTPUT_ROOT / stage.suffix
        if stage_index == 0 and reuse_first_run_dir is not None:
            run_dir = reuse_first_run_dir
            if not run_dir.is_dir():
                raise FileNotFoundError(run_dir)
            expected = f"_frontier_{stage.suffix}_seed{cfg.seed}"
            if not run_dir.name.endswith(expected):
                raise RuntimeError(f"reuse run does not match stage {stage.suffix}: {run_dir}")
            print(f"[Frontier] Reusing completed training run: {run_dir}", flush=True)
        else:
            load_run, load_checkpoint = base.make_bootstrap(stage.experiment, source)
            command = [
                str(base.PYTHON),
                str(base.TRAIN),
                "--task", stage.train_task,
                "--experiment_name", stage.experiment,
                "--num_envs", str(cfg.num_envs),
                "--max_iterations", str(stage.iterations),
                "--seed", str(cfg.seed),
                "--run_name", run_name,
                "--resume",
                "--load_run", load_run,
                "--checkpoint", load_checkpoint,
                "--headless",
            ]
            start_time = time.time()
            base.run_logged(command, stage_output / "training.log", env, cfg.dry_run)
            if cfg.dry_run:
                continue
            run_dir = base.stage_run_dir(stage.experiment, run_name, start_time)
        checkpoints = base.checkpoints(run_dir)
        if not checkpoints:
            raise RuntimeError(f"no checkpoints produced in {run_dir}")

        def screen_checkpoint(checkpoint: Path) -> tuple[Path, dict]:
            report_path = stage_output / "screen" / checkpoint.stem / "evaluation.json"
            if report_path.is_file():
                print(f"[Frontier] Reusing screen report: {report_path}", flush=True)
                return checkpoint, json.loads(report_path.read_text(encoding="utf-8"))
            report = base.evaluate(
                stage,
                checkpoint,
                cfg.screen_episodes,
                stage_output / "screen" / checkpoint.stem,
                cfg,
                env,
            )
            return checkpoint, report

        worker_count = min(cfg.screen_workers, len(checkpoints))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            screened = list(executor.map(screen_checkpoint, checkpoints))
        screened.sort(key=lambda item: candidate_score(stage, item[1]), reverse=True)

        accepted: tuple[Path, dict] | None = None
        strict_reports: list[dict] = []
        for checkpoint, _ in screened:
            report = base.evaluate(
                stage,
                checkpoint,
                cfg.strict_episodes,
                stage_output / "strict" / checkpoint.stem,
                cfg,
                env,
            )
            hard_progress = progressed(stage, report)
            strict_reports.append(
                {
                    "checkpoint": str(checkpoint),
                    "report": report,
                    "hard_progress_gate": hard_progress,
                }
            )
            if report["passed"] and hard_progress:
                accepted = (checkpoint, report)
                break

        record = {
            "suffix": stage.suffix,
            "target_m": stage.target_m,
            "run_dir": str(run_dir),
            "source_checkpoint": str(source),
            "screened_checkpoints": [str(path) for path, _ in screened],
            "strict_reports": strict_reports,
            "passed": accepted is not None,
            "completed_at": base.utc_now(),
        }
        if accepted is not None:
            source = accepted[0].resolve()
            record["accepted_checkpoint"] = str(source)
            record["accepted_checkpoint_sha256"] = base.sha256(source)
        manifest["runs"].append(record)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        if accepted is None:
            print(
                f"[Frontier] Gate failed at {stage.target_m:.2f} m; "
                "the previous accepted stage is the measured stable capability limit.",
                flush=True,
            )
            return 2
        print(f"[Frontier] Gate passed at {stage.target_m:.2f} m: {source}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
