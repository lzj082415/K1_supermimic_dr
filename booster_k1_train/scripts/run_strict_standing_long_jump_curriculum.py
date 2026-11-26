#!/usr/bin/env python3
"""Repeated 1000-update, checkpoint-gated strict standing-long-jump curriculum."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python")
TRAIN = ROOT / "scripts/rsl_rl/train.py"
EVALUATE = ROOT / "scripts/eval_strict_standing_long_jump.py"
OUTPUT_ROOT = ROOT / "outputs/strict_standing_long_jump_0_to_1500"
EXPERIMENT = "strict_standing_long_jump"
INITIAL_CHECKPOINT = (
    ROOT / "logs/rsl_rl/strict_goal_phase7_1_landing_recovery"
    / "2026-08-23_21-46-11_phase7_1_landing_recovery_fresh_seed42/model_999.pt"
)


@dataclass(frozen=True)
class Stage:
    suffix: str
    target_m: float
    tolerance_m: float

    @property
    def train_task(self) -> str:
        return f"Booster-K1-StandingLongJump-Strict-{self.suffix}-v0"

    @property
    def eval_task(self) -> str:
        return f"Booster-K1-StandingLongJump-Strict-{self.suffix}-Eval-v0"


def tolerance(target: float) -> float:
    if target <= 0.20:
        return 0.025
    if target <= 0.80:
        return 0.040
    return 0.050


STAGES = tuple(
    Stage(f"{mm:04d}", mm / 1000.0, tolerance(mm / 1000.0))
    for mm in range(0, 1501, 50)
)


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start_stage", choices=[s.suffix for s in STAGES], default="0000")
    parser.add_argument("--stop_stage", choices=[s.suffix for s in STAGES], default="1500")
    parser.add_argument("--initial_checkpoint", type=Path, default=INITIAL_CHECKPOINT)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--screen_episodes", type=int, default=20)
    parser.add_argument("--strict_episodes", type=int, default=100)
    parser.add_argument("--iterations_per_check", type=int, default=1000)
    parser.add_argument(
        "--max_checks_per_stage",
        type=int,
        default=0,
        help="Safety cap per target; 0 keeps training until the strict gate passes.",
    )
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment() -> dict[str, str]:
    env = os.environ.copy()
    additions = (ROOT / "source/booster_train", ROOT.parent / "booster_assets/src")
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(path) for path in additions), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["PYTHONUNBUFFERED"] = "1"
    env["TERM"] = "xterm"
    return env


def run(command: list[str], log: Path, env: dict[str, str], dry_run: bool) -> None:
    print("[Strict Standing Long Jump] " + " ".join(command), flush=True)
    if dry_run:
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]
        raise RuntimeError(f"command failed: {log}\n" + "\n".join(tail))


def checkpoint_iteration(path: Path) -> int:
    match = re.fullmatch(r"model_(\d+)\.pt", path.name)
    return int(match.group(1)) if match else -1


def newest_run(run_name: str, started: float) -> Path:
    root = ROOT / "logs/rsl_rl" / EXPERIMENT
    matches = [p for p in root.glob(f"*_{run_name}") if p.stat().st_mtime >= started - 5]
    if not matches:
        raise RuntimeError(f"training run not found for {run_name}")
    return max(matches, key=lambda p: p.stat().st_mtime)


def evaluate(stage: Stage, checkpoint: Path, output: Path, episodes: int, env: dict[str, str]) -> dict:
    command = [
        str(PYTHON), str(EVALUATE),
        "--task", stage.eval_task,
        "--checkpoint", str(checkpoint),
        "--output_dir", str(output),
        "--target_distance", str(stage.target_m),
        "--max_distance_error", str(stage.tolerance_m),
        "--episodes", str(episodes),
        "--seed", "42",
        "--disable_video", "--headless",
    ]
    run(command, output / "evaluation.log", env, False)
    return json.loads((output / "evaluation.json").read_text(encoding="utf-8"))


def selected(start: str, stop: str) -> tuple[Stage, ...]:
    index = {stage.suffix: i for i, stage in enumerate(STAGES)}
    if index[start] > index[stop]:
        raise ValueError("start_stage must precede stop_stage")
    return STAGES[index[start] : index[stop] + 1]


def main() -> int:
    cfg = args()
    source = cfg.initial_checkpoint.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if shutil.disk_usage(ROOT).free < 15 * 1024**3:
        raise RuntimeError("less than 15 GiB free; refusing to start the gated curriculum")
    env = environment()
    stages = selected(cfg.start_stage, cfg.stop_stage)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_ROOT / "manifest.json"
    manifest = {
        "phase": "rules-compliant-standing-long-jump-0000-to-1500",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "initial_checkpoint": str(source),
        "initial_checkpoint_sha256": sha256(source),
        "distance_definition": (
            "nearest landing foot rear-edge mark minus foremost pre-takeoff foot front edge"
        ),
        "mandatory_sequence": (
            "0.5s reset-pose hold -> qualified bilateral takeoff -> synchronized no-step landing -> "
            "1.0s reset-pose recovery"
        ),
        "gate": {
            "hold": 0.95,
            "takeoff": 0.90,
            "landing": 0.90,
            "stable": 0.90,
            "rule_violation_max": 0.05,
            "fall_max": 0.05,
        },
        "iterations_per_check": cfg.iterations_per_check,
        "max_checks_per_stage": cfg.max_checks_per_stage,
        "stages": [asdict(stage) for stage in STAGES],
        "runs": [],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if cfg.iterations_per_check <= 0 or cfg.max_checks_per_stage < 0:
        raise ValueError("invalid check interval or stage cap")

    for stage in stages:
        stage_output = OUTPUT_ROOT / stage.suffix
        check_index = 0
        accepted = False
        while not accepted:
            check_index += 1
            if cfg.max_checks_per_stage and check_index > cfg.max_checks_per_stage:
                print(
                    f"[Strict Standing Long Jump] STOP: stage {stage.suffix} reached check cap",
                    flush=True,
                )
                return 4
            if shutil.disk_usage(ROOT).free < 15 * 1024**3:
                raise RuntimeError("less than 15 GiB free; stopping before the next training block")

            block_source = source
            run_name = f"strict_standing_{stage.suffix}_check{check_index:03d}_seed{cfg.seed}"
            load_run = block_source.parent.name
            load_checkpoint = block_source.name

            # RSL-RL resolves --load_run inside the destination experiment.
            # Mirror only the immutable checkpoint, never historical logs.
            bootstrap = ROOT / "logs/rsl_rl" / EXPERIMENT / load_run
            bootstrap.mkdir(parents=True, exist_ok=True)
            mirrored = bootstrap / load_checkpoint
            if not mirrored.exists():
                shutil.copy2(block_source, mirrored)

            command = [
                str(PYTHON), str(TRAIN),
                "--task", stage.train_task,
                "--experiment_name", EXPERIMENT,
                "--num_envs", str(cfg.num_envs),
                "--max_iterations", str(cfg.iterations_per_check),
                "--seed", str(cfg.seed),
                "--run_name", run_name,
                "--resume", "--load_run", load_run,
                "--checkpoint", load_checkpoint,
                "--headless",
            ]
            check_output = stage_output / f"check_{check_index:03d}"
            started = time.time()
            run(command, check_output / "training.log", env, cfg.dry_run)
            if cfg.dry_run:
                break

            run_dir = newest_run(run_name, started)
            checkpoints = sorted(
                run_dir.glob("model_*.pt"), key=checkpoint_iteration, reverse=True
            )
            if not checkpoints:
                raise RuntimeError(f"no checkpoints in {run_dir}")

            # This is one validation cycle per training block. Screen all saved
            # points from the block so a checkpoint that crossed the gate is not
            # discarded merely because the final update regressed.
            screened = []
            for checkpoint in checkpoints[:8]:
                report = evaluate(
                    stage,
                    checkpoint,
                    check_output / "screen" / checkpoint.stem,
                    cfg.screen_episodes,
                    env,
                )
                screened.append((checkpoint, report))
            passing = [(ckpt, report) for ckpt, report in screened if report["passed"]]
            latest = checkpoints[0]
            record = {
                "suffix": stage.suffix,
                "target_m": stage.target_m,
                "check_index": check_index,
                "updates_in_block": cfg.iterations_per_check,
                "run_dir": str(run_dir),
                "source_checkpoint": str(block_source),
                "latest_checkpoint": str(latest),
            }

            if not passing:
                record["status"] = "CONTINUE"
                manifest["runs"].append(record)
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                source = latest
                print(
                    f"[Strict Standing Long Jump] CONTINUE {stage.target_m:.2f} m "
                    f"after check {check_index}: {latest}",
                    flush=True,
                )
                continue

            passing.sort(key=lambda item: item[1]["strict_distance"]["mae"])
            candidate = passing[0][0]
            strict_report = evaluate(
                stage,
                candidate,
                check_output / "strict" / candidate.stem,
                cfg.strict_episodes,
                env,
            )
            accepted = bool(strict_report["passed"])
            record.update(
                {
                    "selected_checkpoint": str(candidate),
                    "selected_checkpoint_sha256": sha256(candidate),
                    "strict_report": strict_report,
                    "status": "PASS" if accepted else "CONTINUE_STRICT_FAIL",
                }
            )
            manifest["runs"].append(record)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            source = candidate if accepted else latest
            if accepted:
                print(
                    f"[Strict Standing Long Jump] PASS {stage.target_m:.2f} m: {candidate}",
                    flush=True,
                )
            else:
                print(
                    f"[Strict Standing Long Jump] CONTINUE {stage.target_m:.2f} m: "
                    "100-episode strict gate failed",
                    flush=True,
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
