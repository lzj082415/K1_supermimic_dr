#!/usr/bin/env python3
"""Run the checkpoint-gated Phase L1 bridge from 5 cm to 20 cm.

The script never starts while another CUDA compute process owns the GPU. Each
stage resumes from the preceding accepted checkpoint, trains standard PPO, and
must pass a deterministic 100-episode standing-reset evaluation before the next
target is attempted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python")
TRAIN = ROOT / "scripts/rsl_rl/train.py"
EVALUATE = ROOT / "scripts/eval_goal_baseline.py"
INITIAL_CHECKPOINT = (
    ROOT
    / "logs/rsl_rl/strict_goal_phase8_005"
    / "2026-08-24_13-36-43_phase8_005/model_1998.pt"
)
OUTPUT_ROOT = ROOT / "outputs/phase_l1_long_range"


@dataclass(frozen=True)
class Stage:
    suffix: str
    target_m: float
    iterations: int
    max_distance_error_m: float

    @property
    def train_task(self) -> str:
        return f"Booster-K1-LongJump-LongRange-{self.suffix}-v0"

    @property
    def eval_task(self) -> str:
        return f"Booster-K1-LongJump-LongRange-{self.suffix}-Eval-v0"

    @property
    def experiment(self) -> str:
        return f"long_range_l1_{self.suffix}"


STAGES = (
    Stage("0075", 0.075, 750, 0.020),
    Stage("0100", 0.100, 1000, 0.025),
    Stage("0125", 0.125, 1000, 0.025),
    Stage("0150", 0.150, 1000, 0.030),
    Stage("0200", 0.200, 1250, 0.040),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start_stage", choices=[s.suffix for s in STAGES], default="0075")
    parser.add_argument("--stop_stage", choices=[s.suffix for s in STAGES], default="0200")
    parser.add_argument("--initial_checkpoint", type=Path, default=INITIAL_CHECKPOINT)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--screen_episodes", type=int, default=20)
    parser.add_argument("--strict_episodes", type=int, default=100)
    parser.add_argument("--gpu_memory_limit_mib", type=int, default=4096)
    parser.add_argument("--poll_seconds", type=int, default=60)
    parser.add_argument("--wait_for_gpu", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def python_env() -> dict[str, str]:
    env = os.environ.copy()
    # Both projects use a ``source/<distribution>/<python-package>`` layout.
    # Add the distribution roots, not their common ``source`` parent; otherwise
    # Python creates a namespace package named ``booster_train`` and cannot find
    # ``booster_train.tasks``.
    additions = (
        ROOT / "source/booster_train",
        ROOT.parent / "booster_assets/src",
    )
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([*(str(p) for p in additions), previous]).rstrip(os.pathsep)
    env["PYTHONUNBUFFERED"] = "1"
    env["TERM"] = "xterm"
    return env


def gpu_state() -> tuple[int, list[tuple[int, int]]]:
    used = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    memory_mib = int(used.stdout.strip().splitlines()[0])
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows: list[tuple[int, int]] = []
    for line in processes.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and fields[0].isdigit():
            rows.append((int(fields[0]), int(fields[1])))
    return memory_mib, rows


def wait_for_gpu(cfg: argparse.Namespace) -> None:
    consecutive_free = 0
    while consecutive_free < 2:
        memory_mib, processes = gpu_state()
        free = memory_mib <= cfg.gpu_memory_limit_mib and not processes
        consecutive_free = consecutive_free + 1 if free else 0
        print(
            f"[Phase L1] GPU used={memory_mib} MiB compute={processes}; "
            f"free checks={consecutive_free}/2",
            flush=True,
        )
        if consecutive_free < 2:
            if not cfg.wait_for_gpu:
                raise RuntimeError("GPU is occupied; rerun with --wait_for_gpu to queue Phase L1")
            time.sleep(cfg.poll_seconds)


def run_logged(command: list[str], log_path: Path, env: dict[str, str], dry_run: bool) -> None:
    print("[Phase L1] " + " ".join(command), flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
        raise RuntimeError(f"command failed ({result.returncode}): {log_path}\n" + "\n".join(tail))


def checkpoint_iteration(path: Path) -> int:
    match = re.fullmatch(r"model_(\d+)\.pt", path.name)
    return int(match.group(1)) if match else -1


def checkpoints(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("model_*.pt"), key=checkpoint_iteration, reverse=True)


def stage_run_dir(experiment: str, run_name: str, start_time: float) -> Path:
    root = ROOT / "logs/rsl_rl" / experiment
    matches = [
        path
        for path in root.glob(f"*_{run_name}")
        if path.is_dir() and path.stat().st_mtime >= start_time - 2.0
    ]
    if not matches:
        raise RuntimeError(f"training run directory not found under {root}")
    return max(matches, key=lambda path: path.stat().st_mtime)


def make_bootstrap(experiment: str, source: Path) -> tuple[str, str]:
    bootstrap = ROOT / "logs/rsl_rl" / experiment / "bootstrap_previous"
    bootstrap.mkdir(parents=True, exist_ok=True)
    link = bootstrap / source.name
    if link.is_symlink() or link.exists():
        if link.resolve() != source.resolve():
            raise RuntimeError(f"bootstrap collision: {link}")
    else:
        link.symlink_to(source.resolve())
    return bootstrap.name, link.name


def evaluate(
    stage: Stage,
    checkpoint: Path,
    episodes: int,
    output_dir: Path,
    cfg: argparse.Namespace,
    env: dict[str, str],
    num_envs: int = 1,
) -> dict:
    command = [
        str(PYTHON),
        str(EVALUATE),
        "--task",
        stage.eval_task,
        "--checkpoint",
        str(checkpoint),
        "--output_dir",
        str(output_dir),
        "--episodes",
        str(episodes),
        "--num_envs",
        str(num_envs),
        "--seed",
        str(cfg.seed),
        "--target_distance",
        str(stage.target_m),
        "--max_distance_error",
        str(stage.max_distance_error_m),
        "--min_qualified_takeoff",
        "0.949",
        "--min_landing",
        "0.949",
        "--min_stable_landing",
        "0.899",
        "--max_fall",
        "0.051",
        "--disable_video",
        "--headless",
    ]
    run_logged(command, output_dir / "evaluation.log", env, cfg.dry_run)
    if cfg.dry_run:
        return {"passed": False, "dry_run": True}
    return json.loads((output_dir / "evaluation.json").read_text(encoding="utf-8"))


def candidate_score(report: dict) -> tuple[int, float, float]:
    metrics = report["metrics"]
    safe = (
        metrics["qualified_takeoff_rate"] >= 0.95
        and metrics["landing_rate"] >= 0.95
        and metrics["stable_landing_rate"] >= 0.90
        and metrics["fall_rate"] <= 0.05
    )
    return (int(safe), -float(report["goal_distance"]["distance_error"]), metrics["stable_landing_rate"])


def selected_stages(start: str, stop: str) -> tuple[Stage, ...]:
    indices = {stage.suffix: index for index, stage in enumerate(STAGES)}
    if indices[start] > indices[stop]:
        raise ValueError("start_stage must not follow stop_stage")
    return STAGES[indices[start] : indices[stop] + 1]


def main() -> int:
    cfg = parse_args()
    source = cfg.initial_checkpoint.expanduser().resolve()
    if not PYTHON.is_file() or not TRAIN.is_file() or not EVALUATE.is_file():
        raise FileNotFoundError("Phase L1 Python/train/evaluation path is missing")
    if not source.is_file():
        raise FileNotFoundError(source)
    free_gib = shutil.disk_usage(ROOT).free / (1024**3)
    if free_gib < 15.0:
        raise RuntimeError(f"only {free_gib:.1f} GiB free; Phase L1 requires at least 15 GiB")

    stages = selected_stages(cfg.start_stage, cfg.stop_stage)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_ROOT / "phase_l1_manifest.json"
    manifest = {
        "phase": "L1-long-range-skill-bridge",
        "created_at": utc_now(),
        "initial_checkpoint": str(source),
        "initial_checkpoint_sha256": sha256(source),
        "distance_definition": "takeoff-to-landing root XY displacement projected on takeoff heading",
        "stages": [asdict(stage) for stage in stages],
        "runs": [],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    env = python_env()

    for stage in stages:
        if not cfg.dry_run:
            wait_for_gpu(cfg)
        run_name = f"phase_l1_{stage.suffix}_seed{cfg.seed}"
        load_run, load_checkpoint = make_bootstrap(stage.experiment, source)
        command = [
            str(PYTHON),
            str(TRAIN),
            "--task",
            stage.train_task,
            "--num_envs",
            str(cfg.num_envs),
            "--max_iterations",
            str(stage.iterations),
            "--seed",
            str(cfg.seed),
            "--run_name",
            run_name,
            "--resume",
            "--load_run",
            load_run,
            "--checkpoint",
            load_checkpoint,
            "--headless",
        ]
        start_time = time.time()
        stage_output = OUTPUT_ROOT / stage.suffix
        run_logged(command, stage_output / "training.log", env, cfg.dry_run)
        if cfg.dry_run:
            continue
        run_dir = stage_run_dir(stage.experiment, run_name, start_time)
        candidates = checkpoints(run_dir)
        if not candidates:
            raise RuntimeError(f"no checkpoints produced in {run_dir}")

        screened: list[tuple[Path, dict]] = []
        for checkpoint in candidates:
            report = evaluate(
                stage,
                checkpoint,
                cfg.screen_episodes,
                stage_output / "screen" / checkpoint.stem,
                cfg,
                env,
            )
            screened.append((checkpoint, report))
        screened.sort(key=lambda item: candidate_score(item[1]), reverse=True)

        accepted: tuple[Path, dict] | None = None
        strict_reports = []
        for checkpoint, _ in screened:
            report = evaluate(
                stage,
                checkpoint,
                cfg.strict_episodes,
                stage_output / "strict" / checkpoint.stem,
                cfg,
                env,
            )
            strict_reports.append({"checkpoint": str(checkpoint), "report": report})
            if report["passed"]:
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
            "completed_at": utc_now(),
        }
        if accepted is not None:
            source = accepted[0].resolve()
            record["accepted_checkpoint"] = str(source)
            record["accepted_checkpoint_sha256"] = sha256(source)
        manifest["runs"].append(record)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if accepted is None:
            print(f"[Phase L1] Gate failed at {stage.target_m:.3f} m; stopping.", flush=True)
            return 2
        print(f"[Phase L1] Gate passed at {stage.target_m:.3f} m: {source}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

