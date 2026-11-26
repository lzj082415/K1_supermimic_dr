"""Run state/action input ablations on one frozen Predictor V2 dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from rsl_rl.data import FrozenPredictorDataset
from rsl_rl.networks import FutureOutcomePredictorV2
from rsl_rl.trainers import PredictorV2Trainer, PredictorV2TrainingConfig


INPUT_MODES = ("state_only", "state_action", "action_only")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(41, 42, 43))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_updates", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--beta_outcome", type=float, default=1.0)
    parser.add_argument("--validation_interval", type=int, default=25)
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--early_stopping_patience", type=int, default=8)
    parser.add_argument("--evaluation_batch_size", type=int, default=512)
    return parser.parse_args()


def model_metrics(test: dict[str, Any]) -> dict[str, float]:
    outcome = test["transformer_outcome"]
    dynamics = test["transformer_dynamics"]
    metrics = {
        "distance_mae": outcome["forward_jump_distance/mae"],
        "distance_rmse": outcome["forward_jump_distance/rmse"],
        "distance_r2": outcome["forward_jump_distance/r2"],
        "max_height_mae": outcome["max_com_height/mae"],
        "landing_vz_mae": outcome["landing_vertical_velocity/mae"],
        "outcome_loss": test["losses"]["outcome"],
    }
    for horizon in (5, 10, 20, 30, 50):
        metrics[f"root_delta_mae_h{horizon}"] = dynamics[f"h{horizon}/root_delta_mae"]
    return metrics


def condition_metrics(condition: dict[str, Any]) -> dict[str, float]:
    outcome = condition["outcome"]
    dynamics = condition["dynamics"]
    metrics = {
        "distance_mae": outcome["forward_jump_distance/mae"],
        "distance_rmse": outcome["forward_jump_distance/rmse"],
        "distance_r2": outcome["forward_jump_distance/r2"],
        "max_height_mae": outcome["max_com_height/mae"],
        "landing_vz_mae": outcome["landing_vertical_velocity/mae"],
        "outcome_loss": condition["outcome_loss"],
    }
    for horizon in (5, 10, 20, 30, 50):
        metrics[f"root_delta_mae_h{horizon}"] = dynamics[f"h{horizon}/root_delta_mae"]
    return metrics


def aggregate(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    result = {}
    for name in rows[0]:
        values = torch.tensor([row[name] for row in rows], dtype=torch.float64)
        finite = torch.isfinite(values)
        result[name] = {
            "mean": float(values[finite].mean()) if finite.any() else float("nan"),
            "std": float(values[finite].std(unbiased=False)) if finite.any() else float("nan"),
            "count": int(finite.sum()),
        }
    return result


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = FrozenPredictorDataset.load(args.dataset)
    control_dt = float(dataset.metadata.get("control_dt", 0.02))
    device = torch.device(args.device)
    reports: list[dict[str, Any]] = []

    for input_mode in INPUT_MODES:
        for seed in args.seeds:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            run_dir = output_dir / input_mode / f"seed_{seed}"
            model = FutureOutcomePredictorV2(
                horizons=tuple(dataset.metadata.get("horizons", (5, 10, 20, 30, 50))),
                normalize_state=True,
                normalize_action=True,
                normalize_dynamics_targets=True,
                normalize_outcome_targets=True,
                input_mode=input_mode,
            )
            config = PredictorV2TrainingConfig(
                training_mode="joint",
                batch_size_dynamics=args.batch_size,
                batch_size_outcome=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                max_updates=args.max_updates,
                validation_interval=args.validation_interval,
                checkpoint_interval=args.checkpoint_interval,
                early_stopping_patience=args.early_stopping_patience,
                beta_outcome=args.beta_outcome,
                evaluation_batch_size=args.evaluation_batch_size,
                control_dt=control_dt,
                seed=seed,
            )
            trainer = PredictorV2Trainer(model, dataset, config, device=args.device, log_dir=run_dir)
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device.index or 0)
            fit = trainer.fit()
            trainer.load_checkpoint(fit["best_checkpoint"], load_optimizer=False)
            test = trainer.evaluate("test")
            report: dict[str, Any] = {
                "input_mode": input_mode,
                "seed": seed,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "fit": fit,
                "test": test,
                "selected_metrics": model_metrics(test),
            }
            if input_mode == "state_action":
                conditions = trainer.evaluate_action_conditions("test", seed=seed)
                report["action_conditions"] = conditions
                report["action_condition_metrics"] = {
                    name: condition_metrics(value) for name, value in conditions.items()
                }
                report["action_sensitivity"] = trainer.action_sensitivity("test")
            if torch.cuda.is_available() and torch.device(args.device).type == "cuda":
                report["gpu_max_allocated_bytes"] = torch.cuda.max_memory_allocated(device.index or 0)
            (run_dir / "ablation.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n"
            )
            reports.append(report)
            trainer.close()
            del trainer, model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary: dict[str, Any] = {
        "dataset": str(Path(args.dataset).resolve()),
        "seeds": list(args.seeds),
        "configuration": {
            "max_updates": args.max_updates,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "beta_outcome": args.beta_outcome,
            "control_dt": control_dt,
        },
        "models": {},
        "state_action_conditions": {},
    }
    for input_mode in INPUT_MODES:
        selected = [report["selected_metrics"] for report in reports if report["input_mode"] == input_mode]
        summary["models"][input_mode] = {
            "parameter_count": next(
                report["parameter_count"] for report in reports if report["input_mode"] == input_mode
            ),
            "metrics": aggregate(selected),
        }
    state_action_reports = [report for report in reports if report["input_mode"] == "state_action"]
    for condition in ("normal_action", "shuffled_action", "zero_action"):
        summary["state_action_conditions"][condition] = aggregate(
            [report["action_condition_metrics"][condition] for report in state_action_reports]
        )
    summary["action_sensitivity"] = {
        "gradient_norm_mean": aggregate(
            [{"value": report["action_sensitivity"]["gradient_norm_mean"]} for report in state_action_reports]
        )["value"],
        "gradient_abs_mean": aggregate(
            [{"value": report["action_sensitivity"]["gradient_abs_mean"]} for report in state_action_reports]
        )["value"],
        "timestep_l2_mean": {
            timestep: aggregate(
                [{"value": report["action_sensitivity"]["timestep_l2_mean"][timestep]} for report in state_action_reports]
            )["value"]
            for timestep in state_action_reports[0]["action_sensitivity"]["timestep_l2_mean"]
        },
        "causal_interpretation": False,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=True) + "\n")
    print("PREDICTOR_ACTION_ABLATION=" + json.dumps(summary, sort_keys=True, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
