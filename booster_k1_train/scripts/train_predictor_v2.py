"""Train and evaluate FutureOutcomePredictorV2 on one frozen dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rsl_rl.data import FrozenPredictorDataset
from rsl_rl.networks import FutureOutcomePredictorV2
from rsl_rl.trainers import PredictorV2Trainer, PredictorV2TrainingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--checkpoint", default=None, help="Predictor checkpoint to resume or evaluate.")
    parser.add_argument("--evaluate_only", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--training_mode", choices=("dynamics_only", "outcome_only", "joint"), default="joint")
    parser.add_argument(
        "--input_mode", choices=("state_action", "state_only", "action_only"), default="state_action"
    )
    parser.add_argument("--batch_size_dynamics", type=int, default=256)
    parser.add_argument("--batch_size_outcome", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--max_updates", type=int, default=2000)
    parser.add_argument("--validation_interval", type=int, default=50)
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--early_stopping_patience", type=int, default=10)
    parser.add_argument("--beta_outcome", type=float, default=1.0)
    parser.add_argument("--dynamics_warmup_updates", type=int, default=0)
    parser.add_argument("--classification_weight_mode", choices=("none", "auto_pos_weight"), default="auto_pos_weight")
    parser.add_argument("--evaluation_batch_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def tensor_summary(statistics: dict[str, dict[str, torch.Tensor]]) -> dict[str, dict[str, float]]:
    summary = {}
    for name, values in statistics.items():
        summary[name] = {}
        for statistic, tensor in values.items():
            summary[name][f"{statistic}_mean"] = float(tensor.float().mean())
            summary[name][f"{statistic}_min"] = float(tensor.float().min())
            summary[name][f"{statistic}_max"] = float(tensor.float().max())
    return summary


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dataset = FrozenPredictorDataset.load(args.dataset)
    print("PREDICTOR_DATASET_REPORT=" + json.dumps(dataset.report(), sort_keys=True, allow_nan=True), flush=True)
    control_dt = float(dataset.metadata.get("control_dt", 0.02))
    model = FutureOutcomePredictorV2(
        horizons=tuple(dataset.metadata.get("horizons", (5, 10, 20, 30, 50))),
        normalize_state=True,
        normalize_action=True,
        normalize_dynamics_targets=True,
        normalize_outcome_targets=True,
        input_mode=args.input_mode,
    )
    config = PredictorV2TrainingConfig(
        training_mode=args.training_mode,
        batch_size_dynamics=args.batch_size_dynamics,
        batch_size_outcome=args.batch_size_outcome,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_updates=args.max_updates,
        validation_interval=args.validation_interval,
        checkpoint_interval=args.checkpoint_interval,
        early_stopping_patience=args.early_stopping_patience,
        beta_outcome=args.beta_outcome,
        dynamics_warmup_updates=args.dynamics_warmup_updates,
        classification_weight_mode=args.classification_weight_mode,
        evaluation_batch_size=args.evaluation_batch_size,
        control_dt=control_dt,
        seed=args.seed,
    )
    trainer = PredictorV2Trainer(model, dataset, config, device=args.device, log_dir=args.log_dir)
    loaded_checkpoint = None
    if args.checkpoint:
        loaded_checkpoint = trainer.load_checkpoint(args.checkpoint, load_optimizer=not args.evaluate_only)
    if args.evaluate_only:
        if loaded_checkpoint is None:
            raise ValueError("--evaluate_only requires --checkpoint")
        fit_report = {
            "best_checkpoint": str(Path(args.checkpoint).resolve()),
            "best_validation_metric": loaded_checkpoint["best_validation_metric"],
            "steps": loaded_checkpoint["training_step"],
            "history": loaded_checkpoint.get("history", []),
        }
    else:
        fit_report = trainer.fit()
    if not args.evaluate_only and Path(fit_report["best_checkpoint"]).exists():
        trainer.load_checkpoint(fit_report["best_checkpoint"], load_optimizer=False)
    normalization = tensor_summary(model.normalization_summary())
    evaluation = {split: trainer.evaluate(split) for split in ("train", "validation", "test")}
    gpu_memory = {}
    if torch.cuda.is_available() and torch.device(args.device).type == "cuda":
        gpu_memory = {
            "allocated_bytes": torch.cuda.memory_allocated(args.device),
            "reserved_bytes": torch.cuda.memory_reserved(args.device),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        }
    report = {
        "dataset": dataset.report(),
        "normalization": normalization,
        "fit": fit_report,
        "evaluation": evaluation,
        "gpu_memory": gpu_memory,
        "batch_size_dynamics": args.batch_size_dynamics,
        "batch_size_outcome": args.batch_size_outcome,
    }
    output = Path(args.log_dir) / "evaluation.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n")
    print("PREDICTOR_V2_RESULT=" + json.dumps(report, sort_keys=True, allow_nan=True), flush=True)
    trainer.close()


if __name__ == "__main__":
    main()
