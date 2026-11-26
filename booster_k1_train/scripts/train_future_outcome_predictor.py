"""Train Phase 10-C outcome-only Transformer baselines on frozen episode data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


REGRESSION_NAMES = ("landing_distance", "landing_velocity", "max_com_height")
CLASSIFICATION_NAMES = ("stable_landing", "fall")
MODEL_INPUTS = ("state_only", "state_action", "state_action_goal")


@dataclass
class Normalization:
    state_mean: list[float]
    state_std: list[float]
    action_mean: list[float]
    action_std: list[float]
    goal_mean: list[float]
    goal_std: list[float]
    regression_mean: list[float]
    regression_std: list[float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_INPUTS, default=MODEL_INPUTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=6)
    parser.add_argument("--ff_dim", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_datasets(paths: list[str]) -> dict[str, np.ndarray]:
    arrays: list[dict[str, np.ndarray]] = []
    for dataset_id, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as archive:
            item = {name: archive[name] for name in archive.files}
        count = item["state_history"].shape[0]
        item["dataset_id"] = np.full((count, 1), dataset_id, dtype=np.int64)
        arrays.append(item)
    common = set.intersection(*(set(item) for item in arrays))
    required = {
        "state_history", "action_history", "target_distance", "landing_distance",
        "landing_velocity", "max_com_height", "stable_landing", "fall",
        "label_validity", "source_policy_id", "env_id", "boundary_id", "dataset_id",
    }
    if missing := required.difference(common):
        raise KeyError(f"Missing dataset fields: {sorted(missing)}")
    return {name: np.concatenate([item[name] for item in arrays], axis=0) for name in required}


def episode_groups(data: dict[str, np.ndarray]) -> list[np.ndarray]:
    keys = np.concatenate(
        (data["dataset_id"], data["source_policy_id"], data["env_id"], data["boundary_id"]), axis=1
    )
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return [np.flatnonzero(inverse == group) for group in range(int(inverse.max()) + 1)]


def episode_split(data: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    groups = episode_groups(data)
    categories: dict[int, list[int]] = {0: [], 1: [], 2: []}
    stable = data["stable_landing"].reshape(-1).astype(bool)
    fall = data["fall"].reshape(-1).astype(bool)
    for group_id, indices in enumerate(groups):
        category = 2 if fall[indices].any() else (0 if stable[indices].all() else 1)
        categories[category].append(group_id)
    rng = np.random.default_rng(seed)
    split_groups: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for group_ids in categories.values():
        rng.shuffle(group_ids)
        count = len(group_ids)
        n_test = max(1, round(0.10 * count)) if count >= 3 else 0
        n_val = max(1, round(0.10 * count)) if count >= 3 else 0
        if n_test + n_val >= count:
            n_test, n_val = 1, 1
        split_groups["test"].extend(group_ids[:n_test])
        split_groups["validation"].extend(group_ids[n_test:n_test + n_val])
        split_groups["train"].extend(group_ids[n_test + n_val:])
    result = {}
    for name, group_ids in split_groups.items():
        result[name] = np.concatenate([groups[index] for index in group_ids]).astype(np.int64)
        rng.shuffle(result[name])
    if set(result["train"]) & set(result["validation"]) or set(result["train"]) & set(result["test"]):
        raise RuntimeError("Episode split leakage")
    return result


def _mean_std(array: np.ndarray, axis: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    mean = array.mean(axis=axis, dtype=np.float64).astype(np.float32)
    std = array.std(axis=axis, dtype=np.float64).astype(np.float32)
    return mean, np.maximum(std, 1.0e-6)


def fit_normalization(data: dict[str, np.ndarray], train: np.ndarray) -> Normalization:
    state_mean, state_std = _mean_std(data["state_history"][train], (0, 1))
    action_mean, action_std = _mean_std(data["action_history"][train], (0, 1))
    goal_mean, goal_std = _mean_std(data["target_distance"][train], (0,))
    regression = np.concatenate([data[name] for name in REGRESSION_NAMES], axis=1)
    valid = data["label_validity"][train, :3].astype(bool)
    means, stds = [], []
    for column in range(3):
        values = regression[train, column][valid[:, column]]
        means.append(float(values.mean()))
        stds.append(max(float(values.std()), 1.0e-6))
    return Normalization(
        state_mean.tolist(), state_std.tolist(), action_mean.tolist(), action_std.tolist(),
        goal_mean.tolist(), goal_std.tolist(), means, stds,
    )


class OutcomeDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, norm: Normalization):
        self.indices = indices
        self.state = torch.from_numpy(data["state_history"]).float()
        self.action = torch.from_numpy(data["action_history"]).float()
        self.goal = torch.from_numpy(data["target_distance"]).float()
        self.regression = torch.from_numpy(
            np.concatenate([data[name] for name in REGRESSION_NAMES], axis=1)
        ).float()
        self.classification = torch.from_numpy(
            np.concatenate([data[name] for name in CLASSIFICATION_NAMES], axis=1)
        ).float()
        self.validity = torch.from_numpy(data["label_validity"].astype(np.float32))
        self.state_mean = torch.tensor(norm.state_mean)
        self.state_std = torch.tensor(norm.state_std)
        self.action_mean = torch.tensor(norm.action_mean)
        self.action_std = torch.tensor(norm.action_std)
        self.goal_mean = torch.tensor(norm.goal_mean)
        self.goal_std = torch.tensor(norm.goal_std)
        self.reg_mean = torch.tensor(norm.regression_mean)
        self.reg_std = torch.tensor(norm.regression_std)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        return {
            "state": (self.state[index] - self.state_mean) / self.state_std,
            "action": (self.action[index] - self.action_mean) / self.action_std,
            "goal": (self.goal[index] - self.goal_mean) / self.goal_std,
            "regression": (self.regression[index] - self.reg_mean) / self.reg_std,
            "regression_raw": self.regression[index],
            "classification": self.classification[index],
            "validity": self.validity[index],
        }


class FutureOutcomeTransformer(nn.Module):
    def __init__(
        self, input_mode: str, state_dim: int, action_dim: int, history_len: int,
        d_model: int, num_layers: int, num_heads: int, ff_dim: int, dropout: float,
    ):
        super().__init__()
        if input_mode not in MODEL_INPUTS:
            raise ValueError(input_mode)
        self.input_mode = input_mode
        input_dim = state_dim
        if input_mode != "state_only":
            input_dim += action_dim
        if input_mode == "state_action_goal":
            input_dim += 1
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, history_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pool_norm = nn.LayerNorm(d_model)
        self.shared = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.regression_head = nn.Linear(d_model, 3)
        self.classification_head = nn.Linear(d_model, 2)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, state: torch.Tensor, action: torch.Tensor, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = [state]
        if self.input_mode != "state_only":
            features.append(action)
        if self.input_mode == "state_action_goal":
            features.append(goal[:, None].expand(-1, state.shape[1], -1))
        encoded = self.input_projection(torch.cat(features, dim=-1)) + self.position[:, :state.shape[1]]
        pooled = self.pool_norm(self.encoder(encoded).mean(dim=1))
        hidden = self.shared(pooled)
        return self.regression_head(hidden), self.classification_head(hidden)


def classification_metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    labels = labels.astype(np.int64)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    positive, negative = int(labels.sum()), int((1 - labels).sum())
    prediction = scores >= 0.5
    tp = int((prediction & (labels == 1)).sum())
    fp = int((prediction & (labels == 0)).sum())
    fn = int((~prediction & (labels == 1)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    if positive and negative:
        order = np.argsort(-scores, kind="stable")
        sorted_labels = labels[order]
        tpr = np.concatenate(([0.0], np.cumsum(sorted_labels) / positive))
        fpr = np.concatenate(([0.0], np.cumsum(1 - sorted_labels) / negative))
        auroc = float(np.trapezoid(tpr, fpr))
        precision = np.cumsum(sorted_labels) / np.arange(1, len(labels) + 1)
        auprc = float((precision * sorted_labels).sum() / positive)
    else:
        auroc = auprc = float("nan")
    return {"auroc": auroc, "auprc": auprc, "f1": f1, "positive_support": positive, "negative_support": negative}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, norm: Normalization) -> dict[str, object]:
    model.eval()
    reg_pred, reg_true, valid, cls_logits, cls_true = [], [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            state, action, goal = (batch[name].to(device) for name in ("state", "action", "goal"))
            predicted_reg, predicted_cls = model(state, action, goal)
            scale = torch.tensor(norm.regression_std, device=device)
            mean = torch.tensor(norm.regression_mean, device=device)
            reg_pred.append((predicted_reg * scale + mean).cpu())
            reg_true.append(batch["regression_raw"])
            valid.append(batch["validity"][:, :3])
            cls_logits.append(predicted_cls.cpu())
            cls_true.append(batch["classification"])
    prediction = torch.cat(reg_pred).numpy()
    truth = torch.cat(reg_true).numpy()
    mask = torch.cat(valid).numpy().astype(bool)
    regression_metrics = {}
    for column, name in enumerate(REGRESSION_NAMES):
        error = prediction[:, column][mask[:, column]] - truth[:, column][mask[:, column]]
        regression_metrics[name] = {
            "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "support": int(error.size),
        }
    logits = torch.cat(cls_logits).numpy()
    labels = torch.cat(cls_true).numpy()
    classification = {
        name: classification_metrics(labels[:, column], logits[:, column])
        for column, name in enumerate(CLASSIFICATION_NAMES)
    }
    return {"regression": regression_metrics, "classification": classification}


def aggregate(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    return {
        "mean": float(array[finite].mean()) if finite.any() else float("nan"),
        "std": float(array[finite].std()) if finite.any() else float("nan"),
        "count": int(finite.sum()),
    }


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = load_datasets(args.datasets)
    results = []
    for seed in args.seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        splits = episode_split(data, seed)
        norm = fit_normalization(data, splits["train"])
        datasets = {name: OutcomeDataset(data, indices, norm) for name, indices in splits.items()}
        generator = torch.Generator().manual_seed(seed)
        loaders = {
            "train": DataLoader(datasets["train"], args.batch_size, shuffle=True, generator=generator),
            "validation": DataLoader(datasets["validation"], args.batch_size * 2),
            "test": DataLoader(datasets["test"], args.batch_size * 2),
        }
        train_labels = datasets["train"].classification.numpy()
        positive = train_labels.sum(axis=0)
        negative = len(train_labels) - positive
        pos_weight = torch.tensor(np.minimum(negative / np.maximum(positive, 1), 100.0), device=args.device).float()
        for input_mode in args.models:
            run_dir = output / input_mode / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            model = FutureOutcomeTransformer(
                input_mode, data["state_history"].shape[2], data["action_history"].shape[2],
                data["state_history"].shape[1], args.d_model, args.num_layers,
                args.num_heads, args.ff_dim, args.dropout,
            ).to(args.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
            best_loss, best_epoch, patience = math.inf, -1, 0
            history = []
            for epoch in range(args.epochs):
                model.train()
                train_losses = []
                for batch in loaders["train"]:
                    state, action, goal = (batch[name].to(args.device) for name in ("state", "action", "goal"))
                    target_reg = batch["regression"].to(args.device)
                    target_cls = batch["classification"].to(args.device)
                    validity = batch["validity"].to(args.device)
                    pred_reg, pred_cls = model(state, action, goal)
                    reg_raw = torch.nn.functional.smooth_l1_loss(pred_reg, target_reg, reduction="none")
                    reg_loss = ((reg_raw * validity[:, :3]).sum(dim=0) / validity[:, :3].sum(dim=0).clamp_min(1))
                    cls_raw = bce(pred_cls, target_cls)
                    cls_loss = ((cls_raw * validity[:, 3:5]).sum(dim=0) / validity[:, 3:5].sum(dim=0).clamp_min(1))
                    loss = reg_loss[0] + 0.5 * reg_loss[1] + 0.5 * reg_loss[2] + cls_loss.sum()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    train_losses.append(float(loss.detach()))
                validation = evaluate(model, loaders["validation"], torch.device(args.device), norm)
                val_loss = (
                    validation["regression"]["landing_distance"]["mae"] / norm.regression_std[0]
                    + 0.5 * validation["regression"]["landing_velocity"]["mae"] / norm.regression_std[1]
                    + 0.5 * validation["regression"]["max_com_height"]["mae"] / norm.regression_std[2]
                    + (1.0 - validation["classification"]["stable_landing"]["auroc"])
                    + (1.0 - validation["classification"]["fall"]["auroc"])
                )
                history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "validation_score": val_loss})
                if val_loss < best_loss - 1.0e-6:
                    best_loss, best_epoch, patience = val_loss, epoch, 0
                    torch.save({
                        "model": model.state_dict(), "input_mode": input_mode, "normalization": asdict(norm),
                        "config": vars(args), "epoch": epoch, "validation_score": val_loss,
                    }, run_dir / "best.pt")
                else:
                    patience += 1
                    if patience >= args.patience:
                        break
            checkpoint = torch.load(run_dir / "best.pt", map_location=args.device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            test = evaluate(model, loaders["test"], torch.device(args.device), norm)
            report = {
                "model": input_mode, "seed": seed, "parameter_count": sum(p.numel() for p in model.parameters()),
                "best_epoch": best_epoch, "best_validation_score": best_loss, "split_sizes": {k: len(v) for k, v in splits.items()},
                "normalization": asdict(norm), "test": test, "history": history,
            }
            (run_dir / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=True) + "\n")
            results.append(report)
            print(f"[predictor] model={input_mode} seed={seed} epoch={best_epoch} test={json.dumps(test)}", flush=True)
            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary: dict[str, object] = {
        "datasets": [str(Path(path).resolve()) for path in args.datasets],
        "samples": int(data["state_history"].shape[0]),
        "episode_split": "composite(dataset_id, source_policy_id, env_id, boundary_id), stratified 80/10/10",
        "models": {},
        "causal_claim": False,
    }
    rows = []
    for input_mode in args.models:
        selected = [report for report in results if report["model"] == input_mode]
        metric_paths = {
            "distance_mae": ("regression", "landing_distance", "mae"),
            "distance_rmse": ("regression", "landing_distance", "rmse"),
            "velocity_mae": ("regression", "landing_velocity", "mae"),
            "height_mae": ("regression", "max_com_height", "mae"),
            "stable_auroc": ("classification", "stable_landing", "auroc"),
            "stable_auprc": ("classification", "stable_landing", "auprc"),
            "stable_f1": ("classification", "stable_landing", "f1"),
            "fall_auroc": ("classification", "fall", "auroc"),
            "fall_auprc": ("classification", "fall", "auprc"),
            "fall_f1": ("classification", "fall", "f1"),
        }
        metrics = {}
        for metric, path in metric_paths.items():
            values = [report["test"][path[0]][path[1]][path[2]] for report in selected]
            metrics[metric] = aggregate(values)
            rows.append({"model": input_mode, "metric": metric, **metrics[metric]})
        summary["models"][input_mode] = {"parameter_count": selected[0]["parameter_count"], "metrics": metrics}
    (output / "ablation_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    with (output / "ablation_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("model", "metric", "mean", "std", "count"))
        writer.writeheader()
        writer.writerows(rows)
    print("PHASE10C_RESULT=" + json.dumps(summary, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()

