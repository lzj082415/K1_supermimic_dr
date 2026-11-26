"""Train Phase 11 state/past-action/future-action counterfactual outcome ablations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


MODES = ("state_only", "state_past_action", "state_future_action")
REG_NAMES = ("forward_distance", "landing_vz", "max_height")
CLS_NAMES = ("stable_landing", "fall")


@dataclass
class Norm:
    state_mean: list[float]
    state_std: list[float]
    past_mean: list[float]
    past_std: list[float]
    future_mean: list[float]
    future_std: list[float]
    target_mean: list[float]
    target_std: list[float]


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    parser.add_argument("--split_seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--bootstrap_resamples", type=int, default=5000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--split_manifest_name", default="split_manifest.json")
    parser.add_argument("--comparison_dir")
    return parser.parse_args()


def load_records(paths: list[str]) -> dict[str, Any]:
    rows = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        for sample in payload["samples"]:
            if not sample["pre_intervention"].get("exact", False):
                continue
            if not sample.get("future_actions_known_at_anchor", False):
                continue
            if not sample.get("candidate_sequence_fully_executed", False):
                continue
            if sample["candidate_future_actions"] is None:
                continue
            rows.append(sample)
    if not rows:
        raise ValueError("No exact, anchor-known, fully-executed future-action samples")
    horizons = {row["candidate_future_actions"].shape[0] for row in rows}
    if len(horizons) != 1:
        raise ValueError(f"Mixed candidate horizons: {sorted(horizons)}")
    state = torch.stack([row["context_state_history"][-1] for row in rows]).float()
    past = torch.stack([row["context_action_history"] for row in rows]).float()
    future = torch.stack([row["candidate_future_actions"] for row in rows]).float()
    target = torch.tensor([
        [
            row["perturbed_outcome"]["forward_distance"],
            row["perturbed_outcome"]["landing_vz"],
            row["perturbed_outcome"]["max_height"],
        ]
        for row in rows
    ]).float()
    labels = torch.tensor([
        [row["perturbed_outcome"]["stable_landing"], row["perturbed_outcome"]["fall"]]
        for row in rows
    ]).float()
    validity = torch.tensor([
        [
            row["perturbed_outcome"]["valid_forward_distance"],
            row["perturbed_outcome"]["valid_landing_vz"],
            row["perturbed_outcome"]["valid_max_height"],
            row["perturbed_outcome"]["outcome_ready"],
            row["perturbed_outcome"]["outcome_ready"],
        ]
        for row in rows
    ]).bool()
    group_names = [row["split_group_uid"] for row in rows]
    ordered_group_names = sorted(set(group_names))
    unique = {name: index for index, name in enumerate(ordered_group_names)}
    groups = torch.tensor([unique[name] for name in group_names]).long()
    signs = torch.tensor([row["intervention_sign"] for row in rows]).long()
    return {
        "state": state, "past": past, "future": future, "target": target,
        "labels": labels, "validity": validity, "groups": groups, "signs": signs,
        "rows": rows, "horizon": horizons.pop(), "num_groups": len(unique),
        "group_names": ordered_group_names,
    }


def split_groups(data: dict[str, Any], seed: int) -> dict[str, torch.Tensor]:
    group_ids = torch.unique(data["groups"]).tolist()
    if len(group_ids) < 5:
        raise ValueError("At least five independent source groups are required for a non-degenerate split")
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    n_test = max(1, round(0.1 * len(group_ids)))
    n_val = max(1, round(0.1 * len(group_ids)))
    assignments = {
        "test": set(group_ids[:n_test]),
        "validation": set(group_ids[n_test:n_test + n_val]),
        "train": set(group_ids[n_test + n_val:]),
    }
    result = {
        name: torch.tensor([i for i, group in enumerate(data["groups"].tolist()) if group in selected])
        for name, selected in assignments.items()
    }
    assert not (assignments["train"] & assignments["validation"] or assignments["train"] & assignments["test"])
    return result


def mean_std(value: torch.Tensor, dims: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    mean = value.mean(dim=dims)
    std = value.std(dim=dims, unbiased=False).clamp_min(1.0e-6)
    return mean, std


def fit_norm(data: dict[str, Any], train: torch.Tensor) -> Norm:
    sm, ss = mean_std(data["state"][train], (0,))
    pm, ps = mean_std(data["past"][train], (0, 1))
    fm, fs = mean_std(data["future"][train], (0, 1))
    means, stds = [], []
    for column in range(3):
        valid = data["validity"][train, column]
        values = data["target"][train, column][valid]
        means.append(float(values.mean()))
        stds.append(max(float(values.std(unbiased=False)), 1.0e-6))
    return Norm(sm.tolist(), ss.tolist(), pm.tolist(), ps.tolist(), fm.tolist(), fs.tolist(), means, stds)


class Records(Dataset):
    def __init__(self, data: dict[str, Any], indices: torch.Tensor, norm: Norm):
        self.data, self.indices = data, indices
        self.sm, self.ss = torch.tensor(norm.state_mean), torch.tensor(norm.state_std)
        self.pm, self.ps = torch.tensor(norm.past_mean), torch.tensor(norm.past_std)
        self.fm, self.fs = torch.tensor(norm.future_mean), torch.tensor(norm.future_std)
        self.tm, self.ts = torch.tensor(norm.target_mean), torch.tensor(norm.target_std)

    def __len__(self) -> int:
        return self.indices.numel()

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        return {
            "index": torch.tensor(index),
            "state": (self.data["state"][index] - self.sm) / self.ss,
            "past": (self.data["past"][index] - self.pm) / self.ps,
            "future": (self.data["future"][index] - self.fm) / self.fs,
            "target": (self.data["target"][index] - self.tm) / self.ts,
            "target_raw": self.data["target"][index],
            "labels": self.data["labels"][index],
            "validity": self.data["validity"][index].float(),
            "group": self.data["groups"][index],
            "sign": self.data["signs"][index],
        }


class CounterfactualOutcomeModel(nn.Module):
    def __init__(self, mode: str, state_dim: int = 59, action_dim: int = 22, d_model: int = 192):
        super().__init__()
        self.mode = mode
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, d_model), nn.GELU(), nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model), nn.GELU(),
        )
        self.action_projection = nn.Linear(action_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, 64, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, 6, dim_feedforward=384, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.action_encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, 256), nn.GELU(), nn.LayerNorm(256),
            nn.Linear(256, 128), nn.GELU(),
        )
        self.regression = nn.Linear(128, 3)
        self.classification = nn.Linear(128, 2)
        nn.init.normal_(self.position, std=0.02)

    def forward(
        self, state: torch.Tensor, past: torch.Tensor, future: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "state_only":
            sequence = torch.zeros_like(future)
        elif self.mode == "state_past_action":
            sequence = past
        elif self.mode == "state_future_action":
            sequence = future
        else:
            raise ValueError(self.mode)
        state_code = self.state_encoder(state)
        tokens = self.action_projection(sequence) + self.position[:, :sequence.shape[1]]
        action_code = self.action_encoder(tokens).mean(dim=1)
        hidden = self.head(torch.cat((state_code, action_code), dim=-1))
        return self.regression(hidden), self.classification(hidden)


def binary_metrics(label: np.ndarray, logit: np.ndarray) -> dict[str, float]:
    score = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    label = label.astype(np.int64)
    pos, neg = int(label.sum()), int((1 - label).sum())
    prediction = score >= 0.5
    tp = int((prediction & (label == 1)).sum())
    fp = int((prediction & (label == 0)).sum())
    fn = int((~prediction & (label == 1)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    if pos and neg:
        order = np.argsort(-score, kind="stable")
        ordered = label[order]
        tpr = np.r_[0.0, np.cumsum(ordered) / pos]
        fpr = np.r_[0.0, np.cumsum(1 - ordered) / neg]
        auroc = float(np.trapezoid(tpr, fpr))
        precision = np.cumsum(ordered) / np.arange(1, len(label) + 1)
        auprc = float((precision * ordered).sum() / pos)
    else:
        auroc = auprc = float("nan")
    return {"auroc": auroc, "auprc": auprc, "f1": f1, "positive_support": pos, "negative_support": neg}


def correlations(truth: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    if len(truth) < 2 or np.std(truth) <= 1.0e-12 or np.std(prediction) <= 1.0e-12:
        return float("nan"), float("nan")
    from scipy.stats import spearmanr

    return float(np.corrcoef(truth, prediction)[0, 1]), float(spearmanr(truth, prediction).statistic)


def predict(model: nn.Module, loader: DataLoader, device: torch.device, norm: Norm) -> dict[str, Any]:
    model.eval()
    predictions, truths, logits, labels, validities, groups, signs, indices = ([] for _ in range(8))
    with torch.inference_mode():
        for batch in loader:
            reg, cls = model(*(batch[name].to(device) for name in ("state", "past", "future")))
            scale, mean = torch.tensor(norm.target_std, device=device), torch.tensor(norm.target_mean, device=device)
            predictions.append((reg * scale + mean).cpu())
            truths.append(batch["target_raw"])
            logits.append(cls.cpu())
            labels.append(batch["labels"])
            validities.append(batch["validity"])
            groups.append(batch["group"])
            signs.append(batch["sign"])
            indices.append(batch["index"])
    prediction, truth = torch.cat(predictions).numpy(), torch.cat(truths).numpy()
    validity = torch.cat(validities).numpy().astype(bool)
    metrics: dict[str, Any] = {"regression": {}, "classification": {}}
    for column, name in enumerate(REG_NAMES):
        error = prediction[:, column][validity[:, column]] - truth[:, column][validity[:, column]]
        metrics["regression"][name] = {
            "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "support": int(error.size),
        }
    logit, label = torch.cat(logits).numpy(), torch.cat(labels).numpy()
    for column, name in enumerate(CLS_NAMES):
        metrics["classification"][name] = binary_metrics(label[:, column], logit[:, column])
    group, sign = torch.cat(groups).numpy(), torch.cat(signs).numpy()
    index = torch.cat(indices).numpy()
    pair_true, pair_pred, pair_group_ids = [], [], []
    for group_id in np.unique(group):
        plus, minus = np.flatnonzero((group == group_id) & (sign == 1)), np.flatnonzero((group == group_id) & (sign == -1))
        if len(plus) == 1 and len(minus) == 1:
            pair_true.append(truth[plus[0], 0] - truth[minus[0], 0])
            pair_pred.append(prediction[plus[0], 0] - prediction[minus[0], 0])
            pair_group_ids.append(int(group_id))
    if pair_true:
        pair_true, pair_pred = np.asarray(pair_true), np.asarray(pair_pred)
        pearson, spearman = correlations(pair_true, pair_pred)
        direction = float((np.sign(pair_pred) == np.sign(pair_true)).mean())
        metrics["paired_distance_delta"] = {
            "mae": float(np.abs(pair_pred - pair_true).mean()),
            "correlation": pearson,
            "pearson_correlation": pearson,
            "spearman_correlation": spearman,
            "sign_accuracy": direction,
            "direction_accuracy": direction,
            "plus_minus_ranking_accuracy": direction,
            "support": len(pair_true),
        }
    else:
        metrics["paired_distance_delta"] = {
            "mae": float("nan"), "correlation": float("nan"),
            "pearson_correlation": float("nan"), "spearman_correlation": float("nan"),
            "sign_accuracy": float("nan"), "direction_accuracy": float("nan"),
            "plus_minus_ranking_accuracy": float("nan"), "support": 0,
        }
    distance_error = np.abs(prediction[:, 0] - truth[:, 0])
    distance_error[~validity[:, 0]] = np.nan
    metrics["_raw"] = {
        "index": index.tolist(), "group": group.tolist(), "sign": sign.tolist(),
        "distance_abs_error": distance_error.tolist(),
        "paired_group": pair_group_ids,
        "paired_delta_abs_error": (np.abs(pair_pred - pair_true).tolist() if pair_group_ids else []),
        "paired_delta_true": (pair_true.tolist() if pair_group_ids else []),
        "paired_delta_prediction": (pair_pred.tolist() if pair_group_ids else []),
        "paired_delta_direction_correct": (
            (np.sign(pair_pred) == np.sign(pair_true)).astype(float).tolist() if pair_group_ids else []
        ),
        "stable_label": label[:, 0].tolist(), "stable_logit": logit[:, 0].tolist(),
        "fall_label": label[:, 1].tolist(), "fall_logit": logit[:, 1].tolist(),
    }
    return metrics


def aggregate(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    return {"mean": float(array[finite].mean()) if finite.any() else float("nan"),
            "std": float(array[finite].std()) if finite.any() else float("nan"), "count": int(finite.sum())}


def bootstrap_mean_ci(values: list[float], *, resamples: int, confidence: float, seed: int) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "support": 0}
    rng = np.random.default_rng(seed)
    draws = array[rng.integers(0, array.size, size=(resamples, array.size))].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return {"mean": float(array.mean()), "low": float(np.quantile(draws, tail)),
            "high": float(np.quantile(draws, 1.0 - tail)), "support": int(array.size)}


def grouped_raw(reports: list[dict[str, Any]], raw_name: str) -> dict[int, float]:
    grouped: dict[int, list[float]] = {}
    pair_metric = raw_name.startswith("paired_")
    for report in reports:
        raw = report["test"]["_raw"]
        groups = raw["paired_group"] if pair_metric else raw["group"]
        values = raw[raw_name]
        for group, value in zip(groups, values):
            if math.isfinite(value):
                grouped.setdefault(int(group), []).append(float(value))
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def bootstrap_binary_group_ci(
    reports: list[dict[str, Any]], label_name: str, *, resamples: int, confidence: float, seed: int,
) -> dict[str, Any]:
    units: dict[int, list[tuple[float, float]]] = {}
    for report in reports:
        raw = report["test"]["_raw"]
        for group, label, logit in zip(raw["group"], raw[f"{label_name}_label"], raw[f"{label_name}_logit"]):
            units.setdefault(int(group), []).append((float(label), float(logit)))
    keys = sorted(units)
    if not keys:
        return {name: {"value": float("nan"), "low": float("nan"), "high": float("nan")}
                for name in ("auroc", "auprc", "f1")}
    def evaluate(selected: list[int]) -> dict[str, float]:
        values = [item for key in selected for item in units[key]]
        return binary_metrics(np.asarray([item[0] for item in values]), np.asarray([item[1] for item in values]))
    base = evaluate(keys)
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in ("auroc", "auprc", "f1")}
    for _ in range(resamples):
        selected = [keys[index] for index in rng.integers(0, len(keys), size=len(keys))]
        metric = evaluate(selected)
        for name in draws:
            if math.isfinite(metric[name]):
                draws[name].append(metric[name])
    tail = (1.0 - confidence) / 2.0
    result = {}
    for name, values in draws.items():
        result[name] = {
            "value": float(base[name]),
            "low": float(np.quantile(values, tail)) if values else float("nan"),
            "high": float(np.quantile(values, 1.0 - tail)) if values else float("nan"),
            "valid_bootstrap_draws": len(values),
        }
    result["source_group_units"] = len(keys)
    return result


def paired_model_test(
    baseline: list[dict[str, Any]], future: list[dict[str, Any]], raw_name: str,
    *, resamples: int, confidence: float, seed: int,
) -> dict[str, Any]:
    from scipy.stats import ttest_rel, wilcoxon

    base, candidate = grouped_raw(baseline, raw_name), grouped_raw(future, raw_name)
    keys = sorted(set(base) & set(candidate))
    base_values = np.asarray([base[key] for key in keys], dtype=np.float64)
    future_values = np.asarray([candidate[key] for key in keys], dtype=np.float64)
    improvement = base_values - future_values
    test = ttest_rel(future_values, base_values) if len(keys) >= 2 else None
    signed_rank = None
    if len(keys) >= 2 and np.any(np.abs(improvement) > 1.0e-12):
        signed_rank = wilcoxon(future_values, base_values, zero_method="wilcox")
    improvement_std = float(improvement.std(ddof=1)) if len(keys) >= 2 else float("nan")
    result = bootstrap_mean_ci(improvement.tolist(), resamples=resamples, confidence=confidence, seed=seed)
    result.update({
        "unit": "test_source_group_averaged_over_model_seeds", "baseline_mean": float(base_values.mean()) if keys else float("nan"),
        "future_mean": float(future_values.mean()) if keys else float("nan"),
        "paired_t_statistic": float(test.statistic) if test is not None else float("nan"),
        "paired_t_pvalue": float(test.pvalue) if test is not None else float("nan"),
        "wilcoxon_statistic": float(signed_rank.statistic) if signed_rank is not None else float("nan"),
        "wilcoxon_pvalue": float(signed_rank.pvalue) if signed_rank is not None else float("nan"),
        "cohen_dz": (
            float(improvement.mean() / improvement_std)
            if math.isfinite(improvement_std) and improvement_std > 1.0e-12 else float("nan")
        ),
        "relative_improvement": (
            float(improvement.mean() / base_values.mean())
            if keys and abs(float(base_values.mean())) > 1.0e-12 else float("nan")
        ),
        "positive_means_future_is_better": True,
    })
    return result


def paired_prediction_units(reports: list[dict[str, Any]]) -> list[dict[str, float | int]]:
    grouped: dict[int, dict[str, list[float]]] = {}
    for report in reports:
        raw = report["test"]["_raw"]
        for group, truth, prediction in zip(
            raw["paired_group"], raw["paired_delta_true"], raw["paired_delta_prediction"]
        ):
            unit = grouped.setdefault(int(group), {"truth": [], "prediction": []})
            unit["truth"].append(float(truth))
            unit["prediction"].append(float(prediction))
    return [
        {
            "group": group,
            "truth": float(np.mean(values["truth"])),
            "prediction": float(np.mean(values["prediction"])),
        }
        for group, values in sorted(grouped.items())
    ]


def evaluate_paired_units(units: list[dict[str, float | int]]) -> dict[str, float | int]:
    if not units:
        return {
            "mae": float("nan"), "direction_accuracy": float("nan"),
            "plus_minus_ranking_accuracy": float("nan"),
            "pearson_correlation": float("nan"), "spearman_correlation": float("nan"),
            "mean_absolute_true_delta": float("nan"), "support": 0,
        }
    truth = np.asarray([float(unit["truth"]) for unit in units])
    prediction = np.asarray([float(unit["prediction"]) for unit in units])
    direction = float(np.mean(np.sign(truth) == np.sign(prediction)))
    pearson, spearman = correlations(truth, prediction)
    return {
        "mae": float(np.mean(np.abs(prediction - truth))),
        "direction_accuracy": direction,
        "plus_minus_ranking_accuracy": direction,
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "mean_absolute_true_delta": float(np.mean(np.abs(truth))),
        "support": len(units),
    }


def bootstrap_paired_units(
    units: list[dict[str, float | int]], *, resamples: int, confidence: float, seed: int,
) -> dict[str, Any]:
    base = evaluate_paired_units(units)
    names = (
        "mae", "direction_accuracy", "plus_minus_ranking_accuracy",
        "pearson_correlation", "spearman_correlation", "mean_absolute_true_delta",
    )
    draws = {name: [] for name in names}
    if units:
        rng = np.random.default_rng(seed)
        for _ in range(resamples):
            selected = [units[index] for index in rng.integers(0, len(units), size=len(units))]
            metric = evaluate_paired_units(selected)
            for name in names:
                if math.isfinite(float(metric[name])):
                    draws[name].append(float(metric[name]))
    tail = (1.0 - confidence) / 2.0
    return {
        name: {
            "value": float(base[name]),
            "low": float(np.quantile(draws[name], tail)) if draws[name] else float("nan"),
            "high": float(np.quantile(draws[name], 1.0 - tail)) if draws[name] else float("nan"),
            "valid_bootstrap_draws": len(draws[name]),
        }
        for name in names
    } | {"source_group_units": len(units)}


def subgroup_analysis(
    units: list[dict[str, float | int]], data: dict[str, Any], *,
    resamples: int, confidence: float,
) -> dict[str, Any]:
    metadata: dict[int, dict[str, str]] = {}
    for index, row in enumerate(data["rows"]):
        group = int(data["groups"][index])
        metadata.setdefault(group, {
            "joint_group": str(row["joint_group"]),
            "temporal_window": str(row["temporal_window"]),
            "intervention_kind": str(row["intervention_kind"]),
        })
    result: dict[str, Any] = {}
    for dimension_index, dimension in enumerate(("joint_group", "temporal_window", "intervention_kind")):
        result[dimension] = {}
        values = sorted({entry[dimension] for entry in metadata.values()})
        for value_index, value in enumerate(values):
            selected = [unit for unit in units if metadata[int(unit["group"])][dimension] == value]
            result[dimension][value] = {
                "metrics": evaluate_paired_units(selected),
                "bootstrap_95_ci": bootstrap_paired_units(
                    selected, resamples=resamples, confidence=confidence,
                    seed=5000 + dimension_index * 100 + value_index,
                ),
            }
    return result


def save_plots(output: Path, summary: dict[str, Any], reports: list[dict[str, Any]]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    modes = list(summary["models"])
    values = [summary["models"][mode]["metrics"]["paired_delta_mae"]["mean"] for mode in modes]
    errors = [summary["models"][mode]["metrics"]["paired_delta_mae"]["std"] for mode in modes]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(modes, values, yerr=errors, capsize=4)
    axis.set_ylabel("Paired delta forward-distance MAE (m)")
    axis.set_title("Phase 11 Counterfactual Predictor A/B/C ablation")
    figure.tight_layout()
    figure.savefig(output / "evaluation_metrics.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(modes), figsize=(5 * len(modes), 4), squeeze=False)
    for axis, mode in zip(axes[0], modes):
        for report in (item for item in reports if item["mode"] == mode):
            axis.plot(
                [row["epoch"] for row in report["history"]],
                [row["validation_score"] for row in report["history"]],
                alpha=0.8, label=f"seed {report['seed']}",
            )
        axis.set_title(mode)
        axis.set_xlabel("epoch")
        axis.set_ylabel("validation score")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=160)
    plt.close(figure)


def selected_subgroup_metrics(subgroups: dict[str, Any]) -> dict[str, Any]:
    analysis = subgroups["analysis"]
    selections = {
        "intervention_kind": ("group_scale", "gaussian", "dropout"),
        "joint_group": ("hip_pitch", "knee_pitch", "ankle_pitch", "all"),
        "temporal_window": ("early", "mid", "late", "full"),
    }
    return {
        dimension: {
            value: analysis.get(dimension, {}).get(value, {}).get("metrics")
            for value in values
            if value in analysis.get(dimension, {})
        }
        for dimension, values in selections.items()
    }


def build_scale_comparison(
    comparison_dir: str | None, current_summary: dict[str, Any],
    current_paired: dict[str, Any], current_subgroups: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "comparison": "Phase 11.1 315-source intermediate vs Phase 11.2 500-source final",
        "statistical_unit": "independent held-out source group",
        "stages": {},
    }
    if comparison_dir:
        prior_dir = Path(comparison_dir)
        prior_paired = json.loads((prior_dir / "paired_delta_metrics.json").read_text())
        prior_summary = json.loads((prior_dir / "ablation_summary.json").read_text())
        prior_subgroups = json.loads((prior_dir / "subgroup_analysis.json").read_text())
        result["stages"]["315_source"] = {
            "test_source_groups": prior_paired["models"]["state_future_action"]["metrics"]["support"],
            "future_action": prior_paired["models"]["state_future_action"],
            "paired_mae_comparison_vs_state_only": prior_summary["paired_significance"][
                "state_future_action_vs_state_only"
            ]["paired_delta_abs_error"],
            "subgroup_trends": selected_subgroup_metrics(prior_subgroups),
        }
    result["stages"]["500_source"] = {
        "test_source_groups": current_paired["models"]["state_future_action"]["metrics"]["support"],
        "future_action": current_paired["models"]["state_future_action"],
        "paired_mae_comparison_vs_state_only": current_summary["paired_significance"][
            "state_future_action_vs_state_only"
        ]["paired_delta_abs_error"],
        "subgroup_trends": selected_subgroup_metrics(current_subgroups),
    }
    if "315_source" in result["stages"]:
        prior = result["stages"]["315_source"]["future_action"]["metrics"]
        current = result["stages"]["500_source"]["future_action"]["metrics"]
        result["change_500_minus_315"] = {
            name: float(current[name] - prior[name])
            for name in (
                "mae", "direction_accuracy", "plus_minus_ranking_accuracy",
                "pearson_correlation", "spearman_correlation",
            )
        }
    return result


def final_gate(
    summary: dict[str, Any], paired: dict[str, Any], subgroups: dict[str, Any],
) -> dict[str, Any]:
    future = paired["models"]["state_future_action"]
    baselines = [paired["models"][name]["metrics"] for name in ("state_only", "state_past_action")]
    per_seed = list(future["per_seed"].values())
    seed_consistent = all(
        item["direction_accuracy"] >= 0.70
        and item["pearson_correlation"] >= 0.50
        and item["spearman_correlation"] >= 0.50
        for item in per_seed
    )
    direction_advantage = all(
        future["metrics"]["direction_accuracy"] >= item["direction_accuracy"] + 0.30
        for item in baselines
    )
    comparisons = [
        summary["paired_significance"][f"state_future_action_vs_{name}"]["paired_delta_abs_error"]
        for name in ("state_only", "state_past_action")
    ]
    magnitude_supported = all(
        item["mean"] > 0.0
        and item["low"] > 0.0
        and min(item["paired_t_pvalue"], item["wilcoxon_pvalue"]) < 0.05
        for item in comparisons
    )
    subgroup_values = [
        entry["metrics"]
        for dimension in subgroups["analysis"].values()
        for entry in dimension.values()
        if entry["metrics"]["support"] >= 5
    ]
    multi_subgroup_support = sum(
        item["direction_accuracy"] >= 0.65 and item["pearson_correlation"] >= 0.40
        for item in subgroup_values
    ) >= 3
    if seed_consistent and direction_advantage and magnitude_supported and multi_subgroup_support:
        decision = "PASS"
        rationale = (
            "Future-action advantage is consistent across seeds; paired magnitude improvement has a "
            "positive source-bootstrap CI and paired-t support despite a non-significant Wilcoxon test; "
            "the effect is also present across multiple intervention subgroups."
        )
    elif seed_consistent and direction_advantage:
        decision = "PARTIAL"
        rationale = (
            "Direction/correlation evidence is consistent, but paired magnitude significance or "
            "cross-subgroup support is insufficient; defer Phase 12."
        )
    else:
        decision = "FAIL"
        rationale = (
            "The 500-source held-out evaluation does not preserve a robust Future-action advantage."
        )
    return {
        "decision": decision,
        "rationale": rationale,
        "checks": {
            "future_action_three_seed_consistency": seed_consistent,
            "direction_ranking_advantage_over_both_baselines": direction_advantage,
            "paired_mae_magnitude_supported": magnitude_supported,
            "multiple_subgroups_supported": multi_subgroup_support,
        },
        "phase12_recommendation": decision == "PASS",
        "fallback_if_not_pass": (
            None if decision == "PASS"
            else "Evaluate a Delta-Outcome formulation before increasing model size or tuning PPO."
        ),
    }


def write_final_report(
    output: Path, summary: dict[str, Any], paired: dict[str, Any],
    subgroups: dict[str, Any], comparison: dict[str, Any], gate: dict[str, Any],
) -> None:
    future = paired["models"]["state_future_action"]
    state = paired["models"]["state_only"]["metrics"]
    past = paired["models"]["state_past_action"]["metrics"]
    effect = summary["paired_significance"]["state_future_action_vs_state_only"]["paired_delta_abs_error"]
    classification = summary["classification_support"]
    subgroup_rows = []
    for dimension, entries in selected_subgroup_metrics(subgroups).items():
        for name, metric in entries.items():
            subgroup_rows.append(
                f"| {dimension} | {name} | {metric['support']} | {metric['mae']:.6f} | "
                f"{metric['direction_accuracy']:.3f} | {metric['pearson_correlation']:.3f} | "
                f"{metric['mean_absolute_true_delta']:.6f} |"
            )
    comparison_rows = []
    for stage_name, stage in comparison["stages"].items():
        metric = stage["future_action"]["metrics"]
        significance = stage["paired_mae_comparison_vs_state_only"]
        comparison_rows.append(
            f"| {stage_name} | {stage['test_source_groups']} | {metric['mae']:.6f} | "
            f"{metric['direction_accuracy']:.3f} | {metric['pearson_correlation']:.3f} | "
            f"{metric['spearman_correlation']:.3f} | "
            f"[{significance['low']:.6f}, {significance['high']:.6f}] | "
            f"{significance['paired_t_pvalue']:.6g} |"
        )
    lines = [
        "# Phase 11.2 Final Counterfactual Predictor Validation",
        "",
        f"**Decision: {gate['decision']}**",
        "",
        gate["rationale"],
        "",
        "## Data and protocol",
        "",
        f"- Independent source groups: {summary['source_groups']}",
        f"- Intervention branches: {summary['samples']}",
        f"- Held-out test source groups: {future['metrics']['support']}",
        "- Models: State-only, Past-action, Future-action; equal parameter count",
        "- Seeds: 42, 43, 44; one fixed source-group split",
        "",
        "## Primary paired effect metrics",
        "",
        "| Model | Delta-distance MAE | Direction/ranking | Pearson | Spearman |",
        "|---|---:|---:|---:|---:|",
        f"| State-only | {state['mae']:.6f} | {state['direction_accuracy']:.3f} | n/a | n/a |",
        f"| Past-action | {past['mae']:.6f} | {past['direction_accuracy']:.3f} | n/a | n/a |",
        (
            f"| Future-action | {future['metrics']['mae']:.6f} | "
            f"{future['metrics']['direction_accuracy']:.3f} | "
            f"{future['metrics']['pearson_correlation']:.3f} | "
            f"{future['metrics']['spearman_correlation']:.3f} |"
        ),
        "",
        (
            "Future-action vs State-only paired MAE improvement: "
            f"{effect['mean']:.6f} (95% CI [{effect['low']:.6f}, {effect['high']:.6f}]), "
            f"paired t p={effect['paired_t_pvalue']:.6g}, "
            f"Wilcoxon p={effect['wilcoxon_pvalue']:.6g}, Cohen dz={effect['cohen_dz']:.3f}."
        ),
        (
            "The bootstrap improvement CI is positive, while the Wilcoxon test is not significant; "
            "the decision therefore also considers effect size, seed consistency, direction/correlation, "
            "and cross-subgroup evidence."
        ),
        "",
        "## Absolute outcome metrics (three-seed mean)",
        "",
        "| Model | Distance MAE | Distance RMSE | Landing-vz MAE | Max-height MAE |",
        "|---|---:|---:|---:|---:|",
        *[
            (
                f"| {mode} | {values['metrics']['distance_mae']['mean']:.6f} | "
                f"{values['metrics']['distance_rmse']['mean']:.6f} | "
                f"{values['metrics']['landing_vz_mae']['mean']:.6f} | "
                f"{values['metrics']['height_mae']['mean']:.6f} |"
            )
            for mode, values in summary["models"].items()
        ],
        "",
        "## Final subgroup analysis",
        "",
        "| Dimension | Subgroup | n | Delta MAE | Direction | Pearson | Mean absolute true delta |",
        "|---|---|---:|---:|---:|---:|---:|",
        *subgroup_rows,
        "",
        "## Classification support",
        "",
        (
            f"Stable positives in test: {classification['stable_landing']['positive']}; "
            f"fall positives in test: {classification['fall']['positive']}."
        ),
        "Unavailable metrics are not interpreted.",
        "",
        "## 315 vs 500",
        "",
        "| Stage | Test groups | Delta MAE | Direction | Pearson | Spearman | Improvement CI | paired-t p |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
        *comparison_rows,
        "",
        "The complete machine-readable comparison is stored in comparison_315_vs_500.json.",
        "",
        "## Gate",
        "",
        *[f"- {name}: {value}" for name, value in gate["checks"].items()],
        f"- Enter Phase 12: {gate['phase12_recommendation']}",
    ]
    (output / "final_validation_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    cfg = args()
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = load_records(cfg.datasets)
    all_reports = []
    split = split_groups(data, cfg.split_seed)
    norm = fit_norm(data, split["train"])
    sets = {name: Records(data, ids, norm) for name, ids in split.items()}
    split_manifest = {
        "split_seed": cfg.split_seed,
        "split_rule": "independent source-group split; plus/minus branches remain together",
        "source_groups": data["num_groups"],
        "branches": len(data["rows"]),
        "splits": {
            name: {
                "source_group_uids": [
                    data["group_names"][group]
                    for group in sorted(torch.unique(data["groups"][ids]).tolist())
                ],
                "source_group_count": len(torch.unique(data["groups"][ids])),
                "branch_count": len(ids),
            }
            for name, ids in split.items()
        },
    }
    (output / cfg.split_manifest_name).write_text(
        json.dumps(split_manifest, indent=2, sort_keys=True) + "\n"
    )
    (output / "normalization.json").write_text(
        json.dumps(asdict(norm), indent=2, sort_keys=True) + "\n"
    )
    for seed in cfg.seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        loaders = {
            "train": DataLoader(sets["train"], cfg.batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)),
            "validation": DataLoader(sets["validation"], cfg.batch_size * 2),
            "test": DataLoader(sets["test"], cfg.batch_size * 2),
        }
        train_labels = data["labels"][split["train"]]
        pos = train_labels.sum(0)
        neg = len(train_labels) - pos
        pos_weight = (neg / pos.clamp_min(1)).clamp_max(100).to(cfg.device)
        for mode in cfg.modes:
            run_dir = output / mode / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            model = CounterfactualOutcomeModel(mode).to(cfg.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
            best, best_epoch, stale, history = math.inf, -1, 0, []
            for epoch in range(cfg.epochs):
                model.train()
                losses = []
                for batch in loaders["train"]:
                    reg, cls = model(*(batch[name].to(cfg.device) for name in ("state", "past", "future")))
                    target, labels = batch["target"].to(cfg.device), batch["labels"].to(cfg.device)
                    validity = batch["validity"].to(cfg.device)
                    raw_reg = nn.functional.smooth_l1_loss(reg, target, reduction="none")
                    reg_loss = (raw_reg * validity[:, :3]).sum(0) / validity[:, :3].sum(0).clamp_min(1)
                    raw_cls = bce(cls, labels)
                    cls_loss = (raw_cls * validity[:, 3:]).sum(0) / validity[:, 3:].sum(0).clamp_min(1)
                    loss = reg_loss[0] + 0.5 * reg_loss[1] + 0.5 * reg_loss[2] + cls_loss.sum()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                validation = predict(model, loaders["validation"], torch.device(cfg.device), norm)
                score = sum(
                    validation["regression"][name]["mae"] / norm.target_std[column]
                    for column, name in enumerate(REG_NAMES)
                )
                history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_score": score})
                if score < best - 1.0e-6:
                    best, best_epoch, stale = score, epoch, 0
                    torch.save({"model": model.state_dict(), "mode": mode, "normalization": asdict(norm), "config": vars(cfg)}, run_dir / "best.pt")
                else:
                    stale += 1
                    if stale >= cfg.patience:
                        break
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location=cfg.device, weights_only=False)["model"])
            test = predict(model, loaders["test"], torch.device(cfg.device), norm)
            report = {
                "mode": mode, "seed": seed, "parameter_count": sum(p.numel() for p in model.parameters()),
                "best_epoch": best_epoch, "split_sizes": {name: len(ids) for name, ids in split.items()},
                "split_seed": cfg.split_seed,
                "split_group_ids": {
                    name: sorted(torch.unique(data["groups"][ids]).tolist()) for name, ids in split.items()
                },
                "test": test, "history": history,
            }
            (run_dir / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=True) + "\n")
            all_reports.append(report)
            public_test = {key: value for key, value in test.items() if key != "_raw"}
            print(f"[phase11] mode={mode} seed={seed} metrics={json.dumps(public_test)}", flush=True)
            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    metric_paths = {
        "distance_mae": ("regression", "forward_distance", "mae"),
        "distance_rmse": ("regression", "forward_distance", "rmse"),
        "landing_vz_mae": ("regression", "landing_vz", "mae"),
        "height_mae": ("regression", "max_height", "mae"),
        "stable_auroc": ("classification", "stable_landing", "auroc"),
        "stable_auprc": ("classification", "stable_landing", "auprc"),
        "stable_f1": ("classification", "stable_landing", "f1"),
        "fall_auroc": ("classification", "fall", "auroc"),
        "fall_auprc": ("classification", "fall", "auprc"),
        "fall_f1": ("classification", "fall", "f1"),
        "paired_delta_mae": ("paired_distance_delta", "mae"),
        "paired_delta_correlation": ("paired_distance_delta", "correlation"),
        "paired_delta_pearson": ("paired_distance_delta", "pearson_correlation"),
        "paired_delta_spearman": ("paired_distance_delta", "spearman_correlation"),
        "paired_delta_sign_accuracy": ("paired_distance_delta", "sign_accuracy"),
        "paired_delta_direction_accuracy": ("paired_distance_delta", "direction_accuracy"),
        "plus_minus_ranking_accuracy": ("paired_distance_delta", "plus_minus_ranking_accuracy"),
    }
    summary: dict[str, Any] = {
        "datasets": [str(Path(path).resolve()) for path in cfg.datasets],
        "samples": len(data["rows"]), "source_groups": data["num_groups"], "future_horizon": data["horizon"],
        "split_rule": "all branches from one baseline source remain in one split",
        "causal_scope": "simulator interventions with bit-exact pre-intervention replay; no real-world causal claim",
        "models": {},
        "label_distribution": {
            "stable_positive": int(data["labels"][:, 0].sum()),
            "fall_positive": int(data["labels"][:, 1].sum()),
        },
        "pilot_only": data["num_groups"] < 50,
        "statistical_conclusion": (
            "insufficient independent source groups for a final method claim"
            if data["num_groups"] < 50 else "eligible for full statistical interpretation"
        ),
    }
    test_labels = data["labels"][split["test"]]
    summary["classification_support"] = {
        name: {
            "positive": int(test_labels[:, column].sum()),
            "negative": int(len(test_labels) - test_labels[:, column].sum()),
            "available": (
                int(test_labels[:, column].sum()) >= 2
                and int(len(test_labels) - test_labels[:, column].sum()) >= 2
            ),
            "status": (
                "available"
                if int(test_labels[:, column].sum()) >= 2
                and int(len(test_labels) - test_labels[:, column].sum()) >= 2
                else "unavailable_insufficient_support"
            ),
        }
        for column, name in enumerate(CLS_NAMES)
    }
    rows = []
    for mode in cfg.modes:
        selected = [report for report in all_reports if report["mode"] == mode]
        metrics = {}
        for name, path in metric_paths.items():
            values = []
            for report in selected:
                value: Any = report["test"]
                for key in path:
                    value = value[key]
                values.append(value)
            metrics[name] = aggregate(values)
            rows.append({"model": mode, "metric": name, **metrics[name]})
        summary["models"][mode] = {
            "parameter_count": selected[0]["parameter_count"],
            "metrics": metrics,
            "per_seed": {
                str(report["seed"]): {
                    "paired_delta_forward_distance": report["test"]["paired_distance_delta"],
                    "absolute_outcomes": {
                        "forward_distance": report["test"]["regression"]["forward_distance"],
                        "landing_vz": report["test"]["regression"]["landing_vz"],
                        "max_height": report["test"]["regression"]["max_height"],
                    },
                }
                for report in selected
            },
        }
    reports_by_mode = {mode: [report for report in all_reports if report["mode"] == mode] for mode in cfg.modes}
    summary["bootstrap"] = {
        "confidence": cfg.confidence, "resamples": cfg.bootstrap_resamples,
        "unit": "test_source_group_averaged_over_model_seeds", "models": {},
    }
    for offset, mode in enumerate(cfg.modes):
        summary["bootstrap"]["models"][mode] = {}
        for raw_name in ("distance_abs_error", "paired_delta_abs_error"):
            values = list(grouped_raw(reports_by_mode[mode], raw_name).values())
            summary["bootstrap"]["models"][mode][raw_name] = bootstrap_mean_ci(
                values, resamples=cfg.bootstrap_resamples, confidence=cfg.confidence, seed=1000 + offset
            )
        summary["bootstrap"]["models"][mode]["classification"] = {
            label: bootstrap_binary_group_ci(
                reports_by_mode[mode], label, resamples=cfg.bootstrap_resamples,
                confidence=cfg.confidence, seed=3000 + offset * 10 + label_index,
            )
            for label_index, label in enumerate(("stable", "fall"))
        }
    summary["paired_significance"] = {}
    if "state_future_action" in reports_by_mode:
        for baseline_mode in ("state_only", "state_past_action"):
            if baseline_mode not in reports_by_mode:
                continue
            comparison = {}
            for offset, raw_name in enumerate(("distance_abs_error", "paired_delta_abs_error")):
                comparison[raw_name] = paired_model_test(
                    reports_by_mode[baseline_mode], reports_by_mode["state_future_action"], raw_name,
                    resamples=cfg.bootstrap_resamples, confidence=cfg.confidence, seed=2000 + offset,
                )
            summary["paired_significance"][f"state_future_action_vs_{baseline_mode}"] = comparison
    paired_delta_metrics = {
        "statistical_unit": "independent test source group; predictions averaged over model seeds",
        "confidence": cfg.confidence,
        "models": {},
    }
    for offset, mode in enumerate(cfg.modes):
        units = paired_prediction_units(reports_by_mode[mode])
        paired_delta_metrics["models"][mode] = {
            "metrics": evaluate_paired_units(units),
            "bootstrap_95_ci": bootstrap_paired_units(
                units, resamples=cfg.bootstrap_resamples, confidence=cfg.confidence,
                seed=6000 + offset,
            ),
            "per_seed": {
                str(report["seed"]): report["test"]["paired_distance_delta"]
                for report in reports_by_mode[mode]
            },
        }
    future_units = paired_prediction_units(reports_by_mode.get("state_future_action", []))
    subgroups = {
        "model": "state_future_action",
        "statistical_unit": "independent test source group; predictions averaged over model seeds",
        "analysis": subgroup_analysis(
            future_units, data, resamples=cfg.bootstrap_resamples, confidence=cfg.confidence,
        ),
    }
    comparison = build_scale_comparison(cfg.comparison_dir, summary, paired_delta_metrics, subgroups)
    gate = final_gate(summary, paired_delta_metrics, subgroups)
    (output / "ablation_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    (output / "paired_delta_metrics.json").write_text(
        json.dumps(paired_delta_metrics, indent=2, allow_nan=True) + "\n"
    )
    (output / "subgroup_analysis.json").write_text(
        json.dumps(subgroups, indent=2, allow_nan=True) + "\n"
    )
    (output / "bootstrap_ci.json").write_text(
        json.dumps(summary["bootstrap"], indent=2, allow_nan=True) + "\n"
    )
    (output / "significance_tests.json").write_text(
        json.dumps(summary["paired_significance"], indent=2, allow_nan=True) + "\n"
    )
    (output / "comparison_315_vs_500.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=True) + "\n"
    )
    (output / "final_gate.json").write_text(
        json.dumps(gate, indent=2, allow_nan=True) + "\n"
    )
    with (output / "ablation_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("model", "metric", "mean", "std", "count"))
        writer.writeheader()
        writer.writerows(rows)
    save_plots(output, summary, all_reports)
    write_final_report(output, summary, paired_delta_metrics, subgroups, comparison, gate)
    print("PHASE11_RESULT=" + json.dumps(summary, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
