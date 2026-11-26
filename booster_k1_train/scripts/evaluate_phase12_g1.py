#!/usr/bin/env python3
"""Formal source-group evaluation for Phase 12-G.1 Delta-Outcome models."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts/train_phase12_g_delta_predictor.py"
PREREG = ROOT / "outputs/phase12_g_delta_dataset/formal_100_preregistered_gate.json"
TARGETS = (0.03, 0.05, 0.07)


def load_module():
    spec = importlib.util.spec_from_file_location("phase12_g_trainer", TRAINER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def finite_corr(fn, x, y):
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(fn(x, y).statistic)


def mean_finite(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def bootstrap_ci(values, draws, seed):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"value": None, "low": None, "high": None, "groups": 0}
    rng = np.random.default_rng(seed)
    estimates = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return {
        "value": float(values.mean()),
        "low": float(np.quantile(estimates, 0.025)),
        "high": float(np.quantile(estimates, 0.975)),
        "groups": int(len(values)),
    }


def ece(labels, scores, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(labels)
    result = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (scores >= lo) & (scores < hi if hi < 1.0 else scores <= hi)
        if mask.any():
            result += mask.mean() * abs(scores[mask].mean() - labels[mask].mean())
    return float(result) if total else float("nan")



def precision_score(labels, pred, zero_division=0):
    labels = np.asarray(labels).astype(bool); pred = np.asarray(pred).astype(bool)
    denom = np.sum(pred)
    return float(np.sum(labels & pred) / denom) if denom else float(zero_division)

def recall_score(labels, pred, zero_division=0):
    labels = np.asarray(labels).astype(bool); pred = np.asarray(pred).astype(bool)
    denom = np.sum(labels)
    return float(np.sum(labels & pred) / denom) if denom else float(zero_division)

def f1_score(labels, pred, zero_division=0):
    precision = precision_score(labels, pred); recall = recall_score(labels, pred)
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

def roc_auc_score(labels, scores):
    labels = np.asarray(labels).astype(bool); scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="stable"); ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]; start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]: end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end); start = end
    positives = int(labels.sum()); negatives = len(labels) - positives
    if not positives or not negatives: raise ValueError("AUROC requires both labels")
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))

def average_precision_score(labels, scores):
    labels = np.asarray(labels).astype(bool); scores = np.asarray(scores, dtype=float)
    if not labels.any(): raise ValueError("AUPRC requires positives")
    ordered = labels[np.argsort(-scores, kind="stable")]; tp = np.cumsum(ordered)
    return float(np.sum((tp / np.arange(1, len(labels) + 1))[ordered]) / labels.sum())

def normalize_and_predict(module, data, indices, checkpoint, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    norm = module.Norm(**saved["norm"])
    model = module.DeltaOutcomePredictor().to(device)
    model.load_state_dict(saved["model"])
    model.eval()

    def tensor(values, shape):
        return torch.tensor(values, device=device).reshape(shape)

    ids = torch.tensor(indices, dtype=torch.long)
    state = data["state"][ids].to(device)
    nominal = data["nominal"][ids].to(device)
    delta = data["delta"][ids].to(device)
    params = data["params"][ids].to(device)
    state = (state - tensor(norm.state_mean, (1, -1))) / tensor(norm.state_std, (1, -1))
    nominal = (nominal - tensor(norm.nominal_mean, (1, 1, -1))) / tensor(norm.nominal_std, (1, 1, -1))
    delta = (delta - tensor(norm.delta_mean, (1, 1, 1, -1))) / tensor(norm.delta_std, (1, 1, 1, -1))
    params = (params - tensor(norm.param_mean, (1, 1, -1))) / tensor(norm.param_std, (1, 1, -1))
    with torch.inference_mode():
        prediction, safety_logit = model(state, nominal, delta, params)
    target_mean = tensor(norm.target_mean, (1, 1, -1))
    target_std = tensor(norm.target_std, (1, 1, -1))
    return (prediction * target_std + target_mean).cpu().numpy(), torch.sigmoid(safety_logit).cpu().numpy()


def evaluate_seed(data, ids, prediction, safe_score):
    truth = data["target"][ids].numpy()
    valid = data["valid"][ids].numpy()
    safe = data["safe"][ids].numpy().astype(bool)
    baseline = data["baseline_distance"][ids].numpy()[:, 0]
    params = data["params"][ids].numpy()
    candidates = data["candidate_names"]
    groups = [data["groups"][i] for i in ids]
    per_group = []
    target_rows = {str(x): [] for x in TARGETS}

    for gi, uid in enumerate(groups):
        mask = valid[gi, :, 0]
        p = prediction[gi, mask, 0]
        t = truth[gi, mask, 0]
        mae = float(np.mean(np.abs(p - t)))
        nonzero = np.abs(t) > 1e-5
        sign = float(np.mean(np.sign(p[nonzero]) == np.sign(t[nonzero]))) if nonzero.any() else float("nan")
        pearson = finite_corr(pearsonr, p[nonzero], t[nonzero])
        spearman = finite_corr(spearmanr, p[nonzero], t[nonzero])
        upper = np.triu(np.ones((len(p), len(p)), dtype=bool), 1)
        true_delta = t[:, None] - t[None, :]
        pred_delta = p[:, None] - p[None, :]
        pair_mask = upper & (np.abs(true_delta) > 1e-5)
        ranking = float(np.mean(np.sign(pred_delta[pair_mask]) == np.sign(true_delta[pair_mask])))
        per_group.append({"uid": uid, "mae": mae, "sign": sign, "pearson": pearson, "spearman": spearman, "ranking": ranking})

        pred_safe = safe_score[gi] >= 0.5
        allowed = np.flatnonzero(pred_safe)
        if not len(allowed):
            allowed = np.asarray([int(np.argmax(safe_score[gi]))])
        true_safe = np.flatnonzero(safe[gi])
        if not len(true_safe):
            true_safe = np.arange(len(candidates))
        for goal in TARGETS:
            pred_error = np.abs(baseline[gi] + prediction[gi, :, 0] - goal)
            true_error = np.abs(baseline[gi] + truth[gi, :, 0] - goal)
            ranked = allowed[np.argsort(pred_error[allowed])]
            chosen = int(ranked[0])
            oracle = int(true_safe[np.argmin(true_error[true_safe])])
            target_rows[str(goal)].append({
                "uid": uid,
                "chosen": candidates[chosen],
                "oracle": candidates[oracle],
                "actual_error": float(true_error[chosen]),
                "oracle_error": float(true_error[oracle]),
                "oracle_regret": float(true_error[chosen] - true_error[oracle]),
                "top1": bool(chosen == oracle),
                "top3": bool(oracle in ranked[:3]),
                "selected_alpha_hip": float(params[gi, chosen, 0]),
                "selected_alpha_knee": float(params[gi, chosen, 1]),
            })

    flat_label = safe.reshape(-1).astype(int)
    flat_score = safe_score.reshape(-1)
    flat_pred = flat_score >= 0.5
    hip = params[:, :, 0]
    boundary = (hip >= 0.48 - 1e-6) & (hip <= 0.53 + 1e-6)

    def safety_metrics(mask):
        label = flat_label[mask.reshape(-1)]
        score = flat_score[mask.reshape(-1)]
        pred = score >= 0.5
        both = len(np.unique(label)) == 2
        return {
            "support": int(len(label)),
            "safe_support": int(label.sum()),
            "unsafe_support": int((1 - label).sum()),
            "accuracy": float(np.mean(pred == label)) if len(label) else None,
            "safe_precision": float(precision_score(label, pred, zero_division=0)) if len(label) else None,
            "safe_recall": float(recall_score(label, pred, zero_division=0)) if len(label) else None,
            "unsafe_recall": float(recall_score(1 - label, 1 - pred, zero_division=0)) if len(label) else None,
            "f1": float(f1_score(label, pred, zero_division=0)) if len(label) else None,
            "auroc": float(roc_auc_score(label, score)) if both else None,
            "auprc": float(average_precision_score(label, score)) if label.sum() else None,
            "brier": float(np.mean((score - label) ** 2)) if len(label) else None,
            "ece_10_bin": ece(label, score),
        }

    return {
        "per_source": per_group,
        "action_effect": {k: mean_finite([x[k] for x in per_group]) for k in ("mae", "sign", "pearson", "spearman", "ranking")},
        "target_ranking": {
            goal: {
                "oracle_regret": float(np.mean([x["oracle_regret"] for x in rows])),
                "top1_recall": float(np.mean([x["top1"] for x in rows])),
                "top3_recall": float(np.mean([x["top3"] for x in rows])),
                "selected_alpha_hip_mean": float(np.mean([x["selected_alpha_hip"] for x in rows])),
                "selected_alpha_knee_mean": float(np.mean([x["selected_alpha_knee"] for x in rows])),
                "per_source": rows,
            } for goal, rows in target_rows.items()
        },
        "safety": safety_metrics(np.ones_like(safe, dtype=bool)),
        "boundary_safety": safety_metrics(boundary),
    }


def aggregate(seed_reports, draws, seed):
    result = {"action_effect": {}, "target_ranking": {}, "safety": {}, "boundary_safety": {}}
    for key in ("mae", "sign", "pearson", "spearman", "ranking"):
        seed_values = [x["action_effect"][key] for x in seed_reports]
        source_values = np.mean([[y[key] for y in x["per_source"]] for x in seed_reports], axis=0)
        result["action_effect"][key] = {
            "seed_mean": mean_finite(seed_values),
            "seed_std": float(np.nanstd(seed_values)),
            "source_bootstrap_95_ci": bootstrap_ci(source_values, draws, seed),
        }
    for goal in map(str, TARGETS):
        result["target_ranking"][goal] = {}
        for key in ("oracle_regret", "top1_recall", "top3_recall", "selected_alpha_hip_mean", "selected_alpha_knee_mean"):
            values = [x["target_ranking"][goal][key] for x in seed_reports]
            result["target_ranking"][goal][key] = {"seed_mean": mean_finite(values), "seed_std": float(np.nanstd(values))}
    for section in ("safety", "boundary_safety"):
        for key in ("support", "safe_support", "unsafe_support", "accuracy", "safe_precision", "safe_recall", "unsafe_recall", "f1", "auroc", "auprc", "brier", "ece_10_bin"):
            values = [x[section].get(key) for x in seed_reports if x[section].get(key) is not None]
            result[section][key] = {"seed_mean": mean_finite(values), "seed_std": float(np.nanstd(values))} if values else None
    hips = [result["target_ranking"][str(goal)]["selected_alpha_hip_mean"]["seed_mean"] for goal in TARGETS]
    result["target_ranking"]["selected_hip_monotonic_across_targets"] = bool(hips[0] <= hips[1] <= hips[2])
    return result


def decide(summary, prereg, test_groups):
    gate = prereg["gate"]
    action = summary["action_effect"]
    target = summary["target_ranking"]
    boundary = summary["boundary_safety"]
    checks = {
        "test_source_support": test_groups >= gate["test_source_groups_min"],
        "mean_delta_mae": action["mae"]["seed_mean"] <= gate["three_seed_delta_distance_mae_mean_max_m"],
        "mean_sign": action["sign"]["seed_mean"] >= gate["three_seed_sign_accuracy_mean_min"],
        "mean_ranking": action["ranking"]["seed_mean"] >= gate["three_seed_pairwise_ranking_mean_min"],
        "mean_pearson": action["pearson"]["seed_mean"] >= gate["pearson_mean_min"],
        "mean_spearman": action["spearman"]["seed_mean"] >= gate["spearman_mean_min"],
        "all_target_top3": all(target[str(x)]["top3_recall"]["seed_mean"] >= gate["target_top3_recall_mean_min"] for x in TARGETS),
        "all_target_regret": all(target[str(x)]["oracle_regret"]["seed_mean"] <= gate["target_oracle_regret_mean_max_m"] for x in TARGETS),
        "boundary_unsafe_support": boundary["unsafe_support"]["seed_mean"] >= gate["boundary_unsafe_test_support_min"],
        "boundary_auroc": boundary["auroc"] is not None and boundary["auroc"]["seed_mean"] >= gate["boundary_safety_auroc_mean_min"],
        "boundary_unsafe_recall": boundary["unsafe_recall"] is not None and boundary["unsafe_recall"]["seed_mean"] >= gate["boundary_unsafe_recall_mean_min"],
    }
    return ("PASS" if all(checks.values()) else "PARTIAL"), checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--training_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=12012)
    args = parser.parse_args()
    module = load_module()
    data = module.load_data([args.dataset])
    split = json.loads((Path(args.training_dir) / "split_manifest.json").read_text())
    index = {uid: i for i, uid in enumerate(data["groups"])}
    test_ids = [index[x] for x in split["test"]]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_reports = []
    for seed in (42, 43, 44):
        prediction, safe_score = normalize_and_predict(module, data, test_ids, Path(args.training_dir) / f"seed_{seed}/best.pt", device)
        report = evaluate_seed(data, test_ids, prediction, safe_score)
        report["seed"] = seed
        seed_reports.append(report)
    summary = aggregate(seed_reports, args.bootstrap_samples, args.seed)
    prereg = json.loads(PREREG.read_text())
    decision, checks = decide(summary, prereg, len(test_ids))
    output = {
        "phase": "12-G.1",
        "decision": decision,
        "statistical_unit": "independent source group",
        "source_groups": len(data["groups"]),
        "test_source_groups": len(test_ids),
        "preregistered_gate": str(PREREG),
        "checks": checks,
        "summary": summary,
        "per_seed": seed_reports,
        "limitations": [
            "Safety is evaluated only within the collected low-dimensional candidate basis.",
            "A Phase 12-H online closed-loop claim requires a separate paired simulator experiment.",
        ],
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"decision": decision, "checks": checks}, sort_keys=True))


if __name__ == "__main__":
    main()
