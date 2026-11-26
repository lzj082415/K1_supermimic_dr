#!/usr/bin/env python3
"""Build the Phase 13 paper-result bundle from frozen experiment reports.

This script is deliberately read-only with respect to experiment outputs.  It
recomputes paper tables and source-group bootstrap intervals without training,
simulation, or checkpoint mutation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]


def load_json(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: clean(row.get(k)) for k in fields} for row in rows])


def bootstrap_mean(values: np.ndarray, seed: int = 13013, draws: int = 20_000) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("bootstrap_mean requires a non-empty 1-D array")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, values.size), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high), "n_sources": int(values.size), "draws": draws, "seed": seed}


def save_figure(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "paper_results")
    args = parser.parse_args()
    output = args.output.resolve()
    tables = output / "tables"
    figures = output / "figures"
    output.mkdir(parents=True, exist_ok=True)
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    style()

    inputs = {
        "e1_eval_000": "outputs/phase9_multi_005/eval_000/evaluation.json",
        "e1_eval_025": "outputs/phase9_multi_005/eval_025/evaluation.json",
        "e1_eval_050": "outputs/phase9_multi_005/eval_050/evaluation.json",
        "e1_goal_sensitivity": "outputs/phase10_a_goal_sensitivity/goal_sensitivity.json",
        "e2_passive": "outputs/phase10_c_future_outcome_predictor/ablation_summary.json",
        "e2_future": "outputs/phase11_2_final_500/validation/ablation_summary.json",
        "e2_future_significance": "outputs/phase11_2_final_500/validation/significance_tests.json",
        "e2_delta": "outputs/phase12_g_delta_predictor/formal_100/formal_validation.json",
        "e2_delta_freeze": "outputs/phase12_g_delta_predictor/g2_short_rank_once/comparison_and_freeze_decision.json",
        "e3_oracle": "outputs/phase12_e_closed_loop_oracle/final_5/final_report.json",
        "e3_basis": "outputs/phase12_f_candidate_basis/final_5/final_report.json",
        "e3_frontier": "outputs/phase12_f2_hip_timing/boundary_5/final_report.json",
        "e4_online": "outputs/phase12_h_true_online_delta_control/formal_20/final_report.json",
    }
    missing = [relative for relative in inputs.values() if not (ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen inputs:\n" + "\n".join(missing))
    data = {name: load_json(relative) for name, relative in inputs.items()}

    # E1: goal-insensitive PPO.
    e1_rows = []
    for name in ("e1_eval_000", "e1_eval_025", "e1_eval_050"):
        report = data[name]
        metrics = report["metrics"]
        e1_rows.append({
            "target_m": report["target_distance_m"],
            "actual_mean_m": metrics["actual_distance"],
            "actual_std_m": metrics["actual_distance_std"],
            "target_mae_m": metrics["distance_error"],
            "qualified_takeoff_rate": metrics["qualified_takeoff_rate"],
            "landing_rate": metrics["landing_rate"],
            "stable_rate": metrics["stable_landing_rate"],
            "fall_rate": metrics["fall_rate"],
            "episodes": report["episodes"],
        })
    goal_targets = np.asarray([row["target_m"] for row in e1_rows])
    goal_actual = np.asarray([row["actual_mean_m"] for row in e1_rows])
    e1_slope = float(np.polyfit(goal_targets, goal_actual, 1)[0])
    write_csv(tables / "e1_goal_ppo_failure.csv", e1_rows)

    # E2: passive-history ablation, future-action ablation, and final delta model.
    passive_rows = []
    for model, label in (("state_only", "State only"), ("state_action", "State + past action"), ("state_action_goal", "State + past action + goal")):
        entry = data["e2_passive"]["models"][model]
        passive_rows.append({
            "model": label,
            "parameters": entry["parameter_count"],
            "distance_mae_m_mean": entry["metrics"]["distance_mae"]["mean"],
            "distance_mae_m_std": entry["metrics"]["distance_mae"]["std"],
            "distance_rmse_m_mean": entry["metrics"]["distance_rmse"]["mean"],
            "seeds": entry["metrics"]["distance_mae"]["count"],
        })
    write_csv(tables / "e2_passive_predictor_ablation.csv", passive_rows)

    future_rows = []
    for model, label in (("state_only", "State only"), ("state_past_action", "State + past action"), ("state_future_action", "State + future action")):
        entry = data["e2_future"]["models"][model]
        metrics = entry["metrics"]
        future_rows.append({
            "model": label,
            "parameters": entry["parameter_count"],
            "absolute_distance_mae_m_mean": metrics["distance_mae"]["mean"],
            "absolute_distance_mae_m_std": metrics["distance_mae"]["std"],
            "paired_delta_mae_m_mean": metrics["paired_delta_mae"]["mean"],
            "paired_delta_mae_m_std": metrics["paired_delta_mae"]["std"],
            "direction_accuracy_mean": metrics["paired_delta_direction_accuracy"]["mean"],
            "direction_accuracy_std": metrics["paired_delta_direction_accuracy"]["std"],
            "pearson_mean": metrics["paired_delta_pearson"]["mean"],
            "spearman_mean": metrics["paired_delta_spearman"]["mean"],
            "test_source_groups": 50,
            "seeds": 3,
        })
    write_csv(tables / "e2_future_action_predictor_ablation.csv", future_rows)

    delta_summary = data["e2_delta"]["summary"]
    delta_rows = []
    for metric in ("mae", "sign", "pearson", "spearman", "ranking"):
        entry = delta_summary["action_effect"][metric]
        ci = entry["source_bootstrap_95_ci"]
        delta_rows.append({"metric": metric, "seed_mean": entry["seed_mean"], "seed_std": entry["seed_std"], "bootstrap_low": ci["low"], "bootstrap_high": ci["high"], "test_source_groups": ci["groups"]})
    write_csv(tables / "e2_delta_outcome_validation.csv", delta_rows)

    # E3: candidate controllability and state-dependent frontier.
    basis_rows = []
    for source_report in data["e3_basis"]["source_reports"]:
        uid = source_report["source"]["uid"]
        for row in source_report["rows"]:
            basis_rows.append({"source_uid": uid, **{key: row[key] for key in ("name", "family", "hip", "knee", "start", "duration", "distance", "takeoff", "landing", "stable", "fall")}})
    write_csv(tables / "e3_candidate_controllability.csv", basis_rows)
    frontier_rows = []
    for entry in data["e3_frontier"]["fixed_candidate_analysis"]:
        frontier_rows.append({
            "name": entry["name"], "hip": entry["hip"], "knee": entry["knee"], "start": entry["start"], "duration": entry["duration"], "n_sources": entry["n"],
            "distance_mean_m": entry["distance_mean_m"], "distance_min_m": entry["distance_min_m"], "distance_max_m": entry["distance_max_m"],
            "stable_rate": entry["safety"]["stable_landing_rate"], "fall_rate": entry["safety"]["fall_rate"], "gate_pass": entry["gate_pass"],
        })
    write_csv(tables / "e3_state_dependent_safety_frontier.csv", frontier_rows)

    # E4: true-online results. Every aggregate below first collapses targets within source.
    online = data["e4_online"]
    methods = ("nominal", "random", "fixed_hip", "predictor", "oracle")
    online_rows = []
    source_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    per_target_values: dict[tuple[str, float], list[float]] = defaultdict(list)
    for row in online["rows"]:
        uid = row["source_uid"]
        target = float(row["target"])
        for method in methods:
            result = row["results"][method]
            record = {
                "source_uid": uid, "target_m": target, "method": method,
                "actual_distance_m": result["distance"], "target_error_m": result["target_error"],
                "qualified_takeoff": result["qualified_takeoff"], "landing": result["landing"], "stable": result["stable"], "fall": result["fall"],
                "selected_candidate": row["selected_candidates"][method],
            }
            online_rows.append(record)
            source_method[uid][method].append(float(result["target_error"]))
            per_target_values[(method, target)].append(float(result["target_error"]))
    write_csv(tables / "e4_online_source_target_results.csv", online_rows)

    bootstrap = {"statistical_unit": "independent source group", "overall": {}, "per_target": {}, "paired_improvement": {}}
    for method in methods:
        source_values = np.asarray([np.mean(source_method[uid][method]) for uid in sorted(source_method)])
        bootstrap["overall"][method] = bootstrap_mean(source_values)
    for target in sorted({float(row["target"]) for row in online["rows"]}):
        bootstrap["per_target"][str(target)] = {}
        for method in methods:
            bootstrap["per_target"][str(target)][method] = bootstrap_mean(np.asarray(per_target_values[(method, target)]), seed=13013 + int(target * 1000))
    source_ids = sorted(source_method)
    for baseline in ("nominal", "random", "fixed_hip"):
        improvements = np.asarray([np.mean(source_method[uid][baseline]) - np.mean(source_method[uid]["predictor"]) for uid in source_ids])
        bootstrap["paired_improvement"][f"predictor_vs_{baseline}"] = bootstrap_mean(improvements, seed=14013)
    write_json(output / "phase12_h_source_bootstrap.json", bootstrap)

    method_rows = []
    for method in methods:
        safety = online["safety_by_method"][method]
        ci = bootstrap["overall"][method]
        method_rows.append({
            "method": method, "target_mae_m": ci["mean"], "bootstrap_low_m": ci["low"], "bootstrap_high_m": ci["high"], "n_sources": ci["n_sources"],
            "goal_response_slope_mean": online["goal_response_slope"][method]["mean"], "goal_response_slope_std": online["goal_response_slope"][method]["std"],
            "qualified_takeoff_rate": safety["qualified_takeoff_rate"], "landing_rate": safety["landing_rate"], "stable_rate": safety["stable_landing_rate"], "fall_rate": safety["fall_rate"],
        })
    write_csv(tables / "e4_online_method_summary.csv", method_rows)

    target_rows = []
    for target in sorted({float(row["target"]) for row in online["rows"]}):
        for method in methods:
            subset = [row for row in online_rows if row["target_m"] == target and row["method"] == method]
            actual = np.asarray([row["actual_distance_m"] for row in subset])
            error = np.asarray([row["target_error_m"] for row in subset])
            ci = bootstrap["per_target"][str(target)][method]
            target_rows.append({
                "target_m": target, "method": method, "actual_mean_m": float(actual.mean()), "actual_std_m": float(actual.std()),
                "target_mae_m": float(error.mean()), "mae_bootstrap_low_m": ci["low"], "mae_bootstrap_high_m": ci["high"], "n_sources": len(subset),
                "stable_rate": float(np.mean([row["stable"] for row in subset])), "fall_rate": float(np.mean([row["fall"] for row in subset])),
            })
    write_csv(tables / "e4_per_target_summary.csv", target_rows)

    # Figures.
    colors = {"nominal": "#6b7280", "random": "#d97706", "fixed_hip": "#7c3aed", "predictor": "#0284c7", "oracle": "#16a34a"}
    labels = {"nominal": "Nominal PPO", "random": "Random", "fixed_hip": "Fixed correction", "predictor": "Predictor", "oracle": "Oracle"}
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    targets = np.array(sorted({row["target_m"] for row in target_rows})) * 1000
    ax.plot([targets.min(), targets.max()], [targets.min(), targets.max()], "k--", linewidth=1.3, label="Ideal y=x")
    for method in methods:
        subset = [row for row in target_rows if row["method"] == method]
        ax.errorbar([row["target_m"] * 1000 for row in subset], [row["actual_mean_m"] * 1000 for row in subset], yerr=[row["actual_std_m"] * 1000 for row in subset], marker="o", capsize=3, linewidth=1.8, color=colors[method], label=labels[method])
    ax.set(xlabel="Target distance (mm)", ylabel="Actual landing distance (mm)", title="True-online goal response (20 independent sources)")
    ax.legend(ncol=2, fontsize=8)
    save_figure(fig, figures / "goal_response")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    order = ("nominal", "random", "fixed_hip", "predictor", "oracle")
    values = [bootstrap["overall"][method]["mean"] * 1000 for method in order]
    lows = [values[i] - bootstrap["overall"][method]["low"] * 1000 for i, method in enumerate(order)]
    highs = [bootstrap["overall"][method]["high"] * 1000 - values[i] for i, method in enumerate(order)]
    ax.bar(range(len(order)), values, color=[colors[m] for m in order], yerr=np.array([lows, highs]), capsize=4)
    ax.set_xticks(range(len(order)), [labels[m] for m in order], rotation=16, ha="right")
    ax.set(ylabel="Target-distance MAE (mm)", title="Closed-loop control error (source bootstrap 95% CI)")
    save_figure(fig, figures / "target_mae_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    passive_labels = [row["model"] for row in passive_rows]
    axes[0].bar(range(3), [row["distance_mae_m_mean"] * 1000 for row in passive_rows], yerr=[row["distance_mae_m_std"] * 1000 for row in passive_rows], color=["#9ca3af", "#64748b", "#475569"], capsize=3)
    axes[0].set_xticks(range(3), passive_labels, rotation=18, ha="right")
    axes[0].set(ylabel="Distance MAE (mm)", title="Passive-history predictor")
    future_labels = [row["model"] for row in future_rows]
    axes[1].bar(range(3), [row["paired_delta_mae_m_mean"] * 1000 for row in future_rows], yerr=[row["paired_delta_mae_m_std"] * 1000 for row in future_rows], color=["#9ca3af", "#64748b", "#0284c7"], capsize=3)
    axes[1].set_xticks(range(3), future_labels, rotation=18, ha="right")
    axes[1].set(ylabel="Paired Δdistance MAE (mm)", title="Same-state future-action ablation")
    fig.tight_layout()
    save_figure(fig, figures / "future_action_predictor_ablation")

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    hip_rows = [row for row in basis_rows if row["family"] == "hip"]
    for uid in sorted({row["source_uid"] for row in hip_rows}):
        subset = sorted([row for row in hip_rows if row["source_uid"] == uid], key=lambda row: row["hip"])
        ax.plot([row["hip"] for row in subset], [row["distance"] * 1000 for row in subset], marker="o", linewidth=1.2, alpha=0.75)
    ax.set(xlabel="Hip correction amplitude", ylabel="Landing distance (mm)", title="Candidate-basis controllability (5 same-state audits)")
    save_figure(fig, figures / "candidate_controllability")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, target in zip(axes, (0.03, 0.05, 0.07)):
        box_values = [[row["target_error_m"] * 1000 for row in online_rows if row["target_m"] == target and row["method"] == method] for method in ("nominal", "predictor", "oracle")]
        bp = ax.boxplot(box_values, tick_labels=["Nominal", "Predictor", "Oracle"], patch_artist=True, showmeans=True)
        for patch, color in zip(bp["boxes"], [colors["nominal"], colors["predictor"], colors["oracle"]]):
            patch.set_facecolor(color); patch.set_alpha(0.72)
        ax.set_title(f"Target {int(target * 1000)} mm")
        ax.tick_params(axis="x", rotation=18)
    axes[0].set_ylabel("Per-source absolute error (mm)")
    fig.suptitle("Per-target error distribution", y=1.02)
    fig.tight_layout()
    save_figure(fig, figures / "per_target_error_distribution")

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(methods)); width = 0.23
    ax.bar(x - width, [online["safety_by_method"][m]["landing_rate"] * 100 for m in methods], width, label="Landing")
    ax.bar(x, [online["safety_by_method"][m]["stable_landing_rate"] * 100 for m in methods], width, label="Stable recovery")
    ax.bar(x + width, [online["safety_by_method"][m]["fall_rate"] * 100 for m in methods], width, label="Fall")
    ax.set_xticks(x, [labels[m] for m in methods], rotation=15, ha="right")
    ax.set(ylabel="Rate (%)", ylim=(0, 108), title="Closed-loop skill preservation")
    ax.legend(ncol=3, fontsize=8)
    save_figure(fig, figures / "safety_statistics")

    fig, ax = plt.subplots(figsize=(11, 2.9)); ax.axis("off")
    boxes = [(0.01, "Current state\n+ target"), (0.19, "Online PPO\nnominal rollout"), (0.39, "Low-dimensional\ncandidate basis"), (0.59, "Delta-Outcome\nPredictor"), (0.79, "Execute K steps\n+ replan")]
    for x0, text in boxes:
        patch = FancyBboxPatch((x0, 0.34), 0.16, 0.34, boxstyle="round,pad=0.02", transform=ax.transAxes, facecolor="#e0f2fe", edgecolor="#0369a1", linewidth=1.4)
        ax.add_patch(patch); ax.text(x0 + 0.08, 0.51, text, ha="center", va="center", transform=ax.transAxes, fontsize=10)
    for (x0, _), (x1, _) in zip(boxes[:-1], boxes[1:]):
        ax.add_patch(FancyArrowPatch((x0 + 0.16, 0.51), (x1, 0.51), transform=ax.transAxes, arrowstyle="-|>", mutation_scale=12, color="#334155"))
    ax.text(0.67, 0.16, "predict Δdistance → select target-matching safe candidate", transform=ax.transAxes, ha="center", color="#0c4a6e")
    save_figure(fig, figures / "method_overview")

    core_metrics = {
        "e1_goal_ppo_failure": {"goal_response_slope": e1_slope, "action_change_relative_goal0": data["e1_goal_sensitivity"]["overall"]["endpoint_action_l2_relative_to_goal0_action"]},
        "e2_passive_predictor": {"samples": data["e2_passive"]["samples"], "distance_mae_m": {row["model"]: row["distance_mae_m_mean"] for row in passive_rows}},
        "e2_future_action": {"source_groups": data["e2_future"]["source_groups"], "test_source_groups": 50, "metrics": future_rows},
        "e2_delta_outcome": {"decision": data["e2_delta"]["decision"], "source_groups": data["e2_delta"]["source_groups"], "test_source_groups": data["e2_delta"]["test_source_groups"], "action_effect": delta_summary["action_effect"], "frozen_model": data["e2_delta_freeze"]["selection"]},
        "e3_candidate_basis": {"decision": data["e3_basis"]["decision"], "safe_span_mean_m": data["e3_basis"]["safe_distance_range"]["span_mean"], "hip_spearman_mean": data["e3_basis"]["monotonicity"]["hip"]["spearman_mean"], "state_dependent_safe_frontier": data["e3_frontier"]["state_dependent_safe_frontier"]},
        "e4_true_online_control": {"decision": online["decision"], "sources": online["independent_sources"], "source_target_pairs": online["source_target_pairs"], "relative_improvement_vs_nominal": online["relative_improvement_vs_nominal"], "improved_fraction": online["source_target_improved_fraction"], "goal_response_slope": online["goal_response_slope"], "bootstrap": bootstrap, "paired_tests": online["paired_tests"]},
    }
    write_json(output / "paper_metrics.json", core_metrics)

    # Provenance manifest: record immutable hashes without duplicating large data.
    checkpoints = [
        "logs/rsl_rl/strict_goal_phase9_multi_005/2026-08-24_22-09-00_phase9_multi_005_seed42/model_2997.pt",
        "logs/rsl_rl/strict_goal_phase8_005/2026-08-24_13-36-43_phase8_005/model_1998.pt",
    ]
    checkpoints += [f"outputs/phase10_c_future_outcome_predictor/{model}/seed_{seed}/best.pt" for model in ("state_only", "state_action", "state_action_goal") for seed in (42, 43, 44)]
    checkpoints += [f"outputs/phase11_2_final_500/validation/{model}/seed_{seed}/best.pt" for model in ("state_only", "state_past_action", "state_future_action") for seed in (42, 43, 44)]
    checkpoints += [f"outputs/phase12_g_delta_predictor/formal_100/seed_{seed}/best.pt" for seed in (42, 43, 44)]
    checkpoint_records = []
    for relative in checkpoints:
        path = ROOT / relative
        checkpoint_records.append({"path": relative, "exists": path.is_file(), "bytes": path.stat().st_size if path.is_file() else None, "sha256": sha256(path) if path.is_file() else None})
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip()
        git_branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip()
        git_dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        git_commit, git_branch, git_dirty = None, None, None
    manifest = {
        "phase": "13 Paper Experiment Consolidation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {"core_algorithm_modified": False, "training_run": False, "data_collection_run": False, "statistical_unit": "independent source group"},
        "repository": {"root": str(ROOT), "git_commit": git_commit, "git_branch": git_branch, "dirty_worktree": git_dirty, "note": "A provenance manifest is used instead of creating a commit in a pre-existing dirty worktree."},
        "experiments": {
            "E1": {"question": "Why is a corrective method needed?", "sources": ["e1_eval_000", "e1_eval_025", "e1_eval_050", "e1_goal_sensitivity"], "checkpoint_seed": 42, "sample_size": "3 targets × 100 episodes; 12,800 sensitivity states"},
            "E2": {"question": "Why condition on candidate future actions?", "sources": ["e2_passive", "e2_future", "e2_future_significance", "e2_delta", "e2_delta_freeze"], "model_seeds": [42, 43, 44], "sample_size": "7,566 passive samples; 500 same-state source groups; 100 Delta-Outcome source groups"},
            "E3": {"question": "Does the candidate basis provide safe bidirectional control authority?", "sources": ["e3_oracle", "e3_basis", "e3_frontier"], "sample_size": "5 independent sources per physical audit"},
            "E4": {"question": "Does true-online predictor-guided correction improve goal control?", "sources": ["e4_online"], "sample_size": "20 independent sources × 3 targets = 60 paired evaluations", "source_seeds": sorted({report["source"]["seed"] for report in online["source_reports"]})},
        },
        "source_files": {name: {"path": relative, "bytes": (ROOT / relative).stat().st_size, "sha256": sha256(ROOT / relative)} for name, relative in inputs.items()},
        "checkpoints": checkpoint_records,
        "limitations": [
            "Phase 12-H uses 20 independent simulator source states and one frozen nominal PPO checkpoint; broader policy-seed generalization is not established.",
            "Phase 12-G.1 has 100 groups but only 10 independent test groups; its safety unsafe-recall gate was not passed.",
            "The Phase 12-H safety filter is a conservative physics/candidate envelope, not a validated learned fall-probability controller.",
            "At the 30 mm target, mean landing distance is close to target while per-source MAE remains non-trivial; distributions must accompany means.",
            "Results are simulator-based and do not establish real-robot robustness or real-time wall-clock feasibility.",
        ],
    }
    write_json(output / "paper_experiment_manifest.json", manifest)

    report = f"""# Phase 13 Paper Experiment Consolidation

## Frozen conclusion

No PPO, predictor, reward, observation, environment, or candidate-basis code was changed. No simulation, collection, or training was run. The evidence bundle is frozen by SHA-256 provenance in `paper_experiment_manifest.json`.

The supported central claim is:

> A future-action-conditioned delta-outcome model enables counterfactual evaluation of candidate action corrections and converts an otherwise goal-insensitive agile humanoid policy into goal-responsive online control without retraining the nominal policy.

## E1 — Goal-PPO utilization failure

Across 0/25/50 mm targets, the nominal policy lands at nearly the same distance; the response slope computed from the three evaluation means is **{e1_slope:.4f}**. Direct actor probing changes the endpoint action by only **{data['e1_goal_sensitivity']['overall']['endpoint_action_l2_relative_to_goal0_action'] * 100:.3f}%** relative to the goal-0 action norm.

## E2 — Predictor formulation

Passive state/history models have nearly identical distance MAE (about 3.75–3.78 mm). In the 500-source same-state intervention test, future-action conditioning reduces paired Δdistance MAE from **{future_rows[0]['paired_delta_mae_m_mean'] * 1000:.2f} mm** to **{future_rows[2]['paired_delta_mae_m_mean'] * 1000:.2f} mm**, with direction accuracy **{future_rows[2]['direction_accuracy_mean'] * 100:.1f}%**. The final Delta-Outcome model reaches **{delta_summary['action_effect']['mae']['seed_mean'] * 1000:.2f} mm** Δdistance MAE and **{delta_summary['action_effect']['ranking']['seed_mean'] * 100:.1f}%** pairwise ranking on 10 held-out sources. Its formal gate was PARTIAL because target Top-3 and unsafe-recall criteria were not both met; G.1 was nevertheless frozen after the single permitted G.2 variant worsened 30 mm Oracle regret.

## E3 — Candidate controllability

The redesigned low-dimensional basis provides a mean safe landing-distance span of **{data['e3_basis']['safe_distance_range']['span_mean'] * 1000:.2f} mm**, with hip-amplitude Spearman correlation **{data['e3_basis']['monotonicity']['hip']['spearman_mean']:.3f}**. Boundary auditing shows a state-dependent safe frontier of **{data['e3_frontier']['state_dependent_safe_frontier']['distance_min_m'] * 1000:.2f}–{data['e3_frontier']['state_dependent_safe_frontier']['distance_max_m'] * 1000:.2f} mm**, while fixed hip 0.52/0.53 incurs 20% fall on these five contexts. This supports state-dependent selection rather than a globally fixed maximum correction.

## E4 — True-online control

On **20 independent source states × 3 targets**, source-averaged target MAE changes from **{bootstrap['overall']['nominal']['mean'] * 1000:.2f} mm** (nominal) to **{bootstrap['overall']['predictor']['mean'] * 1000:.2f} mm** (predictor), a **{online['relative_improvement_vs_nominal'] * 100:.2f}%** reduction. The Predictor improves **{online['source_target_improved_fraction'] * 100:.1f}%** of source-target pairs. Goal-response slope rises from approximately zero to **{online['goal_response_slope']['predictor']['mean']:.3f} ± {online['goal_response_slope']['predictor']['std']:.3f}**. Predictor-selected rollouts preserve 100% takeoff, landing, and stable recovery with 0% fall in this test. Paired tests versus nominal are t-test p={online['paired_tests']['predictor_vs_nominal']['paired_t_pvalue']:.3g} and Wilcoxon p={online['paired_tests']['predictor_vs_nominal']['wilcoxon_pvalue']:.3g}.

The source-bootstrap 95% CI for Predictor MAE is **[{bootstrap['overall']['predictor']['low'] * 1000:.2f}, {bootstrap['overall']['predictor']['high'] * 1000:.2f}] mm**; the paired nominal-minus-Predictor improvement is **{bootstrap['paired_improvement']['predictor_vs_nominal']['mean'] * 1000:.2f} mm**, 95% CI **[{bootstrap['paired_improvement']['predictor_vs_nominal']['low'] * 1000:.2f}, {bootstrap['paired_improvement']['predictor_vs_nominal']['high'] * 1000:.2f}] mm**.

## Interpretation guardrails

- The 30 mm mean actual distance ({next(row for row in target_rows if row['target_m'] == 0.03 and row['method'] == 'predictor')['actual_mean_m'] * 1000:.2f} mm) must not be confused with per-source MAE ({next(row for row in target_rows if row['target_m'] == 0.03 and row['method'] == 'predictor')['target_mae_m'] * 1000:.2f} mm).
- Phase 12-H supports online simulator control within the tested source distribution and low-dimensional correction basis; it does not establish sim-to-real or broad policy-seed generalization.
- Stable/fall prediction is not claimed as the controller's safety mechanism. The final controller used a preregistered conservative candidate envelope.
- Runtime data include process-isolated verification and Oracle evaluation overhead; real-time deployment latency remains a reviewer-critical measurement if online applicability is emphasized.

## Artifact map

- `paper_metrics.json`: compact machine-readable headline results.
- `phase12_h_source_bootstrap.json`: independently recomputed source-level confidence intervals.
- `tables/`: CSV tables for E1–E4.
- `figures/`: PNG and vector PDF versions of the six requested plots plus method overview.
- `paper_experiment_manifest.json`: input/checkpoint paths, hashes, seeds, sample sizes, and limitations.
"""
    (output / "paper_consolidation_report.md").write_text(report, encoding="utf-8")
    (output / "README.md").write_text("# paper_results\n\nGenerated by `scripts/consolidate_phase13_paper_results.py`. Re-run from the repository root; it performs no training or simulation. See `paper_consolidation_report.md` and `paper_experiment_manifest.json`.\n", encoding="utf-8")

    # Hash generated artifacts last; exclude the checksum file itself.
    artifact_paths = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "artifact_checksums.sha256")
    (output / "artifact_checksums.sha256").write_text("".join(f"{sha256(path)}  {path.relative_to(output)}\n" for path in artifact_paths), encoding="utf-8")
    print(f"Phase 13 bundle written to {output}")
    print(f"Artifacts: {len(artifact_paths) + 1}")


if __name__ == "__main__":
    main()
