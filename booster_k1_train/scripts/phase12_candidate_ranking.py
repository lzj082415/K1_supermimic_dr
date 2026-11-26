#!/usr/bin/env python3
"""Phase 12-A retrospective candidate-action ranking on paired PhysX branches.

Every source contributes exactly three candidates: the nominal PPO future action
sequence and the two already-executed +/- counterfactual branches.  Candidate
selection uses only the Phase 11.2 future-action predictor's distance output.
Stable/fall predictions are deliberately excluded from the selection score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
TRAINER_PATH = ROOT / "scripts" / "train_counterfactual_outcome_predictor.py"


def _load_trainer():
    spec = importlib.util.spec_from_file_location("phase11_predictor_training", TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Candidate:
    name: str
    future: torch.Tensor
    outcome: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default=str(ROOT / "outputs/phase11_2_final_500/final_dataset.pt")
    )
    parser.add_argument(
        "--split_manifest",
        default=str(ROOT / "outputs/phase11_2_final_500/validation/final_split_manifest.json"),
    )
    parser.add_argument(
        "--checkpoint_glob",
        default=str(
            ROOT / "outputs/phase11_2_final_500/validation/state_future_action/seed_*/best.pt"
        ),
    )
    parser.add_argument(
        "--output_dir", default=str(ROOT / "outputs/phase12_a_candidate_ranking")
    )
    parser.add_argument("--targets", nargs="+", type=float, default=(0.03, 0.05, 0.07))
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=12012)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def json_ready(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        return value.tolist()
    if isinstance(value, dict):
        return {key: json_ready(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(child) for child in value]
    return value


def same_value(left: Any, right: Any) -> bool:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return torch.equal(left, right)
    return left == right


def group_samples(samples: list[dict[str, Any]], allowed: set[str]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in samples:
        uid = str(row["split_group_uid"])
        if uid in allowed:
            grouped.setdefault(uid, []).append(row)
    clean: dict[str, list[dict[str, Any]]] = {}
    for uid, rows in grouped.items():
        signs = sorted(int(row["intervention_sign"]) for row in rows)
        if signs != [-1, 1]:
            continue
        invariant_keys = (
            "baseline_process_run_uid", "source_initial_condition_uid", "intervention_kind",
            "joint_group", "temporal_window", "alpha", "nominal_future_actions",
            "context_state_history", "context_action_history",
        )
        if not all(same_value(rows[0][key], rows[1][key]) for key in invariant_keys):
            raise ValueError(f"Source {uid} has non-identical paired context")
        if not all(row["pre_intervention"].get("exact", False) for row in rows):
            continue
        if not all(row.get("candidate_sequence_fully_executed", False) for row in rows):
            continue
        clean[uid] = sorted(rows, key=lambda row: int(row["intervention_sign"]))
    return clean


def candidates(rows: list[dict[str, Any]]) -> list[Candidate]:
    nominal_outcome = rows[0]["baseline_outcome"]
    return [
        Candidate("nominal", rows[0]["nominal_future_actions"].float(), nominal_outcome),
        *[
            Candidate(
                "minus" if int(row["intervention_sign"]) < 0 else "plus",
                row["candidate_future_actions"].float(),
                row["perturbed_outcome"],
            )
            for row in rows
        ],
    ]


def trusted_intervention(rows: list[dict[str, Any]]) -> bool:
    row = rows[0]
    return bool(
        row["intervention_kind"] == "group_scale"
        and row["joint_group"] in {"hip_pitch", "knee_pitch"}
        and row["temporal_window"] in {"mid", "full"}
        and float(row["alpha"]) <= 0.5
    )


def load_models(paths: list[Path], device: torch.device):
    trainer = _load_trainer()
    loaded = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["mode"] != "state_future_action":
            raise ValueError(f"Not a Future-action checkpoint: {path}")
        model = trainer.CounterfactualOutcomeModel("state_future_action")
        model.load_state_dict(payload["model"])
        model.to(device).eval()
        loaded.append((path, model, payload["normalization"]))
    if not loaded:
        raise ValueError("No Future-action checkpoints found")
    return loaded


def predict_candidates(
    models: list[tuple[Path, torch.nn.Module, dict[str, Any]]],
    state: torch.Tensor,
    past: torch.Tensor,
    future: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    seed_predictions = []
    with torch.inference_mode():
        for _, model, norm in models:
            sm = torch.tensor(norm["state_mean"], device=device)
            ss = torch.tensor(norm["state_std"], device=device)
            pm = torch.tensor(norm["past_mean"], device=device)
            ps = torch.tensor(norm["past_std"], device=device)
            fm = torch.tensor(norm["future_mean"], device=device)
            fs = torch.tensor(norm["future_std"], device=device)
            tm = torch.tensor(norm["target_mean"], device=device)
            ts = torch.tensor(norm["target_std"], device=device)
            count = future.shape[0]
            reg, _ = model(
                ((state.to(device) - sm) / ss).expand(count, -1),
                ((past.to(device) - pm) / ps).expand(count, -1, -1),
                (future.to(device) - fm) / fs,
            )
            seed_predictions.append((reg * ts + tm).cpu().numpy())
    predictions = np.stack(seed_predictions)
    return predictions.mean(axis=0), predictions


def stable_hash_index(uid: str, target: float, count: int, seed: int) -> int:
    token = f"{seed}:{uid}:{target:.9f}".encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % count


def select_candidate(predicted_distance: np.ndarray, target: float) -> int:
    """Return deterministic lowest-error candidate, preferring nominal on exact ties."""
    error = np.abs(predicted_distance - target)
    minimum = float(error.min())
    tied = np.flatnonzero(np.isclose(error, minimum, rtol=0.0, atol=1.0e-12))
    return int(0 if 0 in tied else tied[0])


def bootstrap_group_mean(
    values: dict[str, list[float]], *, resamples: int, seed: int
) -> dict[str, float]:
    keys = sorted(values)
    if not keys:
        return {"mean": math.nan, "low": math.nan, "high": math.nan, "groups": 0}
    units = np.asarray([np.mean(values[key]) for key in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = units[rng.integers(0, len(units), size=(resamples, len(units)))].mean(axis=1)
    return {
        "mean": float(units.mean()), "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)), "groups": len(units),
    }


def paired_test(baseline: dict[str, list[float]], candidate: dict[str, list[float]]) -> dict[str, Any]:
    from scipy.stats import ttest_rel, wilcoxon

    keys = sorted(set(baseline) & set(candidate))
    base = np.asarray([np.mean(baseline[key]) for key in keys])
    selected = np.asarray([np.mean(candidate[key]) for key in keys])
    improvement = base - selected
    ttest = ttest_rel(selected, base) if len(keys) >= 2 else None
    signed = None
    if len(keys) >= 2 and np.any(np.abs(improvement) > 1.0e-12):
        signed = wilcoxon(selected, base, zero_method="wilcox")
    return {
        "groups": len(keys), "baseline_mean": float(base.mean()) if len(keys) else math.nan,
        "candidate_mean": float(selected.mean()) if len(keys) else math.nan,
        "mean_improvement": float(improvement.mean()) if len(keys) else math.nan,
        "episodes_improved_fraction": float((selected < base).mean()) if len(keys) else math.nan,
        "paired_t_pvalue": float(ttest.pvalue) if ttest is not None else math.nan,
        "wilcoxon_pvalue": float(signed.pvalue) if signed is not None else math.nan,
    }


def summarize(records: list[dict[str, Any]], resamples: int, seed: int) -> dict[str, Any]:
    by_method: dict[str, dict[str, list[float]]] = {
        name: {} for name in ("nominal", "random", "predictor", "oracle")
    }
    regret: dict[str, list[float]] = {}
    improved: dict[str, list[float]] = {}
    oracle_selected: dict[str, list[float]] = {}
    for row in records:
        uid = row["source_group_uid"]
        for method in by_method:
            by_method[method].setdefault(uid, []).append(float(row[f"{method}_error"]))
        regret.setdefault(uid, []).append(float(row["oracle_regret"]))
        improved.setdefault(uid, []).append(float(row["predictor_error"] < row["nominal_error"] - 1e-12))
        oracle_selected.setdefault(uid, []).append(float(row["predictor_index"] == row["oracle_index"]))
    result: dict[str, Any] = {
        "source_groups": len({row["source_group_uid"] for row in records}),
        "source_target_pairs": len(records),
        "methods": {
            method: bootstrap_group_mean(values, resamples=resamples, seed=seed + index)
            for index, (method, values) in enumerate(by_method.items())
        },
        "oracle_regret": bootstrap_group_mean(regret, resamples=resamples, seed=seed + 10),
        "episodes_improved": bootstrap_group_mean(improved, resamples=resamples, seed=seed + 11),
        "oracle_selection_accuracy": bootstrap_group_mean(
            oracle_selected, resamples=resamples, seed=seed + 12
        ),
        "paired_tests": {
            "predictor_vs_nominal": paired_test(by_method["nominal"], by_method["predictor"]),
            "predictor_vs_random": paired_test(by_method["random"], by_method["predictor"]),
        },
    }
    for method in ("nominal", "predictor", "oracle"):
        chosen = [row[f"{method}_outcome"] for row in records]
        result["methods"][method]["actual_safety_outcomes"] = {
            "qualified_takeoff_rate": float(np.mean([value["takeoff_detected"] for value in chosen])),
            "landing_rate": float(np.mean([value["landing_detected"] for value in chosen])),
            "stable_landing_rate": float(np.mean([value["stable_landing"] for value in chosen])),
            "fall_rate": float(np.mean([value["fall"] for value in chosen])),
        }
    return result


def make_plots(records: list[dict[str, Any]], output: Path) -> None:
    import matplotlib.pyplot as plt

    methods = ("nominal", "random", "predictor", "oracle")
    targets = sorted({row["target_distance"] for row in records})
    means = [[np.mean([row[f"{method}_error"] for row in records if row["target_distance"] == target])
              for target in targets] for method in methods]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(targets))
    width = 0.19
    for index, method in enumerate(methods):
        axes[0].bar(x + (index - 1.5) * width, np.asarray(means[index]) * 1000, width, label=method)
    axes[0].set_xticks(x, [f"{target * 100:.0f} cm" for target in targets])
    axes[0].set_ylabel("Actual target error (mm)")
    axes[0].set_title("Simulator-backed candidate ranking")
    axes[0].legend()
    nominal = np.asarray([row["nominal_error"] for row in records]) * 1000
    predictor = np.asarray([row["predictor_error"] for row in records]) * 1000
    axes[1].scatter(nominal, predictor, alpha=0.65)
    limit = max(float(nominal.max()), float(predictor.max()), 1.0)
    axes[1].plot([0, limit], [0, limit], "k--", linewidth=1)
    axes[1].set_xlabel("Nominal error (mm)")
    axes[1].set_ylabel("Predictor-selected error (mm)")
    axes[1].set_title("Below diagonal = improved")
    fig.tight_layout()
    fig.savefig(output / "candidate_ranking.png", dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = parse_args()
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(cfg.dataset)
    split_path = Path(cfg.split_manifest)
    payload = torch.load(dataset_path, map_location="cpu", weights_only=False)
    split = json.loads(split_path.read_text())
    test_uids = set(split["splits"]["test"]["source_group_uids"])
    grouped = group_samples(payload["samples"], test_uids)
    if set(grouped) != test_uids:
        raise ValueError(f"Only {len(grouped)}/{len(test_uids)} fixed test groups passed ranking gates")
    checkpoint_paths = sorted(Path().glob(cfg.checkpoint_glob) if not Path(cfg.checkpoint_glob).is_absolute()
                              else Path(cfg.checkpoint_glob).parent.parent.glob("seed_*/best.pt"))
    # pathlib cannot glob an absolute wildcard portably; resolve from its stable parent.
    if not checkpoint_paths:
        import glob
        checkpoint_paths = [Path(path) for path in sorted(glob.glob(cfg.checkpoint_glob))]
    device = torch.device(cfg.device)
    models = load_models(checkpoint_paths, device)
    records = []
    for uid, rows in sorted(grouped.items()):
        options = candidates(rows)
        state = rows[0]["context_state_history"][-1].float()
        past = rows[0]["context_action_history"].float()
        future = torch.stack([item.future for item in options])
        predicted, per_seed = predict_candidates(models, state, past, future, device)
        actual = np.asarray([float(item.outcome["forward_distance"]) for item in options])
        for target in cfg.targets:
            predictor_index = select_candidate(predicted[:, 0], target)
            oracle_index = select_candidate(actual, target)
            random_index = stable_hash_index(uid, target, len(options), cfg.bootstrap_seed)
            errors = np.abs(actual - target)
            row = {
                "source_group_uid": uid,
                "target_distance": float(target),
                "candidate_names": [item.name for item in options],
                "candidate_actual_distance": actual.tolist(),
                "candidate_predicted_distance": predicted[:, 0].tolist(),
                "candidate_predicted_distance_per_seed": per_seed[:, :, 0].tolist(),
                "predictor_index": predictor_index, "oracle_index": oracle_index,
                "random_index": random_index, "nominal_index": 0,
                "predictor_candidate": options[predictor_index].name,
                "oracle_candidate": options[oracle_index].name,
                "random_candidate": options[random_index].name,
                "nominal_error": float(errors[0]),
                "predictor_error": float(errors[predictor_index]),
                "random_error": float(errors[random_index]),
                "random_expected_error": float(errors.mean()),
                "oracle_error": float(errors[oracle_index]),
                "oracle_regret": float(errors[predictor_index] - errors[oracle_index]),
                "nominal_outcome": options[0].outcome,
                "predictor_outcome": options[predictor_index].outcome,
                "oracle_outcome": options[oracle_index].outcome,
                "trusted_intervention": trusted_intervention(rows),
                "intervention_kind": rows[0]["intervention_kind"],
                "joint_group": rows[0]["joint_group"],
                "temporal_window": rows[0]["temporal_window"],
                "alpha": float(rows[0]["alpha"]),
            }
            records.append(row)
    broad = summarize(records, cfg.bootstrap_resamples, cfg.bootstrap_seed)
    trusted_records = [row for row in records if row["trusted_intervention"]]
    trusted = summarize(trusted_records, cfg.bootstrap_resamples, cfg.bootstrap_seed + 100)
    per_target = {
        str(target): summarize(
            [row for row in records if row["target_distance"] == target],
            cfg.bootstrap_resamples, cfg.bootstrap_seed + 200 + index,
        )
        for index, target in enumerate(cfg.targets)
    }
    report = {
        "phase": "12-A-retrospective-simulator-backed-candidate-ranking",
        "scope": {
            "candidate_set": ["nominal", "minus", "plus"],
            "selection_score": "abs(predicted_forward_distance - target_distance)",
            "stable_fall_predictions_used_for_selection": False,
            "physx_execution": "all candidate outcomes were previously executed from the same bit-exact source",
            "closed_loop": False,
            "targets_m": list(cfg.targets),
            "predictor_ensemble": [str(path.resolve()) for path in checkpoint_paths],
            "fixed_test_split": str(split_path.resolve()),
            "dataset": str(dataset_path.resolve()),
        },
        "all_test_sources": broad,
        "trusted_subspace": {
            "definition": "group_scale; hip/knee pitch; mid/full; alpha <= 0.5",
            **trusted,
        },
        "per_target": per_target,
        "limitations": [
            "Each source contains only one +/- intervention pair, so this is a three-candidate retrospective ranking test.",
            "This is not receding-horizon online control and does not modify the PPO action stream.",
            "Stable/fall prediction is excluded because Phase 11.2 had insufficient positive labels.",
            "The trusted-subspace test set is small and is interpreted as a trend only.",
        ],
    }
    (output / "candidate_ranking_report.json").write_text(
        json.dumps(json_ready(report), indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    (output / "candidate_records.json").write_text(
        json.dumps(json_ready(records), indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    with (output / "candidate_records.csv").open("w", newline="") as handle:
        fields = (
            "source_group_uid", "target_distance", "intervention_kind", "joint_group",
            "temporal_window", "alpha", "trusted_intervention", "predictor_candidate",
            "oracle_candidate", "random_candidate", "nominal_error", "predictor_error",
            "random_error", "oracle_error", "oracle_regret",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in records)
    make_plots(records, output)
    all_result = report["all_test_sources"]
    lines = [
        "# Phase 12-A Candidate Ranking Sanity", "",
        "This is a retrospective same-source test over previously executed PhysX branches.", "",
        "| Method | Actual target error (m) | 95% source-bootstrap CI |",
        "|---|---:|---:|",
    ]
    for method in ("nominal", "random", "predictor", "oracle"):
        metric = all_result["methods"][method]
        lines.append(f"| {method} | {metric['mean']:.6f} | [{metric['low']:.6f}, {metric['high']:.6f}] |")
    lines += [
        "", f"- Predictor improved-source fraction: {all_result['episodes_improved']['mean']:.3f}",
        f"- Oracle regret: {all_result['oracle_regret']['mean']:.6f} m",
        f"- Oracle selection accuracy: {all_result['oracle_selection_accuracy']['mean']:.3f}",
        "", "## Scope limitation", "",
        "The fixed dataset provides nominal/+/- only. Passing this sanity test is necessary but not sufficient for online Phase 12 control.",
    ]
    (output / "phase12_a_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(json_ready(report), sort_keys=True, allow_nan=True))


if __name__ == "__main__":
    main()
