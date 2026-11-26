"""Pure-torch utilities for paired simulator action interventions.

This module deliberately has no Isaac Lab imports.  The simulator adapter lives in
``branch_rollouts.py``; keeping indexing, validity, scaling, and reporting here makes
the high-risk bookkeeping testable without launching Isaac Sim.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import torch


ANCHORS = (-10, -5, 0)


@dataclass
class RingFrame:
    snapshot: Any
    state: torch.Tensor
    past_actions: torch.Tensor
    observation: torch.Tensor
    boundary_id: int
    global_step: int


class BranchSnapshotRing:
    """A boundary-aware ring of full snapshots for takeoff-relative lookup."""

    def __init__(self, capacity: int = 16):
        if capacity < 16:
            raise ValueError("Branch snapshot capacity must be at least 16 control steps.")
        self.capacity = capacity
        self._frames: deque[RingFrame] = deque(maxlen=capacity)
        self._boundary_id: int | None = None

    def clear(self) -> None:
        self._frames.clear()
        self._boundary_id = None

    def append(self, frame: RingFrame, *, done: bool = False, resample: bool = False) -> None:
        if done or resample:
            self.clear()
            return
        if self._boundary_id is not None and frame.boundary_id != self._boundary_id:
            self.clear()
        self._boundary_id = frame.boundary_id
        self._frames.append(frame)

    def anchors(self, offsets: tuple[int, ...] = ANCHORS) -> dict[int, RingFrame]:
        result: dict[int, RingFrame] = {}
        for offset in offsets:
            index = len(self._frames) - 1 + offset
            if index >= 0:
                result[offset] = self._frames[index]
        return result

    def __len__(self) -> int:
        return len(self._frames)


def empirical_action_std(dataset: dict[str, Any]) -> torch.Tensor:
    """Compute per-dimension std from the fixed dataset's physical policy actions."""
    histories = dataset["dynamics"]["action_history"].float()
    if histories.ndim != 3:
        raise ValueError(f"Expected action_history [N,T,A], got {tuple(histories.shape)}")
    return histories.reshape(-1, histories.shape[-1]).std(dim=0, unbiased=False)


def resolve_joint_groups(joint_names: list[str]) -> dict[str, list[int]]:
    """Resolve intervention groups from the runtime action-term joint order."""
    lowered = [name.lower() for name in joint_names]

    def indices(*needles: str) -> list[int]:
        return [i for i, name in enumerate(lowered) if any(needle in name for needle in needles)]

    groups = {
        "hip_pitch": indices("hip_pitch"),
        "knee_pitch": indices("knee_pitch"),
        "ankle_pitch": indices("ankle_pitch"),
        "hip_roll_yaw": indices("hip_roll", "hip_yaw"),
    }
    missing = [name for name, ids in groups.items() if not ids]
    if missing:
        raise ValueError(f"Runtime joint order did not resolve required groups: {missing}; names={joint_names}")
    return groups


def make_action_delta(
    action_std: torch.Tensor,
    joint_indices: list[int],
    *,
    alpha: float,
    sign: int,
) -> torch.Tensor:
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or +1")
    delta = torch.zeros_like(action_std)
    delta[joint_indices] = float(sign) * float(alpha) * action_std[joint_indices]
    return delta


def paired_targets(baseline: dict[str, Any], perturbed: dict[str, Any]) -> dict[str, Any]:
    """Create deltas only when both branch outcomes are valid."""
    result: dict[str, Any] = {}
    for name in ("forward_distance", "max_height", "landing_vz"):
        valid = bool(baseline[f"valid_{name}"] and perturbed[f"valid_{name}"])
        base = float(baseline[name])
        pert = float(perturbed[name])
        result[f"paired_valid_{name}"] = valid
        result[f"baseline_{name}"] = base
        result[f"perturbed_{name}"] = pert
        result[f"delta_{name}"] = pert - base if valid else float("nan")
    result["paired_valid"] = all(result[f"paired_valid_{name}"] for name in ("forward_distance", "max_height", "landing_vz"))
    return result


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Group raw paired effects without fitting a predictor."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in records:
        if record.get("branch_kind") != "intervention":
            continue
        key = (
            record["anchor_relative_to_takeoff"],
            record["joint_group"],
            record["alpha"],
            record["intervention_sign"],
        )
        grouped.setdefault(key, []).append(record)

    report: dict[str, Any] = {}
    for key, values in sorted(grouped.items()):
        valid = [value for value in values if value["paired_valid"]]
        label = f"anchor={key[0]}/group={key[1]}/alpha={key[2]}/sign={key[3]:+d}"
        row: dict[str, Any] = {"N": len(valid), "N_total": len(values)}
        for metric in ("forward_distance", "max_height", "landing_vz"):
            data = torch.tensor([value[f"delta_{metric}"] for value in valid], dtype=torch.float64)
            row[f"delta_{metric}_mean"] = float(data.mean()) if data.numel() else float("nan")
            row[f"delta_{metric}_std"] = float(data.std(unbiased=False)) if data.numel() else float("nan")
            row[f"delta_{metric}_median"] = float(data.median()) if data.numel() else float("nan")
        for flag in ("fall", "stable_landing"):
            base = torch.tensor([value[f"baseline_{flag}"] for value in valid], dtype=torch.float64)
            pert = torch.tensor([value[f"perturbed_{flag}"] for value in valid], dtype=torch.float64)
            row[f"baseline_{flag}_rate"] = float(base.mean()) if base.numel() else float("nan")
            row[f"perturbed_{flag}_rate"] = float(pert.mean()) if pert.numel() else float("nan")
            row[f"delta_{flag}_rate"] = float((pert - base).mean()) if base.numel() else float("nan")
        report[label] = row
    return report



def temporal_window_mask(horizon: int, window: str) -> torch.Tensor:
    """Return the fixed Phase 11.1 early/mid/late intervention mask."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    bounds = {
        "full": (0, horizon),
        "early": (0, min(5, horizon)),
        "mid": (min(5, horizon), min(15, horizon)),
        "late": (min(15, horizon), horizon),
    }
    if window not in bounds:
        raise ValueError(f"Unknown temporal window: {window}")
    start, end = bounds[window]
    if start >= end:
        raise ValueError(f"Temporal window {window} is empty for horizon={horizon}")
    mask = torch.zeros(horizon, dtype=torch.bool)
    mask[start:end] = True
    return mask


def build_candidate_action_sequence(
    nominal: torch.Tensor,
    action_std: torch.Tensor,
    joint_indices: list[int],
    *,
    alpha: float,
    sign: int,
    intervention_kind: str,
    temporal_window: str,
    sequence_profile: str,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build an anchor-known action sequence for a paired simulator branch."""
    if nominal.ndim != 2 or action_std.shape != nominal.shape[1:]:
        raise ValueError("Expected nominal [H,A] and action_std [A]")
    if sign not in (-1, 1) or alpha <= 0.0:
        raise ValueError("sign must be +/-1 and alpha must be positive")
    if not joint_indices:
        raise ValueError("joint_indices must not be empty")
    mask = temporal_window_mask(nominal.shape[0], temporal_window)
    active = torch.nonzero(mask, as_tuple=False).flatten()
    weights = torch.zeros(nominal.shape[0], dtype=nominal.dtype)
    if sequence_profile == "constant":
        weights[active] = 1.0
    elif sequence_profile == "cosine":
        phase = torch.arange(1, active.numel() + 1, dtype=nominal.dtype)
        weights[active] = torch.sin(torch.pi * phase / (active.numel() + 1))
    else:
        raise ValueError(f"Unknown sequence profile: {sequence_profile}")
    candidate = nominal.clone()
    if intervention_kind == "group_scale":
        delta = torch.zeros_like(nominal)
        delta[:, joint_indices] = (
            float(sign) * float(alpha) * weights[:, None] * action_std[joint_indices][None]
        )
        candidate += delta
    elif intervention_kind == "gaussian":
        noise = torch.randn(nominal.shape, generator=generator, dtype=nominal.dtype)
        delta = torch.zeros_like(nominal)
        delta[:, joint_indices] = (
            float(sign) * float(alpha) * weights[:, None]
            * action_std[joint_indices][None] * noise[:, joint_indices]
        )
        candidate += delta
    elif intervention_kind == "dropout":
        if alpha > 1.0:
            raise ValueError("dropout alpha must be <= 1")
        scale = torch.ones_like(nominal)
        scale[:, joint_indices] -= float(sign) * float(alpha) * weights[:, None]
        candidate *= scale
        delta = candidate - nominal
    else:
        raise ValueError(f"Unknown intervention kind: {intervention_kind}")
    return candidate, delta, mask
