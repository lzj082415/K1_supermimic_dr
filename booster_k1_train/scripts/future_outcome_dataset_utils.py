"""Pure NumPy/torch helpers for Phase 10-B dataset collection."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

PERTURB_NONE = 0
PERTURB_GAUSSIAN = 1
PERTURB_LOWER_BODY_SCALE = 2
PERTURB_TARGETED_OFFSET = 3
PERTURB_TARGETED_SCALE = 4
GROUP_NONE = -1
GROUP_HIP = 0
GROUP_KNEE = 1
GROUP_ANKLE = 2
GROUP_LOWER_BODY = 3


def perturbation_table(mode: str) -> tuple[tuple[int, int, float], ...]:
    if mode == "nominal":
        return ((PERTURB_NONE, GROUP_NONE, 0.0),)
    if mode == "failure_enriched":
        table = [(PERTURB_GAUSSIAN, GROUP_NONE, x) for x in (0.50, 0.80, 1.00)]
        table += [(PERTURB_LOWER_BODY_SCALE, GROUP_LOWER_BODY, x) for x in (-0.30, 0.30)]
        for group in (GROUP_HIP, GROUP_KNEE, GROUP_ANKLE):
            table += [(PERTURB_TARGETED_SCALE, group, x) for x in (-0.30, 0.30)]
        return tuple(table)
    if mode != "perturbation":
        raise ValueError("mode must be nominal, perturbation, or failure_enriched")
    table = [(PERTURB_GAUSSIAN, GROUP_NONE, x) for x in (0.05, 0.10, 0.20, 0.30)]
    table += [(PERTURB_LOWER_BODY_SCALE, GROUP_LOWER_BODY, x) for x in (-0.20, -0.10, 0.10, 0.20)]
    for group in (GROUP_HIP, GROUP_KNEE, GROUP_ANKLE):
        table += [(PERTURB_TARGETED_OFFSET, group, x) for x in (-0.10, -0.05, 0.05, 0.10)]
    return tuple(table)


def resolve_joint_masks(joint_names: list[str], device: str | torch.device) -> torch.Tensor:
    lowered = [name.lower() for name in joint_names]
    masks = torch.zeros(4, len(joint_names), dtype=torch.bool, device=device)
    for group, token in enumerate(("hip_", "knee_", "ankle_")):
        ids = [i for i, name in enumerate(lowered) if token in name]
        if not ids:
            raise ValueError(f"Could not resolve group {group} from {joint_names}")
        masks[group, ids] = True
    masks[GROUP_LOWER_BODY] = masks[GROUP_HIP] | masks[GROUP_KNEE] | masks[GROUP_ANKLE]
    return masks


class ActionPerturber:
    """Apply a segment-fixed, tensorized intervention bank."""

    def __init__(self, mode: str, joint_masks: torch.Tensor, seed: int, action_std: torch.Tensor | None = None):
        table = perturbation_table(mode)
        self.joint_masks = joint_masks
        self.kinds = torch.tensor([x[0] for x in table], dtype=torch.long, device=joint_masks.device)
        self.groups = torch.tensor([x[1] for x in table], dtype=torch.long, device=joint_masks.device)
        self.magnitudes = torch.tensor([x[2] for x in table], device=joint_masks.device)
        self.generator = torch.Generator(device=joint_masks.device)
        self.generator.manual_seed(seed)
        if action_std is None:
            action_std = torch.ones(joint_masks.shape[1], device=joint_masks.device)
        self.action_std = action_std.to(device=joint_masks.device, dtype=torch.float32).clamp_min(1.0e-6)

    def condition_ids(self, env_ids: torch.Tensor, boundary_ids: torch.Tensor) -> torch.Tensor:
        return (env_ids + 17 * boundary_ids).remainder(self.kinds.numel())

    def metadata(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.kinds[ids], self.groups[ids], self.magnitudes[ids]

    def apply(self, actions: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        kinds, groups, magnitude = self.metadata(ids)
        result = actions.clone()
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype, generator=self.generator)
        result += (kinds == PERTURB_GAUSSIAN)[:, None] * magnitude[:, None] * noise * self.action_std[None]
        lower = self.joint_masks[GROUP_LOWER_BODY].to(actions.dtype)
        result += (
            (kinds == PERTURB_LOWER_BODY_SCALE)[:, None]
            * magnitude[:, None]
            * actions
            * lower[None]
        )
        selected = self.joint_masks[groups.clamp(min=0)].to(actions.dtype)
        result += (kinds == PERTURB_TARGETED_OFFSET)[:, None] * magnitude[:, None] * selected
        result += (kinds == PERTURB_TARGETED_SCALE)[:, None] * magnitude[:, None] * actions * selected
        return result


def validate_dataset(data: dict[str, np.ndarray]) -> dict[str, Any]:
    required = {
        "state_history", "action_history", "target_distance", "landing_distance",
        "landing_velocity", "max_com_height", "stable_landing", "fall",
        "label_validity", "valid_history", "anchor_type", "boundary_id", "source_policy_id",
        "perturbation_kind", "perturbation_group", "perturbation_magnitude",
    }
    missing = required.difference(data)
    if missing:
        raise KeyError(f"Missing fields: {sorted(missing)}")
    state, action = data["state_history"], data["action_history"]
    if state.ndim != 3 or action.ndim != 3 or state.shape[:2] != action.shape[:2]:
        raise ValueError("state/action histories must be compatible [N,T,D] arrays")
    count = state.shape[0]
    if any(value.shape[0] != count for value in data.values()):
        raise ValueError("All fields must share the sample dimension")
    if data["label_validity"].shape != (count, 5):
        raise ValueError("label_validity must be [N,5]")
    invalid_history = ~data["valid_history"].reshape(-1).astype(bool)
    if invalid_history.any():
        raise ValueError(f"{int(invalid_history.sum())} reset-boundary histories remain")
    finite_fields = (
        "state_history", "action_history", "target_distance", "landing_distance",
        "landing_velocity", "max_com_height",
    )
    nonfinite = {name: int((~np.isfinite(data[name])).sum()) for name in finite_fields}
    if any(nonfinite.values()):
        raise ValueError(f"Non-finite values found: {nonfinite}")
    takeoff = data["takeoff_detected"].reshape(-1).astype(bool)
    landing = data["landing_detected"].reshape(-1).astype(bool)
    stable = data["stable_landing"].reshape(-1).astype(bool)
    fall = data["fall"].reshape(-1).astype(bool)
    label_valid = data["label_validity"].astype(bool)
    distance = data["landing_distance"].reshape(-1)
    return {
        "samples": int(count),
        "history_length": int(state.shape[1]),
        "state_dim": int(state.shape[2]),
        "action_dim": int(action.shape[2]),
        "reset_boundary_samples": int(invalid_history.sum()),
        "nonfinite_values": nonfinite,
        "takeoff_rate": float(takeoff.mean()) if count else 0.0,
        "landing_rate": float(landing.mean()) if count else 0.0,
        "stable_landing_rate": float(stable.mean()) if count else 0.0,
        "fall_rate": float(fall.mean()) if count else 0.0,
        "target_distance_mean": float(data["target_distance"].mean()) if count else float("nan"),
        "landing_distance_mean": float(distance[label_valid[:, 0]].mean()) if label_valid[:, 0].any() else float("nan"),
        "label_valid_counts": {
            name: int(label_valid[:, i].sum())
            for i, name in enumerate(("landing_distance", "landing_velocity", "max_com_height", "stable_landing", "fall"))
        },
        "qualified_anchor_samples": int(data["anchor_type"].reshape(-1).sum()),
        "fallback_anchor_samples": int((data["anchor_type"].reshape(-1) == 0).sum()),
        "nominal_samples": int((data["perturbation_kind"].reshape(-1) == PERTURB_NONE).sum()),
        "perturbed_samples": int((data["perturbation_kind"].reshape(-1) != PERTURB_NONE).sum()),
    }


def merge_datasets(shards: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not shards:
        raise ValueError("At least one shard is required")
    keys = set(shards[0])
    if any(set(shard) != keys for shard in shards[1:]):
        raise ValueError("Dataset shard schemas differ")
    return {key: np.concatenate([shard[key] for shard in shards], axis=0) for key in sorted(keys)}
