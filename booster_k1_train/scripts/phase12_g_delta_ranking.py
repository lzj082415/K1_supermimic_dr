#!/usr/bin/env python3
"""Frozen Phase 12-G Delta-Outcome ensemble inference for online control."""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
from typing import Any
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts/train_phase12_g_delta_predictor.py"


def _trainer():
    spec = importlib.util.spec_from_file_location("phase12_g_frozen_trainer", TRAINER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_models(paths: list[Path], device: torch.device) -> list[tuple[Any, Any]]:
    trainer = _trainer()
    models = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = trainer.DeltaOutcomePredictor().to(device)
        model.load_state_dict(payload["model"])
        model.eval()
        models.append((model, trainer.Norm(**payload["norm"])))
    if not models:
        raise ValueError("no Phase 12-G Delta-Outcome checkpoints")
    return models


def _tensor(values: list[float], device: torch.device, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device).reshape(shape)


def predict_delta(
    models: list[tuple[torch.nn.Module, Any]], current_state: torch.Tensor,
    nominal_future: torch.Tensor, candidate_future: torch.Tensor,
    correction_params: torch.Tensor, device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ensemble mean, per-seed outcomes, and diagnostic safety scores.

    Safety scores are returned for analysis only.  Phase 12-H does not use them
    as a hard gate.
    """
    count = candidate_future.shape[0]
    delta = candidate_future - nominal_future[None]
    predictions, safety = [], []
    with torch.inference_mode():
        for model, norm in models:
            state = (current_state.to(device) - _tensor(norm.state_mean, device, (1, -1))) / _tensor(norm.state_std, device, (1, -1))
            nominal = (nominal_future.to(device) - _tensor(norm.nominal_mean, device, (1, 1, -1))) / _tensor(norm.nominal_std, device, (1, 1, -1))
            action_delta = (delta.to(device) - _tensor(norm.delta_mean, device, (1, 1, 1, -1))) / _tensor(norm.delta_std, device, (1, 1, 1, -1))
            params = (correction_params.to(device) - _tensor(norm.param_mean, device, (1, 1, -1))) / _tensor(norm.param_std, device, (1, 1, -1))
            reg, logit = model(
                state.expand(1, -1), nominal,
                action_delta.reshape(1, count, *action_delta.shape[2:]),
                params.reshape(1, count, -1),
            )
            mean = _tensor(norm.target_mean, device, (1, 1, -1))
            std = _tensor(norm.target_std, device, (1, 1, -1))
            predictions.append((reg * std + mean)[0].cpu().numpy())
            safety.append(torch.sigmoid(logit)[0].cpu().numpy())
    per_seed = np.stack(predictions)
    safety_per_seed = np.stack(safety)
    return per_seed.mean(0), per_seed, safety_per_seed.mean(0)
