#!/usr/bin/env python3
# Copyright (c) 2025, Booster Project Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a DiT diffusion model on motion capture trajectories.

The data is loaded from one or more .npz / .csv / GMR .pkl files (or directories /
globs configured via ``data_files``). Sequences are extracted with a **per-clip**
sliding window (never across file boundaries), optionally resampled to a
target FPS, normalized, and used to train a DDPM-style DiT (epsilon / score
matching objective).

Expected CSV layout (GMR ``batch_gmr_pkl_to_csv`` export):
    root_pos(3) + root_quat_xyzw(4) + dof_pos(N)   # typically N=22 → 29 dims

Reference:
    DDPM: Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020.
    DiT:  Peebles & Xie, "Scalable Diffusion Models with Transformers", ICCV 2023.
    SMP:  Mu et al., "Reusable Score-Matching Motion Priors", 2025.

Usage:
    # Long-jump retargeted CSVs (recommended)
    python scripts/rsl_rl/train_diffusion.py \\
        --config source/booster_train/config/diffusion_k1_long_jump.yaml

    # Legacy single-file config
    python scripts/rsl_rl/train_diffusion.py \\
        --config source/booster_train/config/diffusion_k1.yaml

    # Override device
    python scripts/rsl_rl/train_diffusion.py \\
        --config source/booster_train/config/diffusion_k1_long_jump.yaml --device cuda
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

# -- project imports -----------------------------------------------------------
# Allow running from project root
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from rsl_rl.networks import DiTDiffusionModel  # noqa: E402

# Workspace root (parent of booster_train) — relative data paths resolve here.
_DATA_BASE = os.path.dirname(_project_root)


# --------------------------------------------------------------------------- #
#  Data helpers
# --------------------------------------------------------------------------- #


def resolve_data_files(data_files: list[str] | str, data_base: str) -> list[str]:
    """Expand file / directory / glob entries into a sorted list of paths.

    Relative paths are resolved against ``data_base`` (repo workspace root).
    Directories expand to ``*.csv``, ``*.npz``, and ``*.pkl`` (non-recursive).
    """
    if isinstance(data_files, str):
        data_files = [data_files]

    resolved: list[str] = []
    for entry in data_files:
        path = entry if os.path.isabs(entry) else os.path.join(data_base, entry)
        if any(ch in path for ch in "*?[]"):
            matches = sorted(glob.glob(path))
            if not matches:
                raise FileNotFoundError(f"Glob matched no files: {entry} (resolved: {path})")
            resolved.extend(matches)
            continue

        if os.path.isdir(path):
            matches = sorted(
                glob.glob(os.path.join(path, "*.csv"))
                + glob.glob(os.path.join(path, "*.npz"))
                + glob.glob(os.path.join(path, "*.pkl"))
            )
            if not matches:
                raise FileNotFoundError(f"No .csv/.npz/.pkl files in directory: {path}")
            resolved.extend(matches)
            continue

        if not os.path.isfile(path):
            raise FileNotFoundError(f"Motion file not found: {entry} (resolved: {path})")
        resolved.append(path)

    unique: list[str] = []
    seen: set[str] = set()
    for p in resolved:
        rp = os.path.realpath(p)
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def _parse_csv_motion(file_path: str) -> np.ndarray:
    """Load a motion CSV, repairing rare mangled scientific-notation tokens.

    Some GMR exports contain tokens like ``1.23e8-02`` instead of ``1.23e-02``.
    """
    import re

    mangled = re.compile(r"^([0-9.]+)[eE]\d+(-[0-9]+)$")

    rows: list[list[float]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            vals: list[float] = []
            for tok in line.split(","):
                tok = tok.strip()
                m = mangled.match(tok)
                if m is not None:
                    tok = f"{m.group(1)}e{m.group(2)}"
                try:
                    vals.append(float(tok))
                except ValueError as exc:
                    raise ValueError(
                        f"Cannot parse float '{tok}' in {file_path}:{line_idx}"
                    ) from exc
            rows.append(vals)

    if not rows:
        raise ValueError(f"Empty CSV: {file_path}")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError(f"Inconsistent column count in {file_path}")
    return np.asarray(rows, dtype=np.float32)


def load_motion_file(file_path: str, key: str = "joint_pos") -> np.ndarray:
    """Load per-frame motion data from a .npz, .csv, or GMR .pkl file.

    Args:
        file_path: Path to the data file.
            - ``.npz``: uses ``key`` to select the array.
            - ``.csv``: reads all columns as float32; ``key`` is ignored.
            - ``.pkl``: GMR robot motion dict → ``root_pos(3)+root_rot_xyzw(4)+dof_pos(N)``.
        key: Key of the array to load from .npz files.

    Returns:
        Array of shape ``(num_frames, per_frame_dim)``.
    """
    import pickle

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".npz":
        data = np.load(file_path, allow_pickle=True)
        if key not in data:
            available = list(data.keys())
            raise KeyError(f"Key '{key}' not found in {file_path}. Available keys: {available}")
        arr = data[key].astype(np.float32)
        while arr.ndim > 2:
            arr = arr.squeeze(0)

    elif ext == ".csv":
        try:
            arr = np.loadtxt(file_path, delimiter=",", dtype=np.float32)
        except ValueError:
            arr = _parse_csv_motion(file_path)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

    elif ext == ".pkl":
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict) or not all(k in data for k in ("root_pos", "root_rot", "dof_pos")):
            raise ValueError(
                f"GMR .pkl must contain root_pos/root_rot/dof_pos keys, got: "
                f"{list(data.keys()) if isinstance(data, dict) else type(data)}"
            )
        root_pos = np.asarray(data["root_pos"], dtype=np.float32)
        root_rot = np.asarray(data["root_rot"], dtype=np.float32)
        dof_pos = np.asarray(data["dof_pos"], dtype=np.float32)
        if root_pos.ndim != 2 or root_rot.ndim != 2 or dof_pos.ndim != 2:
            raise ValueError(f"Unexpected pkl array shapes in {file_path}")
        arr = np.concatenate([root_pos, root_rot, dof_pos], axis=-1)

    else:
        raise ValueError(f"Unsupported file format: {ext}. Expected .npz, .csv, or .pkl")

    return arr


def load_motion_clips(file_paths: list[str], key: str = "joint_pos") -> list[tuple[str, np.ndarray]]:
    """Load each motion file as an independent clip (no cross-file concat)."""
    clips: list[tuple[str, np.ndarray]] = []
    per_frame_dim: int | None = None

    for path in file_paths:
        print(f"    Loading: {path}")
        frames = load_motion_file(path, key)
        print(f"      → {frames.shape[0]} frames, {frames.shape[1]} dims")

        if per_frame_dim is None:
            per_frame_dim = int(frames.shape[1])
        elif frames.shape[1] != per_frame_dim:
            raise ValueError(
                f"Dimension mismatch: {path} has {frames.shape[1]} dims, "
                f"expected {per_frame_dim} dims."
            )
        clips.append((path, frames))

    return clips


def _ensure_quat_hemisphere(quats: np.ndarray) -> np.ndarray:
    """Flip consecutive quaternions so consecutive dots are non-negative."""
    q = quats.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0.0:
            q[i] = -q[i]
    return q


def resample_clip(
    frames: np.ndarray,
    source_fps: float,
    target_fps: float,
) -> np.ndarray:
    """Resample a clip from ``source_fps`` to ``target_fps``.

    For the standard >=7-D layout, root position / DoF use linear interpolation
    and root quaternion (indices 3:7) uses normalized lerp after hemisphere fixing.
    Other layouts fall back to per-dimension linear interpolation.
    """
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError(f"Invalid fps: source_fps={source_fps}, target_fps={target_fps}")
    if abs(source_fps - target_fps) < 1e-6 or frames.shape[0] <= 1:
        return frames.astype(np.float32, copy=True)

    num_frames, dim = frames.shape
    duration = (num_frames - 1) / float(source_fps)
    new_num = max(int(round(duration * float(target_fps))) + 1, 2)
    t_old = np.linspace(0.0, duration, num_frames, dtype=np.float64)
    t_new = np.linspace(0.0, duration, new_num, dtype=np.float64)
    out = np.zeros((new_num, dim), dtype=np.float32)

    if dim >= 7:
        for i in list(range(0, 3)) + list(range(7, dim)):
            out[:, i] = np.interp(t_new, t_old, frames[:, i]).astype(np.float32)
        quats = _ensure_quat_hemisphere(frames[:, 3:7].astype(np.float64))
        for j in range(4):
            out[:, 3 + j] = np.interp(t_new, t_old, quats[:, j]).astype(np.float32)
        norms = np.linalg.norm(out[:, 3:7], axis=1, keepdims=True).clip(min=1e-8)
        out[:, 3:7] = out[:, 3:7] / norms
    else:
        for i in range(dim):
            out[:, i] = np.interp(t_new, t_old, frames[:, i]).astype(np.float32)

    return out


def extract_sequences(frames: np.ndarray, seq_len: int, stride: int = 1) -> np.ndarray:
    """Extract overlapping sequences from a **single** clip via sliding window.

    Returns:
        Array of shape ``(num_sequences, seq_len, per_frame_dim)``.
        Empty with shape ``(0, seq_len, per_frame_dim)`` if the clip is too short.
    """
    num_frames, per_frame_dim = frames.shape
    if num_frames < seq_len:
        return np.zeros((0, seq_len, per_frame_dim), dtype=frames.dtype)

    sequences = [
        frames[start : start + seq_len] for start in range(0, num_frames - seq_len + 1, stride)
    ]
    return np.stack(sequences, axis=0)


def extract_sequences_per_clip(
    clips: list[tuple[str, np.ndarray]],
    seq_len: int,
    stride: int = 1,
) -> np.ndarray:
    """Slide windows inside each clip independently, then concatenate samples.

    Avoids illegal windows that would span two unrelated motions if clips were
    naively concatenated first.
    """
    all_sequences: list[np.ndarray] = []
    skipped = 0

    for path, frames in clips:
        seqs = extract_sequences(frames, seq_len=seq_len, stride=stride)
        if seqs.shape[0] == 0:
            skipped += 1
            print(
                f"    [WARN] Skipping {os.path.basename(path)}: "
                f"{frames.shape[0]} frames < seq_len={seq_len}"
            )
            continue
        print(f"    {os.path.basename(path)}: {seqs.shape[0]} windows")
        all_sequences.append(seqs)

    if not all_sequences:
        raise RuntimeError(
            f"No sequences extracted. Need clips with at least seq_len={seq_len} frames."
        )
    if skipped:
        print(f"[INFO] Skipped {skipped} clip(s) shorter than seq_len={seq_len}")

    return np.concatenate(all_sequences, axis=0)


def infer_quat_order_heuristic(frames: np.ndarray) -> str:
    """Heuristic: larger mean |w| suggests layout. Returns ``xyzw`` or ``wxyz``."""
    if frames.shape[1] < 7:
        return "n/a"
    q = frames[:, 3:7]
    mean_abs = np.mean(np.abs(q), axis=0)
    return "wxyz" if mean_abs[0] >= mean_abs[3] else "xyzw"


# --------------------------------------------------------------------------- #
#  Normalization
# --------------------------------------------------------------------------- #


class ZScoreNormalizer:
    """Online Z-score normalization with per-element mean/std.

    Mimics the behaviour of MimicKit's ``Normalizer``.
    """

    def __init__(self, shape: tuple[int, ...], device: torch.device, std_clip: float = 0.2):
        self._count = 0
        self._mean = torch.zeros(shape, device=device)
        self._std = torch.ones(shape, device=device)
        self._std_clip = std_clip
        self._min_var = 1e-8
        self._var_sum = torch.zeros(shape, device=device)

    def record(self, x: torch.Tensor) -> None:
        x_flat = x.reshape(-1, *self._mean.shape)
        n = x_flat.shape[0]
        if self._count == 0:
            self._mean = x_flat.mean(dim=0)
            self._var_sum = ((x_flat - self._mean) ** 2).sum(dim=0)
        else:
            old_mean = self._mean.clone()
            self._mean = old_mean + (x_flat - old_mean).sum(dim=0) / (self._count + n)
            delta = x_flat - self._mean
            self._var_sum += (delta * (x_flat - old_mean)).sum(dim=0)
        self._count += n
        var = self._var_sum / max(self._count - 1, 1)
        self._std = torch.sqrt(torch.clamp(var, min=self._min_var))
        self._std = torch.clamp(self._std, min=self._std_clip)

    def finalize(self) -> None:
        """Called after recording all stats; no-op for this simple normalizer."""
        pass

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / self._std

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._std + self._mean


# --------------------------------------------------------------------------- #
#  Diffusion helpers
# --------------------------------------------------------------------------- #


def make_scheduler(num_train_timesteps: int = 50) -> object:
    """Create a DDPM scheduler.

    Uses ``squaredcos_cap_v2`` schedule (same as MimicKit default).
    If ``diffusers`` is not available, falls back to a minimal built-in scheduler.
    """
    try:
        from diffusers import DDPMScheduler
    except ImportError:
        return _MinimalDDPMScheduler(num_train_timesteps)

    return DDPMScheduler(
        num_train_timesteps=num_train_timesteps,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
        clip_sample=False,
    )


class _MinimalDDPMScheduler:
    """Minimal DDPM scheduler when ``diffusers`` is unavailable."""

    def __init__(self, num_train_timesteps: int = 50, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.timesteps = list(reversed(range(num_train_timesteps)))
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.prediction_type = "epsilon"

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        device = original_samples.device
        alphas_cumprod = self.alphas_cumprod.to(device)
        sqrt_alpha = alphas_cumprod[timesteps].sqrt()
        sqrt_one_minus_alpha = (1.0 - alphas_cumprod[timesteps]).sqrt()
        while sqrt_alpha.dim() < original_samples.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        return sqrt_alpha * original_samples + sqrt_one_minus_alpha * noise

    def step(self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor):
        """DDPM reverse step: x_t → x_{t-1}."""
        device = sample.device
        alphas_cumprod = self.alphas_cumprod.to(device)

        t = timestep
        alpha_t = alphas_cumprod[t]
        alpha_t_prev = alphas_cumprod[t - 1] if t > 0 else torch.tensor(1.0, device=device)

        pred_x0 = (sample - (1 - alpha_t).sqrt() * model_output) / alpha_t.sqrt()
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
        pred_dir = (1 - alpha_t_prev).sqrt() * model_output
        prev_sample = alpha_t_prev.sqrt() * pred_x0 + pred_dir
        return _StepOutput(prev_sample=prev_sample, pred_original_sample=pred_x0)


class _StepOutput:
    """Minimal replacement for diffusers scheduler step output."""

    __slots__ = ("prev_sample", "pred_original_sample")

    def __init__(self, prev_sample: torch.Tensor, pred_original_sample: torch.Tensor):
        self.prev_sample = prev_sample
        self.pred_original_sample = pred_original_sample


@torch.no_grad()
def generate_samples(
    model: DiTDiffusionModel,
    scheduler: object,
    normalizer: ZScoreNormalizer,
    num_samples: int,
    total_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate samples from the diffusion model (DDPM sampling)."""
    model.eval()
    x_t = torch.randn(num_samples, total_dim, device=device)

    for t in scheduler.timesteps:
        t_batch = torch.full((num_samples,), t, dtype=torch.long, device=device)
        noise_pred = model(x_t, t_batch)
        scheduler_output = scheduler.step(noise_pred, t, x_t)
        x_t = scheduler_output.prev_sample

    model.train()
    return normalizer.unnormalize(x_t)


def _build_checkpoint_meta(args: argparse.Namespace, per_frame_dim: int, seq_len: int) -> dict:
    """Metadata stored in checkpoints for RL reward loading."""
    meta = dict(vars(args))
    meta.update(
        {
            "per_frame_dim": per_frame_dim,
            "seq_len": seq_len,
            "frame_layout": "root_pos(3)+root_quat_xyzw(4)+dof_pos(N)",
            "quat_order": getattr(args, "quat_order", "xyzw"),
            "source_fps": getattr(args, "source_fps", None),
            "target_fps": getattr(args, "target_fps", None),
        }
    )
    return meta


# --------------------------------------------------------------------------- #
#  Main training loop
# --------------------------------------------------------------------------- #


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    print(f"[INFO] Using device: {device}")

    # -- Resolve & load clips -------------------------------------------------
    data_files = resolve_data_files(args.data_files, _DATA_BASE)
    print(f"[INFO] Loading {len(data_files)} motion file(s):")
    clips = load_motion_clips(data_files, key=args.data_key)

    quat_order = getattr(args, "quat_order", "xyzw")
    inferred = infer_quat_order_heuristic(clips[0][1])
    print(f"[INFO] Config quat_order={quat_order}; heuristic on first clip={inferred}")
    if clips[0][1].shape[1] >= 7 and inferred != "n/a" and inferred != quat_order:
        print(
            f"[WARN] Quaternion order heuristic ({inferred}) differs from config "
            f"({quat_order}). GMR CSV exports are xyzw; reward side expects xyzw."
        )

    # -- Optional FPS resample (align with RL control rate) -------------------
    source_fps = float(getattr(args, "source_fps", 0.0) or 0.0)
    target_fps = float(getattr(args, "target_fps", 0.0) or 0.0)
    if source_fps > 0.0 and target_fps > 0.0 and abs(source_fps - target_fps) > 1e-6:
        print(f"[INFO] Resampling clips: {source_fps} Hz → {target_fps} Hz")
        resampled: list[tuple[str, np.ndarray]] = []
        for path, frames in clips:
            new_frames = resample_clip(frames, source_fps=source_fps, target_fps=target_fps)
            print(
                f"    {os.path.basename(path)}: {frames.shape[0]} → {new_frames.shape[0]} frames"
            )
            resampled.append((path, new_frames))
        clips = resampled
    else:
        print("[INFO] No FPS resampling (set both source_fps and target_fps to enable).")

    total_frames = sum(f.shape[0] for _, f in clips)
    per_frame_dim = clips[0][1].shape[1]
    print(f"[INFO] Total frames after preprocess: {total_frames}, dims/frame: {per_frame_dim}")

    # -- Per-clip sliding windows ---------------------------------------------
    print(f"[INFO] Extracting per-clip windows (seq_len={args.num_frames}, stride={args.stride}):")
    sequences = extract_sequences_per_clip(clips, seq_len=args.num_frames, stride=args.stride)
    num_sequences, seq_len, per_frame_dim = sequences.shape
    total_dim = seq_len * per_frame_dim
    print(f"[INFO] Extracted {num_sequences} sequences of shape ({seq_len}, {per_frame_dim})")
    print(f"[INFO] Total input dim: {total_dim}")

    data_flat = sequences.reshape(num_sequences, total_dim)
    data_tensor = torch.from_numpy(data_flat).to(device)

    # -- Normalization --------------------------------------------------------
    normalizer = ZScoreNormalizer(shape=(total_dim,), device=device, std_clip=args.std_clip)
    normalizer.record(data_tensor)
    normalized_data = normalizer.normalize(data_tensor)
    print(
        f"[INFO] Data normalized. mean={normalized_data.mean():.4f}, std={normalized_data.std():.4f}"
    )

    # -- Model ----------------------------------------------------------------
    model = DiTDiffusionModel(
        per_frame_dim=per_frame_dim,
        num_frames=seq_len,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    model.to(device)
    model.train()

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Model parameters: {num_params / 1e6:.2f} M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(num_train_timesteps=args.num_timesteps)
    ckpt_meta = _build_checkpoint_meta(args, per_frame_dim=per_frame_dim, seq_len=seq_len)

    # -- Logging --------------------------------------------------------------
    log_root = args.log_dir if os.path.isabs(args.log_dir) else os.path.join(_DATA_BASE, args.log_dir)
    log_dir = os.path.join(log_root, f"diffusion_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(log_dir, exist_ok=True)
    ckpt_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    sample_dir = os.path.join(log_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)
    print(f"[INFO] Logging to: {log_dir}")

    # -- Training loop --------------------------------------------------------
    data_size = normalized_data.shape[0]
    loss_history: list[float] = []

    for iteration in range(1, args.num_iterations + 1):
        indices = torch.randint(0, data_size, (args.batch_size,), device=device)
        x_0 = normalized_data[indices]

        t = torch.randint(0, args.num_timesteps, (args.batch_size,), device=device)
        noise = torch.randn_like(x_0)
        x_t = scheduler.add_noise(x_0, noise, t)
        noise_pred = model(x_t, t)
        loss = F.mse_loss(noise_pred, noise)

        optimizer.zero_grad()
        loss.backward()
        if args.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
        optimizer.step()

        loss_history.append(loss.item())

        if iteration % args.log_interval == 0 or iteration == 1:
            avg_loss = float(np.mean(loss_history[-args.log_interval :]))
            print(f"[{iteration:6d}/{args.num_iterations}] loss: {avg_loss:.6f}")

        if iteration % args.save_interval == 0:
            ckpt_path = os.path.join(ckpt_dir, f"model_iter{iteration:06d}.pt")
            torch.save(
                {
                    "iteration": iteration,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "normalizer_mean": normalizer._mean.detach().cpu(),
                    "normalizer_std": normalizer._std.detach().cpu(),
                    "loss_history": loss_history,
                    "args": ckpt_meta,
                },
                ckpt_path,
            )
            print(f"[INFO] Saved checkpoint: {ckpt_path}")

            gen_samples = generate_samples(
                model,
                scheduler,
                normalizer,
                num_samples=4,
                total_dim=total_dim,
                device=device,
            )
            gen_samples = gen_samples.reshape(4, seq_len, per_frame_dim).cpu().numpy()
            sample_path = os.path.join(sample_dir, f"samples_iter{iteration:06d}.npz")
            np.savez(
                sample_path,
                motion=gen_samples,
                joint_pos=gen_samples,  # backward-compatible key
                quat_order=quat_order,
                target_fps=target_fps if target_fps > 0 else source_fps,
            )
            print(f"[INFO] Saved generated samples: {sample_path}")

    final_path = os.path.join(log_dir, "model_final.pt")
    torch.save(
        {
            "iteration": args.num_iterations,
            "model_state_dict": model.state_dict(),
            "normalizer_mean": normalizer._mean.detach().cpu(),
            "normalizer_std": normalizer._std.detach().cpu(),
            "args": ckpt_meta,
        },
        final_path,
    )
    print(f"[INFO] Training complete. Final model saved to: {final_path}")


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments, loading defaults from the YAML config file."""
    parser = argparse.ArgumentParser(
        description="Train a DiT diffusion model on motion capture data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="source/booster_train/config/diffusion_k1_long_jump.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override the training device (cuda or cpu).",
    )

    cli_args = parser.parse_args()

    config_path = cli_args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)
    if not os.path.isfile(config_path):
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)

    print(f"[INFO] Loading config from: {config_path}")
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    args = argparse.Namespace(**cfg)
    # Defaults for optional keys (legacy yaml may omit them)
    if not hasattr(args, "source_fps"):
        args.source_fps = 0.0
    if not hasattr(args, "target_fps"):
        args.target_fps = 0.0
    if not hasattr(args, "quat_order"):
        args.quat_order = "xyzw"

    if cli_args.device is not None:
        args.device = cli_args.device

    return args


if __name__ == "__main__":
    args = parse_args()
    train(args)
