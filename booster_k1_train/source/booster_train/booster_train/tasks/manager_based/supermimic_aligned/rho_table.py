"""Repeatability ρ table over log10(G / median), optionally crossed with V.

Two modes:

* ``use_value=True`` (default, legacy): rows are critic value V clamped to
  ``[0, v_max]`` in ``v_bins`` equal-width bins, cols are the 5 fixed
  log10(G/median) edges.  The V dimension was never shown to add information
  the gradient norm does not already carry -- the paper measures trust by band
  of G and finds the state adds nothing (Sec. IV-D) -- so this mode is kept
  only so old checkpoints load.

* ``use_value=False``: a single row, i.e. the table is a 1-D function of
  log10(G/median) only.  This is what ``--rho_no_value`` selects.

Cols in both modes: fixed log10(G/median) edges at -0.5, 0, 0.5, 1.0 (5 bins).
"""
from __future__ import annotations

import math

import torch


LOG10_EDGES = (-0.5, 0.0, 0.5, 1.0)


def stack_action_grads(grads):
    """Stack per-timestep action grads into (B, H*A)."""
    return torch.cat([g.flatten(1) for g in grads], dim=-1)


def estimate_rho(g1, g2):
    """Per-sample repeatability from two stacked action-grad vectors.

    μ = (g1+g2)/2,  N = ||g1-g2||²/2,  S = max(||μ||² - N/2, 0),
    ρ = S / (S + N + 1e-8).
    """
    mu = 0.5 * (g1 + g2)
    noise = (g1 - g2).square().sum(-1) * 0.5
    signal = (mu.square().sum(-1) - 0.5 * noise).clamp_min(0.0)
    return signal / (signal + noise + 1e-8)


def estimate_rho_multi(grads):
    """Repeatability from K >= 2 independent noisy rollouts of the same start.

    ``grads``: (K, B, H*A) stacked action grads, or a list of K (B, H*A).

        mu    = (1/K) sum_k g_k
        N     = (1/(K-1)) sum_k ||g_k - mu||^2      (unbiased noise power)
        S     = max(||mu||^2 - N/K, 0)
        rho   = S / (S + N + 1e-8)

    ``E||mu||^2 = ||mu_true||^2 + N/K``, hence the ``N/K`` correction; with
    K = 2 this reduces to ``estimate_rho`` above.
    """
    if not torch.is_tensor(grads):
        grads = torch.stack([g.detach().flatten(1) for g in grads], 0)
    if grads.ndim != 3:
        raise ValueError(f'expected (K, B, D) action grads, got {tuple(grads.shape)}')
    k = grads.shape[0]
    if k < 2:
        raise ValueError('rho needs at least two rollouts')
    mu = grads.mean(0)
    resid = grads - mu.unsqueeze(0)
    noise = resid.square().sum(-1).sum(0) / (k - 1)
    signal = (mu.square().sum(-1) - noise / k).clamp_min(0.0)
    return signal / (signal + noise + 1e-8)


def value_row_ids(values, v_max=10.0, v_bins=8):
    """Map critic values to row indices in ``[0, v_bins)``."""
    width = float(v_max) / int(v_bins)
    clamped = values.detach().float().clamp(0.0, float(v_max))
    # Top edge maps into the last bin.
    rows = (clamped / width).long().clamp(0, int(v_bins) - 1)
    return rows


def logg_col_ids(norms, median):
    """Map G / median into the 5 fixed log10 columns."""
    ratio = norms.detach().float() / median.detach().float().clamp_min(1e-12)
    log_ratio = torch.log10(ratio.clamp_min(1e-12))
    # bucketize with edges (-0.5, 0, 0.5, 1): 5 bins
    edges = torch.tensor(LOG10_EDGES, device=log_ratio.device, dtype=log_ratio.dtype)
    # right=True → bins (-inf,-0.5], (-0.5,0], (0,0.5], (0.5,1], (1,inf) adjusted:
    # first boundary strictly greater than x → matches [lo, hi) style for our edges.
    return torch.bucketize(log_ratio, edges, right=True).clamp(0, 4)


class RepeatabilityTable:
    def __init__(self, v_bins=8, v_max=10.0, ema=0.05, init_value=0.9, device='cpu',
                 use_value=True):
        self.ema = float(ema)
        self.init_value = float(init_value)
        self.use_value = bool(use_value)
        self.v_max = float(v_max)
        # 1-D mode collapses every start onto row 0, so the table stops being a
        # function of the critic's value.
        self.v_bins = int(v_bins) if self.use_value else 1
        self.cols = 5
        self.device = torch.device(device)
        # Prior fill; NaN cells (if any) still fall back to column / global mean.
        self.table = torch.full(
            (self.v_bins, self.cols), self.init_value, device=self.device)
        self.counts = torch.zeros((self.v_bins, self.cols), device=self.device)
        self.updates = 0

    def _rows(self, values):
        if not self.use_value:
            return torch.zeros_like(values.detach().float(), dtype=torch.long)
        return value_row_ids(values, self.v_max, self.v_bins)

    def _filled_mean(self, values):
        mask = torch.isfinite(values)
        if not bool(mask.any()):
            return values.new_tensor(1.0)
        return values[mask].mean()

    @torch.no_grad()
    def lookup(self, values, norms, median):
        """Predict ρ̂ for each sample from the current table (with fallbacks)."""
        rows = self._rows(values)
        cols = logg_col_ids(norms, median)
        pred = self.table[rows, cols].clone()
        missing = ~torch.isfinite(pred)
        if bool(missing.any()):
            col_means = []
            for c in range(self.cols):
                col_means.append(self._filled_mean(self.table[:, c]))
            col_means = torch.stack(col_means)
            global_mean = self._filled_mean(self.table)
            fallback = col_means[cols]
            # Empty column → global mean.
            empty_col = ~torch.isfinite(self.table).any(0)
            if bool(empty_col.any()):
                fallback = torch.where(empty_col[cols], global_mean, fallback)
            pred = torch.where(missing, fallback, pred)
        return pred.clamp(0.0, 1.0)

    @torch.no_grad()
    def update(self, values, norms, median, rho):
        """EMA-update cells; average duplicate (row,col) hits in this batch first."""
        if rho.numel() == 0:
            return
        rows = self._rows(values)
        cols = logg_col_ids(norms, median)
        rho = rho.detach().float().reshape(-1).to(self.device)
        rows = rows.to(self.device)
        cols = cols.to(self.device)
        # Aggregate mean ρ per cell for this batch.
        flat = rows * self.cols + cols
        sums = torch.zeros(self.v_bins * self.cols, device=self.device)
        counts = torch.zeros_like(sums)
        ones = torch.ones_like(rho)
        sums.scatter_add_(0, flat, rho)
        counts.scatter_add_(0, flat, ones)
        touched = counts > 0
        if not bool(touched.any()):
            return
        means = sums[touched] / counts[touched]
        idx = touched.nonzero(as_tuple=False).flatten()
        r = idx // self.cols
        c = idx % self.cols
        old = self.table[r, c]
        fresh = ~torch.isfinite(old)
        blended = torch.where(
            fresh, means,
            (1.0 - self.ema) * old + self.ema * means)
        self.table[r, c] = blended
        self.counts[r, c] += counts[touched]
        self.updates += 1

    def state_dict(self):
        return {
            'table': self.table.detach().cpu(),
            'counts': self.counts.detach().cpu(),
            'updates': self.updates,
            'v_bins': self.v_bins,
            'v_max': self.v_max,
            'ema': self.ema,
            'use_value': self.use_value,
        }

    def load_state_dict(self, data):
        self.table.copy_(data['table'].to(self.device))
        self.counts.copy_(data['counts'].to(self.device))
        self.updates = int(data.get('updates', 0))
