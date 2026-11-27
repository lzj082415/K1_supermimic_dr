"""Paper §IV-B: imagination starts drawn by predicted gradient norm.

A table over critic-value quantiles stores a running mean of rollout gradient
norms.  Candidates are scored by the critic, assigned a quantile, and drawn
with rate ``q`` from that table; each rollout is importance-weighted by
``1/q`` before the hard/soft cap.
"""
from __future__ import annotations

import torch

from .representation import aux_state, goals_from_reference, represent


class StartDrawTable:
    def __init__(self, quantiles=32, q_clip=30.0, ema_updates=200, norm_clip=30.0, device='cpu'):
        self.quantiles = int(quantiles)
        self.q_clip = float(q_clip)
        self.norm_clip = float(norm_clip)
        self.ema = 2.0 / float(ema_updates)
        self.device = torch.device(device)
        self.table = torch.ones(self.quantiles, device=self.device)
        self.updates = 0

    def rates(self):
        """Draw rate per quantile, clipped to a factor of ``q_clip`` around the median."""
        median = self.table.median().clamp_min(1e-12)
        return (self.table / median).clamp(1.0 / self.q_clip, self.q_clip)

    @torch.no_grad()
    def update(self, quantile_ids, norms, batch_median):
        """EMA-update table entries; norms above ``norm_clip * median`` count as that cap."""
        if quantile_ids.numel() == 0:
            return
        capped = norms.clamp(max=self.norm_clip * batch_median.clamp_min(1e-12))
        sums = torch.zeros_like(self.table)
        counts = torch.zeros_like(self.table)
        sums.scatter_add_(0, quantile_ids, capped)
        counts.scatter_add_(0, quantile_ids, torch.ones_like(capped))
        touched = counts > 0
        means = sums[touched] / counts[touched]
        self.table[touched] = (1 - self.ema) * self.table[touched] + self.ema * means
        self.updates += 1

    def state_dict(self):
        return {'table': self.table.detach().cpu(), 'updates': self.updates}

    def load_state_dict(self, data):
        self.table.copy_(data['table'].to(self.device))
        self.updates = int(data.get('updates', 0))


def quantile_ids_from_values(values, quantiles):
    """Assign each value to a quantile index in ``[0, quantiles)`` by rank within the batch."""
    n = values.numel()
    if n == 0:
        return values.new_empty(0, dtype=torch.long)
    order = values.argsort()
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(n, device=values.device)
    # Low critic value -> low index (hard starts).
    return (ranks.float() * quantiles / max(n, 1)).long().clamp(0, quantiles - 1)


@torch.no_grad()
def critic_values(learner, state, context, phase):
    """V(s) used to index the start-draw table."""
    aux, rep = aux_state(state), represent(state)
    world_goal, _ = goals_from_reference(
        learner.reference, phase, aux[..., :3], aux[..., 3:7],
        learner.cfg.goal_frames, learner.cfg.goal_stride)
    features = learner._critic_features(rep, world_goal, context)
    return learner.critic(features).clamp(max=learner.value_max)


@torch.no_grad()
def sample_start_draw(replay, learner, batch, device, table: StartDrawTable, candidates_mult=8):
    """Draw ``batch`` replay seeds with rates from ``table``; return seeds + IS weights."""
    cfg = learner.cfg
    candidates = int(batch) * int(candidates_mult)
    seeds = replay.sample_seeds(candidates, device)
    values = critic_values(learner, seeds['state'], seeds['context'], seeds['phase'])
    q_ids = quantile_ids_from_values(values, table.quantiles)
    rates = table.rates().to(device)
    probs = rates[q_ids]
    probs = probs / probs.sum().clamp_min(1e-12)
    chosen = torch.multinomial(probs, int(batch), replacement=True)
    is_weight = (1.0 / rates[q_ids[chosen]]).detach()
    out = {key: value[chosen] for key, value in seeds.items()}
    out['is_weight'] = is_weight
    out['quantile'] = q_ids[chosen]
    return out
