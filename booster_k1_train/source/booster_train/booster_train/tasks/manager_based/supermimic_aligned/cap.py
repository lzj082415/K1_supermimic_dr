"""Per-rollout hard cap and calibrated soft cap for SuperMimic.

Two weight rules share one update path:

* hard:  ``w_b = min(1, k * median(G) / G_b)``      (paper Eq. 5)
* soft:  ``w_b = 1 / (1 + (x_b / x0) ** alpha)``    (x_b = G_b / median)

The soft curve is calibrated offline by ``Runner.calibrate_softcap``: two
independent noisy rollouts per start state estimate the optimal shrinkage
``E<g,g'> / E||g||^2`` per gradient-norm band; a smooth monotone curve is
fitted to those band estimates.

The second pass re-evaluates the actor on the *stored* observations.  This
matters for the DR runner: its ``_actor_history`` resamples observation noise
on every call, so recomputing the observation in the second pass would use a
different noise draw and break the gradient.
"""
import json
import math

import torch
from torch import nn

from booster_train.tasks.manager_based.supermimic_legacy.rewards import REWARD_NAMES

from .representation import aux_state, goals_from_reference, represent
from .rho_table import estimate_rho, stack_action_grads

# --------------------------------------------------------------------------- weights
def hard_weights(norms, k=10.0):
    median = norms.median().clamp_min(1e-12)
    return (k * median / norms.clamp_min(1e-12)).clamp(max=1.0), median


def soft_weights(norms, curve):
    """``curve`` is a dict with x0/alpha, or a (x0, alpha) pair."""
    if isinstance(curve, dict):
        x0, alpha = float(curve['x0']), float(curve['alpha'])
    else:
        x0, alpha = float(curve[0]), float(curve[1])
    median = norms.median().clamp_min(1e-12)
    x = norms / median
    return 1.0 / (1.0 + (x / max(x0, 1e-6)).pow(alpha)), median


def cap_weights(norms, cfg, curve=None):
    if cfg.cap_mode == 'hard':
        weights, median = hard_weights(norms, cfg.cap_k)
    elif cfg.cap_mode == 'soft':
        if curve is None:
            raise ValueError('soft cap needs a calibration curve')
        weights, median = soft_weights(norms, curve)
    else:
        raise ValueError(f'Unknown cap_mode {cfg.cap_mode!r}')
    target = getattr(cfg, 'cap_target_mean', None)
    if target is not None and target > 0:
        weights = (weights * (float(target) / weights.mean().clamp_min(1e-12))).clamp(max=1.0)
    return weights, median


# --------------------------------------------------------------------------- actor step
def _clip_step(learner, loss):
    params = [p for p in learner.actor.parameters() if p.requires_grad]
    learner.actor_opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = nn.utils.clip_grad_norm_(params, learner.cfg.grad_norm)
    if learner.cfg.actor_grad_value > 0:
        nn.utils.clip_grad_value_(params, learner.cfg.actor_grad_value)
    learner.actor_opt.step()
    return grad


def _action(actor, history, goal, noise):
    if noise is None:
        return actor(history, goal)
    mean, log_std = actor.distribution(history, goal)
    return mean + log_std.exp() * noise


# --------------------------------------------------------------------------- rollout
def _noise_scales(cfg, joints, device):
    """Sensor-noise half-widths for the actor observation.

    rep_state: [z, gravity3, v_b3, w_b3, q, dq]
    proprio:   [gravity3, w_b3, q, dq, last_action]
    """
    if cfg.actor_obs == 'rep_state':
        return torch.cat((
            torch.zeros(1, device=device),
            torch.full((3,), 0.05, device=device),
            torch.zeros(3, device=device),
            torch.full((3,), 0.2, device=device),
            torch.full((joints,), 0.01, device=device),
            torch.full((joints,), 0.5, device=device),
        ))
    return torch.cat((
        torch.full((3,), 0.05, device=device),
        torch.full((3,), 0.2, device=device),
        torch.full((joints,), 0.01, device=device),
        torch.full((joints,), 0.5, device=device),
        torch.zeros(joints, device=device),
    ))


def _noisy_observation(learner, history):
    if learner.cfg.actor_obs == 'rep_state':
        joints = (history.shape[-1] - 10) // 2
    else:
        joints = (history.shape[-1] - 6) // 3
    scales = _noise_scales(learner.cfg, joints, history.device)
    if scales.numel() != history.shape[-1]:
        raise ValueError(f'noise scales {scales.numel()} != observation {history.shape[-1]}')
    return history + (torch.rand_like(history) * 2 - 1) * scales


def rollout_grads(learner, state, context, phase, previous, noise='none', sigma=0.0):
    """Action gradients of one imagined rollout, optionally with probe noise.

    ``noise='obs'`` perturbs the actor observation only; the world model still
    sees the clean state.  ``noise='act'`` perturbs the action.  Used by the
    offline calibration, not by the training update.
    """
    cfg = learner.cfg
    aux, rep = aux_state(state), represent(state)
    actions = []
    survival = state.new_ones(state.shape[0])
    ret = state.new_zeros(state.shape[0])
    for t in range(cfg.horizon):
        world_goal, actor_goal = goals_from_reference(
            learner.reference, phase, aux[..., :3], aux[..., 3:7],
            cfg.goal_frames, cfg.goal_stride)
        history = learner._actor_history(rep, previous)
        if noise == 'obs':
            history = _noisy_observation(learner, history)
        if cfg.stochastic_policy:
            action, _ = learner.actor.sample(history, actor_goal)
            if noise == 'act':
                action = action + sigma * torch.randn_like(action)
        else:
            action = learner.actor(history, actor_goal)
            if noise == 'act':
                action = action + sigma * torch.randn_like(action)
        actions.append(action)
        next_aux, next_rep, reward, done, _ = learner.imagined_step(
            aux, rep, action, previous, context, phase)
        ret = ret + cfg.gamma ** t * survival * reward
        survival = survival * (1 - done)
        phase = torch.minimum(phase + 1, learner.reference.last_frame_of(phase))
        aux, rep, previous = next_aux, next_rep, action
    world_goal, _ = goals_from_reference(
        learner.reference, phase, aux[..., :3], aux[..., 3:7],
        cfg.goal_frames, cfg.goal_stride)
    bootstrap = learner.critic(learner._critic_features(rep, world_goal, context)).clamp(max=learner.value_max)
    objective = ret + cfg.gamma ** cfg.horizon * survival * bootstrap
    return torch.autograd.grad(objective.sum(), actions)


def grad_norm(grads):
    return torch.stack([g.flatten(1).norm(dim=1) for g in grads], 0).square().sum(0).sqrt()


def kalman_fuse_weights(z, r_min=1e-6):
    """Isotropic batch-KF weights for capped action-grad observations.

    ``z``: (B, D) stacked capped grads.  Measurement noise
    ``R_b = ||z_b - mean||^2 / D + r_min``; precision weights sum to 1.
    """
    if z.ndim != 2:
        raise ValueError(f'expected z shape (B, D), got {tuple(z.shape)}')
    batch, dim = z.shape
    if batch == 0:
        return z.new_empty(0)
    if batch == 1:
        return z.new_ones(1)
    mean = z.mean(0, keepdim=True)
    resid = (z - mean).square().sum(-1) / max(dim, 1)
    precision = 1.0 / (resid + float(r_min))
    return precision / precision.sum().clamp_min(1e-12)


# --------------------------------------------------------------------------- capped update
def improve_with_cap(learner, state, context, phase, previous, is_weight=None):
    cfg = learner.cfg
    learner.actor.train()
    learner.dynamics.train()
    for parameter in learner.dynamics.parameters():
        parameter.requires_grad_(False)

    aux, rep = aux_state(state), represent(state)
    ret = state.new_zeros(state.shape[0])
    entropy_return = torch.zeros_like(ret)
    survival = torch.ones_like(ret)
    term_total = state.new_zeros(len(REWARD_NAMES))
    rollout = []
    actions, histories, goals, noises = [], [], [], []
    if is_weight is None:
        is_weight = ret.new_ones(ret.shape)
    else:
        is_weight = is_weight.detach().reshape(-1).to(dtype=ret.dtype)

    # Start-state critic value for ρ-table row indexing.
    with torch.no_grad():
        world_goal0, _ = goals_from_reference(
            learner.reference, phase, aux[..., :3], aux[..., 3:7],
            cfg.goal_frames, cfg.goal_stride)
        start_values = learner.critic(
            learner._critic_features(rep, world_goal0, context)).clamp(max=learner.value_max)

    seed_state = state
    seed_context = context
    seed_phase = phase
    seed_previous = previous

    for t in range(cfg.horizon):
        world_goal, actor_goal = goals_from_reference(
            learner.reference, phase, aux[..., :3], aux[..., 3:7],
            cfg.goal_frames, cfg.goal_stride)
        history = learner._actor_history(rep, previous)
        if cfg.stochastic_policy:
            mean, log_std = learner.actor.distribution(history, actor_goal)
            noise = torch.randn_like(mean)
            action = mean + log_std.exp() * noise
            entropy = (0.5 * math.log(2 * math.pi * math.e) + log_std).sum(-1)
        else:
            action = learner.actor(history, actor_goal)
            entropy = ret.new_zeros(ret.shape)
            noise = None
        actions.append(action)
        histories.append(history.detach())
        goals.append(actor_goal.detach())
        noises.append(None if noise is None else noise.detach())

        next_aux, next_rep, reward, done, term_values = learner.imagined_step(
            aux, rep, action, previous, context, phase)
        term_total = term_total + term_values.detach().mean(0)
        discount = cfg.gamma ** t * survival
        ret = ret + discount * reward
        entropy_return = entropy_return + discount * entropy
        rollout.append((learner._critic_features(rep, world_goal, context), reward, done))
        survival = survival * (1 - done)
        phase = torch.minimum(phase + 1, learner.reference.last_frame_of(phase))
        aux, rep, previous = next_aux, next_rep, action

    world_goal, _ = goals_from_reference(
        learner.reference, phase, aux[..., :3], aux[..., 3:7],
        cfg.goal_frames, cfg.goal_stride)
    learner.critic.requires_grad_(False)
    bootstrap = learner.critic(learner._critic_features(rep, world_goal, context)).clamp(max=learner.value_max)
    ret = ret + cfg.gamma ** cfg.horizon * survival * bootstrap
    objective = ret + cfg.entropy_alpha * entropy_return

    grads = torch.autograd.grad(objective.sum(), actions)
    raw_norms = grad_norm(grads)
    # Paper: weight by 1/q before applying the cap to the weighted norms.
    weighted_norms = raw_norms * is_weight
    weights, median = cap_weights(weighted_norms, cfg, getattr(learner, 'softcap', None))
    scale = weights * is_weight

    rho_hat = None
    rho_metrics = {}
    probe_pack = None
    rho_table = getattr(learner, 'rho_table', None)
    if getattr(cfg, 'rho_table', False) and rho_table is not None:
        # Predict with the *old* table, then optionally probe for an EMA update later.
        rho_hat = rho_table.lookup(start_values, raw_norms, median)
        scale = scale * rho_hat
        rho_metrics = {
            'Policy/rho_hat_mean': rho_hat.mean().detach(),
            'Policy/rho_hat_min': rho_hat.min().detach(),
            'Policy/start_value_mean': start_values.mean().detach(),
        }
        probe_every = max(1, int(getattr(cfg, 'rho_probe_interval', 1)))
        if learner.updates % probe_every == 0:
            batch = int(raw_norms.shape[0])
            probe_n = min(int(cfg.rho_probe_size), batch)
            probe_idx = torch.randperm(batch, device=raw_norms.device)[:probe_n]
            # Two independent noisy imaginations under the same policy → ρ.
            if cfg.stochastic_policy:
                # Main rollout already sampled once; second pass redraws Gaussian noise.
                g1 = [g.detach() for g in grads]
                g1_stack = stack_action_grads(g1)[probe_idx]
                g2 = rollout_grads(
                    learner, seed_state[probe_idx], seed_context[probe_idx],
                    seed_phase[probe_idx], seed_previous[probe_idx],
                    noise='none', sigma=0.0)
            else:
                # Deterministic actor: probe with independent action noise draws.
                sigma = float(cfg.action_noise_std)
                g1 = rollout_grads(
                    learner, seed_state[probe_idx], seed_context[probe_idx],
                    seed_phase[probe_idx], seed_previous[probe_idx],
                    noise='act', sigma=sigma)
                g1_stack = stack_action_grads([g.detach() for g in g1])
                g2 = rollout_grads(
                    learner, seed_state[probe_idx], seed_context[probe_idx],
                    seed_phase[probe_idx], seed_previous[probe_idx],
                    noise='act', sigma=sigma)
            rho = estimate_rho(
                g1_stack, stack_action_grads([g.detach() for g in g2]))
            probe_pack = {
                'values': start_values[probe_idx].detach(),
                'norms': raw_norms[probe_idx].detach(),
                'median': median.detach(),
                'rho': rho.detach(),
            }
            rho_metrics['Policy/rho_probe_mean'] = rho.mean().detach()
            rho_metrics['Policy/rho_probe_min'] = rho.min().detach()

    omega = None
    kf_metrics = {}
    if getattr(cfg, 'grad_kf', False):
        # z_b = concat_t(scale_b * g_b^t); KF precision weights replace uniform 1/B.
        stacked = torch.cat([scale[:, None] * g.detach() for g in grads], dim=-1)
        omega = kalman_fuse_weights(stacked, r_min=cfg.grad_kf_r_min)
        # Entropy of omega relative to log B (1 = uniform).
        log_b = math.log(max(omega.numel(), 2))
        kf_metrics = {
            'Policy/grad_kf_entropy': -(omega * omega.clamp_min(1e-12).log()).sum() / log_b,
            'Policy/grad_kf_omega_max': omega.max().detach(),
            'Policy/grad_kf_resid_med': (stacked - stacked.mean(0)).square().sum(-1).median().detach()
            / max(stacked.shape[-1], 1),
        }

    learner.actor_opt.zero_grad(set_to_none=True)
    for t in range(cfg.horizon):
        action = _action(learner.actor, histories[t], goals[t], noises[t])
        per = -(scale[:, None] * grads[t].detach() * action).sum(-1)
        if omega is None:
            loss = per.mean()
        else:
            loss = (omega * per).sum()
        loss.backward()
    params = [p for p in learner.actor.parameters() if p.requires_grad]
    actor_grad = nn.utils.clip_grad_norm_(params, cfg.grad_norm)
    if cfg.actor_grad_value > 0:
        nn.utils.clip_grad_value_(params, cfg.actor_grad_value)
    learner.actor_opt.step()

    features, rewards, dones = [torch.stack(column, 0) for column in zip(*rollout)]
    with torch.no_grad():
        values = learner.critic(features.flatten(0, 1)).reshape(cfg.horizon, -1).clamp(max=learner.value_max)
        last_value = bootstrap.detach()
        returns = torch.empty_like(values)
        advantage, nxt = 0, last_value
        for t in reversed(range(cfg.horizon)):
            alive = 1 - dones[t]
            delta = rewards[t] + alive * cfg.gamma * nxt - values[t]
            advantage = delta + alive * cfg.gamma * cfg.gae_lambda * advantage
            returns[t] = (advantage + values[t]).clamp(max=learner.value_max)
            nxt = values[t]
    flat_features, flat_returns = features.flatten(0, 1).detach(), returns.flatten()
    # Tile IS weights across the horizon so critic rows match flattened features.
    flat_is = is_weight.repeat(cfg.horizon)
    usable = (flat_returns.shape[0] // cfg.critic_minibatches) * cfg.critic_minibatches
    order = torch.randperm(usable, device=flat_returns.device)
    learner.critic.requires_grad_(True)
    value_loss = flat_returns.new_zeros(())
    splits = order.view(cfg.critic_minibatches, -1)
    for _ in range(cfg.critic_epochs):
        for index in splits:
            err = (learner.critic(flat_features[index]) - flat_returns[index]).square()
            loss = (err * flat_is[index]).mean()
            _clip_critic(learner, loss)
            value_loss = value_loss + loss.detach()
    value_loss = value_loss / (cfg.critic_epochs * cfg.critic_minibatches)
    for parameter in learner.dynamics.parameters():
        parameter.requires_grad_(True)

    if probe_pack is not None and rho_table is not None:
        # Table update after the actor/critic step; prediction above used the old table.
        rho_table.update(
            probe_pack['values'], probe_pack['norms'], probe_pack['median'], probe_pack['rho'])
        rho_metrics['Policy/rho_table_filled'] = torch.isfinite(rho_table.table).float().mean().detach()

    learner.updates += 1
    result = {
        'Policy/imagined_return': ret.detach().mean(),
        'Policy/actor_grad_norm': actor_grad.detach(),
        'Policy/entropy': entropy_return.detach().mean(),
        'Policy/survival_at_horizon': survival.detach().mean(),
        'Loss/value_function': value_loss,
        'Policy/cap_mode': 1.0 if cfg.cap_mode == 'hard' else 2.0,
        'Policy/grad_median': median.detach(),
        'Policy/grad_p99': torch.quantile(raw_norms, 0.99).detach(),
        'Policy/grad_p995': torch.quantile(raw_norms, 0.995).detach(),
        'Policy/grad_max_over_median': (raw_norms.max() / median.clamp_min(1e-12)).detach(),
        'Policy/cap_weight_mean': weights.mean().detach(),
        'Policy/cap_binding': (weights < 0.999).float().mean().detach(),
        'Policy/cap_removed_norm': (1 - (weights * weighted_norms).sum() / weighted_norms.sum().clamp_min(1e-12)).detach(),
        'Policy/start_draw_is_mean': is_weight.mean().detach(),
        'Policy/raw_grad_median': raw_norms.median().detach(),
    }
    result.update(kf_metrics)
    result.update(rho_metrics)
    result.update({f'Imagined_Reward/{name}': value / cfg.horizon
                   for name, value in zip(REWARD_NAMES, term_total)})
    result['_raw_norms'] = raw_norms.detach()
    return result


def _clip_critic(learner, loss):
    params = [p for p in learner.critic.parameters() if p.requires_grad]
    learner.critic_opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(params, learner.cfg.grad_norm)
    learner.critic_opt.step()


# --------------------------------------------------------------------------- calibration
def fit_softcap(norms, dot, den, bands=8):
    """Fit ``w(x)=1/(1+(x/x0)^alpha)`` to band estimates of <g,g'>/||g||^2.

    ``norms``: (N,) pair norm; ``dot``: (N,) <g1,g2>; ``den``: (N,) mean squared
    norm.  Returns a JSON-serialisable dict.
    """
    norms = norms.detach().float().cpu()
    dot = dot.detach().float().cpu()
    den = den.detach().float().cpu().clamp_min(1e-12)
    median = norms.median().clamp_min(1e-12)
    x = norms / median
    edges = torch.quantile(x, torch.linspace(0, 1, bands + 1))[1:-1]
    index = torch.bucketize(x, edges)
    xs, ws, ns = [], [], []
    for band in range(bands):
        mask = index == band
        count = int(mask.sum())
        if count < 4:
            continue
        weight = (dot[mask].sum() / den[mask].sum()).clamp(0.0, 1.0)
        xs.append(float(x[mask].mean()))
        ws.append(float(weight))
        ns.append(count)
    if len(xs) < 2:
        raise RuntimeError('not enough calibration bands')
    xs_t = torch.tensor(xs)
    ws_t = torch.tensor(ws)
    ns_t = torch.tensor(ns, dtype=torch.float32)
    best = None
    for x0 in torch.logspace(-0.5, 1.7, 45):
        for alpha in torch.linspace(0.3, 6.0, 58):
            pred = 1.0 / (1.0 + (xs_t / x0).pow(alpha))
            error = ((pred - ws_t).square() * ns_t).sum()
            if best is None or error < best[0]:
                best = (float(error), float(x0), float(alpha))
    _, x0, alpha = best
    soft = 1.0 / (1.0 + (x / x0).pow(alpha))
    hard = (10.0 / x).clamp(max=1.0)
    return {
        'x0': x0,
        'alpha': alpha,
        'median': float(median),
        'bands': [{'x': xs[i], 'w': ws[i], 'n': ns[i]} for i in range(len(xs))],
        'soft_mean_w': float(soft.mean()),
        'hard_mean_w': float(hard.mean()),
    }


def save_softcap(path, curve, **extra):
    payload = dict(curve)
    payload.update(extra)
    with open(path, 'w') as handle:
        json.dump(payload, handle, indent=2)
    return payload
