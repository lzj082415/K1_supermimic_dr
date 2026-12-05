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
from .rho_table import estimate_rho, estimate_rho_multi, stack_action_grads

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


def tau_weights(norms, rho_hat, cfg):
    """Cap whose threshold is set per rollout by the repeatability table.

    The paper caps every rollout at one level, ``k * med(G)``, and names that
    level chosen rather than derived (paper Sec. VII).  The ρ table measures,
    band by band, how much of a gradient a second rollout reproduces, so it can
    set that level instead:

        τ_b = k * ρ̂_b / max(ρ̂),   w_b = min(1, τ_b * med(G) / G_b).

    Normalising by ``max(ρ̂)`` keeps the most repeatable band at exactly the
    paper's k, so the low-norm rollouts the tests call real are untouched and
    only the band with the least support is capped harder.  Unlike multiplying
    the weight by ρ̂, which scales the whole update by the mean of the table
    (~0.45 here) and so is absorbed by the learning rate, this leaves a
    constant-ρ̂ table as the plain hard cap.
    """
    median = norms.median().clamp_min(1e-12)
    k = float(cfg.cap_k)
    top = rho_hat.max().clamp_min(1e-6)
    tau = (k * rho_hat / top).clamp_min(1e-6)
    weights = (tau * median / norms.clamp_min(1e-12)).clamp(max=1.0)
    return weights, median


def cap_weights(norms, cfg, curve=None, k=None):
    """Per-rollout weights. ``k`` overrides ``cfg.cap_k`` for the adaptive mode."""
    if cfg.cap_mode == 'hard':
        weights, median = hard_weights(norms, cfg.cap_k)
    elif cfg.cap_mode == 'adaptive':
        # The online controller supplies k; see adaptive_cap.py for why the
        # constant should not be fitted once and frozen.
        weights, median = hard_weights(norms, cfg.cap_k if k is None else k)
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


def _probe_noise(action, generator, block):
    """Gaussian action noise, drawn one ``[block, A]`` slice per probe seed.

    With ``block`` set, the rows are split into ``rows // block`` slices and
    slice ``j`` comes from seed ``generator.seed + j`` on a *fresh* generator.
    That makes the noise of probe ``j`` identical whether the probes are
    batched together or run one at a time — the RNG stream never depends on
    how many probes share the call.
    """
    if generator is None:
        return torch.randn_like(action)
    base = generator.initial_seed()
    rows, width = action.shape
    size = min(int(block), rows) if block else rows
    parts = []
    for j in range(rows // size):
        local = torch.Generator(device=action.device)
        local.manual_seed(base + j)
        parts.append(torch.randn((size, width), generator=local,
                                 device=action.device, dtype=action.dtype))
    return torch.cat(parts, 0) if len(parts) > 1 else parts[0]


def _paired_noise(action, seeds, step):
    """Per-row action noise, seed of row b taken from ``seeds[b]``.

    The repeats of one start are laid out as ``s * repeats + r``, so keying the
    generator on the row's start makes repeat 0 and repeat 1 independent draws
    of the same start, and keeps a given (start, repeat) reproducible.
    """
    width = action.shape[1]
    out = []
    for b in range(action.shape[0]):
        local = torch.Generator(device=action.device)
        local.manual_seed(int(seeds[b]) * 1000003 + int(step))
        out.append(torch.randn(width, generator=local, device=action.device,
                               dtype=action.dtype))
    return torch.stack(out, 0)


def rollout_grads(learner, state, context, phase, previous, noise='none', sigma=0.0,
                  noise_seed=None, probe_batch=None):
    """Action gradients of one imagined rollout, optionally with probe noise.

    ``noise='obs'`` perturbs the actor observation only; the world model still
    sees the clean state.  ``noise='act'`` perturbs the action.  Used by the
    offline calibration, not by the training update.

    ``noise_seed`` makes the draw reproducible; with ``probe_batch`` the rows
    are drawn as independent ``[probe_batch, A]`` blocks so a batched probe
    reproduces the per-probe loop exactly.
    """
    cfg = learner.cfg
    generator, noise_blocks = None, None
    if noise_seed is not None and noise == 'act':
        generator = torch.Generator(device=state.device)
        generator.manual_seed(int(noise_seed))
        noise_blocks = int(probe_batch) if probe_batch else None
    aux, rep = aux_state(state), represent(state)
    actions = []
    survival = state.new_ones(state.shape[0])
    ret = state.new_zeros(state.shape[0])
    for t in range(cfg.horizon):
        world_goal, actor_goal = goals_from_reference(
            learner.reference, phase, aux[..., :3], aux[..., 3:7],
            cfg.goal_frames, cfg.goal_stride)
        # Expose this rollout's own context rows so DR runners can apply the
        # per-env encoder bias at the correct batch size (rho probes roll out a
        # subset, so the runner's full-batch _obs_context would not broadcast).
        learner._rollout_context = context
        try:
            history = learner._actor_history(rep, previous)
        finally:
            learner._rollout_context = None
        if noise == 'obs':
            history = _noisy_observation(learner, history)
        if cfg.stochastic_policy:
            action, _ = learner.actor.sample(history, actor_goal)
            if noise == 'act':
                action = action + sigma * _probe_noise(action, generator, noise_blocks)
        else:
            action = learner.actor(history, actor_goal)
            if noise == 'act':
                action = action + sigma * _probe_noise(action, generator, noise_blocks)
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
def _probe_rho_two_pass(learner, seed_state, seed_context, seed_phase, seed_previous,
                        probe_idx, probe_n, main_grads):
    """ρ from two independent rollouts of the probed starts.

    Gaussian policy: the main rollout already holds one draw, so only a second
    (noise-free, mean-action) pass is needed. Deterministic policy: the main
    rollout is noise-free and cannot serve as a sample, so both passes draw
    their own action noise; they are fused into one ``[2N]`` batch so only one
    set of kernels is launched.
    """
    cfg = learner.cfg
    if cfg.stochastic_policy:
        g1_stack = stack_action_grads([g.detach() for g in main_grads])[probe_idx]
        g2 = rollout_grads(
            learner, seed_state[probe_idx], seed_context[probe_idx],
            seed_phase[probe_idx], seed_previous[probe_idx],
            noise='none', sigma=0.0)
        return estimate_rho(g1_stack, stack_action_grads([g.detach() for g in g2]))

    sigma = float(cfg.action_noise_std)
    doubled = torch.cat([probe_idx, probe_idx], 0)
    # noise_seed + probe_batch make _probe_noise draw block j from seed base+j,
    # so each half reproduces the standalone draw exactly instead of depending
    # on the fused batch width.
    probe_seed = int(torch.randint(0, 2 ** 62, (1,)).item())
    g_both = rollout_grads(
        learner, seed_state[doubled], seed_context[doubled],
        seed_phase[doubled], seed_previous[doubled],
        noise='act', sigma=sigma,
        noise_seed=probe_seed, probe_batch=probe_n)
    g_both = stack_action_grads([g.detach() for g in g_both])
    return estimate_rho(g_both[:probe_n], g_both[probe_n:])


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

    # Paired starts: every row gets probe noise drawn from a seed keyed on the
    # row's *start* and on the rollout index, so the repeats of one start see
    # independent draws while a given (start, repeat) is reproducible.
    repeats = int(getattr(cfg, 'rho_repeats', 1) or 1)
    paired = getattr(cfg, 'rho_probe_weighted', False) and repeats > 1
    if paired and not cfg.stochastic_policy:
        paired_sigma = float(cfg.action_noise_std)
        paired_base = max(1, int(getattr(learner, 'updates', 0))) * 1009 + repeats
        start_id = torch.arange(state.shape[0], device=state.device) // repeats
        repeat_id = torch.arange(state.shape[0], device=state.device) % repeats
        paired_seed = paired_base + start_id * repeats + repeat_id

    for t in range(cfg.horizon):
        world_goal, actor_goal = goals_from_reference(
            learner.reference, phase, aux[..., :3], aux[..., 3:7],
            cfg.goal_frames, cfg.goal_stride)
        history = learner._actor_history(rep, previous)
        if cfg.stochastic_policy:
            mean, log_std = learner.actor.distribution(history, actor_goal)
            if log_std is None:
                raise RuntimeError(
                    'stochastic_policy=True but actor is deterministic; '
                    'Actor must be built with cfg.stochastic_policy')
            noise = torch.randn_like(mean)
            action = mean + log_std.exp() * noise
            entropy = (0.5 * math.log(2 * math.pi * math.e) + log_std).sum(-1)
        else:
            action = learner.actor(history, actor_goal)
            if paired:
                action = action + paired_sigma * _paired_noise(action, paired_seed, t)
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
    rho_mode = str(getattr(cfg, 'rho_mode', 'scale'))
    rho_hat = None
    rho_metrics = {}
    probe_pack = None
    if (getattr(cfg, 'rho_table', False)
            and getattr(learner, 'rho_table', None) is not None
            and rho_mode == 'tau'):
        # Predict with the *old* table, then let it set the per-rollout threshold.
        # This replaces cap_weights below instead of scaling its output.
        rho_hat = learner.rho_table.lookup(
            start_values, raw_norms, raw_norms.median().clamp_min(1e-12))
        weights, median = tau_weights(weighted_norms, rho_hat, cfg)
        rho_metrics = {
            'Policy/rho_hat_mean': rho_hat.mean().detach(),
            'Policy/rho_hat_min': rho_hat.min().detach(),
            'Policy/rho_hat_max': rho_hat.max().detach(),
            'Policy/tau_mean': (float(cfg.cap_k) * rho_hat
                                / rho_hat.max().clamp_min(1e-6)).mean().detach(),
            'Policy/start_value_mean': start_values.mean().detach(),
        }
    else:
        controller = getattr(learner, 'adaptive_cap', None) if cfg.cap_mode == 'adaptive' else None
        if controller is not None:
            # Band statistics come from this update's gradients (as the step
            # uses them, so IS weighting is included). The agreement does not:
            # it comes from ``adaptive_repeat`` independent rollouts of a random
            # subset of starts, taken every ``adaptive_probe_every`` updates for
            # ~1-3% of a step. Between probes the controller carries its last
            # measurement forward, so a level change takes a few hundred
            # updates to act -- the scale at which repeatability really moves.
            sampler = getattr(learner, 'adaptive_pair', None)
            record = None
            if sampler is not None and sampler.due():
                record = sampler.sample(state, context, phase, seed_previous)
                if record is not None:
                    record = record[0]
            controller.observe(
                stack_action_grads([is_weight[:, None] * g.detach() for g in grads]),
                weighted_norms, paired=record)
            if sampler is not None:
                sampler.calls += 1
        if controller is not None:
            weights, median = controller.weights(weighted_norms)
            kept = ((weights * weighted_norms).sum()
                    / weighted_norms.sum().clamp_min(1e-12))
            controller.record(kept=float(kept))
        else:
            weights, median = cap_weights(
                weighted_norms, cfg, getattr(learner, 'softcap', None))
        if controller is not None:
            rho_metrics = {
                'Policy/adaptive_k': controller.k,
                'Policy/adaptive_k_target': controller.target(),
                'Policy/adaptive_k_min': controller.k_min,
                'Policy/adaptive_k_max': controller.k_max,
                'Policy/adaptive_beta': controller.beta,
                'Policy/adaptive_agreement_mean': controller.agreement.detach().mean(),
                'Policy/adaptive_agreement_min': controller.agreement.detach().min(),
                'Policy/adaptive_share_top': controller.share.detach()[-1],
                'Policy/adaptive_measured': float(controller.measured),
                'Policy/adaptive_kept': float(weights.mul(weighted_norms).sum()
                                              / weighted_norms.sum().clamp_min(1e-12)),
            }
    adaptive_metrics = rho_metrics
    scale = weights * is_weight

    rho_table = getattr(learner, 'rho_table', None)
    repeats = int(getattr(cfg, 'rho_repeats', 1) or 1)
    if getattr(cfg, 'rho_probe_weighted', False) and repeats > 1:
        # E: the batch already holds ``repeats`` rollouts per start, so the
        # second rollout is part of the update instead of a throw-away probe.
        # Row ``r`` of start ``s`` sits at ``s * repeats + r``.
        batch = int(raw_norms.shape[0])
        n_start = batch // repeats
        grouped = weighted_norms.view(n_start, repeats)
        # Threshold from ALL rows, so the cap call is comparable with the
        # unpaired B/D runs that take the median over their whole batch.
        _, median = cap_weights(weighted_norms, cfg, getattr(learner, 'softcap', None))
        # A start is graded by the worse of its two rollouts, so one blown-up
        # repeat cannot hide behind a healthy one -- but it is SHRUNK, not
        # dropped: the high-gradient start is usually the one that still carries
        # the corrective direction, and removing it loses that signal.
        start_norm = grouped.max(1).values
        if cfg.cap_mode == 'hard':
            weights_g = (float(cfg.cap_k) * median
                         / start_norm.clamp_min(1e-12)).clamp(max=1.0)
        else:
            if getattr(learner, 'softcap', None) is None:
                raise ValueError('soft cap needs a calibration curve')
            curve = learner.softcap
            x0, alpha = (float(curve['x0']), float(curve['alpha'])) \
                if isinstance(curve, dict) else (float(curve[0]), float(curve[1]))
            weights_g = 1.0 / (1.0 + (start_norm / median.clamp_min(1e-12)
                                      / max(x0, 1e-6)).pow(alpha))
        target = getattr(cfg, 'cap_target_mean', None)
        if target is not None and target > 0:
            weights_g = (weights_g * (float(target)
                                      / weights_g.mean().clamp_min(1e-12))).clamp(max=1.0)
        weights = weights_g[:, None].expand(n_start, repeats).reshape(batch)
        capped = weights_g < 0.999
        # rho from the start's own repeats (deterministic actor: probe noise is
        # keyed on the start, so the two draws are independent).  ``grads`` is a
        # list of H per-step tensors of shape (B, A); stack to (B, H*A) first.
        flat = stack_action_grads([g.detach() for g in grads]).view(n_start, repeats, -1)
        rho_start = estimate_rho(flat[:, 0], flat[:, 1])
        if float(getattr(cfg, 'rho_multi_floor', 0.0)) > 0:
            rho_start = rho_start.clamp_min(float(cfg.rho_multi_floor))
        # Same start -> same weight, applied to each of its rollouts.
        scale = weights * is_weight * rho_start[:, None].expand(n_start, repeats).reshape(batch)
        rho_metrics = {
            'Policy/rho_probe_weight_mean': rho_start.mean().detach(),
            'Policy/rho_probe_weight_min': rho_start.min().detach(),
            'Policy/rho_probe_weight_max': rho_start.max().detach(),
            'Policy/rho_start_capped': capped.float().mean().detach(),
            'Policy/rho_start_cap_weight_mean': weights_g[capped].mean().detach()
            if capped.any() else weights_g.new_zeros(()),
        }
    elif (getattr(cfg, 'rho_table', False) and rho_table is not None
          and rho_mode != 'tau'):
        # Predict with the *old* table, then optionally probe for an EMA update later.
        rho_hat = rho_table.lookup(start_values, raw_norms, median)
        scale = scale * rho_hat
        rho_metrics = {
            'Policy/rho_hat_mean': rho_hat.mean().detach(),
            'Policy/rho_hat_min': rho_hat.min().detach(),
            'Policy/start_value_mean': start_values.mean().detach(),
        }

    # The probe drives the EMA update in both modes: 'tau' sets the threshold
    # from it, 'scale' multiplies the weight by it.
    if (getattr(cfg, 'rho_table', False) and rho_table is not None):
        probe_every = max(1, int(getattr(cfg, 'rho_probe_interval', 1)))
        if learner.updates % probe_every == 0:
            batch = int(raw_norms.shape[0])
            probe_n = min(int(cfg.rho_probe_size), batch)
            probe_idx = torch.randperm(batch, device=raw_norms.device)[:probe_n]
            rho = _probe_rho_two_pass(learner, seed_state, seed_context, seed_phase,
                                      seed_previous, probe_idx, probe_n, grads)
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
    imagined_return = ret.detach().mean()
    survival_mean = survival.detach().mean()
    result = {
        'Policy/imagined_return': imagined_return,
        'Policy/actor_grad_norm': actor_grad.detach(),
        'Policy/entropy': entropy_return.detach().mean(),
        'Policy/survival_at_horizon': survival_mean,
        'Loss/value_function': value_loss,
        'Policy/cap_mode': {'hard': 1.0, 'soft': 2.0, 'adaptive': 3.0}.get(cfg.cap_mode, 0.0),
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
    result.update(adaptive_metrics)
    result.update(rho_metrics)
    result.update({f'Imagined_Reward/{name}': value / cfg.horizon
                   for name, value in zip(REWARD_NAMES, term_total)})
    result['_raw_norms'] = raw_norms.detach()
    return result


# --------------------------------------------------------------------------- rho-weighted update
def noisy_rollout_grads(learner, state, context, phase, previous, k, sigma):
    """K independent noisy rollouts in ONE ``[B*k]`` batched backward.

    Equivalence to the sequential loop is enforced two ways:

    * ``sigma=0`` gives bit-for-bit the same grads as k separate passes, which
      pins down that the batched world-model/actor math is identical.
    * each probe gets its own noise seed (``base + j``) and draws a ``[B, A]``
      block, so probe j sees exactly the noise a standalone run of probe j
      would see — the RNG stream never depends on how the probes are bundled.

    ``imagined_step``/``model_step`` are ``torch.compile(..., dynamic=False)``,
    so this probe shape compiles once and is reused; together with the main
    rollout that is two graphs per update instead of k+1.

    Returns ``(k, B, H*A)`` stacked action grads.
    """
    rows, k = state.shape[0], int(k)
    # ``repeat`` so probe j of start r sits at row j*rows + r, matching the
    # [k*rows, D] -> [k, rows, D] view.  Each j*rows block is one probe.
    idx = torch.arange(rows, device=state.device).repeat(k)
    base = max(1, int(getattr(learner, 'updates', 0))) * 1009 + k
    grads = rollout_grads(
        learner,
        state.index_select(0, idx), context.index_select(0, idx),
        phase.index_select(0, idx), previous.index_select(0, idx),
        noise='act', sigma=float(sigma),
        noise_seed=base, probe_batch=rows)
    return stack_action_grads([g.detach() for g in grads]).view(k, rows, -1)


def improve_with_rho_cap(learner, state, context, phase, previous):
    """Cap, drop the capped starts, measure rho on survivors, weight by rho.

    Deterministic actor only (``cfg.rho_multi``):

    1. one noise-free main rollout -> per-start grads ``g`` and norms ``G``;
    2. cap weights ``w = min(1, k*med(G)/G)``; starts with ``w < 1`` are dropped;
    3. each surviving start runs ``K = rho_multi_k`` independent noisy rollouts;
    4. ``rho`` from those K grads via ``estimate_rho_multi``;
    5. actor step on the main rollouts of the survivors, weighted by ``rho``.

    The main rollout is never one of the K samples: it is noise-free, so mixing
    it in would bias both ``mu`` and ``N``.  Dropped starts leave the batch
    entirely and are not merely zero weighted.

    Critic (GAE returns regression) and world-model fitting are untouched, so
    this path differs from ``improve_with_cap`` only in how surviving starts
    are weighted.
    """
    cfg = learner.cfg
    k_rho = int(cfg.rho_multi_k)
    sigma = float(cfg.rho_multi_sigma if cfg.rho_multi_sigma is not None
                  else cfg.action_noise_std)
    seed_phase, seed_previous = phase, previous

    learner.actor.train()
    learner.dynamics.train()
    for parameter in learner.dynamics.parameters():
        parameter.requires_grad_(False)

    aux, rep = aux_state(state), represent(state)
    ret = state.new_zeros(state.shape[0])
    survival = torch.ones_like(ret)
    term_total = state.new_zeros(len(REWARD_NAMES))
    rollout, actions, histories, goals = [], [], [], []

    for t in range(cfg.horizon):
        world_goal, actor_goal = goals_from_reference(
            learner.reference, phase, aux[..., :3], aux[..., 3:7],
            cfg.goal_frames, cfg.goal_stride)
        history = learner._actor_history(rep, previous)
        action = learner.actor(history, actor_goal)
        actions.append(action)
        histories.append(history.detach())
        goals.append(actor_goal.detach())
        next_aux, next_rep, reward, done, term_values = learner.imagined_step(
            aux, rep, action, previous, context, phase)
        term_total = term_total + term_values.detach().mean(0)
        ret = ret + cfg.gamma ** t * survival * reward
        rollout.append((learner._critic_features(rep, world_goal, context), reward, done))
        survival = survival * (1 - done)
        phase = torch.minimum(phase + 1, learner.reference.last_frame_of(phase))
        aux, rep, previous = next_aux, next_rep, action

    world_goal, _ = goals_from_reference(
        learner.reference, phase, aux[..., :3], aux[..., 3:7],
        cfg.goal_frames, cfg.goal_stride)
    learner.critic.requires_grad_(False)
    bootstrap = learner.critic(
        learner._critic_features(rep, world_goal, context)).clamp(max=learner.value_max)
    ret = ret + cfg.gamma ** cfg.horizon * survival * bootstrap

    objective = cfg.entropy_alpha * ret.new_zeros(ret.shape) + ret
    main_grads = [g.detach() for g in torch.autograd.grad(objective.sum(), actions)]
    raw_norms = grad_norm(main_grads)

    # Release the main-rollout graph NOW.  32 steps of activations at B=512 are
    # live until every reference dies; holding them while the B*K probe graph
    # is built is what pushed the 44 GB card into OOM.
    features_t = torch.stack([col[0] for col in rollout], 0).detach()
    rewards_t = torch.stack([col[1] for col in rollout], 0)
    dones_t = torch.stack([col[2] for col in rollout], 0)
    bootstrap_d = bootstrap.detach()
    imagined_return = ret.detach().mean()
    survival_mean = survival.detach().mean()
    del rollout, aux, rep, actions, ret, objective, survival, bootstrap
    weights, median = cap_weights(raw_norms, cfg, getattr(learner, 'softcap', None))

    # Shape-stable batch: capped starts stay in the forward pass with zero
    # weight instead of being removed.  Removing them changes the batch size
    # every step, which defeats torch.compile (and CUDA graphs) entirely.
    keep_mask = (weights >= (1.0 - 1e-6)).to(raw_norms.dtype)
    kept = int(keep_mask.sum())
    n_total = int(keep_mask.numel())
    # float divisor, so the mean is over survivors exactly (no 512-vs-500 shrink).
    keep_scale = keep_mask.sum().clamp_min(1.0)
    metrics = {
        'Policy/rho_capped_frac': raw_norms.new_tensor(1.0 - kept / max(n_total, 1)),
        'Policy/rho_kept': raw_norms.new_tensor(float(kept)),
        'Policy/grad_median': raw_norms.new_tensor(float(median)),
        'Policy/grad_mean': raw_norms.mean(),
        'Policy/grad_p99': torch.quantile(raw_norms, 0.99),
    }

    if kept > 0:
        # Full-batch probes; masked starts get rho = 0 and drop out of the grads.
        stacked = noisy_rollout_grads(
            learner, state, context, seed_phase, seed_previous, k_rho, sigma)
        rho = estimate_rho_multi(stacked) * keep_mask
        if cfg.rho_multi_floor > 0:
            rho = torch.where(keep_mask.bool(), rho.clamp_min(cfg.rho_multi_floor), rho)
        survivors = rho[keep_mask.bool()]
        metrics['Policy/rho_mean'] = survivors.mean()
        metrics['Policy/rho_std'] = survivors.std(unbiased=False)
        metrics['Policy/rho_min'] = survivors.min()
        metrics['Policy/rho_effective_batch'] = rho.sum() / kept

        # Actor gradient: the forward stays full-batch (fixed shape for compile),
        # but only survivors enter the mean, so the effective batch is exactly
        # the number of starts the cap kept this step.
        learner.actor_opt.zero_grad(set_to_none=True)
        for t in range(cfg.horizon):
            action = learner.actor(histories[t], goals[t])
            per = -(rho.unsqueeze(-1) * main_grads[t] * action).sum(-1)
            # keep_mask zeroes capped rows; dividing by kept (not n_total)
            # makes the step identical to "dropping them from the batch".
            per = (per * keep_mask).sum() / keep_scale
            per.backward()
        params = [p for p in learner.actor.parameters() if p.requires_grad]
        actor_grad = nn.utils.clip_grad_norm_(params, cfg.grad_norm)
        if cfg.actor_grad_value > 0:
            nn.utils.clip_grad_value_(params, cfg.actor_grad_value)
        learner.actor_opt.step()
    else:
        # Every start was capped: no repeatability to measure, skip the step.
        actor_grad = raw_norms.new_zeros(())
        metrics['Policy/rho_mean'] = raw_norms.new_tensor(0.0)
        metrics['Policy/rho_std'] = raw_norms.new_tensor(0.0)
        metrics['Policy/rho_min'] = raw_norms.new_tensor(0.0)
        metrics['Policy/rho_effective_batch'] = raw_norms.new_tensor(0.0)

    # ---- critic: GAE(lambda) return regression, identical to improve_with_cap
    features, rewards, dones = features_t, rewards_t, dones_t
    with torch.no_grad():
        values = learner.critic(features.flatten(0, 1)).reshape(cfg.horizon, -1)
        values = values.clamp(max=learner.value_max)
        returns = torch.empty_like(values)
        advantage, nxt = 0, bootstrap_d
        for t in reversed(range(cfg.horizon)):
            alive = 1 - dones[t]
            delta = rewards[t] + alive * cfg.gamma * nxt - values[t]
            advantage = delta + alive * cfg.gamma * cfg.gae_lambda * advantage
            returns[t] = (advantage + values[t]).clamp(max=learner.value_max)
            nxt = values[t]
    flat_features, flat_returns = features.flatten(0, 1).detach(), returns.flatten()
    usable = (flat_returns.shape[0] // cfg.critic_minibatches) * cfg.critic_minibatches
    order = torch.randperm(usable, device=flat_returns.device)
    learner.critic.requires_grad_(True)
    value_loss = flat_returns.new_zeros(())
    splits = order.view(cfg.critic_minibatches, -1)
    for _ in range(cfg.critic_epochs):
        for index in splits:
            err = (learner.critic(flat_features[index]) - flat_returns[index]).square()
            loss = err.mean()
            _clip_critic(learner, loss)
            value_loss = value_loss + loss.detach()
    value_loss = value_loss / (cfg.critic_epochs * cfg.critic_minibatches)
    for parameter in learner.dynamics.parameters():
        parameter.requires_grad_(True)

    learner.updates += 1
    metrics.update({
        'Policy/imagined_return': imagined_return,
        'Policy/actor_grad_norm': actor_grad,
        'Policy/survival_at_horizon': survival_mean,
        'Loss/value_function': value_loss,
        'Policy/actor_grad_p99': torch.quantile(raw_norms, 0.99),
    })
    metrics.update({f'Imagined_Reward/{name}': value / cfg.horizon
                    for name, value in zip(REWARD_NAMES, term_total)})
    metrics['_raw_norms'] = raw_norms.detach()
    return metrics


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
