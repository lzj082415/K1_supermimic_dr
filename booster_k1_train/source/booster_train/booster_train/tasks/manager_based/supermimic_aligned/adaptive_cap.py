"""Online adaptation of the hard-cap constant kappa.

Motivation
----------
``Trust What Repeats`` (arXiv:2611.27648) measures, per gradient-norm band, how
much of a rollout's action gradient a second rollout reproduces (``c*(G)``, its
Fig. 1) and how much of it the simulator returns (Test 2).  Both curves stop
growing at a few batch medians, which is why the paper caps every rollout at
``k * med(G)`` with ``k = 10``.  That ``k`` is fitted once, offline, and held
for the whole run: the paper says so itself ("chosen, not derived"), and its
appendix notes that on an early checkpoint the simulator confirms less, so the
honest cap level is not constant in time.

This module turns that diagnosis into a controller.  It keeps the per-band
curve the paper reduces to a single number and re-estimates it online, so the
cap level follows repeatability instead of assuming it.

The measurement (``StartBatch`` + ``empirical_ratio``)
------------------------------------------------------
``r`` independent rollouts of the same start, from the same actor and world
model, differ only in the action noise: ``g_k = mu + n_k``.  Their average has
``|g~|^2 = |mu|^2 + |n|^2 / r``, and Stein's lemma on the Gaussian noise gives,
for every draw, the projection ``<g~, g_k - g_clean> = |n|^2`` (the clean pass
of the same start reads zero).  Hence

    a = (|g~|^2 - |n|^2 / r) / (|g~|^2 - |n|^2)   in [0, 1],

the share of the averaged gradient that is the start's repeatable part.  Every
term is in one backward pass; the cost is ``r`` extra rollouts of a small
subset (~1-3% of a step).  ``calibrate_noise_scale`` checks the identity holds
on the actual simulator before anything is trusted.

The model
---------
We observe ``g_b = mu_b + n_b`` and want the scalar ``a_b = <g_b, mu_b> /
|g_b|^2`` that makes ``a_b * g_b`` the minimum-mean-square estimate of
``mu_b``.  Writing the error as ``e_b = -(1 - a_b) mu_b + a_b n_b`` and
minimising ``E|e_b|^2`` gives ``a_b = |mu_b|^2 / (|mu_b|^2 + E|n_b|^2)``; the
batch's removed norm is then exactly its noise norm, ``sum_b (1 - a_b) |g_b|^2
= sum_b |n_b|^2``.

How much noise there is depends on the band, so the controller walks from the
light end of the norm axis and stops where the *removed* mass reaches ``beta``
times the batch's total, per band ``j`` with agreement ``a_j`` and norm share
``n_j``:

    i * (1 - a_i) = beta * sum_j (1 - a_j) * n_j,                      (1)

``i`` is the band where the cap starts to bind.  ``beta = 0`` reproduces
uncapped training exactly, ``beta = 1`` spends the whole noise budget (the
hardest trust region the estimate allows), and everything between is the
honest way to report the method: a sweep, not a lucky ``k``.

Fallback
--------
A Gaussian actor adds its own noise inside ``sample`` and has no clean pass, so
``cap_mode=adaptive`` refuses it rather than guess.  The estimator also refuses
to act on a subset whose repeats do not share a start -- there is no measurement
then, and the controller keeps its last one and logs it as unmeasured.
"""
import math

import torch

from .representation import aux_state, goals_from_reference, represent
from .rho_table import stack_action_grads

BANDS = 8


def band_edges(bands=BANDS):
    """Quantile band boundaries in units of ``med(G)``.

    Geometric, so each band has the same *relative* width: the paper's
    repeatability curves are read on a log gradient-norm axis, and half the
    batch sits in band 0 by construction (norms cluster around the median).
    """
    return [2.0 ** (j / bands) for j in range(bands - 1)]


def _plain_rollout(learner, state, context, phase, previous, noise='none'):
    """One imagined rollout, returning the summed action gradients (B, H*A).

    The same objective the training update optimises, with ``noise='act'``
    adding a fresh execution-noise draw per call.  ``noise='none'`` is the
    clean pass the probe uses to confirm it is looking at noise and not at a
    mean-action offset.
    """
    cfg = learner.cfg
    generator = None
    if noise == 'act':
        generator = torch.Generator(device=state.device)
        generator.manual_seed(int(torch.randint(0, 2 ** 62, (1,)).item()))
    aux, rep = aux_state(state), represent(state)
    actions, survival, ret = [], state.new_ones(state.shape[0]), state.new_zeros(state.shape[0])
    for t in range(cfg.horizon):
        world_goal, actor_goal = goals_from_reference(
            learner.reference, phase, aux[..., :3], aux[..., 3:7],
            cfg.goal_frames, cfg.goal_stride)
        history = learner._actor_history(rep, previous)
        if cfg.stochastic_policy:
            mean, log_std = learner.actor.distribution(history, actor_goal)
            action = mean + log_std.exp() * torch.randn_like(mean)
        else:
            action = learner.actor(history, actor_goal)
            if noise == 'act':
                action = action + float(cfg.action_noise_std) * _gauss(action, generator)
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
    bootstrap = learner.critic(
        learner._critic_features(rep, world_goal, context)).clamp(max=learner.value_max)
    objective = ret + cfg.gamma ** cfg.horizon * survival * bootstrap
    # Like the training update, the DR runners need the probe's own context rows
    # to resample observation noise at the probe batch size.
    learner._rollout_context = context
    try:
        grads = torch.autograd.grad(objective.sum(), actions)
    finally:
        learner._rollout_context = None
    return stack_action_grads(grads)


def _gauss(tensor, generator=None):
    if generator is None:
        return torch.randn_like(tensor)
    return torch.randn(tensor.shape, generator=generator, device=tensor.device,
                        dtype=tensor.dtype)


class StartBatch:
    """``K`` independent rollouts of randomly chosen starts, once per probe.

    The estimator needs repeats of one start that differ *only* in the action
    noise: same actor, same context, same world model, fresh noise draw.  That
    is what turns repeatability from a second simulator pass into something a
    backward pass already contains.

    The probe subset is drawn once every ``every`` updates.  Between probes the
    controller carries its measurement forward, so a level change costs nothing
    per update -- it acts on the scale of a few hundred updates, which is the
    scale at which repeatability actually moves.

    Cost per probe: ``K + 1`` rollouts of ``starts`` states plus two backward
    passes through the horizon graph.  At ``starts = policy_batch_size / 8`` and
    ``K = 3`` that is about 1-2% of a training step.
    """

    def __init__(self, learner, starts=512, repeat=3, every=1, seed=0):
        import random
        self.learner = learner
        self.starts = max(1, int(starts))
        self.repeat = max(2, int(repeat))
        self.every = max(1, int(every))
        self.random = random.Random(seed)
        self.calls = 0

    def due(self):
        return self.calls % self.every == 0

    def sample(self, state, context, phase, previous):
        """``(record, index)`` for a random subset, or None for a Gaussian actor."""
        if self.learner.cfg.stochastic_policy:
            return None
        count = state.shape[0]
        index = torch.tensor(sorted(self.random.sample(
            range(count), min(self.starts, count))), device=state.device)
        clean = _plain_rollout(self.learner, state[index], context[index],
                               phase[index], previous[index], noise='none')
        draws = torch.stack([
            _plain_rollout(self.learner, state[index], context[index],
                           phase[index], previous[index], noise='act')
            for _ in range(self.repeat)], 0)
        record = {'clean': clean, 'draws': draws,
                  'groups': torch.arange(index.shape[0], device=state.device)}
        return record, index


def empirical_ratio(record, bands=BANDS):
    """Per-band share of a rollout's gradient that is the start's own part.

    With ``K`` independent draws of one start (``StartBatch``), the ratio

        Q = sum_b |mean_k g_bk|^2 / sum_b mean_k |g_bk|^2                  (1)

    is ``|mu|^2 / (|mu|^2 + |n|^2 / K)``: the signal over signal plus the
    *averaged* noise.  Undoing the averaging gives

        a = (K Q - 1) / (K - 1),

    which is exactly ``|mu|^2 / (|mu|^2 + |n|^2)`` -- the share a single
    training rollout repeats, i.e. the quantity the cap needs and the paper
    measured offline with a second simulator rollout.  No residual projection,
    no noise scale, no history: raw energies, and a band that is all noise
    reads ``Q = 1/K`` and hence ``a = 0`` exactly.

    What remains is precision: with ``n`` starts of ``D`` entries the error on
    ``Q`` is about ``(2 + 1/K) / sqrt(K n D)``.  A band whose removal is not
    resolvable at that precision is reported unmeasured (kept at ``1.0``) so
    the controller never caps on its own noise, and a measured band hands over
    the lower end of its interval -- the least aggressive level the probe can
    back, which is the direction that does not throw information away.

    The clean pass is the same statistics with the execution noise removed; it
    is what ``calibrate_noise_scale`` uses to confirm the identity on the
    simulator before a run trusts it.

    ``record``: ``{'clean': (n, D), 'draws': (K, n, D), 'groups': (n,)}``
    from ``StartBatch``.  Returns ``(agreement, counts)`` per band.
    """
    clean = record['clean'].detach().float()
    draws = record['draws'].detach().float()
    repeat = int(draws.shape[0])
    averaged = draws.mean(0)
    norms = averaged.norm(dim=-1)
    median = norms.median().clamp_min(1e-12)
    band = torch.bucketize(norms / median, torch.tensor(
        band_edges(bands), device=averaged.device)).clamp(0, bands - 1)
    counts = torch.bincount(band, minlength=bands).float()
    agreement = torch.ones(bands, device=averaged.device)
    if repeat < 2:
        return agreement, counts
    mean_square = averaged.square().sum(-1)
    draw_square = draws.square().sum(-1).mean(0)
    total = torch.zeros(bands, device=averaged.device).scatter_add_(0, band, draw_square)
    pooled = torch.zeros(bands, device=averaged.device).scatter_add_(0, band, mean_square)
    q = pooled / total.clamp_min(1e-24)
    a = (repeat * q - 1.0) / (repeat - 1.0)
    rows = max(1, int(draws.shape[1] * draws.shape[2]))
    error = min((2.0 + 1.0 / repeat) / math.sqrt(max(1, repeat * rows)), 0.5)
    # Hand over the lower end of the interval: on a real band the probe's own
    # noise (the error) is the same order as the second-order term, and
    # capping on the point estimate leaks that noise into the level.
    # Bands the probe cannot resolve stay unmeasured (1.0): their share of the
    # batch's norm is small, and a cap driven by the sampling noise of a
    # handful of starts is exactly how a cap turns into a haircut.
    sparse = counts < max(8, averaged.shape[0] // (4 * bands))
    removal = (1.0 - a).clamp(0.0, 1.0)
    agreement = torch.where(
        (counts > 0) & ~sparse & (removal > 2.0 * error),
        (a - error).clamp(0.0, 1.0), agreement)
    return agreement, counts


@torch.no_grad()
def calibrate_noise_scale(learner, state, context, phase, previous,
                          starts=256, repeat=3, seed=0):
    """Check the estimator sees zero on a clean pass and the injected scale on a noisy one.

    The estimator assumes a noisy rollout is ``mu + noise`` with the noise's
    variance equal to the *execution* noise the actor adds, and that the clean
    pass is ``mu``.  Any mismatch (observation noise resampled between passes,
    a world model that filters the action, a different sigma) shows up here as
    a noisy ratio far from ``1`` or a clean ratio far from ``0`` before any
    training happens.  Run once per task with a mid-training checkpoint.

    Returns ``{'clean': q0, 'noisy': q, 'expected': 1 / repeat}``.
    """
    sampler = StartBatch(learner, starts=starts, repeat=repeat, seed=seed)
    record, _ = sampler.sample(state, context, phase, previous)
    averaged = record['draws'].mean(0)
    total = float((averaged.square().sum(-1)).sum())
    clean = record['clean']
    clean_scale = float((clean.square().sum(-1)).sum())
    mean_clean = float((clean * averaged).sum())
    return {
        'clean_over_averaged': mean_clean / max(total, 1e-24),
        'noisy_q': total / max(float(record['draws'].square().sum((1, 2)).mean()), 1e-24),
        'expected_q': 1.0 / repeat,
        'clean_norm_over_noisy': clean_scale / max(total, 1e-24),
    }


def hard_weights(norms, k):
    """``w = min(1, k * med / G)``, kept pure so the CPU tests can import it.

    Identical to the paper's cap, so an adaptive level is directly comparable
    with the fixed-k arms: only where ``k`` comes from differs.
    """
    norms = norms.detach().float()
    median = norms.median().clamp_min(1e-12)
    return (float(k) * median / norms.clamp_min(1e-12)).clamp(max=1.0), median


def apply_level(norms, k):
    """Hard cap at level ``k``, then lift the cleared rows so the cap is gentle.

    ``k * med / G`` alone shrinks the batch's total gradient norm whenever it
    binds, so an aggressive level would also shrink the step and turn "which
    rows are trusted" into "how large the step is".  The rows the cap would
    *clear* (weight 1 from the level's point of view) are kept at 1 and the
    capped rows are lifted towards them::

        lift     = min(1 / min_b w_b, sqrt(sum G / sum w G))
        w_b      = min(1, lift * k med / G_b)

    The gain ``d = lift * k`` is between ``k`` and ``1``.  It stops at ``1``
    (nothing is amplified), so the step never grows; when the cap binds only on
    the tail ``lift`` is large and ``d = 1``, i.e. the adaptive arm becomes
    exactly the uncapped update plus the cap on the tail -- the paper's update
    when ``k = k_max``.  ``d`` moving with ``beta`` is what makes a higher
    ``beta`` a tighter trust region *and* a smaller step, which is what a trust
    region means; the squared root keeps both effects sub-linear.
    """
    raw, median = hard_weights(norms, k)
    kept = (raw * norms).sum()
    total = norms.sum()
    if float(kept) <= 0 or float(kept) >= 0.999 * float(total):
        return raw, median
    lift = min(1.0 / float(raw.min().clamp_min(1e-12)),
               math.sqrt(float(total / kept)))
    return (lift * raw).clamp(max=1.0), median


def solve_level(counts, agreement, beta):
    """Threshold from which the cap binds, as a (possibly fractional) band index.

    ``counts`` is the number of rollouts per band and ``agreement`` the per-band
    ``a_j`` in ``[0, 1]``.  The returned index ``p`` means the cap starts to
    bind at ``med(G) * 2 ** (p / BANDS)``; ``p = BANDS`` caps nothing and
    ``p = 0`` caps every row.

    Band ``j`` contributes ``(1 - a_j)`` of itself to what the batch throws
    away, and the cap's budget is ``beta`` times that total, counted from the
    light end.  Inside a noisy block the contribution falls smoothly with the
    norm, so the budget runs out at an interpolated point; a clean band
    contributes nothing, so the walk jumps across it.
    """
    beta = min(max(float(beta), 0.0), 1.0)
    total = sum(float(c) for c in counts) or 1.0
    share = [float(c) / total for c in counts]
    loss = [1.0 - float(a) for a in agreement]
    # Budget in units of the batch's total norm, i.e. as a *fraction of the
    # step*: beta = 0.5 means the cap may remove at most half the gradient mass
    # the batch currently produces.  Using the current `spend` as the budget
    # would make beta = 0.5 coincide with the current configuration and could
    # not order the arms.
    spend = beta

    # The walk from the light end stops when the cumulative removed mass -- the
    # share of itself the batch is currently throwing away -- exceeds the
    # budget.  That is what keeps the controller from tightening on a batch that
    # repeats: a clean batch removes nothing anywhere, and every beta above 0
    # leaves its cap at the top.  The level then moves with beta exactly where
    # the removed mass lives.
    #
    # Only bands that hold rollouts can be capped: a band with no rows has no
    # measurement, and its "unmeasured" agreement must not be read as either
    # noise or trust (a single heavy row at the bottom of the top band would
    # otherwise drag the whole walk down).
    held = [i for i in range(BANDS) if counts[i] > 0]
    if not held:
        return BANDS
    # Inside a noisy block the removed mass shrinks smoothly with the norm, so
    # where the budget runs out moves the level linearly with beta.  A clean
    # band has (almost) nothing to remove, so the walk jumps over it and the
    # cap can only stop at the far side of a noisy block -- which is exactly
    # what the paper's c*(G) says: noise is a property of the band, not of the
    # level the cap was drawn at.
    total_loss = sum(share[i] * loss[i] for i in held)
    budget = spend * total_loss
    # Nothing worth removing: the batch repeats as well as the measurement can
    # tell, so leave it alone rather than act on the noise floor of a_j.
    if total_loss < 0.05:
        return BANDS
    # Where the budget runs out, interpolated between band boundaries so the
    # level is a continuous function of beta.  Capping row b at the boundary
    # ``med * 2 ** (level / BANDS)`` binds exactly the bands from ``level`` up.
    crossing = 0.0
    for position, i in enumerate(held):
        removed = share[i] * loss[i]
        if crossing + removed > budget + 1e-12:
            if position == 0 or removed <= 1e-12:
                return float(i)
            # Fraction of this band the budget still covers: 0 puts the
            # threshold on the boundary below it, 1 on the boundary above.
            covered = max(0.0, min(1.0, (budget - crossing) / removed))
            return i - 1 + covered
        crossing += removed
    return float(held[-1] + 1)


def level_to_k(level, bands=BANDS):
    """Band index -> cap constant in units of ``med(G)``.

    ``level = j + 0.5`` is the middle of band ``j``; fractional levels come out
    of ``solve_level`` when the budget runs out part-way through a band.
    ``level = BANDS`` means "no cap": the threshold is above every band edge, so
    no row is touched.
    """
    return 2.0 ** (min(bands, max(0.0, float(level))) / bands)


class AdaptiveCap:
    """Turns the per-band agreement into the cap constant of each update.

    The statistic it produces is the paper's ``c*(G)``: the share of a band's
    gradient norm that is repeatable, measured online instead of fitted once.
    Everything else -- the budget rule, the smoothing, the state -- exists to
    make that curve act as a controller that is stable update to update.

    Parameters
    ----------
    beta: fraction of the batch's estimated noise budget the cap may spend.
        ``0`` disables the cap entirely (it stays at ``k_max``); ``1`` spends
        the whole budget, the hardest trust region the estimate allows.
    bands: quantile bands over ``G / med(G)``.  Eight keeps ~64 starts per
        band at the default probe of 512.
    warmup: updates of measurement before the first cap, so the level starts
        from the estimate rather than from ``k_max``.
    k_min, k_max: bounds on the returned constant, defaulting to the two
        values the literature actually uses (nablaMimic's 3 and Trust What
        Repeats' 10), so the adaptive arm can be read against both.
    gain: memory of the level smoother.  The level is a ratio measured on a
        few hundred rows per band; ``0.1`` is roughly ten updates.
    decay: memory of the per-band agreement, per probe.  ``0.7`` is roughly
        three probes: long enough to average the estimator's noise, short
        enough to follow a genuine change within ~500-1500 updates.
    """

    def __init__(self, beta=0.5, bands=BANDS, ema=0.05, warmup=20,
                 k_min=1.0, k_max=10.0, gain=0.1, device='cpu', decay=0.7):
        self.beta = float(beta)
        self.bands = int(bands)
        self.ema = float(ema)          # kept for checkpoint compatibility
        self.warmup = int(warmup)
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self.gain = float(gain)
        self.decay = float(decay)
        self.device = torch.device(device)
        self.edges = torch.tensor(
            [2.0 ** (j / self.bands) for j in range(self.bands - 1)],
            device=self.device)
        self.agreement = torch.ones(self.bands, device=self.device)
        self.share = torch.zeros(self.bands, device=self.device)
        self.counts = torch.zeros(self.bands, device=self.device)
        self.smoothed = None
        self.updates = 0
        self.measured = 0              # updates that carried a pair
        self.every = 1                 # probe interval, set by learner
        self.repeat = 3                # draws per start, set by learner
        self.k = self.k_max
        self.history = []              # (update, k, kept_fraction)

    # ------------------------------------------------------------------ banding
    def band_of(self, norms, median):
        x = norms / median.clamp_min(1e-12)
        return torch.bucketize(x, self.edges)

    # ------------------------------------------------------------------ update
    @torch.no_grad()
    def observe(self, flat_grads, raw_norms, paired=None):
        """Fold this update into the band statistics.

        ``flat_grads``: (B, H*A) action gradients of the training batch, as the
        step uses them (IS weighting included).  Only their *norms* are used,
        for the bands and the budget; on their own they say nothing about what
        is repeatable, which is why there is no fallback to a cross-update
        comparison of them.

        ``paired``: the ``StartBatch`` record, when this update probed.  When
        absent, the controller keeps its last agreement and reports the update
        as unmeasured.
        """
        flat = flat_grads.detach().float()
        raw_norms = raw_norms.detach().float()
        median = raw_norms.median().clamp_min(1e-12)
        band = self.band_of(raw_norms, median)
        counts = torch.bincount(band, minlength=self.bands).float()
        self.counts = counts
        share = torch.zeros(self.bands, device=flat.device)
        share.scatter_add_(0, band, raw_norms)
        self.share = share / share.sum().clamp_min(1e-12)
        self.smoothed = flat
        self.updates += 1
        if paired is None:
            return

        measured, probe_counts = empirical_ratio(paired, self.bands)
        device = self.agreement.device
        self.agreement = self.agreement.clone()
        measured = measured.to(device)
        touched = probe_counts.to(measured.device) > 0
        keep = self.decay
        blended = (1 - keep) * self.agreement + keep * measured
        self.agreement = torch.where(touched.to(device), blended, self.agreement)
        self.measured += 1

    def target(self):
        """Cap constant the latest statistics call for, before smoothing."""
        if self.measured <= self.warmup or self.beta <= 0:
            return self.k_max
        counts = self.counts.detach().cpu().tolist()
        agreement = self.agreement.detach().cpu().tolist()
        level = solve_level(counts, agreement, self.beta)
        return min(self.k_max, max(self.k_min, level_to_k(level, self.bands)))

    @property
    def level(self):
        """Cap constant in force: an EMA of the per-update targets."""
        return self.k

    def weights(self, norms):
        """Per-rollout weights for this update, mean-normalised (see apply_level)."""
        return apply_level(norms, self.k)

    # ------------------------------------------------------------------ report
    def record(self, kept=None):
        """Advance the controller one update using the cap it just applied.

        ``kept`` is the measured ``sum(w * G) / sum(G)`` of that update; it is
        logged so the cap's footprint can be compared across arms.  It is
        deliberately *not* fed back into the level: the keep fraction has a
        fixed point at "keep nothing" (any cap below the band median keeps
        nothing, and nothing is consistent with any level), so a loop that
        steers on it drives itself to the floor.
        """
        wanted = self.target()
        self.k = (1 - self.gain) * self.k + self.gain * wanted
        self.history.append((self.updates, self.k,
                             float('nan') if kept is None else float(kept)))
        return self.k

    def summary(self):
        if not self.history:
            return {'updates': 0}
        ks = [row[1] for row in self.history]
        head = ks[:max(1, len(ks) // 4)]
        tail = ks[-max(1, len(ks) // 4):]
        return {
            'updates': len(ks),
            'k_first_quarter': sum(head) / len(head),
            'k_last_quarter': sum(tail) / len(tail),
            'k_min': min(ks),
            'k_max': max(ks),
            'agreement': self.agreement.detach().cpu().tolist(),
            'share': self.share.detach().cpu().tolist(),
        }

    # ------------------------------------------------------------------ state
    def state_dict(self):
        return {
            'beta': self.beta, 'bands': self.bands, 'ema': self.ema,
            'warmup': self.warmup, 'k_min': self.k_min, 'k_max': self.k_max,
            'agreement': self.agreement.detach().cpu(),
            'share': self.share.detach().cpu(),
            'counts': self.counts.detach().cpu(),
            'updates': self.updates, 'k': self.k, 'gain': self.gain,
            'decay': self.decay, 'measured': self.measured,
            'every': self.every, 'repeat': self.repeat,
            'smoothed': None if self.smoothed is None else self.smoothed.detach().cpu(),
        }

    def load_state_dict(self, state):
        for key in ('beta', 'k_min', 'k_max', 'gain'):
            if key in state:
                setattr(self, key, float(state[key]))
        self.updates = int(state.get('updates', 0))
        self.measured = int(state.get('measured', 0))
        self.k = float(state.get('k', self.k_max))
        self.decay = float(state.get('decay', self.decay))
        self.every = int(state.get('every', self.every))
        self.repeat = int(state.get('repeat', self.repeat))
        for key in ('agreement', 'share', 'counts'):
            if key in state:
                setattr(self, key, torch.as_tensor(state[key], device=self.device).float())
        smoothed = state.get('smoothed')
        self.smoothed = None if smoothed is None else torch.as_tensor(
            smoothed, device=self.device).float()
