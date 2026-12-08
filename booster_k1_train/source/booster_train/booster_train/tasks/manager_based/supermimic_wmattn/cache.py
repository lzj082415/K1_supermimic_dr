"""Per-rollout reference cache for the imagined loops (same numbers, fewer copies).

The aligned imagined loops re-read reference data on every horizon step:

* ``goals_from_reference(reference, phase, ...)`` -- one gather pair for the
  goal window plus two for the anchor window, every step;
* ``reference_bodies(reference, phase)`` -- six gathers into the whole motion
  library (every clip, every body), every step, for the reward.

With a few hundred rows per rollout this host work dominates the step: the GPU
sits idle while the CPU rebuilds the same slices.  None of it depends on the
policy, so it can be computed once per rollout.

``RolloutCache.install`` binds ``learner.goals_from_reference`` and
``learner.reference_bodies`` -- instance attributes, so no module is touched --
and ``cap.bootstrap_rollout`` fills the cache once per imagined rollout.  A phase
that is not one of the cached cursor positions falls through to the original
function, so evaluation, probes and the world-model fit keep their exact
behaviour.

The rollout cursor is ``phase = min(phase + 1, clip_end)``, so the cached grid
is built with the same clamping: a row that reached its clip end keeps that
frame for the rest of the rollout, and the grid matches the loop step for step.

``tests/test_cache.py`` compares cached and uncached answers element for
element, which is what makes it safe to enable ``cfg.wm_fast_step``.

``cached_reward`` is the same function with the cached frames filled in; the
reference carries a block mask (a stride-5 window can stop the same reference
frame twice when the clip clamps), and ``masked_mean`` divides by the true
count so the bincount work shrinks with it.
"""
import torch

from booster_train.tasks.manager_based.supermimic_aligned import representation
from booster_train.tasks.manager_based.supermimic_legacy.rewards import reanchor_reference
from booster_train.tasks.manager_based.supermimic_legacy.rewards import (
    REWARD_NAMES, rotation_error_squared, tracking_reward_terms,
)


class RolloutCache:
    def __init__(self, learner):
        self.learner = learner
        self._clear()

    def _clear(self):
        self.frames = None
        self._bodies = None
        self.goal_ids = None
        self.goal_mask = None
        self.masked = False
        self.anchor = None

    # ------------------------------------------------------------------ setup
    def begin(self, aux, rep, phase, context, previous, horizon):
        reference = self.learner.reference
        last = reference.last_frame_of(phase.long().clamp(0, reference.length - 1))
        grid = [phase.long().clamp(0, reference.length - 1)]
        for _ in range(int(horizon)):
            grid.append(torch.minimum(grid[-1] + 1, last))
        frames = torch.stack(grid, 0)
        self.frames = frames
        self._bodies = tuple(block[frames] for block in
                             (reference.p, reference.r, reference.v, reference.w))
        cfg = self.learner.cfg
        offsets = torch.arange(int(cfg.goal_frames),
                               device=frames.device) * int(cfg.goal_stride)
        self.goal_ids = torch.minimum(frames[:, :, None] + offsets, last[..., None])
        self.anchor = reference.root
        # Only when the stride window can repeat a frame (clip-end clamping).
        self.goal_mask = torch.cumsum(self.goal_ids == self.goal_ids[..., :1], -1) == 1
        if bool((self.goal_ids[..., 1:] == self.goal_ids[..., :-1]).logical_not().all()):
            self.goal_mask = None
        self.masked = self.goal_mask is not None

    # ------------------------------------------------------------ per step
    def _step(self, phase):
        """Horizon index of ``phase`` inside this rollout, else ``None``."""
        if self.frames is None or phase.shape != self.frames.shape[1:]:
            return None
        match = (self.frames == phase.long()).all(-1)
        if not bool(match.any()):
            return None
        return int(match.nonzero()[0, 0])

    def frames_at(self, phase):
        """``p, r, v, w`` tables for ``phase`` from the rollout, else ``None``."""
        step = self._step(phase)
        if step is None:
            return None
        return tuple(block[step] for block in self._bodies)

    def goal_ids_at(self, phase):
        step = self._step(phase)
        return None if step is None else self.goal_ids[step]

    def goal_mask_at(self, phase):
        step = self._step(phase)
        return None if step is None or not self.masked else self.goal_mask

    def bodies(self, phase):
        step = self._step(phase)
        if step is None:
            return None
        return tuple(block[step] for block in self._bodies)

    def goals(self, phase, root_pos, root_quat):
        step = self._step(phase)
        if step is None:
            return None
        reference = self.learner.reference
        ids = self.goal_ids[step]
        mask = self.goal_mask[step] if self.masked else None
        return representation.goal_pair(
            reference.q[ids], reference.dq[ids], root_pos, root_quat,
            reference.p[ids, self.anchor], reference.r[ids, self.anchor], mask)

    # ---------------------------------------------------------------- install
    def install(self):
        """Put cached entry points on the learner without touching modules."""
        learner, cache = self.learner, self

        def goals_from_reference(reference, phase, root_pos, root_quat, frames=10, stride=5):
            cfg = learner.cfg
            if int(frames) == int(cfg.goal_frames) and int(stride) == int(cfg.goal_stride):
                cached = cache.goals(phase, root_pos, root_quat)
                if cached is not None:
                    return cached
            return representation.goals_from_reference(
                reference, phase, root_pos, root_quat, frames, stride)

        def reference_bodies(reference, phase):
            cached = cache.bodies(phase)
            if cached is not None:
                return cached
            return representation.reference_bodies(reference, phase)

        learner.goals_from_reference = goals_from_reference
        learner.reference_bodies = reference_bodies
        return self


# --------------------------------------------------------------- reward
def masked_mean(values, mask, dim):
    total = (values * mask).sum(dim)
    count = mask.sum(dim)
    return total / count.clamp_min(1.0)


def cached_reward(learner, ref, next_aux, next_rep, action, previous):
    """``tracking_reward_terms`` with the cached reference bodies.

    Same formulas, same optional frame mask; only the repeated frame indices of
    the goal window are folded into a masked average.
    """
    cfg = learner.reward_cfg
    pos, quat, lin, ang = learner.predicted_bodies(next_aux, next_rep)
    joint_pos = next_rep[..., 10:10 + learner.soft_limits.shape[0]]
    anchor = learner.anchor
    robot_anchor_pos = pos[..., anchor, :]
    robot_anchor_quat = quat[..., anchor, :]
    ref_pos, ref_quat, ref_lin, ref_ang, mask = ref
    ref_anchor_pos = ref_pos[..., anchor, :]
    ref_anchor_quat = ref_quat[..., anchor, :]
    body_pos_cmp, body_quat_cmp = reanchor_reference(
        ref_pos, ref_quat, ref_anchor_pos, ref_anchor_quat, robot_anchor_pos, robot_anchor_quat)
    if mask is None:
        mean = lambda value: value.mean(-1)  # noqa: E731 - local shorthand
    else:
        mean = lambda value: masked_mean(value, mask, -1)  # noqa: E731
    root_pos = (ref_anchor_pos - robot_anchor_pos).square().sum(-1)
    root_ori = rotation_error_squared(ref_anchor_quat, robot_anchor_quat)
    body_pos = mean((body_pos_cmp - pos).square().sum(-1))
    body_ori = mean(rotation_error_squared(body_quat_cmp, quat))
    body_lin = mean((ref_lin - lin).square().sum(-1))
    body_ang = mean((ref_ang - ang).square().sum(-1))
    limit = ((learner.soft_limits[..., 0] - joint_pos).clamp_min(0)
             + (joint_pos - learner.soft_limits[..., 1]).clamp_min(0)).sum(-1)
    smooth = (action - previous).square().sum(-1)
    dt = cfg.dt
    terms = {
        'motion_global_root_pos': dt * cfg.w_root_pos * torch.exp(-root_pos / cfg.std_root_pos ** 2),
        'motion_global_root_ori': dt * cfg.w_root_ori * torch.exp(-root_ori / cfg.std_root_ori ** 2),
        'motion_body_pos': dt * cfg.w_body_pos * torch.exp(-body_pos / cfg.std_body_pos ** 2),
        'motion_body_ori': dt * cfg.w_body_ori * torch.exp(-body_ori / cfg.std_body_ori ** 2),
        'motion_body_lin_vel': dt * cfg.w_body_lin_vel * torch.exp(-body_lin / cfg.std_body_lin_vel ** 2),
        'motion_body_ang_vel': dt * cfg.w_body_ang_vel * torch.exp(-body_ang / cfg.std_body_ang_vel ** 2),
        'action_rate_l2': dt * cfg.w_action_rate * smooth,
        'joint_limit': dt * cfg.w_joint_limit * limit,
    }
    terms['total'] = sum(terms.values())
    return terms


def cached_reference(learner, phase):
    """``(p, r, v, w)`` for ``phase`` from the rollout cache, else ``None``."""
    cache = getattr(learner, 'rollout_cache', None)
    return None if cache is None else cache.frames_at(phase)
