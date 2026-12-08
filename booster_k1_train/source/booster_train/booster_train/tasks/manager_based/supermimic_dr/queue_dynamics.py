"""DR dynamics with ordered, effective control targets at physics substeps."""

import torch
from torch import nn

from booster_train.tasks.manager_based.supermimic_aligned.action_queue import enqueue, expand_action_weights, schedule
from booster_train.tasks.manager_based.supermimic_aligned.models import Dynamics
from .context import DELAY_OFFSET, DELAY_SCALE


def delay_steps(context):
    """Undo the delay channel's fixed DR affine map."""
    return (DELAY_SCALE * context[..., -1] + DELAY_OFFSET).round().long()


class QueueDynamics(Dynamics):
    """World model conditioned on the ordered physics-substep actuator queue.

    Replaces the single current-action input of vanilla ``Dynamics`` with all
    ``substeps`` effective PD targets that actually act on the robot during a
    control step under actuator delay (e.g., 4-8 substeps = 20-40 ms at 200 Hz).
    """

    def __init__(self, joints, context_dim, hidden, scale, offset, substeps):
        super().__init__(joints, context_dim, hidden, scale, offset)
        self.joints, self.substeps = joints, substeps
        first = self.net[0]
        # Keep the global RNG stream matched with vanilla Dynamics so Actor and
        # Critic receive identical initial weights in from-scratch A/B runs.
        with torch.random.fork_rng(devices=[]):
            expanded = nn.Linear(first.in_features + (substeps - 1) * joints, first.out_features)
        self.net[0] = expanded
        with torch.no_grad():
            expanded.weight.copy_(expand_action_weights(first.weight, self.rep_dim, joints, substeps))
            expanded.bias.copy_(first.bias)

    def load_vanilla(self, state):
        """Migrate a vanilla Dynamics state_dict by splitting action weights across substeps."""
        state = dict(state)
        state['net.0.weight'] = expand_action_weights(state['net.0.weight'], self.rep_dim, self.joints, self.substeps)
        self.load_state_dict(state, strict=True)

    def effective(self, action, context, history, count):
        """Resolve the (substeps, joints) nominal PD targets active during this control step."""
        return schedule(self.proc(action), history, count, delay_steps(context), self.substeps)

    def enqueue(self, action, history, count, reset=None):
        """Advance the control-rate command history after issuing ``action``."""
        return enqueue(self.proc(action), history, count, reset)

    def forward(self, rep, action, context, history, count):
        # Nominal PD targets (before subtracting the episode-constant encoder
        # bias) retain the old action normalizer and first-layer semantics:
        # [state_norm(rep), substep_0_target, context, substep_1..S-1_targets].
        act = self.action_norm(self.effective(action, context, history, count))
        features = torch.cat((self.state_norm(rep), act[..., 0, :], context, act[..., 1:, :].flatten(-2)), -1)
        return self.net(features)
