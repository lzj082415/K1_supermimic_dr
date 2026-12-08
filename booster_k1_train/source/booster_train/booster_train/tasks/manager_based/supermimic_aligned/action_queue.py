"""Batchwise physics-step delays for a control-rate command queue."""

import torch


def schedule(target, history, count, lag, substeps):
    """Return one target per physics substep; history is newest first.

    Given current control target ``target`` (..., J), control-rate command
    ``history`` (..., depth, J) ordered newest-first, valid history length
    ``count`` (...), and physics-step actuator delay ``lag`` (...), map each
    physics substep ``k in [0, substeps)`` to the control command that is
    actually active at substep ``k``:
      age(k) = -floor((k - lag) / substeps) = ceil((lag - k) / substeps) >= 0,
    where age 0 selects ``target`` and age d >= 1 selects ``history[..., d-1, :]``.

    Until sufficient history has arrived after reset, the simulator uses the
    oldest available target (the current target if the history is empty).
    """
    available = torch.cat((target.unsqueeze(-2), history), dim=-2)
    k = torch.arange(substeps, device=target.device)
    age = -torch.div(k - lag[..., None], substeps, rounding_mode='floor')
    age = torch.minimum(age, count[..., None])
    return available.gather(-2, age[..., None].expand(*age.shape, target.shape[-1]))


def enqueue(target, history, count, reset=None):
    """Push the issued control-rate target into the newest slot of ``history``.

    Preserves autograd through ``target`` so imagined rollout gradients flow
    through delayed actuator steps; zeros out entries marked by ``reset``.
    """
    history = torch.cat((target.unsqueeze(-2), history[..., :-1, :]), dim=-2)
    count = (count + 1).clamp_max(history.shape[-2])
    if reset is not None:
        history = history.masked_fill(reset[..., None, None], 0)
        count = count.masked_fill(reset, 0)
    return history, count


def expand_action_weights(weight, rep_dim, joints, substeps):
    """Preserve the vanilla first layer when all substeps have one target.

    Splits the vanilla action weight slice evenly across all ``substeps``
    slots so a warm-started or freshly initialized QueueDynamics produces the
    exact same pre-activation as vanilla Dynamics when every substep shares
    the same target.
    """
    weight = weight.clone()
    action = weight[:, rep_dim:rep_dim + joints]
    shared = action / substeps
    action.copy_(shared)
    return torch.cat((weight, *([shared] * (substeps - 1))), dim=1)
