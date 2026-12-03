"""Single-tick actuator-delay response: world model vs physics.

Question this answers (the first deliverable before any retraining):

    The K1 stack emits an action every 20 ms (decimation 4 x 5 ms), and the
    actuator buffer delays that command by 2-6 physics substeps (10-30 ms).
    So the command can land AFTER the next action has already been computed.
    The world model, however, receives (state, action_t, context) and applies
    that action to produce step t+1 directly -- it has no action queue at all.

    If the command's effect actually lands one tick late, the world model is
    fitting "action_t causes state_{t+1}" when physics says "action_{t-1}
    causes state_{t+1}".  Every gradient the policy receives would then be
    attributed to the wrong action.

The probe is a pulse response.  Hold the state, the command queue and every
later command identical; nudge exactly one tick's command by +-epsilon; record
when the joint velocity moves and by how much.  Doing this at delay 0/1/2/.../
steps gives a response-vs-delay curve whose PEAK LOCATION is the effector
latency.  Graph that for physics and for the world model and the disagreement
is the distortion, measured directly instead of inferred from reward.

This module holds only the parts both sides share, so the two runners cannot
drift apart.

Physics runner: ``pulse_physics.py`` (needs Isaac Lab + GPU).
World-model runner: ``pulse_world_model.py`` (this machine can run it).
Merge + plot: ``pulse_compare.py``.
"""
import json

import torch

JOINTS = 22
PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION      # 20 ms
HORIZON_TICKS = 12                        # long enough to see a 6-substep lag
EPSILON = 0.05                            # rad, small enough to stay linear


def pulse_protocol(n_joints=JOINTS):
    """The exact perturbation both runners must apply.

    Returns a (HORIZON_TICKS, n_joints) matrix of command offsets: every tick
    is zero except ``PULSE_TICK``, which gets ``EPSILON`` on all joints.  Using
    one tick keeps the response attributable: any later motion can only come
    from that single command.
    """
    offsets = torch.zeros(HORIZON_TICKS, n_joints)
    offsets[PULSE_TICK] = EPSILON
    return offsets


PULSE_TICK = 2


def response_metrics(velocity_trace):
    """Latency and gain of a velocity response.

    ``velocity_trace``: (HORIZON_TICKS, n_joints) of joint-velocity change
    relative to the unperturbed run, already in rad/s.

    Returns the tick at which the response peaks (the effector latency, in
    control ticks) and the peak magnitude.  A tick is measured from the pulse
    tick, so ``peak_tick - PULSE_TICK`` is how many ticks the command took to
    bite; 0 means it acted immediately, 1 means one tick late.
    """
    magnitude = velocity_trace.abs().sum(-1)
    peak_tick = int(torch.argmax(magnitude))
    return {
        'peak_tick': peak_tick,
        'lag_ticks': peak_tick - PULSE_TICK,
        'lag_ms': (peak_tick - PULSE_TICK) * CONTROL_DT * 1000.0,
        'peak_magnitude': float(magnitude[peak_tick]),
        'trace': [float(v) for v in magnitude],
    }


def first_response_tick(velocity_trace, threshold=1e-4):
    """First tick whose response exceeds ``threshold`` -- an onset measure.

    Onset is more robust than the peak when the response is a damped ringing:
    the peak can move around while the onset stays pinned to the true latency.
    """
    magnitude = velocity_trace.abs().sum(-1)
    hits = (magnitude > threshold).nonzero()
    return int(hits[0]) if len(hits) else None


def dump(path, payload):
    with open(path, 'w') as handle:
        json.dump(payload, handle, indent=2)


def load_trace(path):
    with open(path) as handle:
        return json.load(handle)


def build_base_scenario(reference_state, n_joints=JOINTS):
    """Neutral command queue: hold every joint at its current position.

    Holding rather than tracking keeps the pulse the only source of motion, so
    the measured response is the actuator's, not the controller's.
    """
    q = reference_state[..., 1 + JOINTS:1 + 2 * JOINTS] if reference_state.shape[-1] > JOINTS \
        else reference_state[..., :n_joints]
    return q.clone()
