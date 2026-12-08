"""Extended privileged context for deploy DR world-model conditioning.

Layout (K1, N joints):
  [0]           friction μ
  [1 : 1+N]     joint encoder bias (rad)
  [1+N : 4+N]   trunk CoM offset xyz (m)
  [4+N]         mass scale (~1)
  [5+N]         motor / PD gain scale (~1)
  [6+N]         actuator delay in physics steps (@5 ms)

Base SuperMimic used only the first N+4 dims. The three trailing channels
are the deploy-DR extension so Dynamics/Critic see mass, motor, and delay.
"""
import torch

CONTEXT_EXTRAS = 3  # mass_scale, motor_scale, delay_steps
ENCODER_BIAS_SCALE = 0.01
DELAY_OFFSET, DELAY_SCALE = 4, 2


def context_width(joints: int) -> int:
    return joints + 4 + CONTEXT_EXTRAS


def normalize_context(context: torch.Tensor) -> torch.Tensor:
    """Fixed affine map onto O(1); not a learned normalizer."""
    width = context.shape[-1]
    joints = width - 4 - CONTEXT_EXTRAS
    if joints < 1:
        raise ValueError(f'Unexpected context width {width}')
    offset = context.new_zeros(width)
    scale = context.new_ones(width)
    # friction ~[0.30, 0.80] → center 0.55 / 0.25
    offset[..., 0] = 0.55
    scale[..., 0] = 0.25
    # encoder bias ~±0.01
    scale[..., 1:1 + joints] = ENCODER_BIAS_SCALE
    # CoM offset metres
    scale[..., 1 + joints:4 + joints] = 0.05
    # mass scale ~[0.9, 1.1]
    offset[..., 4 + joints] = 1.0
    scale[..., 4 + joints] = 0.1
    # motor scale ~[0.9, 1.1]
    offset[..., 5 + joints] = 1.0
    scale[..., 5 + joints] = 0.1
    # delay steps @5 ms: 2–6 (10–30 ms), center 4, scale 2 → O(1)
    offset[..., 6 + joints] = DELAY_OFFSET
    scale[..., 6 + joints] = DELAY_SCALE
    return (context - offset) / scale
