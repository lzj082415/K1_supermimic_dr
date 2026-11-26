"""K1 physical state and heading-canonical velocity/integration parameterization.

Local implementation: no imports from the comparison repository.
State = [p_w3, quat_wxyz4, joint_q[J], v_w3, omega_body3, joint_dq[J]].
K1 J=22: state/features=57, outputs/errors=56, context=26.
"""
import torch
from torch import nn
from .math_utils import conjugate, gravity, heading, multiply, rotate, rotation6, unit, quat_exp, quat_log


class StateSpec(nn.Module):
    def __init__(self, n, cfg):
        super().__init__()
        self.n, self.dt, self.explicit_integration = n, cfg.dt, cfg.explicit_integration
        self.state_dim, self.feature_dim, self.delta_dim = 13+2*n, 13+2*n, 12+2*n
        def repeat(scales, sizes):
            return torch.cat([torch.full((size,), float(scale)) for scale, size in zip(scales, sizes)])
        self.register_buffer('error_scale', repeat(cfg.state_error_scales, (3, 3, 3, 3, n, n)))
        self.register_buffer('output_scale', repeat(cfg.state_output_scales, (3, 3, n, 3, 3, n)))
        self.register_buffer('input_scale', repeat(cfg.state_input_scales, (1, 6, 3, 3, n, n)))
        # Friction DR μ ∈ [0.30, 0.80] → center 0.55 / half-width 0.25.
        self.register_buffer('context_offset', torch.tensor([.55]+[0.]*(n+3)))
        self.register_buffer('context_scale', torch.tensor([.25]+[.01]*n+[.05]*3))

    def split(self, s):
        n = self.n
        return s[..., :3], s[..., 3:7], s[..., 7:7+n], s[..., 7+n:10+n], s[..., 10+n:13+n], s[..., 13+n:]

    def canonical(self, s):
        p, q, joints, velocity, omega_b, dq = self.split(s)
        q = unit(q)
        inv_h = conjugate(heading(q))
        local = unit(multiply(inv_h, q))
        features = torch.cat((p[..., 2:3], rotation6(local), rotate(inv_h, velocity), omega_b, joints, dq), -1)
        return features/self.input_scale

    def normalize_context(self, context):
        return (context-self.context_offset)/self.context_scale

    def integrate(self, s, delta):
        n = self.n
        d = delta*self.output_scale
        dv_h, dw_b, dqd = d[..., :3], d[..., 3:6], d[..., 6:6+n]
        dp_h, dtheta_b, dq = d[..., 6+n:9+n], d[..., 9+n:12+n], d[..., 12+n:]
        p, q, joints, velocity, omega_b, qd = self.split(s)
        q = unit(q)
        h = heading(q)
        v_new = velocity+rotate(h, dv_h)
        w_new, qd_new = omega_b+dw_b, qd+dqd
        dt = self.dt if self.explicit_integration else 0.
        p_new = p+dt*v_new+rotate(h, dp_h)
        q_new = unit(multiply(q, quat_exp(dt*w_new+dtheta_b)))
        joints_new = joints+dt*qd_new+dq
        return torch.cat((p_new, q_new, joints_new, v_new, w_new, qd_new), -1)

    def error_vector(self, predicted, target):
        p1, q1, j1, v1, w1, d1 = self.split(predicted)
        p2, q2, j2, v2, w2, d2 = self.split(target)
        rotation = quat_log(multiply(conjugate(unit(q2)), unit(q1)))
        return torch.cat((p1-p2, rotation, v1-v2, w1-w2, j1-j2, d1-d2), -1)/self.error_scale

    def squared_error(self, predicted, target):
        return self.error_vector(predicted, target).square().sum(-1)
