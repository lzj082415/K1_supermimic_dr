"""Pose tracking reward. Reference velocity is not a target.

The reference contributes root position, root orientation and joint position.
Action smoothness and soft joint limits stay, because they describe the robot's
own action rather than a finite-differenced reference velocity.
"""
from dataclasses import dataclass
import torch
from .math_utils import conjugate, multiply, quat_log


@dataclass
class TrackingRewardCfg:
    std_joint_pos: float = .5
    std_root_pos: float = .3
    std_root_ori: float = .4
    w_joint_pos: float = 2.
    w_root_pos: float = 1.5
    w_root_ori: float = 1.5
    w_action_rate: float = -.1
    w_joint_limit: float = -2.
    dt: float = .02

    @property
    def max_step_reward(self):
        return self.dt*(self.w_joint_pos+self.w_root_pos+self.w_root_ori)


REWARD_NAMES = ('motion_global_root_pos', 'motion_global_root_ori', 'motion_joint_pos',
                'action_rate_l2', 'joint_limit')


def rotation_error_squared(a, b):
    return quat_log(multiply(a, conjugate(b))).square().sum(-1)


def tracking_reward_terms(*, robot_root_pos, robot_root_quat, robot_joint_pos,
                          ref_root_pos, ref_root_quat, ref_joint_pos,
                          action, prev_action, soft_limits, cfg):
    root_pos = (ref_root_pos-robot_root_pos).square().sum(-1)
    root_ori = rotation_error_squared(ref_root_quat, robot_root_quat)
    joint = (ref_joint_pos-robot_joint_pos).square().mean(-1)
    limit = ((soft_limits[..., 0]-robot_joint_pos).clamp_min(0)+(robot_joint_pos-soft_limits[..., 1]).clamp_min(0)).sum(-1)
    smooth = (action-prev_action).square().sum(-1)
    dt = cfg.dt
    terms = {
        'motion_global_root_pos': dt*cfg.w_root_pos*torch.exp(-root_pos/cfg.std_root_pos**2),
        'motion_global_root_ori': dt*cfg.w_root_ori*torch.exp(-root_ori/cfg.std_root_ori**2),
        'motion_joint_pos': dt*cfg.w_joint_pos*torch.exp(-joint/cfg.std_joint_pos**2),
        'action_rate_l2': dt*cfg.w_action_rate*smooth,
        'joint_limit': dt*cfg.w_joint_limit*limit,
    }
    terms['total'] = sum(terms.values())
    return terms
