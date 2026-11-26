"""Body-tracking reward used by the November 4 SuperMimic runs.

Reference bodies are compared after re-anchoring xy and yaw to the robot anchor.
Linear and angular velocities stay in the world frame. The six positive terms
sum to 5, so a perfect step is dt*5 = 0.1.
"""
from dataclasses import dataclass
import torch
from .math_utils import conjugate, heading, multiply, quat_log, rotate


@dataclass
class TrackingRewardCfg:
    std_body_pos: float = .3
    std_body_ori: float = .4
    std_body_lin_vel: float = 1.
    std_body_ang_vel: float = 3.14
    std_root_pos: float = .3
    std_root_ori: float = .4
    w_body_pos: float = 1.
    w_body_ori: float = 1.
    w_body_lin_vel: float = 1.
    w_body_ang_vel: float = 1.
    w_root_pos: float = .5
    w_root_ori: float = .5
    w_action_rate: float = -.1
    w_joint_limit: float = -2.
    dt: float = .02

    @property
    def max_step_reward(self):
        return self.dt*(self.w_body_pos+self.w_body_ori+self.w_body_lin_vel+self.w_body_ang_vel+self.w_root_pos+self.w_root_ori)


REWARD_NAMES = ('motion_global_root_pos', 'motion_global_root_ori', 'motion_body_pos', 'motion_body_ori',
                'motion_body_lin_vel', 'motion_body_ang_vel', 'action_rate_l2', 'joint_limit')


def rotation_error_squared(a, b):
    return quat_log(multiply(a, conjugate(b))).square().sum(-1)


def reanchor_reference(ref_pos, ref_quat, ref_anchor_pos, ref_anchor_quat, robot_anchor_pos, robot_anchor_quat):
    """Move the reference onto the robot anchor's xy and yaw. Height, roll and pitch stay on the reference."""
    count = ref_pos.shape[-2]
    delta_pos = torch.cat((robot_anchor_pos[..., :2], ref_anchor_pos[..., 2:3]), -1)
    delta_ori = heading(multiply(robot_anchor_quat, conjugate(ref_anchor_quat)))
    delta_ori = delta_ori.unsqueeze(-2).expand(*delta_ori.shape[:-1], count, 4)
    rel_quat = multiply(delta_ori, ref_quat)
    rel_pos = delta_pos.unsqueeze(-2)+rotate(delta_ori, ref_pos-ref_anchor_pos.unsqueeze(-2))
    return rel_pos, rel_quat


def tracking_reward_terms(*, robot_body_pos_w, robot_body_quat_w, robot_body_lin_vel_w, robot_body_ang_vel_w,
                          ref_body_pos_w, ref_body_quat_w, ref_body_lin_vel_w, ref_body_ang_vel_w,
                          anchor_index, joint_pos, action, prev_action, soft_limits, cfg, reanchor=True):
    robot_anchor_pos = robot_body_pos_w[..., anchor_index, :]
    robot_anchor_quat = robot_body_quat_w[..., anchor_index, :]
    ref_anchor_pos = ref_body_pos_w[..., anchor_index, :]
    ref_anchor_quat = ref_body_quat_w[..., anchor_index, :]
    if reanchor:
        body_pos_cmp, body_quat_cmp = reanchor_reference(
            ref_body_pos_w, ref_body_quat_w, ref_anchor_pos, ref_anchor_quat, robot_anchor_pos, robot_anchor_quat)
    else:
        # The caller already placed the reference in the tracking frame.
        body_pos_cmp, body_quat_cmp = ref_body_pos_w, ref_body_quat_w
    root_pos = (ref_anchor_pos-robot_anchor_pos).square().sum(-1)
    root_ori = rotation_error_squared(ref_anchor_quat, robot_anchor_quat)
    body_pos = (body_pos_cmp-robot_body_pos_w).square().sum(-1).mean(-1)
    body_ori = rotation_error_squared(body_quat_cmp, robot_body_quat_w).mean(-1)
    body_lin = (ref_body_lin_vel_w-robot_body_lin_vel_w).square().sum(-1).mean(-1)
    body_ang = (ref_body_ang_vel_w-robot_body_ang_vel_w).square().sum(-1).mean(-1)
    limit = ((soft_limits[..., 0]-joint_pos).clamp_min(0)+(joint_pos-soft_limits[..., 1]).clamp_min(0)).sum(-1)
    smooth = (action-prev_action).square().sum(-1)
    dt = cfg.dt
    terms = {
        'motion_global_root_pos': dt*cfg.w_root_pos*torch.exp(-root_pos/cfg.std_root_pos**2),
        'motion_global_root_ori': dt*cfg.w_root_ori*torch.exp(-root_ori/cfg.std_root_ori**2),
        'motion_body_pos': dt*cfg.w_body_pos*torch.exp(-body_pos/cfg.std_body_pos**2),
        'motion_body_ori': dt*cfg.w_body_ori*torch.exp(-body_ori/cfg.std_body_ori**2),
        'motion_body_lin_vel': dt*cfg.w_body_lin_vel*torch.exp(-body_lin/cfg.std_body_lin_vel**2),
        'motion_body_ang_vel': dt*cfg.w_body_ang_vel*torch.exp(-body_ang/cfg.std_body_ang_vel**2),
        'action_rate_l2': dt*cfg.w_action_rate*smooth,
        'joint_limit': dt*cfg.w_joint_limit*limit,
    }
    terms['total'] = sum(terms.values())
    return terms
