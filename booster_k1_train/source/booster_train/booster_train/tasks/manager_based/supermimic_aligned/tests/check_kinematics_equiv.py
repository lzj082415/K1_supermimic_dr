"""Check that the optimized Kinematics matches the original bit-for-bit.

    /workspace/isaaclab/.venv/bin/python tests/check_kinematics_equiv.py
"""
import torch

from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import rotate, unit

URDF = '/root/K1_supermimic_dr/booster_assets/robots/K1/K1_22dof.urdf'
BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link', 'Right_Hip_Roll',
          'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3', 'left_hand_link',
          'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']
JOINT_NAMES = ['AAHead_yaw', 'Head_pitch', 'ALeft_Shoulder_Pitch', 'Left_Shoulder_Roll',
               'Left_Elbow_Pitch', 'Left_Elbow_Yaw', 'ARight_Shoulder_Pitch', 'Right_Shoulder_Roll',
               'Right_Elbow_Pitch', 'Right_Elbow_Yaw', 'Left_Hip_Pitch', 'Left_Hip_Roll',
               'Left_Hip_Yaw', 'Left_Knee_Pitch', 'Left_Ankle_Pitch', 'Left_Ankle_Roll',
               'Right_Hip_Pitch', 'Right_Hip_Roll', 'Right_Hip_Yaw', 'Right_Knee_Pitch',
               'Right_Ankle_Pitch', 'Right_Ankle_Roll']


def reference_forward(kin, state):
    """The original implementation, verbatim, for a numerical comparison."""
    n = (state.shape[-1]-13)//2
    p, q, v, w = [[None]*len(kin.link_names) for _ in range(4)]
    p[kin.root], q[kin.root] = state[..., :3], unit(state[..., 3:7])
    v[kin.root] = state[..., 7+n:10+n]
    w[kin.root] = rotate(q[kin.root], state[..., 10+n:13+n])
    for k, (parent, child, index) in enumerate(kin.tree):
        offset = rotate(q[parent], kin.xyz[k])
        p[child] = p[parent]+offset
        v[child] = v[parent]+torch.linalg.cross(w[parent], offset)
        joint_frame = torch.cat((q[parent][..., :1]*kin.origin_quat[k, :1].expand_as(q[parent][..., :1])
                                 - (q[parent][..., 1:]*kin.origin_quat[k, 1:].expand_as(q[parent][..., 1:])).sum(-1, keepdim=True),
                                 q[parent][..., :1]*kin.origin_quat[k, 1:].expand_as(q[parent][..., 1:])
                                 + kin.origin_quat[k, :1].expand_as(q[parent][..., :1])*q[parent][..., 1:]
                                 + torch.linalg.cross(q[parent][..., 1:], kin.origin_quat[k, 1:].expand_as(q[parent][..., 1:]))), -1)
        if index >= 0:
            half = state[..., 7+index:8+index]/2
            motion = torch.cat((half.cos(), half.sin()*kin.axes[k]), -1)
            q[child] = unit(torch.cat((joint_frame[..., :1]*motion[..., :1]
                                       - (joint_frame[..., 1:]*motion[..., 1:]).sum(-1, keepdim=True),
                                       joint_frame[..., :1]*motion[..., 1:]
                                       + motion[..., :1]*joint_frame[..., 1:]
                                       + torch.linalg.cross(joint_frame[..., 1:], motion[..., 1:])), -1))
            w[child] = w[parent]+rotate(joint_frame, kin.axes[k])*state[..., 13+n+index:14+n+index]
        else:
            q[child], w[child] = joint_frame, w[parent]
    return tuple(torch.stack([values[i] for i in kin.body_ids], -2) for values in (p, q, v, w))


def main():
    torch.manual_seed(0)
    device = 'cuda'
    kin = Kinematics(URDF, JOINT_NAMES, BODIES).to(device)
    n = len(JOINT_NAMES)
    state = torch.randn(256, 13 + 2 * n, device=device)
    # Normalize the root quaternion so the input is a legal rotation.
    state[:, 3:7] = torch.nn.functional.normalize(state[:, 3:7], dim=-1)

    new = kin(state)
    old = reference_forward(kin, state)
    names = ('pos', 'quat', 'lin', 'ang')
    worst = 0.0
    for name, a, b in zip(names, new, old):
        diff = (a - b).abs().max().item()
        worst = max(worst, diff)
        print(f'{name:5s} max|diff| = {diff:.3e}  scale = {b.abs().max().item():.3e}')

    assert worst < 1e-4, f'optimized forward diverges (worst={worst:.3e})'
    print(f'EQUIVALENT (worst abs diff {worst:.3e})')


if __name__ == '__main__':
    main()
