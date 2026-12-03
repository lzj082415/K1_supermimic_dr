"""Benchmark Kinematics.forward, the per-tick cost inside imagined_step.

    /workspace/isaaclab/.venv/bin/python tests/bench_kinematics.py --batch 2048
"""
import argparse
import time

import torch

from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics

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


def bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=2048)
    parser.add_argument('--horizon', type=int, default=64)
    args = parser.parse_args()

    device = 'cuda'
    B, H, J = args.batch, args.horizon, len(JOINT_NAMES)
    kin = Kinematics(URDF, JOINT_NAMES, BODIES).to(device)
    state = torch.randn(B, 13 + 2 * J, device=device)

    fwd = bench(lambda: kin(state))
    print(f'kinematics fwd     : {fwd * 1e3:7.2f} ms  x{H} = {fwd * H:6.2f} s')

    tracked = torch.randn(B, 13 + 2 * J, device=device, requires_grad=True)

    def fwd_bwd():
        out = kin(tracked)
        (out[0].sum() + out[1].sum()).backward(retain_graph=True)
        tracked.grad = None

    gcb = bench(fwd_bwd)
    print(f'kinematics fwd+bwd : {gcb * 1e3:7.2f} ms  x{H} = {gcb * H:6.2f} s')

    bodies = len(BODIES)
    ref_p = torch.randn(200000, bodies, 3, device=device)
    ref_r = torch.randn(200000, bodies, 4, device=device)
    ids = torch.randint(0, 200000, (B,), device=device)

    g = bench(lambda: (ref_p[ids], ref_r[ids]))
    print(f'reference gather   : {g * 1e3:7.2f} ms  x{H}x2 = {g * H * 2:6.2f} s')


if __name__ == '__main__':
    main()
