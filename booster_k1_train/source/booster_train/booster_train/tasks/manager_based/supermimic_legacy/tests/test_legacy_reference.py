"""CPU checks for the body-tracking packages. Does not start Isaac."""
import torch
from booster_train.tasks.manager_based.supermimic.rewards import REWARD_NAMES as POSE_NAMES
from booster_train.tasks.manager_based.supermimic.config import SuperMimicCfg as PoseCfg
from booster_train.tasks.manager_based.supermimic_legacy.config import SuperMimicCfg
from booster_train.tasks.manager_based.supermimic_legacy.rewards import REWARD_NAMES, TrackingRewardCfg, tracking_reward_terms
from booster_train.tasks.manager_based.supermimic_legacy.task import Reference, TrackingTask
from booster_train.tasks.manager_based.supermimic_entropy_legacy.config import SuperMimicCfg as EntropyCfg

BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link',
          'Right_Hip_Roll', 'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3',
          'left_hand_link', 'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']


def test_current_pose_package_unchanged():
    assert 'motion_joint_pos' in POSE_NAMES
    assert 'motion_body_pos' not in POSE_NAMES
    assert PoseCfg().goal_scales == (1., 1., 1., 1.)
    assert PoseCfg().imagination_batch_size == 4096


def test_previous_weights():
    cfg = SuperMimicCfg()
    assert cfg.goal_scales == (1., 5., 1., 2., 1., 1.)
    assert cfg.imagination_batch_size == 8192
    assert cfg.model_batch_size == 4096
    assert cfg.imagination_microbatch == 4096
    assert cfg.compile_mode == 'reduce-overhead'
    assert cfg.iterations == 32000
    reward = cfg.reward
    assert (reward.w_root_pos, reward.w_root_ori, reward.w_body_pos, reward.w_body_ori,
            reward.w_body_lin_vel, reward.w_body_ang_vel) == (.5, .5, 1., 1., 1., 1.)
    assert reward.max_step_reward == .1
    assert EntropyCfg().entropy_alpha == 0.
    assert EntropyCfg().stochastic_policy
    assert EntropyCfg().goal_scales == cfg.goal_scales


def test_perfect_body_match_is_one_tenth():
    n, b = 22, 14
    pos = torch.zeros(2, b, 3)
    quat = torch.zeros(2, b, 4)
    quat[..., 0] = 1
    vel = torch.zeros(2, b, 3)
    joints = torch.zeros(2, n)
    limits = torch.stack((torch.full((n,), -3.), torch.full((n,), 3.)), -1)
    terms = tracking_reward_terms(robot_body_pos_w=pos, robot_body_quat_w=quat, robot_body_lin_vel_w=vel,
                                  robot_body_ang_vel_w=vel, ref_body_pos_w=pos, ref_body_quat_w=quat,
                                  ref_body_lin_vel_w=vel, ref_body_ang_vel_w=vel, anchor_index=0,
                                  joint_pos=joints, action=joints, prev_action=joints, soft_limits=limits,
                                  cfg=TrackingRewardCfg())
    assert set(REWARD_NAMES) <= set(terms)
    assert torch.allclose(terms['total'], torch.full((2,), .1), atol=1e-6)


def _task(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        names = [v.decode() if isinstance(v, bytes) else str(v) for v in data['joint_names'].tolist()]
    reference = Reference(path, names, BODIES)
    n = reference.q.shape[-1]
    default = torch.zeros(n)
    limits = torch.stack((torch.full((n,), -3.), torch.full((n,), 3.)), -1)
    return TrackingTask(reference, reference, default, limits, SuperMimicCfg())


def test_old_clip_keeps_stored_bodies():
    import numpy as np
    path = '/root/booster_assets/motions/K1/k1_fight_001.npz'
    task = _task(path)
    with np.load(path, allow_pickle=False) as data:
        bodies = [v.decode() if isinstance(v, bytes) else str(v) for v in data['body_names'].tolist()]
        joints = [v.decode() if isinstance(v, bytes) else str(v) for v in data['joint_names'].tolist()]
        trunk = bodies.index('Trunk')
        assert np.allclose(task.reference.p[:, 0].numpy(), data['body_pos_w'][:, trunk], atol=1e-5)
        joint_index = [joints.index(name) for name in joints]
        assert np.allclose(task.reference.dq.numpy(), data['joint_vel'][:, joint_index], atol=1e-5)
    phase = torch.tensor([10])
    goal = task.goal(torch.zeros(1, 57), phase)
    assert goal.shape == (1, 540)
    assert torch.allclose(task.goal_scale[22], torch.tensor(.2))


def test_pose_clip_rebuilds_fourteen_bodies():
    path = '/root/gpufree-share/npz_retarget/01/01_01_stageii.npz'
    task = _task(path)
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        assert np.allclose(task.reference.p[:, 0].numpy(), data['root_pos'], atol=1e-4)
    assert task.reference.p.shape[1] == 14
    assert task.reference.dq.abs().mean() > 0
    phase = torch.tensor([4])
    assert task.goal(torch.zeros(1, 57), phase).shape == (1, 540)
    i = 4
    ref = task.reference
    root = ref.root
    from booster_train.tasks.manager_based.supermimic_legacy.math_utils import conjugate, rotate
    omega_b = rotate(conjugate(ref.r[i, root]), ref.w[i, root])
    state = torch.cat((ref.p[i, root], ref.r[i, root], ref.q[i], ref.v[i, root], omega_b, ref.dq[i]))
    # The task's kinematics attribute is the reference in this test; use the loader cache.
    from booster_train.tasks.manager_based.supermimic_legacy.task import _kinematics
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        names = [v.decode() if isinstance(v, bytes) else str(v) for v in data['joint_names'].tolist()]
    task.kinematics = _kinematics(names, BODIES)
    total = task.reward(state[None], torch.zeros(1, 22), torch.zeros(1, 22), torch.tensor([i]))
    assert torch.allclose(total, torch.tensor([.1]), atol=1e-4)


if __name__ == '__main__':
    test_current_pose_package_unchanged()
    test_previous_weights()
    test_perfect_body_match_is_one_tenth()
    test_old_clip_keeps_stored_bodies()
    test_pose_clip_rebuilds_fourteen_bodies()
    print('legacy reference checks passed')
