"""CPU checks for the sensor-history actor. No Isaac Sim."""
import torch
from booster_train.tasks.manager_based.supermimic_legacy.config import SuperMimicCfg
from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import conjugate, heading, multiply, rotation6, yaw
from booster_train.tasks.manager_based.supermimic_legacy.state_spec import StateSpec
from booster_train.tasks.manager_based.supermimic_legacy.task import Reference
from booster_train.tasks.manager_based.supermimic_aligned.representation import goals_from_reference
from booster_train.tasks.manager_based.supermimic_robust.config import RobustCfg
from booster_train.tasks.manager_based.supermimic_robust.learner import RobustLearner, scaled_state_error
from booster_train.tasks.manager_based.supermimic_robust.models import Critic, Dynamics, SensorActor
from booster_train.tasks.manager_based.supermimic_robust.replay import SensorReplay
from booster_train.tasks.manager_based.supermimic_legacy.rewards import tracking_reward_terms
from booster_train.tasks.manager_based.supermimic_robust.sensors import (
    add_sensor_noise, noise_half_widths, reference_actor_goal, sensor_dim, sensor_observation,
)
from booster_train.tasks.manager_based.supermimic_robust.tracking import (
    motion_origin, place_points, place_quats, place_vectors, robust_reward_cfg,
)

URDF = '/root/booster_assets/robots/K1/K1_22dof.urdf'
CLIP = '/root/booster_assets/motions/K1/k1_fight_001.npz'
BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link', 'Right_Hip_Roll',
          'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3', 'left_hand_link',
          'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']


def _reference():
    import numpy as np
    names = [str(v) for v in np.load(CLIP)['joint_names'].tolist()]
    return Reference(CLIP, names, BODIES), names


def test_schedule_and_delay():
    cfg = RobustCfg()
    cfg.validate()
    assert cfg.history_length == 10 and cfg.goal_frames == 10 and cfg.goal_stride == 5
    assert cfg.stochastic_policy and cfg.action_noise_std == 0 and cfg.entropy_alpha == 0
    assert cfg.actuator_delay_steps == (2, 8)
    assert cfg.push_interval_s == (2.0, 4.0) and cfg.push_speed_range == (0.2, 0.3)
    assert abs(cfg.updates_per_vector_step - 0.4) < 1e-12


def test_goal_comes_from_the_reference_window():
    reference, _names = _reference()
    phase = torch.tensor([10, 40])
    goal = reference_actor_goal(reference, phase, 10, 5)
    joints = reference.q.shape[-1]
    last = reference.last_frame_of(phase)
    ids = torch.minimum(phase[:, None] + torch.arange(10) * 5, last[:, None])
    content = torch.cat((reference.q[ids], reference.dq[ids]), -1).flatten(1)
    inverse = conjugate(heading(reference.r[phase, reference.root]))[:, None]
    orientation = rotation6(multiply(inverse, reference.r[ids, reference.root])).flatten(1)
    assert torch.equal(goal, torch.cat((content, orientation), -1))
    assert goal.shape[-1] == 10 * (2 * joints + 6)
    root = torch.zeros(2, 7)
    root[:, 3] = 1
    yawed = root.clone()
    yawed[:, 3] = 0
    yawed[:, 6] = 1
    same_robot = goals_from_reference(reference, phase, root[:, :3], root[:, 3:7])[1]
    turned_robot = goals_from_reference(reference, phase, yawed[:, :3], yawed[:, 3:7])[1]
    assert not torch.allclose(same_robot, turned_robot)
    assert torch.equal(reference_actor_goal(reference, phase), reference_actor_goal(reference, phase))


def test_sensor_noise_spares_the_command():
    joints = 22
    state = torch.zeros(3, 13 + 2 * joints)
    state[:, 3] = 1
    state[:, 7:7 + joints] = 0.2
    command = torch.arange(joints, dtype=torch.float32).expand(3, -1)
    default_q = torch.zeros(joints)
    bias = torch.full((3, joints), 0.01)
    observed = sensor_observation(state, command, bias, default_q)
    assert observed.shape[-1] == sensor_dim(joints)
    assert torch.equal(observed[:, :joints], state[:, 7:7 + joints] + bias - default_q)
    assert torch.equal(observed[:, -joints:], command)
    half = noise_half_widths(joints)
    assert torch.equal(half[-joints:], torch.zeros(joints))
    noisy = add_sensor_noise(observed, half)
    assert torch.equal(noisy[:, -joints:], command)
    assert not torch.equal(noisy[:, :joints], observed[:, :joints])


def test_gaussian_update_uses_ten_frames():
    reference, names = _reference()
    kinematics = Kinematics(URDF, names, BODIES)
    cfg = RobustCfg().smoke()
    cfg.dynamics_hidden = (16, 16)
    cfg.actor_hidden = (16, 16)
    cfg.critic_hidden = (16,)
    cfg.validate()
    joints = 22
    goal = cfg.goal_frames * (2 * joints + 6)
    dynamics = Dynamics(joints, 26, cfg.dynamics_hidden, torch.ones(joints), torch.zeros(joints))
    actor = SensorActor(joints, goal, 8, cfg.actor_hidden, cfg.history_length,
                        cfg.log_std_min, cfg.log_std_max, cfg.log_std_init)
    critic = Critic(54 + goal + 30 + 26, cfg.critic_hidden)
    learner = RobustLearner(dynamics, actor, critic, reference, kinematics,
                            torch.tensor([[-10., 10.]]).repeat(joints, 1), cfg, torch.device('cpu'),
                            torch.zeros(joints))
    window = torch.zeros(4, cfg.model_window, 57)
    window[..., 2] = 0.6
    window[..., 3] = 1
    loss = learner.fit_world(window, torch.zeros(4, cfg.model_window, joints), torch.zeros(4, 26))
    assert learner.updates == 1
    assert torch.isfinite(loss['Loss/state'])
    assert scaled_state_error(window[:, 0], window[:, 0], learner.state_error_scale).abs().max() == 0
    for key in ('Model/state', 'Model/nse_1step', 'Model/nse_8step'):
        assert key in loss and torch.isfinite(loss[key])
    spec = StateSpec(joints, SuperMimicCfg())
    predicted, target = torch.randn(2, 57), torch.randn(2, 57)
    predicted[:, 3:7] = torch.nn.functional.normalize(predicted[:, 3:7], dim=-1)
    target[:, 3:7] = torch.nn.functional.normalize(target[:, 3:7], dim=-1)
    assert torch.allclose(scaled_state_error(predicted, target, learner.state_error_scale),
                          spec.error_vector(predicted, target), atol=1e-5)
    assert dynamics.net[-1].weight.std() > 0.02 and actor.mean_head.weight.std() > 0.02
    history = torch.zeros(4, 10, sensor_dim(joints))
    origin = torch.zeros(4, 10)
    origin[:, 6] = 1
    metrics = learner.improve(window[:, 0], torch.zeros(4, 26), torch.tensor([5, 6, 7, 8]),
                              torch.zeros(4, joints), history, origin)
    assert abs(learner.max_step_reward - 0.1) < 1e-6
    assert learner.updates == 2
    assert all(torch.isfinite(value) for value in metrics.values())
    mean = actor(history, torch.zeros(4, goal))
    sample, entropy = actor.sample(history, torch.zeros(4, goal))
    assert sample.shape == (4, joints) and not torch.allclose(sample, mean)
    assert torch.all(entropy < 0)
    flat = actor.hidden(history, torch.zeros(4, goal))
    assert flat.shape[0] == 4


def test_replay_cuts_a_push():
    replay = SensorReplay(1, 8)
    for step in range(6):
        replay.append(
            state=torch.full((1, 3), float(step)),
            action=torch.zeros(1, 2),
            prev_action=torch.zeros(1, 2),
            context=torch.zeros(1, 4),
            phase=torch.tensor([step]),
            boundary=torch.tensor([step == 3]),
            sensor_history=torch.full((1, 10, 4), float(step)),
            origin=torch.tensor([[0, 0, 0, 0, 0, 0, 1, 0, 0, 0]]),
        )
    states, _actions, _context = replay.sample_window(8, 3, torch.device('cpu'))
    for row in states[:, :, 0]:
        assert not (row[0] < 3 and row[-1] > 3)
    seeds = replay.sample_seeds(2, torch.device('cpu'))
    assert seeds['sensor_history'].shape == (2, 10, 4)


def _yaw_quat(angle):
    half = angle / 2
    quat = torch.zeros(4)
    quat[0] = torch.cos(half)
    quat[3] = torch.sin(half)
    return quat


def test_motion_is_placed_on_the_reset_pose():
    reward = robust_reward_cfg(0.02)
    assert (reward.w_root_pos, reward.w_root_ori, reward.w_body_pos, reward.w_body_ori,
            reward.w_body_lin_vel, reward.w_body_ang_vel) == (0.2, 0.2, 1.0, 1.2, 1.3, 1.1)
    assert reward.w_action_rate == -0.03 and reward.w_joint_limit == -2.0
    assert reward.std_body_pos == 0.2 and reward.std_body_ori == 0.25
    assert reward.std_body_lin_vel == 0.6 and reward.std_body_ang_vel == 1.5
    assert abs(reward.max_step_reward - 0.1) < 1e-6

    reference, _names = _reference()
    start, later = 0, 20
    ref_pos = reference.p[start, reference.root]
    ref_quat = reference.r[start, reference.root]
    robot_pos = ref_pos + torch.tensor([1.0, -2.0, 0.05])
    robot_quat = multiply(heading(_yaw_quat(torch.tensor(1.2))), ref_quat)
    origin = motion_origin(robot_pos, robot_quat, ref_pos, ref_quat)
    placed = place_points(reference.p[start], origin)[reference.root]
    assert torch.allclose(placed, robot_pos, atol=1e-5)
    assert abs(yaw(place_quats(ref_quat, origin)) - yaw(robot_quat)) < 1e-5
    # The clip's absolute yaw is replaced by the robot's initial yaw. Turns inside the clip stay.
    turned = motion_origin(torch.zeros(3), _yaw_quat(torch.tensor(1.5707963)),
                           reference.p[start, reference.root], reference.r[start, reference.root])
    placed_start = place_quats(reference.r[start, reference.root], turned)
    placed_later = place_quats(reference.r[later, reference.root], turned)
    assert abs(yaw(placed_start) - 1.5707963) < 1e-4
    relative = multiply(conjugate(reference.r[start, reference.root]), reference.r[later, reference.root])
    placed_relative = multiply(conjugate(placed_start), placed_later)
    assert torch.allclose(placed_relative, relative, atol=1e-5)
    # A heading difference of +90 degrees turns a forward offset to the left.
    right_angle = motion_origin(torch.zeros(3), _yaw_quat(torch.tensor(1.5707963)),
                                torch.zeros(3), _yaw_quat(torch.tensor(0.0)))
    offset = torch.zeros(14, 3)
    offset[:, 0] = 0.4
    spun = place_points(offset, right_angle)
    assert torch.allclose(spun[:, :2], torch.tensor([0.0, 0.4]), atol=1e-4)
    velocity = place_vectors(torch.tensor([[1.0, 0.0, 0.0]]), right_angle)
    assert torch.allclose(velocity, torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-4)
    # Matching the placed bodies scores a full step; the clip's absolute yaw does not.
    posed_pos = place_points(reference.p[later], turned)
    posed_quat = place_quats(reference.r[later], turned)
    joints = reference.q[later]
    limits = torch.stack((joints - 1, joints + 1), -1)
    terms = tracking_reward_terms(
        robot_body_pos_w=posed_pos, robot_body_quat_w=posed_quat,
        robot_body_lin_vel_w=place_vectors(reference.v[later], turned),
        robot_body_ang_vel_w=place_vectors(reference.w[later], turned),
        ref_body_pos_w=posed_pos, ref_body_quat_w=posed_quat,
        ref_body_lin_vel_w=place_vectors(reference.v[later], turned),
        ref_body_ang_vel_w=place_vectors(reference.w[later], turned),
        anchor_index=reference.root, joint_pos=joints, action=torch.zeros(22), prev_action=torch.zeros(22),
        soft_limits=limits, cfg=reward, reanchor=False)
    assert abs(terms['total'].item() - 0.1) < 1e-5


if __name__ == '__main__':
    test_schedule_and_delay()
    test_goal_comes_from_the_reference_window()
    test_sensor_noise_spares_the_command()
    test_gaussian_update_uses_ten_frames()
    test_replay_cuts_a_push()
    test_motion_is_placed_on_the_reset_pose()
    print('ROBUST_OK')
