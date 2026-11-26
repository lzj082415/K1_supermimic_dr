"""CPU checks for the official-aligned gencoord update. No Isaac Sim."""
import math
import torch
from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import rotate
from booster_train.tasks.manager_based.supermimic_legacy.task import Reference
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedCfg, AlignedGaussCfg
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner
from booster_train.tasks.manager_based.supermimic_aligned.models import Actor, Critic, Dynamics
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    actor_obs_dim, actor_observation, aux_state, full_state, goals_from_reference, integrate,
    loss_blocks, represent, substep_coeff, termination_probability,
)

URDF = '/root/booster_assets/robots/K1/K1_22dof.urdf'
CLIP = '/root/gpufree-share/datasets/cmu_R1_to_K1_50hz/01/01_01_stageii.npz'
BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link', 'Right_Hip_Roll',
          'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3', 'left_hand_link',
          'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']


def test_schedule_matches_official_ratio():
    cfg = AlignedCfg()
    cfg.validate()
    assert cfg.actor_obs == 'proprio'
    assert cfg.actuator_delay_steps == (4, 8)
    assert abs(cfg.updates_per_vector_step - 0.4) < 1e-12
    gauss = AlignedGaussCfg()
    gauss.validate()
    assert gauss.stochastic_policy and gauss.action_noise_std == 0 and gauss.entropy_alpha == 0
    assert abs(math.exp(gauss.log_std_init) - 0.2) < 1e-12
    assert gauss.actuator_delay_steps == (4, 8)


def test_proprio_drops_root_height_and_body_lin_vel():
    joints = 22
    assert actor_obs_dim(joints, 'proprio') == 6 + 3 * joints
    assert actor_obs_dim(joints, 'rep_state') == 10 + 2 * joints
    state = torch.zeros(2, 13 + 2 * joints)
    state[:, 2] = 0.6
    state[:, 3] = 1.0
    default_q = torch.zeros(joints)
    previous = torch.zeros(2, joints)
    baseline = actor_observation(represent(state), previous, default_q, 'proprio')
    shifted = state.clone()
    shifted[:, 2] = 1.1
    shifted[:, 7 + joints:10 + joints] = 2.0
    changed = actor_observation(represent(shifted), previous, default_q, 'proprio')
    assert baseline.shape[-1] == 6 + 3 * joints
    assert torch.allclose(baseline, changed)


def test_goal_and_integration_and_termination():
    import numpy as np
    names = [str(v) for v in np.load(CLIP)['joint_names'].tolist()]
    reference = Reference(CLIP, names, BODIES)
    phase = torch.tensor([10, 20])
    state = torch.zeros(2, 13 + 44)
    state[:, 2] = 0.6
    state[:, 3] = 1
    state[:, 7 + 22] = 1
    world, actor = goals_from_reference(reference, phase, state[:, :3], state[:, 3:7])
    assert actor.shape == (2, 10 * (44 + 6))
    assert world.shape == (2, actor.shape[-1] + 30)
    aux, rep = aux_state(state), represent(state)
    nxt_aux, nxt_rep = integrate(aux, rep, torch.zeros(2, 28), 0.02, substep_coeff(4))
    moved = full_state(nxt_aux, nxt_rep)
    assert torch.allclose(moved[:, 0], torch.full((2,), 0.02), atol=1e-5)
    delta = torch.zeros(2, 28)
    delta[:, 0] = 1
    stepped, _ = integrate(aux, rep, delta, 0.02, 0.625)
    assert torch.allclose(stepped[:, 0], torch.full((2,), 0.02 + 0.0125), atol=1e-5)
    prob = termination_probability(state[:, :3], state[:, 3:7], state[:, :3], state[:, 3:7], 0.25, 0.8, 0.05)
    assert torch.allclose(prob, torch.sigmoid(torch.full((2,), -20.0)))
    shifted = state.clone()
    shifted[:, 2] -= 0.25
    at = termination_probability(shifted[:, :3], shifted[:, 3:7], state[:, :3], state[:, 3:7], 0.25, 0.8, 0.05)
    assert torch.allclose(at, torch.full((2,), 0.5))
    yaw = torch.tensor([[math.cos(0.3), 0., 0., math.sin(0.3)]])
    basis = torch.eye(3)
    columns = torch.stack([rotate(yaw, basis[i]) for i in range(3)], -1)
    pose = torch.zeros(1, 7)
    pose[:, 2] = 1
    pose[:, 3:7] = yaw
    blocks = loss_blocks(pose, torch.zeros(1, 54))
    assert torch.allclose(blocks['root_ori'].reshape(3, 3), columns * math.sqrt(0.5), atol=1e-5)


def _learner(stochastic):
    import numpy as np
    names = [str(v) for v in np.load(CLIP)['joint_names'].tolist()]
    reference = Reference(CLIP, names, BODIES)
    kinematics = Kinematics(URDF, names, BODIES)
    cfg = (AlignedGaussCfg if stochastic else AlignedCfg)().smoke()
    cfg.dynamics_hidden = (16, 16)
    cfg.actor_hidden = (16, 16)
    cfg.critic_hidden = (16,)
    cfg.validate()
    joints, goal = 22, cfg.goal_frames * (44 + 6)
    obs_dim = actor_obs_dim(joints, cfg.actor_obs)
    dynamics = Dynamics(joints, 26, cfg.dynamics_hidden, torch.ones(joints), torch.zeros(joints))
    actor = Actor(joints, goal, 8, cfg.actor_hidden, stochastic, cfg.log_std_min, cfg.log_std_max,
                  cfg.log_std_init, obs_dim)
    critic = Critic(54 + goal + 30 + 26, cfg.critic_hidden)
    learner = Learner(dynamics, actor, critic, reference, kinematics,
                      torch.tensor([[-10., 10.]]).repeat(joints, 1), cfg, torch.device('cpu'),
                      torch.zeros(joints))
    return learner, cfg, obs_dim


def test_vanilla_and_gaussian_updates():
    for stochastic in (False, True):
        learner, cfg, obs_dim = _learner(stochastic)
        window = torch.zeros(4, cfg.model_window, 57)
        window[..., 2] = 0.6
        window[..., 3] = 1
        actions = torch.zeros(4, cfg.model_window, 22)
        context = torch.zeros(4, 26)
        loss = learner.fit_world(window, actions, context)
        assert torch.isfinite(loss['Loss/state'])
        phase = torch.tensor([5, 6, 7, 8])
        metrics = learner.improve(window[:, 0], context, phase, torch.zeros(4, 22))
        assert all(torch.isfinite(value) for value in metrics.values())
        history = torch.zeros(4, 1, obs_dim)
        goal = torch.zeros(4, cfg.goal_frames * (44 + 6))
        mean = learner.actor(history, goal)
        if stochastic:
            sample, entropy = learner.actor.sample(history, goal)
            assert sample.shape == mean.shape and not torch.allclose(sample, mean)
            assert torch.all(entropy < 0)
        else:
            assert learner.actor.sample(history, goal)[1].abs().sum() == 0


def test_replay_rejects_a_reset_inside_the_window():
    from booster_train.tasks.manager_based.supermimic_aligned.replay import Replay
    replay = Replay(1, 8)
    for step in range(6):
        replay.append(
            state=torch.full((1, 3), float(step)),
            action=torch.zeros(1, 2),
            prev_action=torch.zeros(1, 2),
            context=torch.zeros(1, 4),
            phase=torch.tensor([step]),
            boundary=torch.tensor([step == 3]),
        )
    states, actions, context = replay.sample_window(8, 3, torch.device('cpu'))
    assert states.shape == (8, 3, 3) and actions.shape[1] == 3 and context.shape == (8, 4)
    for row in states[:, :, 0]:
        assert not (row[0] < 3 and row[-1] > 3)


if __name__ == '__main__':
    test_schedule_matches_official_ratio()
    test_proprio_drops_root_height_and_body_lin_vel()
    test_goal_and_integration_and_termination()
    test_vanilla_and_gaussian_updates()
    test_replay_rejects_a_reset_inside_the_window()
    print('ALIGNED_OK')
