"""CPU checks for the world-model past encoder. No Isaac Sim."""
from pathlib import Path
import torch
from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics
from booster_train.tasks.manager_based.supermimic_legacy.task import Reference
from booster_train.tasks.manager_based.supermimic_past.config import PastCfg, PastGaussCfg
from booster_train.tasks.manager_based.supermimic_past.learner import PastLearner
from booster_train.tasks.manager_based.supermimic_past.models import PastDynamics, PastEncoder
from booster_train.tasks.manager_based.supermimic_aligned.models import Actor, Critic
from booster_train.tasks.manager_based.supermimic_aligned.representation import actor_obs_dim

URDF = '/root/booster_assets/robots/K1/K1_22dof.urdf'
CANDIDATES = (
    Path('/root/gpufree-share/datasets/cmu_R1_to_K1_50hz/01/01_01_stageii.npz'),
    Path('/root/gpufree-share/cmu_R1_to_K1_50hz/01/01_01_stageii.npz'),
)
BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link', 'Right_Hip_Roll',
          'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3', 'left_hand_link',
          'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']


def _clip():
    for path in CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError('CMU clip for the past-encoder test is missing')


def test_past_config_and_encoder_shape():
    cfg = PastCfg()
    cfg.validate()
    assert cfg.past_length == 10
    assert cfg.past_stride_steps == 5
    assert cfg.past_dense_length == 50
    gauss = PastGaussCfg()
    gauss.validate()
    assert gauss.stochastic_policy and gauss.action_noise_std == 0
    joints, past_length = 22, 4
    encoder = PastEncoder(joints, past_length, 32, (16, 16))
    past = torch.randn(2, past_length, 54)
    feature = encoder(past)
    assert feature.shape == (2, 32)
    assert torch.all(feature.abs() <= 1)
    other = past.clone()
    other[..., 0] += 1
    assert not torch.allclose(encoder(past), encoder(other))


def test_world_model_uses_past_and_actor_stays_official():
    import numpy as np
    names = [str(v) for v in np.load(_clip())['joint_names'].tolist()]
    reference = Reference(str(_clip()), names, BODIES)
    kinematics = Kinematics(URDF, names, BODIES)
    cfg = PastCfg().smoke()
    cfg.dynamics_hidden = (16, 16)
    cfg.actor_hidden = (16, 16)
    cfg.critic_hidden = (16,)
    cfg.past_length = 4
    cfg.validate()
    joints = 22
    goal_dim = cfg.goal_frames * (44 + 6)
    world_goal_dim = goal_dim + cfg.goal_frames * 3
    obs_dim = actor_obs_dim(joints, cfg.actor_obs)
    dynamics = PastDynamics(
        joints, 26, cfg.latent_dim, cfg.past_length, cfg.dynamics_hidden,
        torch.ones(joints), torch.zeros(joints))
    actor = Actor(joints, goal_dim, cfg.latent_dim, cfg.actor_hidden, obs_dim=obs_dim)
    critic = Critic(54 + world_goal_dim + 26, cfg.critic_hidden)
    learner = PastLearner(dynamics, actor, critic, reference, kinematics,
                          torch.tensor([[-10., 10.]]).repeat(joints, 1), cfg, torch.device('cpu'),
                          torch.zeros(joints))
    seen = []

    def remember(_module, inputs):
        # dynamics forward args: (rep, action, context, past_latent)
        seen.append(inputs[3].detach().clone())

    handle = dynamics.register_forward_pre_hook(remember)
    window = torch.zeros(4, cfg.model_window, 57)
    window[..., 2] = 0.6
    window[..., 3] = 1
    past = torch.randn(4, cfg.past_length, 54)
    loss = learner.fit_world(window, torch.zeros(4, cfg.model_window, joints), torch.zeros(4, 26), past)
    assert torch.isfinite(loss['Loss/state'])
    assert len(seen) == cfg.model_window - 1
    assert all(torch.allclose(item, seen[0]) for item in seen[1:])
    assert dynamics.past_encoder.net[0].weight.grad is not None
    assert dynamics.past_encoder.net[0].weight.grad.abs().sum() > 0
    seen.clear()
    metrics = learner.improve(
        window[:, 0], torch.zeros(4, 26), torch.tensor([5, 6, 7, 8]), torch.zeros(4, joints), past)
    handle.remove()
    assert all(torch.isfinite(value) for value in metrics.values())
    assert len(seen) == cfg.horizon
    assert all(torch.allclose(item, seen[0]) for item in seen[1:])
    # Deployable actor: no past argument, proprio width (no z / v_b).
    history = torch.zeros(2, 1, obs_dim)
    goal = torch.zeros(2, goal_dim)
    assert actor(history, goal).shape == (2, joints)
    assert obs_dim == 6 + 3 * joints


def test_replay_returns_the_past_window():
    from booster_train.tasks.manager_based.supermimic_past.replay import PastReplay
    replay = PastReplay(1, 4)
    for step in range(3):
        replay.append(
            state=torch.full((1, 3), float(step)),
            action=torch.zeros(1, 2),
            prev_action=torch.zeros(1, 2),
            context=torch.zeros(1, 4),
            phase=torch.tensor([step]),
            boundary=torch.zeros(1, dtype=torch.bool),
            past=torch.full((1, 2, 3), float(step)),
        )
    seeds = replay.sample_seeds(5, torch.device('cpu'))
    assert seeds['past'].shape == (5, 2, 3)
    assert torch.equal(seeds['past'][:, 0, 0], seeds['state'][:, 0])
    states, actions, context, past = replay.sample_window(1, 2, torch.device('cpu'))
    assert past.shape == (1, 2, 3)


if __name__ == '__main__':
    test_past_config_and_encoder_shape()
    test_world_model_uses_past_and_actor_stays_official()
    test_replay_returns_the_past_window()
    print('PAST_OK')
