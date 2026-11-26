"""Same loop as aligned; only the actor is the goal-attention variant."""
from collections import deque
from pathlib import Path
import torch
from torch.utils.tensorboard import SummaryWriter
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner
from booster_train.tasks.manager_based.supermimic_aligned.models import Critic, Dynamics
from booster_train.tasks.manager_based.supermimic_aligned.replay import Replay
from booster_train.tasks.manager_based.supermimic_aligned.representation import actor_obs_dim
from booster_train.tasks.manager_based.supermimic_aligned.runner import AlignedRunner, Ratio
from .models import GoalAttnActor


class GoalAttnRunner(AlignedRunner):
    def __init__(self, env, cfg, output):
        cfg.validate()
        self.env, self.cfg, self.output = env, cfg, Path(output)
        self.device = torch.device(env.device)
        robot = env.scene['robot']
        command = env.command_manager.get_term('motion')
        self.reference = command.motion
        self.kinematics = env.backend().kinematics
        joints = robot.num_joints
        action = env.action_manager.get_term('joint_pos')
        scale = action._scale[0] if action._scale.ndim == 2 else action._scale
        offset = action._offset[0] if torch.is_tensor(action._offset) and action._offset.ndim == 2 else action._offset
        context_dim = env._sm_context.shape[-1]
        goal_dim = cfg.goal_frames * (2 * joints + 6)
        world_goal_dim = goal_dim + cfg.goal_frames * 3
        rep_dim = 10 + 2 * joints
        obs_dim = actor_obs_dim(joints, cfg.actor_obs)
        default_q = getattr(env, '_sm_nominal_q', robot.data.default_joint_pos[0]).detach().float()
        self.default_q = default_q.to(self.device)
        self.dynamics = Dynamics(joints, context_dim, cfg.dynamics_hidden, scale, offset).to(self.device)
        self.actor = GoalAttnActor(
            joints, cfg.goal_frames, cfg.goal_d_model, cfg.goal_n_heads, cfg.goal_ff_mult,
            cfg.latent_dim, cfg.actor_hidden, cfg.stochastic_policy,
            cfg.log_std_min, cfg.log_std_max, cfg.log_std_init, obs_dim).to(self.device)
        self.critic = Critic(rep_dim + world_goal_dim + context_dim, cfg.critic_hidden).to(self.device)
        self.learner = Learner(self.dynamics, self.actor, self.critic, self.reference, self.kinematics,
                               robot.data.soft_joint_pos_limits[0], cfg, self.device, self.default_q).to(self.device)
        self.replay = Replay(env.num_envs, cfg.replay_steps, cfg.replay_device)
        self.writer = SummaryWriter(str(self.output / 'tensorboard'))
        self.metrics_file = open(self.output / 'metrics.jsonl', 'a', buffering=1)
        self.previous_action = torch.zeros(env.num_envs, joints, device=self.device)
        self.recent_return, self.recent_length, self.recent_normalized = (deque(maxlen=100) for _ in range(3))
        self.ratio = Ratio(cfg.updates_per_vector_step)
        self.steps = 0
        env.action_manager.get_term('joint_pos').cfg.noise_std = 0.
