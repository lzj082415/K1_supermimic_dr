"""Horizontal trunk-velocity kicks, once every few seconds."""
import math
import torch


def push_trunk(env, env_ids, speed_range=(0.2, 0.3)):
    """Add a horizontal speed of ``speed_range`` in a random direction.

    Isaac's interval event calls this only for the environments whose timer
    expired. The kick is applied after the physics step, so the next control
    state is the one that carries it.
    """
    if getattr(env.cfg, 'evaluation', False):
        return
    robot = env.scene['robot']
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
        count = env.num_envs
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long).reshape(-1)
        count = env_ids.shape[0]
    if count == 0:
        return
    velocity_all = robot.data.root_vel_w
    velocity_all = velocity_all.torch if hasattr(velocity_all, 'torch') else velocity_all
    velocity = velocity_all[env_ids].clone()
    direction = torch.rand(count, device=velocity.device) * (2 * math.pi)
    speed = torch.empty(count, device=velocity.device).uniform_(speed_range[0], speed_range[1])
    velocity[:, 0] = velocity[:, 0] + speed * direction.cos()
    velocity[:, 1] = velocity[:, 1] + speed * direction.sin()
    robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
    pushed = getattr(env, '_sm_pushed', None)
    if pushed is None or pushed.shape[0] != env.num_envs:
        pushed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._sm_pushed = pushed
    pushed[env_ids] = True
