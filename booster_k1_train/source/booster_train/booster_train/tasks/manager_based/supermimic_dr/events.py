"""LAFAN1 deploy DR on reset, plus the robust trunk push.

Privileged context written for the world model / critic:
  [friction, encoder_bias(N), com_xyz(3), mass_scale, motor_scale, delay_steps]
"""
import torch
from booster_train.tasks.manager_based.supermimic_legacy.sim_mdp import (
    physics_tensor, resolve_env_ids, warp_tensor,
)
from booster_train.tasks.manager_based.supermimic_robust.events import push_trunk  # noqa: F401
from .context import CONTEXT_EXTRAS, context_width


def _set_shared_actuator_delay(robot, ids, lags):
    """Force every delayed actuator group to the same per-env lag (physics steps)."""
    for actuator in robot.actuators.values():
        for attr in ('positions_delay_buffer', 'velocities_delay_buffer', 'efforts_delay_buffer'):
            buf = getattr(actuator, attr, None)
            if buf is None or not hasattr(buf, 'set_time_lag'):
                continue
            buf.set_time_lag(lags, ids)
            buf.reset(ids)


def randomize_lafan_dr(env, env_ids,
                       friction_range=(0.3, 0.8),
                       mass_scale_range=(0.9, 1.1),
                       com_scale=0.1,
                       motor_scale_range=(0.8, 1.2)):
    """Reset-time DR; mass / motor / delay are also stored in privileged context.

    Friction μ is dynamic friction on foot shapes only; static = 1.15×μ.
    Terrain stays at 1.0 with PhysX multiply → effective contact ≈ μ.
    """
    robot = env.scene['robot']
    ids = resolve_env_ids(env_ids, env.num_envs, env.device)
    n = robot.num_joints
    width = context_width(n)
    if not hasattr(env, '_sm_context') or env._sm_context.shape[-1] != width:
        env._sm_context = torch.zeros(env.num_envs, width, device=env.device)
        env._sm_nominal_q = robot.data.default_joint_pos[0].clone()
        view = robot.root_physx_view
        env._sm_nominal_com = physics_tensor(view.get_coms(), (view.count, view.max_links, 7))
        env._sm_nominal_mass = physics_tensor(view.get_masses(), (view.count, view.max_links)).clone()
        env._sm_com_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        lo, hi = friction_range
        env._sm_friction_buckets = lo + (hi - lo) * torch.rand(env.cfg.friction_buckets, device=env.device)
        counts = [robot._physics_sim_view.create_rigid_body_view(link).max_shapes
                  for link in robot.root_physx_view.link_paths[0]]
        if sum(counts) != robot.root_physx_view.max_shapes:
            raise RuntimeError('Cannot map K1 foot collision shapes')
        shapes, offset = [], 0
        for body, count in zip(robot.body_names, counts):
            if body in ('left_foot_link', 'right_foot_link'):
                shapes.extend(range(offset, offset + count))
            offset += count
        if not shapes:
            raise RuntimeError('No K1 foot collision shapes')
        env._sm_foot_shapes = shapes
        env._sm_nominal_stiffness = {}
        env._sm_nominal_damping = {}
        for name, actuator in robot.actuators.items():
            if hasattr(actuator, 'stiffness') and torch.is_tensor(actuator.stiffness):
                env._sm_nominal_stiffness[name] = actuator.stiffness.detach().clone()
                env._sm_nominal_damping[name] = actuator.damping.detach().clone()

    context = env._sm_context[ids].clone()
    choices = torch.randint(len(env._sm_friction_buckets), (len(ids),), device=env.device)
    context[:, 0] = env._sm_friction_buckets[choices]
    context[:, 1:1 + n] = (torch.rand(len(ids), n, device=env.device) * 2 - 1) * 0.01
    half = context.new_tensor([0.5, 0.5, 0.5]) * float(com_scale)
    com = (torch.rand(len(ids), 3, device=env.device) * 2 - 1) * half
    context[:, 1 + n:4 + n] = com

    mass_scale = torch.empty(len(ids), device=env.device).uniform_(*mass_scale_range)
    motor_scale = torch.empty(len(ids), device=env.device).uniform_(*motor_scale_range)

    # Shared delay across actuator groups; override the independent actuator.reset draws.
    delay_lo = delay_hi = 0
    for actuator in robot.actuators.values():
        if hasattr(actuator, 'cfg') and hasattr(actuator.cfg, 'min_delay'):
            delay_lo = int(actuator.cfg.min_delay)
            delay_hi = int(actuator.cfg.max_delay)
            break
    lags = torch.randint(delay_lo, delay_hi + 1, (len(ids),), device=env.device, dtype=torch.int)
    if getattr(env.cfg, 'evaluation', False):
        context.zero_()
        context[:, 0] = 0.55
        mass_scale.fill_(1.)
        motor_scale.fill_(1.)
        lags.zero_()
    context[:, 4 + n] = mass_scale
    context[:, 5 + n] = motor_scale
    context[:, 6 + n] = lags.float()
    env._sm_context[ids] = context
    _set_shared_actuator_delay(robot, ids, lags)

    view = robot.root_physx_view
    materials = physics_tensor(view.get_material_properties(), (view.count, view.max_shapes, 3))
    mid = ids.to(materials.device)
    shape_ids = torch.tensor(env._sm_foot_shapes, device=materials.device)
    mu = context[:, 0].to(materials.device)
    materials[mid[:, None], shape_ids[None], 0] = (mu * 1.15)[:, None]
    materials[mid[:, None], shape_ids[None], 1] = mu[:, None]
    materials[mid[:, None], shape_ids[None], 2] = 0.
    import warp as wp
    view.set_material_properties(warp_tensor(materials, wp.float32),
                                 warp_tensor(ids.to(dtype=torch.int32), wp.int32))

    masses = physics_tensor(view.get_masses(), (view.count, view.max_links)).clone()
    cid = ids.to(masses.device)
    masses[cid] = env._sm_nominal_mass[cid] * mass_scale.to(masses.device)[:, None]
    view.set_masses(warp_tensor(masses, wp.float32), warp_tensor(ids.to(dtype=torch.int32), wp.int32))

    coms = physics_tensor(view.get_coms(), (view.count, view.max_links, 7)).clone()
    root = robot.body_names.index('Trunk')
    coms[cid, root, :3] = env._sm_nominal_com[cid, root, :3] + com.to(coms.device)
    view.set_coms(warp_tensor(coms, wp.float32), warp_tensor(ids.to(dtype=torch.int32), wp.int32))
    robot.data._body_com_pose_b.timestamp = -1.
    env._sm_com_initialized[ids] = True

    for name, actuator in robot.actuators.items():
        if name not in env._sm_nominal_stiffness:
            continue
        base_k = env._sm_nominal_stiffness[name]
        base_d = env._sm_nominal_damping[name]
        actuator.stiffness[ids] = base_k[ids] * motor_scale.to(base_k.dtype)[:, None]
        actuator.damping[ids] = base_d[ids] * motor_scale.to(base_d.dtype)[:, None]
