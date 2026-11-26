"""All K1/Isaac Lab adapters are local; no runtime dependency on the G1 repository."""
import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab.managers import CommandTerm, CommandTermCfg
from dataclasses import MISSING
from .task import Reference
from .reset_sampling import ReturnSampler
from .math_utils import conjugate, multiply, rotate, angle, xyzw_to_wxyz, wxyz_to_xyzw


def warp_tensor(tensor, dtype):
    import warp as wp
    return wp.from_torch(tensor.detach().contiguous().cpu(), dtype=dtype)


def physics_tensor(value, shape):
    """PhysX tensor views now return Warp arrays."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().clone()
    else:
        import warp as wp
        tensor = wp.to_torch(value).detach().clone()
    return tensor if tuple(tensor.shape) == tuple(shape) else tensor.reshape(shape)


def resolve_env_ids(env_ids, num_envs, device):
    """Isaac Lab 3 may pass slice(None) for a full reset."""
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long).reshape(-1)
    if env_ids is None or env_ids == slice(None):
        return torch.arange(num_envs, device=device, dtype=torch.long)
    if isinstance(env_ids, slice):
        return torch.arange(num_envs, device=device, dtype=torch.long)[env_ids]
    return torch.as_tensor(env_ids, device=device, dtype=torch.long).reshape(-1)


class SuperMimicMotionCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        paths = cfg.motion_files or cfg.motion_dir or cfg.motion_file
        self.motion = Reference(paths, self.robot.joint_names, cfg.body_names, self.device)
        self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
        self.body_indexes = torch.tensor(self.robot.find_bodies(cfg.body_names, preserve_order=True)[0], device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.resample_serial = torch.zeros_like(self.time_steps)
        self.metrics = {key: torch.zeros(self.num_envs, device=self.device) for key in
                        ('sampling_entropy', 'sampling_top1_prob', 'sampling_top1_bin',
                         'error_anchor_pos', 'error_anchor_rot', 'error_joint_pos')}
        self.return_sampler = ReturnSampler(self.motion, env.step_dt, device=self.device)
        # Filled when track_origin is set, at the pose written on each reset.
        self.track_origin = False
        self.robot_init_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.robot_init_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.robot_init_quat[:, 0] = 1
        self.ref_init_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.ref_init_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.ref_init_quat[:, 0] = 1
        print(f'[INFO] Motion library: {self.motion.num_clips} clips, {self.motion.length} frames', flush=True)
        self._skip_advance = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._clip_end = torch.zeros_like(self._skip_advance)

    @property
    def command(self):
        return torch.cat((self.motion.joint_pos[self.time_steps], self.motion.joint_vel[self.time_steps]), -1)

    def _set_debug_vis_impl(self, debug_vis):
        pass

    def _debug_vis_callback(self, event):
        pass

    def _adaptive_sampling(self, env_ids):
        self.time_steps[env_ids] = self.return_sampler.sample(len(env_ids))
        p = self.return_sampler.probabilities()
        entropy = -(p*p.clamp_min(1e-12).log()).sum()/torch.log(p.new_tensor(max(len(p), 2)))
        self.metrics['sampling_entropy'][:] = entropy
        value, index = p.max(0)
        self.metrics['sampling_top1_prob'][:] = value
        self.metrics['sampling_top1_bin'][:] = index.float()/len(p)

    def _resample_command(self, env_ids):
        env_ids = resolve_env_ids(env_ids, self.num_envs, self.device)
        if not len(env_ids):
            return
        self._adaptive_sampling(env_ids)
        if self.cfg.play:
            starts = self.motion.clip_start
            self.time_steps[env_ids] = starts[torch.arange(len(env_ids), device=self.device) % len(starts)]
        frame = self.time_steps[env_ids].clone()
        root = self.motion.root
        position = self.motion.body_pos_w[frame, root]+self._env.scene.env_origins[env_ids]
        orientation = self.motion.body_quat_w[frame, root].clone()
        linear = self.motion.body_lin_vel_w[frame, root].clone()
        angular = self.motion.body_ang_vel_w[frame, root].clone()
        joints = self.motion.joint_pos[frame].clone()
        joint_vel = self.motion.joint_vel[frame].clone()
        if not self._env.cfg.evaluation:
            def perturb(ranges):
                bounds = torch.tensor([ranges.get(k, (0., 0.)) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')], device=self.device)
                return bounds[:, 0]+torch.rand(len(env_ids), 6, device=self.device)*(bounds[:, 1]-bounds[:, 0])
            pose_noise = perturb(self.cfg.pose_range)
            position = position+pose_noise[:, :3]
            noise_quat = xyzw_to_wxyz(quat_from_euler_xyz(*pose_noise[:, 3:].unbind(-1)))
            orientation = multiply(noise_quat, orientation)
            velocity_noise = perturb(self.cfg.velocity_range)
            linear, angular = linear+velocity_noise[:, :3], angular+velocity_noise[:, 3:]
            low, high = self.cfg.joint_position_range
            joints = joints+low+torch.rand_like(joints)*(high-low)
        if self.track_origin:
            # Env-local pose actually written, and the clip pose it was taken from.
            self.robot_init_pos[env_ids] = position-self._env.scene.env_origins[env_ids]
            self.robot_init_quat[env_ids] = orientation
            self.ref_init_pos[env_ids] = self.motion.body_pos_w[frame, root]
            self.ref_init_quat[env_ids] = self.motion.body_quat_w[frame, root]
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joints = joints.clamp(limits[..., 0], limits[..., 1])
        self.robot.write_joint_state_to_sim(joints, joint_vel, env_ids=env_ids)
        self.robot.write_root_link_state_to_sim(
            torch.cat((position, wxyz_to_xyzw(orientation), linear, angular), -1), env_ids=env_ids)
        # Training reset follows the reproduction's target +1 convention. The
        # deterministic evaluation hook starts exactly at target frame zero.
        last = self.motion.last_frame_of(frame)
        self.time_steps[env_ids] = frame if self.cfg.play else torch.minimum(frame+1, last)
        self.resample_serial[env_ids] += 1
        self._skip_advance[env_ids] = True
        self._clip_end[env_ids] = False

    def _update_command(self):
        last = self.motion.last_frame_of(self.time_steps)
        next_frame = self.time_steps+(~self._skip_advance).long()
        over = next_frame > last
        self._clip_end |= over
        self.time_steps = torch.where(over, last, next_frame)
        self._skip_advance.zero_()

    def _update_metrics(self):
        phase = self.time_steps.clamp(0, self.motion.length-1)
        root = self.motion.root
        ref_p = self.motion.body_pos_w[phase, root]+self._env.scene.env_origins
        ref_r = self.motion.body_quat_w[phase, root]
        d = self.robot.data
        p, r = d.root_link_pos_w, xyzw_to_wxyz(d.root_link_quat_w)
        self.metrics['error_anchor_pos'] = (p-ref_p).norm(dim=-1)
        self.metrics['error_anchor_rot'] = angle(r, ref_r)
        self.metrics['error_joint_pos'] = (d.joint_pos-self.motion.joint_pos[phase]).norm(dim=-1)


@configclass
class SuperMimicMotionCommandCfg(CommandTermCfg):
    class_type: type = SuperMimicMotionCommand
    asset_name: str = 'robot'
    motion_file: str = MISSING
    motion_files: list | None = None
    motion_dir: str | None = None
    anchor_body_name: str = 'Trunk'
    body_names: list[str] = MISSING
    play: bool = False
    pose_range: dict = {}
    velocity_range: dict = {}
    joint_position_range: tuple = (0., 0.)


def full_state(env):
    d = env.scene['robot'].data
    root_quat = xyzw_to_wxyz(d.root_link_quat_w)
    angular_b = rotate(conjugate(root_quat), d.root_link_ang_vel_w)
    return torch.cat((d.root_link_pos_w-env.scene.env_origins, root_quat,
                      d.joint_pos, d.root_link_lin_vel_w, angular_b, d.joint_vel), -1)


def proprioception(env):
    d = env.scene['robot'].data
    n = env.scene['robot'].num_joints
    bias = env._sm_context[:, 1:1+n] if hasattr(env, '_sm_context') else 0.
    nominal = getattr(env, '_sm_nominal_q', d.default_joint_pos[0])
    return torch.cat((d.joint_pos+bias-nominal, d.joint_vel, d.root_ang_vel_b,
                      d.projected_gravity_b, env.action_manager.action), -1)


def reward_term(env, name):
    # Shared kernel already includes dt; Isaac RewardManager multiplies dt once.
    return env.supermimic_reward_terms()[name]/env.step_dt


def fall(env):
    command = env.command_manager.get_term('motion')
    return env.backend().terminated(full_state(env), command.time_steps)


def motion_end(env):
    return env.command_manager.get_term('motion')._clip_end


def randomize_context(env, env_ids):
    robot = env.scene['robot']
    ids = resolve_env_ids(env_ids, env.num_envs, env.device)
    if not hasattr(env, '_sm_context'):
        env._sm_context = torch.zeros(env.num_envs, robot.num_joints+4, device=env.device)
        env._sm_nominal_q = robot.data.default_joint_pos[0].clone()
        view = robot.root_physx_view
        env._sm_nominal_com = physics_tensor(view.get_coms(), (view.count, view.max_links, 7))
        env._sm_com_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # Terrazzo / polished concrete: μ ∈ [0.30, 0.80] (was [0.3, 1.2]).
        env._sm_friction_buckets = .30 + .50 * torch.rand(env.cfg.friction_buckets, device=env.device)
        counts = [robot._physics_sim_view.create_rigid_body_view(link).max_shapes for link in robot.root_physx_view.link_paths[0]]
        if sum(counts) != robot.root_physx_view.max_shapes:
            raise RuntimeError('Cannot map K1 foot collision shapes')
        shapes, offset = [], 0
        for body, count in zip(robot.body_names, counts):
            if body in ('left_foot_link', 'right_foot_link'):
                shapes.extend(range(offset, offset+count))
            offset += count
        if not shapes:
            raise RuntimeError('No K1 foot collision shapes')
        env._sm_foot_shapes = shapes
    n = robot.num_joints
    context = env._sm_context[ids].clone()
    choices = torch.randint(len(env._sm_friction_buckets), (len(ids),), device=env.device)
    context[:, 0] = env._sm_friction_buckets[choices]
    context[:, 1:1+n] = (torch.rand(len(ids), n, device=env.device)*2-1)*.01
    fresh = ~env._sm_com_initialized[ids]
    context[fresh, -3:] = (torch.rand(int(fresh.sum()), 3, device=env.device)*2-1)*context.new_tensor([.025, .05, .05])
    if env.cfg.evaluation:
        # Nominal for terrazzo site: mid-range dynamic μ (not the old 1.0).
        context.zero_(); context[:, 0] = 0.55
    env._sm_context[ids] = context
    view = robot.root_physx_view
    materials = physics_tensor(view.get_material_properties(), (view.count, view.max_shapes, 3))
    mid = ids.to(materials.device)
    shape_ids = torch.tensor(env._sm_foot_shapes, device=materials.device)
    # Context stores dynamic μ; static is slightly higher. Feet only (not global).
    mu = context[:, 0].to(materials.device)
    materials[mid[:, None], shape_ids[None], 0] = (mu * 1.15)[:, None]
    materials[mid[:, None], shape_ids[None], 1] = mu[:, None]
    materials[mid[:, None], shape_ids[None], 2] = 0.
    import warp as wp
    view.set_material_properties(warp_tensor(materials, wp.float32), warp_tensor(ids.to(dtype=torch.int32), wp.int32))
    new_ids = ids[fresh]
    if len(new_ids):
        coms = physics_tensor(robot.root_physx_view.get_coms(), (robot.root_physx_view.count, robot.root_physx_view.max_links, 7))
        root = robot.body_names.index('Trunk')
        cid = new_ids.to(coms.device)
        coms[cid, root, :3] = env._sm_nominal_com[cid, root, :3]+context[fresh, -3:].to(coms.device)
        view.set_coms(warp_tensor(coms, wp.float32), warp_tensor(new_ids.to(dtype=torch.int32), wp.int32))
        robot.data._body_com_pose_b.timestamp = -1.
        env._sm_com_initialized[new_ids] = True
