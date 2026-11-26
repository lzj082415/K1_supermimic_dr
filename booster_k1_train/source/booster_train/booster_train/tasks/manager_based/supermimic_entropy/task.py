"""K1 physical state, analytic observations/goals/reward and termination features."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .math_utils import conjugate, gravity, heading, multiply, rotate, rotation6, yaw, wrap_pi
from .state_spec import StateSpec
from .rewards import TrackingRewardCfg, tracking_reward_terms


def _name_list(array):
    values = array.tolist()
    return [value.decode() if isinstance(value, (bytes, bytearray)) else str(value) for value in values]


def _clip_arrays(data, joint_names):
    """Root pose and joint positions. Velocities are kept only when the file already has them."""
    fps = float(np.asarray(data['fps']).reshape(-1)[0])
    if not np.isclose(fps, 50.):
        raise ValueError('Reference must be 50 Hz')
    joints = _name_list(data['joint_names'])
    joint_index = [joints.index(name) for name in joint_names]
    q = np.asarray(data['joint_pos'][:, joint_index], dtype=np.float32)
    if 'root_pos' in data.files and 'root_quat_wxyz' in data.files:
        p = np.asarray(data['root_pos'], dtype=np.float32)[:, None, :]
        r = np.asarray(data['root_quat_wxyz'], dtype=np.float32)[:, None, :]
        v = np.zeros((len(q), 1, 3), np.float32)
        w = np.zeros((len(q), 1, 3), np.float32)
    else:
        bodies = _name_list(data['body_names'])
        trunk = bodies.index('Trunk')
        p = np.asarray(data['body_pos_w'][:, trunk], dtype=np.float32)[:, None, :]
        r = np.asarray(data['body_quat_w'][:, trunk], dtype=np.float32)[:, None, :]
        v = np.asarray(data['body_lin_vel_w'][:, trunk], dtype=np.float32)[:, None, :]
        w = np.asarray(data['body_ang_vel_w'][:, trunk], dtype=np.float32)[:, None, :]
    dq = (np.asarray(data['joint_vel'][:, joint_index], dtype=np.float32)
          if 'joint_vel' in data.files else np.zeros_like(q))
    return q, dq, p, r, v, w


def resolve_motion_paths(path_or_paths):
    """Single npz, list of npz, or a directory of top-level *.npz clips."""
    if path_or_paths is None:
        raise ValueError('Need at least one motion file')
    if isinstance(path_or_paths, (str, Path)):
        path = Path(path_or_paths)
        if path.is_dir():
            files = sorted(p for p in path.rglob('*.npz') if p.is_file())
            if not files:
                raise ValueError(f'No npz clips in {path}')
            return [str(p) for p in files]
        return [str(path)]
    files = [str(Path(p)) for p in path_or_paths]
    if not files:
        raise ValueError('Need at least one motion file')
    return files


class Reference(nn.Module):
    """Concatenated multi-clip library. Global frame indices, clip-local ends and 1 s bins."""

    def __init__(self, path, joint_names, body_names, device='cpu', bin_frames=50):
        super().__init__()
        files = resolve_motion_paths(path)
        chunks = {key: [] for key in ('q', 'dq', 'p', 'r', 'v', 'w')}
        starts, lengths, names = [], [], []
        start = 0
        for file in files:
            with np.load(file, allow_pickle=False) as data:
                try:
                    values = dict(zip(('q', 'dq', 'p', 'r', 'v', 'w'), _clip_arrays(data, joint_names)))
                except ValueError as exc:
                    raise ValueError(f'{exc}: {file}') from exc
                n = int(values['q'].shape[0])
                if n < 3:
                    raise ValueError(f'Clip too short: {file}')
                for key, value in values.items():
                    chunks[key].append(value)
                names.append(Path(file).stem)
                starts.append(start)
                lengths.append(n)
                start += n
        for name, value in chunks.items():
            self.register_buffer(name, torch.tensor(np.concatenate(value, 0), dtype=torch.float32, device=device))
        self.clip_names = names
        self.root, self.length = 0, start
        clip_start = torch.tensor(starts, dtype=torch.long, device=device)
        clip_len = torch.tensor(lengths, dtype=torch.long, device=device)
        self.register_buffer('clip_start', clip_start)
        self.register_buffer('clip_len', clip_len)
        self.register_buffer('clip_last', clip_start+clip_len-1)
        self.register_buffer('frame_clip', torch.repeat_interleave(torch.arange(len(names), device=device), clip_len))
        bins_per_clip = (clip_len+bin_frames-1)//bin_frames
        clip_bin_offset = torch.cumsum(bins_per_clip, 0)-bins_per_clip
        self.register_buffer('clip_bin_offset', clip_bin_offset)
        bin_clip = torch.repeat_interleave(torch.arange(len(names), device=device), bins_per_clip)
        local_bin = torch.arange(int(bins_per_clip.sum()), device=device)-clip_bin_offset[bin_clip]
        self.register_buffer('bin_clip', bin_clip)
        self.register_buffer('bin_start', clip_start[bin_clip]+local_bin*bin_frames)
        self.register_buffer('bin_end', torch.minimum(self.bin_start+bin_frames, clip_start[bin_clip]+clip_len[bin_clip]))
        self.bin_frames = bin_frames
        self.num_clips = len(names)
        self.num_bins = int(self.bin_start.numel())

    def last_frame_of(self, frame):
        return self.clip_last[self.frame_clip[frame.long().clamp(0, self.length-1)]]

    def bin_of_frame(self, frame):
        frame = frame.long().clamp(0, self.length-1)
        clip = self.frame_clip[frame]
        return self.clip_bin_offset[clip]+(frame-self.clip_start[clip])//self.bin_frames

    @property
    def time_step_total(self):
        return self.length

    @property
    def joint_pos(self):
        return self.q

    @property
    def joint_vel(self):
        return self.dq

    @property
    def body_pos_w(self):
        return self.p

    @property
    def body_quat_w(self):
        return self.r

    @property
    def body_lin_vel_w(self):
        return self.v

    @property
    def body_ang_vel_w(self):
        return self.w

    def at(self, phase):
        ids = phase.long().clamp(0, self.length-1)
        return {key: getattr(self, key)[ids] for key in ('q', 'dq', 'p', 'r', 'v', 'w')}


class TrackingTask(nn.Module):
    def __init__(self, reference, kinematics, default_q, joint_limits, cfg):
        super().__init__()
        self.reference, self.kinematics = reference, kinematics
        self.register_buffer('default_q', default_q.clone())
        self.register_buffer('joint_limits', joint_limits.clone())
        self.n = len(default_q)
        self.state_dim, self.observation_dim, self.context_dim = 13+2*self.n, 3*self.n+6, self.n+4
        self.register_buffer('sensor_noise', torch.cat((torch.full((self.n,), .01), torch.full((self.n,), .5),
                                                       torch.full((3,), .2), torch.full((3,), .05), torch.zeros(self.n))))
        self.configure(cfg)

    def configure(self, cfg):
        self.cfg = cfg
        self.spec = StateSpec(self.n, cfg).to(self.default_q.device)
        self.reward_cfg = TrackingRewardCfg(**cfg.reward.__dict__)
        self.reward_cfg.dt = cfg.dt
        # Per future frame: joint position, heading-relative root position, height, rotation6.
        self.goal_dim = cfg.future_frames*(self.n+10)+(9 if cfg.anchor_obs else 0)
        sizes = (self.n, 3, 1, 6)
        per_frame_scale = torch.cat([torch.full((size,), 1/scale, device=self.default_q.device)
                                     for size, scale in zip(sizes, cfg.goal_scales)])
        goal_scale = per_frame_scale.repeat(cfg.future_frames)
        if cfg.anchor_obs:
            goal_scale = torch.cat((goal_scale, goal_scale.new_ones(9)))
        if 'goal_scale' in self._buffers:
            self.goal_scale = goal_scale
        else:
            self.register_buffer('goal_scale', goal_scale)

    def observation(self, state, prev_action, context, noise=False):
        _, q, joints, _, omega_b, dq = self.spec.split(state)
        obs = torch.cat((joints+context[..., 1:1+self.n]-self.default_q, dq, omega_b, gravity(q), prev_action), -1)
        return obs+(torch.rand_like(obs)*2-1)*self.sensor_noise if noise else obs

    def goal(self, state, phase, noise=False):
        last = self.reference.last_frame_of(phase)
        ids = torch.minimum(phase[..., None]+torch.arange(self.cfg.future_frames, device=phase.device), last[..., None])
        root = self.reference.root
        joints = self.reference.q[ids]-self.default_q
        position = self.reference.p[ids][..., root, :]
        orientation = self.reference.r[ids][..., root, :]
        origin = self.reference.p[phase][..., root, :]
        heading_q = heading(self.reference.r[phase][..., root, :])
        inverse = conjugate(heading_q)
        relative_position = rotate(inverse.unsqueeze(-2), position-origin.unsqueeze(-2))
        relative_orientation = rotation6(multiply(inverse.unsqueeze(-2), orientation))
        goal = torch.cat((joints, relative_position, position[..., 2:3], relative_orientation), -1).flatten(-2)
        if self.cfg.anchor_obs:
            ref = self.reference.at(phase)
            root = self.reference.root
            inverse = conjugate(state[..., 3:7])
            relative = torch.cat((rotate(inverse, ref['p'][..., root, :]-state[..., :3]),
                                  rotation6(multiply(inverse, ref['r'][..., root, :]))), -1)
            if noise:
                width = relative.new_tensor([.25]*3+[.05]*6)
                relative = relative+(torch.rand_like(relative)*2-1)*width
            goal = torch.cat((goal, relative), -1)
        return goal

    def reward_terms(self, state, action, previous_action, phase, bodies=None):
        ref = self.reference.at(phase)
        root = self.reference.root
        return tracking_reward_terms(robot_root_pos=state[..., :3], robot_root_quat=state[..., 3:7],
                    robot_joint_pos=state[..., 7:7+self.n], ref_root_pos=ref['p'][..., root, :],
                    ref_root_quat=ref['r'][..., root, :], ref_joint_pos=ref['q'],
                    action=action, prev_action=previous_action, soft_limits=self.joint_limits,
                    cfg=self.reward_cfg)

    def reward(self, state, action, previous_action, phase, bodies=None):
        return self.reward_terms(state, action, previous_action, phase, bodies)['total']

    def termination_features(self, state, phase):
        ref = self.reference.at(phase)
        root = self.reference.root
        return torch.stack((ref['p'][..., root, 2]-state[..., 2],
                            gravity(ref['r'][..., root, :])[..., 2]-gravity(state[..., 3:7])[..., 2]), -1)

    def terminated(self, state, phase):
        features = self.termination_features(state, phase)
        return (features[..., 0].abs() > .25) | (features[..., 1].abs() > .8)

    def root_error(self, state, phase):
        ref = self.reference.at(phase)
        root = self.reference.root
        q = ref['r'][..., root, :]
        position = rotate(conjugate(heading(q)), state[..., :3]-ref['p'][..., root, :])
        angle = wrap_pi(yaw(state[..., 3:7])-yaw(q))
        return torch.cat((position, angle[..., None]), -1)

    def state_error(self, predicted, target):
        return self.spec.squared_error(predicted, target)
