"""Display-only reference skeleton. No PhysX articulation, no collision."""
import torch
import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.math import quat_from_angle_axis


_BONES = (
    ('Trunk', 'Head_2'),
    ('Trunk', 'Left_Hip_Roll'), ('Left_Hip_Roll', 'Left_Shank'), ('Left_Shank', 'left_foot_link'),
    ('Trunk', 'Right_Hip_Roll'), ('Right_Hip_Roll', 'Right_Shank'), ('Right_Shank', 'right_foot_link'),
    ('Trunk', 'Left_Arm_2'), ('Left_Arm_2', 'Left_Arm_3'), ('Left_Arm_3', 'left_hand_link'),
    ('Trunk', 'Right_Arm_2'), ('Right_Arm_2', 'Right_Arm_3'), ('Right_Arm_3', 'right_hand_link'),
)


def attach_reference_ghost(env_cfg):
    """Do not spawn a second robot. Markers are created on first write."""
    env_cfg.scene.ghost = None
    return env_cfg


def _quat_z_to(direction):
    z = torch.nn.functional.normalize(direction, dim=-1, eps=1e-6)
    up = direction.new_tensor((0.0, 0.0, 1.0)).expand_as(z)
    axis = torch.linalg.cross(up, z)
    axis_norm = axis.norm(dim=-1, keepdim=True)
    fallback = direction.new_tensor((1.0, 0.0, 0.0)).expand_as(axis)
    axis = torch.where(axis_norm > 1e-6, axis / axis_norm.clamp_min(1e-6), fallback)
    angle = torch.acos((up * z).sum(-1).clamp(-1.0, 1.0))
    return quat_from_angle_axis(angle, axis)


def _ensure_markers(env):
    markers = getattr(env, '_sm_ref_markers', None)
    if markers is not None:
        return markers
    color = (0.20, 0.55, 1.0)
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=color, emissive_color=(0.03, 0.10, 0.22), opacity=0.45)
    no_collision = sim_utils.CollisionPropertiesCfg(collision_enabled=False)
    markers = VisualizationMarkers(VisualizationMarkersCfg(
        prim_path='/Visuals/ReferenceGhost',
        markers={
            'joint': sim_utils.SphereCfg(radius=0.035, visual_material=material, collision_props=no_collision),
            'bone': sim_utils.CylinderCfg(radius=0.012, height=1.0, visual_material=material, collision_props=no_collision),
        },
    ))
    env._sm_ref_markers = markers
    return markers


def write_reference_ghost(env):
    command = env.command_manager.get_term('motion')
    frame = command.time_steps.clamp(0, command.motion.length - 1)
    points = command.motion.body_pos_w[frame] + env.scene.env_origins[:, None]
    if points.shape[1] == 1:
        translations = points[0]
        orientations = translations.new_zeros((translations.shape[0], 4))
        orientations[:, 0] = 1.0
        scales = translations.new_ones((translations.shape[0], 3))
        indices = translations.new_zeros((translations.shape[0],), dtype=torch.long)
        _ensure_markers(env).visualize(translations, orientations, scales, indices)
        return
    names = list(command.cfg.body_names)
    index = {name: i for i, name in enumerate(names)}
    bones = [(index[a], index[b]) for a, b in _BONES if a in index and b in index]
    # Play uses one env; take env 0.
    joints = points[0]
    starts = joints[[a for a, _ in bones]]
    ends = joints[[b for _, b in bones]]
    delta = ends - starts
    length = delta.norm(dim=-1).clamp_min(1e-4)
    mid = (starts + ends) * 0.5
    translations = torch.cat((joints, mid), 0)
    identity = translations.new_zeros((len(joints), 4))
    identity[:, 0] = 1.0
    orientations = torch.cat((identity, _quat_z_to(delta)), 0)
    scales = translations.new_ones((len(translations), 3))
    scales[len(joints):, 2] = length
    indices = translations.new_zeros((len(translations),), dtype=torch.long)
    indices[len(joints):] = 1
    _ensure_markers(env).visualize(translations, orientations, scales, indices)
