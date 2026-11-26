"""Paper Appendix A environment, K1/Isaac Lab adaptation on flat ground."""
from copy import deepcopy
from isaaclab.utils import configclass
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm, ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
import isaaclab.sim as sim_utils
from isaaclab_physx.physics import PhysxCfg
from booster_assets import BOOSTER_ASSETS_DIR
from booster_train.assets.robots.booster import BOOSTER_K1_CFG, K1_ACTION_SCALE
from dataclasses import MISSING
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from .... import sim_mdp as mdp
from ....actions import NoisyJointPositionActionCfg
from isaaclab.envs.mdp import time_out


TRACKED_BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link',
                  'Right_Hip_Roll', 'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3',
                  'left_hand_link', 'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']


@configclass
class SuperMimicSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path='/World/ground', terrain_type='plane', collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(friction_combine_mode='multiply',
            restitution_combine_mode='multiply', static_friction=1., dynamic_friction=1.),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.3, .3, .3)))
    robot: ArticulationCfg = MISSING
    ghost: ArticulationCfg | None = None
    light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DistantLightCfg(color=(.75,.75,.75), intensity=3000.))
    sky_light = AssetBaseCfg(prim_path='/World/skyLight', spawn=sim_utils.DomeLightCfg(color=(.13,.13,.13), intensity=1000.))
    contact_forces = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/.*', history_length=3,
        track_air_time=True, force_threshold=10., debug_vis=False)


@configclass
class CommandsCfg:
    motion = mdp.SuperMimicMotionCommandCfg(
        asset_name='robot', motion_file=f'{BOOSTER_ASSETS_DIR}/motions/K1/k1_fight_001.npz',
        anchor_body_name='Trunk', body_names=TRACKED_BODIES,
        resampling_time_range=(1e9, 1e9), debug_vis=False,
        pose_range={'x': (-.05, .05), 'y': (-.05, .05), 'z': (-.01, .01),
                    'roll': (-.1, .1), 'pitch': (-.1, .1), 'yaw': (-.2, .2)},
        velocity_range={'x': (-.5, .5), 'y': (-.5, .5), 'z': (-.2, .2),
                        'roll': (-.52, .52), 'pitch': (-.52, .52), 'yaw': (-.78, .78)},
        joint_position_range=(-.1, .1),
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        proprioception = ObsTerm(func=mdp.proprioception)
        def __post_init__(self):
            # Known sensor noise is added once by runner/imagination (Table A.1).
            self.enable_corruption = False
            self.concatenate_terms = True
    policy: PolicyCfg = PolicyCfg()


@configclass
class ActionsCfg:
    joint_pos = NoisyJointPositionActionCfg(asset_name='robot', joint_names=['.*'], use_default_offset=True, noise_std=.1)


@configclass
class RewardsCfg:
    motion_global_root_pos = RewTerm(func=mdp.reward_term, weight=1., params={'name': 'motion_global_root_pos'})
    motion_global_root_ori = RewTerm(func=mdp.reward_term, weight=1., params={'name': 'motion_global_root_ori'})
    motion_body_pos = RewTerm(func=mdp.reward_term, weight=1., params={'name': 'motion_body_pos'})
    motion_body_ori = RewTerm(func=mdp.reward_term, weight=1., params={'name': 'motion_body_ori'})
    motion_body_lin_vel = RewTerm(func=mdp.reward_term, weight=1., params={'name': 'motion_body_lin_vel'})
    motion_body_ang_vel = RewTerm(func=mdp.reward_term, weight=1., params={'name': 'motion_body_ang_vel'})
    action_rate_l2 = RewTerm(func=mdp.reward_term, weight=1., params={'name': 'action_rate_l2'})
    joint_limit = RewTerm(func=mdp.reward_term, weight=1., params={'name': 'joint_limit'})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=time_out, time_out=True)
    fall = DoneTerm(func=mdp.fall)
    motion_end = DoneTerm(func=mdp.motion_end, time_out=True)


@configclass
class EventsCfg:
    context = EventTerm(func=mdp.randomize_context, mode='reset')


@configclass
class SuperMimicFightEnvCfg(ManagerBasedRLEnvCfg):
    scene: SuperMimicSceneCfg = SuperMimicSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    supermimic_urdf: str = f'{BOOSTER_ASSETS_DIR}/robots/K1/K1_22dof.urdf'
    evaluation: bool = False
    friction_buckets: int = 256  # PhysX's finite unique-material table; reuse across resets.

    def __post_init__(self):
        self.scene.robot = deepcopy(BOOSTER_K1_CFG).replace(prim_path='{ENV_REGEX_NS}/Robot')
        # Hidden random actuator delays violate the deterministic state/context
        # model. No delays are specified in the paper, so disable K1's old delay.
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, 'min_delay'):
                actuator.min_delay = actuator.max_delay = 0
        self.actions.joint_pos.scale = K1_ACTION_SCALE
        self.scene.terrain.terrain_type = 'plane'
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(.3, .3, .3))
        self.scene.contact_forces.debug_vis = False
        self.decimation = 4
        self.sim.dt = .005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10*2**15)
        # Booster's delayed PD actuators are not Newton-native actuator configs.
        self.sim.use_newton_actuators = False
        self.episode_length_s = 10.
        self.viewer.eye = (3., -4., 2.)
        self.viewer.lookat = (0., 0., .8)
