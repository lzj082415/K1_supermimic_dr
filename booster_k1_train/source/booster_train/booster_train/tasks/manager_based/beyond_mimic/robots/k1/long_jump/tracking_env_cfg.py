from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg

##
# Pre-defined configs
##
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import booster_train.tasks.manager_based.beyond_mimic.mdp as mdp

##
# Scene definition
##

VELOCITY_RANGE = {
    "x": (-0.7, 0.7),
    "y": (-0.7, 0.7),
    "z": (-0.4, 0.4),
    "roll": (-0.7, 0.7),
    "pitch": (-0.7, 0.7),
    "yaw": (-0.9, 0.9),
}


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    # robots
    robot: ArticulationCfg = MISSING
    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=True
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        # 归一化相位时钟（sin/cos）：帮助无记忆 MLP 策略对齐“现在该爆发起跳”的时刻。
        motion_phase = ObsTerm(func=mdp.motion_phase, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(
            func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.25, n_max=0.25)
        )
        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        motion_phase = ObsTerm(func=mdp.motion_phase, params={"command_name": "motion"})
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)

    @configclass
    class PredictStateCfg(ObsGroup):
        """Roll-predict state: root_pos(3)+quat_xyzw(4)+joint_pos(22)+joint_vel(22)=51."""

        state = ObsTerm(
            func=mdp.predict_roll_state,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class OutcomeFlagsCfg(ObsGroup):
        """Per-step contact flags for delayed outcome-head supervision (2-D)."""

        feet_airborne = ObsTerm(
            func=mdp.both_feet_airborne_flag,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=["left_foot_link", "right_foot_link"],
                ),
                "force_threshold": 1.0,
            },
        )
        trunk_contact = ObsTerm(
            func=mdp.trunk_contact_flag,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Trunk"]),
                "force_threshold": 10.0,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()
    predict_state: PredictStateCfg = PredictStateCfg()
    outcome_flags: OutcomeFlagsCfg = OutcomeFlagsCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 0.6),
            "dynamic_friction_range": (0.3, 0.6),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            # "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names="Trunk"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=5.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=2.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=4.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        # 提高权重并收紧 std：直接奖励复现参考动作的速度曲线（含起跳那一下的向上/向前爆发），
        # 这是用 mimic 跟踪逼出起跳最干净的方式。
        weight=3.0,
        params={"command_name": "motion", "std": 0.5},
    )
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-2.0)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-10.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_foot_link$)(?!right_foot_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )

    motion_foot_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.2, "body_names": ["left_foot_link", "right_foot_link"]},
    )

    motion_foot_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.2, "body_names": ["left_foot_link", "right_foot_link"]},
    )

    motion_hand_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.2, "body_names": ["left_hand_link", "right_hand_link"]},
    )

    motion_hand_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.2, "body_names": ["left_hand_link", "right_hand_link"]},
    )

    motion_trunk_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=3.0,
        params={"command_name": "motion", "std": 0.2, "body_names": ["Trunk"]},
    )

    motion_trunk_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.2, "body_names": ["Trunk"]},
    )

    motion_trunk_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14, "body_names": ["Trunk"]},
    )

    mirror_leg = RewTerm(
        func=mdp.mirror_leg_motion,
        weight=4.0,
        params={
            "asset_name": "robot",
            "std": 0.5,
            "left_joint_names": [
                "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw",
                "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
            ],
            "right_joint_names": [
                "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw",
                "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
            ],
            "right_signs": [1.0, -1.0, -1.0, 1.0, 1.0, -1.0],
        },
    )

    feet_air_time = RewTerm(
        func=mdp.both_feet_air_time,
        weight=4.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "force_threshold": 1.0,
            # 滞空奖励在 target_air_time 处饱和，避免"永不落地"刷分。
            # 实测参考动作腾空时长 ≈ 0.42s。
            "target_air_time": 0.42,
        },
    )

    long_jump_distance = RewTerm(
        func=mdp.long_jump_distance_reward,
        weight=4.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "force_threshold": 1.0,
            # 水平速度上限，避免奖励无界导致向前扑摔。实测飞行段峰值 ≈ 3 m/s。
            "max_speed": 2.5,
        },
    )

    takeoff_velocity = RewTerm(
        func=mdp.takeoff_velocity_reward,
        # 这是“触地状态下”唯一能提供起跳梯度的奖励（不被 airborne 门控），
        weight=5.0,
        # 上限放宽到 2.0，给探索更高起跳速度留出空间（原 1.3 过低，限制了蹬地强度）。
        params={"command_name": "motion", "max_speed": 2.0},
    )

    feet_landing_stability = RewTerm(
        func=mdp.feet_landing_stability,
        weight=3.0,
        params={
            "asset_name": "robot",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "body_name": "Trunk",
            "force_threshold": 1.0,
            "std": 1.0,
            # 只在“腾空->触地”后的这段时间窗内给奖，避免在起跳助跑/站立阶段
            # 奖励“躯干水平速度小”，否则会变成奖励原地不动。
            "landing_window": 0.3,
        },
    )

    upright_posture = RewTerm(
        func=mdp.upright_posture,
        weight=1.0,
        params={"asset_name": "robot", "body_name": "Trunk", "std": 0.6},
    )

    alive = RewTerm(func=mdp.is_alive, weight=2.0)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.30},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
    )
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.45,
            "body_names": [
                "left_hand_link",
                "right_hand_link",
                "left_foot_link",
                "right_foot_link",
            ],
        },
    )

    # Stateful diagnostics only: JumpOutcomeTracker always returns false and
    # therefore does not alter termination, reward, or observation behavior.
    jump_outcome_metrics = DoneTerm(
        func=mdp.JumpOutcomeTracker,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_foot_link", "right_foot_link"]
            ),
            "trunk_sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Trunk"]),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["Trunk"]
            ),
            "command_name": "motion",
            "feet_force_threshold": 1.0,
            "trunk_force_threshold": 10.0,
            "invalid_contact_force_threshold": float("inf"),
            # Explicit environment-step debounce on top of the contact sensor history.
            "takeoff_debounce_steps": 3,
            "landing_debounce_steps": 3,
            "stability_window_steps": 10,
            # Stable landing limits (m/s, m/s, radians).
            "max_landing_vertical_speed": 1.0,
            "max_landing_horizontal_speed": 1.0,
            "max_landing_orientation_error": 0.35,
            # Matches the predictor's past-state window.
            "min_stable_root_height": 0.0,
            "history_length": 16,
            # time_out is intentionally excluded: it is not a physical fall.
            "fall_termination_terms": ("anchor_ori",),
        },
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    pass


##
# Environment configuration
##


@configclass
class TrackingEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 10.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # viewer settings
        self.viewer.origin_type = "world"   # for rotation the view by mouse and keyboard
        self.viewer.eye = (3.0, -4.0, 2.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)
