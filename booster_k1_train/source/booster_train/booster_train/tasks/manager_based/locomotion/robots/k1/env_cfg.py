"""K1 行走（Locomotion）环境配置。

参考：
- IsaacLab manager_based/locomotion/velocity 的奖励 / 观测 / 指令设计
- booster_train beyond_mimic 的 scene / events / domain randomization 模式

核心思想：
- 用 UniformVelocityCommand（线速度 x/y + 偏航角速度 z）驱动行走，不依赖参考动作
- 观测仅包含本体传感量（速度、重力方向、关节状态、指令、上一动作）—— sim2real 友好
- 奖励以速度跟踪为主，步态（单脚支撑时长）为辅，搭配平滑性 / 能效正则项
- 终止条件：躯干触地 + 超时

配置层级：
  LocomotionWalkEnvCfg           ← 通用行走基类（scene、观测、奖励、终止、事件、指令）
    K1WalkEnvCfg                 ← K1 机器人专用参数
      K1FlatWalkEnvCfg           ← 平地行走（plane 地形）
"""

from __future__ import annotations

import math
import os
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
from isaaclab.terrains.height_field import HfRandomUniformTerrainCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import booster_train.tasks.manager_based.locomotion.mdp as mdp
from booster_assets import BOOSTER_ASSETS_DIR
from booster_train.assets.robots.booster import BOOSTER_K1_CFG as ROBOT_CFG, K1_ACTION_SCALE

# 扩散运动先验 checkpoint 绝对路径
DIFFUSION_CHECKPOINT_PATH = "/home/zxq/lzj_projects/logs/diffusion/diffusion_20260704_174837/model_final.pt"

# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """场景：平地 + 机器人 + 灯光 + 接触力传感器。"""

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
    robot: ArticulationCfg = MISSING
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        force_threshold=10.0,
        debug_vis=True,
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@configclass
class CommandsCfg:
    """速度指令：直接速度控制模式，对应手柄摇杆映射。

    左摇杆 → lin_vel_x（前后）、lin_vel_y（左右）
    右摇杆横轴 → ang_vel_z（转向）
    heading_command=False 确保命令就是原始速度值，无 P 控制器转换。
    """

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 10.0),  # 每 10 s 重新采样
        rel_standing_envs=0.02,               # 2% 环境保持静止
        heading_command=False,                # 直接速度模式（非 heading 跟踪）
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-1.0, 1.0),
        ),
    )


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


@configclass
class ActionsCfg:
    """关节位置控制（PD）—— 控制全部 22 自由度。"""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], use_default_offset=True
    )


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


@configclass
class ObservationsCfg:
    """策略 / 评论家观测组。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略观测（均含噪声，sim2real 鲁棒）。"""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """评论家观测（无噪声，可访问特权信息）。"""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# ---------------------------------------------------------------------------
# Events (domain randomization)  域随机化事件
# ---------------------------------------------------------------------------


@configclass
class EventCfg:
    """域随机化事件的配置。"""

    # ---- startup（每个 episode 开始时固定） ----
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

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="Trunk"),
            "mass_distribution_params": (-2.0, 2.0),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="Trunk"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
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

    # ---- reset（每个 episode 重置时）— 直接写入默认站立状态 ----
    reset_to_default = EventTerm(
        func=mdp.reset_to_default_standing,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # ---- interval（训练中周期性） —— 随机推拉，提高抗扰稳定性 ----
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),      # 更频繁的推拉
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-1.0, 1.0),          # 前后线速度扰动
                "y": (-1.0, 1.0),          # 左右线速度扰动
                "yaw": (-2.0, 2.0),        # 绕 z 轴角速度扰动（模拟旋转推拉）
            },
        },
    )


# ---------------------------------------------------------------------------
# Rewards  奖励
# ---------------------------------------------------------------------------


@configclass
class RewardsCfg:
    """奖励项汇总：速度跟踪为主，步态 / 平滑 / 能效为辅。"""

    # -- 核心任务奖励 --
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # -- 步态奖励（双足交替） --
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot_link", "right_foot_link"]),
            "threshold": 0.4,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot_link", "right_foot_link"]),
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot_link", "right_foot_link"]),
        },
    )

    # -- 姿态 / 平滑 / 能效正则 --
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)

    # -- 关节限位 / 异常接触 --
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "threshold": 1.0,
        },
    )

    # -- 手臂/肩/头 关节保持默认姿态 --
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_Shoulder_Pitch", ".*_Shoulder_Roll",
                    ".*_Elbow_Pitch", ".*_Elbow_Yaw",
                    ".*Head.*",                      # 头部关节，防止左右晃动
                ],
            ),
        },
    )

    # -- 静止时不抖动 --
    stand_still = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.06,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # -- 扩散运动先验奖励（鼓励关节轨迹符合运动捕获分布） --
    # 需先在 Config 中设置正确的 checkpoint_path
    diffusion_motion_prior = RewTerm(
        func=mdp.diffusion_motion_prior_reward,
        weight=0.3,
        params={
            "asset_name": "robot",
            "checkpoint_path": "",      # 子类 __post_init__ 中填充
            "num_frames": 16,
            "num_timesteps": 50,
            "std": 1.0,
        },
    )

    # -- 存活奖励（鼓励维持平衡、不摔倒） --
    alive_bonus = RewTerm(
        func=mdp.alive_bonus,
        weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["Trunk"])},
    )


# ---------------------------------------------------------------------------
# Terminations  终止条件
# ---------------------------------------------------------------------------


@configclass
class TerminationsCfg:
    """终止条件：超时 / 躯干触地 / 躯干倾斜过大。"""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Trunk"]),
            "threshold": 10.0,
        },
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Trunk"]),
            "limit_angle": 60.0,
        },
    )


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------


@configclass
class CurriculumCfg:
    """课程学习（暂无）。"""
    pass


# ---------------------------------------------------------------------------
# 环境基类  Environment base config
# ---------------------------------------------------------------------------


@configclass
class LocomotionWalkEnvCfg(ManagerBasedRLEnvCfg):
    """通用行走环境基类。

    子类需覆盖 `self.scene.robot` 以指定机器人。
    """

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
        """仿真 / 渲染参数。"""
        self.decimation = 4          # sim dt = 0.005 → 控制 dt = 0.02
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # viewer
        self.viewer.origin_type = "world"
        self.viewer.eye = (3.0, -4.0, 2.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# K1 具体配置  K1-specific configs
# ---------------------------------------------------------------------------


@configclass
class K1WalkEnvCfg(LocomotionWalkEnvCfg):
    """K1 机器人行走配置（通用，地形由子类决定）。"""

    def __post_init__(self):
        super().__post_init__()

        # 机器人
        self.scene.robot = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = K1_ACTION_SCALE

        # 速度指令 —— K1 行走范围
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.3, 0.3)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # 奖励微调
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0

        # 终止 —— 躯干触地
        self.terminations.base_contact.params["sensor_cfg"].body_names = ["Trunk"]

        # 扩散运动先验 checkpoint 路径
        self.rewards.diffusion_motion_prior.params["checkpoint_path"] = DIFFUSION_CHECKPOINT_PATH


@configclass
class K1FlatWalkEnvCfg(K1WalkEnvCfg):
    """K1 起伏地形行走配置。

    使用随机 heightfield 生成有一定高低起伏的地面（非完全平地）。
    适合训练机器人在不平整地面的适应能力。
    """

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(8.0, 8.0),
            num_rows=1,
            num_cols=1,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            border_width=0.5,
            sub_terrains={
                "random_rough": HfRandomUniformTerrainCfg(
                    proportion=1.0,
                    noise_range=(0.02, 0.06),       # ~ 2-6 cm 起伏
                    noise_step=0.02,
                ),
            },
        )

        # 无地形课程
        self.curriculum = None

        # 起伏地形命令更宽松
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)

        # 步态奖励更高（起伏地形需更稳定步态）
        self.rewards.feet_air_time.weight = 0.75
        self.rewards.track_ang_vel_z_exp.weight = 1.5


@configclass
class K1FlatWalkPlayEnvCfg(K1FlatWalkEnvCfg):
    """K1 平地行走播放配置（推理 / 演示用）。

    - 单环境，长 episode
    - 固定速度指令（持续前进）
    - 关闭观测噪声和随机推搡
    """

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0

        # 部署用平地（覆盖父类的起伏地形）
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)

        self.observations.policy.enable_corruption = False
        self.events.push_robot = None