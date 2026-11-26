"""K1 立定跳远（Standing Long Jump）环境配置。

核心思想：
- 无速度指令：立定跳远不需要 lin_vel / ang_vel 跟踪，命令全置零
- 观测：本体传感量（速度、重力方向、关节状态、上一动作）—— sim2real 友好
- 奖励：跳跃距离为主，腾空高度 / 前向速度 / 落地稳定为辅
- 重力课程：起始 0.3g，逐步增至 1.0g
- 终止条件：躯干触地 / 倾斜 > 60° / 超时

配置层级：
  LocomotionWalkEnvCfg           ← 基类（scene、观测、奖励、终止、事件、课程）
    K1WalkEnvCfg                 ← K1 机器人专用参数
      K1FlatWalkEnvCfg           ← 起伏地形训练
        K1FlatWalkPlayEnvCfg     ← 平地推理
"""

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
from isaaclab.terrains.height_field import HfRandomUniformTerrainCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import booster_train.tasks.manager_based.long_jump.mdp as mdp
from booster_assets import BOOSTER_ASSETS_DIR
from booster_train.assets.robots.booster import BOOSTER_K1_CFG as ROBOT_CFG, K1_ACTION_SCALE

# 扩散运动先验：用 retargeted long-jump CSV 训练后再启用
#   python scripts/rsl_rl/train_diffusion.py \
#       --config source/booster_train/config/diffusion_k1_long_jump.yaml
# DIFFUSION_CHECKPOINT_PATH = "/home/zxq/lzj_projects/logs/diffusion_long_jump/.../model_final.pt"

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
    """速度指令：立定跳远不需要速度跟踪，命令全置零。

    子类中将所有 ranges 设为 (0.0, 0.0)，generated_commands 观测恒为 [0,0,0]。
    """

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(1000.0, 1000.0),  # 不会触发重采样
        rel_standing_envs=0.02,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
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

    @configclass
    class FuturePhiCfg(ObsGroup):
        """粗未来特征 φ（无噪声）：供 FuturePredict 延迟监督与打分。

        约 9 维：相对高度、vx/vz、yaw 角速度、投影重力、双脚接触。
        """

        phi = ObsTerm(
            func=mdp.coarse_future_phi,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=["left_foot_link", "right_foot_link"]
                ),
                "force_threshold": 1.0,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    future_phi: FuturePhiCfg = FuturePhiCfg()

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

    # # ---- interval（每步）— 重力课程：施加补偿力模拟低重力 ----
    # gravity_compensation = EventTerm(
    #     func=mdp.apply_gravity_compensation,
    #     mode="interval",
    #     interval_range_s=(0.02, 0.02),   # 每控制步执行（0.02s = 4×0.005s）
    #     params={"asset_cfg": SceneEntityCfg("robot")},
    # )


# ---------------------------------------------------------------------------
# Rewards  奖励
# ---------------------------------------------------------------------------


@configclass
class RewardsCfg:
    """立定跳远奖励项：跳跃距离为主，腾空 / 稳定 / 姿态为辅。"""

    # -- 核心跳跃奖励 --
    long_jump_forward_vel = RewTerm(
        func=mdp.long_jump_forward_vel,
        weight=1.5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    long_jump_height = RewTerm(
        func=mdp.long_jump_height,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "target_height": 0.3, "std": 0.3},
    )
    long_jump_distance = RewTerm(
        func=mdp.long_jump_distance,
        weight=2.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    long_jump_landing_stability = RewTerm(
        func=mdp.long_jump_landing_stability,
        weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # -- 姿态 / 平滑 / 能效正则 --
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.3)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-5.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)

    # -- 关节限位 --
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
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
                    ".*Head.*",
                ],
            ),
        },
    )

    # -- 存活奖励（维持平衡） --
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
    pass
    # """重力课程：从低重力逐步增加到真实重力。

    # 训练过程中逐步增大 gravity_factor 即可。
    # 起始 0.3（30% 重力），逐步增至 1.0（100% 真实重力）。
    # """
    # gravity_factor: float = 0.3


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

        # 速度指令 —— 立定跳远不需要速度指令，全部置零
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

        # 奖励微调
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.flat_orientation_l2.weight = -0.3
        self.rewards.long_jump_height.params["target_height"] = 0.3

        # 终止 —— 躯干触地
        self.terminations.base_contact.params["sensor_cfg"].body_names = ["Trunk"]

        # 扩散运动先验 checkpoint 路径（暂注释）
        # self.rewards.diffusion_motion_prior.params["checkpoint_path"] = DIFFUSION_CHECKPOINT_PATH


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

        # 立定跳远不需要速度指令
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

        # 起伏地形跳跃奖励微调
        self.rewards.long_jump_distance.weight = 2.5
        self.rewards.long_jump_forward_vel.weight = 2.0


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

        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

        self.observations.policy.enable_corruption = False
        self.events.gravity_compensation = None