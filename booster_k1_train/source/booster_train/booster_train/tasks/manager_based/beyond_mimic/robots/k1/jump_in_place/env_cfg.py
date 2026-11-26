"""Booster K1 jump-in-place environment configurations."""

from pathlib import Path

from isaaclab.utils import configclass

from booster_train.assets.robots.booster import BOOSTER_K1_CFG as ROBOT_CFG, K1_ACTION_SCALE

from .tracking_env_cfg import JumpInPlaceTrackingEnvCfg


_TASK_DIR = Path(__file__).resolve().parent
JUMP_IN_PLACE_MOTION = _TASK_DIR / "motions" / "lafan1_jump_in_place.npz"


@configclass
class FlatEnvCfg(JumpInPlaceTrackingEnvCfg):
    """Flat-ground training configuration using the retargeted jump clip."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = K1_ACTION_SCALE
        self.commands.motion.motion_file = str(JUMP_IN_PLACE_MOTION)
        self.commands.motion.anchor_body_name = "Trunk"
        self.commands.motion.debug_vis = False
        self.scene.contact_forces.debug_vis = False
        self.commands.motion.body_names = [
            "Trunk",
            "Head_2",
            "Left_Hip_Roll",
            "Left_Shank",
            "left_foot_link",
            "Right_Hip_Roll",
            "Right_Shank",
            "right_foot_link",
            "Left_Arm_2",
            "Left_Arm_3",
            "left_hand_link",
            "Right_Arm_2",
            "Right_Arm_3",
            "right_hand_link",
        ]


@configclass
class FlatWoStateEstimationEnvCfg(FlatEnvCfg):
    """Training configuration without privileged base position/velocity."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class PlayFlatWoStateEstimationEnvCfg(FlatWoStateEstimationEnvCfg):
    """Single-scene visualization configuration."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.play = True
        self.commands.motion.debug_vis = True
        self.scene.contact_forces.debug_vis = True
        self.scene.num_envs = 1
        self.observations.policy.enable_corruption = False
