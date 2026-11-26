"""Self-contained Booster K1 jump-in-place reference-tracking configuration.

This module deliberately does not inherit configuration from long_jump or any
other task. Its reward set contains only reference-motion tracking,
joint-limit/contact regularization, action smoothness, and survival.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import isaaclab.sim as sim_utils
import torch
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
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import booster_train.tasks.manager_based.beyond_mimic.mdp as mdp


INITIAL_VELOCITY_RANGE = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (-0.02, 0.02),
    "roll": (-0.05, 0.05),
    "pitch": (-0.05, 0.05),
    "yaw": (-0.05, 0.05),
}
PUSH_VELOCITY_RANGE = {
    "x": (0.0, 0.0),
    "y": (0.0, 0.0),
    "z": (0.0, 0.0),
    "roll": (0.0, 0.0),
    "pitch": (0.0, 0.0),
    "yaw": (0.0, 0.0),
}
FUTURE_REFERENCE_FRAME_OFFSETS = (2, 4)


class DelayedStartMotionCommand(mdp.MotionCommand):
    """Hold the first reference frame, then play the motion exactly once."""

    cfg: DelayedStartMotionCommandCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._hold_steps = int(round(cfg.hold_time_s / env.step_dt))
        self._episode_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Adaptive sampling is disabled for this strict start-to-finish task,
        # so its three diagnostics would be misleading.
        self.metrics.pop("sampling_entropy", None)
        self.metrics.pop("sampling_top1_prob", None)
        self.metrics.pop("sampling_top1_bin", None)

    @property
    def _zero_reference_velocity(self) -> torch.Tensor:
        holding = self._episode_steps <= self._hold_steps
        final_hold = self.time_steps >= self.motion.time_step_total - 1
        return holding | final_hold

    def _zero_masked(self, value: torch.Tensor) -> torch.Tensor:
        mask = self._zero_reference_velocity.reshape(
            self.num_envs, *([1] * (value.ndim - 1))
        )
        return torch.where(mask, torch.zeros_like(value), value)

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._zero_masked(super().joint_vel)

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._zero_masked(super().body_lin_vel_w)

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._zero_masked(super().body_ang_vel_w)

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self._zero_masked(super().anchor_lin_vel_w)

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self._zero_masked(super().anchor_ang_vel_w)

    def _adaptive_sampling(self, env_ids: Sequence[int]) -> None:
        """Always start from frame zero instead of sampling a random phase."""
        self.time_steps[env_ids] = 0

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        if len(env_ids) == 0:
            return
        self._episode_steps[env_ids] = 0
        super()._resample_command(env_ids)

    def _update_command(self) -> None:
        # MotionCommand increments the reference frame before computing the
        # relative targets. Use -1 so its increment keeps holding envs at zero.
        holding = self._episode_steps < self._hold_steps
        self.time_steps[holding] = -1

        # Prevent MotionCommand from wrapping and writing a new sampled state
        # after the final frame. Repeatedly advance from penultimate to final.
        final_hold = (~holding) & (self.time_steps >= self.motion.time_step_total - 1)
        self.time_steps[final_hold] = self.motion.time_step_total - 2

        super()._update_command()
        self._episode_steps += 1


@configclass
class DelayedStartMotionCommandCfg(mdp.MotionCommandCfg):
    """Configuration for a deterministic delayed-start motion command."""

    class_type: type = DelayedStartMotionCommand
    hold_time_s: float = 2.0


@configclass
class JumpInPlaceSceneCfg(InteractiveSceneCfg):
    """Plane scene containing the robot, lights, and contact sensor."""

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


@configclass
class JumpInPlaceCommandsCfg:
    """Reference-motion command configuration."""

    motion = DelayedStartMotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        hold_time_s=0.5,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=INITIAL_VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
    )


@configclass
class JumpInPlaceActionsCfg:
    """Joint-position action configuration."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        use_default_offset=True,
    )


@configclass
class JumpInPlaceObservationsCfg:
    """Policy and asymmetric-critic observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})
        # At 50 Hz, offsets 2 and 4 provide 40 ms and 80 ms of reference preview.
        future_joint_targets = ObsTerm(
            func=mdp.motion_future_joint_targets,
            params={"command_name": "motion", "frame_offsets": FUTURE_REFERENCE_FRAME_OFFSETS},
        )
        motion_anchor_pos_b = ObsTerm(
            func=mdp.motion_anchor_pos_b,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.25, n_max=0.25),
        )
        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.05, n_max=0.05),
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
        future_joint_targets = ObsTerm(
            func=mdp.motion_future_joint_targets,
            params={"command_name": "motion", "frame_offsets": FUTURE_REFERENCE_FRAME_OFFSETS},
        )
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)

    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class JumpInPlaceEventCfg:
    """Domain-randomization events copied locally from the tracking baseline."""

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
            "asset_cfg": SceneEntityCfg("robot", body_names="Trunk"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": PUSH_VELOCITY_RANGE},
    )


@configclass
class JumpInPlaceRewardsCfg:
    """The complete and task-local reward set."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=5.0,
        params={"command_name": "motion", "std": 0.12},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )
    motion_foot_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": ["left_foot_link", "right_foot_link"],
        },
    )
    motion_foot_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=4.0,
        params={
            "command_name": "motion",
            "std": 0.1,
            "body_names": ["left_foot_link", "right_foot_link"],
        },
    )
    motion_hand_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": ["left_hand_link", "right_hand_link"],
        },
    )
    motion_hand_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 0.2,
            "body_names": ["left_hand_link", "right_hand_link"],
        },
    )
    motion_trunk_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.2, "body_names": ["Trunk"]},
    )
    motion_trunk_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=3.0,
        params={"command_name": "motion", "std": 0.1, "body_names": ["Trunk"]},
    )
    motion_trunk_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14, "body_names": ["Trunk"]},
    )
    pre_takeoff_upward_velocity = RewTerm(
        func=mdp.pre_takeoff_upward_velocity,
        weight=4.0,
        params={
            "command_name": "motion",
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "start_frame": 30,
            "end_frame": 37,
            "force_threshold": 1.0,
            "invalid_contact_threshold": 10.0,
            "max_upward_speed": 1.2,
        },
    )
    pre_takeoff_vertical_impulse = RewTerm(
        func=mdp.pre_takeoff_vertical_impulse,
        weight=2.0,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg("robot"),
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "start_frame": 30,
            "end_frame": 37,
            "force_threshold": 1.0,
            "invalid_contact_threshold": 10.0,
            "gravity_magnitude": 9.81,
            "target_takeoff_speed": 1.2,
            "max_impulse_rate": 5.0,
        },
    )
    reference_squat_depth_tracking = RewTerm(
        func=mdp.reference_squat_depth_tracking,
        weight=3.0,
        params={
            "command_name": "motion",
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "start_frame": 15,
            "end_frame": 29,
            "force_threshold": 1.0,
            "invalid_contact_threshold": 10.0,
            "std": 0.03,
        },
    )
    pre_takeoff_vertical_velocity_tracking = RewTerm(
        func=mdp.pre_takeoff_vertical_velocity_tracking,
        weight=3.0,
        params={
            "command_name": "motion",
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "start_frame": 30,
            "end_frame": 37,
            "force_threshold": 1.0,
            "invalid_contact_threshold": 10.0,
            "std": 0.25,
        },
    )
    pre_takeoff_leg_extension_velocity_tracking = RewTerm(
        func=mdp.pre_takeoff_leg_extension_velocity_tracking,
        weight=2.0,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_Hip_Pitch", ".*_Knee_Pitch", ".*_Ankle_Pitch"],
            ),
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "start_frame": 30,
            "end_frame": 37,
            "force_threshold": 1.0,
            "invalid_contact_threshold": 10.0,
            "std": 3.0,
        },
    )
    takeoff_contact_unloading = RewTerm(
        func=mdp.takeoff_contact_unloading,
        weight=4.0,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg("robot"),
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "start_frame": 38,
            "end_frame": 42,
            "force_threshold": 1.0,
            "invalid_contact_threshold": 10.0,
            "gravity_magnitude": 9.81,
            "airborne_fraction": 0.75,
        },
    )
    missed_takeoff = RewTerm(
        func=mdp.MissedTakeoffPenalty,
        weight=-7.5,
        params={
            "command_name": "motion",
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "earliest_takeoff_frame": 30,
            "deadline_frame": 42,
            "force_threshold": 1.0,
            "invalid_contact_threshold": 10.0,
        },
    )
    reference_gated_airborne = RewTerm(
        func=mdp.reference_gated_airborne,
        weight=40.0,
        params={
            "command_name": "motion",
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
            ),
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "foot_body_names": ["left_foot_link", "right_foot_link"],
            "force_threshold": 1.0,
            "invalid_contact_threshold": 10.0,
            "min_reference_foot_lift": 0.02,
        },
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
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
                body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"],
            ),
            "threshold": 1.0,
        },
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.2)


@configclass
class JumpInPlaceTerminationsCfg:
    """Only generic reference-tracking termination conditions."""

    # Stateful diagnostics only: this term always returns false.
    jump_diagnostics = DoneTerm(
        func=mdp.JumpInPlaceDiagnostics,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_foot_link", "right_foot_link"],
                preserve_order=True,
            ),
            "foot_body_names": ("left_foot_link", "right_foot_link"),
            "trunk_body_name": "Trunk",
            "force_threshold": 1.0,
        },
    )
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.25},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
    )
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": [
                "left_hand_link",
                "right_hand_link",
                "left_foot_link",
                "right_foot_link",
            ],
        },
    )


@configclass
class JumpInPlaceCurriculumCfg:
    """No curriculum for the reference-tracking baseline."""

    pass


@configclass
class JumpInPlaceTrackingEnvCfg(ManagerBasedRLEnvCfg):
    """Self-contained jump-in-place reference-tracking environment."""

    scene: JumpInPlaceSceneCfg = JumpInPlaceSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: JumpInPlaceObservationsCfg = JumpInPlaceObservationsCfg()
    actions: JumpInPlaceActionsCfg = JumpInPlaceActionsCfg()
    commands: JumpInPlaceCommandsCfg = JumpInPlaceCommandsCfg()
    rewards: JumpInPlaceRewardsCfg = JumpInPlaceRewardsCfg()
    terminations: JumpInPlaceTerminationsCfg = JumpInPlaceTerminationsCfg()
    events: JumpInPlaceEventCfg = JumpInPlaceEventCfg()
    curriculum: JumpInPlaceCurriculumCfg = JumpInPlaceCurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 3.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.viewer.origin_type = "world"
        self.viewer.eye = (3.0, -4.0, 2.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)

        # Learn the deterministic reference jump before robustness pushes.
        self.events.push_robot = None
