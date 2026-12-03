"""LAFAN1 multi-motion env with deploy DR and trunk pushes."""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
from booster_train.tasks.manager_based.supermimic_legacy.robots.k1.multi_motion.env_cfg import (
    SuperMimicMultiMotionEnvCfg,
)
from booster_train.tasks.manager_based.supermimic_dr.events import push_trunk, randomize_lafan_dr


@configclass
class DrEventsCfg:
    context = EventTerm(
        func=randomize_lafan_dr,
        mode='reset',
        params={
            'friction_range': (0.5, 0.8),
            'mass_scale_range': (0.9, 1.1),
            'com_scale': 0.1,
            'motor_scale_range': (0.9, 1.1),
        },
    )
    push_trunk = EventTerm(
        func=push_trunk,
        mode='interval',
        interval_range_s=(2.0, 4.0),
        params={'speed_range': (0.2, 0.3)},
    )


class SuperMimicDrEnvCfg(SuperMimicMultiMotionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Default delay 2–6 physics steps (5 ms) = 10–30 ms; train.py may override.
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, 'min_delay'):
                actuator.min_delay = 2
                actuator.max_delay = 6
        self.actions.joint_pos.noise_std = 0.
        self.events = DrEventsCfg()
