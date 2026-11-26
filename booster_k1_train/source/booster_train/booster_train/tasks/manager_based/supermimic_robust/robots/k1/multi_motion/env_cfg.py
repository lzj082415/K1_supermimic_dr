"""K1 environment with the robot's actuator delay and occasional trunk pushes."""
from isaaclab.managers import EventTermCfg as EventTerm
from booster_train.tasks.manager_based.supermimic_legacy.robots.k1.fight_001.env_cfg import EventsCfg
from booster_train.tasks.manager_based.supermimic_legacy.robots.k1.multi_motion.env_cfg import SuperMimicMultiMotionEnvCfg
from isaaclab.utils import configclass
from booster_train.tasks.manager_based.supermimic_robust.events import push_trunk


@configclass
class RobustEventsCfg(EventsCfg):
    push_trunk = EventTerm(
        func=push_trunk,
        mode='interval',
        interval_range_s=(2.0, 4.0),
        params={'speed_range': (0.2, 0.3)},
    )


class SuperMimicRobustEnvCfg(SuperMimicMultiMotionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 5 ms physics steps. 2 to 8 steps is 10 to 40 ms, resampled at each reset.
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, 'min_delay'):
                actuator.min_delay = 2
                actuator.max_delay = 8
        self.actions.joint_pos.noise_std = 0.
        self.events = RobustEventsCfg()
