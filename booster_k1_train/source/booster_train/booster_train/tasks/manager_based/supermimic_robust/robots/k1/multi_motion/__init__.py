"""Register the sensor-history Gaussian task."""
import gymnasium as gym

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicRobust-v0',
    entry_point='booster_train.tasks.manager_based.supermimic_legacy.env:SuperMimicEnv',
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': f'{__name__}.env_cfg:SuperMimicRobustEnvCfg',
        'supermimic_cfg_entry_point': 'booster_train.tasks.manager_based.supermimic_robust.config:RobustCfg',
    },
)
