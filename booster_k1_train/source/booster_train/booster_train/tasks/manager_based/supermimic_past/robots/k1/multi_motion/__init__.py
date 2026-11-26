"""Official vanilla and Gaussian policies, each with a 32-d past feature."""
import gymnasium as gym

_ENV = 'booster_train.tasks.manager_based.supermimic_legacy.env:SuperMimicEnv'
_SCENE = ('booster_train.tasks.manager_based.supermimic_legacy.robots.k1.multi_motion.env_cfg:'
          'SuperMimicMultiMotionEnvCfg')

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicPast-v0',
    entry_point=_ENV,
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': _SCENE,
        'supermimic_cfg_entry_point': 'booster_train.tasks.manager_based.supermimic_past.config:PastCfg',
    },
)

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicPastGauss-v0',
    entry_point=_ENV,
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': _SCENE,
        'supermimic_cfg_entry_point': 'booster_train.tasks.manager_based.supermimic_past.config:PastGaussCfg',
    },
)
