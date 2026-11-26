"""Deterministic and diagonal-Gaussian SuperMimic, both on the official algorithm."""
import gymnasium as gym

_ENV = 'booster_train.tasks.manager_based.supermimic_legacy.env:SuperMimicEnv'
_SCENE = ('booster_train.tasks.manager_based.supermimic_legacy.robots.k1.multi_motion.env_cfg:'
          'SuperMimicMultiMotionEnvCfg')

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicAligned-v0',
    entry_point=_ENV,
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': _SCENE,
        'supermimic_cfg_entry_point': 'booster_train.tasks.manager_based.supermimic_aligned.config:AlignedCfg',
    },
)

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicAlignedGauss-v0',
    entry_point=_ENV,
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': _SCENE,
        'supermimic_cfg_entry_point': 'booster_train.tasks.manager_based.supermimic_aligned.config:AlignedGaussCfg',
    },
)
