"""Deterministic SuperMimic with LAFAN1 deploy DR + push."""
import gymnasium as gym

_ENV = 'booster_train.tasks.manager_based.supermimic_legacy.env:SuperMimicEnv'
_SCENE = ('booster_train.tasks.manager_based.supermimic_dr.robots.k1.multi_motion.env_cfg:'
          'SuperMimicDrEnvCfg')

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicDr-v0',
    entry_point=_ENV,
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': _SCENE,
        'supermimic_cfg_entry_point':
            'booster_train.tasks.manager_based.supermimic_dr.config:DrCfg',
    },
)
