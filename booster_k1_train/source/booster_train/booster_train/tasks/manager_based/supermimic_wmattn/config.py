"""Aligned config with a 2-token attention world model (dims for the block)."""
from dataclasses import dataclass

from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedCfg


@dataclass
class WmAttnCfg(AlignedCfg):
    # Width of the state/command tokens.  The aligned MLP is 3x2048; 512x4 FFN
    # is roughly its parameter count, and 256 is the cheap ablation.
    wm_d_model: int = 512
    wm_n_heads: int = 8
    wm_ff_mult: int = 4
    # '' -> read the state token (default).  'both' mean-pools the two tokens;
    # kept as the ablation that shows the state slot carries the prediction.
    wm_read: str = 'state'

    def validate(self):
        super().validate()
        if self.wm_d_model < 1 or self.wm_n_heads < 1:
            raise ValueError('wm_d_model / wm_n_heads must be positive')
        if self.wm_d_model % self.wm_n_heads:
            raise ValueError('wm_d_model must be divisible by wm_n_heads')
        if self.wm_ff_mult < 1:
            raise ValueError('wm_ff_mult must be >= 1')
        if self.wm_read not in ('state', 'both'):
            raise ValueError("wm_read must be 'state' or 'both'")

    def smoke(self, policy_batch_size=4):
        self = super().smoke(policy_batch_size)
        self.wm_d_model = 32
        self.wm_n_heads = 4
        self.wm_ff_mult = 2
        return self
