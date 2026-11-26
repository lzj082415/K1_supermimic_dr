"""K1 local configuration, aligned to the inspected reproduction (commit ba610534)."""
from dataclasses import dataclass, field
from .rewards import TrackingRewardCfg


@dataclass
class SuperMimicCfg:
    seed: int = 42
    num_envs: int = 4096
    iterations: int = 32000  # Vector simulator steps, NOT optimizer updates.
    save_interval: int = 4000
    log_interval: int = 50
    warmup_steps: int = 40
    history: int = 10
    future_frames: int = 10
    latent_dim: int = 32
    model_hidden: tuple = (2048, 2048, 2048)
    policy_hidden: tuple = (2048, 1024, 512, 256)
    critic_hidden: tuple = (256, 128)
    termination_hidden: tuple = (64, 64)
    model_window: int = 8
    horizon: int = 32
    replay_steps: int = 1000
    model_batches: int = 10
    model_batch_size: int = 4096
    imagination_batch_size: int = 8192
    imagination_microbatch: int = 4096  # One accumulated optimizer step per imagination batch.
    critic_epochs: int = 5
    critic_minibatches: int = 4
    learning_rate: float = 2e-4
    actor_betas: tuple = (0.9, 0.95)
    gamma: float = .99
    gae_lambda: float = .95
    grad_norm: float = 1.
    actor_grad_value: float = .1
    stochastic_policy: bool = True
    entropy_alpha: float = 0.  # Sampled Gaussian; zero bonus matches the November 4 run.
    log_std_min: float = -5.
    log_std_max: float = -1.
    log_std_init: float = -2.302585092994046  # Initial sigma=.1.
    action_noise_std: float = 0.  # Policy sampling supplies exploration; do not add noise twice.
    observation_noise: bool = True
    updates_per_vector_step: float = .4
    cosine_iterations: int = 250000
    lr_floor: float = .03
    dt: float = .02
    replay_device: str = 'cpu'  # GPU replay in reference; CPU is the local memory adaptation.
    activation_checkpointing: bool = False
    compile_mode: str | None = 'reduce-overhead'
    anchor_obs: bool = False
    state_error_scales: tuple = (.05, .1, .5, 1., .1, 2.)
    state_output_scales: tuple = (.3, .5, 2., .01, .02, .02)
    state_input_scales: tuple = (1., 1., 1., 2., 1., 5.)
    observation_scales: tuple = (1., 5., 2., 1., 1.)
    goal_scales: tuple = (1., 5., 1., 2., 1., 1.)
    explicit_integration: bool = True
    termination_loss_weight: float = 1.
    decoder_last_gain: float = .01
    sampler_ema: float = .05
    sampler_memory_ema: float = .01
    sampler_min_remaining: int = 100
    reward: TrackingRewardCfg = field(default_factory=TrackingRewardCfg)

    def validate(self):
        for key in ('num_envs', 'iterations', 'save_interval', 'log_interval', 'history', 'future_frames', 'model_window',
                    'horizon', 'replay_steps', 'model_batches', 'model_batch_size', 'imagination_batch_size',
                    'imagination_microbatch', 'critic_epochs', 'critic_minibatches', 'warmup_steps'):
            if getattr(self, key) < 1:
                raise ValueError(f'{key} must be positive')
        import math
        if not math.isfinite(self.entropy_alpha) or self.entropy_alpha < 0:
            raise ValueError('entropy_alpha must be finite and nonnegative')
        if not all(math.isfinite(v) for v in (self.log_std_min, self.log_std_max, self.log_std_init)) or not self.log_std_min < self.log_std_max:
            raise ValueError('Invalid log_std bounds')
        if not self.log_std_min <= self.log_std_init <= self.log_std_max:
            raise ValueError('log_std_init must lie inside its bounds')
        if self.stochastic_policy and self.action_noise_std != 0:
            raise ValueError('Stochastic policy must disable external execution noise')
        if self.replay_steps <= max(self.history, self.model_window):
            raise ValueError('Replay is too short')
        if self.warmup_steps < self.model_window:
            raise ValueError('Warmup must fill a full model window')
        if not 0 < self.updates_per_vector_step <= 1:
            raise ValueError('Invalid UTD')
        if not 0 < self.gamma < 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError('Invalid discount/GAE')
        for key in ('state_error_scales', 'state_output_scales', 'state_input_scales'):
            if len(getattr(self, key)) != 6 or min(getattr(self, key)) <= 0:
                raise ValueError(f'Invalid {key}')
        if len(self.goal_scales) != 6 or min(self.goal_scales) <= 0:
            raise ValueError('Invalid goal_scales')
        if len(self.observation_scales) != 5 or min(self.observation_scales) <= 0:
            raise ValueError('Invalid observation scales')

    def smoke(self):
        self.num_envs = 4
        self.iterations = 12
        self.warmup_steps = 8
        self.save_interval = 12
        self.log_interval = 1
        self.replay_steps = 64
        self.model_batches = 1
        self.model_batch_size = 4
        self.imagination_batch_size = 4
        self.imagination_microbatch = 2
        self.critic_epochs = 1
        self.critic_minibatches = 2
        self.compile_mode = None
        return self
