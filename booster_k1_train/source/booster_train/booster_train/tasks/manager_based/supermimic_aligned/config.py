"""Hyperparameters taken from /root/supermimic's runner and learner configs.

Iterations are vector simulator steps. With 4096 envs the official replay
ratio of 16 produces 0.4 optimizer updates per step. The Gaussian variant
samples a diagonal Gaussian in raw action coordinates and does not add a
second execution-noise term.
"""
from dataclasses import dataclass


@dataclass
class AlignedCfg:
    seed: int = 42
    num_envs: int = 4096
    iterations: int = 1_000_000
    save_interval: int = 1000
    log_interval: int = 10
    history_length: int = 1
    # Deployable policy obs: proprio drops privileged root height z and body lin vel v_b.
    # Critic / world model still see full gencoord + sim context.
    actor_obs: str = 'proprio'
    goal_frames: int = 10
    goal_stride: int = 5
    latent_dim: int = 32
    dynamics_hidden: tuple = (2048, 2048, 2048)
    actor_hidden: tuple = (2048, 1024, 512, 256)
    critic_hidden: tuple = (256, 128)
    model_window: int = 8
    model_batches: int = 10
    model_batch_size: int = 2048
    policy_batches: int = 1
    policy_batch_size: int = 4096
    horizon: int = 32
    # Supplementary log metric: windowed discounted return over exactly this
    # many real environment steps. Off by default so existing runs are
    # bit-identical; Train/episode_norm_return is never affected.
    fixed_horizon: int = 0
    # Match ``score_clips`` (newest discounted least) instead of counting every
    # step of the window equally.
    fixed_horizon_discount: bool = False
    # P1: online, probe-free cap constant. See adaptive_cap.py.
    adaptive_beta: float = 0.5
    adaptive_bands: int = 8
    adaptive_ema: float = 0.05
    adaptive_warmup: int = 20
    adaptive_k_min: float = 1.0
    adaptive_k_max: float = 10.0
    adaptive_gain: float = 0.1
    # Repeated independent rollouts of a random subset of starts: the only
    # measurement the controller consumes (see adaptive_cap.StartBatch).
    adaptive_probe_size: int = 512
    adaptive_repeat: int = 3
    adaptive_probe_every: int = 1
    adaptive_decay: float = 0.7
    replay_steps: int = 1000
    replay_ratio: int = 16
    learning_rate: float = 2e-4
    actor_beta2: float = 0.95
    gamma: float = 0.99
    gae_lambda: float = 0.95
    grad_norm: float = 1.0
    actor_grad_value: float = 0.1
    action_noise_std: float = 0.1
    stochastic_policy: bool = False
    entropy_alpha: float = 0.0
    log_std_min: float = -5.0
    log_std_max: float = -1.0
    log_std_init: float = -2.302585092994046
    termination_softness: float = 0.05
    anchor_pos_threshold: float = 0.25
    anchor_ori_threshold: float = 0.8
    decimation: int = 4
    dt: float = 0.02
    # Physics-step actuator delay (sim dt = 5 ms). (4, 8) ≈ 20–40 ms on reset.
    # Overrides the env default of zero delay used for paper-matched sims.
    actuator_delay_steps: tuple = (4, 8)
    replay_device: str = 'cpu'
    nominal_root_pos: float = 0.01
    nominal_root_ori: float = 0.02
    nominal_joint_pos: float = 0.1
    nominal_joint_vel: float = 3.14
    critic_epochs: int = 5
    critic_minibatches: int = 4
    compile_mode: str | None = 'reduce-overhead'
    # Per-rollout gradient weighting.  'off' reproduces the original update.
    # 'hard' is the paper's cap; 'soft' uses a calibrated reliability curve.
    cap_mode: str = 'off'
    cap_k: float = 10.0
    softcap_json: str | None = None
    # Optional scale so the weighted update has a prescribed mean weight.
    cap_target_mean: float | None = None
    # Paper §IV-B: draw imagination starts by predicted gradient norm.
    start_draw: bool = False
    start_draw_candidates_mult: int = 8
    start_draw_quantiles: int = 32
    start_draw_table_ema_updates: int = 200
    start_draw_q_clip: float = 30.0
    start_draw_norm_clip: float = 30.0
    # Paper §IV-C: rank motion bins by WM+critic imagined return for resets.
    model_ranked_reset: bool = False
    model_rank_interval: int = 2000
    model_rank_horizon: int = 32
    model_rank_hard_frac: float = 0.05
    model_rank_no_reset_tail: int = 50
    model_rank_batch: int = 4096
    # After cap: isotropic Kalman fusion of per-rollout capped action grads.
    grad_kf: bool = False
    grad_kf_r_min: float = 1e-6
    # Repeatability table: w = ρ̂(V, log10(G/med)) × cap; Gaussian probe.
    rho_table: bool = False
    rho_probe_size: int = 512
    rho_probe_interval: int = 1
    rho_table_ema: float = 0.05
    rho_v_max: float = 10.0
    rho_v_bins: int = 8
    # Drop the critic-value dimension: the table becomes a 1-D function of
    # log10(G/median). The V dimension has no support in the paper's own
    # measurement (Sec. IV-D) or in our A-D runs.
    rho_no_value: bool = False
    # 'scale': w_b = cap_b * rho_hat  (legacy; a near-constant rho_hat is absorbed
    #          by the learning rate, so the cap stops binding.)
    # 'tau':   the table sets the cap level per rollout, w_b = min(1, tau_b med/G_b)
    #          with tau_b = k * rho_hat_b / max(rho_hat). The top band keeps the
    #          paper's k, and a flat table degenerates to the plain hard cap.
    rho_mode: str = 'scale'
    # Deterministic + cap + K noisy rollouts → rho weighted update.
    # Overrides rho_table: capped starts are dropped, survivors run K noisy
    # rollouts each, and the actor step is weighted by the measured rho.
    rho_multi: bool = False
    rho_multi_k: int = 7
    rho_multi_sigma: float | None = None
    rho_multi_floor: float = 0.0
    # Paired-start batch: draw ``rho_probe_size`` starts and roll out each one
    # ``rho_repeats`` times inside the SAME policy batch, so the second rollout
    # is part of the update instead of a throw-away probe.  The two grads of a
    # start give its rho; the start's shared weight is capped (never zeroed) by
    # the largest of its norms.  No rho table is used.
    rho_probe_weighted: bool = False
    rho_repeats: int = 2

    def validate(self):
        if self.history_length != 1:
            raise ValueError('The aligned actor reads one observation frame')
        if self.horizon < 1:
            raise ValueError('horizon must be positive')
        if self.horizon > self.replay_steps - 2:
            raise ValueError('Imagined horizon must fit inside the replay horizon')
        if self.actor_obs not in ('proprio', 'rep_state'):
            raise ValueError("actor_obs must be 'proprio' or 'rep_state'")
        if self.goal_frames < 1 or self.goal_stride < 1:
            raise ValueError('Invalid goal window')
        if self.stochastic_policy and self.action_noise_std != 0:
            raise ValueError('A Gaussian policy must not add a second execution noise')
        if self.entropy_alpha < 0:
            raise ValueError('entropy_alpha must be nonnegative')
        if not self.log_std_min < self.log_std_init < self.log_std_max:
            raise ValueError('log_std_init must lie inside its bounds')
        if not 0 < self.gamma < 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError('Invalid discount')
        if self.replay_steps <= self.model_window:
            raise ValueError('Replay is shorter than a world-model window')
        if self.termination_softness <= 0:
            raise ValueError('termination_softness must be positive')
        delay_lo, delay_hi = self.actuator_delay_steps
        if not 0 <= delay_lo <= delay_hi:
            raise ValueError('Invalid actuator delay')
        if self.cap_mode not in ('off', 'hard', 'soft', 'adaptive'):
            raise ValueError("cap_mode must be 'off', 'hard', 'soft' or 'adaptive'")
        if not 0 <= self.adaptive_beta <= 1:
            raise ValueError('adaptive_beta must be in [0, 1]')
        if not 0.01 <= self.adaptive_ema < 1:
            raise ValueError('adaptive_ema must be in [0.01, 1)')
        if self.adaptive_k_min <= 0 or self.adaptive_k_max < self.adaptive_k_min:
            raise ValueError('adaptive_k bounds are invalid')
        if not 0 < self.adaptive_gain <= 1:
            raise ValueError('adaptive_gain must be in (0, 1]')
        if not 0 < self.adaptive_decay <= 1:
            raise ValueError('adaptive_decay must be in (0, 1]')
        if self.adaptive_repeat < 2:
            raise ValueError('adaptive_repeat must be >= 2 to estimate noise')
        if self.adaptive_probe_size < 2 or self.adaptive_probe_every < 1:
            raise ValueError('adaptive probe size/interval are invalid')
        if self.cap_mode == 'adaptive' and self.stochastic_policy:
            raise ValueError(
                'cap_mode=adaptive needs the execution noise it measures: a '
                'Gaussian actor adds its own, and there is no clean pass')
        if self.cap_k <= 0:
            raise ValueError('cap_k must be positive')
        if self.cap_target_mean is not None and self.cap_target_mean <= 0:
            raise ValueError('cap_target_mean must be positive')
        if self.cap_mode != 'off' and self.entropy_alpha > 0:
            raise ValueError('cap/softcap currently requires entropy_alpha == 0')
        if self.start_draw_candidates_mult < 1:
            raise ValueError('start_draw_candidates_mult must be >= 1')
        if self.start_draw_quantiles < 2:
            raise ValueError('start_draw_quantiles must be >= 2')
        if self.start_draw_table_ema_updates < 1:
            raise ValueError('start_draw_table_ema_updates must be >= 1')
        if self.start_draw_q_clip < 1:
            raise ValueError('start_draw_q_clip must be >= 1')
        if self.start_draw_norm_clip <= 0:
            raise ValueError('start_draw_norm_clip must be positive')
        if not 0 < self.model_rank_hard_frac < 1:
            raise ValueError('model_rank_hard_frac must lie in (0, 1)')
        if self.model_rank_interval < 1 or self.model_rank_horizon < 1:
            raise ValueError('model_rank_interval/horizon must be positive')
        if self.model_rank_no_reset_tail < 0:
            raise ValueError('model_rank_no_reset_tail must be nonnegative')
        if self.model_rank_batch < 1:
            raise ValueError('model_rank_batch must be positive')
        if self.grad_kf and self.cap_mode == 'off':
            raise ValueError('grad_kf requires cap_mode hard or soft')
        if self.grad_kf_r_min <= 0:
            raise ValueError('grad_kf_r_min must be positive')
        if self.rho_table and self.cap_mode == 'off':
            raise ValueError('rho_table requires cap_mode hard or soft')
        # Gaussian policy: probe uses independent samples. Deterministic: needs act noise.
        if self.rho_table and not self.stochastic_policy and self.action_noise_std <= 0:
            raise ValueError(
                'rho_table with a deterministic policy requires action_noise_std > 0')
        if self.rho_probe_size < 1:
            raise ValueError('rho_probe_size must be positive')
        if self.rho_probe_interval < 1:
            raise ValueError('rho_probe_interval must be positive')
        if not 0 < self.rho_table_ema <= 1:
            raise ValueError('rho_table_ema must lie in (0, 1]')
        if self.rho_mode not in ('scale', 'tau'):
            raise ValueError(f"rho_mode must be 'scale' or 'tau', got {self.rho_mode!r}")
        if self.rho_mode == 'tau' and (not self.rho_table or self.cap_mode == 'off'):
            raise ValueError('rho_mode=tau requires rho_table with cap_mode hard/soft')
        if self.rho_v_max <= 0 or self.rho_v_bins < 1:
            raise ValueError('invalid rho_v_max / rho_v_bins')
        if self.rho_multi:
            if self.cap_mode == 'off':
                raise ValueError('rho_multi requires cap_mode hard or soft')
            if self.stochastic_policy:
                raise ValueError('rho_multi is defined for a deterministic policy')
            if self.rho_multi_k < 2:
                raise ValueError('rho_multi_k must be >= 2 for an unbiased rho')
            if not 0.0 <= self.rho_multi_floor <= 1.0:
                raise ValueError('rho_multi_floor must lie in [0, 1]')
            sigma = self.rho_multi_sigma
            if sigma is None:
                sigma = self.action_noise_std
            if sigma <= 0:
                raise ValueError(
                    'rho_multi needs a positive noise: set action_noise_std or rho_multi_sigma')
        if self.rho_probe_weighted:
            if self.cap_mode == 'off':
                raise ValueError('rho_probe_weighted requires cap_mode hard or soft')
            if self.rho_probe_size < 1:
                raise ValueError('rho_probe_weighted needs rho_probe_size >= 1')
            if int(self.rho_repeats) < 2:
                raise ValueError('rho_probe_weighted needs rho_repeats >= 2 so a start '
                                 'has two rollouts to estimate rho from')
            # The paired rows *are* the policy batch: the runner draws
            # rho_probe_size starts and repeats each rho_repeats times.
            if self.policy_batch_size != self.rho_probe_size * int(self.rho_repeats):
                raise ValueError(
                    f'rho_probe_weighted needs policy_batch_size == rho_probe_size * '
                    f'rho_repeats, got {self.policy_batch_size} != '
                    f'{self.rho_probe_size} * {int(self.rho_repeats)}')
            if self.stochastic_policy:
                if self.action_noise_std != 0:
                    raise ValueError(
                        'A Gaussian policy must not add a second execution noise')
            elif self.action_noise_std <= 0:
                raise ValueError(
                    'rho_probe_weighted with a deterministic policy requires '
                    'action_noise_std > 0')

    def smoke(self, policy_batch_size=4):
        self.num_envs = 4
        self.iterations = 12
        self.save_interval = 12
        self.log_interval = 1
        self.replay_steps = 32
        self.model_batches = 1
        self.model_batch_size = 4
        self.policy_batches = 1
        self.policy_batch_size = policy_batch_size
        self.horizon = 4
        self.model_window = 4
        self.dynamics_hidden = (32, 32)
        self.actor_hidden = (32, 32)
        self.critic_hidden = (32, 32)
        self.critic_epochs = 1
        self.critic_minibatches = 2
        self.compile_mode = None
        self.rho_repeats = max(2, int(self.rho_repeats))
        self.rho_probe_size = max(1, self.policy_batch_size // self.rho_repeats)
        return self

    @property
    def updates_per_vector_step(self):
        denom = self.model_batches * self.model_batch_size * self.model_window
        return self.num_envs / denom * self.replay_ratio


@dataclass
class AlignedGaussCfg(AlignedCfg):
    stochastic_policy: bool = True
    action_noise_std: float = 0.0
    entropy_alpha: float = 0.0
    # Initial diagonal Gaussian std = 0.2 (was 0.1 / ln(0.1)).
    log_std_init: float = -1.6094379124341003
