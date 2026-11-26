"""Dense, bounded feedback for the fixed 5 cm standing-jump baseline."""
import torch

from .standing_long_jump_rewards import _tracker
from .goal_landing_rewards import _impulse


def recovery_component(env, strict_term_name: str, component: str, sigma: float):
    state = _tracker(env, strict_term_name).state
    error = getattr(state, component)
    # Separate components avoid an almost-zero product for imperfect landings.
    active = state.landing_detected & ~state.stable_landing & ~state.rule_violation
    return torch.where(active & state.both_feet_contact, torch.exp(-(error / sigma).square()), 0.0)


def landing_distance_event(env, strict_term_name: str, target_command_name: str, sigma: float):
    state = _tracker(env, strict_term_name).state
    target = env.command_manager.get_term(target_command_name).target_distance[:, 0]
    score = torch.exp(-((state.forward_jump_distance - target) / sigma).square())
    return _impulse(env, score, state.landing_event & ~state.rule_violation)


def incomplete_timeout(env, strict_term_name: str):
    state = _tracker(env, strict_term_name).state
    timed_out = env.episode_length_buf >= env.max_episode_length - 1
    return _impulse(env, torch.ones(env.num_envs, device=env.device), timed_out & ~state.success)
