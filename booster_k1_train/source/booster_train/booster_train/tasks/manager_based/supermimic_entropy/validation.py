"""Bounded simulator integration audits, not training-performance experiments."""
import torch
from . import sim_mdp
from .math_utils import wxyz_to_xyzw


@torch.no_grad()
def context_audit(env):
    robot = env.scene['robot']
    context = env._sm_context
    view = robot.root_physx_view
    materials = sim_mdp.physics_tensor(view.get_material_properties(), (view.count, view.max_shapes, 3)).to(env.device)
    com = sim_mdp.physics_tensor(view.get_coms(), (view.count, view.max_links, 7)).to(env.device)
    nominal = env._sm_nominal_com.to(env.device)
    root = robot.body_names.index('Trunk')
    offset = env.action_manager.get_term('joint_pos')._offset-env._sm_nominal_q
    errors = dict(friction=(materials[:, env._sm_foot_shapes, :2]-context[:, None, :1]).abs().max().item(),
                  calibration=offset.abs().max().item(),
                  torso_com=(com[:, root, :3]-nominal[:, root, :3]-context[:, -3:]).abs().max().item())
    if max(errors.values()) > 1e-6:
        raise RuntimeError(f'Recorded context differs from actual simulator parameters: {errors}')
    return errors


@torch.no_grad()
def terminal_transition_audit(env):
    if env.num_envs < 2:
        raise ValueError('Terminal audit needs at least two environments')
    task = env.backend()
    robot = env.scene['robot']
    command = env.command_manager.get_term('motion')
    ids = torch.tensor([0, 1], device=env.device)
    # One clean motion timeout and one deliberately displaced root. These states
    # are only an interface test and are never put into the training replay.
    command.time_steps[0] = task.reference.length-1
    command._clip_end[0] = True
    ref = task.reference.at(command.time_steps[ids])
    root = task.reference.root
    position = ref['p'][:, root]+env.scene.env_origins[ids]
    position[1, 2] += 1.
    robot.write_joint_state_to_sim(ref['q'], ref['dq'], env_ids=ids)
    robot.write_root_link_state_to_sim(torch.cat((position, wxyz_to_xyzw(ref['r'][:, root]),
                                                ref['v'][:, root], ref['w'][:, root]), -1), env_ids=ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(env.step_dt)
    previous = env.action_manager.action.clone()
    phase, context = command.time_steps.clone(), env._sm_context.clone()
    action = torch.zeros_like(previous)
    _, reward, done, timeout, extras = env.step(action)
    logged = extras['supermimic']
    now = sim_mdp.full_state(env)
    reference = task.reference.at(phase)
    checks = dict(
        motion_end_is_timeout=bool(timeout[0]),
        height_deviation_is_fall=bool(done[1]),
        terminal_target_is_pre_reset=bool((logged['next_state'][1, 2]-reference['p'][1, root, 2]).abs() > .25),
        reset_is_not_target=bool((logged['next_state'][1, :3]-now[1, :3]).norm() > .25),
        logged_old_context=bool(torch.equal(logged['context'], context)),
        reset_context_changed=bool(not torch.equal(env._sm_context[ids], context[ids])),
        logged_old_reference=bool(torch.equal(logged['phase'], phase)),
        clean_actions_preserved=bool(torch.equal(logged['clean_action'], action)),
        execution_noise_matches_configuration=(bool(torch.equal(logged['action'], action))
            if env.cfg.evaluation or env.action_manager.get_term('joint_pos').cfg.noise_std == 0
            else bool(not torch.equal(logged['action'], action))),
        torso_com_constant_across_resets=bool(torch.equal(env._sm_context[ids, -3:], context[ids, -3:])),
    )
    model_terms = task.reward_terms(logged['next_state'], action, previous, phase)
    per_term = {k: (v-logged['reward_terms'][k]).abs().max().item() for k, v in model_terms.items()}
    parity = max(per_term.values())
    checks['reward_parity'] = parity < 2e-4
    if not all(checks.values()):
        raise RuntimeError(f'Terminal transition audit failed: {checks}; reward error={parity}')
    return dict(checks=checks, maximum_reward_difference=parity, per_term_difference=per_term)
