"""One-step world model whose state/action interaction is a 2-token attention block.

The aligned world model is a plain MLP on the concatenation

    [norm(rep) | norm(proc(a)) | context]  ->  [dv(3), dw(3), dq(J)]

which merges the state and the command before any interaction happens.  This
module keeps the *contract* identical -- same forward(rep, action, context),
same prediction, same single-step integration -- and replaces only the mixing:

    x_s = Linear_s(norm(rep))                    state token
    x_a = Linear_a(norm(proc(a)) | context)      command token
    X   = stack([x_s, x_a], dim=1) + pos         (B, 2, d)
    H   = X + MHA(LN(X), LN(X), LN(X))           one Pre-LN self-attention
    Y   = H + FFN(LN(H))
    dv, dw, dq = Linear_out(LN(Y)[:, 0])         read the state token

Sequence length is 2 for every rollout step, so the cost stays in the MLP's
class and ``torch.compile`` sees one static shape: ``fit_world``'s open-loop
window and ``improve``'s imagined horizon both call this function unchanged,
step by step, and the gradient still flows through the whole horizon.
"""
import torch
from torch import nn

from booster_train.tasks.manager_based.supermimic_aligned.models import RunningNorm


class _PreLNBlock(nn.Module):
    """Pre-LN self-attention + FFN, one residual each."""

    def __init__(self, d_model, n_heads, ff_mult, checkpoint=False):
        super().__init__()
        self.checkpoint = bool(checkpoint)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = d_model * int(ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))

    def forward(self, tokens):
        if self.checkpoint and tokens.requires_grad:
            # The policy rollout keeps 32 steps of this graph alive at once;
            # recomputing the block is what keeps a 24-token sequence inside
            # the card (measured 10.1 -> 7.4 GiB at B=4096, T=32).
            return torch.utils.checkpoint.checkpoint(
                self._forward, tokens, use_reentrant=False)
        return self._forward(tokens)

    def _forward(self, tokens):
        hidden = self.norm1(tokens)
        attn, _ = self.attn(hidden, hidden, hidden, need_weights=False)
        tokens = tokens + attn
        return tokens + self.ff(self.norm2(tokens))


class AttnDynamics(nn.Module):
    def __init__(self, joints, context_dim, d_model=512, n_heads=8, ff_mult=4, read='state'):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f'd_model {d_model} must be divisible by n_heads {n_heads}')
        if read not in ('state', 'both'):
            raise ValueError("read must be 'state' or 'both'")
        self.read = read
        self.rep_dim = 10 + 2 * joints
        self.prediction_dim = 6 + joints
        self.action_dim = joints
        self.d_model = int(d_model)
        self.state_norm = RunningNorm(self.rep_dim)
        self.action_norm = RunningNorm(joints)
        self.state_proj = nn.Linear(self.rep_dim, self.d_model)
        self.command_proj = nn.Linear(joints + context_dim, self.d_model)
        # Two learnable slots instead of a positional table, so the block can be
        # written out in full and stays readable in the compiled graph.
        self.pos = nn.Parameter(torch.zeros(1, 2, self.d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.attn = nn.MultiheadAttention(self.d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(self.d_model)
        hidden = self.d_model * int(ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(self.d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.d_model),
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.out = nn.Linear(self.d_model, self.prediction_dim)
        # ``proc`` maps raw actions to the same frame the norm was fitted on;
        # learned per joint, so the command token sees a comparable scale.
        self.register_buffer('action_scale', torch.ones(joints))
        self.register_buffer('action_offset', torch.zeros(joints))

    def proc(self, action):
        return action * self.action_scale + self.action_offset

    def forward(self, rep, action, context):
        state = self.state_norm(rep)
        command = torch.cat((self.action_norm(self.proc(action)), context), -1)
        tokens = torch.stack((self.state_proj(state), self.command_proj(command)), 1) + self.pos
        hidden = self.norm1(tokens)
        attn, _ = self.attn(hidden, hidden, hidden, need_weights=False)
        tokens = tokens + attn
        tokens = tokens + self.ff(self.norm2(tokens))
        tokens = self.out_norm(tokens)
        # The state slot holds the query that asks "given the command, how does
        # s move?'.  'both' pools it with the command slot as an ablation.
        pooled = tokens[:, 0] if self.read == 'state' else tokens.mean(1)
        return self.out(pooled)

    def compile_dynamic(self, mode=None):
        """Compile ``forward`` alone, keeping the module's state/norm buffers.

        ``torch.compile(module)`` would wrap the instance; the caller expects a
        module it can call and keep training, so only the method is swapped.
        """
        self.forward = torch.compile(self.forward, mode=mode, dynamic=False)
        return self


class JointTokenDynamics(nn.Module):
    """Joint-wise tokens: one token per joint, one for the body, one for context.

    The 2-token block (``AttnDynamics``) collapses all joints into a single
    command vector, so joint-to-joint coupling can only be expressed by the one
    linear layer that builds that vector.  Here every joint keeps its own token
    and the attention block sees joint x joint pairs directly:

        body    = Linear(rep)                              (B, 1, d)
        joint_i = Linear([q_i - q0_i, dq_i, norm(a_i), q*_i - q_i])  (B, J, d)
        ctx     = Linear(context)                                    (B, 1, d)
        X       = [body, ctx, joint_1 .. joint_J] + joint_pos

    ``q_i``/``dq_i`` come from ``rep`` and ``a_i`` is the raw action, so the
    token carries the joint's pose offset, its velocity, the remaining gap to
    the commanded pose, and the normalised command.

    The three pose features span rad, rad/s and rad and would otherwise let the
    velocity term dominate the 4-wide projection, so ``joint_norm`` standardises
    them; ``action_norm`` does the same for the command, as in ``Dynamics``.

    The readout is still one vector of state increments: the body token is
    concatenated with the mean of the joint tokens, so every joint contributes
    to every predicted component while the body token carries the base motion.
    Sequence length is ``J + 2`` (24 for K1), static for ``torch.compile``.
    """
    def __init__(self, joints, context_dim, d_model=512, n_heads=8, ff_mult=4,
                 n_layers=2, read='body_joints', action_scale=None, action_offset=None,
                 checkpoint=True, joint_groups=None):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f'd_model {d_model} must be divisible by n_heads {n_heads}')
        if read not in ('body_joints', 'mean'):
            raise ValueError("read must be 'body_joints' or 'mean'")
        self.read = read
        self.joints = int(joints)
        self.rep_dim = 10 + 2 * joints
        self.prediction_dim = 6 + joints
        self.action_dim = joints
        self.d_model = int(d_model)
        self.state_norm = RunningNorm(self.rep_dim)
        self.action_norm = RunningNorm(joints)
        self.body_proj = nn.Linear(self.rep_dim, self.d_model)
        self.ctx_proj = nn.Linear(context_dim, self.d_model)
        # Joints may share a token: one token per kinematic group cuts the
        # attention term (T^2) without losing the coupling inside a group.
        if joint_groups is None:
            joint_groups = [[i] for i in range(joints)]
        self.joint_groups = [list(g) for g in joint_groups]
        widths = {len(g) for g in self.joint_groups}
        if len(widths) != 1:
            raise ValueError(f'joint groups must have equal size, got widths {sorted(widths)}')
        self.group_size = widths.pop()
        self.n_tokens = len(self.joint_groups)
        self.group_index = torch.zeros(self.n_tokens * self.group_size, dtype=torch.long)
        for slot, group in enumerate(self.joint_groups):
            self.group_index[slot * self.group_size:(slot + 1) * self.group_size] = \
                torch.tensor(group, dtype=torch.long)
        self.n_joint_tokens = self.n_tokens
        self.joint_proj = nn.Linear(4 * self.group_size, self.d_model)
        self.joint_norm = RunningNorm(3 * self.group_size)
        # Offsets into ``rep``: [height, gravity(3), v_b(3), w_b(3), q(J), dq(J)].
        self.register_buffer('q0', torch.zeros(joints))
        # Slot 0 carries the body token, slot 1 the context token.
        self.pos = nn.Parameter(torch.zeros(1, self.n_joint_tokens + 2, self.d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            _PreLNBlock(self.d_model, n_heads, ff_mult, checkpoint)
            for _ in range(int(n_layers)))
        self.out_norm = nn.LayerNorm(self.d_model)
        out_dim = 2 * self.d_model if read == 'body_joints' else self.d_model
        self.out = nn.Linear(out_dim, self.prediction_dim)
        self.register_buffer('action_scale', torch.ones(joints))
        self.register_buffer('action_offset', torch.zeros(joints))
        if action_scale is not None:
            self.action_scale.copy_(action_scale.reshape(-1).float())
        if action_offset is not None:
            self.action_offset.copy_(action_offset.reshape(-1).float())
        # Raw action 0 holds the neutral pose, so here offset = -q0.
        self.q0.copy_(-self.action_offset / self.action_scale.clamp_min(1e-8))

    def proc(self, action):
        return action * self.action_scale + self.action_offset

    # The aligned frame is action = scale * (q* - offset);
    # ``Dynamics.proc`` writes ``* scale + offset``, so raw 0 holds q0 = -offset/scale.
    def proc_inv(self, action):
        return action / self.action_scale.clamp_min(1e-8) + self.q0.reshape(1, -1)

    def joint_features(self, rep, action):
        """(B, J, 3) raw joint features, shared by forward() and the norm refresh.

        [q - q0, dq, q* - q]: pose offset from neutral, joint velocity, and the
        remaining gap to the pose the action asks for.
        """
        start = rep.shape[-1] - 2 * self.joints                          # q block in rep
        joints = rep[..., start:start + self.joints]                     # (B, J)
        joint_vel = rep[..., start + self.joints:start + 2 * self.joints]
        target = self.proc_inv(action)
        return torch.stack((joints - self.q0.reshape(1, -1), joint_vel, target - joints), -1)

    def forward(self, rep, action, context):
        normed = self.state_norm(rep)
        body = self.body_proj(normed)                                   # (B, d)
        command = self.action_norm(self.proc(action))                    # (B, J)
        # Flatten the features per group, then normalise the whole stack at
        # once so a group's pose and velocity terms share one scale.
        pose = self.joint_features(rep, action)[..., self.group_index, :]
        pose = pose.reshape(pose.shape[0], self.n_tokens, 3 * self.group_size)
        pose = self.joint_norm(pose)
        command = command[..., self.group_index].reshape(
            command.shape[0], self.n_tokens, self.group_size)
        joint_in = torch.cat((pose, command), -1)                        # (B, G, 4*gs)
        joint_tokens = self.joint_proj(joint_in)                         # (B, G, d)
        ctx = self.ctx_proj(context).unsqueeze(1)                        # (B, 1, d)
        tokens = torch.cat((body.unsqueeze(1), ctx, joint_tokens), 1) + self.pos
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.out_norm(tokens)
        if self.read == 'body_joints':
            pooled = torch.cat((tokens[:, 0], tokens[:, 2:].mean(1)), -1)
        else:
            pooled = tokens.mean(1)
        return self.out(pooled)

    def compile_dynamic(self, mode=None):
        self.forward = torch.compile(self.forward, mode=mode, dynamic=False)
        return self
