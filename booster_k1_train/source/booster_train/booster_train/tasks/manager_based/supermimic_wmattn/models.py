"""One-step world model whose state/action interaction is a 2-token attention block.

The aligned world model is a plain MLP on the concatenation

    [norm(rep) | norm(proc(a)) | context]  ->  [dv(3), dw(3), dq(J)]

which merges the state and the command before any interaction happens.  This
module keeps the *contract* identical -- same forward(rep, action, context),
same prediction, same single-step integration -- and replaces only the mixing:

    x_s = Linear_s(norm(rep))                    state token
    x_a = Linear_a(norm(proc(a)) | context)      command token
    X   = stack([x_s, x_a], dim=1)               (B, 2, d)
    X   = X + PosEmb
    H   = X + MHA(LN(X), LN(X), LN(X))           one Pre-LN self-attention
    H   = H + FFN(LN(H))
    dv, dw, dq = Linear_out(LN(H[:, 0]))         read the state token

Sequence length is 2 for every rollout step, so the cost stays in the MLP's
class and ``torch.compile`` sees one static shape: ``fit_world``'s open-loop
window and ``improve``'s imagined horizon both call this function unchanged,
step by step, and the gradient still flows through the whole horizon.
"""
import torch
from torch import nn

from booster_train.tasks.manager_based.supermimic_aligned.models import RunningNorm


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
