"""Benchmark the critic minibatch loop and a stand-in for imagined_step.

    /workspace/isaaclab/.venv/bin/python tests/bench_critic.py --batch 2048 --horizon 64
"""
import argparse
import time

import torch
from torch import nn

from booster_train.tasks.manager_based.supermimic_aligned.models import Critic, mlp


def bench(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=2048)
    parser.add_argument('--horizon', type=int, default=64)
    parser.add_argument('--joints', type=int, default=22)
    parser.add_argument('--context', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--minibatches', type=int, default=4)
    args = parser.parse_args()

    device = 'cuda'
    B, H, J = args.batch, args.horizon, args.joints
    goal_dim = 10 * (6 + 3 * J)
    feature_dim = (10 + 2 * J) + goal_dim + args.context

    critic = Critic(feature_dim, [256, 128]).to(device)
    opt = torch.optim.Adam(critic.parameters(), lr=2e-4)
    features = torch.randn(H, B, feature_dim, device=device)
    returns = torch.randn(H * B, device=device)
    is_w = torch.ones(H * B, device=device)
    flat = features.flatten(0, 1)

    def critic_loop():
        usable = (returns.shape[0] // args.minibatches) * args.minibatches
        order = torch.randperm(usable, device=device)
        splits = order.view(args.minibatches, -1)
        critic.requires_grad_(True)
        for _ in range(args.epochs):
            for index in splits:
                opt.zero_grad(set_to_none=True)
                err = (critic(flat[index]) - returns[index]).square()
                ((err * is_w[index]).mean()).backward()
                opt.step()

    t = bench(critic_loop, iters=5)
    print(f'critic {args.epochs}x{args.minibatches} steps : {t * 1e3:7.2f} ms')

    # Stand-in for one imagined_step tick: a 3x2048 dynamics MLP + LayerNorm.
    dyn = mlp((10 + 2 * J) + J + args.context, [2048, 2048, 2048], 6 + J).to(device)
    rep = torch.randn(B, 10 + 2 * J, device=device, requires_grad=True)
    act = torch.randn(B, J, device=device)
    ctx = torch.randn(B, args.context, device=device)

    def dyn_tick():
        out = dyn(torch.cat((rep, act, ctx), -1))
        return out.sum()

    t_dyn = bench(dyn_tick)
    print(f'dynamics fwd x{H}     : {t_dyn * 1e3:7.2f} ms x{H} = {t_dyn * H:6.2f} s')

    def dyn_bwd():
        out = dyn(torch.cat((rep, act, ctx), -1))
        out.sum().backward(retain_graph=True)
        rep.grad = None

    t_bwd = bench(dyn_bwd)
    print(f'dynamics fwd+bwd x{H} : {t_bwd * 1e3:7.2f} ms x{H} = {t_bwd * H:6.2f} s')


if __name__ == '__main__':
    main()
