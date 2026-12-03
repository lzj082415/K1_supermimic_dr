"""Micro-benchmark the pieces of improve_with_cap that scale with horizon.

    /workspace/isaaclab/.venv/bin/python tests/bench_improve.py --batch 2048 --horizon 64
"""
import argparse
import time

import torch

from booster_train.tasks.manager_based.supermimic_aligned.models import Actor


def bench(fn, iters=20, warmup=5):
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
    parser.add_argument('--goal_frames', type=int, default=10)
    args = parser.parse_args()

    device = 'cuda'
    B, H, J = args.batch, args.horizon, args.joints
    hidden = [2048, 1024, 512, 256]
    goal_dim = args.goal_frames * (6 + 3 * J)
    actor = Actor(J, goal_dim, 32, hidden, stochastic=False).to(device).eval()

    history = torch.randn(B, 1, 6 + 3 * J, device=device)
    goal = torch.randn(B, goal_dim, device=device)
    grads = [torch.randn(B, J, device=device) * 1e-3 for _ in range(H)]
    scale = torch.ones(B, device=device)

    print(f'batch={B} horizon={H}')

    t_fwd = bench(lambda: actor(history, goal))
    print(f'actor forward      : {t_fwd * 1e3:7.2f} ms  x{H} = {t_fwd * H:6.2f} s')

    def second_pass():
        actor.zero_grad(set_to_none=True)
        for t in range(H):
            a = actor(history, goal)
            per = -(scale[:, None] * grads[t] * a).sum(-1)
            per.mean().backward()

    t_sp = bench(second_pass, iters=5)
    print(f'second pass (H bwd): {t_sp * 1e3:7.2f} ms')

    def combined():
        actor.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        for t in range(H):
            a = actor(history, goal)
            per = -(scale[:, None] * grads[t] * a).sum(-1)
            loss = loss + per.mean()
        loss.backward()

    t_cb = bench(combined, iters=5)
    print(f'single backward    : {t_cb * 1e3:7.2f} ms  ({t_sp / t_cb:.2f}x faster)')

    table = torch.randn(2000, goal_dim, device=device)
    index = torch.randint(0, 2000, (B, args.goal_frames), device=device)

    t_goal = bench(lambda: table[index].reshape(B, -1))
    print(f'goal lookup        : {t_goal * 1e3:7.2f} ms  x{H} = {t_goal * H:6.2f} s')

    history1 = history[:, 0]
    def norm_gelu():
        return actor.decoder(torch.cat((torch.randn(B, 32, device=device), history1), -1))
    t_dec = bench(norm_gelu)
    print(f'decoder trunk only : {t_dec * 1e3:7.2f} ms  x{H} = {t_dec * H:6.2f} s')


if __name__ == '__main__':
    main()
