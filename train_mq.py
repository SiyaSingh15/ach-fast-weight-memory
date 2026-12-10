"""
train_mq.py -- multi-query recall: does the memory survive being read?
K pairs, D noise steps, then Q=3 queries in a row (query step + 2 answer steps each).
Per-query accuracy shows whether answering damages later answers.
"""
import argparse
import csv
import os
import time
import torch
import torch.nn.functional as nnf

from baselines import build
from tasks import (D_IN, D_OUT, IGNORE, K_MAX, D_MAX, N_KEY, N_VAL, N_NOISE,
                   KEY0, VAL0, NOISE0, QF)

Q = 3
T = 2 * K_MAX + D_MAX + 3 * Q
SIZES = {"rnn": 106, "lstm": 49, "backpropamine": 78}


def make_mq_batch(batch, K, D, gen=None):
    assert Q <= K <= K_MAX and 0 <= D <= D_MAX
    x = torch.zeros(batch, T, D_IN)
    y = torch.full((batch, T), IGNORE, dtype=torch.long)
    cue = torch.zeros(batch, T, 1)
    ar = torch.arange(batch)
    keys = torch.rand(batch, N_KEY, generator=gen).argsort(dim=1)[:, :K]
    vals = torch.randint(0, N_VAL, (batch, K), generator=gen)
    t0 = 2 * (K_MAX - K) + (D_MAX - D)
    for p in range(K):
        x[ar, t0 + 2 * p, KEY0 + keys[:, p]] = 1.0
        x[ar, t0 + 2 * p + 1, VAL0 + vals[:, p]] = 1.0
        cue[:, t0 + 2 * p: t0 + 2 * p + 2] = 1.0
    for j in range(D):
        nz = torch.randint(0, N_NOISE, (batch,), generator=gen)
        x[ar, t0 + 2 * K + j, NOISE0 + nz] = 1.0
    tq0 = t0 + 2 * K + D
    order = torch.rand(batch, K, generator=gen).argsort(dim=1)[:, :Q]
    for j in range(Q):
        tq = tq0 + 3 * j
        x[ar, tq, KEY0 + keys[ar, order[:, j]]] = 1.0
        x[:, tq, QF] = 1.0
        y[:, tq + 1: tq + 3] = vals[ar, order[:, j]].unsqueeze(1)
    return x, y, cue


def sample_train(batch, gen, frac):
    K = Q + int(torch.randint(0, 1 + round(frac * (K_MAX - Q)), (1,), generator=gen))
    D = int(torch.randint(0, 1 + round(frac * D_MAX), (1,), generator=gen))
    return make_mq_batch(batch, K, D, gen=gen)


@torch.no_grad()
def per_query_acc(model, x, y, cue):
    model.eval()
    pred = model(x, a_seq=cue).argmax(-1)
    model.train()
    ok = (pred == y).float()
    idx = (y[0] != IGNORE).nonzero().squeeze(1)
    return [ok[:, idx[2 * j: 2 * j + 2]].mean().item() for j in range(Q)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="mq")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    g = torch.Generator().manual_seed(2024)
    evals = {(4, 6): make_mq_batch(500, 4, 6, gen=g),
             (6, 12): make_mq_batch(500, 6, 12, gen=g)}

    fh = open(f"results/mq_{args.tag}.csv", "w", newline="")
    w = csv.writer(fh)
    w.writerow(["model", "seed", "K", "D", "query", "acc"])

    for seed in args.seeds:
        for name in args.models:
            print(f"\n=== multiquery | {name} | seed {seed} ===")
            torch.manual_seed(seed)
            model = build(name, D_IN, D_OUT, SIZES.get(name, 64))
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            gen = torch.Generator().manual_seed(1000 + seed)
            t_start = time.time()
            for step in range(1, args.steps + 1):
                frac = min(1.0, step / (0.5 * args.steps))
                x, y, cue = sample_train(args.batch, gen, frac)
                logits = model(x, a_seq=cue)
                loss = nnf.cross_entropy(logits.reshape(-1, D_OUT), y.reshape(-1),
                                         ignore_index=IGNORE)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step % args.eval_every == 0:
                    a = per_query_acc(model, *evals[(4, 6)])
                    print(f"[{name} s{seed}] step {step:5d}  loss {loss.item():.3f}  "
                          f"q1/q2/q3 (K=4,D=6): {a[0]:.2f} {a[1]:.2f} {a[2]:.2f}  "
                          f"{time.time() - t_start:.0f}s", flush=True)
            for (K, D), (x, y, cue) in evals.items():
                a = per_query_acc(model, x, y, cue)
                print(f"    K={K} D={D}   q1 {a[0]:.2f}   q2 {a[1]:.2f}   q3 {a[2]:.2f}")
                for j in range(Q):
                    w.writerow([name, seed, K, D, j + 1, f"{a[j]:.4f}"])
            fh.flush()
            torch.save(model.state_dict(), f"checkpoints/mq_{name}_s{seed}_{args.tag}.pt")
    fh.close()
    print("\ndone. results/mq_" + args.tag + ".csv")


if __name__ == "__main__":
    main()
