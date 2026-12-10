"""
train.py -- train models on a memory task, log curves, evaluate on held-out grids.
Pilot:  python train.py --task recall --models rnn lstm stpn ach_full --seeds 0 --steps 1500
Use --tag NAME to write to separate result files (needed when running jobs in parallel).
"""
import argparse
import csv
import os
import time
import torch
import torch.nn.functional as nnf

from baselines import build, MODEL_NAMES, ACH_CONFIGS, match_size
from ach_stp import count_params
from tasks import (D_IN, D_OUT, IGNORE, K_MAX, D_MAX,
                   make_recall_batch, make_overwrite_batch)


def sample_batch(task, batch, gen, frac):
    """frac in [0,1] = share of the full difficulty range that is available."""
    if task == "recall":
        K = 1 + int(torch.randint(0, 1 + round(frac * (K_MAX - 1)), (1,), generator=gen))
        D = int(torch.randint(0, 1 + round(frac * D_MAX), (1,), generator=gen))
        return make_recall_batch(batch, K, D, gen=gen)
    r = 1 + int(torch.randint(0, 1 + round(frac * 3), (1,), generator=gen))
    return make_overwrite_batch(batch, r, gen=gen)


def make_eval_sets(task, n=500):
    g = torch.Generator().manual_seed(2024)          # same test episodes for everyone
    sets = {}
    if task == "recall":
        for K in range(1, K_MAX + 1):
            sets[("load", K)] = make_recall_batch(n, K, 6, gen=g)
        for D in (0, 3, 6, 9, 12):
            sets[("delay", D)] = make_recall_batch(n, 3, D, gen=g)
    else:
        for r in range(1, 5):
            sets[("overwrite", r)] = make_overwrite_batch(n, r, gen=g)
    return sets


@torch.no_grad()
def accuracy(model, x, y, cue):
    logits = model(x, a_seq=cue)
    mask = y != IGNORE
    return (logits.argmax(-1)[mask] == y[mask]).float().mean().item()


def open_csv(path, header):
    new = not os.path.exists(path)
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(header)
    return f, w


def train_one(args, name, seed, sizes, eval_sets, quick, log_w, log_f):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)  # same batches for every model
    model = build(name, D_IN, D_OUT, sizes[name])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        frac = 1.0 if args.no_curriculum else min(1.0, step / (0.5 * args.steps))
        x, y, cue = sample_batch(args.task, args.batch, gen, frac)
        logits = model(x, a_seq=cue)
        loss = nnf.cross_entropy(logits.reshape(-1, D_OUT), y.reshape(-1),
                                 ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            acc = accuracy(model, *eval_sets[quick])
            log_w.writerow([args.task, name, seed, step, f"{loss.item():.4f}",
                            f"{acc:.4f}", f"{time.time() - t0:.0f}"])
            log_f.flush()
            print(f"[{name} s{seed}] step {step:5d}  loss {loss.item():.3f}  "
                  f"acc({quick[0]}={quick[1]}) {acc:.3f}  {time.time() - t0:.0f}s",
                  flush=True)
    return model


def final_eval(model, task, name, seed, eval_sets, fin_w, fin_f):
    out = {}
    for (kind, level), (x, y, cue) in eval_sets.items():
        acc = accuracy(model, x, y, cue)
        fin_w.writerow([task, name, seed, kind, level, f"{acc:.4f}"])
        out.setdefault(kind, []).append(f"{level}:{acc:.2f}")
    fin_f.flush()
    for kind, items in out.items():
        print(f"    {kind:9s} " + "  ".join(items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["recall", "overwrite"], default="recall")
    ap.add_argument("--models", nargs="+", default=["lstm", "ach_full"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--no_curriculum", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    for m in args.models:
        assert m in MODEL_NAMES, f"unknown model {m}; choose from {MODEL_NAMES}"
    if args.threads:
        torch.set_num_threads(args.threads)

    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    target = count_params(build("ach_full", D_IN, D_OUT, 64))
    sizes = {m: (64 if m in ACH_CONFIGS else match_size(m, D_IN, D_OUT, target)[0])
             for m in args.models}
    eval_sets = make_eval_sets(args.task)
    quick = ("load", 3) if args.task == "recall" else ("overwrite", 3)

    sfx = f"_{args.tag}" if args.tag else ""
    log_f, log_w = open_csv(f"results/log_{args.task}{sfx}.csv",
                            ["task", "model", "seed", "step", "loss", "eval_acc", "seconds"])
    fin_f, fin_w = open_csv(f"results/final_{args.task}{sfx}.csv",
                            ["task", "model", "seed", "kind", "level", "acc"])
    for seed in args.seeds:
        for name in args.models:
            print(f"\n=== {args.task} | {name} (size {sizes[name]}) | seed {seed} ===")
            model = train_one(args, name, seed, sizes, eval_sets, quick, log_w, log_f)
            final_eval(model, args.task, name, seed, eval_sets, fin_w, fin_f)
            torch.save(model.state_dict(), f"checkpoints/{args.task}_{name}_s{seed}{sfx}.pt")
    log_f.close()
    fin_f.close()
    print("\ndone. results are in the results folder")


if __name__ == "__main__":
    main()