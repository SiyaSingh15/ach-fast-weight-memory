"""
analyze.py -- what does the trained ACh model actually do?
Usage: python analyze.py [checkpoint]
"""
import os
import sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baselines import build
from tasks import D_IN, D_OUT, IGNORE, K_MAX, D_MAX, make_recall_batch

ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/recall_ach_full_s0.pt"
model = build("ach_full", D_IN, D_OUT, 64)
model.load_state_dict(torch.load(ckpt))
model.eval()
cell = model.cell


@torch.no_grad()
def run(x, lesion="none"):
    B, T, _ = x.shape
    orig = cell.compute_ach
    old_mode, old_const = cell.ach_mode, cell.ach_const
    if lesion.startswith("ach_const"):
        cell.ach_mode, cell.ach_const = "constant", float(lesion.split("=")[1])
    elif lesion == "ach_flipped":
        cell.compute_ach = lambda xt, h, ao: 1.0 - orig(xt, h, ao)
    try:
        state = cell.init_state(B, x.device)
        outs, acts = [], []
        for t in range(T):
            h, state, a = cell(x[:, t], state)
            hh, u, xr, fw = state
            if lesion == "zero_fast":
                fw = torch.zeros_like(fw)
            if lesion == "reset_tm":
                u = cell.U.unsqueeze(0).expand_as(u)
                xr = torch.ones_like(xr)
            state = (hh, u, xr, fw)
            outs.append(model.readout(h))
            acts.append(a)
    finally:
        cell.compute_ach, cell.ach_mode, cell.ach_const = orig, old_mode, old_const
    return torch.stack(outs, 1), torch.stack(acts, 1).squeeze(-1)


def acc(logits, y):
    m = y != IGNORE
    return (logits.argmax(-1)[m] == y[m]).float().mean().item()


g = torch.Generator().manual_seed(99)
conds = {"K=3,D=6": make_recall_batch(500, 3, 6, gen=g),
         "K=6,D=12": make_recall_batch(500, 6, 12, gen=g)}
lesions = ["none", "zero_fast", "reset_tm", "ach_const=0.5",
           "ach_const=1.0", "ach_const=0.0", "ach_flipped"]

print(f"checkpoint: {ckpt}   (chance = 0.125)\n")
print(f"{'lesion':16s}" + "".join(f"{c:>12s}" for c in conds))
for les in lesions:
    row = [acc(run(x, les)[0], y) for x, y, _ in conds.values()]
    print(f"{les:16s}" + "".join(f"{r:12.2f}" for r in row))

# learned ACh over time, K=3, D=6
x, y, _ = conds["K=3,D=6"]
_, a = run(x)
a_mean = a.mean(0)
t0 = 2 * (K_MAX - 3) + (D_MAX - 6)
phases = {
    "blank (before pairs)": list(range(0, t0)),
    "key steps": [t0 + 2 * p for p in range(3)],
    "value steps": [t0 + 2 * p + 1 for p in range(3)],
    "noise steps": list(range(t0 + 6, t0 + 12)),
    "query step": [t0 + 12],
    "answer steps": [t0 + 13, t0 + 14],
}
print("\nmean learned ACh by phase (K=3, D=6):")
for name, idx in phases.items():
    print(f"  {name:22s} {a_mean[idx].mean().item():.2f}")

os.makedirs("results", exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(a_mean.numpy(), marker="o")
ax.axvspan(t0 - 0.5, t0 + 5.5, alpha=0.15, label="pairs")
ax.axvspan(t0 + 5.5, t0 + 11.5, alpha=0.15, color="gray", label="noise")
ax.axvspan(t0 + 11.5, t0 + 14.5, alpha=0.15, color="green", label="query + answer")
ax.set_xlabel("time step")
ax.set_ylabel("learned ACh")
ax.set_ylim(0, 1)
ax.legend()
fig.tight_layout()
fig.savefig("results/ach_trace.png", dpi=150)
print("\nsaved results/ach_trace.png")