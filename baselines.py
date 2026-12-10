"""
baselines.py -- baseline models + parameter matching. Run: python baselines.py
Every model has the same call:  model(x_seq, a_seq=None, return_ach=False)
and returns logits of shape (B, T, d_out).
"""
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as nnf

from ach_stp import AChSTPNet, count_params
from tasks import D_IN, D_OUT, IGNORE, make_recall_batch


class RNNBaseline(nn.Module):
    def __init__(self, d_in, h, d_out, kind):
        super().__init__()
        if kind == "lstm":
            self.core = nn.LSTM(d_in, h, batch_first=True)
        else:
            self.core = nn.RNN(d_in, h, nonlinearity="tanh", batch_first=True)
        self.readout = nn.Linear(h, d_out)

    def forward(self, x_seq, a_seq=None, return_ach=False):
        out, _ = self.core(x_seq)
        y = self.readout(out)
        return (y, None) if return_ach else y


class BackpropamineNet(nn.Module):
    """Plastic RNN: recurrent weight = w + alpha * Hebb. A learned signal m(t)
    (dopamine-like, in -1..1) gates how much Hebb changes. Hebb is clipped."""
    def __init__(self, d_in, n, d_out, g_rec=0.8):
        super().__init__()
        self.n = n
        self.W_in = nn.Linear(d_in, n)
        self.W = nn.Parameter(torch.randn(n, n) * g_rec / math.sqrt(n))
        self.alpha = nn.Parameter(torch.randn(n, n) * 0.01)
        self.eta = nn.Parameter(torch.tensor(0.1))
        self.h2m = nn.Linear(n, 1)
        self.readout = nn.Linear(n, d_out)

    def forward(self, x_seq, a_seq=None, return_ach=False):
        B, T, _ = x_seq.shape
        h = torch.zeros(B, self.n, device=x_seq.device)
        hebb = torch.zeros(B, self.n, self.n, device=x_seq.device)
        outs = []
        for t in range(T):
            rec = h @ self.W.T + torch.einsum("bij,bj->bi", hebb * self.alpha, h)
            h_new = torch.tanh(self.W_in(x_seq[:, t]) + rec)
            m = torch.tanh(self.h2m(h_new))                       # (B, 1)
            delta = h_new.unsqueeze(2) * h.unsqueeze(1)           # post x pre
            hebb = torch.clamp(hebb + self.eta * m.unsqueeze(-1) * delta, -1.0, 1.0)
            h = h_new
            outs.append(self.readout(h))
        y = torch.stack(outs, dim=1)
        return (y, None) if return_ach else y


ACH_CONFIGS = {
    "stpn":           dict(use_tm=False, gate_in=False, gate_rec=False, gate_write=False),
    "stp_no_ach":     dict(gate_in=False, gate_rec=False, gate_write=False),
    "ach_const":      dict(ach_mode="constant"),
    "ach_plast_only": dict(gate_in=False, gate_rec=False),
    "ach_rec_only":   dict(gate_in=False, gate_write=False),
    "ach_oracle":     dict(ach_mode="oracle"),
    "ach_full":       dict(),
    "ach_const1":     dict(ach_mode="constant", ach_const=1.0),
    "ach_no_tm":      dict(use_tm=False),
    "ach_c1_noin":    dict(ach_mode="constant", ach_const=1.0, gate_in=False),
    "ach_c1_norec":   dict(ach_mode="constant", ach_const=1.0, gate_rec=False),
    "ach_c1_nowrite": dict(ach_mode="constant", ach_const=1.0, gate_write=False),
}
ACH_CONFIGS.update({
    "init_win2": dict(gate_in=False, gate_rec=False, gate_write=False),
    "init_both": dict(gate_in=False, gate_rec=False, gate_write=False),
})
INIT_SCALE = {"init_win2": (2.0, 1.0, 1.0), "init_both": (2.0, 0.5, 0.5)}  # (W_in, W_rec, eta)
MODEL_NAMES = ["rnn", "lstm", "backpropamine"] + list(ACH_CONFIGS)


def build(name, d_in, d_out, size):
    if name in ("rnn", "lstm"):
        return RNNBaseline(d_in, size, d_out, name)
    if name == "backpropamine":
        return BackpropamineNet(d_in, size, d_out)
    net = AChSTPNet(d_in, size, d_out, **ACH_CONFIGS[name])
    if name in INIT_SCALE:
        import torch
        s_in, s_rec, s_eta = INIT_SCALE[name]
        with torch.no_grad():
            net.cell.W_in.weight.mul_(s_in)
            net.cell.W_in.bias.mul_(s_in)
            net.cell.W_rec.mul_(s_rec)
            net.cell.eta.mul_(s_eta)
    return net


def match_size(name, d_in, d_out, target, lo=8, hi=200):
    """Hidden size whose parameter count is closest to target."""
    best = None
    for s in range(lo, hi + 1):
        p = count_params(build(name, d_in, d_out, s))
        if best is None or abs(p - target) < abs(best[1] - target):
            best = (s, p)
        if p > 1.5 * target:
            break
    return best


if __name__ == "__main__":
    torch.manual_seed(0)
    N_ACH = 64
    target = count_params(build("ach_full", D_IN, D_OUT, N_ACH))
    print(f"target parameter count (ach_full, n={N_ACH}): {target}\n")

    sizes = {}
    for name in MODEL_NAMES:
        sizes[name] = N_ACH if name in ACH_CONFIGS else match_size(name, D_IN, D_OUT, target)[0]

    x, y, cue = make_recall_batch(64, K=4, D=6)
    print(f"{'model':16s}{'size':>6s}{'params':>9s}{'vs target':>11s}{'loss0':>8s}{'sec/step':>10s}")
    for name in MODEL_NAMES:
        m = build(name, D_IN, D_OUT, sizes[name])
        p = count_params(m)
        times = []
        for _ in range(3):
            m.zero_grad()
            t0 = time.time()
            logits = m(x, a_seq=cue)
            loss = nnf.cross_entropy(logits.reshape(-1, D_OUT), y.reshape(-1),
                                     ignore_index=IGNORE)
            loss.backward()
            times.append(time.time() - t0)
        notes = ""
        if abs(p / target - 1) > 0.10:
            notes += "  <-- outside +-10%"
        if not torch.isfinite(logits).all():
            notes += "  NON-FINITE"
        print(f"{name:16s}{sizes[name]:6d}{p:9d}{100 * (p / target - 1):+10.1f}%"
              f"{loss.item():8.2f}{min(times):10.2f}{notes}")
    print("\n(untrained loss should be near ln(8) = 2.08)")