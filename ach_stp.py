"""
ach_stp.py
Recurrent network with short-term synaptic plasticity (STP) and a learned
acetylcholine-like signal that switches it between encoding and recall.
Run from the project folder:  python ach_stp.py   (runs the self-tests)
"""
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as nnf


def logit(p):
    return math.log(p / (1.0 - p))


def inv_softplus(y):
    return math.log(math.expm1(y))


def tm_step(r, u, x, U, tau_f, tau_d):
    """One step of rate-based Tsodyks-Markram synaptic dynamics.
    r : presynaptic activity in [0, 1]
    u : release probability (rises with activity = facilitation)
    x : fraction of vesicles available (falls with activity = depletion)
    """
    x_new = x + (1.0 - x) / tau_d - u * x * r
    u_new = u + (U - u) / tau_f + U * (1.0 - u) * r
    return u_new.clamp(0.0, 1.0), x_new.clamp(0.0, 1.0)


class AChSTPCell(nn.Module):
    def __init__(self, d_in, n, use_tm=True, use_fast=True,
                 ach_mode="learned", ach_const=0.5,
                 gate_in=True, gate_rec=True, gate_write=True,
                 tau_d0=15.0, tau_f0=30.0, U0=0.2, lam0=0.95, g_rec=0.8):
        super().__init__()
        self.n = n
        self.use_tm, self.use_fast = use_tm, use_fast
        self.gate_in, self.gate_rec = gate_in, gate_rec
        self.gate_write = gate_write and use_fast
        self.ach_const = ach_const
        needs_gate = self.gate_in or self.gate_rec or self.gate_write
        self.ach_mode = ach_mode if needs_gate else "constant"

        # ordinary weights
        self.W_in = nn.Linear(d_in, n)
        self.W_rec = nn.Parameter(torch.randn(n, n) * g_rec / math.sqrt(n))

        # the ACh signal, and how strongly it acts (only built if used)
        self.ach_head = nn.Linear(n + d_in, 1) if self.ach_mode == "learned" else None
        self.raw_boost = nn.Parameter(torch.tensor(inv_softplus(1.0))) if self.gate_in else None
        self.raw_sup = nn.Parameter(torch.tensor(0.0)) if self.gate_rec else None

        # per-neuron transmitter dynamics (small noise = heterogeneous synapses)
        if use_tm:
            self.raw_U = nn.Parameter(logit((U0 - 0.05) / 0.9) + 0.3 * torch.randn(n))
            self.raw_td = nn.Parameter(inv_softplus(tau_d0 - 1.0) + 0.3 * torch.randn(n))
            self.raw_tf = nn.Parameter(inv_softplus(tau_f0 - 1.0) + 0.3 * torch.randn(n))

        # per-synapse fast Hebbian weights: decay (lam) and learning rate (eta)
        if use_fast:
            self.lam_raw = nn.Parameter(logit(lam0) + 0.2 * torch.randn(n, n))
            self.eta = nn.Parameter(torch.full((n, n), 0.5 / n))

    @property
    def U(self):
        return 0.05 + 0.9 * torch.sigmoid(self.raw_U)

    @property
    def tau_d(self):
        return 1.0 + nnf.softplus(self.raw_td)

    @property
    def tau_f(self):
        return 1.0 + nnf.softplus(self.raw_tf)

    def init_state(self, batch, device):
        h = torch.zeros(batch, self.n, device=device)
        if self.use_tm:
            u = self.U.unsqueeze(0).expand(batch, -1)
            x = torch.ones(batch, self.n, device=device)
        else:
            u = x = None
        fw = torch.zeros(batch, self.n, self.n, device=device) if self.use_fast else None
        return h, u, x, fw

    def compute_ach(self, x_t, h, a_override):
        if self.ach_mode == "oracle":
            if a_override is None:
                raise ValueError("ach_mode='oracle' needs a_seq")
            return a_override
        if self.ach_mode == "constant":
            return torch.full((x_t.shape[0], 1), self.ach_const, device=x_t.device)
        return torch.sigmoid(self.ach_head(torch.cat([h, x_t], dim=-1)))

    def forward(self, x_t, state, a_override=None):
        h, u, x, fw = state
        a = self.compute_ach(x_t, h, a_override)              # (B, 1)

        # what ACh does (Hasselmo): boost input, suppress recurrence, allow writing
        in_gain, rec_gain, write = 1.0, 1.0, 1.0
        if self.gate_in:
            in_gain = 1.0 + nnf.softplus(self.raw_boost) * a
        if self.gate_rec:
            rec_gain = 1.0 - torch.sigmoid(self.raw_sup) * a
        if self.gate_write:
            write = a.unsqueeze(-1)                           # (B, 1, 1)

        # presynaptic output actually released = activity x u x x (rescaled by U)
        s = h * u * x / self.U if self.use_tm else h
        rec = s @ self.W_rec.T
        if self.use_fast:
            rec = rec + torch.einsum("bij,bj->bi", fw, s)

        h_new = torch.tanh(in_gain * self.W_in(x_t) + rec_gain * rec)

        if self.use_tm:
            u, x = tm_step(h_new.abs(), u, x, self.U, self.tau_f, self.tau_d)
        if self.use_fast:
            lam = torch.sigmoid(self.lam_raw)
            hebb = h_new.unsqueeze(2) * s.unsqueeze(1)        # (B, n, n)
            fw = lam * fw + write * self.eta * hebb
        return h_new, (h_new, u, x, fw), a


class AChSTPNet(nn.Module):
    def __init__(self, d_in, n, d_out, **cell_kwargs):
        super().__init__()
        self.cell = AChSTPCell(d_in, n, **cell_kwargs)
        self.readout = nn.Linear(n, d_out)

    def forward(self, x_seq, a_seq=None, return_ach=False):
        B, T, _ = x_seq.shape
        state = self.cell.init_state(B, x_seq.device)
        outs, acts = [], []
        for t in range(T):
            a_o = None if a_seq is None else a_seq[:, t]
            h, state, a = self.cell(x_seq[:, t], state, a_o)
            outs.append(self.readout(h))
            acts.append(a)
        y = torch.stack(outs, dim=1)                          # (B, T, d_out)
        if return_ach:
            return y, torch.stack(acts, dim=1).squeeze(-1)    # (B, T)
        return y


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _self_test():
    torch.manual_seed(0)

    print("--- Test 1: synapse dynamics (one neuron) ---")
    U, tau_f, tau_d = torch.tensor([0.2]), torch.tensor([30.0]), torch.tensor([15.0])
    u, x = U.clone(), torch.ones(1)
    hist = []
    for t in range(90):
        r = torch.tensor([0.8]) if t < 30 else torch.tensor([0.0])
        u, x = tm_step(r, u, x, U, tau_f, tau_d)
        hist.append((u.item(), x.item()))
    print("rest              : u=0.20 x=1.00 release(u*x)=0.20")
    for label, t in (("end of activity   ", 29), ("after 60 silent   ", 89)):
        u_, x_ = hist[t]
        print(f"{label}: u={u_:.2f} x={x_:.2f} release(u*x)={u_ * x_:.2f}")

    print("--- Test 2: shapes and state bounds ---")
    B, T, D, N, O = 8, 20, 4, 32, 3
    net = AChSTPNet(D, N, O)
    xs = torch.randn(B, T, D)
    with torch.no_grad():
        y, a = net(xs, return_ach=True)
        print("output", tuple(y.shape), "| ACh trace", tuple(a.shape),
              f"| ACh range {a.min():.2f}-{a.max():.2f}")
        state = net.cell.init_state(B, xs.device)
        for t in range(T):
            _, state, _ = net.cell(xs[:, t], state)
        h, u, x, fw = state
        print(f"u in [{u.min():.2f}, {u.max():.2f}]  x in [{x.min():.2f}, {x.max():.2f}]"
              f"  max |fast weight| {fw.abs().max():.3f}")

    print("--- Test 3: gradients reach every parameter ---")
    net.zero_grad()
    net(xs).pow(2).mean().backward()
    missing = [k for k, p in net.named_parameters()
               if p.grad is None or p.grad.abs().sum() == 0]
    print("parameters with no gradient:", missing if missing else "none")

    print("--- Test 4: every model variant runs ---")
    variants = {
        "full: learned ACh, 3 gates": {},
        "STPN-like: no ACh": dict(gate_in=False, gate_rec=False, gate_write=False),
        "ACh fixed at 0.5": dict(ach_mode="constant"),
        "ACh gates plasticity only": dict(gate_in=False, gate_rec=False),
        "ACh gates recurrence only": dict(gate_in=False, gate_write=False),
        "ACh oracle (given cue)": dict(ach_mode="oracle"),
        "no depletion (no TM)": dict(use_tm=False),
        "no fast weights (TM only)": dict(use_fast=False),
    }
    for name, kw in variants.items():
        m = AChSTPNet(D, N, O, **kw)
        a_seq = torch.rand(B, T, 1) if kw.get("ach_mode") == "oracle" else None
        t0 = time.time()
        yy = m(xs, a_seq=a_seq)
        yy.pow(2).mean().backward()
        print(f"{name:30s} params={count_params(m):5d}  "
              f"finite={bool(torch.isfinite(yy).all())}  {time.time() - t0:.2f}s")


if __name__ == "__main__":
    _self_test()