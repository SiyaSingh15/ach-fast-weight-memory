"""
tasks.py -- two memory tasks with interference. Run: python tasks.py
Each batch function returns (x, y, cue):
  x   (B, T, D_IN)  inputs
  y   (B, T)        target class at answer steps, IGNORE elsewhere
  cue (B, T, 1)     oracle ACh: 1 while pairs are being stored, else 0
"""
import torch

N_KEY, N_VAL, N_NOISE, N_ANSWER = 8, 8, 4, 2
KEY0, VAL0 = 0, N_KEY
NOISE0 = N_KEY + N_VAL
QF = N_KEY + N_VAL + N_NOISE            # query-flag channel
D_IN, D_OUT = QF + 1, N_VAL
IGNORE = -100
K_MAX, D_MAX, P_OVERWRITE = 6, 12, 6


def make_recall_batch(batch, K, D, gen=None):
    """K pairs, then D noise steps, then query. Leading blanks keep T fixed."""
    assert 1 <= K <= K_MAX and 0 <= D <= D_MAX
    T = 2 * K_MAX + D_MAX + 1 + N_ANSWER
    x = torch.zeros(batch, T, D_IN)
    y = torch.full((batch, T), IGNORE, dtype=torch.long)
    cue = torch.zeros(batch, T, 1)
    ar = torch.arange(batch)
    keys = torch.rand(batch, N_KEY, generator=gen).argsort(dim=1)[:, :K]  # distinct
    vals = torch.randint(0, N_VAL, (batch, K), generator=gen)
    t0 = 2 * (K_MAX - K) + (D_MAX - D)
    for p in range(K):
        x[ar, t0 + 2 * p, KEY0 + keys[:, p]] = 1.0
        x[ar, t0 + 2 * p + 1, VAL0 + vals[:, p]] = 1.0
        cue[:, t0 + 2 * p: t0 + 2 * p + 2] = 1.0
    for j in range(D):
        nz = torch.randint(0, N_NOISE, (batch,), generator=gen)
        x[ar, t0 + 2 * K + j, NOISE0 + nz] = 1.0
    tq = t0 + 2 * K + D
    qi = torch.randint(0, K, (batch,), generator=gen)
    x[ar, tq, KEY0 + keys[ar, qi]] = 1.0
    x[:, tq, QF] = 1.0
    y[:, tq + 1: tq + 1 + N_ANSWER] = vals[ar, qi].unsqueeze(1)
    return x, y, cue


def make_overwrite_batch(batch, n_repeat, P=P_OVERWRITE, gen=None):
    """P pairs; the queried key appears n_repeat times with changing values."""
    assert 1 <= n_repeat <= P
    T = 2 * P + 1 + N_ANSWER
    x = torch.zeros(batch, T, D_IN)
    y = torch.full((batch, T), IGNORE, dtype=torch.long)
    cue = torch.zeros(batch, T, 1)
    ar = torch.arange(batch)
    kq = torch.randint(0, N_KEY, (batch,), generator=gen)
    other = torch.randint(0, N_KEY - 1, (batch, P), generator=gen)
    other = other + (other >= kq.unsqueeze(1)).long()          # never equals kq
    pos = torch.rand(batch, P, generator=gen).argsort(dim=1)[:, :n_repeat]
    pos = pos.sort(dim=1).values                               # slots of kq, in time order
    keys = other.scatter(1, pos, kq.unsqueeze(1).expand(-1, n_repeat))
    first = torch.randint(0, N_VAL, (batch, 1), generator=gen)
    steps = torch.randint(1, N_VAL, (batch, n_repeat - 1), generator=gen)
    chain = torch.cat([first, (first + steps.cumsum(dim=1)) % N_VAL], dim=1)  # consecutive values differ
    vals = torch.randint(0, N_VAL, (batch, P), generator=gen).scatter(1, pos, chain)
    for p in range(P):
        x[ar, 2 * p, KEY0 + keys[:, p]] = 1.0
        x[ar, 2 * p + 1, VAL0 + vals[:, p]] = 1.0
    cue[:, : 2 * P] = 1.0
    tq = 2 * P
    x[ar, tq, KEY0 + kq] = 1.0
    x[:, tq, QF] = 1.0
    y[:, tq + 1: tq + 1 + N_ANSWER] = chain[:, -1:].expand(-1, N_ANSWER)
    return x, y, cue


def sample_train_batch(task, batch, gen=None):
    """Training batches mix difficulty levels (one level per batch)."""
    if task == "recall":
        K = int(torch.randint(1, K_MAX + 1, (1,), generator=gen))
        D = int(torch.randint(0, D_MAX + 1, (1,), generator=gen))
        return make_recall_batch(batch, K, D, gen=gen)
    n_rep = int(torch.randint(1, 5, (1,), generator=gen))
    return make_overwrite_batch(batch, n_rep, gen=gen)


# ---------------- checks ----------------
def describe(x, y, b=0):
    """Episode as text. Kn=key, Vn=value, ~=noise, ?Kn=query, ->Vn=answer step."""
    out = []
    for t in range(x.shape[1]):
        v = x[b, t]
        if v[QF] > 0:
            out.append(f"?K{int(v[:N_KEY].argmax())}")
        elif v[:N_KEY].sum() > 0:
            out.append(f"K{int(v[:N_KEY].argmax())}")
        elif v[VAL0:VAL0 + N_VAL].sum() > 0:
            out.append(f"V{int(v[VAL0:VAL0 + N_VAL].argmax())}")
        elif v[NOISE0:QF].sum() > 0:
            out.append("~")
        elif y[b, t] != IGNORE:
            out.append(f"->V{int(y[b, t])}")
        else:
            out.append(".")
    return " ".join(out)


def rule_solver_accuracy(x, y, policy="last"):
    """A perfect-memory reader. policy 'last' = newest value wins, 'first' = oldest wins."""
    ok = 0
    for b in range(x.shape[0]):
        mem, cur_key, pred = {}, None, None
        for t in range(x.shape[1]):
            v = x[b, t]
            if v[QF] > 0:
                pred = mem[int(v[:N_KEY].argmax())]
                break
            if v[:N_KEY].sum() > 0:
                cur_key = int(v[:N_KEY].argmax())
            elif v[VAL0:VAL0 + N_VAL].sum() > 0:
                if policy == "last" or cur_key not in mem:
                    mem[cur_key] = int(v[VAL0:VAL0 + N_VAL].argmax())
        ok += int(pred == int(y[b][y[b] != IGNORE][0]))
    return ok / x.shape[0]


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    print(f"D_IN={D_IN}  D_OUT={D_OUT}  chance accuracy={1 / N_VAL:.3f}")

    x, y, c = make_recall_batch(500, K=3, D=6, gen=g)
    print(f"\nTask A shapes: x{tuple(x.shape)} y{tuple(y.shape)} cue{tuple(c.shape)}")
    print("example (K=3, D=6):", describe(x, y))

    x, y, c = make_overwrite_batch(500, n_repeat=3, gen=g)
    print(f"\nTask B shapes: x{tuple(x.shape)} y{tuple(y.shape)} cue{tuple(c.shape)}")
    print("example (n_repeat=3):", describe(x, y))

    print("\nPerfect-memory reader (newest value wins) vs oldest-value-wins:")
    for K, D in [(1, 0), (3, 6), (6, 12)]:
        x, y, _ = make_recall_batch(500, K, D, gen=g)
        print(f"  recall K={K} D={D:2d}: newest={rule_solver_accuracy(x, y):.2f}"
              f"  oldest={rule_solver_accuracy(x, y, 'first'):.2f}")
    for n in (1, 2, 3, 4, 6):
        x, y, _ = make_overwrite_batch(500, n, gen=g)
        print(f"  overwrite n_repeat={n}: newest={rule_solver_accuracy(x, y):.2f}"
              f"  oldest={rule_solver_accuracy(x, y, 'first'):.2f}")

    x, y, _ = sample_train_batch("recall", 64, gen=g)
    x2, y2, _ = sample_train_batch("overwrite", 64, gen=g)
    print("\nsample_train_batch shapes:", tuple(x.shape), tuple(x2.shape))