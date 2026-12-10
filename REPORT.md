# Does an acetylcholine-style encode/recall switch help fast-weight recurrent networks?

A controlled test on small memory tasks. Siya, December 2026.

## Summary

- **Question.** Hasselmo-style cholinergic modulation says that high ACh favours
  encoding (strong input, weak recurrence, plasticity on) and low ACh favours
  recall. Does a learned or time-varying ACh-like signal, together with
  short-term synaptic plasticity, help a small recurrent network remember
  under interference?
- **Finding 1.** Fast Hebbian weights plus an ACh-style gain (input boosted,
  recurrence damped, writes at full strength) learned the memory tasks quickly
  and in every seed. An LSTM did not, and fast-weight networks with default
  initialization mostly did not on recall.
- **Finding 2.** A learned or oracle ACh signal was never clearly faster than a
  constant ACh of 1.0, and a network with no ACh and no gates, only with
  rescaled initial weights, matched the speed of the constant-ACh network.
  The benefit is the starting balance of input to recurrent drive, not a
  switch.
- **Finding 3.** Short-term transmitter depletion and facilitation gave no
  detectable benefit on these tasks.
- **Not shown.** That a switch never helps. These tasks do not reward one, and
  the study is small (3 seeds, toy tasks). See Limitations.

## 1. Model

The recurrent cell has N = 64 units with:

- **Transmitter dynamics.** Per unit, a release probability u (facilitation)
  and a vesicle fraction x (depletion), updated with a discrete rate-based
  Tsodyks-Markram rule with learned per-unit U, tau_d and tau_f. The signal
  passed on is s = h * u * x / U.
- **Fast weights.** An N x N Hebbian matrix per sequence,
  fw <- lambda * fw + write * eta * (h_new outer s), with a learned decay
  lambda and rate eta per synapse (as in the STPN model).
- **Recurrent input.** rec = W_rec s + fw s.
- **Update.** h_new = tanh(in_gain * W_in(x) + rec_gain * rec).
- **ACh gates.** A scalar a in [0, 1] sets in_gain = 1 + softplus(b) * a,
  rec_gain = 1 - sigmoid(c) * a and write = a, where b and c are learned
  scalars. a is either learned (sigmoid of a linear function of the hidden
  state and the current input), constant, or an oracle cue (1 on key and value
  steps, 0 elsewhere).

At initialization the parameters are b = inv_softplus(1) and c = 0. So ACh = 1
gives an input gain of 2.0 and a recurrence gain of 0.5. ACh = 0.5 gives 1.5
and 0.75. With the gates off both gains are 1.

## 2. Tasks

All tasks use 8 key symbols, 8 value symbols and chance accuracy of 0.125.

| task | structure | scored |
|---|---|---|
| recall | K = 1 to 6 key-value pairs (2 steps each), D = 0 to 12 noise steps, then a query (key plus flag) and 2 answer steps | answer steps |
| overwrite | 6 pairs; the queried key appears 1 to 4 times with changing values | the latest value |
| multi-query | K = 3 to 6 pairs, D = 0 to 12 noise steps, then 3 queries in a row | answers to each query |

Sequence length is fixed with leading blank steps. In training, difficulty
ramps up over the first half of the steps (curriculum).

## 3. Models compared

| name | description |
|---|---|
| lstm | LSTM, 49 units |
| stpn | fast Hebbian weights, no transmitter dynamics, no gates |
| stp_no_ach | fast weights and transmitter dynamics, no gates |
| ach_const | all gates, ACh fixed at 0.5 |
| ach_const1 | all gates, ACh fixed at 1.0 |
| ach_full | all gates, learned ACh |
| ach_oracle | all gates, ACh from the true encode/recall cue |
| ach_no_tm | learned ACh and gates, fast weights, no transmitter dynamics |
| init_win2 | stp_no_ach, initial W_in scaled by 2 |
| init_both | stp_no_ach, initial W_in x 2, W_rec x 0.5, eta x 0.5 (matches the starting drive of ach_const1) |

All ACh-family and fast-weight models have about 14.4k parameters (n = 64).
The LSTM was size-matched to the same budget (49 units). A simplified
Backpropamine-style network and a plain RNN were run in single-seed pilots on
recall only.

## 4. Protocol

Adam, learning rate 2e-3, batch 64, gradient clipping at 1.0, 3000 steps, the
same training batches for every model at a given seed, 3 seeds (0, 1, 2).
Accuracy is measured on fixed held-out sets. "Steps to 90%" is the first
evaluation (every 250 steps) at which accuracy on the quick metric (recall:
K = 3, D = 6; overwrite: 3 repeats) reaches 0.9. Differences below about
250 to 500 steps should be treated as noise: the same seed run with a
different thread count differed by one evaluation interval.

## 5. Results

![summary](results/fig_summary.png)

### 5.1 Recall (steps to 90% in seeds 0 / 1 / 2, and final accuracy at K = 6)

| model | steps to 90% | K = 6 final accuracy |
|---|---|---|
| lstm | never / never / never | 0.34 / 0.34 / 0.29 |
| stpn | never / never / never | 0.29 / 0.30 / 0.64 |
| stp_no_ach | never / 3000 / never | 0.37 / 0.77 / 0.36 |
| init_win2 | 1750 / 2250 / 1250 | 1.00 / 1.00 / 1.00 |
| init_both | 750 / 1000 / 1250 | 1.00 / 1.00 / 1.00 |
| ach_const (0.5) | 2750 / 2750 / 2250 | 0.97 / 0.97 / 1.00 |
| ach_const1 (1.0) | 1000 / 1000 / 1000 | 1.00 / 1.00 / 1.00 |
| ach_no_tm | 1500 / 1750 / 1750 | 1.00 / 1.00 / 1.00 |
| ach_full (learned) | 1000 / 1250 / 1750 | 1.00 / 1.00 / 1.00 |
| ach_oracle | 1000 / 1000 / 750 | 1.00 / 1.00 / 1.00 |

![recall curves](results/fig_curves_recall.png)

### 5.2 Overwrite (steps to 90%, and final accuracy at 4 repeats)

| model | steps to 90% | 4-repeat final accuracy |
|---|---|---|
| lstm | never / never / never | 0.68 / 0.67 / 0.69 |
| stpn | 1500 / 1250 / 1250 | 1.00 / 1.00 / 1.00 |
| stp_no_ach | 1500 / 1250 / 1500 | 1.00 / 1.00 / 1.00 |
| ach_const (0.5) | 1000 / 1000 / 1000 | 1.00 / 1.00 / 1.00 |
| ach_const1 (1.0) | 1000 / 500 / 750 | 1.00 / 1.00 / 1.00 |
| ach_no_tm | 500 / 750 / 500 | 1.00 / 1.00 / 1.00 |
| ach_full (learned) | 750 / 500 / 500 | 1.00 / 1.00 / 1.00 |
| ach_oracle | 500 / 750 / 750 | 1.00 / 1.00 / 1.00 |

![overwrite curves](results/fig_curves_overwrite.png)

### 5.3 Multi-query recall (seed 0 only)

Accuracy on the first, second and third query was 1.00 for ach_const,
ach_const1, ach_full and ach_oracle at both K = 4, D = 6 and K = 6, D = 12.
stpn reached 0.39 / 0.34 / 0.34 and 0.35 / 0.30 / 0.27. Reading did not damage
the stored memory even with ACh fixed at 1.0 (writes on while answering).

### 5.4 Mechanism checks

Lesions on one trained ach_full checkpoint (seed 0, 1500 steps), accuracy at
K = 3, D = 6 and K = 6, D = 12:

| lesion | K=3, D=6 | K=6, D=12 |
|---|---|---|
| none | 1.00 | 1.00 |
| zero the fast weights | 0.12 | 0.12 |
| reset the transmitter state each step | 0.98 | 0.69 |
| ACh forced to 0.5 | 0.95 | 0.68 |
| ACh forced to 1.0 | 1.00 | 0.99 |
| ACh forced to 0.0 | 0.12 | 0.10 |
| ACh flipped (1 - a) | 0.12 | 0.13 |

The memory is stored in the fast weights. The learned ACh averaged 0.84 to
0.99 over blank, key, value, noise and query steps and 0.08 over the two answer
steps, but forcing it to 1.0 everywhere cost nothing, so the drop at recall was
not needed.

Gate leave-one-out (ACh fixed at 1.0, recall, seed 0, 1500 steps): without
the input gate the model stayed at 0.49 (K = 3); without the recurrence gate
it reached 1.00 but later (0.94 at step 1250); without the write gate it was
identical to ach_const1, as expected, since the write factor equals 1 at ACh = 1.

### 5.5 Initialization control

ach_const1 starts with an input gain of 2.0 and recurrence gain of 0.5.
init_both reproduces that starting balance in a network with no ACh and no
gates (table 5.1): it reaches 90% in 750 to 1250 steps, against 1000 for
ach_const1. init_win2 (input scaling only) reaches 90% in 1250 to 2250 steps,
slower, but in all three seeds, where stp_no_ach did so in one of three.

## 6. Interpretation

Supported by these data:

1. Fast Hebbian weights allow a small recurrent network to solve these tasks;
   an LSTM of matched size did not.
2. A strong-input, weak-recurrence starting regime makes that learning much
   faster and more reliable on recall. In these runs it can be supplied either
   by ACh-style gates or by rescaling the initial weights.
3. A learned or time-varying ACh signal was not faster than a constant, and
   writing at full strength while answering did not damage later answers.
4. Transmitter depletion/facilitation was not needed for accuracy; any
   speed-up from it is below what 3 seeds can resolve.

Not supported: that a cholinergic encode/recall switch helps, or that it never
could. These tasks do not reward a switch.

## 7. Limitations

- 3 seeds, no significance tests. Multi-query is seed 0 only. The lesion
  analysis is one checkpoint.
- Toy tasks with an 8-symbol vocabulary and small networks.
- One optimizer setting for all models, with no per-model tuning. The plain RNN
  and LSTM were tried at learning rates 1e-3, 2e-3 and 3e-3 and up to 6000
  steps in single-seed pilots.
- The phase of each task (pair, noise, query) is visible in the input
  channels, so a learned ACh can read the phase from the input. This is not
  the same as deciding when to encode from novelty.
- The Backpropamine-style baseline is a simplified implementation. The RNN and
  Backpropamine-style baselines were not run on overwrite or with 3 seeds.
- The initialization control was run on recall only.
- "Steps to 90%" has a resolution of 250 steps, and runs differ slightly across
  thread counts.

## References

- Tsodyks and Markram (1997). The neural code between neocortical pyramidal
  neurons depends on neurotransmitter release probability. PNAS.
- Hasselmo (2006). The role of acetylcholine in learning and memory. Current
  Opinion in Neurobiology.
- Rodriguez, Guo and Moraitis (2022). Short-term plasticity neurons learning to
  learn and forget. ICML.
- Miconi, Rawal, Clune and Stanley (2019). Backpropamine: training
  self-modifying neural networks with differentiable neuromodulated
  plasticity. ICLR.
