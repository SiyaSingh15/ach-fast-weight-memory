# ACh-style gain in fast-weight recurrent networks

Pre-application project (December 2026): a controlled test of whether an
acetylcholine-like encode/recall switch, combined with short-term synaptic
plasticity, helps small recurrent networks remember under interference.

**Short answer: gain, not switching.** On three small memory tasks, fast-weight
networks with an ACh-style gain (strong input, weak recurrence, full-strength
Hebbian writes) learned quickly and reliably. But the same speed-up was
reproduced by rescaling the initial weights of a network with no ACh and no
gates, and a learned or time-varying ACh signal was never faster than a fixed
one. Short-term transmitter dynamics gave no detectable benefit.

Full details, tables and limitations: [REPORT.md](REPORT.md)

![summary](results/fig_summary.png)

## Files

| file | what it does |
|---|---|
| `ach_stp.py` | the cell: Tsodyks-Markram transmitter dynamics, fast Hebbian weights, ACh gates |
| `tasks.py` | recall and overwrite tasks, rule-based solver check |
| `baselines.py` | model registry (LSTM, RNN, Backpropamine-style, STPN, ACh variants, controls) |
| `train.py` | training and evaluation for recall and overwrite |
| `train_mq.py` | multi-query recall task, trained and evaluated per query position |
| `analyze.py` | lesion tests and learned-ACh trace for a trained model |
| `aggregate.py` | tables and figures from the results folder |
| `check_setup.py` | environment smoke test |
| `results/` | per-run logs (CSV) and figures |

## Setup

Python 3.13 and PyTorch 2.15 (CPU only) were used. CPU is enough.

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

(On Linux or macOS use `.venv/bin/python`.)

## Reproduce

Every run below uses 3000 steps. Repeat the seeded runs with `--seeds 1` and
`--seeds 2` and the matching tag number. All experiments together take several
hours on a laptop CPU. Results change slightly with the thread count.

    # recall, main comparison (tags main_s0, main_s1, main_s2)
    python train.py --task recall --models lstm stpn stp_no_ach ach_const ach_full ach_oracle --seeds 0 --steps 3000 --threads 3 --tag main_s0

    # recall, controls (tags ctrl_s0..2)
    python train.py --task recall --models ach_const1 ach_no_tm --seeds 0 --steps 3000 --threads 3 --tag ctrl_s0

    # recall, initialization control (tags init_s0..2)
    python train.py --task recall --models init_win2 init_both --seeds 0 --steps 3000 --threads 3 --tag init_s0

    # overwrite (tags ow_s0..2)
    python train.py --task overwrite --models lstm stpn stp_no_ach ach_const ach_const1 ach_no_tm ach_full ach_oracle --seeds 0 --steps 3000 --threads 3 --tag ow_s0

    # multi-query recall (seed 0 only)
    python train_mq.py --models ach_const1 ach_full ach_oracle ach_const stpn --seeds 0 --steps 3000 --threads 4 --tag mq_s0

    # lesion analysis: needs an untagged ach_full checkpoint
    python train.py --task recall --models ach_full --seeds 0 --steps 1500
    python analyze.py

    # tables and figures
    python aggregate.py

Checkpoints (`checkpoints/`) are not included in the repository.

## Results folder

Files tagged main_s*, ctrl_s0-2, init_s*, ow_s* and mq_s0 feed the report
(`aggregate.py` reads only these). The rest are exploratory runs, kept for
transparency:

- no tag (`log_recall.csv`, `final_recall.csv`): first pilot (rnn, lstm, stpn, ach_full; 1500 steps; seed 0)
- `abl`: single-seed ablations at 1500 steps (stp_no_ach, ach_const, ach_plast_only, ach_rec_only, ach_oracle)
- `long`, `long_lr1e3`, `long_lr3e3`: longer-budget and learning-rate checks of the baselines (single seed)
- `ctrl_s0a`: rerun of ach_const1, seed 0, with 1 thread (shows run-to-run variation across thread counts)
- `gates_s0`: gate leave-one-out with ACh fixed at 1.0 (single seed, 1500 steps)
