# EAGLE3 refresh benchmark (2026-12-08)

Target Qwen3-8B, drafter `RedHatAI/Qwen3-8B-speculator.eagle3`, static LoRA R01
(`azeeer/eagle3-nextarms-r01`, step 1500). All jobs ran on HF Jobs, `rtx-pro-6000`
(96 GB), image `vllm/vllm-openai:v0.31.0`, code at `aba4928` on
`claude/happy-hypatia-bdnat0`. wandb project `eagle3-refresh-bench`.
`summary.md` / `summary.json` are produced by `scripts/refresh_bench/analyze.py`.

Metric: teacher-forced τ = 1 + a0 + a1 + a2 per window, pooled over windows.
Brackets are 95% intervals from a domain-stratified paired bootstrap (2,000
resamples over rows).

## What ran, and how it differs from the plan

| step | status |
|---|---|
| prep, last-layer features | done (24,000 train rows selected from 98,617; long test 577/600 scored; validation 600, plan said 300) |
| F1 (no adapter), F2 (R01), F3 (R01 fine-tuned on the long pool) | done; F3 capped at 1,000 updates (plan: 1,500) |
| prefix oracle on the paired subset | done (F3 start, 20 steps, lr 1e-4, fit on the seen prefix) |
| 3a representation measures and neighbour transfer | done |
| D4: one LoRA per domain (from R01, ~250 updates each on F3's rows of that domain) | added on request, done |
| D16: domain × answer phase (cut 0 / 1024 / 4096 / 8192+), from D4 | added on request, done; 3 cells with < 8 updates fall back to D4 |
| generators (group 4), M-series, TTS, 3b | dropped on request (covered by earlier reports) |

Other changes: the 40 GB workarounds were removed. Span-only logits (logits only
on the loss span) were kept, with approval, after an OOM in the fused-loss backward
pass. `expandable_segments` is set inside the process after vLLM starts.

## Measurements

### Long test (577 rows, 2,182 windows)

| arm | τ | Δ vs F3 | Δ vs F2 (R01) |
|---|---|---|---|
| F1 no adapter | 2.422 | −0.262 [−0.269, −0.254] | −0.091 |
| F2 R01 | 2.513 | −0.170 [−0.176, −0.165] | – |
| F3 | 2.684 | – | +0.170 [+0.165, +0.176] |
| D4 | 2.669 | −0.015 [−0.017, −0.014] | +0.155 |
| D16 | 2.687 | +0.003 [+0.002, +0.005] | +0.174 |

τ by cut (0 → 16384): F2 falls from 2.40 to 2.21 after peaking at 2.62. F3 rises
from 2.49 to 2.89. F3's gain over F2 grows with the cut, from +0.09 at 0 to +0.68
at 16384. D16 vs F3 by cut is between −0.009 and +0.014. See `summary.md`.

Per domain, D16 minus F3 in τ: chat +0.004, code +0.004, math −0.000, stem +0.009.
D4 minus F3: chat −0.016, code −0.014, math −0.017, stem −0.013.

### Short test (short-A, 128 rows, 401 windows)

| arm | τ | Δ vs F3 |
|---|---|---|
| F1 | 2.684 | −0.204 |
| F2 R01 | 2.921 | +0.033 [+0.029, +0.036] |
| F3 | 2.889 | – |
| D4 | 2.892 | +0.004 [+0.001, +0.006] |
| D16 | 2.888 | −0.001 [−0.004, +0.002] |

### Paired subset: oracle, routers, transfer (90 rows, 301 windows, cuts > 0)

| arm | τ | Δ vs F3 |
|---|---|---|
| prefix oracle | 2.816 | +0.059 [+0.050, +0.068] |
| F3 | 2.757 | – |
| D16 | 2.756 | −0.002 [−0.006, +0.002] |
| D4 | 2.741 | −0.016 [−0.021, −0.013] |
| transfer: nearest by ub2048 | 2.732 | −0.026 [−0.031, −0.020] |
| transfer: nearest by ub1024 | 2.729 | −0.029 |
| transfer: nearest by ub512 | 2.730 | −0.028 |
| transfer: nearest by last | 2.725 | −0.033 |
| transfer: random other row | 2.730 | −0.028 [−0.032, −0.024] |

Transfer means scoring a window with the oracle adapter fitted on a different row,
chosen as the nearest neighbour under each representation, or at random.

### Representation measures (3a)

| representation | retrieval top-1 (W = 512 / 1024 / 2048) | domain η² | domain acc | oracle CKA |
|---|---|---|---|---|
| last | 0.094 / 0.056 / 0.046 | 0.034 | 0.59 | 0.602 |
| ub512 | 0.829 / 0.614 / 0.524 | 0.141 | 0.85 | 0.409 |
| ub1024 | 0.984 / 0.741 / 0.609 | 0.149 | 0.85 | 0.416 |
| ub2048 | 0.999 / 0.905 / 0.705 | 0.158 | 0.86 | 0.425 |

### Training dynamics (joint F-arm run, early updates)

The output head `head.W` accounts for 88–92% of the loss drop, the encoder for
0.4–2%, and the condition path for ≤ 0.2%. Training loss per arm is in `train/*.json`
and wandb.

### Cost

About 7 GPU-hours on `rtx-pro-6000`. Logged durations add up to 5.4 h:
routers 3.2, train-F3 1.06, oracle 0.47, prep 0.23, last 0.22, failed starts 0.18.
Two cancelled train jobs have no logged duration and ran about 1.5 h together.

## Limits

- One seed for every trained arm, and teacher-forced τ only: no served speedup measured.
- F3 was capped at 1,000 updates. Each D4 cell got about 250 updates on its domain's
  share of the same rows, so D4 vs F3 mixes domain specialisation with less
  training per adapter.
- D16 cells have 19 to 164 updates. Three cells (stem p3, chat p2, chat p3) fall back to D4.
- The oracle and transfer arms cover only the 90-row paired subset.
- 23 of the 600 long test rows were not scored.
- The oracle-alignment CKA may reflect position, because the oracle ΔW depends on the cut.
- Generator probe outputs were not sent to wandb (a known tracking gap; no generators ran here).

## Open questions

- The prefix oracle is +0.059 over F3. Neither per-domain nor per-phase routing,
  nor neighbour transfer, recovered any of that gain on this subset. Is the
  per-prompt part of the oracle's gain specific to each row's own prefix?
- On this subset, transfer by every representation scores the same as a random
  donor. What would a transfer test need to show whether representation
  similarity predicts adapter usefulness at all?
- On short-A, F3 is 0.033 below R01. Is that a cost of fine-tuning on the long
  pool, and would mixing in short data remove it?
- How much of D4's deficit is due to fewer updates per adapter rather than routing?
