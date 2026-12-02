# Long-horizon headroom, round 2 (2026-12-01 → 02)

Follow-up to `../2026-12-01-long-headroom/` with twice as many held-out rows, a
larger long-response training set, and refresh generators trained on long
responses. Run on one Colab G4 (RTX PRO 6000 Blackwell), queue jobs `lgenB`,
`lL1`, `lL2`, `lL3` in `scripts/headroom/colab/job.sh`. Code deployed as a
tarball of commit `a010851` (so `vllm_command.txt` reports `Git SHA: unknown`).

## What ran

1. **Generation** (`lgenB`, 3 h 05 min). 1,240 prompts: the seed-0 set of the
   first run (80 per family, regenerated because the first run's token data was
   lost with the VM) plus 1,000 new seed-1 prompts (math 450, code 150,
   stem 400). Same source, filters and sampling as round 1 (Qwen3-8B pinned,
   thinking on, T 0.6, top-p 0.95, top-k 20, 30,000-token cap).
   Provenance: `generation_provenance.json`.
2. **Selection** (`selection_slim.json`): 96 held-out finished responses ≥ 8,192
   tokens (32 per family), 6 calibration rows, 1,117 training rows (8.58 M
   response tokens). 21 capped responses not used.

   | family | rows | median | p25–p75 | ≥ 8K | ≥ 12.8K | capped |
   |---|---|---|---|---|---|---|
   | math | 530 | 8,077 | 4,680–13,100 | 259 | 138 | 18 |
   | code | 230 | 6,212 | 3,759–10,520 | 76 | 34 | 1 |
   | stem | 480 | 5,452 | 2,788–10,778 | 165 | 85 | 2 |

3. **Static variants** (`lL1`, all continue R01, lr 1e-4):

   | name | training rows | response cap | updates | seed |
   |---|---|---|---|---|
   | `static:long` | first-batch rows only (as round 1) | 16,384 | 300 | 42 |
   | `static:long_s2` | same | 16,384 | 300 | 43 |
   | `static:short` | same | 2,048 | 300 | 42 |
   | `static:big` | all 1,117 rows | 16,384 | 600 | 42 |

   Loss excerpts: `train_logs/lL1_static_excerpt.log`.
4. **TTS calibration** from `static:big` (`tts_calibration_big.json`): chosen lr
   1e-4, 3 steps per 256-token chunk; τ 2.839 vs 2.809 for the start on the 6
   calibration rows (too few rows to read as a result).
5. **Refresh generators** from `static:big` (dynamic rank 16, frozen start,
   1,000 updates, batch 8, granularity 512, p_zero 0.15, ~67 min each):
   `gen:prefix` (conditions on the response prefix), `gen:prompt` (prompt only),
   `gen:null` (constant condition: same training, no information).
   `train_logs/gen_*.json`.
6. **Sweep** (`lL2`, 75 min): 96 held-out rows, cuts t = 0, 1K, 2K, 4K, 8K, 12K
   where t + 512 fits (8K: 89 rows; 12K: 51 rows), every adapter scored
   teacher-forced on [t, t + 512). Prefix oracle and TTS start from `static:big`.
   Records: `sweep_records.jsonl.gz`; summary with paired 95% bootstrap
   intervals over rows: `long_summary.{md,json}` (produced with
   `analyze_long.py --refs static,static:long,static:big`).
7. **Short check** (`lL3`): R01 and the static variants on the short O1 rows
   (168 responses, 593 windows). `short_records.jsonl.gz`.

τ = 1 + a0 + a1 + a2 with cumulative full-sequence acceptance.

## Measurements

All rows, paired difference with 95% bootstrap interval over rows.

| t | rows | static:long − R01 | static:big − static:long | gen:prompt − static:big | gen:prompt − gen:null | TTS − static:big | prefix oracle − static:big |
|---|---|---|---|---|---|---|---|
| 0 | 96 | +0.073 [+0.065, +0.081] | +0.019 [+0.014, +0.024] | +0.025 [+0.019, +0.031] | +0.006 | −0.000 [−0.004, +0.003] | — |
| 1K | 96 | +0.101 [+0.092, +0.109] | +0.026 [+0.021, +0.031] | +0.016 [+0.009, +0.023] | +0.004 | +0.026 [+0.017, +0.036] | +0.038 [+0.025, +0.050] |
| 2K | 96 | +0.101 [+0.092, +0.112] | +0.025 [+0.020, +0.030] | +0.011 [+0.005, +0.018] | +0.001 | +0.028 [+0.018, +0.038] | +0.060 [+0.046, +0.075] |
| 4K | 96 | +0.146 [+0.136, +0.156] | +0.025 [+0.020, +0.031] | +0.012 [+0.005, +0.019] | −0.004 | +0.040 [+0.028, +0.052] | +0.073 [+0.061, +0.085] |
| 8K | 89 | +0.223 [+0.207, +0.240] | +0.027 [+0.022, +0.033] | +0.012 [+0.004, +0.019] | +0.001 | +0.065 [+0.051, +0.079] | +0.082 [+0.069, +0.095] |
| 12K | 51 | +0.368 [+0.336, +0.402] | +0.030 [+0.023, +0.037] | +0.021 [+0.014, +0.027] | −0.001 | +0.085 [+0.067, +0.105] | +0.093 [+0.078, +0.109] |

(gen:prompt − gen:null: all-row mean difference only; per-family intervals are
given below.)

Absolute τ at 12K (51 rows): base 2.355, R01 2.520, static:short 2.568,
static:long 2.888, static:big 2.918, gen:* 2.938–2.939, TTS 3.003, prefix
oracle 3.011.

- **Seed noise of static training** is small: static:long_s2 − static:long is
  within ±0.003 at every cut.
- **Short-capped training does not carry to depth**: static:short matches
  static:long at 1K (+0.001) but falls behind with t (−0.053 at 4K, −0.158 at
  8K, −0.319 at 12K).
- **Generators vs their null control**: per family and cut, gen:prompt −
  gen:null lies in [−0.011, +0.012] and gen:prefix − gen:null in
  [−0.011, +0.021]; most intervals include 0. The few that exclude 0 have no
  consistent sign across cuts (e.g. code: +0.012 at t=0, −0.009 at 4K). The
  generators' gain over static:big is matched by gen:null, which receives no
  information.
- **TTS and prefix oracle** both grow with t in every family (TTS − static:big
  at 12K: math +0.070, code +0.098, stem +0.092; oracle: +0.082, +0.102,
  +0.098). TTS reaches 0.6–0.9 of the oracle gap at 8K–12K.
- **Short check** (593 windows, bootstrap over windows, not rows): all long
  variants lose on short responses vs R01: static:long −0.032, static:short
  −0.043, static:big −0.027 [−0.030, −0.024].

## Limitations

- One generation per prompt; held-out rows are drawn from the same prompt
  pools as the training rows (different prompts, same sources).
- 12K cut has 51 rows, 12 of them code.
- Generators were trained only from `static:big`, with one seed and one
  schedule; gen:null being as good as gen:prompt is a statement about this
  setup, not about conditioning in general.
- TTS hyperparameters were chosen on 6 calibration rows.
- The short check's intervals are over windows, not responses.
- Weights (`static_*.pt`, `gen_*.pt`) are not archived here.

## Open questions

- Does the generator gain over static:big come only from the extra 1,000 updates
  (a matched static:big continuation would answer this)?
- Can a static adapter trained on a mix of short and long responses avoid the
  short-response loss seen in the short check?
- Is the TTS-to-oracle gap smaller with more steps or a per-family learning rate?
