# Long-horizon headroom sweep (2026-12-01)

Plan: "Beyond Domain Routing" artifact, section "Next: two GPU hours on the long
horizon". Run on one Colab G4 (RTX PRO 6000 Blackwell); the second node could
not be acquired within the 10-minute window. Code: `scripts/headroom/
{generate_long,select_long,long,analyze_long}.py` at commit `84aac04` plus the
prompt-encoding fix `scripts/headroom/generate_long.py` (next commit); the job
wiring is `scripts/headroom/colab/job.sh` jobs `lgen` and `lS`.

## What ran

1. **Generation** (34 min). 240 prompts from `azeeer/dyn-spec-eagle3-newdata-source-v1`
   past the first 6,600 rows per category (those fed the 24K release R01 trained on):
   80 NuminaMath combinatorics / number theory / inequalities, 80 KodCode,
   80 TextbookReasoning physics / chemistry. Qwen3-8B (pinned), thinking on,
   T 0.6, top-p 0.95, top-k 20, 30,000-token cap. The raw 1.4M pool was not
   readable with our token, so the folded copy of it was used. Provenance:
   `generation_provenance.json`; lengths: `gen_lengths.json`.
2. **Selection** (`selection_slim.json`): 48 held-out finished responses >= 8,192
   tokens (16 per family), 6 calibration rows (>= 6,144), 181 training rows
   (1.22M response tokens). Capped responses were not used.
3. **TTS-style calibration** (`tts_calibration.json`): full LoRA, online, chunk 256,
   reset per response; lr {1e-5 ... 1e-3} x {1, 3} steps per chunk on the
   calibration rows truncated to 6,144 response tokens. Chosen lr 3e-4,
   3 steps per chunk (not at a grid edge).
4. **Static-long**: R01 continued 300 updates (lr 1e-4, warmup 20, cohorts of 1-2
   rows, 4 per update, rows truncated to 16,384 tokens) on the 181 training rows;
   loss 2.77 -> 1.84, 430 s.
5. **Sweep** (34 min): 48 held-out rows truncated to 12,800 response tokens;
   cuts t = 0, 1K, 2K, 4K, 8K, 12K where t + 512 fits (12K: 23 rows);
   every adapter scored teacher-forced on [t, t + 512). Prefix oracle: full LoRA
   from R01 fitted on [0, t), 20 steps at lr 1e-4 (O1 calibration).
   vLLM extractor provenance: `provenance/`.

Records: `sweep_records.jsonl.gz`; per-row timing: `sweep_timing.jsonl`;
summary with paired 95% bootstrap intervals over rows: `long_summary.{md,json}`.
tau = 1 + a0 + a1 + a2 with cumulative full-sequence acceptance (see
`src/speculators/generator/headroom.py`).

## Measurements (all 48 rows; 12K cut: 23 rows)

| t | static R01 tau | static-long - static | prefix oracle - static-long | TTS-style - static-long |
|---|---|---|---|---|
| 0 | 2.498 | +0.078 [+0.065, +0.091] | n/a | -0.059 [-0.073, -0.046] |
| 1K | 2.658 | +0.087 [+0.073, +0.100] | +0.026 [+0.005, +0.047] | -0.010 [-0.031, +0.012] |
| 2K | 2.680 | +0.102 [+0.088, +0.117] | +0.002 [-0.014, +0.018] | -0.023 [-0.041, -0.004] |
| 4K | 2.725 | +0.125 [+0.107, +0.141] | +0.023 [+0.004, +0.040] | -0.001 [-0.024, +0.020] |
| 8K | 2.596 | +0.224 [+0.201, +0.247] | +0.010 [-0.013, +0.033] | +0.009 [-0.022, +0.039] |
| 12K | 2.607 | +0.366 [+0.313, +0.417] | +0.009 [-0.025, +0.054] | +0.035 [-0.020, +0.098] |

The domain LoRA is within +-0.03 of static at every cut. By family at 8K-12K,
static-long's gain over static is largest on code (+0.26 / +0.51) and math
(+0.24 / +0.32). Science is the exception: there the prefix oracle and
TTS-style beat static-long by +0.07 to +0.13 (intervals exclude 0; 7-16 rows).

## Limitations

- Static-long was trained on thinking-on responses from the same three
  sources, so its gain mixes length adaptation with adaptation to the
  thinking-trace distribution (it already gains +0.078 at t = 0).
- Teacher-forced, offline acceptance on the target's own sampled responses;
  not a served speculative-decoding benchmark.
- One seed, one generation sample per prompt; 12K cut has 7-8 rows per family.
- The refresh-dyn16 generator checkpoints were no longer on Drive, so the two
  generator rows of the plan were not scored.
- Prompt sources are easier than AIME / LiveCodeBench: no family's median
  response cleared 8K tokens (math 7.6K, science 6.3K, code 5.9K).

## Open questions

- How much of static-long's gain is length versus thinking-trace style
  (e.g. train it on short windows of the same traces)?
- Does the science-only per-response gain hold with more rows and longer
  responses?
- Does a response-reading adapter add anything on top of static-long past
  12K tokens (needs longer responses)?
