# Generator architecture and training (M-series) and dyn16 capacity (2026-12-02)

Plan: "Beyond Domain Routing" artifact, M1–M4 and the capacity follow-ups.
One Colab G4 (RTX PRO 6000 Blackwell), queue jobs `cap2`, `capc`, `gB`,
`gM1`–`gM4` in `scripts/headroom/colab/job.sh`; code deployed as a tarball of
commit `a010851` (vLLM provenance therefore reports `Git SHA: unknown`).
Data, O1 rows (set A: 128 rows, all domains; set B: 40 long math/STEM rows),
cuts and scoring are those of `../2026-11-30-headroom/`.

## What ran

All refresh runs: prompt-only generator, 1,500 updates, lr 1e-4, batch 16,
p_zero 0.25, static path frozen at R01 (`step-00001500`), ~37–45 min each.

| run | dynamic rank | change | question |
|---|---|---|---|
| gB (`refresh-dyn16-b`) | 16 | none (rerun of round 1's dyn16 prompt arm) | baseline for M2–M4; adds the probe |
| M1 (`refresh-m1`) | 0 | core only, frozen static | does removing the easy shared path make the core learn the prompt? |
| M2 (`refresh-dyn16-m2`) | 16 | 3 encoder-only steps per joint step for the first 300 updates | does a lagging reader cause the collapse? |
| M3 (`refresh-dyn16-m3`) | 16 | VICReg variance + covariance on the condition, weight 0.1 | does spreading the condition help? |
| M4 (`refresh-dyn16-m4`) | 16 | advantage hinge (weight 1.0, margin 0.01) vs in-batch domain-mean adapter | does rewarding beating the domain mean help? |

Every run reports, besides τ on O1, a probe on the 168 O1 rows at t = 0:
effective rank of the 64-d condition, leave-one-out nearest-centroid domain
accuracy from the condition (chance 0.333), and τ of each prompt's own adapter
minus τ of its domain's mean adapter (`domain_mean_factors`: exact mean ΔW).

Capacity (`capacity/`): per-sample adapters memorising N training rows from R01,
now with the rank-16 dynamic pair; `codes` = free per-sample codes (no reader),
`generator` = encoder from the row's states. 300 updates (N = 64) or 600
(N = 512), batch 16, lr 3e-4. `capc`: condition size 16/32/128/256.

Summary tables: `genarch_summary.md` (from
`scripts/headroom/analyze_genarch.py runs/...`), `capacity_summary.json`.

## Measurements

Probe and t = 0 (set A, 128 rows; paired 95% bootstrap over rows):

| run | condition eff. rank /64 | domain probe acc | own − domain-mean adapter | vs domain LoRA | vs round-1 dyn16 prompt |
|---|---|---|---|---|---|
| gB | 15.9 | 0.887 | +0.001 [−0.002, +0.004] | +0.012 [+0.005, +0.018] | +0.003 [−0.002, +0.007] |
| M1 | 11.8 | 0.881 | −0.000 [−0.002, +0.001] | −0.019 [−0.024, −0.014] | −0.028 [−0.035, −0.022] |
| M2 | 13.2 | 0.851 | +0.003 [+0.000, +0.006] | +0.010 [+0.004, +0.017] | +0.001 [−0.004, +0.006] |
| M3 | 23.0 | 0.893 | −0.000 [−0.004, +0.003] | +0.010 [+0.003, +0.017] | +0.001 [−0.005, +0.007] |
| M4 | 17.5 | 0.893 | −0.000 [−0.003, +0.002] | +0.008 [+0.002, +0.014] | −0.001 [−0.006, +0.003] |

- gB reproduces round 1's dyn16 prompt generator within ±0.006 at every cut
  of both sets, except set A at 3K (3 rows: −0.034).
- M1 stays 0.01–0.02 below the domain LoRA at every cut of both sets, and
  +0.00–0.01 above R01.
- M2, M3 and M4 are within ±0.014 of round 1's dyn16 prompt generator at every
  cut (all per-cut rows in `genarch_summary.md`); their gain over the domain LoRA
  is +0.01–0.02 at t ≤ 512 and near 0 later, as for the baseline.
- In all five runs the domain is decodable from the condition (85–89%) and
  replacing each prompt's adapter by its domain's mean adapter changes τ by
  at most 0.003.

Capacity with dyn16 (τ on the memorised rows; start 2.84–2.86):

| N | kind | condition | τ |
|---|---|---|---|
| 64 | generator | 64 | 3.752 |
| 64 | codes | 16 / 32 / 256 | 3.673 / 3.704 / 3.695 |
| 64 | codes | 64 / 128 | 1.013 / 1.006 (diverged, loss ≈ 22–35) |
| 512 | codes | 64 | 3.255 |
| 512 | generator | 64 | 1.019 (diverged) |

Rerun at lr 1e-4 (`cap2lo`), all four stable:

| N | kind | τ at lr 1e-4 | round 1, no dynamic pair: best per-sample / static LoRA |
|---|---|---|---|
| 64 | codes | 3.731 | 3.02 / 3.28 |
| 64 | generator | 3.814 | 3.02 / 3.28 |
| 512 | codes | 3.110 | 2.85 / 2.95 |
| 512 | generator | 3.459 | 2.85 / 2.95 |

With the rank-16 dynamic pair, per-sample adapters store more than one shared
static LoRA does on the same rows, at both N; the generator (reading the row's
states) stores more than free codes at N = 512. Round-1 numbers from
`../2026-11-30-headroom/capacity_summary.json` (lr 3e-4 for per-sample, 1e-4
for static).

## Limitations

- One seed per run; one weight per regulariser (VICReg 0.1, advantage 1.0).
- Probe and own-vs-domain-mean are at t = 0 only, on the 168 O1 rows.
- Set A has 14 rows at 2K and 3 at 3K; read those cuts loosely.
- Capacity τ is measured on the memorised rows themselves (a writer-capacity
  measure, not generalisation); 3 of 8 dyn16 runs at lr 3e-4 diverged, none
  of 4 at lr 1e-4.
- Generator weights (~4 GB each) are not archived.

## Open questions

- Is there per-prompt adapter variation that helps acceptance at all, beyond
  domain? The O1 prefix oracle says yes late in a response; no generator
  trained here reaches it at t = 0.
- Would M5 (oracle distillation: per-prompt oracle cores as an auxiliary
  target) give the generator a target it can learn, given that the writer now
  has capacity (3.8 τ at N = 64)?
- The writer now has capacity to spare and the generator still writes only the
  domain at t = 0: is the missing piece a learnable per-prompt target (M5) or
  is there little per-prompt signal at t = 0 to learn?
