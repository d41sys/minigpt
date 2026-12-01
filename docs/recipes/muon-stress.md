# Muon stability stress test: QK-clip and per-head orthogonalisation (issue #68)

**Status: protocol (sections 1 to 6) committed before any run; threshold fixed in section 7 from the seed-100 calibration, before any decision seed; measured, results in section 9.**
Study page: [`../study/02-architectures.md`](../study/02-architectures.md), arm a. Harness:
[`arch_exp.py`](arch_exp.py), driver [`muon_stress.py`](muon_stress.py). Best learning rate and the
model come from [`speedrun-muon.md`](speedrun-muon.md).

## 1. Question

At 1, 2 and 4 times Muon's best learning rate, do QK-clip or per-head orthogonalisation of the
attention projections change the number of loss spikes, the largest attention logit or the final
bits per byte, compared with plain Muon?

## 2. Setup (fixed before any run)

| Item | Value |
|---|---|
| Model, data, metric | As in [`speedrun-muon.md`](speedrun-muon.md) section 2: 11.0M-parameter modern block (SwiGLU, **no** QK-norm, so attention logits are unbounded), TinyStories slice, final-step bits per byte on the test text with `leaderboard.score_text`. |
| Budget | 2,000 steps of 32 windows x 256 tokens, **constant** learning rate from step 0 (no warm-up, no decay), grad clip 1.0, weight decay 0.1, bf16. |
| 1x | The `modern_muon` learning rate chosen by the #67 search (`results/speedrun-muon.summary.json`). 2x and 4x are exactly twice and four times it. The search chose 2e-3 (grid interior), so the three rates are 2e-3, 4e-3 and 8e-3. |
| Arms | `muon`: `--optimizer muon`. `muon_clip`: Muon plus QK-clip with threshold `tau` (section 4). `muon_perhead`: Muon that orthogonalises each head block of the fused q/k/v matrix separately (`--muon-per-head`), no clip. |
| Measurement | Every run logs, at every step, the training loss and the largest attention logit (max over layers, heads and token pairs of q.k / sqrt(d), before that step's update). All arms use the explicit attention path so they measure the same thing. |
| Seeds | 100 for calibration only (validation text). 0, 1, 2, 3 for the decision, test text. A seed fixes initialisation and data order for every arm and multiple. |

Scale: 11.0M parameters instead of the study's 20M (GPU budget, as in #67). The issue asks for
the number of spikes, the largest logit and final bits per byte at three learning rates for three
arms; with four seeds that is 36 runs plus 3 calibration runs.

## 3. Spike definition (fixed here, before any run)

For one run with per-step training losses `loss[0..N)`: step `s >= 200` is a **spike step** if
`loss[s]` exceeds the median of the 201 losses `loss[s-200..s]` by more than **0.1** nats. A
**spike** is a maximal run of consecutive spike steps, so one excursion counts once; the number
of spike steps is reported too. Steps 0 to 199 are not examined (the loss is still falling
fast). A run whose loss becomes non-finite is **diverged**: it gets no bits per byte, and the
tables list it as diverged instead of giving it a spike count.

The train loss is a single batch of 8,192 tokens, so batch-to-batch noise can exceed 0.1 and
the count will not be zero for stable runs. All arms are compared at the same seeds and the same
data order, so this noise is shared; the comparison is of counts between arms, not against zero.

## 4. Threshold of QK-clip (rule fixed here; value fixed after calibration)

Kimi K2 uses `tau = 100` for a much larger model. A threshold that the toy model's logits never
reach would make `muon_clip` identical to `muon`, so the threshold is derived from this model:

1. Run `muon` at 1x, 2x and 4x on seed 100 (validation text), as in section 2.
2. `peak` = the largest finite per-step maximum logit over those three runs.
3. `tau = max(1, round(0.5 * peak))`.

The resulting number is committed in section 7 **before** any of seeds 0 to 3 runs. The clip uses
the repo's `apply_qk_clip`: after each optimizer step, a head whose measured maximum exceeds
`tau` has its q and k rows rescaled by `sqrt(tau / maximum)`. If `peak` is below 1, QK-clip would
be inert and the result says so.

## 5. Verdict rule (written before any run)

For each learning-rate multiple and each of `muon_clip`, `muon_perhead`, and each of three
metrics (spike count, run-maximum attention logit, final bits per byte; lower is better) the arm is
compared with `muon` on the four paired seeds: **different** only if the two four-seed ranges do
not overlap and the gap between them exceeds the wider range; otherwise "no measurable
difference". Diverged runs are excluded from a metric's ranges and counted in a separate column; if
a cell has fewer than two usable seeds in a pair it gets no verdict. Also reported, as description:
the paired mean difference, its standard error (`stats.paired_difference`) and a Student-t
95% interval. A null result (logits stay small, spikes do not separate) is an acceptable outcome.

## 6. Run

```bash
PYTHONPATH=src python docs/recipes/muon_stress.py calibrate
PYTHONPATH=src python docs/recipes/muon_stress.py run --tau TAU
```

Rows go to [`results/muon-stress.jsonl`](results/muon-stress.jsonl) with every per-step loss and
logit; checkpoints are deleted after scoring.

## 7. Calibration result and fixed threshold

Calibration, `muon` at the three rates, seed 100, validation text, one run each (committed before
seeds 0 to 3 started; the calibration rows are in the ledger):

| Run | Learning rate | Largest logit in training (any step) | Logit at the last step | Final validation bits per byte |
|---|---|---|---|---|
| `muon_x1` | 2e-3 | 40.75 | 35.25 | 0.9441 |
| `muon_x2` | 4e-3 | 158.0 | 146.0 | 0.9874 |
| `muon_x4` | 8e-3 | 3024.0 | 2688.0 | 1.2553 |

(The logits are measured under bf16 autocast, so large values are rounded to a coarse grid.) No run
diverged. `peak` = 3024, so by the rule of section 4 **`tau = 1512`**.

Consequence stated now, before the decision seeds: at 1x and 2x the logits of the calibration run stay
far below 1512, so `muon_clip` is expected to be inert there (identical updates to `muon`); only
the 4x runs can reach the threshold. The rule is kept as committed rather than tuned after seeing
the numbers. The decision seeds also run `muon_clip` at 1x and 2x to show that directly. A K2-style
smaller threshold is not run (budget): the clip's effect at thresholds below the largest logit
is therefore not tested here.

## 8. Known limits

- 11M parameters and 2,000 steps; Kimi's logits grew past 1,000 in a 9B-active model after tens of
  thousands of steps. Logits may never grow large here.
- The per-step loss is one batch, so the spike detector is noisy by construction (section 3).
- Gradient-norm statistics are not logged by `train` and are out of scope.

## 9. Results

36 decision runs (4 seeds x 3 arms x 3 rates) and 3 calibration runs, 1.85 GPU-hours of run wall clock
(about 3 minutes per run, one shared GPU). Every decision row carries the commit
`5812709` (protocol and threshold). No run diverged (no non-finite loss), so every cell has four usable
seeds. Rows, with every per-step loss and logit, are in
[`results/muon-stress.jsonl`](results/muon-stress.jsonl); the first three rows are the calibration
runs of section 7.

Final test bits per byte (lower is better):

| Arm | Rate | seed 0 | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|---|---|
| `muon` | 1x | 0.8958 | 0.8808 | 0.8843 | 0.8810 | 0.8855 |
| `muon_clip` | 1x | 0.8943 | 0.8810 | 0.8888 | 0.8820 | 0.8865 |
| `muon_perhead` | 1x | 0.8916 | 0.8854 | 0.8951 | 0.8841 | 0.8891 |
| `muon` | 2x | 0.9366 | 0.9320 | 0.9364 | 0.9336 | 0.9346 |
| `muon_clip` | 2x | 0.9392 | 0.9306 | 0.9368 | 0.9341 | 0.9352 |
| `muon_perhead` | 2x | 0.9564 | 0.9484 | 0.9418 | 0.9436 | 0.9475 |
| `muon` | 4x | 1.2183 | 1.1837 | 1.1934 | 1.1737 | 1.1923 |
| `muon_clip` | 4x | 1.1800 | 1.1785 | 1.1829 | 1.1665 | 1.1770 |
| `muon_perhead` | 4x | 1.2011 | 1.1968 | 1.1890 | 1.1711 | 1.1895 |

Spikes, count of events per run (section 3):

| Arm | Rate | seed 0 | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|---|---|
| `muon` | 1x | 8 | 12 | 12 | 7 | 9.8 |
| `muon_clip` | 1x | 10 | 11 | 12 | 8 | 10.2 |
| `muon_perhead` | 1x | 9 | 10 | 16 | 7 | 10.5 |
| `muon` | 2x | 11 | 14 | 18 | 8 | 12.8 |
| `muon_clip` | 2x | 9 | 14 | 14 | 10 | 11.8 |
| `muon_perhead` | 2x | 11 | 11 | 17 | 6 | 11.2 |
| `muon` | 4x | 35 | 44 | 39 | 36 | 38.5 |
| `muon_clip` | 4x | 35 | 45 | 49 | 35 | 41.0 |
| `muon_perhead` | 4x | 33 | 41 | 47 | 40 | 40.2 |

Run-maximum attention logit:

| Arm | Rate | seed 0 | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|---|---|
| `muon` | 1x | 40.75 | 38.5 | 37.5 | 38 | 38.7 |
| `muon_clip` | 1x | 40.5 | 39.5 | 39 | 39 | 39.5 |
| `muon_perhead` | 1x | 42 | 39.75 | 39 | 46 | 41.7 |
| `muon` | 2x | 150 | 157 | 179 | 212 | 174.5 |
| `muon_clip` | 2x | 191 | 170 | 214 | 204 | 194.8 |
| `muon_perhead` | 2x | 188 | 187 | 199 | 188 | 190.5 |
| `muon` | 4x | 2624 | 2592 | 2624 | 2048 | 2472.0 |
| `muon_clip` | 4x | 2176 | 1672 | 1720 | 1880 | 1862.0 |
| `muon_perhead` | 4x | 2624 | 3008 | 3216 | 2560 | 2852.0 |

Contrasts against `muon` at the same rate, paired by seed (the verdict is the range rule of section 5; "gap" is the gap between the two four-seed ranges, 0 when they overlap):

| Rate | Arm | Metric | Verdict | Gap | Wider range | Paired mean | SE | t 95% (3 df) |
|---|---|---|---|---|---|---|---|---|
| 1x | `muon_clip` | spikes | no measurable difference | 0 | 5 | +0.5 | 0.645 | -1.554 to +2.554 |
| 1x | `muon_clip` | max logit | no measurable difference | 0 | 3.25 | +0.8125 | 0.373 | -0.3754 to +2 |
| 1x | `muon_clip` | bpb | no measurable difference | 0.0000 | 0.0150 | +0.001025 | 0.00127 | -0.003026 to +0.005075 |
| 1x | `muon_perhead` | spikes | no measurable difference | 0 | 9 | +0.75 | 1.25 | -3.228 to +4.728 |
| 1x | `muon_perhead` | max logit | no measurable difference | 0 | 7 | +3 | 1.67 | -2.307 to +8.307 |
| 1x | `muon_perhead` | bpb | no measurable difference | 0.0000 | 0.0150 | +0.003571 | 0.00308 | -0.006241 to +0.01338 |
| 2x | `muon_clip` | spikes | no measurable difference | 0 | 10 | -1 | 1.29 | -5.109 to +3.109 |
| 2x | `muon_clip` | max logit | no measurable difference | 0 | 62 | +20.25 | 11.2 | -15.32 to +55.82 |
| 2x | `muon_clip` | bpb | no measurable difference | 0.0000 | 0.0086 | +0.0005157 | 0.000825 | -0.002109 to +0.00314 |
| 2x | `muon_perhead` | spikes | no measurable difference | 0 | 11 | -1.5 | 0.645 | -3.554 to +0.5543 |
| 2x | `muon_perhead` | max logit | no measurable difference | 0 | 62 | +16 | 13.8 | -28.02 to +60.02 |
| 2x | `muon_perhead` | bpb | no measurable difference | 0.0052 | 0.0147 | +0.01288 | 0.00324 | +0.002561 to +0.0232 |
| 4x | `muon_clip` | spikes | no measurable difference | 0 | 14 | +2.5 | 2.53 | -5.561 to +10.56 |
| 4x | `muon_clip` | max logit | no measurable difference | 0 | 576 | -610 | 184 | -1194 to -25.97 |
| 4x | `muon_clip` | bpb | no measurable difference | 0.0000 | 0.0446 | -0.01529 | 0.00774 | -0.03993 to +0.009351 |
| 4x | `muon_perhead` | spikes | no measurable difference | 0 | 14 | +1.75 | 2.59 | -6.505 to +10.01 |
| 4x | `muon_perhead` | max logit | no measurable difference | 0 | 656 | +380 | 132 | -39.05 to +799.1 |
| 4x | `muon_perhead` | bpb | no measurable difference | 0.0000 | 0.0446 | -0.00278 | 0.00621 | -0.02253 to +0.01697 |

All 18 contrasts read **no measurable difference** by the committed range rule.

### Reading

- **Higher rates hurt Muon a lot, and the logits explode with them.** With constant learning rate and
  no warm-up, mean test bits per byte go 0.886, 0.935, 1.192 at 1x, 2x, 4x (2e-3, 4e-3, 8e-3), and the run-maximum
  attention logit goes about 39, 175, 2,470. The 4x runs are not diverged (all losses stay finite)
  but are far worse than 1x. Spike events grow from about 10 to about 13 to about 39.
- **QK-clip (tau = 1512) was inert at 1x and 2x**, as stated in section 7: the logits there never
  reach 1512, so no head was rescaled. The differences between `muon` and `muon_clip` at 1x and 2x
  (for instance the run-maximum logit differs by up to 41 at 2x, bits per byte by up to 0.0045)
  therefore measure how much two nominally identical runs differ here, which is the noise floor of
  this harness. [INFERENCE] The source is non-deterministic GPU arithmetic amplified by training
  dynamics; it was not isolated.
- **At 4x the clip acted** and lowered the run-maximum logit in every pair (mean -610, from about
  2,470 to about 1,860; per-seed -448, -920, -904, -168) and the mean bits per byte by 0.015 (every
  seed lower: -0.038, -0.005, -0.011, -0.007), but the ranges overlap (the 4x seed range is 0.045 wide), so
  by the committed rule this is no measurable difference. It is a direction worth a larger test, not a result.
  The clip also did not reduce spike events (+2.5 on average). Threshold 1512 is above 40 times
  the logit scale at the best learning rate, so it is a protection against extreme growth, not a
  regulariser; a smaller threshold was not tested (section 7).
- **Per-head orthogonalisation** did not reduce spikes or the maximum logit at any rate (4x maximum logit:
  +380 on average, ranges overlap). At 2x it was worse on every seed, by 0.013 bits per byte on average
  (+0.020, +0.016, +0.005, +0.010; interval +0.003 to +0.023), but the range rule's gap (0.0052)
  does not exceed the wider range (0.0147), so the committed verdict is "no measurable difference".
  [INFERENCE] a small harm at 2x is plausible; four seeds cannot confirm it.
- The spike detector counts about 10 events even at 1x (section 3 predicted a noisy detector): it
  separates the 4x regime (about 39) from the rest but not the arms from each other.

### Unverified or limited

- 11M parameters, 2,000 steps, constant learning rate. K2's regime (large model, tens of thousands of
  steps, logits above 1,000 at the best learning rate) is not reproduced; here large logits appear
  only at 4x the best rate.
- The threshold was set by the committed rule (half of the largest logit of three calibration runs),
  so clipping touched only the 4x runs. Nothing is learnt about clipping at lower thresholds.
- Maximum logits are measured under bf16 autocast (coarse at large values), on the forward pass
  of each step, before that step's update and clip.
