# Muon stability stress test: QK-clip and per-head orthogonalisation (issue #68)

**Status: protocol (sections 1 to 6) committed before any run; threshold fixed in section 7 from the seed-100 calibration, before any decision seed; results in section 9 once run.**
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
