# Dense against MoE at equal active and at equal total parameters (issue #70)

**Status: measured. Protocol commit `a56c5632b7e4679228169540769802dd5096c489` (sections 1 to 6), committed before any
run; the results are section 7.**
Study page: [`../study/02-architectures.md`](../study/02-architectures.md), arm c. Harness:
[`arch_exp.py`](arch_exp.py), driver [`moe_dense.py`](moe_dense.py). Earlier toy result this
repeats cleanly: [`deepseek-v4.md`](deepseek-v4.md#size-matched-dense-controls) (there, MoE came with
other V4 changes at once).

## 1. Question

Does a mixture-of-experts feed-forward layer lower held-out bits per byte compared with a dense
model of (a) the same parameters used per token (active) and (b) the same total parameters, at
the same training tokens? Tokens per second and expert load balance are measured beside it.

## 2. Setup (fixed before any run)

| Item | Value |
|---|---|
| Data, metric, budget, optimizer | As in [`speedrun-muon.md`](speedrun-muon.md): TinyStories slice, final-step bits per byte on the test text, 2,000 steps of 32 x 256 tokens, cosine to 0.1, warmup 100, AdamW. |
| Backbone | 6 layers, width 384, 6 heads, context 256, RMSNorm, RoPE, tied embedding, no dropout, bf16. |
| `dense_active` | SwiGLU feed-forward, `d_ff` 1024: 11,038,848 parameters. |
| `moe` | Every feed-forward is 1 shared + 8 routed experts, top 2, expert width 336 (`--n-experts 8 --n-shared-experts 1 --moe-top-k 2 --moe-d-ff 336`), bias-based balancing (rate 0.01) and the sequence balance loss 1e-3 of the repo's toy MoE. 24,923,712 total, 10,951,104 active parameters (`count_parameters(active=True)`); the dense twin above is within +0.8% of the active count. |
| `dense_total` | SwiGLU feed-forward, `d_ff` 3008: 24,776,064 parameters (-0.6% of the MoE total). |
| Seeds | 100 for the learning-rate search (validation text); 0, 1, 2, 3 for the decision. |

Budget, from a 60-step timing probe before any run (seed 99, not a decision run): about 48k tokens
per second for `moe` (6 minutes per run), 106k for `dense_total` (2.6 minutes), and the 90 seconds
of the `speedrun-muon.md` baseline for `dense_active`. Three to five search runs and four decision runs per arm
come to about 1.5 GPU-hours, within the 2-hour limit; nothing is shrunk.

The toy MoE loops over experts in Python, so its tokens per second is a statement about this code,
not about MoE kernels. 8 experts at width 336 are far from the 128 to 896 fine-grained experts of
the labs.

## 3. Learning rate per arm

As in [`speedrun-muon.md`](speedrun-muon.md) section 3, one search per arm (so the MoE is not run at the
dense rate): seed 100, validation text, grid 5e-4, 1e-3, 2e-3, at most two extensions of a factor 2.

## 4. Verdict rule (written before any run)

Two contrasts on final-step test bits per byte, four paired seeds each: `moe` against
`dense_active` (equal active parameters) and `moe` against `dense_total` (equal total parameters).
Different only if the arms' four-seed ranges do not overlap and the gap between them exceeds the
wider range; otherwise "no measurable difference". The two contrasts are reported separately and
may point in different directions; that is the point. Also reported as description: paired means,
standard errors (`stats.paired_difference`), Student-t 95% intervals with 3 degrees of freedom.

Measurements without a verdict (one run per seed, one shared GPU, so they are measurements of this
code and not a ranking): parameters (total and active), estimated training FLOPs per token
(`6 N_active + 12 L d T`), tokens per second, peak memory, and expert load in the last training
step of each MoE layer: busiest expert over the mean, and the number of experts that received less
than a tenth of the mean.

## 5. Run

```bash
PYTHONPATH=src python docs/recipes/moe_dense.py
```

Rows go to [`results/moe-dense.jsonl`](results/moe-dense.jsonl); checkpoints are deleted after scoring.

## 6. Known limits

- 11M parameters (25M total for the larger two), 16M tokens: the labs' MoE results are at 10^9 to 10^12.
- The load statistic is the last training step only (8,192 tokens x top 2), not an average over training.
- Equal tokens, not equal wall-clock: the MoE costs several times more time here.

## 7. Results

Run on the Korea server, GPU 3 (a card with no other job), 2026-12-02, from the protocol commit
`a56c5632b7e4679228169540769802dd5096c489`. 22 runs (3, 4 and 3 search rates for `dense_active`,
`moe`, `dense_total`; four decision seeds each), all completed and scored, no crash; 0.86 hours of
wall clock. Final-step models. Ledger: [`results/moe-dense.jsonl`](results/moe-dense.jsonl),
summary: [`results/moe-dense.summary.json`](results/moe-dense.summary.json).

**Deviation (after the runs, summary step only).** The driver's closing summary asked every arm for
the MoE load statistics, so after the last run it raised `KeyError: 'moe_max_over_mean'` for the
dense arms (six identical retries of the resumable launcher, each skipping every finished run). The fix, made after the 22 runs and before
reading the contrasts, restricts those two measurements to the `moe` arm in
`moe_dense.py`; the arms, rates, seeds, rule and metric are unchanged, and the summary was
regenerated from the ledger without training.

Learning-rate search (seed 100, validation text; bits per byte):

| Arm | 5e-4 | 1e-3 | 2e-3 | 4e-3 | Chosen |
|---|---|---|---|---|---|
| `dense_active` | 0.9427 | **0.9329** | 0.9389 | - | 1e-3 |
| `moe` | 0.9256 | 0.9159 | **0.9126** | 0.9950 | 2e-3 |
| `dense_total` | 0.9252 | **0.9069** | 0.9204 | - | 1e-3 |

The MoE's best rate was at the upper edge, so one extension ran (4e-3, much worse); the other arms'
best rates were inside the grid. The MoE prefers a rate twice the dense models'.

Decision runs (test text, bits per byte, seeds 0 to 3):

| Arm | Rate | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Range | Mean |
|---|---|---|---|---|---|---|---|
| `dense_active` (11.0M) | 1e-3 | 0.8708 | 0.8647 | 0.8818 | 0.8681 | 0.8647-0.8818 | 0.8713 |
| `moe` (24.9M total, 11.0M active) | 2e-3 | 0.8594 | 0.8457 | 0.8568 | 0.8514 | 0.8457-0.8594 | 0.8533 |
| `dense_total` (24.8M) | 1e-3 | 0.8545 | 0.8497 | 0.8500 | 0.8496 | 0.8496-0.8545 | 0.8509 |

Verdicts by the rule of section 4:

| Contrast | Gap, wider range | Verdict | Mean difference (moe minus dense), SE, 95% interval (3 df) | Per-seed differences |
|---|---|---|---|---|
| `moe` vs `dense_active` (equal active) | 0.0053, 0.0171 | no measurable difference | -0.0180, 0.0028, [-0.0270, -0.0090] | -0.0114, -0.0190, -0.0250, -0.0167 |
| `moe` vs `dense_total` (equal total) | ranges overlap, 0.0137 | no measurable difference | +0.0024, 0.0024, [-0.0051, +0.0099] | +0.0049, -0.0040, +0.0068, +0.0018 |

Descriptions (one run per seed on one card with no other job, not a ranking; this MoE loops over
experts in Python):

| Arm | Parameters (total / active) | FLOPs per token (estimate) | Train seconds per run | Tokens per second (median of 4) | Peak CUDA MiB |
|---|---|---|---|---|---|
| `dense_active` | 11,038,848 / 11,038,848 | 73.3M | 82 | 200,122 | 1,293 |
| `moe` | 24,923,712 / 10,951,104 | 72.8M | 188-198 | 83,423 | 1,846 |
| `dense_total` | 24,776,064 / 24,776,064 | 155.7M | 81-82 | 201,210 | 2,229 |

Expert load in the last training step of the decision runs (6 MoE layers x 4 seeds): the busiest
expert got 1.02 to 1.16 times the mean load (largest 1.16, layer 0 of seed 3) and no expert got
under a tenth of the mean (`moe_starved` is 0 in all 24 layer-runs). The bias-based balancing kept the load
nearly uniform; this is the last step only, not an average over training.

### Reading

- **At equal active parameters the MoE is lower on every seed (by 0.011 to 0.025, mean 0.018, 2.1%)
  and the 95% interval excludes zero, but the pre-committed rule reads "no measurable
  difference"**: the MoE's four seeds (0.8457-0.8594) are below the dense ones (0.8647-0.8818), gap
  0.0053, yet the dense range is 0.0171 wide because of one high seed (0.8818). The rule is
  conservative here and the data are a consistent paired gain of about 0.018 that the rule does not certify.
- **At equal total parameters no measurable difference**: the MoE (24.9M) and the dense model of the
  same total (24.8M) are within 0.0024 on average, with the sign changing across seeds.
  The dense model with the same total parameters costs 2.1 times the FLOPs per token (155.7M against
  72.8M, estimate), so at equal training tokens the MoE reaches about the same bits per byte at
  less than half the estimated compute; the measured time is the reverse (about 2.4 times slower
  per token than the dense models, from the Python loop over experts, so not a statement about MoE kernels).
- Read together: here the MoE behaves like a dense model of its total parameters at the FLOPs of
  its active parameters, to within the noise of four seeds; extra total parameters help at equal
  tokens, and the MoE is the cheaper way of having them. [INFERENCE] This is the expected
  pattern for 8 coarse experts with near-uniform load; it is not tested against other expert counts
  or sizes.
- Not tested: longer training, other expert counts or widths (the labs use 128 to 896 fine-grained experts), load
  balance averaged over training, and equal wall-clock.
