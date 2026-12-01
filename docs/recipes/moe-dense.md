# Dense against MoE at equal active and at equal total parameters (issue #70)

**Status: protocol committed before any run. No result is in this file yet.**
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
