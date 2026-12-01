# Differential attention as an exploratory comparator, with an A/A control (issue #75)

**Status: measured. Protocol commit `7bc17d5e57917aa038145ac86673ef3d6fe3e38d` (sections 1 to 7), committed before any run;
the results are section 8.**
Study page: [`../study/02-architectures.md`](../study/02-architectures.md), arm h. Harness:
[`arch_exp.py`](arch_exp.py), driver [`diff_attn.py`](diff_attn.py), layer
`minigpt.differential`.

## 1. Question

Does differential attention (two separately normalised softmax maps subtracted, learned lambda,
per-head output normalisation) change held-out bits per byte at the same parameters and training
tokens, **and** does the harness report "no measurable difference" when the same baseline is
compared with itself?

## 2. Setup (fixed before any run)

| Item | Value |
|---|---|
| Data, budget, optimizer | As in [`speedrun-muon.md`](speedrun-muon.md): TinyStories slice, final-step test bits per byte, 2,000 steps of 32 x 256 tokens, cosine to 0.1, warmup 100, AdamW, bf16, 6 layers, width 384, context 256, RMSNorm, RoPE, SwiGLU. |
| `baseline` | Dense attention, 6 heads: 11,038,848 parameters. |
| `differential` | `--attn-type differential`: 3 heads that each own two query/key maps of width 64 and a value of width 128, so the projection matrices equal dense attention's; plus lambda vectors and a per-head RMSNorm: 11,041,152 parameters (+2,304, +0.02%). Parameters, not heads, are matched. |
| `baseline_aa` | The **same baseline configuration** run on different seeds: the learning-rate search uses seed 1100 and decision pair `s` uses seed 1000 + s. Each arm and the A/A copy get the identical selection budget (three rates, at most two extensions). |
| Seeds | Search seed 100 (1100 for the A/A copy), validation text; decision pairs 0, 1, 2, 3 (A/A copy: 1000 to 1003). |

The first three seeds would be the "exploratory screening" of the issue and a fourth adds the
adoption check; here all four are run at once and judged by the rule below, so there is no
separate screening stage and no multiplicity correction. The differential arm is one exploratory
comparator, not an adoption decision.

## 3. Learning rate per arm

As in [`speedrun-muon.md`](speedrun-muon.md) section 3: seed 100 (A/A copy: 1100), validation text, grid
5e-4, 1e-3, 2e-3, at most two extensions of a factor 2 towards an edge, chosen by code. The number
of rates tried per arm is reported.

## 4. Verdict rule (written before any run)

Three contrasts on final-step test bits per byte, four pairs each: `baseline_aa` against
`baseline` (**the negative control**), `differential` against `baseline`, and `differential`
against `baseline_aa`. A contrast is "different" only if the two four-seed ranges do not overlap
and the gap between them exceeds the wider range; otherwise "no measurable difference".

- The harness passes its negative control if the A/A contrast reads "no measurable difference".
  If it reads "different", the harness has a false-positive problem at this seed count and every
  other contrast in this recipe is void.
- A "differential lower" verdict is a finding to check at larger scale, not proof of a bug: the
  method is published and may help. A "differential higher" or "no measurable difference" verdict
  is reported as it stands.

Also reported as description: paired means, standard errors (`stats.paired_difference`) and
Student-t 95% intervals with 3 degrees of freedom.

## 5. Implementation and numerical checks

- The two-softmax reference, causality, cache and SDPA-versus-manual agreement of the layer are
  covered by `tests/test_minigpt_differential.py` (run again at this commit).
- On every final-step model of the decision and search runs the driver also records, on 8 held-out
  windows: the maximum absolute logit difference between the fused (SDPA) and the manual attention
  path in float32 and under bf16 autocast (the training dtype), the matching difference in mean
  cross-entropy, the maximum difference between a cached incremental forward (32-token prefill then
  single tokens up to 96) and the full forward in float32, and a second `score_text` of the same text
  with batch size 4 instead of 32 (**repeated evaluation**: it only changes accumulation order). The
  same numbers are taken for the dense baseline for scale.
- No speed claim: the SDPA path calls the fused kernel twice per layer. Tokens per second and peak
  memory are measurements of this code on a shared GPU.

## 6. Run

```bash
PYTHONPATH=src python docs/recipes/diff_attn.py
```

Rows go to [`results/diff-attn.jsonl`](results/diff-attn.jsonl); checkpoints are deleted after scoring.

## 7. Known limits

- 11M parameters, 16M tokens, one corpus. Published gains are at 3B parameters and 1T tokens; the
  small-scale preprint found a mean 30M-parameter gap of 0.016 nats with a spread of 0.023.
- The A/A copy tests this harness at four seeds; it cannot certify the rule at other seed counts.

## 8. Results

Run on the Korea server, GPU 2 (shared with another user's job), 2026-12-02, from the protocol
commit `7bc17d5e57917aa038145ac86673ef3d6fe3e38d` unchanged. 22 runs (3, 4 and 3 search rates for
`baseline`, `baseline_aa`, `differential`; four decision pairs each), all completed and scored, no
crash; 0.52 hours of wall clock. Final-step models. Ledger:
[`results/diff-attn.jsonl`](results/diff-attn.jsonl), summary:
[`results/diff-attn.summary.json`](results/diff-attn.summary.json).

Learning-rate search (validation text, bits per byte; the search seed is 100, or 1100 for the A/A
copy):

| Arm | 5e-4 | 1e-3 | 2e-3 | 4e-3 | Chosen |
|---|---|---|---|---|---|
| `baseline` | 0.9427 | **0.9329** | 0.9389 | - | 1e-3 |
| `baseline_aa` | 0.9308 | 0.9271 | **0.9265** | 0.9971 | 2e-3 |
| `differential` | 0.9232 | **0.9124** | 0.9304 | - | 1e-3 |

The A/A copy's best rate was at the upper edge of the grid, so one extension ran (4e-3, much
worse); the other two arms had their best rate inside the grid. The two copies of the same
baseline therefore chose different rates (1e-3 and 2e-3): 0.0064 apart on the validation text of the two
different search seeds, which is itself a measure of the noise of a one-seed search.

Decision runs (test text, bits per byte; pair `s` uses seed `s`, the A/A copy seed 1000 + `s`):

| Arm | Rate | Pair 0 | Pair 1 | Pair 2 | Pair 3 | Range | Mean |
|---|---|---|---|---|---|---|---|
| `baseline` | 1e-3 | 0.8708 | 0.8647 | 0.8818 | 0.8681 | 0.8647-0.8818 | 0.8713 |
| `baseline_aa` | 2e-3 | 0.8699 | 0.8670 | 0.8629 | 0.8696 | 0.8629-0.8699 | 0.8674 |
| `differential` | 1e-3 | 0.8683 | 0.8634 | 0.8656 | 0.8509 | 0.8509-0.8683 | 0.8620 |

Verdicts by the rule of section 4:

| Contrast | Gap, wider range | Verdict | Mean difference, SE, 95% interval (3 df) | Per-pair differences |
|---|---|---|---|---|
| `baseline_aa` vs `baseline` (**negative control**) | ranges overlap, 0.0171 | no measurable difference | -0.0040, 0.0050, [-0.0199, +0.0120] | -0.0009, +0.0023, -0.0189, +0.0016 |
| `differential` vs `baseline` | ranges overlap, 0.0174 | no measurable difference | -0.0093, 0.0043, [-0.0229, +0.0043] | -0.0025, -0.0013, -0.0162, -0.0172 |
| `differential` vs `baseline_aa` | ranges overlap, 0.0174 | no measurable difference | -0.0053, 0.0047, [-0.0202, +0.0095] | -0.0016, -0.0036, +0.0027, -0.0187 |

The harness passes its negative control: two copies of the same baseline, different seeds and
independently searched rates, read "no measurable difference". (The A/A copy is paired with
`baseline` by index only; its seeds differ, so those differences are not paired in any
seed-sharing sense.)

Numerical checks on every final-step model (22 models; range over the models, absolute values;
the `baseline` and `baseline_aa` rows are the dense scale for comparison):

| Check | `baseline` | `baseline_aa` | `differential` |
|---|---|---|---|
| Rescored with batch 4 instead of 32: largest bits-per-byte change | 2.2e-8 | 1.5e-8 | 7.5e-9 |
| Fused (SDPA) vs manual attention, float32: max logit difference | 2.1e-5 to 2.5e-5 | 1.9e-5 to 6.2e-5 | 1.9e-5 to 2.4e-5 |
| Same, bf16 autocast: max logit difference | 0.12 to 0.19 | 0.12 to 0.92 | 0.12 to 0.19 |
| Same, mean cross-entropy difference, float32 / bf16 | 0 to 2.4e-7 / 3.5e-5 to 3.0e-4 | 0 to 2.4e-7 / 3.7e-5 to 3.4e-4 | 0 to 2.4e-7 / 7.7e-5 to 3.5e-4 |
| Cached incremental forward vs full forward: max logit difference | 6.7e-6 to 9.5e-6 | 6.7e-6 to 1.6e-5 | 7.6e-6 to 9.5e-6 |
| Mean absolute logit (scale) | 3.7 to 4.8 | 3.7 to 5.4 | 3.7 to 4.9 |

The differential layer's arithmetic differences are the same size as the dense layer's, in both
precisions. The 0.12 bf16 logit difference is bf16 rounding of logits of size 4 to 5 and equally
present in the dense baseline; it moves the mean cross-entropy by at most 3.5e-4 nats. The
largest values of `baseline_aa` (0.92, 6.2e-5) belong to its rate-4e-3 search run, the diverging
one. The two-softmax reference, causality, cache and SDPA-versus-manual tests of
`tests/test_minigpt_differential.py` are part of the repository test suite that CI runs on this PR.

Descriptions (one run per pair on a shared card, not a ranking):

| Arm | Parameters | FLOPs per token (estimate) | Train seconds per run | Tokens per second (median of 4) | Peak CUDA MiB |
|---|---|---|---|---|---|
| `baseline` | 11,038,848 | 73.3M | 70-83 | 200,397 | 1,291 |
| `baseline_aa` | 11,038,848 | 73.3M | 82 | 200,169 | 1,291 |
| `differential` | 11,041,152 (+0.02%) | 73.3M | 84-85 | 193,561 | 1,523 |

### Reading

- **No measurable difference between differential attention and the baseline** in this setup, by
  the pre-committed rule. All four paired differences are below zero (mean -0.0093 bits per byte,
  about 1.1%), but the two large ones (-0.0162, -0.0172) involve a high `baseline` seed-2 run (0.8818 against
  0.8647-0.8708 for the other seeds) and a low differential seed-3 run (0.8509); the arms' ranges (0.0171 and 0.0174 wide) are as wide as the
  gap, and the 95% interval contains zero. This is a hint worth a larger test, not a finding.
- **Spread, as measured by the control:** two copies of one baseline differ by up to 0.019 in
  a pair and by 0.0040 on average; the seed-to-seed range of one arm is 0.007 to 0.017.
  A difference of 0.01 between arms at four seeds is inside that noise.
- Final training losses of the decision runs are within 0.016 of the baseline's at every pair (differential 1.288, 1.431, 1.339, 1.318; baseline 1.287, 1.426, 1.355, 1.327): there is no
  training-loss advantage either. [INFERENCE] Whether the method's published gains need more tokens or
  a larger model (3B parameters, 1T tokens) is not tested here.
- Cost: about 3% fewer tokens per second (193.6k against 200.4k, two fused-kernel calls per
  layer) and 18% more peak memory; the parameter increase is 0.02%. This is a measurement of this
  code on a shared card, not a speed claim.
- The A/A copy chose a different learning rate than the baseline (2e-3 against 1e-3), so any
  comparison of arms with rates chosen from a single seed carries that selection noise.
