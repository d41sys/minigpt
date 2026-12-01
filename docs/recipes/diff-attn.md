# Differential attention as an exploratory comparator, with an A/A control (issue #75)

**Status: protocol committed before any run. No result is in this file yet.**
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
