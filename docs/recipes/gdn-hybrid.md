# Gated-delta / attention 3:1 hybrid (issue #69)

**Status: measured. Protocol commit `4f520b5833fa` (sections 1 to 6), committed before any
decision seed; the results are section 7.**
Study page: [`../study/02-architectures.md`](../study/02-architectures.md), arm b. Harness:
[`arch_exp.py`](arch_exp.py), driver [`gdn_hybrid.py`](gdn_hybrid.py), task code
[`../../src/minigpt/passkey.py`](../../src/minigpt/passkey.py).

## 1. Question

At equal parameters and equal training tokens, does a 3:1 mix of gated-delta (linear-attention)
layers and attention layers change held-out bits per byte, or recall of a hidden passkey at four
times the training length, compared with an attention-only model? No speed claim: the gated-delta
recurrence is a pure-PyTorch loop over time steps; its tokens per second are recorded only.

## 2. Setup (fixed before any decision seed)

| Item | Value |
|---|---|
| Data, metric | As in [`speedrun-muon.md`](speedrun-muon.md): TinyStories slice, final-step bits per byte on the test text, `leaderboard.score_text` over the plain text (no passkeys). **The scoring windows are 64 tokens** (the training length of this recipe), so the absolute bits per byte are higher than in the 256-token recipes and are comparable only within this recipe. |
| Models | 4 layers, width 384, 6 heads, RMSNorm, RoPE, SwiGLU, tied embedding, no dropout, bf16, AdamW. `attention`: four attention layers, `d_ff` 1024, 7,490,432 parameters. `gdn_hybrid` (`--attn-type gdn`): layers 0 to 2 gated-delta, layer 3 attention (3:1), `d_ff` 928, 7,504,868 parameters (+0.19%). |
| Budget | 1,500 steps of 64 windows x 64 tokens = 6.1M tokens, cosine to 0.1, warmup 75 steps, grad clip 1.0, weight decay 0.1. |
| Passkey in training | Half of the training windows are synthetic passkey sequences (`PasskeyMixLoader`): TinyStories filler, "The pass key is K. Remember it." at a random depth, then "What is the pass key? The pass key is K." with K four random digits. Both arms see the same mixture. |
| Recall test | `passkey_accuracy` on held-out filler: 200 sequences at 64 tokens (the training length) and 200 at 256 tokens (4x), statement depth cycling through 10%, 50% and 90%. A sequence passes when the greedy token at every key position is correct (teacher-forced). Chance is below 10^-3. The 4x model is the trained weights loaded into a config whose `context_length` is 256; RoPE tables and masks are rebuilt, nothing else changes. |
| Seeds | 100 for the learning-rate search (validation filler and text); 0, 1, 2, 3 for the decision. A seed fixes initialisation, data order and the passkey stream. |

### Why this scale (shrink decided before running, from timing and learnability probes)

The first plan was 256-token windows. A 60-step timing run showed the gated-delta scan at 5.8k
tokens per second against 179k for attention (1.4 s per step; the scan is a Python loop over every
token position), so 7 hybrid runs would take over four GPU-hours. The cost grows with the
context length, not the batch, so training uses 64-token windows with 64 per step. At 256 tokens
and 600 steps, and at 128 tokens and 4,000 steps with 50% passkeys, the attention model did not
learn the task (accuracy 0 on 200 sequences, seed 100, single probes); at 64 tokens and 1,500 to 2,000 steps
with 50% passkeys it did (0.975 to 1.0 at 64 tokens). These probes used seed 100 and the
validation filler; they fixed the scale below and are not decision runs. One hybrid run then costs
about 11 minutes; the whole recipe is about 1.5 GPU-hours.

## 3. Learning rate per arm

As in [`speedrun-muon.md`](speedrun-muon.md) section 3: seed 100, validation text, grid 5e-4, 1e-3,
2e-3, at most two extensions of a factor 2 towards an edge, chosen by code from the ledger on
validation bits per byte. The passkey accuracies of the seed-100 runs are logged but not used to
choose the rate.

## 4. Verdict rule (written before any decision seed)

Three metrics, each on the four paired seeds, arm `gdn_hybrid` against `attention`:

1. **bits per byte** (lower is better): different only if the four-seed ranges do not overlap and
   the gap between them exceeds the wider range.
2. **passkey accuracy at 64 tokens** and 3. **at 256 tokens** (higher is better; n = 200 per
   seed): the same range rule, and in addition the gap must exceed 0.05 (the binomial
   resolution of n = 200 is about 0.035 at 50%).

Otherwise "no measurable difference". Also reported as description: paired means, standard errors
(`stats.paired_difference`) and Student-t 95% intervals with 3 degrees of freedom. If an arm
scores under 0.05 at 64 tokens on every seed, its 256-token number cannot support a recall claim and
the result says so. A null is acceptable.

## 5. Run

```bash
PYTHONPATH=src python docs/recipes/gdn_hybrid.py
```

Rows go to [`results/gdn-hybrid.jsonl`](results/gdn-hybrid.jsonl); checkpoints are deleted after scoring.

## 6. Known limits

- 7.5M parameters, 6M tokens, 64-token windows, one corpus: the published hybrids are 1,000 to
  10,000 times larger and trained on long sequences. At these lengths a recurrent state has no cost
  advantage; only quality is compared.
- Recall at 4x depends on how RoPE attention extrapolates beyond its training length in both arms;
  the single dense layer of the hybrid and the four of the baseline extrapolate differently from
  the recurrent layers, and a failure is not specific to either layer type. [INFERENCE]
- The recall task is synthetic, with digits in a fixed template; it says nothing about natural
  retrieval. Half of the training windows are passkeys, so the bits per byte of both arms are
  worse than a stories-only run would give.

## 7. Results

Run on the Korea server, GPU 2 (shared with another user's job), 2026-12-02, from the protocol
commit `4f520b5833fa` merged with `main` (`7d80643`, which added the harness helpers the driver
imports; the recipe and driver are unchanged from the protocol commit). 26 runs (3 search rates
per arm on seed 100, 4 decision seeds per arm), all completed and scored, no crash; 1.43 hours of
wall clock on one GPU. Final-step models. Ledger:
[`results/gdn-hybrid.jsonl`](results/gdn-hybrid.jsonl), summary:
[`results/gdn-hybrid.summary.json`](results/gdn-hybrid.summary.json).

Learning-rate search (seed 100, validation text; bits per byte, then passkey accuracy at 64 / 256
tokens, logged and not used for the choice):

| Arm | 5e-4 | 1e-3 | 2e-3 | Chosen |
|---|---|---|---|---|
| `attention` | 1.1707 (1.000 / 0.050) | **1.1582** (0.975 / 0.100) | 1.1683 (0.000 / 0.000) | 1e-3 |
| `gdn_hybrid` | 1.1912 (0.000 / 0.000) | **1.1769** (0.000 / 0.000) | 1.1840 (0.000 / 0.000) | 1e-3 |

The best rate sits inside the grid for both arms, so no extension ran.

Decision runs at 1e-3 (test text; seeds 0, 1, 2, 3 for both arms):

| Metric | Arm | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Range | Mean |
|---|---|---|---|---|---|---|---|
| Bits per byte | `attention` | 1.1057 | 1.1062 | 1.1057 | 1.1065 | 1.1057-1.1065 | 1.1060 |
| | `gdn_hybrid` | 1.1214 | 1.1226 | 1.1235 | 1.1271 | 1.1214-1.1271 | 1.1237 |
| Passkey, 64 tokens | `attention` | 0.985 | 1.000 | 0.965 | 0.000 | 0.000-1.000 | 0.7375 |
| | `gdn_hybrid` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000-0.000 | 0.000 |
| Passkey, 256 tokens | `attention` | 0.115 | 0.050 | 0.295 | 0.000 | 0.000-0.295 | 0.1150 |
| | `gdn_hybrid` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000-0.000 | 0.000 |

Verdicts by the rule of section 4, `gdn_hybrid` against `attention`:

| Metric | Gap, wider range | Verdict | Paired mean difference, SE, 95% interval (3 df) |
|---|---|---|---|
| Bits per byte | 0.0150, 0.0057 | **`gdn_hybrid` worse** (ranges do not overlap, gap is 2.6 times the wider range, same sign on every seed) | +0.0176, 0.0011, [+0.0141, +0.0211] |
| Passkey at 64 tokens | ranges overlap | no measurable difference | -0.7375, 0.2459, [-1.520, +0.045] |
| Passkey at 256 tokens | ranges overlap | no measurable difference | -0.1150, 0.0645, [-0.320, +0.090] |

Per-seed paired bits-per-byte differences (hybrid minus attention): +0.0157, +0.0163, +0.0178,
+0.0206.

Descriptions (one run per seed on a shared card, not a ranking):

| Arm | Parameters | FLOPs per token (estimate) | Train seconds per run | Tokens per second (median) | Peak CUDA MiB |
|---|---|---|---|---|---|
| `attention` | 7,490,432 | 46.1M | 62-66 | 98,070 | 530 |
| `gdn_hybrid` | 7,504,868 | 46.2M | 615-651 | 9,749 | 1,284 |

### Reading

- **Bits per byte: the hybrid is worse by about 0.018 (1.6%) on every seed**, clear of the seed
  ranges (0.0008 and 0.0057 wide). This is at 64-token windows with half of the training windows
  being passkey sequences, so the bits per byte are those of a mixed-task model scored on stories
  only; it is a statement about this scale and mix, not about the published hybrids.
- **Recall: no measurable difference by the stated rule, but the rule is blind here.** Three of four
  attention seeds learned the passkey task at 64 tokens (0.965 to 1.000); the fourth did not (0.000).
  The hybrid scored 0.000 on all four seeds, and on all three learning rates of the search. The
  seed ranges overlap because of that one attention seed, so the rule says "no measurable
  difference"; the data are 3 of 4 attention runs solved against 0 of 4 hybrid runs and the claim
  limited to that count. Because the hybrid scored under 0.05 at 64 tokens on every seed, its
  256-token number (0.000 everywhere) supports no recall claim, as the protocol states. At 256
  tokens the attention models that solved the task at 64 scored 0.050 to 0.295, so even for
  attention, recall at 4x the training length is weak.
- [INFERENCE] The hybrid's failure to learn the task may come from the layout: with the 3:1 rule
  the single attention layer is the last layer (layer 3), so no attention layer sits below it to
  build an induction-style previous-token pattern, and the gated-delta layers had to carry the
  copy. A hybrid with the attention layer earlier or with more layers, or longer training, may
  behave differently; none of these was run.
- Cost: the pure-PyTorch gated-delta scan trains about 10 times slower per token (9.7k against
  98k tokens per second) and holds 2.4 times the peak memory. The estimated FLOPs per token are
  equal (46.2M against 46.1M, the estimate does not count the recurrence's sequential work); no
  speed claim is made.
- Not tested: longer training, other layer placements, other scales, other recall tasks, or the
  chunked kernel the published hybrids use.
