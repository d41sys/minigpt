# Gated-delta / attention 3:1 hybrid (issue #69)

**Status: protocol committed before any decision seed ran. No result is in this file yet.**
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
