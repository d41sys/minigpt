# Masked diffusion language model against autoregressive (issue #71)

**Status: protocol committed before any run. No result is in this file yet.**
Study page: [`../study/02-architectures.md`](../study/02-architectures.md), arm d. Harness:
[`arch_exp.py`](arch_exp.py), driver [`mdlm.py`](mdlm.py), bound scorer
`minigpt.diffusion.score_text_bound`, trainer and sampler `minigpt.diffusion`.

## 1. Question

At equal parameters, equal training steps and equal tokens seen, how does the bits-per-byte
**upper bound** of a masked diffusion language model compare with the exact bits per byte of an
autoregressive model, and how do samples from the diffusion model at 8, 32 and 128 sampling steps
compare in quality?

## 2. Setup (fixed before any run)

| Item | Value |
|---|---|
| Data, budget, optimizer | As in [`speedrun-muon.md`](speedrun-muon.md): TinyStories slice, 2,000 steps of 32 windows x 256 tokens (16.4M tokens seen in both arms), cosine to 0.1, warmup 100, AdamW, bf16. |
| Network | 6 layers, width 384, 6 heads, context 256, RMSNorm, RoPE, SwiGLU, tied embedding, no dropout. Both arms use a vocabulary of 1,025: the 1,024 tokenizer ids plus one `[MASK]` row, so both have 11,039,232 parameters. The AR arm never uses the extra row. |
| `ar` | Causal attention, next-token cross-entropy (`minigpt.train.train`). |
| `mdlm` | The same network with `causal=False` (bidirectional), trained with `minigpt.diffusion.train_diffusion`: each sequence gets a masking rate t ~ U(0.001, 1), tokens are masked independently with probability t, the loss is the masked cross-entropy weighted by 1/t (the MDLM negative ELBO for the linear schedule). One micro-batch per step. |
| Seeds | 100 for the learning-rate search; 0, 1, 2, 3 for the decision. |

"Equal tokens" means the same 8,192-token windows per step; the diffusion model is supervised on
only the masked part of each window (half, on average), so it receives less signal per step by
construction. Equal compute per step also holds (same network, same sequence length).

## 3. The comparison metric, and why it is not exactly comparable

For the AR arm the metric is `leaderboard.score_text` bits per byte of the final-step model on the
test text, exactly as in every other recipe. For the diffusion arm
`diffusion.score_text_bound` returns the **negative ELBO converted to bits per byte of the same
text**: the same tokens (every text token once), the same bytes, the same non-overlapping
256-token windows, with

```text
bound = sum over windows, E_t E_masks [ (1/t) * sum over masked tokens of -log p(x_i | x_masked) ]
bpb   = bound / (ln 2 * bytes)
```

estimated with 16 stratified masking rates per window, `t = (k + u) / 16`, so the estimate is
unbiased; a second estimate with other draws is stored (`bpb_bound_repeat_seed1`) to show its
noise. Four reasons the number is not the same kind of quantity as the AR one:

1. The ELBO is an **upper bound** on the negative log-likelihood. The slack is unknown, so a
   bound above the AR bits per byte does not show the diffusion model's true likelihood is worse.
   A bound **below** the AR value would show it is better, because the true value is lower still.
2. The AR score conditions each window's first token on EOS; the bound has no start token.
3. It is a Monte Carlo estimate (repeat spread is reported).
4. The bound uses the softmax over all 1,025 rows, including `[MASK]`, without renormalising over
   the 1,024 real tokens (the sampler does exclude `[MASK]`). That keeps the bound valid but
   makes it slightly looser than a renormalised one. The AR arm's exact score has the same unused
   row in its softmax.

So the verdict is worded accordingly: "the diffusion bound is worse than AR exact" is a statement
about the bound, and the sampling comparison below is the only other evidence in this recipe.

## 4. Sampling quality

After each decision seed both models are kept in memory and evaluated together. 64 sequences of
128 tokens are drawn from each of: real test windows (reference), the AR model's own samples
(temperature 1, EOS prompt), and the diffusion model with 8, 32 and 128 reveal steps
(`sample_diffusion`: random reveal order, temperature 1, from all-mask). Two numbers per set:

- **judge NLL**: mean negative log-likelihood per token, in nats, under the same-seed **AR** model
  (a "generative perplexity" in the MDLM sense; lower is better, with the real windows as the
  reference scale; the AR model's own samples score about its own entropy);
- **unigram entropy** of each sample's token histogram, in nats (a very low value with a low judge
  NLL means repetition, not quality).

The AR model is both the judge and one of the contestants, which favours its own samples; the real
windows are the fair reference. The first decoded sample of each setting and seed is stored in
[`results/mdlm-samples.jsonl`](results/mdlm-samples.jsonl) and shown unedited in the result. Quality
numbers are descriptive (one set per seed, no verdict rule); the verdict rule covers the bound only.

## 5. Learning rate and verdict rule (written before any run)

Learning rate per arm as in [`speedrun-muon.md`](speedrun-muon.md) section 3 (seed 100, grid 5e-4, 1e-3,
2e-3, at most two extensions; the diffusion arm is selected on its validation **bound**).

Verdict on final-step test bits per byte, `mdlm` (bound) against `ar` (exact), four paired seeds:
different only if the four-seed ranges do not overlap and the gap between them exceeds the wider
range; otherwise "no measurable difference". Read with section 3: only "mdlm lower" is a claim
about likelihood. Also reported: paired means, standard errors (`stats.paired_difference`), Student-t
95% intervals with 3 degrees of freedom, and the spread of the two bound estimates.

## 6. Run

```bash
PYTHONPATH=src python docs/recipes/mdlm.py
```

Rows go to [`results/mdlm.jsonl`](results/mdlm.jsonl); checkpoints are deleted after scoring.

## 7. Known limits

- Single epoch-scale budget (0.9 epoch); the sources say diffusion catches up with repeated data;
  that regime is not run here.
- Random reveal order, no confidence-based remasking, fixed length 128: weaker than published samplers.
- 11M parameters and 16M tokens. Nothing here is evidence at LLaDA scale.
