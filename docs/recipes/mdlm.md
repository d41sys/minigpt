# Masked diffusion language model against autoregressive (issue #71)

**Status: measured. The protocol (sections 1 to 7) was committed before any run, at
`ccbf1b67d22baad1f0ef9dca88d873b6d3507a81`; results are in section 8.**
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

## 8. Results

15 training runs (7 learning-rate runs on seed 100, 8 decision runs) on one shared 24 GB card, 0.36 GPU
hours of run wall clock (training plus two bound estimates per diffusion run); sampling adds a few
seconds per seed. Every row of [`results/mdlm.jsonl`](results/mdlm.jsonl) carries the protocol commit
above. No run crashed or was repeated. One deviation, in the driver's bookkeeping and not in any rule,
is described at the end of this section.

Selected learning rates (seed 100, validation bits per byte; `mdlm` is the bound; bold = chosen):

| Arm | 2.5e-4 | 5e-4 | 1e-3 | 2e-3 | Chosen |
|---|---|---|---|---|---|
| `ar` | | 0.9457 | **0.9302** | 0.9354 | 1e-3 |
| `mdlm` | 1.5971 | **1.5906** | 1.5994 | 1.8886 | 5e-4 |

The `mdlm` optimum fell on the lower edge of the starting grid, so one extension (2.5e-4) was added
by the rule; the chosen rate is then interior. At 2e-3 the bound is much worse (1.89).

Final-step test bits per byte (lower is better; `mdlm` is the upper bound from
`score_text_bound`, `ar` the exact value), four seeds:

| Arm | LR | seed 0 | seed 1 | seed 2 | seed 3 | mean | range |
|---|---|---|---|---|---|---|---|
| `ar` (exact) | 1e-3 | 0.8744 | 0.8709 | 0.8684 | 0.8683 | 0.8705 | 0.8683 to 0.8744 |
| `mdlm` (bound) | 5e-4 | 1.6521 | 1.5864 | 1.5125 | 1.5404 | 1.5729 | 1.5125 to 1.6521 |
| `mdlm`, second bound estimate (other masks) | 5e-4 | 1.6549 | 1.5878 | 1.5126 | 1.5428 | 1.5745 | 1.5126 to 1.6549 |

Both models have 11,039,232 parameters and saw 16.4M tokens. The two bound estimates of the same model
differ by at most 0.003, so the Monte Carlo noise of the number is small next to the spread across
seeds (0.14).

Contrast (`mdlm` minus `ar`, paired by seed; verdict by the range rule of section 5):

| Contrast | Verdict | Gap between ranges | Wider range | Paired mean | SE | t 95% interval (3 df) |
|---|---|---|---|---|---|---|
| bound of `mdlm` vs exact `ar` | **bound worse** | 0.6381 | 0.1397 | +0.7024 | 0.0291 | +0.6097 to +0.7950 |

Per-seed differences: +0.7778, +0.7156, +0.6440, +0.6721. Read with section 3: this is a statement about
the bound. The diffusion model's true bits per byte is at most the bound and could be lower by an
amount this experiment does not measure, so **the result does not say the diffusion model's
likelihood is worse by 0.70**; it says the bound is far above the exact autoregressive value, and
that the two do not meet at this budget.

Sample quality (64 sequences of 128 tokens per set and seed; judge NLL in nats per token under the
same-seed `ar` model, lower is better; unigram entropy in nats in brackets). Descriptive, no verdict
rule:

| Set | seed 0 | seed 1 | seed 2 | seed 3 | mean judge NLL |
|---|---|---|---|---|---|
| real test windows | 1.38 (4.13) | 1.43 (4.14) | 1.40 (4.18) | 1.37 (4.16) | 1.40 |
| `ar` own samples | 1.35 (4.23) | 1.38 (4.22) | 1.29 (4.19) | 1.33 (4.22) | 1.34 |
| `mdlm`, 128 steps | 4.91 (4.27) | 4.77 (4.29) | 4.52 (4.28) | 4.54 (4.27) | 4.68 |
| `mdlm`, 32 steps | 5.06 (4.26) | 4.90 (4.29) | 4.62 (4.29) | 4.67 (4.29) | 4.81 |
| `mdlm`, 8 steps | 5.70 (4.31) | 5.56 (4.31) | 5.33 (4.31) | 5.41 (4.30) | 5.50 |

Wall time to sample 64 x 128 tokens with the diffusion model: about 0.07 s (8 steps), 0.25 s (32) and
1.0 s (128), single runs on a shared card; the autoregressive sampler was not timed.

First 330 characters of the first sample of seed 0, unedited (the `<|endoftext|>` marker is a story
break; the `�` is a byte sequence cut mid-character by the byte-level tokenizer):

```text
ar:        <|endoftext|>\n\nOne day, mom and dad a jelly lady went to a big pile of spicy food with lots.
           At first of carrying the food in the front of the festival. Until one day it fell in the big
           puddle. All of the biggest treats went 'Dina'! I look so pretty!' she said, “Bye! I’
mdlm_128:  ore?" they he happy. He asked the patipp but the mess thought.
           Mamia, "Yome wood! I'm much."Why big figh said. The girl gad is think youveder. I did be sad,
           and you not presare. You are soon will quorly now or help the other friend away. Erom day on
           that, momething.\n<|endoftext|>\n\nOnce upon a time, there was a funy. He brera
mdlm_32:   but It ran away" Sud said, "Mank you with the morage!"
           Lily had a bothi remirtte we get waiting the pugon her." they sailed is happhe wry and hugged
           he had enjoyed. From that that day, he wuit heard on your friend's momething as something fonuty.
           <|endoftext|>\nOnce upon a time, there was a boy boy named J
mdlm_8:    you�ittle g mentry was so happy. He contin the he thatving would.
           A then, Lily thou am couldn'tosed her beingZ. A mah things, Dad had her because wK and the
           foww that it isnningched.
           <|endoftext|>\n\nOney, a girl douous friends named Lily. She was had very way to ts and finnes
           downto a wound was cry andlping.  asust sor
```

(`\n` marks a newline. Line breaks that are not marked were added only to fit this page and the
characters are otherwise as generated; the stored sample is in
[`results/mdlm-samples.jsonl`](results/mdlm-samples.jsonl).)

### Reading

- **The bound is about 0.70 bits per byte above the exact autoregressive score on every seed**
  (1.573 against 0.8705), with no range overlap. By the rule that is "bound worse"; by section 3 it
  is not a claim about likelihood. Nothing in this run measures the slack of the bound.
- The bound varies across seeds by 0.14 (1.51 to 1.65), against 0.006 for `ar`. Its own estimation
  noise (0.003) is not the cause; the models differ. [INFERENCE] The 1/t-weighted loss has a higher-variance
  gradient than next-token cross-entropy, so the same 2,000 steps land at more different places.
- The diffusion validation loss was still falling at the last step (about 2.6 to 2.8 nats per token
  at step 1,999 against 2.8 to 3.1 at step 1,200). The diffusion model is supervised on about half of
  each window per step. [INFERENCE] The gap shrinks with more steps; the run does not test this.
- Samples: the judge NLL improves with more sampling steps, on every seed (128 < 32 < 8 steps:
  4.68, 4.81 and 5.50 on average), but even 128 steps (one token revealed per pass) stay at about 3.3
  nats above the real windows (1.40) and the autoregressive samples (1.34). Entropies are not lower
  than the real ones (4.27 to 4.31 against 4.13 to 4.18), so this is not repetition collapse; the
  samples are token soup (invented words, broken grammar), as the excerpts show.
- The AR model both judges and competes, so its own samples scoring close to the real windows
  (1.34 against 1.40) is expected and not an independent measure.

### Deviation (driver bookkeeping, found after the runs; no rule or result changed)

`score_text_bound` returns a field `seed` (the seed of its masking draws, always 0 here), and the
driver merged it into the ledger row after the run's own `seed`, so all eight `mdlm` rows stored
`seed` 0 instead of 0 to 3 (and 100 for learning-rate rows). The run key (`...|seed=N|...`),
every score and the sample file were correct. The summary step therefore could not pair the arms
(`need at least 2 items for a standard error`) after the last run had finished. Fix, applied after the
results and without re-running any training: the driver now stores the run's seed in `seed` and the
draws' seed in `draws_seed`; the eight `mdlm` rows in the ledger were rewritten with the seed taken
from their own key and `draws_seed` 0 (a diff of the file with those two fields removed is empty),
and the driver's summary step was run again on the corrected ledger to produce
[`results/mdlm.summary.json`](results/mdlm.summary.json). The protocol commit above holds the driver
before this fix.

### Unverified or limited

- One scale, budget (0.88 epoch) and corpus; the sources say diffusion models catch up with repeated
  data, which was not run. Nothing here is a statement about LLaDA scale.
- The slack of the bound is not measured, so the likelihood gap between the two model classes is
  unknown; the bound lacks the EOS start token and uses all 1,025 softmax rows (section 3).
- The sampler is the simple one (random reveal order, temperature 1, no remasking); confidence-based
  or semi-autoregressive samplers would likely do better [INFERENCE].
- Learning rates were tuned on one seed, and `mdlm` required an extension below the starting grid.
