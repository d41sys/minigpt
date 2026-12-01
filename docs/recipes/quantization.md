# Quantization: post-training against quantization-aware

Issue [#79](https://github.com/d41sys/minigpt/issues/79). Study:
[`../study/03-post-training-and-serving.md`](../study/03-post-training-and-serving.md), topic 4.
Code: `src/minigpt/quantization.py` (fake-quantized linear layers, straight-through estimator).
The protocol below was committed before any quantized model was scored or trained; results are
added afterwards and the rule is not edited.

## Question

On one trained model, how much held-out bits per byte does weight quantization to 8-bit, 4-bit
and ternary cost (a) applied after training with no further training (post-training, PTQ) and
(b) when the model is then trained for a short time with the quantizer in the forward pass (QAT)?
What does each cost relative to the same extra training in float?

## Setup (fixed here)

The issue names the 50M chat model; the 50M scale and its benchmark accuracies do not fit the
~2 GPU-hour budget on a shared card, and a toy-scale model has no benchmark signal. This is done at
toy scale instead, with bits per byte as the only quality metric (no benchmark accuracy is
reported).

- **Model.** The 6.5M-parameter TinyStories base of [`looped-transformer.md`](looped-transformer.md)
  (8 layers, `d_model` 256, seed 0, 4000 steps, final-step weights `last.pt`), re-created with the
  command in that recipe on the same code (its sha256 is recorded in the ledger rows).
- **Quantizers** (`quantization.py`, weights only, activations stay float; `lm_head`/the tied
  embedding stay float, as the code does): int8 and int4 symmetric per-output-channel absmax (range
  ±127 and ±7), ternary BitNet b1.58 absmean (one scale per matrix).
- **PTQ.** `docs/recipes/ptq.py`: load the base with `weight_quant` set and score; no training,
  so each mode is one deterministic number (seed 0), not a seed range. The float base is scored by
  the same call (`fp`).
- **QAT and the float control.** `pretrain --init <base last.pt> --steps 1000 --lr 5e-4 --seed S
  --weight-quant <mode>` (or no flag for the control `fp-continued`), seeds 10, 11, 12, 13, final
  step scored; same data, schedule and seeds as the continuations of the looped-transformer recipe.
  The quantized latent weights are trained with the straight-through estimator.
- **Metric.** Bits per byte on the leaderboard's fixed held-out text (`data/heldout_tinystories.txt`,
  see [`leaderboard-baselines.md`](leaderboard-baselines.md): sha256 `a2de95c2...`), scored with
  `leaderboard.score_text` through `minigpt score-text` (QAT, float control) and `ptq.py`
  (PTQ), lower is better. Rows are appended to `docs/leaderboard/ledger.jsonl` as `q79-<arm>`
  with their own `source`; this model is 8 layers, so they do not rank against the 6-layer rows.
- **Size.** The idealised packed size from `quantization.quant_stats` (4 or 8 bits per quantized
  weight, log2 3 for ternary, float32 for everything else). The checkpoint files on disk stay
  float32 (the latent weights are stored); nothing is packed.
- **Speed.** A single forward-throughput measurement per mode, from `ptq.py` on one shared GPU. Fake
  quantization adds operations to a float model, so this measures the simulation's overhead, not
  a quantized kernel: it supports no speed claim and no ranking.

## Verdict rule (fixed before any run)

The repo's range rule on bits per byte, with the PTQ value as an arm with one value (range 0), via
`docs/recipes/range_rule.py`: X is better only if the ranges do not overlap and the gap exceeds the
wider range. Otherwise no measurable difference. Pre-registered pairs:

1. `qat-int8` vs `ptq-int8`, 2. `qat-int4` vs `ptq-int4`, 3. `qat-ternary` vs `ptq-ternary`: does
   a short QAT beat quantizing after the fact?
4. `qat-int8`, 5. `qat-int4`, 6. `qat-ternary` each vs `fp-continued`: what does quantization cost
   against the same extra steps in float (X better = cheaper than float, expected not to happen)?

The gap of each PTQ number to the float base is reported without a verdict (no spread to compare).
[INFERENCE] Expected: int8 is near-lossless either way, int4 and ternary lose clearly under PTQ and
recover most of it under QAT; nothing here tests why.

## Commands

```bash
python docs/recipes/ptq.py runs/loop-base/last.pt data/heldout_tinystories.txt runs/quant.jsonl
minigpt pretrain --name q-int4-s10 --init runs/loop-base/last.pt --corpus tinystories \
  --steps 1000 --lr 5e-4 --dtype bf16 --final --seed 10 --weight-quant int4 \
  --results-out runs/quant-res/qat-int4-s10.json
minigpt score-text --checkpoint runs/q-int4-s10/last.pt --text data/heldout_tinystories.txt \
  --arm qat-int4 --seed 10 --ledger runs/quant.jsonl
python docs/recipes/range_rule.py runs/quant.jsonl --pair qat-int4:ptq-int4 \
  --pair qat-int4:fp-continued
```

## Results (pre-registered runs)

Run on the Korea server, GPU 1 (shared with another user's job), 2026-12-02, from the protocol
commit `7f3b448873a2185da7b9a6e5d3e9b8e1b996c999`; every ledger row records it. The base is the
8-layer model of the looped-transformer recipe (`last.pt` sha256 `ddb54000...`); its float bits per
byte on the leaderboard text, 0.8455, equals the `base` seed 0 of the
[n-gram recipe](ngram-residual.md) to four digits (same configuration and seed). 4 post-training
scorings and 16 trainings, all completed, no crash. Rows are in
[`leaderboard/ledger.jsonl`](../leaderboard/ledger.jsonl) as `q79-*`. Bits per byte, lower is better.

Post-training quantization of the base (one deterministic number each, no seed):

| Mode | Bits per byte | Change vs float | Zero weights | Ideal size (bits, MB) | Forward tokens/s (one measurement) |
|---|---|---|---|---|---|
| float (`fp`) | 0.8455 | | 0% | 214.7M, 26.8 MB | 508,019 |
| `ptq-int8` | 0.8456 | +0.0001 | 1.0% | 60.6M, 7.6 MB | 492,325 |
| `ptq-int4` | 0.8500 | +0.0045 | 17.5% | 34.9M, 4.4 MB | 496,572 |
| `ptq-ternary` | 2.4725 | +1.627 | 31.4% | 19.4M, 2.4 MB | 493,776 |

The size is the idealised packed size of `quantization.quant_stats` (float32 for the embedding,
the tied head and the norms, 288,000 parameters: 4% of the model but 9.2M of the 60.6M int8 bits;
per-row scales are not counted); the
checkpoint files stay float32. The throughput is a forward pass of 32 x 256 tokens on a shared
GPU: fake quantization adds operations to a float model, so the 3% slowdown is the cost of the
simulation, not a quantized kernel; it supports no speed claim and is not ranked.

Training: 1000 steps from the base at lr 5e-4, seeds 10 to 13, final-step model.

| Arm | Seed 10 | Seed 11 | Seed 12 | Seed 13 | Range | Mean |
|---|---|---|---|---|---|---|
| `fp-continued` | 0.8325 | 0.8327 | 0.8328 | 0.8296 | 0.8296-0.8328 | 0.8319 |
| `qat-int8` | 0.8325 | 0.8328 | 0.8328 | 0.8296 | 0.8296-0.8328 | 0.8320 |
| `qat-int4` | 0.8375 | 0.8385 | 0.8372 | 0.8340 | 0.8340-0.8385 | 0.8368 |
| `qat-ternary` | 0.8817 | 0.8834 | 0.8830 | 0.8812 | 0.8812-0.8834 | 0.8823 |

| Pre-registered pair (X vs Y) | Gap, wider range | Verdict | Mean X - Y |
|---|---|---|---|
| 1. `qat-int8` vs `ptq-int8` | 0.0128, 0.0032 | QAT better | -0.0137 |
| 2. `qat-int4` vs `ptq-int4` | 0.0115, 0.0045 | QAT better | -0.0132 |
| 3. `qat-ternary` vs `ptq-ternary` | 1.5891, 0.0022 | QAT better | -1.5901 |
| 4. `qat-int8` vs `fp-continued` | ranges overlap, 0.0032 | no measurable difference | +0.0001 |
| 5. `qat-int4` vs `fp-continued` | 0.0012, 0.0045 | no measurable difference | +0.0049 |
| 6. `qat-ternary` vs `fp-continued` | 0.0484, 0.0032 | float better | +0.0504 |

Cost: the quantized training runs took 54 to 63 s against 50 to 54 s in float (one run per seed,
shared card, plain PyTorch).

How to read pairs 1 to 3: the QAT arms are trained for 1000 more steps than the post-training
rows, and 1000 float steps alone lower the float model by 0.0136 (0.8455 to 0.8319). The "QAT
better" verdicts for int8 and int4 are that training effect (-0.0137 and -0.0132 are the same size
as -0.0136), not an advantage of quantization-aware training, so pairs 1 and 2 as pre-registered do
not isolate what the issue asks. Pair 3 is a real effect: ternary after training collapses
(2.47) and QAT repairs most of it (0.88) but remains 0.05 above float. Pairs 4 to 6 are the clean
reading of what quantization costs once the model has been trained for it: nothing measurable at
int8, a small gap at int4 (every int4 seed is above every float seed, by 0.0012 at the closest, which
does not pass the rule against the 0.0045 seed range) and a clear gap at ternary.

Limits. One base model, one corpus, 6.7M parameters, weights only (activations stay float), a
fixed 1000-step fine-tune at a learning rate not tuned per mode. The issue's 50M chat model and
benchmark accuracies were not used (not run at that scale). No speed or memory claim. [INFERENCE]
At this size int4 is cheap and ternary is not; the BitNet recipe trains ternary from scratch with
8-bit activations and extra normalisation, which a 1000-step fine-tune of a float model does not
replicate.

## Post hoc arm: post-training quantization at equal training (added after the results above)

The pre-registered pairs 1 to 3 compare a post-training number from the 4000-step base with QAT
results after 1000 more steps. After seeing that, one arm is added and labelled post hoc: re-run
the four `fp-continued` trainings (same command and seeds 10 to 13) and apply `ptq.py` to each
final-step model, so that post-training quantization and QAT see the same total training. Rows
`post-fp` (a re-score of the re-run, which also checks it reproduces the `fp-continued` numbers) and
`post-ptq-int8`, `post-ptq-int4`, `post-ptq-ternary`, seeds 10 to 13. The same range rule is used for
`qat-int8` vs `post-ptq-int8`, `qat-int4` vs `post-ptq-int4` and `qat-ternary` vs
`post-ptq-ternary`; these three verdicts are post hoc. Nothing else is changed or added.

### Post hoc results

Run on the same Korea GPU, 2026-12-02, from commit `cf848c3` (the commit that states this arm); the
rows are `q79-post-*` in the ledger. The re-run reproduces `fp-continued` exactly on all four seeds
(`post-fp`: 0.8325, 0.8327, 0.8328, 0.8296), so the four trainings are deterministic and the post
hoc arm scores the same models. Bits per byte, lower is better:

| Arm | Seed 10 | Seed 11 | Seed 12 | Seed 13 | Range | Mean |
|---|---|---|---|---|---|---|
| `post-fp` | 0.8325 | 0.8327 | 0.8328 | 0.8296 | 0.8296-0.8328 | 0.8319 |
| `post-ptq-int8` | 0.8325 | 0.8327 | 0.8328 | 0.8296 | 0.8296-0.8328 | 0.8319 |
| `post-ptq-int4` | 0.8386 | 0.8380 | 0.8378 | 0.8352 | 0.8352-0.8386 | 0.8374 |
| `post-ptq-ternary` | 2.4767 | 2.5469 | 2.4964 | 2.6393 | 2.4767-2.6393 | 2.5398 |

| Post hoc pair (X vs Y) | Gap, wider range | Verdict | Mean X - Y |
|---|---|---|---|
| `qat-int8` vs `post-ptq-int8` | ranges overlap, 0.0032 | no measurable difference | +0.0001 |
| `qat-int4` vs `post-ptq-int4` | ranges overlap, 0.0045 | no measurable difference | -0.0006 |
| `qat-ternary` vs `post-ptq-ternary` | 1.5933, 0.1627 | QAT better | -1.6575 |

At equal training, post-training int8 is indistinguishable from float (identical to four decimals on
every seed), and int4 loses 0.0055 on average against float (+0.0055 for `post-ptq-int4`, +0.0049
for `qat-int4`): QAT does not beat post-training int4 here. The pre-registered "QAT better" verdicts
at int8 and int4 (pairs 1 and 2) are, as the note above suspected, the 1000 extra training steps:
once post-training quantization sees the same steps the difference is gone (+0.0001 and -0.0006,
ranges overlapping). Ternary is the only mode where QAT matters: post-training ternary is at 2.54
(ranges 2.48 to 2.64, wide) and QAT brings it to 0.88, still 0.05 above float. [INFERENCE] The
ternary collapse after training is expected from a 4000-step float model that was never shaped for
three levels; this run did not test an intermediate (for example per-channel ternary or int2).

Cost: one training is about a minute (the four re-runs about 2 minutes each with the four
scorings); the whole issue used roughly 0.5 GPU-hours on a card shared with another job.
