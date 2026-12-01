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
