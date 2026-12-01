# N-gram embedding table and residual-stream variants

Issue [#74](https://github.com/d41sys/minigpt/issues/74). Study:
[`../study/02-architectures.md`](../study/02-architectures.md), arm g. The protocol below was
written and committed before any arm was trained; the results section is added afterwards and the
rule is not edited.

## Question

Do (a) a hashed bigram and trigram embedding table added at an early layer and (b) three residual
designs (mHC hyper-connections, gated residual, attention over earlier layer outputs) lower
held-out bits per byte against the plain pre-norm baseline, at the same number of training tokens?
For the table, which adds parameters but almost no FLOPs, both the equal-compute and the
equal-parameter comparison are reported.

## Setup (fixed here)

Toy scale, shrunk from the 20M-parameter, 1B-token budget of
[`architecture-zoo.md`](architecture-zoo.md), which exceeds ~2 GPU-hours for this issue on a
shared card; this is not a zoo row. The study asks for a 12 to 24 layer model for the residual
variants; 8 layers is used here to stay inside the budget, which weakens the test for AttnRes and
the gated residual. [INFERENCE] Residual variants matter more at depth.

- **Data and tokenizer.** As in [`looped-transformer.md`](looped-transformer.md): first 50 MB of
  TinyStories, the existing 1024-token BPE; the first 90% of tokens train.
- **Common model and budget.** 8 layers, `d_model` 256, 8 heads, context 256, batch 32, 4000 steps
  (32.8M tokens), lr 1e-3 for every arm (not tuned per arm, which may disadvantage arms that
  prefer another rate), dropout 0.1, AdamW, bf16, `--norm rmsnorm --pos-encoding rope --mlp-type
  swiglu`, `--final`. Seeds 0, 1, 2, 3 (init, data order and eval windows). Every arm sees the same
  tokens: "matched compute" here means the same steps, batch and context; the FLOPs per token each
  arm costs are printed by the training run (`flops_per_token`, the repo's estimate) and reported.
- **Metric.** Bits per byte of the final-step model on the leaderboard's fixed held-out text
  (`data/heldout_tinystories.txt`, built by the command in
  [`leaderboard-baselines.md`](leaderboard-baselines.md): 3,941,895 bytes, sha256 `a2de95c2...`),
  scored with `minigpt score-text` (`leaderboard.score_text`, context 256).
  Lower is better. The final-step model (`last.pt`) is scored, never a best-validation checkpoint.
  This is the text and budget (4000 steps, batch 32, context 256, lr 1e-3, dropout 0.1) of the
  [leaderboard](../leaderboard.md); the architecture differs (8 layers, not 6), so rows are
  appended to `docs/leaderboard/ledger.jsonl` as `ng74-<arm>` with their own `source`; they are
  not comparable with the 6-layer rows.

| Arm | Flags added to the common model | What it is |
|---|---|---|
| `base` | none | plain pre-norm single stream |
| `ngram` | `--ngram-buckets 4096 --ngram-layer 1` | bigram + trigram table, 4096 rows each, added at layer 1: +2,097,152 parameters (+32%), about no FLOPs |
| `deep` | `--num-layers 11` | equal parameters to `ngram` (+3%), +37% FLOPs: the equal-parameter control |
| `mhc` | `--hc-streams 4` | existing hyper-connections |
| `gated` | `--hc-streams 4 --residual-type gated` | gated residual (a simplified reading of the Qwen3.8 report) |
| `attnres` | `--residual-type attnres` | each layer reads a softmax mixture of earlier outputs (Kimi AttnRes, simplified) |

Parameter counts per arm are taken from the training logs and reported in the results.

## Verdict rule (fixed before any seed)

Per pair, on the 4 per-seed bits-per-byte values of each arm: **X is better** only if the two seed
ranges do not overlap and the gap between them exceeds the wider of the two ranges; **Y is better**
the same with the arms swapped; otherwise **no measurable difference**. Computed by
`docs/recipes/range_rule.py`. Pre-registered pairs (X first):

1. `ngram` vs `base`: equal compute, more parameters.
2. `ngram` vs `deep`: equal parameters; `deep` costs more FLOPs, so a tie here favours the table.
3. `mhc` vs `base`.
4. `gated` vs `base`.
5. `attnres` vs `base`.

No pair is run again and none is added after results. With five pairs and no multiplicity
correction, a single "better" is a prompt for a larger check, not a general claim. Tokens per
second and peak memory per arm are descriptive (one run per seed, a shared card, plain PyTorch):
they are not ranked and not a speed claim. Untested explanations are marked [INFERENCE].

## Commands

```bash
# data/heldout_tinystories.txt: the command in leaderboard-baselines.md
minigpt pretrain --name ng-base-s0 --corpus tinystories --steps 4000 --batch-size 32 \
  --context-length 256 --d-model 256 --num-layers 8 --num-heads 8 --lr 1e-3 --dropout 0.1 \
  --seed 0 --dtype bf16 --final --norm rmsnorm --pos-encoding rope --mlp-type swiglu \
  --results-out runs/ng-res/base-s0.json            # arms add their flags from the table
minigpt score-text --checkpoint runs/ng-base-s0/last.pt --text data/heldout_tinystories.txt \
  --arm base --seed 0 --ledger runs/ngram-residual.jsonl
python docs/recipes/range_rule.py runs/ngram-residual.jsonl --pair ngram:base --pair ngram:deep \
  --pair mhc:base --pair gated:base --pair attnres:base
```

## Deviation: seeds for `mhc` and `gated` (written during the run, before their seed-1 runs)

The first run per arm gave the cost of one run in training seconds: `base` 192, `ngram` 196, `deep`
216, `mhc` 778 (the four-stream residual is plain PyTorch). Four seeds of `mhc` and `gated` would
make the issue about four GPU-hours, double the limit set for it. The bits-per-byte values of seed 0
of `base`, `ngram`, `deep` and `mhc` had already been seen when this was decided; the reason is
wall-clock cost only, and the same reduction applies whatever those values were.

- `base`, `ngram`, `deep`, `attnres`: seeds 0, 1, 2, 3, as above.
- `mhc`, `gated`: seeds 0 and 1 only.
- Pairs 3 and 4 (`mhc` vs `base`, `gated` vs `base`) use seeds 0 and 1 of both arms, with the same
  range rule. With two seeds the rule is easier to pass by chance, so a "better" there is labelled
  underpowered and the stated reading is "worth a four-seed run", not a finding; anything else is
  "no measurable difference at 2 seeds". The `base` seeds 2 and 3 are shown for pairs 1, 2 and 5.

Nothing else changes: the metric, the rule, the data and the arms are as above.

## Results

Run on the Korea server, GPU 1 (shared with another user's job), 2026-12-02, from the protocol
commit `a4573416c49f82adf04a27e9c8a77d76fd6be77f`; the seed reduction for `mhc` and `gated` is the
commit `e8a4220a109a6fe896d42bd77a402fc5d218938f`, made before their seed-1 runs. 20 runs, all
completed and scored, no crash; about 2.6 hours of wall clock, of which about 1.6 hours was
training (the rest is pure-Python tokenisation of the slice at the start of every run). Final-step
models; the 20 rows are in [`leaderboard/ledger.jsonl`](../leaderboard/ledger.jsonl) as `ng74-*`.
Table and verdicts from `docs/recipes/range_rule.py`. Bits per byte on the leaderboard text, lower
is better.

| Arm | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Range | Mean |
|---|---|---|---|---|---|---|
| `base` | 0.8455 | 0.8425 | 0.8401 | 0.8448 | 0.8401-0.8455 | 0.8432 |
| `ngram` | 0.8400 | 0.8369 | 0.8325 | 0.8366 | 0.8325-0.8400 | 0.8365 |
| `deep` | 0.8327 | 0.8282 | 0.8235 | 0.8278 | 0.8235-0.8327 | 0.8280 |
| `attnres` | 0.8377 | 0.8315 | 0.8445 | 0.8416 | 0.8315-0.8445 | 0.8388 |
| `mhc` (2 seeds) | 0.8275 | 0.8342 | - | - | 0.8275-0.8342 | 0.8308 |
| `gated` (2 seeds) | 0.8333 | 0.8288 | - | - | 0.8288-0.8333 | 0.8311 |

| Pair (X vs Y) | Seeds | Gap, wider range | Verdict | Mean X - Y |
|---|---|---|---|---|
| 1. `ngram` vs `base` (equal compute) | 4 | 0.0001, 0.0076 | no measurable difference | -0.0067 |
| 2. `ngram` vs `deep` (equal parameters) | 4 | ranges overlap | no measurable difference | +0.0085 |
| 3. `mhc` vs `base` | 2 (0, 1) | 0.0083, 0.0067 | better, underpowered | -0.0132 |
| 4. `gated` vs `base` | 2 (0, 1) | 0.0092, 0.0045 | better, underpowered | -0.0129 |
| 5. `attnres` vs `base` | 4 | ranges overlap | no measurable difference | -0.0044 |

Paired differences to the base at the same seed (the seed fixes init and data order; descriptive,
they do not decide): `ngram` -0.0055 / -0.0056 / -0.0076 / -0.0082 (seeds 0 to 3, all below zero),
`deep` -0.0128 / -0.0143 / -0.0166 / -0.0170, `attnres` -0.0078 / -0.0110 / +0.0044 / -0.0032,
`mhc` -0.0180 / -0.0083 (seeds 0, 1), `gated` -0.0122 / -0.0137 (seeds 0, 1).

Cost per arm (one run per seed; the card is shared and every arm is plain PyTorch, so seconds are
descriptive and not a ranking; the FLOPs column is the repo's estimate `flops_per_token`, which
counts the n-gram table as dense parameters although it is a gather, so the `ngram` row overstates
its compute):

| Arm | Parameters | FLOPs per token (estimate) | Train seconds per run (min-max) | Tokens per second (median) | Peak CUDA MiB |
|---|---|---|---|---|---|
| `base` | 6,710,528 | 46.6M | 161-192 | 192,046 | 1170 |
| `ngram` | 8,807,680 (+31%) | 59.1M | 176-197 | 182,857 | 1194 |
| `deep` (11 layers) | 9,128,576 (+36%) | 63.4M | 216-249 | 157,740 | 1559 |
| `attnres` | 6,712,832 | 46.6M | 278-330 | 115,489 | 1432 |
| `mhc` | 7,104,176 (+6%) | 48.9M | 626-778 | 48,259 | 2709 |
| `gated` | 7,239,040 (+8%) | 49.7M | 313-362 | 101,384 | 2328 |

What the data say, and what they do not:

- The n-gram table lowers bits per byte on every seed (paired differences -0.0055 to -0.0082) but
  the gain is smaller than the seed-to-seed spread of the arms (ranges 0.0054 and 0.0076 wide), and
  the range rule needs a gap wider than that: the closest base seed (0.8401) and the worst table
  seed (0.8400) are 0.0001 apart. Verdict: no measurable difference. Against the equal-parameter
  11-layer model, the table is not separated either (the ranges touch: 0.8325 against 0.8327), but
  the deeper model is lower on all four paired seeds (mean 0.0085 lower) at +36% FLOPs, so the
  table is the cheaper of the two, not the better one per parameter. [INFERENCE] The corpus is 50 MB
  with a 1024-token vocabulary, where a 4096-row hashed table sees most of the 10^6 possible
  bigrams collide; a larger corpus or vocabulary might favour it, which this run does not test.
- `attnres` is not separated from the base: two seeds are better and one is worse, and its range
  (0.8315-0.8445) is the widest of the arms. [INFERENCE] Mixing in earlier layer outputs at eight
  layers has little to do; the study expected the gain at depth 12 to 24.
- `mhc` and `gated` are below the base on both seeds run, by a gap that passes the rule with two
  seeds. By the stated reading this is a prompt for a four-seed run, not a finding. Their cost is
  large: `mhc` trains about 4 times slower than the base and `gated` about 1.8 times, and both hold
  more memory.
- Not tested: whether these gains persist at the study's 12 to 24 layers, at a larger scale, or
  with a learning rate tuned per arm (all used 1e-3).
