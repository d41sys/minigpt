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
