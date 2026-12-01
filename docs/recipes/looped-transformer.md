# Looped transformer by continued training

Issue [#73](https://github.com/d41sys/minigpt/issues/73). Study:
[`../study/02-architectures.md`](../study/02-architectures.md), arm f. The protocol below was
written and committed before the base model or any continuation was trained; the results section
is added afterwards and the rule is not edited.

## Question

Take a trained model, run its middle layers twice with a per-pass gate, continue training
briefly. Does that lower held-out bits per byte (1) more than the same model continued without
the loop, and (2) more than a model given the same extra compute by being deeper instead?

## Setup (fixed here)

Scale is the repo's toy scale, not the 20M/1B-token budget of
[`architecture-zoo.md`](architecture-zoo.md): that budget exceeds the ~2 GPU-hour limit for a
single issue on a shared card, so it is shrunk here and this is not a zoo row.

- **Data and tokenizer.** The first 50 MB of TinyStories (`pretrain --corpus tinystories`), the
  existing 1024-token BPE (`runs/tokenizer.json`, sha256 `46d9a31a...`). The first 90% of tokens
  train; the rest is held out.
- **Base model, trained once (seed 0).** 8 layers, `d_model` 256, 8 heads, context 256, batch 32,
  4000 steps, lr 1e-3, dropout 0.1, AdamW, bf16, `--norm rmsnorm --pos-encoding rope
  --mlp-type swiglu`, `--final`. Its final-step weights (`last.pt`) are the starting point of every
  continuation. One base means the comparison is conditional on this base; base-to-base variation
  is not sampled. [INFERENCE] A different base could shift the result.
- **Continuation.** `pretrain --init <base last.pt> --corpus tinystories --batch-size 32 --lr 5e-4
  --dtype bf16 --final --seed S`, with S in 10, 11, 12, 13 (not 0-3, so a continuation does not
  replay the base's window order). `--init` re-warms the learning rate from 0 over 5% of the steps,
  then cosine to 0.1 of the peak. The rate 5e-4 is fixed here, not tuned for any arm.
- **Metric.** Bits per byte of the final-step model on a fixed held-out text
  (`docs/recipes/ts_heldout.py`: the last 5% of the slice by characters, stories joined by a blank
  line), scored with `minigpt score-text` (`leaderboard.score_text`, context 256, non-overlapping
  windows, EOS first). The text hash is recorded in every ledger row. Lower is better.
- **Scored model.** The final-step model (`last.pt`), never a best-validation checkpoint.

| Arm | What runs | Steps | Layer-passes per token | Parameters |
|---|---|---|---|---|
| `base` | the base itself, no continuation | 4000 | 8 | recorded in the results |
| `continued` | continue the base unchanged | 1000 | 8 | same |
| `continued-flops` | continue the base unchanged, steps scaled by the loop's compute (12/8) | 1500 | 8 | same |
| `loop` | `--loop-count 2 --loop-start 2 --loop-end 6`: layers 2 to 5 run twice, gated | 1000 | 12 (+50%) | +2 gates, 514 values |
| `deeper` | layers 2 to 5 copied after themselves (`docs/recipes/dup_layers.py`, 12 layers, unshared), continued unchanged | 1000 | 12 (+50%) | +4 layers, about +50% of the block parameters |

The loop gates follow the study page's reading: pass 0 starts near 1, pass 1 near 0, so the loop
starts close to, not exactly at, the base. `deeper` starts with a full second pass, which is
different from the loop's start. The loss at the first logged step of each arm is in the ledger
and the results table. `base` is a single number (one model), shown for reference; it is not a
seed range and is not part of any verdict.

## Verdict rule (fixed before any seed)

Per pair, on the 4 per-seed bits-per-byte values of each arm (final-step model): **X is better**
only if the two seed ranges do not overlap and the gap between them exceeds the wider of the
two ranges. Otherwise: **no measurable difference**. Computed by `docs/recipes/range_rule.py`.

Pre-registered pairs, all `loop` as X:

1. `loop` vs `continued`: does looping beat extra tokens alone at equal steps?
2. `loop` vs `continued-flops`: does it beat an unlooped model given the same FLOPs as extra steps?
3. `loop` vs `deeper`: does it beat unshared depth at the same FLOPs?

The rule is stated once for all three; a pair is not re-run, and results are reported whichever
way they fall. Arms are also compared to `base` descriptively. The study page expects, with the
claim marked as its survey's prediction, a win at equal parameters and a loss at equal FLOPs.
[INFERENCE] Bits per byte on TinyStories may not move at all: the post's gains are on
reasoning length, not likelihood. Multi-step task accuracy (`reason-eval`) is not measured here:
the base is a TinyStories model, not an equation model, so the study's second metric is out of
scope for this run and is said so rather than substituted.

Tokens per second and peak memory per arm are logged, each from one run per seed. They are
descriptive only: the loop and the layer copies are plain PyTorch on a shared card.

## Commands

```bash
python docs/recipes/ts_heldout.py data/raw/tinystories.txt data/ts_heldout.txt
minigpt pretrain --name loop-base --corpus tinystories --steps 4000 --batch-size 32 \
  --context-length 256 --d-model 256 --num-layers 8 --num-heads 8 --lr 1e-3 --dropout 0.1 \
  --seed 0 --dtype bf16 --final --norm rmsnorm --pos-encoding rope --mlp-type swiglu
python docs/recipes/dup_layers.py runs/loop-base/last.pt runs/loop-dup/init.pt --start 2 --end 6
minigpt pretrain --name loop-s10 --init runs/loop-base/last.pt --corpus tinystories --steps 1000 \
  --lr 5e-4 --dtype bf16 --final --seed 10 --loop-count 2 --loop-start 2 --loop-end 6
minigpt score-text --checkpoint runs/loop-s10/last.pt --text data/ts_heldout.txt \
  --arm loop --seed 10 --ledger runs/loop.jsonl
python docs/recipes/range_rule.py runs/loop.jsonl --pair loop:continued \
  --pair loop:continued-flops --pair loop:deeper
```
