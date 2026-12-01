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

## Results

Run on the Korea server, GPU 1 (shared with another user's job; peak memory not logged), from the
protocol commit `ce87c8e0b03fac6286bd658cbe960e85888b0261`; every ledger row records that hash.
The server rebooted once during the run: `continued-flops` seed 13 was killed part-way and re-run
from the start; no other run was affected. Final-step models; the ledger was written by
`minigpt score-text` and the table and verdicts by `docs/recipes/range_rule.py`.

Bits per byte on the held-out text (2,463,987 bytes, sha256 `71863e59...`, 1,041,963 tokens; not
the text of the [leaderboard](../leaderboard.md), so these numbers do not rank against its rows),
lower is better. The 17 rows are in [`leaderboard/ledger.jsonl`](../leaderboard/ledger.jsonl) as
`loop73-*` arms, with their own text hash. The base alone scores 0.8316 (one model, not a seed range).

| Arm | Seed 10 | Seed 11 | Seed 12 | Seed 13 | Range | Mean |
|---|---|---|---|---|---|---|
| `continued` (1000 steps) | 0.8187 | 0.8186 | 0.8187 | 0.8156 | 0.8156-0.8187 | 0.8179 |
| `continued-flops` (1500 steps) | 0.8097 | 0.8111 | 0.8113 | 0.8108 | 0.8097-0.8113 | 0.8107 |
| `loop` (layers 2-5 twice, 1000 steps) | 0.8188 | 0.8186 | 0.8188 | 0.8163 | 0.8163-0.8188 | 0.8181 |
| `deeper` (12 layers unshared, 1000 steps) | 0.8135 | 0.8142 | 0.8144 | 0.8117 | 0.8117-0.8144 | 0.8134 |

| Pair (X vs Y) | Gap, wider range | Verdict | Mean X - Y |
|---|---|---|---|
| `loop` vs `continued` | ranges overlap, 0.0032 | no measurable difference | +0.0002 |
| `loop` vs `continued-flops` | 0.0050, 0.0025 | **`continued-flops` better** | +0.0074 |
| `loop` vs `deeper` | 0.0019, 0.0027 | no measurable difference | +0.0047 |

Parameters and cost per arm (one run each; the card is shared and the code is plain PyTorch, so the
seconds are descriptive, not a ranking): `continued`, `continued-flops` 6,710,528 parameters and 8
layer-passes per token, 55 and 80 s of training for 1000 and 1500 steps; `loop` 6,711,042 and 12
passes, 65 s; `deeper` 9,934,592 (+48%) and 12 passes, 68 s. Loss on the first logged step, a
re-warm step 0: 1.4484 for `continued`, 1.4484 for `loop` (the gate start is close to the base),
1.4978 for `deeper` (the copied layers are a full second pass).

What the data say, and what they do not:

- Looping the middle four layers twice and continuing 1000 steps gives the same bits per byte as
  continuing the unlooped model 1000 steps (mean +0.0002, ranges overlap), although the loop spends
  50% more FLOPs per token. At equal FLOPs, spending them on 500 more steps of the unlooped model is
  better than the loop on all four seeds, and the verdict rule calls it (gap 0.0050 against a wider
  range of 0.0025).
- The loop is not beaten by unshared depth under the rule (gap 0.0019 against 0.0027), although
  every `deeper` seed is below every `loop` seed (means 0.8134 and 0.8181), with 48% more
  parameters. The stated expectation (win at equal parameters, loss at equal FLOPs) is half
  borne out: no win at equal parameters, a loss against the equal-FLOPs unlooped run.
- Post-hoc diagnostic, not a seed of any arm, labelled so: one extra `loop` run at seed 14 kept its
  checkpoint and the learned gates were read on 32 held-out windows. The second pass is used:
  gate mean 0.50 (std 0.23, range 0.003 to 0.994) against 0.0025 at the start, pass 0 stays at
  0.985. So the loop is not an inert copy, and the lack of a gain is not because the gate stayed
  closed. [INFERENCE] The second pass of an already-converged base adds little likelihood at this
  size; the blog's gains are on long reasoning and output length, which this run does not measure.

Limits. One base model (seed 0), so base-to-base variation is not sampled; the continuation is
short (1000 steps at a fixed 5e-4, untuned for any arm); 6.7M parameters on TinyStories; one
corpus. The `deeper` arm is a layer copy of the same base, not a deeper model trained from
scratch. The study's multi-step task accuracy (`reason-eval`) was not measured.
