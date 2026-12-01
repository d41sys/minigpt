# Speedrun block crossed with Muon (issue #67)

**Status: protocol committed before any evaluation seed ran. No result is in this file yet.**
Study page: [`../study/02-architectures.md`](../study/02-architectures.md), arm a. Common
harness for the Track 2 arms: [`arch_exp.py`](arch_exp.py). Protocol it deviates from:
[`architecture-zoo.md`](architecture-zoo.md) (deviations are listed in section 6).

## 1. Question

Does the modded-nanogpt "speedrun" block (ReLU² MLP, QK-norm, value embeddings, residual scalars,
logit softcap) lower held-out bits per byte, and does Muon beat AdamW, when each of the four cells
of the 2 x 2 gets its own tuned learning rate?

## 2. Setup (fixed before any seed ran)

| Item | Value |
|---|---|
| Data | The 50 MB TinyStories slice and tokenizer already used by the repo (`minigpt pretrain --corpus tinystories`): 18.7M training tokens, the 10% held out is split in half, first half = validation text (learning-rate search only), second half = test text (the decision). |
| Scored text | Decoded held-out half with the end-of-story marker replaced by a newline (the marker is a special token in training and plain bytes for `score_text`). The same bytes for every arm. |
| Metric | Bits per byte of the **final-step** model, `leaderboard.score_text` (non-overlapping 256-token windows, EOS as first context), appended with `leaderboard.append_record`. |
| Model | 6 layers, width 384, 6 heads, context 256, RMSNorm, RoPE, tied embedding, no dropout, SDPA, bf16. |
| Budget | 2,000 steps of 32 windows x 256 tokens = 16.4M tokens in every run (0.88 epochs of the slice, random window offsets). Cosine schedule to 0.1, warmup 100 steps, grad clip 1.0, weight decay 0.1. |
| Seeds | 100 for the learning-rate search (validation text only); 0, 1, 2, 3 for the decision (test text). A seed fixes initialisation and data order for every cell. |

Scale: 11.0M parameters, not the 20M of the study page, so that the 28 or more runs fit in about one
GPU-hour on a shared card. Issue text asks for "about 20M, 3 paired seeds"; this recipe uses four
seeds (the repo default) and the smaller model.

Cells (parameters counted with `count_parameters`, tied head once, before any run):

| Cell | Block | Optimizer | Parameters |
|---|---|---|---|
| `modern_adamw` | SwiGLU, `d_ff` 1024 | AdamW | 11,038,848 |
| `modern_muon` | SwiGLU, `d_ff` 1024 | Muon (hidden 2-D weights; embeddings, head, 1-D parameters on AdamW) | 11,038,848 |
| `speedrun_adamw` | `--mlp-type relu2 --qk-norm --value-embeddings --residual-scalars --logit-softcap 15`, `d_ff` 1280 | AdamW | 11,034,264 |
| `speedrun_muon` | same | Muon | 11,034,264 |

The value embeddings add three 1024 x 384 tables (1.18M parameters); `d_ff` is cut from 1536
(the ReLU² width that equals SwiGLU's) to 1280 to pay for them, so all four cells are within 0.05%.

## 3. Learning rate per cell

Seed 100, validation text, final-step model. Start with 5e-4, 1e-3, 2e-3 (half, one, two times the
repo's pretraining default; Muon reuses the number with its 0.18 update scale). If the best rate is
at an edge of the grid, add the next rate (factor 2) beyond it, at most twice in total. The best
rate is fixed for that cell and used by all four decision seeds. The code selects it from the
ledger, so no one picks it by eye. If the best is still at an edge after two extensions, the edge
rate is used and the result says so.

## 4. Verdict rule (written before seeds 0 to 3 ran)

Four contrasts, each on the four paired test-text scores (arm minus baseline, lower is better):

| Contrast | Arm | Baseline |
|---|---|---|
| block, AdamW | `speedrun_adamw` | `modern_adamw` |
| block, Muon | `speedrun_muon` | `modern_muon` |
| optimizer, modern block | `modern_muon` | `modern_adamw` |
| optimizer, speedrun block | `speedrun_muon` | `speedrun_adamw` |

An arm is called better (or worse) only if the two cells' four-seed ranges do **not** overlap and
the gap between the ranges exceeds the wider of the two ranges. Otherwise the row reads "no
measurable difference". Also reported, as description and not as the rule: the paired mean, the
standard error from `stats.paired_difference` and a Student-t 95% interval with 3 degrees of
freedom. The interaction (is the block gain the same under both optimizers?) is described from
the per-seed differences; it gets no verdict. Nothing about the rule changes after results are
read; a deviation would be added below as a dated, labelled section.

Also reported beside every score: total parameters, tokens per second, peak memory and wall
clock of the run (pure measurements of this code on a shared GPU, not a ranking).

## 5. Run

```bash
PYTHONPATH=src python docs/recipes/speedrun_muon.py
```

Every run appends one row (commit, config, per-run history, score) to
[`results/speedrun-muon.jsonl`](results/speedrun-muon.jsonl); rows for rejected learning rates are
kept. Checkpoints are deleted after scoring.

## 6. Deviations from the zoo protocol, and known limits

- The zoo protocol asks for an A/A pair first and a 3-seed exploratory stage then 4 new seeds. Here
  the repo's default rule (four seeds per cell, range rule) is the only decision stage; the A/A
  noise floor belongs to the differential-attention issue (#75). Gains smaller than the seed range
  will read as "no measurable difference", which is the intended behaviour.
- 11M parameters, 16M tokens, one tokenizer and one corpus: nothing here is evidence at 1B parameters.
- Leave-one-out over the five tricks is not run; the bundle is one arm.
