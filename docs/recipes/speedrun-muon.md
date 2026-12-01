# Speedrun block crossed with Muon (issue #67)

**Status: measured. The protocol (sections 1 to 6) was committed before any run; results are in section 7.**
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

## 7. Results

Run on one shared GPU, 32 runs (16 learning-rate runs on seed 100, 16 decision runs), 1.17 GPU-hours
of run wall clock. Every row of [`results/speedrun-muon.jsonl`](results/speedrun-muon.jsonl) carries
the protocol commit `7e46032`. The first queue process died once without a traceback (killed from
outside, after the Muon grids and part of the speedrun grid); the relaunch skipped finished runs
and re-ran the interrupted one, so no result was dropped and no rule was touched.

Selected learning rates (seed 100, validation bits per byte; none ended at the grid edge):

| Cell | 5e-4 | 1e-3 | 2e-3 | 4e-3 | 8e-3 | Chosen |
|---|---|---|---|---|---|---|
| `modern_adamw` | 0.9427 | **0.9329** | 0.9389 | | | 1e-3 |
| `modern_muon` | 0.9316 | 0.8886 | **0.8761** | 0.8865 | | 2e-3 |
| `speedrun_adamw` | 0.9329 | 0.9150 | 0.9141 | **0.9108** | 0.9336 | 4e-3 |
| `speedrun_muon` | 0.9026 | 0.8766 | **0.8654** | 0.8717 | | 2e-3 |

Final-step test bits per byte (lower is better), four seeds:

| Cell | LR | seed 0 | seed 1 | seed 2 | seed 3 | mean | range |
|---|---|---|---|---|---|---|---|
| `modern_adamw` | 1e-3 | 0.8708 | 0.8647 | 0.8818 | 0.8681 | 0.8713 | 0.8647 to 0.8818 |
| `modern_muon` | 2e-3 | 0.8127 | 0.8113 | 0.8099 | 0.8117 | 0.8114 | 0.8099 to 0.8127 |
| `speedrun_adamw` | 4e-3 | 0.8768 | 0.8815 | 0.8828 | 0.8726 | 0.8784 | 0.8726 to 0.8828 |
| `speedrun_muon` | 2e-3 | 0.8101 | 0.8148 | 0.8195 | 0.8096 | 0.8135 | 0.8096 to 0.8195 |

Contrasts (arm minus baseline, paired by seed; verdict by the range rule of section 4):

| Contrast | Verdict | Gap between ranges | Wider range | Paired mean | SE | t 95% interval (3 df) |
|---|---|---|---|---|---|---|
| block, AdamW (`speedrun` - `modern`) | no measurable difference | none (overlap) | 0.0171 | +0.0071 | 0.0034 | -0.0037 to +0.0179 |
| block, Muon (`speedrun` - `modern`) | no measurable difference | none (overlap) | 0.0098 | +0.0021 | 0.0029 | -0.0070 to +0.0112 |
| optimizer, modern block (`muon` - `adamw`) | **Muon better** | 0.0520 | 0.0171 | -0.0600 | 0.0041 | -0.0730 to -0.0469 |
| optimizer, speedrun block (`muon` - `adamw`) | **Muon better** | 0.0531 | 0.0102 | -0.0649 | 0.0010 | -0.0682 to -0.0617 |

Per-seed differences: block under AdamW +0.0061, +0.0167, +0.0011, +0.0045; block under Muon
-0.0026, +0.0036, +0.0096, -0.0021; optimizer, modern -0.0581, -0.0534, -0.0719, -0.0564; optimizer,
speedrun -0.0667, -0.0666, -0.0634, -0.0630.

Descriptions (single runs per seed on a shared card, not a ranking):

| Cell | Parameters | Tokens per second (mean of 4) | Peak memory | Run wall clock |
|---|---|---|---|---|
| `modern_adamw` | 11,038,848 | 211k | 1.36 GB | 90 s |
| `modern_muon` | 11,038,848 | 123k | 1.31 GB | 145 s |
| `speedrun_adamw` | 11,034,264 | 174k | 1.80 GB | 107 s |
| `speedrun_muon` | 11,034,264 | 106k | 1.76 GB | 166 s |

### Reading

- **Muon beats AdamW by about 0.06 bits per byte in both blocks**: no overlap, gap about three to
  five times the seed ranges, same sign on every seed. Both optimizers were tuned on the same grid
  rule, and the Muon optimum (2e-3) lies inside its grid. The gain costs about 40% of the tokens per second
  in this code (the Newton-Schulz steps are a pure-PyTorch loop; the repo does not claim a fast kernel).
- **The speedrun block shows no measurable difference** at this scale and budget, with a point
  estimate that is slightly *worse* (+0.007 under AdamW, +0.002 under Muon), inside the seed noise. The
  five-trick bundle uses 17% more memory and is slower here. It does not reproduce a gain on this
  11M-parameter, 2,000-step toy; it is silent about the 124M-parameter, 3,000-step regime the tricks were
  tuned for.
- The block difference under AdamW (+0.0071) and under Muon (+0.0021) differ by 0.005, below the
  seed spread; no claim of an optimizer-by-block interaction is made.
- [INFERENCE] The absence of a block gain may come from tricks that matter at greater depth or
  length (value embeddings, residual scalars, softcap) rather than at 6 layers and 256 tokens; no
  leave-one-out was run to test this.
- Seed 2 of `modern_adamw` (0.8818) is the widest AdamW point; it is kept.

### Unverified or limited

- One corpus, one scale, one tokenizer. The learning rates were tuned on one seed.
- The best rates differ by cell (1e-3 to 4e-3); three of the four grids were extended beyond
  the starting grid by the rule (`speedrun_adamw` twice), and all four optima ended strictly inside their grid.
- Throughput and memory come from single runs on a card shared with other jobs.
