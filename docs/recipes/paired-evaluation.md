# Paired evaluation of the chat model: pretrain versus SFT

Issue [#63](https://github.com/d41sys/minigpt/issues/63). The paired statistics
(`minigpt.stats.paired_difference`, `minigpt benchmark-compare`, per-item hits in `benchmark
--json-out`, minimum detectable effect, `pass_all`) are already on `main`; their formulas are in
[foundation.md](foundation.md#paired-evaluation). This page re-reports the chat-model benchmark table of
[chat-model.md](chat-model.md#3-benchmarks) with them. The protocol below was committed before any
run; deviations are listed under [Deviations](#deviations).

## Why the pair is retrained

Only the SFT checkpoint of the 2026-11-28 chat model survives on the Korea server
(`~/mg/main/runs/chat/ckpt.pt`, with its tokenizer); the pretrained checkpoint it was fine-tuned
from was not kept (searched under `~/mg`, `/tmp`). An old aggregate table cannot be paired, so:

1. The surviving **original SFT** checkpoint is re-scored with per-item hits. This checks that the
   benchmark code reproduces the published numbers (accuracy equal to the three printed decimals on
   all four tasks) and gives the original SFT model item-level scores.
2. A **minimal pair is retrained** under the recipe of chat-model.md section 2 with one change, the
   shrink below, and scored on identical item IDs: `new-pretrain` and `new-SFT` (SFT starts from the
   new pretrained checkpoint). `benchmark-compare` pairs them.

**Shrink (stated before running).** The original pretraining took about 1.8 GPU-hours at 15,000
steps (983M tokens, 4.2 epochs). With the issue's ~2 GPU-hour ceiling for the whole measurement, the
retrained pretraining uses **6,000 steps (393M tokens, 1.7 epochs) at the same global batch (65,536
tokens), peak learning rate 5e-4, cosine to 5e-5 and 5% warm-up** (the CLI derives warm-up as
`steps // 20`: 300 steps, the same fraction as the original's 750 of 15,000). Everything else is the
original recipe: same architecture (50,557,440 parameters), same tokenizer file, same mix rebuilt
with the same command, seed 0, bf16 autocast, dropout 0, `--final`, SFT `--dataset dolly --epochs 3
--lr 1e-4 --batch-size 16`. The retrained pair is therefore a weaker model than the original and is
not the original pair; results say what paired statistics show for *a* pretrain/SFT pair of this
shape. The rebuilt mix may differ from the original file (its hash was not recorded).

## Statistics and decision rule (fixed now)

Per task and per metric (`acc`, `acc_norm`), `benchmark-compare` reports SFT minus pretrain over the
same ordered items: the mean difference, its paired standard error, the normal 95% interval, the
item count and the minimum detectable effect (5% two-sided, 80% power) at the observed paired
standard error. Verdict per task and metric, one training seed per arm:

- **Detected** only if the 95% interval excludes 0. Otherwise **not detected**.
- Compared in the table with the unpaired rule of chat-model.md (gap above 2 sqrt(2) se, the
  unpaired standard errors of the two accuracies), so the page can say what pairing changes.
- Eight comparisons are made (4 tasks, 2 metrics) and no multiplicity correction is applied: an
  interval that only just excludes 0 is called "borderline", not "detected", when its lower bound
  is within 0.002 of 0.
- These intervals cover the sampling of benchmark items for these two checkpoints. They do not cover
  the variation of training seeds, which was not measured (one seed per arm). The four-seed
  range rule (non-overlapping ranges, gap above the wider range, gap above 0.05 for accuracy at
  n = 200) stays the rule for deciding whether a training change works; it cannot be applied here.
- Descriptive extra: original SFT versus new SFT, paired on the same items, labelled "different
  pretraining budget (and a different pretraining run)", not a seed replicate.

## Measurements recorded

Benchmark JSON per checkpoint (per-item hits, ids, fingerprints), `benchmark-compare` JSON, the
per-task MDE, wall times and the pretraining summary block. GPU 3, one process at a time.

## Commands

```bash
minigpt data chatmix && minigpt data dolly
# ~/mg/main/runs/chat/tokenizer.json is the original chat tokenizer
A="--norm rmsnorm --mlp-type swiglu --pos-encoding rope --num-kv-heads 4 --d-model 512 \
  --num-layers 16 --num-heads 8 --context-length 512"
minigpt --tokenizer chat/tokenizer.json pretrain --corpus chatmix --name pair_pre $A --dropout 0 \
  --lr 5e-4 --steps 6000 --batch-size 32 --grad-accum 4 --bf16 --eval-interval 500 --final --seed 0
minigpt --tokenizer chat/tokenizer.json sft --base runs/pair_pre/ckpt.pt --dataset dolly \
  --epochs 3 --lr 1e-4 --batch-size 16 --out runs/pair_sft/ckpt.pt
for m in orig_sft pair_pre pair_sft; do
  minigpt --tokenizer chat/tokenizer.json benchmark --checkpoint <ckpt of m> --json-out runs/$m.bench.json
done
minigpt benchmark-compare --baseline runs/pair_pre.bench.json --arm runs/pair_sft.bench.json
```

SFT starts from `ckpt.pt`, the best-validation checkpoint, as in the original run (where it was
the last step). The pretrained arm that is benchmarked is the same file. If the best-validation step
is not the last step, that is reported with the results.

## Deviations

None yet.
