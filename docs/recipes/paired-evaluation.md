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

## Results

Run on 2026-12-02 (Korea clock) on GPU 3 of the shared Korea server, one process at a time, source
at `main` commit `149604b`, protocol commit `96b263a` as pushed before any run (rebased onto `main`
afterwards as `d5c957a`). Per-item benchmark JSONs and the two `benchmark-compare` JSONs are in
[`paired-evaluation/`](../paired-evaluation/).

**The benchmark code reproduces the published table.** The surviving original SFT checkpoint
(`ckpt.pt` SHA-256 `dba15fe92303fe0098b3d57147f04ba0e84846b08b60589fc758e058eb9ab97d`), rescored
with per-item hits, gives the numbers of chat-model.md to all printed decimals: ARC-Easy 0.356 /
0.350, PIQA 0.577 / 0.562, OpenBookQA 0.168 / 0.262, HellaSwag 0.271 / 0.274 (`acc` / `acc_norm`).
All three benchmark files carry identical item-id fingerprints (ARC-Easy `a47ee06e2f9252be`, PIQA
`13a99ff0395622ff`), so `benchmark-compare` paired the same ordered items.

**Retrained pair.** The rebuilt mix has the token counts of the original (232,839,179 training,
12,935,510 validation and 12,935,510 test tokens; the original file's hash was not recorded, so
identity is not shown). Pretraining: 50,557,440 parameters, 6,000 steps, 144,830 tokens/s over 2,715 s
(the original ran at 179,189 tokens/s; the server was loaded), best validation step = last step
(5,999, 20-batch validation loss 2.5272). Final-step model: train 2.4299, validation 2.5072, test
2.4899. SFT: dolly, 3 epochs, 278 s, last epoch loss 1.8004, started from that checkpoint.

### SFT minus pretrain, paired (the pair the issue asks for)

Differences are SFT minus pretrain on the same items. The verdict applies the rule above; for a
negative difference the bound that matters for "borderline" is the one nearest 0 (the upper bound),
by magnitude. The last two columns are the unpaired rule of chat-model.md: the gap needed is
2 sqrt(se_pretrain^2 + se_SFT^2) (2 sqrt(2) se when the two standard errors are equal).

| Task | Metric | n | Pretrain | SFT | Difference | Paired se | 95% interval | MDE | Paired verdict | Unpaired gap needed | Unpaired verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ARC-Easy | acc | 2376 | 0.338 | 0.317 | -0.0210 | 0.0093 | [-0.0393, -0.0028] | 0.0261 | **detected** | 0.0272 | does not separate |
| ARC-Easy | acc_norm | 2376 | 0.335 | 0.318 | -0.0173 | 0.0087 | [-0.0344, -0.0001] | 0.0245 | borderline | 0.0272 | does not separate |
| PIQA | acc | 1838 | 0.569 | 0.550 | -0.0185 | 0.0090 | [-0.0361, -0.0009] | 0.0251 | borderline | 0.0327 | does not separate |
| PIQA | acc_norm | 1838 | 0.557 | 0.538 | -0.0185 | 0.0094 | [-0.0370, -0.0000] | 0.0264 | borderline | 0.0328 | does not separate |
| OpenBookQA | acc | 500 | 0.126 | 0.138 | +0.0120 | 0.0136 | [-0.0146, +0.0386] | 0.0380 | not detected | 0.0428 | does not separate |
| OpenBookQA | acc_norm | 500 | 0.246 | 0.234 | -0.0120 | 0.0165 | [-0.0443, +0.0203] | 0.0462 | not detected | 0.0540 | does not separate |
| HellaSwag | acc | 10042 | 0.271 | 0.271 | -0.0006 | 0.0028 | [-0.0060, +0.0048] | 0.0077 | not detected | 0.0125 | does not separate |
| HellaSwag | acc_norm | 10042 | 0.274 | 0.271 | -0.0029 | 0.0035 | [-0.0097, +0.0039] | 0.0097 | not detected | 0.0126 | does not separate |

Reading:

- **What pairing changes.** The unpaired rule separates none of the eight comparisons. The paired
  rule detects one (ARC-Easy `acc`, -0.021, interval up to -0.0028), and three more intervals
  (ARC-Easy `acc_norm`, PIQA `acc` and `acc_norm`) end within 0.002 of 0, "borderline" by the rule
  above. The paired standard error is 0.45 to 0.68 times the unpaired one (ARC-Easy 0.0093 against
  0.0136, PIQA 0.0090 against 0.0164, OpenBookQA 0.0136 against 0.0214, HellaSwag 0.0028 against
  0.0063), because the two checkpoints answer the same items alike.
- **Direction.** All four ARC-Easy and PIQA differences are negative, between -0.017 and -0.021;
  the pretrained model is the better multiple-choice scorer there. The OpenBookQA and HellaSwag
  differences are within their intervals and their sizes are below the minimum detectable effect
  (0.038 to 0.046 and 0.008 to 0.010): they say "no difference larger than the MDE is detectable
  with these items", not "no difference".
- **Multiplicity.** Eight comparisons without correction; `acc` and `acc_norm` of one task are
  strongly correlated, so these are about four independent looks. One detected comparison with
  three borderline ones is the pattern of a small true decline on ARC-Easy and PIQA, or of
  chance; with one seed per arm this page cannot separate the two. Whether the decline replicates
  would need the four-seed range rule on retrained pairs.
- Not measured here: variation across training seeds, and the original SFT-versus-pretrain pair
  (its pretrained checkpoint is gone). The original's post-hoc paired comparison reported in
  chat-model.md (ARC-Easy -0.021, paired se 0.009) is the same size as the retrained pair's.
- [INFERENCE] The SFT stage fine-tunes the model to continue instruction prompts, which may move it
  slightly away from the plain-continuation scoring of these tasks; this was not tested.

### Original SFT versus retrained SFT (descriptive; different pretraining run)

The new SFT model had 6,000 pretraining steps against the original's 15,000, so this is not a seed
replicate and carries no verdict beyond the interval.

| Task | Metric | n | Original SFT | New SFT | Difference | Paired se | 95% interval | MDE | Paired verdict | Unpaired gap needed | Unpaired verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ARC-Easy | acc | 2376 | 0.356 | 0.317 | -0.0387 | 0.0099 | [-0.0581, -0.0193] | 0.0277 | detected | 0.0274 | separates |
| ARC-Easy | acc_norm | 2376 | 0.350 | 0.318 | -0.0324 | 0.0091 | [-0.0503, -0.0145] | 0.0256 | detected | 0.0274 | separates |
| PIQA | acc | 1838 | 0.577 | 0.550 | -0.0272 | 0.0098 | [-0.0464, -0.0080] | 0.0275 | detected | 0.0327 | does not separate |
| PIQA | acc_norm | 1838 | 0.562 | 0.538 | -0.0239 | 0.0104 | [-0.0443, -0.0036] | 0.0290 | detected | 0.0328 | does not separate |
| OpenBookQA | acc | 500 | 0.168 | 0.138 | -0.0300 | 0.0168 | [-0.0630, +0.0030] | 0.0471 | not detected | 0.0455 | does not separate |
| OpenBookQA | acc_norm | 500 | 0.262 | 0.234 | -0.0280 | 0.0172 | [-0.0617, +0.0057] | 0.0481 | not detected | 0.0546 | does not separate |
| HellaSwag | acc | 10042 | 0.271 | 0.271 | -0.0005 | 0.0029 | [-0.0063, +0.0053] | 0.0082 | not detected | 0.0125 | does not separate |
| HellaSwag | acc_norm | 10042 | 0.274 | 0.271 | -0.0028 | 0.0038 | [-0.0103, +0.0047] | 0.0107 | not detected | 0.0126 | does not separate |

The original SFT model is better on ARC-Easy and PIQA (four intervals exclude 0 by more than
0.002). [INFERENCE] the larger pretraining budget (2.5 times the tokens) explains it; the
pretraining run also differs, so this is confounded and the token budget was not varied in
isolation.

## Deviations

- **Shrink, declared before running:** 6,000 pretraining steps instead of 15,000 (see above). The
  retrained pair is weaker than the original and is not the original pair.
- **Server reboot.** The first pretraining attempt (started 00:49 Korea clock) was killed by a
  reboot of the Korea server at about 00:54 and restarted from scratch with the same command; no
  result of the killed attempt was used. All reported numbers come from the restart (01:01 to 02:06
  for pretraining, which includes about 19 minutes of final-step scoring of the train, validation
  and test halves).
- GPU time on GPU 3: about 1.4 GPU-hours (pretrain process 66 min, SFT 5 min, three benchmark
  passes about 14 min). Below the 2 GPU-hour ceiling.
- The recipe's "lower bound within 0.002 of 0" is applied to the interval bound nearest 0
  (the upper bound for negative differences), as stated above; this reading was not written before
  the run, and under the literal reading (lower bound only) no comparison would have been called
  borderline.
