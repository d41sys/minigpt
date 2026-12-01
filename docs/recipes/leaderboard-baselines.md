# Bits-per-byte leaderboard: baselines for the existing small configurations

Issue [#65](https://github.com/d41sys/minigpt/issues/65). `minigpt score-text` (fixed-text bits per
byte) and the append-only ledger (`minigpt leaderboard-add`, `minigpt.leaderboard.append_record`)
are already on `main` ([foundation.md](foundation.md#bits-per-byte-and-the-leaderboard)). This
page fills the ledger with the first rows. The protocol below was committed before any run;
deviations are listed under [Deviations](#deviations).

## Protocol (fixed before running)

**Why new runs.** The recorded results of the block ablation ([chat-model.md](chat-model.md#1-block-ablation-pre-registered-rule))
are per-token losses; the checkpoints were not retained on the Korea server (searched under `~/mg`:
only the SFT chat checkpoint exists). A per-token loss cannot be turned into bits per byte after the
fact by an approximate token/byte ratio, so the three arms are **retrained and scored by
`score-text`**. The rows are labelled "new run, same configuration"; they are not the original
checkpoints.

| | |
|---|---|
| Setup | exactly the [block-ablation setup](chat-model.md#1-block-ablation-pre-registered-rule): first 50 MB of TinyStories (`minigpt data tinystories`), the existing 1,024-token BPE (`runs/tokenizer.json`), 6 layers, d_model 256, 8 heads, context 256, batch 32, 4,000 steps, lr 1e-3, dropout 0.1, AdamW, `--final` (final-step model), seeds 0-3 |
| Arms | A: GPT-2 block (defaults). B: `--norm rmsnorm --mlp-type swiglu --pos-encoding rope`. C: B plus `--num-kv-heads 4 --d-ff 784` |
| Hardware | GPU 2 of the shared Korea server, one process at a time |
| Scored text | a fixed UTF-8 file cut from the TinyStories file: the stories that follow the first `<|endoftext|>` at or after 92% of the characters (the training cut is 90% of the tokens, so these stories were never trained on), joined by a blank line, no markers. Its SHA-256, byte and token counts go into every ledger row. The separator differs from training (where stories are separated by the special token), a small distribution shift that is the same for every arm |
| Metric | `val_bpb` = `bpb` of `score-text` (context 256, `nonoverlapping-eos-first-v1` boundary), final-step model. Lower is better |
| Ledger row | `arm`, `seed`, `bpb`, `params`, `tokens` (tokens seen in training: optimiser steps x batch x context), `train_seconds`, `commit`, `status`, text hash and boundary. Written with `leaderboard-add` from the pretrain result and the `score-text` JSON. A run that fails is recorded with status `crash` and `bpb` null, never retried silently; a completed scored run has status `keep` |
| Reproduction check | per-token test loss of each new run (from `pretrain --final`) within 0.01 of the corresponding recorded seed in the block-ablation tables (A 1.4182/1.4200/1.4198/1.4164, B 1.3424/1.3342/1.3317/1.3290, C 1.3375/1.3327/1.3326/1.3391 for seeds 0-3). All 12 inside: "reproduced". Otherwise the numbers are reported as they are and called "not reproduced to 0.01" |
| Verdict rule | for a pair of arms, X is better only if its four per-seed bpb ranges and the other's do not overlap and the gap between them (min of the worse minus max of the better) exceeds the wider of the two ranges. Otherwise no measurable difference. Pairs: B vs A and C vs B (the pre-registered pairs of the ablation), A vs C as a third |

Wall times are of a shared GPU and are not comparable between rows run at different moments; they
are recorded because the leaderboard asks for them, not ranked on.

## Commands

```bash
minigpt data tinystories
# fixed text, run once: stories after the first marker at or after 92% of the characters
python3 - <<'PY'
text = open("data/raw/tinystories.txt", encoding="utf-8").read()
marker = "<|endoftext|>"
start = text.index(marker, int(len(text) * 0.92)) + len(marker)
stories = [s.strip() for s in text[start:].split(marker) if s.strip()]
open("data/heldout_tinystories.txt", "w", encoding="utf-8").write("\n\n".join(stories))
PY
minigpt pretrain --corpus tinystories --steps 4000 --eval-interval 250 --final --seed S \
  --name lb_ARM_sS --results-out runs/lb/ARM_sS.json [arm flags]
minigpt score-text --checkpoint runs/lb_ARM_sS/last.pt --text data/heldout_tinystories.txt \
  --arm ARM --seed S --json-out runs/lb/ARM_sS.score.json
```

## Results

Run on 2026-12-01 and 2026-12-02 (Korea clock) on GPU 2 of the shared Korea server, one run at a
time, source at `main` commit `149604b`, protocol commit `22ee726`. The 12 rows are in
[`leaderboard/ledger.jsonl`](../leaderboard/ledger.jsonl) and summarised in
[`leaderboard.md`](../leaderboard.md). Fixed text: 3,941,895 bytes, 1,666,821 tokens, SHA-256
`a2de95c2d78d9f55631fdc7d38073edb8730b431620292550c72fa903a59e72d`, context 256, boundary
`nonoverlapping-eos-first-v1` (the per-run score JSONs hold the scored token count; the ledger's
`tokens` field is the training tokens). All 12 runs completed and scored: 12 `keep` rows, no
`discard` or `crash` (the ledger supports both; none occurred in this experiment).

### Per-seed numbers (final-step model)

| Arm | Seed | bpb | Test loss per token | Recorded test loss (chat-model.md) | Gap | Params | Tokens seen | Train s |
|---|---|---|---|---|---|---|---|---|
| A | 0 | 0.9177 | 1.4204 | 1.4182 | +0.0022 | 5,066,752 | 32,768,000 | 118 |
| A | 1 | 0.9133 | 1.4168 | 1.4200 | -0.0032 | 5,066,752 | 32,768,000 | 135 |
| A | 2 | 0.9167 | 1.4186 | 1.4198 | -0.0012 | 5,066,752 | 32,768,000 | 136 |
| A | 3 | 0.9168 | 1.4197 | 1.4164 | +0.0033 | 5,066,752 | 32,768,000 | 141 |
| B | 0 | 0.8720 | 1.3435 | 1.3424 | +0.0011 | 5,098,496 | 32,768,000 | 169 |
| B | 1 | 0.8601 | 1.3321 | 1.3342 | -0.0021 | 5,098,496 | 32,768,000 | 160 |
| B | 2 | 0.8674 | 1.3355 | 1.3317 | +0.0038 | 5,098,496 | 32,768,000 | 163 |
| B | 3 | 0.8588 | 1.3261 | 1.3290 | -0.0029 | 5,098,496 | 32,768,000 | 164 |
| C | 0 | 0.8600 | 1.3332 | 1.3375 | -0.0043 | 5,073,344 | 32,768,000 | 178 |
| C | 1 | 0.8583 | 1.3276 | 1.3327 | -0.0051 | 5,073,344 | 32,768,000 | 164 |
| C | 2 | 0.8617 | 1.3280 | 1.3326 | -0.0046 | 5,073,344 | 32,768,000 | 161 |
| C | 3 | 0.8642 | 1.3399 | 1.3391 | +0.0008 | 5,073,344 | 32,768,000 | 168 |

**Reproduction check.** The largest gap between a new run's per-token test loss and the recorded
value is 0.0051 (C, seed 1), inside the 0.01 bound for all 12 runs: **reproduced** by the rule
committed above. The runs are not bit-identical to the recorded ones (GPU kernels are not
deterministic and the data pipeline is the same code), so these are new runs with the same
configuration, as labelled in the ledger (`source` field), not the original checkpoints.

### Verdict (range rule on bpb, four seeds)

| Arm | bpb range | Mean | Range width |
|---|---|---|---|
| A GPT-2 block | 0.9133-0.9177 | 0.9161 | 0.0044 |
| B modern block | 0.8588-0.8720 | 0.8646 | 0.0133 |
| C modern + GQA 8q/4kv | 0.8583-0.8642 | 0.8611 | 0.0059 |

| Pair | Gap (min of worse minus max of better) | Wider range | Verdict |
|---|---|---|---|
| B vs A | 0.9133 - 0.8720 = 0.0412 | 0.0133 | **B better** (mean 0.8646 vs 0.9161, -0.0516 bpb, -5.6%) |
| C vs B | ranges overlap (B's maximum 0.8720 is above C's minimum 0.8583) | 0.0133 | **no measurable difference** (mean -0.0035 for C) |
| A vs C | 0.9133 - 0.8642 = 0.0490 | 0.0059 | **C better** (mean -0.0551 bpb) |

The verdicts are the ones of the block ablation, now in a unit that does not depend on the
tokenizer: the modern block is about 0.05 bits per byte better than the GPT-2 block at 5M
parameters, and grouped-query attention does not separate from multi-head attention. The 5.6%
bpb improvement matches the 5.9% per-token test-loss improvement recorded in chat-model.md.
As there, the arms differ in three parts at once (norm, MLP, positions), so which part carries the
gain is not separated.

### Deviations and limits

- **Server reboot.** The Korea server rebooted at about 00:54 (Korea clock) while the seed-3 runs
  were in progress. Seeds 0-2 of all arms were complete and in the ledger. Seed 3 of A had started and
  left no record; seed 3 of all three arms was rerun from scratch with the unchanged command after
  the reboot (`lb_run` with `for s in 3`). No partial result was used.
- Wall times are of a shared card with other jobs of ours running on neighbouring cards (the
  [profiling](profiling.md) runs, then the pair and depth runs); they are recorded because the
  leaderboard asks for them and not ranked on. `Train s` excludes evaluation and checkpointing.
- The fixed text joins stories with a blank line where training used a special token between
  stories; the shift is identical for all arms.
- The absolute bpb values belong to this text, tokenizer-independent as a unit but not comparable
  with any other text (different SHA-256) or with scores from a different boundary convention.
- One corpus, one size (5M), 4,000 steps (about 1.75 epochs of the 50 MB prefix).
- GPU time: about 0.7 GPU-hours (12 runs of about 3.4 minutes including data encoding, scoring
  and the interrupted seed-3 start).
