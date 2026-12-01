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

## Deviations

None yet.
