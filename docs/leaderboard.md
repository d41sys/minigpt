# Leaderboard: bits per byte on a fixed text

One metric that stays comparable when the tokenizer or architecture changes: `val_bpb`, the bits
per UTF-8 byte of a fixed text file, scored by `minigpt score-text` (every target token once,
context length and boundary convention recorded). The per-trial record is the append-only ledger
[`leaderboard/ledger.jsonl`](leaderboard/ledger.jsonl); this page summarises it. Rejected (`discard`)
and crashed (`crash`, with `bpb` null) trials are written to the same ledger.

**Rows are comparable only within one text.** Every row of the table below was scored on the same
file (3,941,895 bytes, SHA-256 `a2de95c2d78d9f55631fdc7d38073edb8730b431620292550c72fa903a59e72d`,
context 256, boundary `nonoverlapping-eos-first-v1`) and trained under one comparison budget
(4,000 steps, batch 32, context 256 = 32,768,000 tokens, AdamW, learning rate 1e-3, dropout 0.1).
A row scored on another text, context or budget is a separate table, not a lower or higher
rank. Method, verdict rule and limits: [recipes/leaderboard-baselines.md](recipes/leaderboard-baselines.md).

## TinyStories 50 MB prefix, 5M models, 4 seeds, final-step model

| Arm | Description | bpb s0 / s1 / s2 / s3 | Mean | Params | Tokens seen | Train s (min-max) | Commit | Status |
|---|---|---|---|---|---|---|---|---|
| A | GPT-2 block: LayerNorm, GELU MLP (d_ff 1024), learned positions, 8 MHA heads | 0.9177 / 0.9133 / 0.9167 / 0.9168 | 0.9161 | 5,066,752 | 32,768,000 | 118-141 | 149604b | keep (4 seeds) |
| B | modern block: RMSNorm, SwiGLU (d_ff 704), RoPE, 8 MHA heads | 0.8720 / 0.8601 / 0.8674 / 0.8588 | 0.8646 | 5,098,496 | 32,768,000 | 160-169 | 149604b | keep (4 seeds) |
| C | B with 8 query / 4 key-value heads, d_ff 784 | 0.8600 / 0.8583 / 0.8617 / 0.8642 | 0.8611 | 5,073,344 | 32,768,000 | 161-178 | 149604b | keep (4 seeds) |

Lower is better. By the four-seed range rule B is better than A and C is better than A; B and C
do not separate. Arms A and B are the GPT-2-block and modern-block configurations of
[chat-model.md](recipes/chat-model.md#1-block-ablation-pre-registered-rule), retrained and
rescored here (new runs with the same configuration, not the original checkpoints). Train seconds
are wall times on a shared GPU and are not a ranking criterion.

## Adding a row

```bash
minigpt score-text --checkpoint runs/ARM_sS/last.pt --text data/heldout_tinystories.txt \
  --arm ARM --seed S --json-out score.json
# add training tokens and wall time to the JSON, then append it:
minigpt leaderboard-add --record score.json --ledger docs/leaderboard/ledger.jsonl
```

A record needs `arm`, an integer `seed`, `commit`, `status` (`keep`, `discard` or `crash`) and, for
a scored run, `bpb`, `text_sha256` and `boundary`. A crashed run has `"bpb": null`, never 0.
