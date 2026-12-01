# Depth as one dial: bits per byte against training FLOPs

Issue [#76](https://github.com/d41sys/minigpt/issues/76). `--depth D` (an architecture preset: D layers,
d_model 64 D, D heads of width 64) is already on `main`; explicit flags override it. This page
trains four depths at one tokens-per-parameter ratio and draws bits per byte against training FLOPs.
The protocol below was committed before any run; deviations are listed under
[Deviations](#deviations).

## Protocol (fixed before running)

This is a descriptive measurement: **one seed (0) per point, one training run per depth, no
repeats**. A curve of four points with no seed range cannot show a small gap between two points
and cannot establish a scaling-law exponent; no verdict rule applies and none is claimed.

| | |
|---|---|
| Depths | 4, 6, 8, 10 (`--depth D`; width 64 D; D heads; `--num-kv-heads D/2`), modern block (`--norm rmsnorm --mlp-type swiglu --pos-encoding rope`), context 512, vocabulary 6,400 (the chat tokenizer), tied embeddings, dropout 0 |
| Parameters (counted from the config before running) | 4,599,552 / 12,216,192 / 26,917,376 / 49,635,200 |
| Data | the chat mix of [chat-model.md](chat-model.md#data-and-licences) rebuilt with `minigpt data chatmix` (TinyStories + FineWeb-edu, 232.8M training tokens), `pretrain --corpus chatmix`, the largest run is about 1.07 epochs |
| Equal tokens per parameter | **5 tokens per parameter** (total parameters, tied embedding counted once). Batch 32 windows of 512 tokens = 16,384 tokens per step, no accumulation; steps = round(5 N / 16,384): 1,404 / 3,728 / 8,215 / 15,148. The ratio is a budget choice (about 5x below the Chinchilla rule of thumb of 20, and one epoch of the mix at the largest size), not a compute-optimal ratio; the curve is for this ratio only |
| Optimiser | AdamW, weight decay 0.1 (default), clip 1.0, bf16 autocast, warm-up `steps // 20`, cosine to 10%. Peak learning rate 1e-3 x sqrt(256 / d_model): 1.00e-3, 8.16e-4, 7.07e-4, 6.32e-4. The rule is fixed here, anchored to the 1e-3 used for the 5M models, and **not tuned**; it is one learning rate per point, so differences between points also include how well this rule fits each size [INFERENCE: untested] |
| Score | final-step model (`--final`). `score-text` bits per byte (context 512, `nonoverlapping-eos-first-v1`) on a fixed UTF-8 file: the documents that follow the first `<|endoftext|>` at or after 95% of the characters of `chatmix.txt`, taken in order up to 4,000,000 bytes at a document boundary, joined by a blank line, no markers. The training cut is 90% of the tokens, so none of these documents was trained on. Hash, byte and token counts in the result. Also the per-token test loss printed by `pretrain` for reference |
| x axis | training FLOPs = `flops_per_token(model, 512)` x tokens trained (the repo's 6 N + 12 L d T estimate, N without the position table; an estimate, not a measurement). Tokens trained are the `tokens` of the run summary |
| Hardware | GPU 2 of the shared Korea server, one process at a time; wall times are recorded but not part of the curve |
| Plot | one SVG, `docs/diagrams/minigpt-depth-scaling.svg`, in the style of `minigpt-labs.svg` (white background, GitHub colours, `viewBox` width 960), log-scaled FLOPs on x, bits per byte on y, four labelled points joined by straight segments and the text "one seed per point". No fitted curve: four points cannot support a three-parameter law, and none is drawn |
| Budget | estimated 1 to 1.5 GPU-hours in total, below the ~2 GPU-hour ceiling; no shrink needed |

What would be reported: a table of depth, parameters, steps, tokens, tokens per parameter, FLOPs,
final train/val/test loss per token, bits per byte, tokens per second and wall time; the plot;
whether bits per byte falls at every step along the FLOPs axis (an observation about these four
points). Untested explanations for the shape are marked [INFERENCE].

## Commands

```bash
# fixed text, run once
python3 - <<'PY'
text = open("data/raw/chatmix.txt", encoding="utf-8").read()
marker = "<|endoftext|>"
start = text.index(marker, int(len(text) * 0.95)) + len(marker)
docs, size = [], 0
for doc in (d.strip() for d in text[start:].split(marker)):
    if not doc:
        continue
    if size + len(doc.encode("utf-8")) > 4_000_000:
        break
    docs.append(doc)
    size += len(doc.encode("utf-8"))
open("data/heldout_chatmix.txt", "w", encoding="utf-8").write("\n\n".join(docs))
PY
# per depth D with steps S and learning rate LR from the table above
minigpt --tokenizer chat/tokenizer.json pretrain --corpus chatmix --name depth_D --depth D \
  --num-kv-heads K --norm rmsnorm --mlp-type swiglu --pos-encoding rope --context-length 512 \
  --dropout 0 --lr LR --steps S --batch-size 32 --bf16 --eval-interval 1000 --final --seed 0 \
  --results-out runs/depth/D.json
minigpt --tokenizer chat/tokenizer.json score-text --checkpoint runs/depth_D/last.pt \
  --text data/heldout_chatmix.txt --arm depth-D --seed 0 --json-out runs/depth/D.score.json
```

## Results

Run on 2026-12-02 (Korea clock) on GPU 2, one process at a time, source at `main` commit
`149604b`, protocol commit `02d133d` as pushed before any run (rebased onto `main` afterwards).
**One run, seed 0, per depth; this is a measurement of four points, not a verdict.** Held-out text:
3,951,022 bytes, 1,053,606 tokens, SHA-256
`3d409a0a8b1cfe50054dc6694a6eeb6ab172abf7dd4ce5e8d453c3680cf0b63d` (2,131 documents). Per-run JSONs,
the score JSONs and the point table are in [`depth-scaling/`](../depth-scaling/).

![minigpt depth scaling: bits per byte of a fixed held-out text against training FLOPs for depths 4, 6, 8 and 10, one seed per point](../diagrams/minigpt-depth-scaling.svg)

| Depth | d_model | Params | Steps | Peak LR | Tokens | Tokens / param | FLOPs / token | Training FLOPs | bpb | Test loss / token | Tokens/s | Train s | Peak GPU memory (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 256 | 4,599,552 | 1,404 | 1.00e-3 | 23,003,136 | 5.00 | 33,888,768 | 7.80e14 | 1.4439 | 3.6657 | 249,928 | 92 | 2.10 |
| 6 | 384 | 12,216,192 | 3,728 | 8.16e-4 | 61,079,552 | 5.00 | 87,452,928 | 5.34e15 | 1.2036 | 3.0110 | 316,385 | 193 | 3.22 |
| 8 | 512 | 26,917,376 | 8,215 | 7.07e-4 | 134,594,560 | 5.00 | 186,670,080 | 2.51e16 | 1.0955 | 2.7146 | 238,083 | 565 | 4.88 |
| 10 | 640 | 49,635,200 | 15,148 | 6.32e-4 | 248,184,832 | 5.00 | 337,132,800 | 8.37e16 | 1.0199 | 2.5112 | 147,372 | 1,684 | 6.99 |

The parameter counts equal those fixed in the protocol. FLOPs per token are the repo's
`flops_per_token(model, 512)` (an estimate, not a measurement). The test loss per token is on the
mix's own test half and is not the score; the score is the bits-per-byte column.

What the four points show, and no more:

- Bits per byte falls at every step along the FLOPs axis: 1.4439, 1.2036, 1.0955, 1.0199.
- The drop per tenfold FLOPs shrinks along the curve: 0.29 bits per byte per decade between
  depths 4 and 6, 0.16 between 6 and 8, 0.14 between 8 and 10 (differences divided by
  log10 of the FLOPs ratios 0.84, 0.67 and 0.52). That is a description of three segments; with one
  seed and four points it is not a fitted exponent and the page claims none.
- [INFERENCE, untested] Part of the shape may come from the fixed 5 tokens per parameter and the
  untuned learning-rate rule rather than from depth itself; the smallest model also spends a larger
  share of its parameters on the 1.6M-parameter embedding.
- Tokens per second is not monotone in depth (depth 6 is the fastest) and the wall times were taken on
  a shared server; they are not part of the curve.

## Deviations

- **Server reboot.** The Korea server rebooted at about 00:54 (Korea clock) before the depth runs
  started; the depth runs began after the reboot at 01:11 and none was interrupted.
- The fixed text is 3,951,022 bytes: the 4,000,000-byte limit counted document bytes, and the
  blank-line separators and the stop at a document boundary left it below the limit. No document
  of the training cut is in it.
- GPU time: about 1.5 GPU-hours elapsed on GPU 2 (0.7 GPU-hours of training; the rest is start-up,
  the final-step scoring of the train, validation and test halves, and held-out scoring).
