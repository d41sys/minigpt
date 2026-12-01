# BitNet b1.58 ternary weights against full precision (issue #72)

**Status: measured. The protocol (sections 1 to 6) was committed before any run, at
`ebf564b8bcf839d3292901fe7bd0f295e9884718`; results are in section 7.**
Study page: [`../study/02-architectures.md`](../study/02-architectures.md), arm e. Harness:
[`arch_exp.py`](arch_exp.py), driver [`bitnet.py`](bitnet.py), layer `minigpt.quantization`
(`QuantLinear`, shared with the Track 3 quantization issue).

## 1. Question

Quantization-aware training with ternary weights (absmean scale, straight-through estimator) and
8-bit activations: how much bits per byte does it cost against a full-precision model (a) at the
same number of parameters and (b) at the same bits of weight storage?

## 2. Setup (fixed before any run)

| Item | Value |
|---|---|
| Data, budget, optimizer | As in [`speedrun-muon.md`](speedrun-muon.md): TinyStories slice, final-step test bits per byte, 2,000 steps of 32 x 256 tokens, cosine to 0.1, warmup 100, AdamW, bf16. |
| Backbone | 6 layers, width 384, 6 heads, context 256, RMSNorm, RoPE, SwiGLU, tied embedding, no dropout. |
| `fp` | Full precision: 11,038,848 parameters. |
| `ternary` | `--weight-quant ternary --activation-bits 8`: every `Linear` in the blocks is ternary in the forward pass (one absmean scale per matrix) with 8-bit absmax activations per token; embedding and tied head stay float. Same 11,038,848 parameters. No extra input normalisation (the repo's `QuantLinear` differs from the paper's BitLinear there). |
| `fp_small` | Full precision, 6 layers, width 104, 2 heads: 973,432 parameters, chosen so its size equals the ternary model's by the repo's own convention. |
| Size in bits | `quantization.quant_stats`: log2(3) = 1.585 bits per ternary weight, 32 bits for everything else (the embedding, norms, scales). Ternary: 30,331,793 bits. `fp_small`: 31,149,824 bits (+2.7%). `fp`: 353,243,136 bits. |
| Seeds | 100 for the learning-rate search; 0, 1, 2, 3 for the decision. |

The 32-bit convention makes the kept-float parts (embedding and head, 0.39M parameters) 40% of the
ternary model's size; with 16-bit storage of those parts the equal-bits model would be wider. The
repo's helper is used as is, and this is a limit of the "equal bits" arm.

## 3. Learning rate per arm

As in [`speedrun-muon.md`](speedrun-muon.md) section 3, one search per arm. Ternary models often prefer a
higher rate, so the extension rule (up to two factor-2 steps beyond the edge) matters here.

## 4. Verdict rule (written before any run)

Contrasts on final-step test bits per byte, four paired seeds: `ternary` against `fp` (equal
parameters), `ternary` against `fp_small` (equal bits), and, for context, `fp_small` against `fp`.
Different only if the four-seed ranges do not overlap and the gap exceeds the wider range;
otherwise "no measurable difference". Also reported: paired means, standard errors
(`stats.paired_difference`), Student-t 95% intervals with 3 degrees of freedom, the share of
ternary weights that are exactly zero at the end, and the size in bits of every arm.

## 5. Run

```bash
PYTHONPATH=src python docs/recipes/bitnet.py
```

Rows go to [`results/bitnet.jsonl`](results/bitnet.jsonl); checkpoints are deleted after scoring.

## 6. Known limits

- Fake quantization: the forward pass is float arithmetic on rounded weights. Nothing here measures
  speed, memory or energy; "bits" is an idealised packed size, not a stored file.
- 11M parameters and 16M tokens. The BitNet paper's parity claim starts at 3B parameters; at small
  scale the published gap is larger. [INFERENCE] a gap is expected here.
- The flip rate of latent weights between ternary values is not logged.

## 7. Results

25 runs (13 learning-rate runs on seed 100, 12 decision runs) on one shared 24 GB card, 0.61 GPU
hours of run wall clock. Every row of [`results/bitnet.jsonl`](results/bitnet.jsonl) carries the
protocol commit above. No run crashed, was repeated or was dropped, and the rule was not touched.
As a check on the harness, the four `fp` test scores equal those of `modern_adamw` in
[`speedrun-muon.md`](speedrun-muon.md) to four decimals (same code, same seeds).

Selected learning rates (seed 100, validation bits per byte; bold = chosen):

| Arm | 5e-4 | 1e-3 | 2e-3 | 4e-3 | 8e-3 | Chosen |
|---|---|---|---|---|---|---|
| `fp` | 0.9427 | **0.9329** | 0.9389 | | | 1e-3 |
| `ternary` | 1.0208 | 0.9847 | 0.9734 | **0.9624** | 0.9937 | 4e-3 |
| `fp_small` | 1.2414 | 1.1299 | 1.0794 | 1.0583 | **1.0490** | 8e-3 (grid edge) |

`fp_small` was still improving after both permitted extensions, so by the rule its edge rate 8e-3 is
used. Its true optimum may be higher; its validation curve flattens (-0.009 from 4e-3 to 8e-3).

Final-step test bits per byte (lower is better), four seeds:

| Arm | LR | seed 0 | seed 1 | seed 2 | seed 3 | mean | range |
|---|---|---|---|---|---|---|---|
| `fp` (11.04M, 353.2M bits) | 1e-3 | 0.8708 | 0.8647 | 0.8818 | 0.8681 | 0.8713 | 0.8647 to 0.8818 |
| `ternary` (11.04M, 30.3M bits) | 4e-3 | 0.9024 | 0.9086 | 0.9085 | 0.9073 | 0.9067 | 0.9024 to 0.9086 |
| `fp_small` (0.97M, 31.1M bits) | 8e-3 | 1.0098 | 0.9903 | 0.9940 | 0.9909 | 0.9963 | 0.9903 to 1.0098 |

Contrasts (arm minus baseline, paired by seed; verdict by the range rule of section 4):

| Contrast | Verdict | Gap between ranges | Wider range | Paired mean | SE | t 95% interval (3 df) |
|---|---|---|---|---|---|---|
| `ternary` vs `fp` (equal parameters) | **ternary worse** | 0.0207 | 0.0171 | +0.0354 | 0.0038 | +0.0232 to +0.0476 |
| `ternary` vs `fp_small` (equal bits) | **ternary better** | 0.0817 | 0.0195 | -0.0895 | 0.0060 | -0.1086 to -0.0705 |
| `fp_small` vs `fp` (context) | fp_small worse | 0.1085 | 0.0195 | +0.1249 | 0.0055 | +0.1073 to +0.1425 |

Per-seed differences: ternary - fp +0.0317, +0.0439, +0.0267, +0.0392; ternary - fp_small -0.1073,
-0.0817, -0.0854, -0.0836; fp_small - fp +0.1390, +0.1256, +0.1122, +0.1228. Same sign on every seed in
all three contrasts. The ternary-vs-fp gap clears the rule by a small margin (0.0207 against 0.0171).

Descriptions (single runs on a shared card, not a ranking):

| Arm | Share of weights that are exactly zero at the end (4 seeds) | Tokens per second (mean of 4) | Peak memory |
|---|---|---|---|
| `fp` | none quantised | 207k | 1.36 GB |
| `ternary` | 0.324 to 0.326 (0.31 at initialisation) | 188k | 1.35 GB |
| `fp_small` | none quantised | 197k | 0.44 GB |

### Reading

- **At equal parameters the ternary model is worse by about 0.035 bits per byte** (4% of the
  full-precision score): no range overlap, same sign on all four seeds, gap just above the wider range.
- **At equal bits of weight storage (by the repo's 32-bit convention) the ternary model is better by
  about 0.09 bits per byte**, a gap more than four times the seed range. The ternary model uses its
  30M bits better than a float model of that size does at this scale, with the caveat below.
- About a third of ternary weights are exactly zero. The float 11M model needs 11.6 times the bits
  of the ternary one for 0.035 bits per byte of gain.
- The ternary model needed a 4x higher learning rate than `fp` (4e-3 against 1e-3). Tuning matters
  for the size of the gap: at the shared rate 1e-3 the validation gap (seed 100) is 0.0518 (0.9847
  against 0.9329), at each arm's own rate 0.0295 (0.9624 against 0.9329).
- [INFERENCE] The gap at equal parameters is in the direction of the published small-scale gap
  (study page, arm e), but nothing here tests why the ternary model loses; the missing input
  normalisation of `QuantLinear`, the 8-bit activations or the short schedule are candidates, none
  ablated.

### Unverified or limited

- The "equal bits" arm depends on the 32-bit convention for the float parts: 40% of the ternary
  model's bits are its float embedding. With 16-bit storage of those parts the equal-bits float model
  would be wider and the comparison closer. This was not run.
- `fp_small` sits at the edge of its learning-rate grid; a higher rate could lower its score a
  little [INFERENCE: the flattening validation curve suggests far less than the 0.08 gap].
- Fake quantization only: no speed, memory or energy gain exists here, and the measured throughput of
  the ternary arm is lower in this code (188k against 207k tokens per second, single runs).
- One corpus, one scale, one tokenizer. Learning rates were tuned on one seed; the latent weight
  flip rate is not logged.
