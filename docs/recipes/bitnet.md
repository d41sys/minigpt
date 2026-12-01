# BitNet b1.58 ternary weights against full precision (issue #72)

**Status: protocol committed before any run. No result is in this file yet.**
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
