# Training pipeline and model v2: QK-Norm, value/x0 residuals, fast Muon, WSD, and SFT validation

This recipe upgrades `minigpt`'s pretraining/SFT pipeline and modern transformer block, then tests
each addition on the Korea server (RTX 4090, CUDA) against the published 5M TinyStories Modern+GQA
baseline of [`chat-model.md`](chat-model.md#1-block-ablation-pre-registered-rule) and at 21M
parameters with downstream Dolly-15k SFT.

Every new `GPTConfig` field and CLI flag defaults to off, so all existing checkpoints load unchanged
and all 322 unit tests pass.

## 1. What changed

### Model (`src/minigpt/model.py`)
- **`--qk-norm`** (`GPTConfig.qk_norm`): per-head `nn.RMSNorm(head_dim, eps=1e-5)` on Q and K
  before RoPE (Qwen3 / OLMo 2 / Gemma 3 style). Stabilises attention logits and variance.
- **`--value-residual`** (`GPTConfig.value_residual`): ResFormer value skip from layer 0's raw V
  into every deeper layer via a learned 1-D per-KV-head sigmoid gate `v = (1 - g) * v + g * v0`,
  applied before KV caching so cached generation matches uncached forward exactly.
- **`--x0-residual`** (`GPTConfig.x0_residual`): learned per-block skip from token embeddings
  `x = resid_lambda * x + x0_lambda * x0` (modded-nanogpt style).
- **`--no-bias`**, **`--logit-cap`** (Gemma 2 `cap * tanh(logits / cap)`), **`--rope-theta`**:
  opt-in config flags exposed on `pretrain`.
- **RoPE bf16 dtype fix**: `apply_rope` rotates in fp32 and casts back to `v.dtype` so bf16
  Flash/CuDNN SDPA kernels stay active instead of upcasting Q/K to fp32.
- **Decoding (`generate`)**: optional `--top-p` (nucleus sampling) and `--repetition-penalty`
  (CTRL penalty).

### Training & SFT pipeline (`data.py`, `train.py`, `sft.py`, `cli.py`)
- **`RandomWindowLoader`** (`data.py`): O(1) startup vectorized random-offset batching using
  `torch.randint`, replacing `DataLoader(SlidingWindowDataset(stride=1), shuffle=True)` which
  allocated a 1.86 GB `torch.randperm(233M)` on `chatmix`. Also keeps `chatmix` / `tinystories`
  cached training tokens in `int32` (halving RAM) and pins host batches on CUDA.
- **CUDA & Muon speedups** (`train.py`): TF32 matmul precision (`high`), fused `AdamW` on CUDA,
  `bfloat16` Tensor Core iterations in `newton_schulz` on CUDA (verified singular values
  `0.9941–1.0059` vs exact `1.0`), `bf16` evaluation in `window_losses`, optional `--compile`
  (with automatic `_orig_mod` unwrapping in `save_checkpoint`), and `tinystories` `.npy` token
  caching.
- **Schedules, stability, checkpointing** (`train.py`, `cli.py`): `--lr-schedule wsd`
  (Warmup-Stable-Decay with `--decay-frac`), `--weight-decay`, `--warmup-steps`, `--grad-clip`,
  `--z-loss`, `--resume`, and fixed `--final` checkpoint saving so `ckpt.pt` holds the final step.
- **SFT upgrades** (`sft.py`, `cli.py`): per-epoch held-out `val_loss` evaluation (`evaluate_sft_loss`),
  `--bf16`, `--grad-accum`, `--lr-schedule cosine|wsd|constant`, `--select-best` (restores lowest
  held-out val epoch), and `--compile`.

## 2. Pre-registered 4-seed ablation (5M TinyStories)

Exact setup of [`chat-model.md`](chat-model.md#1-block-ablation-pre-registered-rule): first 50 MB
of TinyStories, existing 1024-token BPE, 6 layers, `d_model 256`, 8 query / 4 KV heads, `d_ff 784`,
context 256, batch 32, 4,000 steps (32.8M tokens, 1.75 epochs), `lr 1e-3`, `dropout 0.1`, `--bf16
--compile --final`, seeds 0–3.

Verdict rule (same as `chat-model.md` Section 1): **X is better than Y** iff the four per-seed
ranges do not overlap and the gap (`min(Y) - max(X)`) exceeds the wider of the two ranges, on both
test and val halves.

| Arm | Flags (on top of C0) | Params | Test loss s0 / s1 / s2 / s3 | Test mean (range) | Val mean (range) |
|---|---|---:|---|---|---|
| Ref: `chat-model.md` Arm A (GPT-2) | LayerNorm, GELU, learned pos, MHA | 5,066,752 | 1.4182 / 1.4200 / 1.4198 / 1.4164 | 1.4186 (0.0036) | 1.5061 (0.0055) |
| Ref: `chat-model.md` Arm C (Modern+GQA) | RMSNorm, SwiGLU, RoPE, GQA 8q/4kv | 5,073,344 | 1.3375 / 1.3327 / 1.3326 / 1.3391 | 1.3355 (0.0065) | 1.4273 (0.0070) |
| **C0** Baseline (v2 pipeline) | Modern+GQA, AdamW, cosine | 5,073,344 | 1.3316 / 1.3264 / 1.3345 / 1.3311 | 1.3309 (0.0081) | 1.4219 (0.0073) |
| **C1** + Arch v2 | `--no-bias --qk-norm --value-residual --x0-residual` | 5,058,208 (−0.30%) | 1.3019 / 1.3042 / 1.3030 / 1.3027 | **1.3029** (0.0023) | **1.3918** (0.0014) |
| **C2** + Muon | `--optimizer muon` | 5,073,344 | 1.2984 / 1.2971 / 1.2976 / 1.2987 | **1.2979** (0.0016) | **1.3885** (0.0020) |
| **C3** Arch v2 + Muon | C1 + `--optimizer muon` | 5,058,208 (−0.30%) | 1.2797 / 1.2800 / 1.2825 / 1.2811 | **1.2808** (0.0029) | **1.3723** (0.0050) |
| **C4** Arch v2 + Muon + WSD | C3 + `--lr-schedule wsd --decay-frac 0.2` | 5,058,208 (−0.30%) | 1.2720 / 1.2735 / 1.2753 / 1.2730 | **1.2735** (0.0033) | **1.3648** (0.0028) |

### Pairwise verdicts (4 seeds)

| Pair | Test: gap vs wider range | Val: gap vs wider range | Mean Δ test | Verdict |
|---|---|---|---|---|
| C1 vs C0 | `0.0222` vs `0.0081` | `0.0251` vs `0.0073` | −0.0280 (−2.1%) | **C1 better** |
| C2 vs C0 | `0.0277` vs `0.0081` | `0.0279` vs `0.0073` | −0.0329 (−2.5%) | **C2 better** |
| C3 vs C2 | `0.0146` vs `0.0029` | `0.0125` vs `0.0050` | −0.0171 (−1.3%) | **C3 better** |
| C4 vs C3 | `0.0044` vs `0.0033` | `0.0038` vs `0.0050` | −0.0073 (−0.6%) | **mixed** (test passes, val non-overlapping below wider range) |
| **C4 vs C0** | `0.0511` vs `0.0081` | `0.0513` vs `0.0073` | **−0.0574 (−4.3%)** | **C4 better** |

Context against [`deepseek-v4.md`](deepseek-v4.md#size-matched-dense-controls) on the exact same
50 MB TinyStories split and 4,000-step budget: **C4 (5.06M dense)** reaches `1.2735` test loss,
beating both the **12.84M all-DeepSeek-V4** model (`1.284–1.288`, 2.5× total params) and the
**13.03M dense AdamW** control (`1.289`) with 60% fewer parameters.

## 3. Single-feature isolation and keep-bias follow-up (2 seeds, exploratory)

Each architectural change from C1 tested alone on top of C0 (seeds 0 and 1, same 4,000-step setup):

| Variant | Params | Test loss s0 / s1 | Mean Δ test vs C0 (s0/s1 mean 1.3290) | Val loss s0 / s1 |
|---|---:|---|---:|---|
| C0 baseline (s0/s1) | 5,073,344 | 1.3316 / 1.3264 | baseline | 1.4222 / 1.4176 |
| `--no-bias` alone | 5,057,792 | 1.3335 / 1.3437 | +0.0096 (worse) | 1.4232 / 1.4328 |
| `--qk-norm` alone | 5,073,728 (+384) | **1.3128 / 1.3134** | **−0.0159** | **1.4007 / 1.4024** |
| `--value-residual` alone | 5,073,364 (+20) | **1.3263 / 1.3200** | **−0.0058** | **1.4146 / 1.4085** |
| `--x0-residual` alone | 5,073,356 (+12) | 1.3292 / 1.3251 | −0.0018 | 1.4209 / 1.4178 |
| **C5** (C4 keeping biases) | 5,073,760 (+416) | **1.2699 / 1.2692** | **−0.0595** (−0.0032 vs C4 s0/s1) | **1.3605 / 1.3599** |

Reading:
- **`--qk-norm`** carries the largest architectural share (−0.0159 nats for +384 parameters),
  followed by **`--value-residual`** (−0.0058 nats for +20 parameters) and **`--x0-residual`**
  (−0.0018 nats for +12 parameters).
- **`--no-bias`** hurt at 5M scale (+0.0096 nats). Keeping linear biases in **C5**
  (`--qk-norm --value-residual --x0-residual --optimizer muon --lr-schedule wsd`) improved over C4
  on both seeds (`1.2699 / 1.2692` vs `1.2720 / 1.2735`, val `1.3605 / 1.3599` vs `1.3635 / 1.3642`),
  landing **−0.149 nats (−10.5%)** below the 5.07M GPT-2 block at matched parameter count.

## 4. Scale-up (21M) and Dolly-15k SFT pipeline validation (1 seed)

TinyStories 50 MB, 12 layers, `d_model 384`, 6 query / 2 KV heads, `d_ff 1152`, context 256,
batch 32 × grad-accum 2 (16,384 tok/step), 3,000 steps (49.2M tokens), `lr 8e-4`, `dropout 0`,
`--bf16 --compile --final`, seed 0 (GPU 2):

| Model | Params | Test loss | Val loss | Train loss | Wall time |
|---|---:|---:|---:|---:|---:|
| 21M v1 (Modern+GQA, AdamW, cosine) | 21,091,200 | 1.1374 | 1.2386 | 1.0639 | 267 s |
| **21M v2** (`--no-bias`, Arch v2, Muon, WSD) | **21,048,238 (−0.20%)** | **1.1020 (−0.0354, −3.1%)** | **1.2073 (−0.0313)** | 0.9965 | 480 s |
| 21M v2 keep-bias (Arch v2 keeping biases, Muon, WSD) | 21,092,782 (+0.01%) | 1.1034 (−0.0340, −3.0%) | 1.2080 (−0.0306) | **0.9940** | 522 s |

Downstream SFT on Dolly-15k (10,673 train / 71 held-out examples fitting 256-token context, 3 epochs,
`lr 1e-4`, batch 16, seed 0):

| SFT run | Base | Recipe | Ep 1 / 2 / 3 train loss | Ep 1 / 2 / 3 held-out val loss | Saved epoch |
|---|---|---|---|---|---:|
| `sft_v1_old` | 21M v1 | fp32, constant LR | 2.8206 / 2.2939 / 2.0126 | 2.6060 / 2.5015 / 2.4942 | 3 |
| `sft_v2_old` | 21M v2 | fp32, constant LR | 2.7394 / 2.2327 / 1.9336 | 2.5764 / **2.4573** / 2.4627 | 3 (overfit) |
| `sft_v2_new` | 21M v2 | `--bf16 --lr-schedule cosine --select-best` | 2.8287 / 2.2484 / 1.9856 | 2.5912 / **2.4686** / 2.4811 | **2 (best val)** |
| `sft_best` | 21M v2 keep-bias | `--bf16 --lr-schedule cosine --select-best` | 2.8520 / 2.2554 / 1.9815 | 2.6029 / **2.5001** / 2.5108 | **2 (best val)** |

Reading:
- Unlike at 5M scale (where keeping biases beat `--no-bias` by −0.0032), at 21M scale `--no-bias`
  (`scale21m_v2`) edged out keep-bias on both pretraining (`1.1020` vs `1.1034` test, `1.2073` vs
  `1.2080` val) and downstream Dolly-15k SFT (`2.4686` vs `2.5001` held-out val loss), with 44.5k
  fewer parameters.
- The stronger 21M v2 pretrained model carries directly into Dolly-15k SFT: best held-out SFT val
  loss improves by **−0.0369 nats** (`2.4573` vs `2.4942`).
- Held-out SFT validation confirms the overfitting suspected in `chat-model.md`: across all three
  21M v2 SFT runs, epoch 3 drops train loss by ~0.27–0.30 while held-out `val_loss` rises
  (`2.4573 → 2.4627`, `2.4686 → 2.4811`, `2.5001 → 2.5108`). `--select-best` automatically restores
  the epoch-2 checkpoint.

## 5. Decoding check on the existing 50.6M chat checkpoint

On prompt 2 of `chat-model.md` Section 4 (`"Explain what photosynthesis is in two sentences."`,
greedy `--temperature 0`, `--max-tokens 80`, `runs/chat/ckpt.pt`):
- `--repetition-penalty 1.0`: repeats *"A photosynthesis is a process that converts the energy from sunlight into water."* until cut off at 80 tokens.
- `--repetition-penalty 1.2`: *"A photosynthesis is a process by which plants use sunlight and water to create oxygen and energy. They also use it for photosynthesis."* (stops cleanly at EOS).

## 6. Limits

- **Shared-server wall times**: Korea GPUs occasionally ran neighbours' jobs, so wall times in
  Section 2 reflect shared contention; Muon's eager per-tensor Newton-Schulz loop adds ~1.6–1.8×
  step wall time over fused AdamW at 5M–21M scale despite bf16 Tensor Core matmuls (`1.20 ms` per
  `384×1152` matrix).
- **Single LR across arms**: All 5M arms used `lr 1e-3` (matching `chat-model.md`); neither AdamW
  nor Muon was LR-tuned per architecture.
- **21M scale-up and SFT are 1 seed** (`seed 0`), and `c5_keepbias` / component isolations are
  exploratory 2-seed runs.
- **One pretraining corpus** (50 MB TinyStories, 1024-token BPE) for the ablations; full multi-corpus
  chat pretraining (`chatmix`) was not re-run.
