# Multi-GPU training: throughput and parity, 1 versus 2 GPUs

Issue [#60](https://github.com/d41sys/minigpt/issues/60). The mechanism (rank setup,
`ShardSampler`, rank-0 writes, accumulation at equal global batch) is already on `main` and is
described in [foundation.md](foundation.md). This page measures it on real GPUs. The protocol below
was committed before any run; deviations are listed under [Deviations](#deviations).

## What can and cannot be measured here

Only two RTX 4090 cards (GPUs 2 and 3 of the Korea server) are ours for this experiment, at most
one of our CUDA processes per card. So the comparison is **1 GPU (gradient accumulation) versus 2
GPUs (DDP)**. The issue also asks for 4 GPUs: that is **not measurable here** and nothing below
extrapolates to it. The cards are shared with other users' jobs (utilisation and foreign memory are
recorded before every run), so throughput is observational.

## Part A: parity on GPU (verdict rule)

The CPU/gloo unit test already checks exact agreement in fp32 at 1e-5. This checks that the same
holds in training behaviour on CUDA/NCCL.

| | |
|---|---|
| Model | 5M configuration: 6 layers, d_model 256, 8 heads, context 256, GPT-2 block, vocabulary 1,024, learned positions, dropout 0 |
| Data | tiny-Shakespeare, the repo's 1,024-token BPE, `pretrain` default 90/10 cut, val/test halves |
| Optimiser | AdamW, lr 1e-3, warm-up `steps // 20`, cosine to 10%, clip 1.0, fp32 (no autocast) |
| Steps, global batch | 400 steps, 32 windows per optimiser step (8,192 tokens) |
| Arm `1gpu` | `CUDA_VISIBLE_DEVICES=3`, `--batch-size 16 --global-batch-size 32` (2 accumulation micro-batches) |
| Arm `2gpu` | `torchrun --nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=2,3`, `--batch-size 16 --global-batch-size 32` (1 micro-batch per rank) |
| Seeds | 0, 1, 2, 3 per arm; the same seed gives the same initial weights and the same global batches in both arms |
| Score | final-step model (`--final`), test-half and val-half loss per token; also the validation loss at every 100th step |

Verdict, fixed now. Per metric (test half primary, val half as check):

- **Differ** only if the four per-seed ranges of the two arms do not overlap and the gap between
  them exceeds the wider of the two ranges. Otherwise: **no measurable difference**.
- **Parity holds** only if no measurable difference on both halves **and** for every seed the
  absolute final test-loss difference between the arms is at most 0.02 nats per token.
- Anything else: "parity not shown", reported with the numbers.

Per-seed numbers go in a table. GPU kernels are not bit-deterministic and DDP sums gradients in a
different order than accumulation, so exact equality is not expected after hundreds of steps; the
0.02 bound is a stated tolerance, not a derived one.

## Part B: throughput (descriptive, no verdict rule)

Training-only tokens per second from the `pretrain` summary (`tokens_per_second`, excludes
evaluation and checkpoint writes), `world_size`, peak CUDA memory on rank 0 and wall time. Two sizes,
bf16 autocast, no compile, dropout 0, tiny-Shakespeare (the data content does not affect speed).

| Size | Model | Micro-batch per device | Global batch | Steps |
|---|---|---|---|---|
| 50M chat shape | RMSNorm, SwiGLU 1,408, RoPE, 16 layers, d_model 512, 8 heads / 4 KV, context 512, vocabulary 6,400 (the chat tokenizer): 50,557,440 parameters | 16 | 32 windows = 16,384 tokens | 150 |
| 5M | the Part A model | 32 | 64 windows = 16,384 tokens | 150 |

1 GPU = accumulation (2 micro-batches, GPU 3); 2 GPUs = DDP (1 micro-batch per rank, GPUs 2 and 3).
Each configuration is run 3 times, interleaved (1 GPU, 2 GPU, 1 GPU, ...), and **every run is
reported**, so the spread between repeats is visible. The time includes the first steps' CUDA start-up;
150 steps amortise it. Scaling efficiency = tokens/s on 2 GPUs divided by twice the tokens/s on 1
GPU, computed per repeat pair and shown with the repeats; it is a measurement on a shared machine and
is not a prediction for other hardware, interconnects or 4 GPUs. PCIe/NCCL topology of the server is
recorded (`nvidia-smi topo -m`).

## Commands

```bash
# 1 GPU, accumulation
CUDA_VISIBLE_DEVICES=3 python3 -m minigpt.cli pretrain --name <n> --steps 400 --batch-size 16 \
  --global-batch-size 32 --dropout 0 --final --seed <s> --results-out <json>
# 2 GPUs, DDP (NCCL library preloaded from the shared foundation environment)
CUDA_VISIBLE_DEVICES=2,3 LD_PRELOAD=$HOME/mg/foundation-nccl/nvidia/nccl/lib/libnccl.so.2 \
  python3 -m torch.distributed.run --standalone --nproc_per_node=2 --module minigpt.cli pretrain \
  --name <n> --steps 400 --batch-size 16 --global-batch-size 32 --dropout 0 --final --seed <s> \
  --results-out <json>
```

## Deviations

None yet.
