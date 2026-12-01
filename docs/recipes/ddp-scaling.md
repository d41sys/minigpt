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

## Results

Run on 2026-12-01 on the shared Korea server (4x RTX 4090, no NVLink; GPUs 2 and 3 share a PCIe
host bridge, `nvidia-smi topo -m` says `NODE`). Foreign load during the runs: GPU 2 held another
user's 4.8 GB process at 0% utilisation; GPU 3 was free (one 44% reading in a snapshot taken as our
2-GPU job started). Per-run `nvidia-smi` snapshots, summaries and histories are in
[`ddp-scaling/results.json`](../ddp-scaling/results.json) (only per-run summaries; the per-window loss
arrays are left out). torch 2.5.1+cu124, NCCL from the shared foundation environment, source at
`main` commit `149604b`. The protocol above was committed first (commit `bed704b`).

### A. Parity (5M model, 400 steps, global batch 32, fp32, final-step model)

| Seed | 1 GPU test | 2 GPU test | 2 minus 1 | 1 GPU val | 2 GPU val | 1 GPU train | 2 GPU train |
|---|---|---|---|---|---|---|---|
| 0 | 4.0088 | 4.0088 | +6.8e-07 | 3.8449 | 3.8449 | 3.6615 | 3.6615 |
| 1 | 3.9954 | 3.9954 | -4.3e-07 | 3.8607 | 3.8607 | 3.6610 | 3.6610 |
| 2 | 4.0021 | 4.0021 | +2.3e-06 | 3.8466 | 3.8466 | 3.6615 | 3.6615 |
| 3 | 3.9934 | 3.9934 | -1.1e-06 | 3.8464 | 3.8464 | 3.6584 | 3.6584 |

Loss is per token (nats). Test range 3.9934-4.0088 in both arms, val range 3.8449-3.8607 in both:
the ranges coincide, so by the rule **no measurable difference** on test and on val. The largest
per-seed test gap is 2.3e-06, far below the 0.02 tolerance, and the validation loss at steps 0, 100,
200, 300 and 399 agrees to the 4 decimals printed for every seed (the largest train-loss gap at any
logged step is 1.8e-05). **Parity holds** by the committed rule. The runs used the same initial
weights and the same global batches by construction (`ShardSampler` partitions one permutation), so
this shows that NCCL gradient averaging over two ranks reproduces accumulation on one card to float
rounding; it does not test dropout (off), bf16 or more than 400 steps.

### B. Throughput (one measurement per row, three interleaved repeats)

Training-only tokens/s (`tokens_per_second`: excludes evaluation and checkpoint writes), bf16
autocast, 150 steps, 16,384 tokens per optimiser step in both models. 1 GPU = 2 accumulated
micro-batches on GPU 3; 2 GPUs = DDP on GPUs 2 and 3. Peak CUDA memory is rank 0's.

| Model | Repeat | 1 GPU tokens/s | 2 GPU tokens/s | Efficiency (2 GPU / (2 x 1 GPU)) | Peak GiB, 1 GPU | Peak GiB, 2 GPU | Train s, 1 GPU | Train s, 2 GPU |
|---|---|---|---|---|---|---|---|---|
| 50M chat shape | 1 | 104,977 | 157,678 | 0.75 | 4.77 | 4.77 | 23.4 | 15.6 |
| 50M chat shape | 2 | 98,121 | 162,118 | 0.83 | 4.77 | 4.77 | 25.0 | 15.2 |
| 50M chat shape | 3 | 99,164 | 158,158 | 0.80 | 4.77 | 4.77 | 24.8 | 15.5 |
| 5M | 1 | 214,601 | 374,769 | 0.87 | 0.63 | 0.63 | 11.5 | 6.6 |
| 5M | 2 | 222,959 | 370,254 | 0.83 | 0.63 | 0.63 | 11.0 | 6.6 |
| 5M | 3 | 223,475 | 373,781 | 0.84 | 0.63 | 0.63 | 11.0 | 6.6 |

Two cards gave 1.50-1.65x the tokens/s of one for the 50M shape and 1.66-1.75x for the 5M shape, at
unchanged global batch and per-device memory. Efficiency 0.75-0.87. Each number is a single
measurement per repeat on a shared machine: the 1-GPU repeats of the 50M shape spread by 7% (98-105k),
so differences of that size between configurations would not be evidence. The first-step CUDA
start-up is inside the timed window (150 steps).

[INFERENCE] Below-linear scaling is the gradient all-reduce over PCIe without NVLink: the 50M
model sends about 200 MB of fp32 gradients per optimiser step, 10x more than the 5M model, and its
efficiency is lower. The 5M model's remaining gap could be launch overhead and per-step Python. None of
this was profiled; the all-reduce was not isolated.

### Limits

- **4 GPUs are not measured.** Only GPUs 2 and 3 were ours; the other two carry other users'
  jobs. Nothing here extrapolates to 4 devices, to NVLink machines or to multi-node runs.
- Parity is fp32, dropout 0, 400 steps, one corpus; throughput is bf16. fp16 with the GradScaler and
  MoE/MTP models under DDP are covered by the CPU tests only.
- Wall time of one run includes interpreter and data start-up (34-38 s for the 50M shape, 150
  steps); only `train_seconds` is the training-only window.
- GPU time used: 0.21 GPU-hours (sum of wall-clock times x devices of all 32 runs).

## Deviations

None.
