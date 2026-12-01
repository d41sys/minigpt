# Profiling the 50M chat model: precision, `torch.compile`, tokens/s, memory and MFU

Issue [#62](https://github.com/d41sys/minigpt/issues/62). The summary block, `--dtype`
(fp32, bf16, fp16 with a `GradScaler`), `--compile` and `--profile-trace` are already on `main`
(see [foundation.md](foundation.md)); this page measures them. The protocol below was committed before
any run; deviations are listed under [Deviations](#deviations).

## Protocol (fixed before running)

| | |
|---|---|
| Hardware | one RTX 4090, GPU 3 of the shared Korea server, one process, `CUDA_VISIBLE_DEVICES=3`; other users' load recorded by `nvidia-smi` before every run |
| Model | the chat-model shape of [chat-model.md](chat-model.md): RMSNorm, SwiGLU (d_ff 1,408), RoPE, 16 layers, d_model 512, 8 query / 4 KV heads, context 512, vocabulary 6,400 (the chat tokenizer), tied embeddings, biases kept: 50,557,440 parameters, dropout 0 |
| Data | tiny-Shakespeare tokenised with the chat tokenizer. The speed of a step does not depend on the text; losses in the block are only a finiteness check, not a quality comparison between precisions |
| Step | micro-batch 16 windows of 512 tokens (8,192 tokens per optimiser step), no accumulation, AdamW, lr 1e-3, `sdpa` attention, 200 optimiser steps, evaluation only at the end |
| Arms | dtype fp32, bf16, fp16 (GradScaler) crossed with compile off / on: six configurations |
| Repeats | 3 per configuration, run interleaved (config order repeated three times), every repeat reported |
| Throughput | `tokens_per_second` of the summary block: training-only, excludes evaluation and checkpoint writes; with `--compile` the first step (compilation) is excluded and reported as `warmup_seconds`. Without compile the first step's CUDA/cuBLAS start-up stays in the window (1 of 200 steps) |
| Memory | `cuda_peak_bytes`: peak allocated CUDA memory in the process (excludes the CUDA context and the caching allocator's slack) |
| MFU | `tokens_per_second x flops_per_token / peak`, with `flops_per_token` = 6 N + 12 L d T = 353,676,288 (the repo's PaLM-style estimate; dense attention without the causal half, norms ignored). Peak, **dense** per RTX 4090 from the [NVIDIA Ada whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), Appendix A: bf16 tensor with fp32 accumulate 165.2 TFLOPS, fp16 tensor with fp32 accumulate (what autocast uses) 165.2, fp32 non-tensor 82.6 (PyTorch's default `float32_matmul_precision` is "highest", i.e. no TF32; the run script prints it). Sparse numbers (330.4) are not used. These are boost-clock peaks the card does not sustain; MFU is a comparison number, not an efficiency guarantee |
| Trace | one `torch.profiler` capture of 3 active steps (after 1 wait + 1 warm-up step) per configuration, from a separate 8-step run so that profiling does not enter the timed repeats. Device kernels are summed per kernel name from the Chrome trace (category `kernel`, `dur`); the three largest groups by summed device time are named with their share of all kernel time. Kernel names are grouped into classes by substring (`gemm`/`cutlass`/`cublas` matmul; `flash`/`fmha`/`attention` attention; `multi_tensor`/`adam` optimiser; `copy`/`cast` conversions; the rest by name) and the grouping is printed with the result |

Reporting rule (descriptive, no verdict): each configuration is one measurement repeated three times
on a shared card. Two configurations are called different only if the ranges of their three repeats
do not overlap; otherwise "no measurable difference". Ratios use the mean of the repeats. Nothing here
is a statement about other GPUs, sizes or a different step shape.

### Design decision to be settled by the trace: autocast or a custom `Linear` (nanochat)

nanochat keeps fp32 master weights and casts inside a custom `Linear` to one global compute dtype;
minigpt uses `torch.autocast`. Rule fixed now: **keep autocast**, because it needs no change of
the model code, serves bf16 and fp16 with one mechanism and keeps layer-norm and softmax in fp32
automatically; **unless** the bf16 trace shows weight-cast copies (`copy`/`cast`/`to` kernels)
above 5% of device time, in which case the decision is recorded as open and the custom-`Linear`
alternative is named as follow-up (no model-code change in this PR). The size of the cast share is
measured, the comparison with a custom `Linear` is not.

## Commands

```bash
# throughput repeat (one process, GPU 3)
CUDA_VISIBLE_DEVICES=3 python3 -m minigpt.cli --tokenizer chat/tokenizer.json pretrain \
  --name prof --steps 200 --batch-size 16 --context-length 512 --d-model 512 --num-layers 16 \
  --num-heads 8 --num-kv-heads 4 --norm rmsnorm --mlp-type swiglu --d-ff 1408 \
  --pos-encoding rope --dropout 0 --eval-interval 200 --dtype <fp32|bf16|fp16> [--compile] \
  --peak-tflops <82.6|165.2> --results-out <json>
# trace: the same with --steps 8 --eval-interval 8 --profile-trace <json>
```

## Results

Run on 2026-12-01 (Korea clock 2026-12-02 00:18-00:38) on the shared Korea server (RTX 4090, GPU 3),
torch 2.5.1+cu124, triton 3.1.0, source at `main` commit `149604b`, protocol commit `152afaa`.
`float32_matmul_precision` was `highest` (no TF32 matmuls). Per-run summaries, trace analyses and
the micro-batch-32 check are in [`profiling/results.json`](../profiling/results.json); the Chrome
traces (6-23 MB each) are not kept. Load on the server during the runs: other users kept GPUs 0 and 1
at 100%, a job of ours (the [leaderboard baselines](leaderboard-baselines.md)) ran on GPU 2 at 40-50%,
and the machine's load average was about 8, so CPU contention is possible; GPU 3 itself showed no
foreign process.

### Throughput, memory, MFU (micro-batch 16 x 512 tokens, 200 steps, three interleaved repeats)

| dtype | compile | tokens/s, repeat 1 / 2 / 3 | range | MFU, repeat 1 / 2 / 3 | peak GiB | training s, repeat 1 / 2 / 3 | compile step s, repeat 1 / 2 / 3 |
|---|---|---|---|---|---|---|---|
| fp32 | off | 73,498 / 73,294 / 73,211 | 73,211-73,498 | 31.5% / 31.4% / 31.3% | 6.68 | 22.3 / 22.4 / 22.4 | n/a |
| fp32 | on | 89,518 / 89,368 / 89,214 | 89,214-89,518 | 38.3% / 38.3% / 38.2% | 5.30 | 18.2 / 18.2 / 18.3 | 36.1 / 15.1 / 15.4 |
| bf16 | off | 96,891 / 107,642 / 110,415 | 96,891-110,415 | 20.7% / 23.0% / 23.6% | 4.58 | 16.9 / 15.2 / 14.8 | n/a |
| bf16 | on | 196,085 / 198,397 / 202,263 | 196,085-202,263 | 42.0% / 42.5% / 43.3% | 3.43 | 8.3 / 8.2 / 8.1 | 38.9 / 17.1 / 17.0 |
| fp16 (GradScaler) | off | 99,077 / 97,967 / 110,011 | 97,967-110,011 | 21.2% / 21.0% / 23.6% | 4.58 | 16.5 / 16.7 / 14.9 | n/a |
| fp16 (GradScaler) | on | 218,852 / 200,715 / 198,379 | 198,379-218,852 | 46.9% / 43.0% / 42.5% | 3.43 | 7.4 / 8.1 / 8.2 | 39.0 / 17.8 / 16.9 |

MFU uses the dense peak of the dtype (fp32 82.6, bf16 and fp16 165.2 TFLOPS) and 353,676,288
FLOPs per token; fp32 MFU is against the non-tensor fp32 peak, so it is not comparable with the
tensor-core rows. Peak memory is `cuda_peak_bytes` of the process; it was identical across repeats.
The compile step is the first optimiser step (kernel generation); the first repeat pays 36-39 s,
later repeats 15-18 s, so the first includes cold compiler caches. All 18 runs ended with finite
losses (the summaries hold the first and last logged training loss; the last value is one batch's
loss and moves between repeats, 4.14-4.42, so it says nothing about quality).

By the committed reporting rule (non-overlapping repeat ranges):

- **Different:** bf16 beats fp32 without compile (mean 104,982 vs 73,334 tokens/s, 1.43x);
  compile speeds up every dtype (fp32 1.22x, bf16 1.89x, fp16 2.01x, means); bf16 with compile is
  2.71x fp32 without. Compile also lowers peak memory (fp32 6.68 to 5.30 GiB, bf16 and fp16 4.58 to
  3.43 GiB), and bf16 uses 31% less peak memory than fp32 without compile.
- **No measurable difference:** bf16 versus fp16 (the repeat ranges overlap with and without
  compile: 96,891-110,415 vs 97,967-110,011, and 196,085-202,263 vs 198,379-218,852). Neither
  can be called faster on this card. fp16 needed the GradScaler and never produced a non-finite
  summary; this does not test fp16 stability over a full run.
- The eager bf16 and fp16 repeats spread by 14% (96.9k to 110.4k), fp32 by 0.4%. [INFERENCE] The
  step is CPU-launch-bound without compile (see the traces), so it follows CPU load on the shared
  machine; this was not tested separately.

### The three largest costs, from one trace per configuration

Three active steps each (`torch.profiler`, 8-step run); share of summed CUDA kernel time, classes
from the substring grouping in the script below.

| Configuration | Largest | Second | Third | Kernel time per step | Step time in the timed runs | Kernel-busy share |
|---|---|---|---|---|---|---|
| fp32, eager | matmul 47.7% | copy/cast 15.9% | attention 15.4% | 110.9 ms | 111.7 ms | about 99% |
| fp32, compile | matmul 56.9% | attention 19.3% | fused Triton 15.4% | 96.6 ms | 91.7 ms | about 100% |
| bf16, eager | matmul 31.9% | copy/cast 29.9% | elementwise 15.6% | 51.4 ms | 78.0 ms | about 66% |
| bf16, compile | matmul 48.1% | fused Triton 26.3% | optimiser 14.9% | 35.0 ms | 41.2 ms | about 85% |
| fp16, eager | matmul 32.0% | copy/cast 29.3% | elementwise 15.8% | 53.7 ms | 80.0 ms | about 67% |
| fp16, compile | matmul 47.6% | fused Triton 26.0% | optimiser 15.7% | 35.9 ms | 39.8 ms | about 90% |

Step time is 8,192 tokens divided by the mean timed tokens/s of the same configuration; the
trace came from a different, profiled run, so the busy share is approximate (above 100% for
fp32 compile means profiler kernel times and unprofiled step times differ by a few percent). In
the bf16 trace the two largest single kernels are matmuls, `ampere_bf16_s1688gemm` (9.7% of kernel
time) and `cutlass_80_tensorop_bf16_s16816gemm` (8.3%); in fp32 eager the largest single kernel is
`ampere_sgemm_128x128_tn` (12.3%) followed by the mem-efficient attention backward
`fmha_cutlassB_f32` (11.3%); with compile in bf16 the fused Triton kernels sum to 26.3% and the
optimiser (`multi_tensor_apply`, AdamW) to 14.9%.

What the traces say, with the evidence:

- In fp32 the step is GPU-bound (kernels fill about 99% of the step) and half of it is matmul.
- In bf16 without compile the GPU is idle about a third of each step (51 ms of kernels in a 78 ms
  step) and 30% of kernel time is copies and casts plus 16% unfused elementwise kernels: the
  step is made of many small kernels. Compile fuses those into Triton kernels, cuts kernel time per
  step from 51 to 35 ms and the wall step from 78 to 41 ms, which is where the 1.89x comes from.
- After compile the matmuls are about half of the work and the AdamW update is the third cost
  (about 5 ms of a 41 ms step).
- Post hoc (not in the protocol, same method, three repeats each): at micro-batch 32 in bf16 the
  uncompiled run reaches 139,707 / 139,971 / 139,441 tokens/s (MFU 29.9-30.0%, peak 8.46 GiB) and
  the compiled run 247,665 / 247,781 / 247,642 (MFU 53.0-53.1%, peak 6.15 GiB), against 96.9-110.4k
  and 196.1-202.3k at micro-batch 16. A bigger micro-batch fills the GPU better, consistent with
  the launch-bound reading of the micro-batch-16 traces. The chat-model recipe's 179,189
  tokens/s (micro-batch 32, bf16, no compile, GPU 2) is higher than this 140k; the difference was
  not investigated (different GPU, neighbours, software environment).

### Autocast or a custom `Linear`

The rule committed before the runs: keep autocast unless weight-cast copies are above 5% of
device time in the bf16 trace. Read literally on the trace class "copy/cast" the threshold is
**exceeded** (29.9% bf16, 29.3% fp16), so by the rule the decision is **open** and a custom-`Linear`
alternative is the named follow-up; nothing in the model code changed. The class holds every copy
kernel, not only the fp32-to-bf16 weight casts that nanochat's design removes. A measurement outside
the committed protocol separates them: casting all 50,557,440 parameters to bf16 on the same card
takes 1.69-1.73 ms (five timings, 50 casts each, includes Python launch of about 200 tensor casts),
2.2% of the 78 ms uncompiled bf16 step, and autocast casts each weight once per step. So weight
casts alone are below the threshold and most of the 30% class is other copies: [INFERENCE:
activation conversions around the fp32 normalisation, softmax and loss, key/value expansion for
grouped-query attention and layout changes; the trace does not say which]. A custom `Linear` would
not remove those. Not tested: a custom `Linear` itself, so whether it would be faster here is
unknown. Compile removes the class (0.9% in bf16 with compile), which is a cheaper route to the
same effect than rewriting the model's linear layers [INFERENCE: not compared with a custom Linear].

Trace summary script (the `CLASSES` substrings are the grouping used above; the results file holds
the same sums as JSON together with the top 8 kernel names cut at 110 characters):

```python
import json
import sys
from collections import defaultdict

CLASSES = (
    ("optimizer", ("multi_tensor", "adam")),
    ("attention", ("flash", "fmha", "attention", "sdpa", "mem_eff")),
    (
        "matmul",
        ("gemm", "cutlass", "cublas", "xmma", "nvjet", "sm80_", "sm89_", "ampere_"),
    ),
    ("copy/cast", ("direct_copy", "copy", "cast")),
    ("triton fused (compiled)", ("triton_",)),
    ("norm/softmax/loss/reduce", ("norm", "softmax", "cross_entropy", "nll", "reduce")),
    ("elementwise", ("elementwise", "vectorized")),
)


def classify(name):
    low = name.lower()
    for label, keys in CLASSES:
        if any(k in low for k in keys):
            return label
    return "other"


path = sys.argv[1]
events = json.load(open(path))["traceEvents"]
kernels = [e for e in events if e.get("cat") == "kernel" and "dur" in e]
total = sum(e["dur"] for e in kernels)
by_name, by_class = defaultdict(float), defaultdict(float)
for e in kernels:
    by_name[e["name"]] += e["dur"]
    by_class[classify(e["name"])] += e["dur"]
print(total / 1e6, dict(by_class), sorted(by_name.items(), key=lambda kv: -kv[1])[:8])
```

### Limits

- One card, one model shape, one micro-batch (16) in the protocol; the extra micro-batch-32 rows
  are post hoc. Throughput depends strongly on micro-batch here, so the table is not a statement
  about the original 15,000-step run.
- Shared machine: repeats were run back to back, interleaved by configuration, and every one is
  reported, but foreign load and our own load on other cards and the CPU were not controlled.
- The first non-compiled step's CUDA start-up is inside the timed window (1 of 200 steps),
  which slightly lowers the eager numbers [INFERENCE: size not measured].
- MFU depends on the FLOPs-per-token estimate and on boost-clock peaks. Compile and dtype change
  the work actually executed (fused attention, casts), so MFU is a relative number.
- Loss values were not compared between precisions; no claim that bf16, fp16 and fp32 train to the
  same loss.
- GPU time: about 0.3 GPU-hours of wall time on GPU 3 (14 minutes for the 18 timed runs and 6 trace
  runs, 4 minutes for the 6 post-hoc runs, plus the cast micro-benchmark).

## Deviations

None to the committed protocol. Two items were added after seeing results and are labelled as
such: the micro-batch-32 check and the weight-cast micro-benchmark. The rule's literal trigger
("copy/cast above 5%") fired and the decision is reported as open accordingly; the micro-benchmark
qualifies it and does not overrule it.
