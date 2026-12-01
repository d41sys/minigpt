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
## Deviations

None yet.
