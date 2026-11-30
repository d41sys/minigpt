# Foundation: multi-GPU, resume, profiling, evaluation statistics, data hygiene, the importance ratio

This page covers six topics that Track 1 depends on: DistributedDataParallel (DDP) training, resume and
determinism, throughput, evaluation statistics, data hygiene, and the importance ratio in policy-gradient RL.
Reading time: about 45 minutes. You can skip this if you have already written a 2-process DDP parity test, a
bit-exact resume test, a profiler report with MFU, a paired bootstrap and a contamination check.

Marks: **Source** is a linked claim ("abstract only" or "in part" when that is all that was read).
**Textbook** is standard knowledge, unlinked. **Plan** is what minigpt will test, never a result. Lab numbers
are theirs at their scale.

## 1. Multi-GPU training with DistributedDataParallel

**What it is.** DDP runs one Python process per GPU, each holding a full copy of the model and reading a
different slice of every batch. After the backward pass the processes average their gradients, so every copy
takes the same optimizer step. It speeds training up by splitting the batch; it does not fit a larger model.

**Why it matters.** Anthropic's [RL Engineering](https://job-boards.greenhouse.io/anthropic/jobs/4952051008)
posting asks for "large-scale distributed training systems"; Mistral's
[ML](https://jobs.ashbyhq.com/mistral.ai/0e578cff-741d-4870-9c2c-aac85f9de266) posting for "DeepSpeed / FSDP /
SLURM / K8s" (read 2026-11-30); 15 of 30 sampled postings name distributed training (a keyword judgment).
minigpt has no multi-GPU path; [minimind](https://github.com/jingyaogong/minimind) and
[nanoGPT](https://github.com/karpathy/nanoGPT) do.

**How it works.** A *rank* is a process's index; the *world size* $W$ is the number of processes; `torchrun`
starts them and sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE` (textbook). Per the
[DDP paper](https://arxiv.org/abs/2006.15704) and [notes](https://pytorch.org/docs/stable/notes/ddp.html),
hooks all-reduce gradients in buckets as they become ready, overlapping communication with backward.

```
init_process_group("nccl"); model = DDP(GPTModel(cfg).cuda(rank), device_ids=[rank])  # rank 0 weights sent
sampler = DistributedSampler(ds, num_replicas=W, rank=rank, shuffle=True, seed=seed)
for epoch in range(E):
    sampler.set_epoch(epoch)                    # without this every epoch has the same order
    for x, y in DataLoader(ds, batch_size=B_local, sampler=sampler):
        model(x, y).backward()                  # local mean loss; gradient buckets averaged across ranks
        clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); optimizer.zero_grad()
```

With equal rows per rank, averaging gives exactly the gradient of the global-batch mean. With $A$
accumulation steps and context length $T$:

$$g=\frac{1}{W}\sum_{r=1}^{W}g_r,\qquad B_{\mathrm{global}}=W\cdot A\cdot B_{\mathrm{local}},\qquad
\text{tokens per step}=B_{\mathrm{global}}\cdot T$$

minigpt already computes `batch_size * grad_accum * context_length` for its tokens/s line (`cli.py`). Three details matter:

- **Sampler.** `DistributedSampler` shuffles with `seed + epoch` and gives rank $r$ every $W$-th index. The
  [docs](https://docs.pytorch.org/docs/2.15/data.html) warn that without `set_epoch` "the same ordering will
  be always used", and that `drop_last=False` repeats a few indices.
- **Seeds.** Initial weights must match across ranks (DDP broadcasts rank 0's). Dropout and sampling should
  differ per rank; minimind seeds `seed + rank` (repo survey of `train_pretrain.py`).
- **Batch and rate.** Doubling $W$ at fixed $B_{\mathrm{local}}$ doubles the batch. The
  [linear scaling rule](https://arxiv.org/abs/1706.02677) is for SGD (textbook); a parity test fixes both.

A **2-process parity test** asserts one thing: 2 processes with $B_{\mathrm{local}}=B/2$ give the same loss at
every step as 1 process with batch $B$, within a tolerance fixed in advance. It needs identical initial
weights, the same rows in each global batch (order inside a batch does not change the mean), dropout 0 (masks
differ between layouts) and a loss all-reduced before logging. Sums run in a different order, so exact
equality is not expected. Textbook: the `gloo` backend runs on CPU, so the test needs no second GPU.

| | DDP | FSDP / [ZeRO](https://arxiv.org/abs/1910.02054) | Tensor parallel ([Megatron](https://arxiv.org/abs/1909.08053)) | Pipeline parallel |
|---|---|---|---|---|
| What is split | the batch | batch, then optimizer state, gradients, weights | each layer's matrices | groups of consecutive layers |
| Memory per GPU | full model and optimizer | falls as more state is sharded | falls with the split degree | falls with the stage count |
| Communication | one gradient all-reduce | gather weights, scatter gradients | all-reduce inside every layer | activations between stages; "bubble" |
| Needed when | the model fits on one GPU | model plus optimizer state does not | one layer is too large; fast links | very deep models, many nodes |

The ZeRO paper (read as text) states 4x less model-state memory when optimizer state is sharded, 8x with
gradients, and linear in the data-parallel degree with parameters. The rest of the table is textbook.

**What goes wrong.**
- *Accumulation.* Without `model.no_sync()` on all but the last micro-batch, DDP all-reduces every
  micro-batch. minigpt divides each micro-loss by `grad_accum_steps` (`train.py`), right for equal-sized rows;
  padded SFT batches need normalising by the token count across ranks.
- *Unused parameters.* An MoE expert with no tokens has no gradient; DDP then needs `find_unused_parameters=True`.
- *Divergent replicas.* The MoE `route_bias` buffer is updated from per-process expert load (`model.py`); under DDP it must be averaged.

**What we will measure in minigpt.** Plan: a parity test at 2 processes (CPU `gloo` in the test suite, 2 GPUs
when available): loss for the first 200 steps, 1 process against 2 at equal global batch, maximum absolute
difference checked against a pre-set tolerance. Scaling over real interconnects is not measured.

**Read next.** [DDP notes](https://pytorch.org/docs/stable/notes/ddp.html) (20 min); [DDP paper](https://arxiv.org/abs/2006.15704), bucketing.

## 2. Resume and determinism

**What it is.** A run is *resumable* if killing it and restarting from a checkpoint continues the same
training. It is *deterministic* if the same inputs always give the same outputs. Resumability is an
engineering property you can fully have. Bit-exact determinism on a GPU holds only under conditions below.

**Why it matters.** Postings ask for "reliable, reproducible model post-training" (Anthropic,
[Production Post-Training](https://job-boards.greenhouse.io/anthropic/jobs/5112018008)) and "checkpointing,
observability, and reproducibility" (Mistral, [Forge](https://jobs.ashbyhq.com/mistral.ai/1808c0af-7352-4d0b-9e35-d3d6704e4759)).
minimind writes a temporary file then `os.replace` and rescales the step when the GPU count changes (its code,
via the repo survey); [tinybrain](https://github.com/logitcai/tinybrain) ties data order to the seed (README).

**How it works.** The foundation implementation now distinguishes a best-validation checkpoint
from the latest resumable state:

| Needed to resume | minigpt implementation |
|---|---|
| Model weights, optimizer state, next step | `last.pt`; `ckpt.pt` remains the best-validation model |
| Scheduler, GradScaler | LR is recomputed from the saved step and unchanged total horizon; fp16 scaler state is saved |
| RNG states: Python, NumPy, torch CPU, torch CUDA | saved per rank; CPU/CUDA resume only, not MPS |
| Data position | a seeded, seekable shard sampler stores epoch and consumed position; mixed replay loaders reject resume |
| Provenance | run manifest plus data fingerprints; incompatible data, settings or world size are rejected |

The CPU two-process tests cover loss-curve parity and interrupted/resumed training, including
dropout. These are engineering checks, not evidence that any architecture learns better.
The [foundation recipe](../recipes/foundation.md) gives the CLI and its constraints.
Checkpoint writes use a temporary file and atomic replacement, so an interruption does not
replace an existing checkpoint with a partially written file.

```
def batch_rows(seed, k, B, N):                    # k = global batch index, N rows, B per batch
    epoch, j = divmod(k * B, N)                   # (assumes B divides N)
    perm = RNG(seed, epoch).permutation(N)        # identical on every process, no state carried
    return perm[j : j + B]                        # rank r of W takes the r-th slice of this
```

If data order is a pure function of `(seed, k)`, resuming needs only `k`; tinybrain's README says so (in
Chinese). When the GPU count changes, minimind rescales the step as `step * saved_ws // current_ws`, that is
$s_{\mathrm{new}}=s_{\mathrm{old}}W_{\mathrm{old}}/W_{\mathrm{new}}$. This keeps the *data position* if the
per-GPU batch is unchanged, not the trajectory, because the global batch changed.

A **run manifest** is a JSON file written at the start of a run: git commit and dirty flag, command, config,
seed, SHA-256 of the data files, GPU model, driver, CUDA and package versions, world size.

**Bit-exact resume.** The [PyTorch reproducibility notes](https://pytorch.org/docs/stable/notes/randomness.html)
say reproducibility is "not guaranteed across PyTorch releases, individual commits, or different platforms",
or between CPU and GPU, and list the flash, memory-efficient and cuDNN attention backward kernels as
non-deterministic by default. So it can be exact on the same machine, GPU model, driver, PyTorch and
`world_size`, with `torch.use_deterministic_algorithms(True)` and all RNG and data state restored. It cannot be
promised across a different GPU count or model (reduction order changes) or a new PyTorch release. minigpt's
own evidence points both ways: README reports same-seed DPO reruns differing in weights by about 1e-5 with
identical greedy responses, and a token-F1 verdict that flipped between MPS and CUDA;
[`rl-losses.md`](../recipes/rl-losses.md) records a GRPO rerun that "reproduced its log line for line".

**What goes wrong.**
- Resuming from the *best* checkpoint instead of the latest silently rewinds training.
- Restoring weights but not optimizer moments or CUDA RNG gives a loss spike or different dropout masks.

**What we will measure in minigpt.** Plan: a rolling latest checkpoint, written atomically with all states
above, plus a manifest. Test: train $N+M$ steps uninterrupted; train $N$, stop, resume, train $M$; compare
losses at every step and the final weights, exactly under deterministic mode and within a stated tolerance
otherwise. Add a same-seed rerun to measure run-to-run noise on this GPU.

**Read next.** [PyTorch reproducibility notes](https://pytorch.org/docs/stable/notes/randomness.html) (10 min); tinybrain README, pretraining (Chinese).

## 3. Profiling and throughput

**What it is.** Throughput is tokens per second through a training step. *Model FLOPs utilisation* (MFU) is
the share of the GPU's peak arithmetic rate that goes into the model's required work. Profiling finds where
the rest of the time goes.

**Why it matters.** OpenAI's [Training Performance Engineer](https://jobs.ashbyhq.com/openai/6eb386ac-9056-4795-aa79-a27e105faf5c)
posting asks to "monitor and visualize MFU, throughput, and uptime" (read 2026-11-30); nanoGPT logs an MFU estimate.

**How it works.** MFU follows the [PaLM paper](https://arxiv.org/abs/2204.02311) (appendix B, read as text):
observed tokens per second over the peak tokens per second. A dense decoder with $N$ matmul parameters needs
$6N$ FLOPs per token (2 forward, 4 backward, from [Kaplan et al.](https://arxiv.org/abs/2001.08361)), plus
$12LdT$ for attention ($L$ layers, width $d$, context $T$).

$$F_{\mathrm{tok}}=6N+12LdT,\qquad
\mathrm{MFU}=\frac{\text{tokens per second}\times F_{\mathrm{tok}}}{P_{\mathrm{peak}}}$$

Worked example (made-up sizes, not a minigpt model, not a measurement): $L=8$, $d=512$, $T=1024$, vocabulary
16,384, tied embeddings. Matmul parameters: $12Ld^2=25{,}165{,}824$ in the blocks plus $16384\times512=
8{,}388{,}608$ in the output projection, so $N=33{,}554{,}432$, $6N=201{,}326{,}592$ and $12LdT=50{,}331{,}648$,
giving $F_{\mathrm{tok}}=251{,}658{,}240\approx2.5\times10^{8}$. The
[Ada whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)
(appendix A, read as text) gives the RTX 4090 dense BF16 tensor peak with FP32 accumulate as 165.2 TFLOPS
(330.4 with sparsity) and bandwidth as 1,008 GB/s. So the peak is
$165.2\times10^{12}/2.517\times10^{8}\approx656{,}000$ tokens/s, and an invented 180,000 tokens/s would be
an MFU of $180{,}000\times2.517\times10^{8}/165.2\times10^{12}\approx0.27$, or 27%.

Tools, in the order to use them:
- **Timing.** CUDA is asynchronous: `torch.cuda.synchronize()` before reading the clock, discard the first
  10 to 20 steps, report the median. minigpt's printed tokens/s divides by the whole `train()` wall time,
  which includes validation passes and checkpoint writes, so it under-reports the steady state (`cli.py`).
- **`torch.profiler`.** Wrap a few steps in `profile(activities=[CPU, CUDA], schedule=schedule(wait=1,
  warmup=2, active=3), profile_memory=True)`, call `prof.step()` per step, print
  `prof.key_averages().table(sort_by="cuda_time_total")` or `export_chrome_trace` and open it in Perfetto.
- **Precision.** Textbook: fp16 has 5 exponent bits; bf16 has 8 (the range of fp32) but fewer mantissa bits.
  The [AMP docs](https://pytorch.org/docs/stable/amp.html) say small fp16 gradients "underflow" to zero, so the
  loss is scaled up with a `GradScaler`. bf16 does not underflow that way, so minigpt's bf16 autocast uses no
  scaler (`train.py` comment).
- **`torch.compile`.** It fuses chains of small element-wise operations (norms, activations) into fewer
  kernels, saving memory traffic. The first steps pay a compile cost; variable sequence lengths can trigger
  recompiles ([tutorial](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)).
- **Loader and memory.** The profile shows whether `create_dataloader`'s default `num_workers=0` starves the GPU.
  `torch.cuda.max_memory_allocated()` gives the peak; AdamW in fp32 needs about 16 bytes per parameter (0.54 GB
  for the example), so activations dominate. `use_sdpa` is `False` by default in `GPTConfig`, so attention builds a $T\times T$ matrix.

How to decide what to fix first (textbook; each row is a hypothesis the profile must confirm):

| What the profile shows | Likely cause | Try first |
|---|---|---|
| GPU idle between steps; CPU busy | input pipeline, `.item()` sync | workers, `pin_memory`, drop per-step syncs |
| Thousands of tiny kernels | launch-bound small model | `torch.compile`, larger batch |
| Matmul dominates but MFU is low | fp32 math | bf16 autocast |
| Memory grows with $T^2$, or peak near 24 GB | unfused attention, activations | `use_sdpa`, smaller micro-batch plus accumulation |

**What goes wrong.**
- Timing without synchronising, or including warm-up, gives numbers that do not repeat; a wrong $N$ shifts MFU.
- Small models reach low MFU because small matmuls cannot fill a 4090 (an expectation; the plan measures it).

**What we will measure in minigpt.** Plan: one report on a small model with tokens/s, MFU, peak GB and a
profiler trace under fp32, bf16, `use_sdpa` and `torch.compile`, one change at a time.

**Read next.** [Profiler recipe](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) (15 min); [PaLM appendix B](https://arxiv.org/abs/2204.02311) (5 min).

## 4. Evaluation statistics

**What it is.** An accuracy on $n$ items estimates the model's accuracy on all items like them. A *standard
error* (SE) says how far the estimate would move with a different draw of items. A *paired* comparison scores
two models on the same items and analyses the per-item difference.

**Why it matters.** Postings ask for "statistics and experimental design" (Anthropic,
[Post-Training Evaluations](https://job-boards.greenhouse.io/anthropic/jobs/5198255008)). Anthropic's
[statistical approach to evals](https://www.anthropic.com/research/statistical-approach-to-model-evals)
(blog read in full; the [paper](https://arxiv.org/abs/2411.00640) abstract only) recommends standard errors,
clustering when questions share a source, paired differences and power analysis. It says clustered SEs on
popular evals can be over three times the naive ones, and frontier models' question scores correlate 0.3 to 0.7.

**How it works.** With $p$ the accuracy on $n$ independent items and $d_i=s_i^{A}-s_i^{B}$ the per-item gap:

$$\mathrm{SE}=\sqrt{p(1-p)/n},\qquad \mathrm{SE}(\bar d)=\mathrm{sd}(d)/\sqrt n,\qquad
\mathrm{Var}(\bar d)=\tfrac1n(\sigma_A^2+\sigma_B^2-2\rho\thinspace \sigma_A\sigma_B)$$

$\rho$ is the correlation of the two models' item scores. Models tend to fail on the same hard items, so
$\rho>0$ and the paired SE is smaller than the unpaired one. Invented example: 200 items, $A$ right on 130 and
$B$ on 110; 30 items only $A$ gets, 10 only $B$. The paired SE of the 0.10 gap is
$\sqrt{30+10-20^2/200}/200=0.031$ ($z=3.2$); unpaired it is 0.049 ($z=2.1$). `evaluate.py` has
`wilson_interval`, `paired_bootstrap_test` and `holm_adjust`; `benchmark` reports $\sqrt{p(1-p)/n}$; the DPO
rule was fixed in advance in [`protocol-dpo-paired-bootstrap.md`](../protocol-dpo-paired-bootstrap.md).

**Clustered SE.** Items sharing a source (several questions per passage, several completions per prompt) are
not independent. With $e_i=s_i-\bar s$ and $N$ items in clusters $c$ (up to a small-sample correction); a
paired bootstrap must likewise resample whole clusters, not rows:

$$\mathrm{SE}_{\mathrm{cl}}=\frac1N\sqrt{\sum_{c}\Big(\sum_{i\in c}e_i\Big)^{2}}$$

**Minimum detectable effect (MDE).** The smallest true gap found with probability 80% at a 5% two-sided error:
$\mathrm{MDE}\approx(1.96+0.84)\thinspace \mathrm{SE}(\bar d)$. The table uses accuracy 0.5 (worst case for variance)
and, for the paired columns, $\rho=0.5$, inside Anthropic's 0.3 to 0.7. minigpt's own $\rho$ is unknown.

| $n$ items | SE of one accuracy | 95% half-width | SE of gap, unpaired | MDE, unpaired | SE of gap, paired | MDE, paired |
|---|---|---|---|---|---|---|
| 200 | 0.035 | 0.069 | 0.050 | 0.140 | 0.035 | 0.099 |
| 1,000 | 0.016 | 0.031 | 0.022 | 0.063 | 0.016 | 0.044 |
| 5,000 | 0.007 | 0.014 | 0.010 | 0.028 | 0.007 | 0.020 |

**The repo's verdict rule.** [`deepseek-v4.md`](../recipes/deepseek-v4.md) and
[`constitutional-classifiers.md`](../recipes/constitutional-classifiers.md) call a difference measurable when
the 4-seed ranges do not overlap and the gap of means exceeds 0.05 for accuracy, "about one standard error of
a difference at 200 tasks" (the 0.050 above). Textbook facts that help read it. More items shrink item noise
and more seeds shrink initialisation and data-order noise; neither replaces the other. With exchangeable seeds
and no true gap, all 4 of one arm beat all 4 of the other with probability $1/\binom84=1/70$, about 2.9%
two-sided before the 0.05 condition applies. With 3 seeds against 3 the smallest two-sided value is
$2/\binom63=0.10$, so that design cannot reach 5%. Paired item statistics add an interval for the item noise
on one model pair, the MDE (how large a gap the eval could ever show), and per-seed paired differences that
can be tested directly; the range rule stays useful for the seed noise that item statistics ignore.

**pass@k and pass^k.** *pass@k* is the chance at least one of $k$ attempts works; *pass^k* is the chance all
$k$ work (75% per-trial success gives $0.75^3\approx0.42$ for pass^3, per Anthropic's
[agent-evals post](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)). From $n$ samples with
$c$ correct, per task, then averaged (textbook; [pass@k](https://arxiv.org/abs/2107.03374), [pass^k](https://arxiv.org/abs/2406.12045)):

$$\text{pass@}k=1-\binom{n-c}{k}\Big/\binom{n}{k},\qquad \text{pass}^{k}=\binom{c}{k}\Big/\binom{n}{k}$$

**Bits per byte.** Per-token loss and perplexity depend on the tokenizer, because a token covers a different
number of bytes. Bits per byte divides total loss in nats by $\ln 2$ times the UTF-8 byte count:
$\mathrm{bpb}=\sum_t-\ln p(x_t)/(\ln2\cdot N_{\mathrm{bytes}})$. Invented example, 1,000 bytes: tokenizer A
uses 250 tokens at 3.0 nats (750 nats, 1.082 bpb); B uses 400 tokens at 2.0 (800 nats, 1.154 bpb), so B has the
lower per-token loss and the worse model. nanochat reports `val_bpb` ([repo](https://github.com/karpathy/nanochat)).

**What goes wrong.**
- Treating $n=50$ per cell as precise: the SE is 0.07 at accuracy 0.5.
- Many arms without a correction (the DPO protocol uses Holm), or reading "no measurable difference" as "no
  difference": it means the design could not see one.

**What we will measure in minigpt.** Plan: paired differences, cluster-aware SE and the MDE beside every Track 2
accuracy table, and a re-read of two existing "no measurable difference" rows with their MDE.

**Read next.** [Anthropic's blog post](https://www.anthropic.com/research/statistical-approach-to-model-evals) (15 min); the [paper](https://arxiv.org/abs/2411.00640) (30 min).

## 5. Data hygiene

**What it is.** Cleaning a training corpus before use: removing repeated text (*deduplication*), low-quality
text (*quality filtering*) and text that also appears in an evaluation set (*decontamination*).

**Why it matters.** Meta lists "scalable data curation systems and pipelines"
([Pre-training Data](https://www.metacareers.com/profile/job_details/1419173033108804)). Lee et al.
([abstract and method read](https://arxiv.org/abs/2107.06499)) report a 61-word sentence repeated over 60,000
times in C4, models emitting memorised text ten times less often after deduplication, and train-test overlap
affecting over 4% of validation sets. [Gemma 3](https://arxiv.org/abs/2503.19786) (§2.2) and
[Gemini 2.5](https://arxiv.org/abs/2507.06261) (§2.2, §3; read in part) describe decontamination.

**How it works.**

| Step | Method | Removes | Misses |
|---|---|---|---|
| Exact duplicates | hash of normalised text | byte-identical copies | one changed character; templates with changing fields |
| Near duplicates | MinHash with LSH over word n-grams | documents with high Jaccard overlap | paraphrase, translation, small shared passages |
| Quality filters | length, language ID, symbol ratio, repeated lines or n-grams, small classifier | boilerplate, junk | rare but valid text; classifier bias |
| Contamination | n-gram overlap of training text with test items | verbatim test leaks | paraphrased or translated items |

*MinHash.* Represent each document as a set of word n-grams. The Jaccard similarity of sets $A$, $B$ is
$J=|A\cap B|/|A\cup B|$. For a random hash function, two sets share the same smallest hash with probability
$J$. Keep $b\cdot r$ hashes in $b$ bands of $r$; two documents become a candidate pair if any band matches
entirely (*locality-sensitive hashing*, LSH):

$$P(\text{candidate})=1-(1-J^{r})^{b}$$

[FineWeb](https://arxiv.org/abs/2406.17557) uses 5-grams and 112 hashes as 14 bands of 8, "targeting
documents that are at least 75% similar". Textbook arithmetic for $b=14$, $r=8$: $P=0.05$ at $J=0.5$, 0.56
at 0.7, 0.92 at 0.8, 0.9996 at 0.9. FineWeb found MinHash across all 96 crawls no better than per crawl.

*Other sources.* tinybrain takes a document's 3 longest sentences and calls it a duplicate if 2 were seen;
its README says about a quarter was removed ([repo](https://github.com/logitcai/tinybrain)). GPT-3's paper
([Brown et al.](https://arxiv.org/abs/2005.14165), §4) flags test examples with a 13-gram overlap and compares
scores on the clean subset with the full set. minigpt's [`contamination.py`](../judge-eval/contamination.py)
found 4 of 100 held-out rows sharing a word 8-gram with training rows (README; leak or stock phrase was not inspected).

**What goes wrong.**
- Over-deduplicating removes useful repetition, or the better copy (FineWeb's global-dedup result).
- A quality classifier trained on "good" text removes whatever is unlike it, including valid minority text.
- A short n-gram threshold flags common phrases; a long one misses reworded leaks.

**What we will measure in minigpt.** Plan: exact dedup, MinHash with the banding above, a simple quality
filter, and n-gram overlap against ARC-Easy, PIQA, OpenBookQA and HellaSwag. Report the share removed per
step, overlap counts per benchmark, and benchmark accuracy with SE for raw versus filtered data at equal
tokens. A planted-leak test (insert known test items, measure the detector's recall) checks the detector.

**Read next.** [Lee et al.](https://arxiv.org/abs/2107.06499) (30 min); [FineWeb](https://arxiv.org/abs/2406.17557), the dedup section.

## 6. The importance ratio in policy-gradient RL

**What it is.** PPO-style losses weight each token by the *importance ratio*
$\rho_t=\pi_\theta(y_t\mid\cdot)/\pi_{\mathrm{old}}(y_t\mid\cdot)$: the probability under the policy being
updated over the probability under the policy that sampled the text. The loss clips the ratio so one batch
cannot move the policy far.

**Why it matters.** If the two probabilities are always equal, the ratio is exactly 1 and the clip never acts.
The [DeepSeekMath paper](https://arxiv.org/abs/2402.03300) (text read) says its RL run has "a single update
following each exploration stage", and its appendix, with $\pi_{\mathrm{old}}=\pi_\theta$, says "we can remove
the min and clip operation". A third-party report, [minimind Discussion #848](https://github.com/jingyaogong/minimind/discussions/848)
(read in full; one user's measurement), finds the ratio bit-exactly 1 in minimind's default GRPO path, so PPO
clip and CISPO clamp never fire and the losses have equal gradients.

**How it works.** The surrogates as minigpt implements them (`grpo.py`, `grpo_loss`), with advantage $A$:

$$\text{PPO: }\min\big(\rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon_h)A\big),\qquad
\text{CISPO: }\mathrm{sg}\big(\mathrm{clip}(\rho,\cdot)\big)\thinspace A\thinspace \log\pi$$

At $\rho=1$ both gradients equal $A\nabla\log\pi$: plain policy gradient with a group baseline. The ratio moves
only when $\pi_\theta\neq\pi_{\mathrm{old}}$:

| Setting | Does $\rho$ move? |
|---|---|
| One optimizer step per rollout batch, rollouts sampled by the current policy at temperature 1 (`--lag 0`), old log-probs taken before the step (minigpt default, `--mu 1`) | No: exactly 1 |
| Several inner steps on one batch (`--mu` > 1), or minibatches updated in turn | From the second step or minibatch on |
| Stale rollouts, sampled by an earlier policy (`--lag` > 0), or sampled at a temperature other than 1 | Yes, by the staleness or the tempering, even at `--mu 1` |
| Dropout on in one forward pass and off in the other | Yes, but noise, not policy change |

`grpo_step` takes `old_logps` under `no_grad` with `policy.eval()` before any inner step, so `--mu 1` gives
exactly 1 by construction when the sampler is the current policy at temperature 1, the minigpt default
(its docstring says so; with `--lag` > 0 or `--temperature` != 1 the denominator is the sampler's own
log-probability and the ratio is not 1). Discussion #848 measured, in its setup, a spread of $\rho$
with dropout 0.1 in training mode and PPO clip firing on 75.5% of tokens from noise alone, and exactly 1 again
in eval mode. Not everything is inert at $\mu=1$: `--unbiased-kl` multiplies the KL term by $\rho$, which is
1 in value but not in gradient.

**What minigpt's earlier GRPO-variant comparisons say.** The CLI default is `--mu 1` (`cli.py`). The docs state:
- README and [`rl-losses.md`](../recipes/rl-losses.md): the policy-loss variants (GSPO, CISPO, DAPO, Magistral,
  ProRL) ran with `--mu 4`, "because a clip only fires once the policy has moved", and are judged against a
  GRPO `mu 4` run. RLOO and the shared default baseline ran at `mu 1`; at `mu 1` no clip fires, GSPO reduces
  to GRPO and CISPO to token-mean REINFORCE, so no `mu 1` row compares clipping rules.
- At `mu 4` the `clip` fraction was logged only in the later CISPO weight-cap sweep: 0.003 (seed 0) at cap
  1.28 and 0.0006 or less at caps 2 to 8. The page's own inference is that with lr 5e-5 and 4 inner steps the
  ratios stay near 1. It was not logged for GRPO, GSPO, DAPO or Magistral at `mu 4`, so whether their clips
  acted is **not measured**.
- For the other GRPO rows (V3.2 `--unbiased-kl`, `--fill-batch`, length rewards) I found no `--mu` value beside
  them in README or the recipes; by the CLI default they ran at `mu 1` unless a run command says otherwise.

Reading consequence (an inference, not a result): differences among the `mu 4` variants may come from their
bundled changes (loss aggregation, KL, advantage normalisation, sampling) at least as much as from clipping.
GRPO `mu 4` losing to `mu 1` at 3 digits (0.50 to 0.68 against 0.74 to 0.76) is 4 steps per batch against 1, not evidence about clipping.

**What goes wrong.**
- Reading `clamp(ratio, ...)` as proof that clipping shapes training, or setting `mu > 1` without logging the clip fraction.
- Computing old and new log-probs differently (train versus eval mode, padding or batch shape, bf16 versus
  fp32): $\rho\neq1$ for reasons unrelated to learning.
- Taking old log-probs from a separate inference engine; whether Track 3's frameworks recompute them is unchecked.

**What we will measure in minigpt.** Plan: a unit test that $\rho$ is exactly 1 at the first inner step and
differs after one optimizer step; log mean $|\rho-1|$, maximum $\rho$ and the clip fraction for every loss and
every `mu`; rerun the cheap GRPO `mu 4` baseline with the field so earlier rows can be re-read; sweep `mu` in
{1, 2, 4, 8} against the learning rate.

**Read next.** [`rl-losses.md`](../recipes/rl-losses.md), the "two honest notes" (5 min); [DeepSeekMath](https://arxiv.org/abs/2402.03300),
GRPO section (20 min); [minimind Discussion #848](https://github.com/jingyaogong/minimind/discussions/848) (5 min).

## Self-check: can you answer these before running?

1. Why does a 2-process parity test need dropout 0, and why is exact equality not expected?
2. Which of model, optimizer, step, scheduler, RNG states and data position does minigpt's `train()` save?
3. Compute MFU for 300,000 tokens/s with $F_{\mathrm{tok}}=2.5\times10^8$ on a 165.2 TFLOPS peak.
4. Why is a paired comparison tighter, and why can a 3-seed against 3-seed range rule never reach 5%?
5. With `--mu 1` at lag 0 and temperature 1, why is the ratio exactly 1, and what do the docs report about `--mu 4` clip rates?

<details>
<summary>Answers</summary>

1. Dropout masks differ between layouts, so losses cannot match; sums also run in a different order.
2. Weights, optimizer state and step (best-validation file only); no RNG state, no data position.
3. $300{,}000\times2.5\times10^8/165.2\times10^{12}=0.454$, about 45%.
4. Models fail on the same hard items (correlation above 0), which cancels in the difference. With no true
   gap the smallest two-sided probability of non-overlap is $2/\binom63=0.10$.
5. Old log-probs come from the same weights before any step (true only at lag 0 and temperature 1; a lagged
   or tempered sampler gives a ratio that is not 1). `clip` was logged only for the CISPO cap sweep at
   `mu 4` (at most 0.003), not for GRPO, GSPO, DAPO or Magistral.

</details>
