# Roadmap: what minigpt builds next, and why

**Status: planned. Nothing on this page has been run.** Estimates are working days and are
guesses. Every "measures" cell is a plan, not a result. Results will go to the README and to
`docs/recipes/` once they exist.

![minigpt roadmap: four tracks in order, foundation, architectures, job-specific work and an automated experiment loop, each listing its items and its study page](diagrams/minigpt-roadmap.svg)

## How the plan was chosen

Three inputs, all gathered in late November 2026:

1. **Job postings.** About 135 postings for roles that train, evaluate or optimise LLMs were read
   in full across Western and Chinese companies, and about 40 more as excerpts. The most requested skills were RL and post-training,
   evaluation, distributed training, profiling, data pipelines and inference. The tallies and
   their limits are in [`job-market.md`](job-market.md).
2. **Published training reports.** DeepSeek, Anthropic and OpenAI are in [`labs.md`](labs.md).
   Google and the other Chinese labs are in [`study/05-other-labs.md`](study/05-other-labs.md).
3. **Public repositories.** nanochat, modded-nanogpt, Lingua, torchtitan, minimind and others were
   compared with minigpt feature by feature.

The gap they agree on: minigpt covers post-training well at toy scale, but has no multi-GPU
training, resume, profiling, evaluation statistics beyond seed ranges, data hygiene,
quantization or serving. No posting that was read requires a specific architecture, so the
architecture track is there for learning, not for matching postings.

## Why this order

- **Track 1 comes first** because Track 2 compares models whose differences may be small. Without
  paired statistics and a known minimum detectable effect, a leaderboard would rank noise.
  Multi-GPU and resume also make the longer runs of Track 2 practical on a shared server.
- **Track 2 before Track 3** because quantization and speculative decoding in Track 3 reuse the
  best block and the multi-token-prediction heads from Track 2.
- **The experiment loop is last** because it automates the Track 1 statistics and the Track 2
  search space. Run earlier, it would accept changes that are noise.

## Track 1: foundation (1.5 to 2 days)

Study page: [`study/01-foundation.md`](study/01-foundation.md). Issues: #60 to #66.
All issues are listed in the tracker, [#86](https://github.com/d41sys/minigpt/issues/86).

| Item | What it will measure | Why |
|---|---|---|
| Multi-GPU training with DDP | A 2-process run matches a 1-process run at equal global batch, within a stated tolerance; tokens per second for 1, 2 and 4 GPUs | Distributed training is named in 14 of 46 frontier-lab, 13 of 43 big-tech and 13 of 34 Chinese postings read |
| Resume, determinism, run manifest | A run stopped and resumed reaches the same loss as an uninterrupted run; every result records commit, config and data hashes | Needed on a shared server; standard in the repos compared |
| Profiling report | Tokens per second, model FLOPs utilisation, peak memory, with and without bf16 and `torch.compile` | Profiling or performance work is named in 12 of 43 big-tech and 7 of 46 frontier-lab postings read |
| Paired evaluation statistics | Paired difference with a standard error, clustered where items share a source; the minimum detectable effect for each benchmark; `pass^k` | Adds to the repo's seed-range verdict rule; evaluation is named in 20 of 46 frontier-lab postings read |
| Dedup, quality filter, contamination check | Share of the pretraining mix removed by each filter; n-gram overlap between training data and each benchmark | Data work is named in 14 of 34 Chinese postings read; the repo's only overlap check so far covers the Alpaca rows |
| Bits-per-byte leaderboard | One table every architecture arm writes to, with the commit of each row; rejected and crashed runs included | Track 2 needs it before its first arm |
| Research log | One dated entry per experiment, negative results included | The path to each result lives only in pull requests today |

The importance-ratio check from an earlier draft moved to Track 3 (off-policy RL robustness):
`--mu` defaults to 1, where clipping is inert, and the loss-variant comparison in
[`recipes/rl-losses.md`](recipes/rl-losses.md) already used `--mu 4` for that reason.

## Track 2: architecture comparison (2 days)

Study page: [`study/02-architectures.md`](study/02-architectures.md). Issues: #67 to #76.

Fixed for every arm: about 20M parameters, the same training tokens, 3 paired seeds, bits per
byte on the same test text, the learning rate tuned per arm on a small grid, and one leaderboard
file that records the commit of every row.

| Arm | Change | Used by |
|---|---|---|
| Speedrun block, crossed with Muon vs AdamW | ReLU², QK-norm, value embeddings, residual scalars, logit softcap | modded-nanogpt, nanochat |
| Muon stress test | Loss spikes at 1×, 2× and 4× the best learning rate, with QK-clip and per-head orthogonalisation | Kimi, GLM, Qwen |
| Gated-delta hybrid | 3 linear-attention layers to 1 attention layer | Qwen3.5 and later, Kimi K3 |
| Dense vs MoE | Equal active parameters | DeepSeek, Qwen, Kimi, GLM |
| Masked diffusion LM | Predict masked tokens instead of the next token | MDLM; ByteDance Seed Diffusion |
| BitNet b1.58 | Ternary weights with a straight-through estimator | Microsoft BitNet |
| Looped transformer | Middle layers of a trained model run twice | GLM-5.4 |
| N-gram embedding and residual variants | Hashed n-gram table; hyper-connections vs gated residual vs attention over layers | DeepSeek Engram, Qwen3.8, Kimi |
| Differential attention | Exploratory comparator; A/A is the negative control | Differential Transformer |
| Depth as one dial | A preset that sets width, heads and learning rate from depth; 4 depths for a loss-against-compute curve | nanochat |

The Mamba-2 hybrid from an earlier draft is dropped: the gated-delta hybrid covers the same
question and is what two labs ship.

## Track 3: job-specific (2 to 3 days)

Study page: [`study/03-post-training-and-serving.md`](study/03-post-training-and-serving.md). Issues: #77 to #82.

| Item | What it will measure | Why |
|---|---|---|
| Sandboxed coding RL environment | Held-out pass rate before and after RL; whether a hackable verifier gets exploited | Agents and RL environments are named in OpenAI, Anthropic and big-tech postings |
| Off-policy RL robustness | Reward against rollout staleness with and without importance-sampling masking; clip-higher on entropy | DAPO, GLM-5; extends the repo's GRPO variants |
| Quantization | Bits per byte and size at 8 and 4 bits, post-training vs quantization-aware | Named in 8 of 43 big-tech postings read; inference engines in 11 |
| Batched and speculative decoding | Accepted draft length and wall-clock speed-up with multi-token-prediction drafts | GLM-5.2, StepFun |
| One run on verl or slime | A small open model trained with a named RL framework | Chinese postings name these frameworks. **Needs a model download, which needs approval first** |
| One upstream pull request | Merged or not | Required for some open-source roles |

## Last: automated experiment loop (1 day)

Study page: [`study/04-self-improvement.md`](study/04-self-improvement.md). Issue: #83.

An agent proposes one config change, a short training job runs, the paired evaluation is read,
and a rule fixed in advance keeps or rejects the change. A held-out test that the loop never sees
gives the final number. Controls: random search with the same budget, and a proposer that changes
nothing. This is a small automated research loop, with public precedents such as
[autoresearch](https://github.com/karpathy/autoresearch), not evidence of autonomous successor training.

## Rules that stay in force

- The verdict rule is committed before any seed runs. Per-seed numbers are reported.
  "No measurable difference" is an acceptable outcome.
- Explanations that were not tested are marked `[INFERENCE]`. Arms added after seeing results are
  labelled post hoc.
- Limits are stated with each result: toy scale, shared GPUs, seed counts.

## Scope decisions

| Decision | Status | Consequence |
|---|---|---|
| Download an open model | Approved: Qwen3-1.7B, about 4.1 GB of bf16 weights | The verl/slime run may proceed in an isolated environment within the shared server's disk budget |
| Add another language | Approved: Vietnamese with English, instead of Chinese | Train a mixed-language tokenizer and check dataset licences; [issue #85](https://github.com/d41sys/minigpt/issues/85) |
| Publish weights | Not approved; TinyStories and Dolly carry share-alike terms that need review | Training permission is not permission to release checkpoints |

## Not planned

Multimodal models, a web UI, an API server, and training anything above about 50M parameters
from scratch.
