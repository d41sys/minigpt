# Google and the Chinese labs beyond DeepSeek: published training practice, and what minigpt could add

[`docs/labs.md`](../labs.md) covers DeepSeek, Anthropic and OpenAI under a strict rule: every row is
a primary source that we read. This page is the looser companion for Google and for the Chinese labs
(Qwen, Kimi, GLM, MiniMax, ByteDance Seed, Tencent Hunyuan, Baidu ERNIE and others). It lists each
lab's published training stages, marks for every row how much of the source was read, lists the
techniques minigpt does not have yet and which planned tracks include them, and ends with a section
on training a small model on Chinese text. Figures are the labs' own, at their scale. They are not
predictions for minigpt.

**Reading time:** about 25 minutes, as a reference to dip into. **You can skip this if** you only
need DeepSeek, Anthropic and OpenAI (use [`labs.md`](../labs.md)), or you will not touch Google's
or the Chinese labs' recipes in this round.

## 1. How to read the tables

Everything was read on 2026-11-30 unless a row says "snippet only". Snippet-only items are kept out
of every tally.

| Mark | Meaning |
|---|---|
| **P** | published by the lab itself (paper, model card, blog, official page) |
| **T** | third party (a guide, an aggregator, another project's README) |
| **I** | inferred by outsiders, not stated by the lab |
| **Full** | read in full or nearly so, as the research report puts it |
| **Part** | read in part. The row gives the sections or the line range when the report does |
| **Sections cited** | the report names the sections it used and does not say how much else was read |
| **Keyword** | the document was searched for keywords, not read through |
| **Abstract** | only the abstract was read. The body was not opened |
| **Not stated** | the report gives no read depth for that row |

Other rules:

- Dates are the item's own date when the page shows one. "ID month" means the date was inferred from
  the arXiv ID, not read from a page.
- Read **in full or nearly so**: the GLM-5.4 blog; the Qwen3.8-Next architecture report (lines 1-483
  of 1,110, plus a keyword search of the rest); the Kimi K3 report's post-training, Muon and
  pretraining-setup sections; the GLM-5 report's key sections; the MiniMax M3 blog (English); the
  Hunyuan-T1 page. The Kimi K2, Qwen3 and DAPO reports were read in sections; each row says which. Everything else
  was abstract-only or a partial read.

## 2. Google and Google DeepMind

What Google discloses (from the report):

- **Gemma 2, 3 and 4** are described in full: architecture, distillation, quantization-aware
  training (QAT), filtering and tokenizer.
- **Gemini** is described only at the level of model cards and one report (Gemini 2.5). Gemini 3 and
  4 give no sizes, token counts or optimizer.
- **Optimizer, learning rate, batch size and warmup** are not stated for any Gemma or Gemini model.
  The report searched the Gemma 2 and Gemma 3 PDFs and found none. Google's only guidance on these
  is the Tuning Playbook.

All rows are P. The "Read depth" column is the report's, updated where the source was re-read.

| # | Stage or practice | What it does | Source (date) | Read depth |
|---|---|---|---|---|
| 1 | SentencePiece tokenizer | Split digits, preserved whitespace, byte-level encoding. Vocab 256k (Gemma 2) and 262k (Gemma 3 and 4; Gemma 3's table caption says 256k while its text says 262k). Gemma 3 says "same tokenizer as Gemini 2.0"; "same as Gemini 2.5" is inferred from Gemma 4's citation, since the Gemini 2.5 report gives no vocabulary size. The BPE-vs-Unigram choice is not stated | Gemma 2 §3.1; Gemma 3 §2.2; Gemma 4 §2.4; [SentencePiece](https://arxiv.org/abs/1808.06226) (19 Aug 2018) | Gemma 2 §2, 3.1; Gemma 3 §2, 2.2; Gemma 4 §2.4 read |
| 2 | Pretraining data filtering | Gemma 3: safety and PII filters, eval decontamination, anti-recitation, quality reweighting. Gemini 2.5: dedup plus n-gram, semantic and model-based decontamination. The Gemini 3 Pro card lists "conditional pre-training" among its mitigations (so does Gemini 2.5 §5.3); the Gemini 4 Argon card does not, and lists deduplication, honouring robots.txt, safety filtering and quality filtering | Gemma 3 §2.2; Gemini 2.5 §2.2, §3, §5.3; [Gemini 3 Pro card](https://deepmind.google/models/model-cards/gemini-3-pro) (Nov 2025); [Gemini 4 Argon card](https://deepmind.google/models/model-cards/gemini-4-argon/) (13 Oct 2026) | Sections read; two model cards read in full |
| 3 | Pretraining distillation | Student trained on the teacher's token distribution instead of one-hot labels. Gemma 2 ablation: a 2B model on 500B tokens scores 60.3 from scratch vs 67.7 distilled from a 7B teacher (3-benchmark average) | [Gemma 2](https://arxiv.org/abs/2408.00118) (31 Jul 2024); [PDF](https://storage.googleapis.com/deepmind-media/gemma/gemma-2-report.pdf) §3.2, §5 | Part: §3.2 and §5 of the PDF |
| 4 | Sampled or k-sparse teacher targets | Store only 256 logits per token, sampled by teacher probability and renormalised (Gemma 3). Gemini 2.5 uses a k-sparse approximation for Flash and smaller | [Gemma 3](https://arxiv.org/abs/2503.19786) (25 Mar 2025) §2.2; [Gemini 2.5](https://arxiv.org/abs/2507.06261) (7 Jul 2025) §2.1 | Sections cited (extent not stated) |
| 5 | Small vs large teacher | A smaller teacher wins for short training horizons; the larger teacher wins for long ones | Gemma 3 §5.4 | Section cited (extent not stated) |
| 6 | Logit soft-capping | `cap·tanh(x/cap)`, with cap 50 on attention logits and 30 on final logits | Gemma 2 §2 | Section cited (extent not stated) |
| 7 | QK-norm replaces soft-capping | Gemma 3 drops soft-capping for QK-norm. Gemma 4 keeps QK-norm | Gemma 3 §2; [Gemma 4](https://arxiv.org/abs/2607.02770) (v2, 24 Jul 2026; the PDF is stamped 19 Jun 2026) §2 | Gemma 3 §2 read; Gemma 4 §1-4 and part of §5 read |
| 8 | Pre-norm plus post-norm (RMSNorm) | RMSNorm on both the input and output of each sublayer | Gemma 2, Gemma 3, Gemma 4 | Not stated |
| 9 | Local-global attention (5:1, window 1024) | Cuts KV cache. Gemma 3 finds perplexity barely changes with the ratio or window size | Gemma 3 §2, §5 | Sections cited (extent not stated) |
| 10 | p-RoPE, K=V in global layers, KV sharing | Gemma 4: p=0.25 on global layers, keys reused as values (not in E2B and E4B), up to 37.5% less global KV cache (the §1 bullet gives the figure for p-RoPE and the sharing together) | Gemma 4 §1-2 | Part: Gemma 4 §1-2 read |
| 11 | MatFormer / Matryoshka | Nested FFN widths, so E4B contains a trained E2B. "Mix-n-Match" slices in-between sizes | [Gemma 3n blog](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/) (26 Jun 2025); [MatFormer](https://arxiv.org/abs/2310.07707) (11 Oct 2023); [MRL](https://arxiv.org/abs/2205.13147) (26 May 2022) | Blog in full; MatFormer abstract, §1, 3.1-3.3; MRL not opened |
| 12 | Per-layer embeddings | Extra per-layer embedding parameters computed on the CPU, off the accelerator, in Gemma 3n (blog). Gemma 4 E2B and E4B use per-layer embeddings "as in Gemma 3n" (Table 1) and say nothing about where they run | Gemma 3n blog; Gemma 4 Table 1, §2 | Blog in full; Gemma 4 Table 1 and §2 read |
| 13 | On-policy distillation (GKD) | Student learns on its own samples with teacher feedback. Gemma 2's SFT stage cites the GKD authors (Agarwal et al., 2024) for distillation on the student's distribution without naming GKD | [GKD](https://arxiv.org/abs/2306.13649) (23 Jun 2023) | Abstract, §1-3 |
| 14 | Weight-averaged reward models and policies | WARM averages several reward models. WARP merges policies with EMA, slerp and interpolation to the init. Gemma 2 averages models from different hyperparameters | [WARM](https://arxiv.org/abs/2401.12187) (22 Jan 2024); [WARP](https://arxiv.org/abs/2406.16768) (24 Jun 2024) | Abstract, §1-3 |
| 15 | BOND | Distills best-of-N sampling into the policy. Gemma 3 post-training uses "improved versions" of BOND, WARM and WARP | [BOND](https://arxiv.org/abs/2407.14622) (19 Jul 2024); Gemma 3 §3 | BOND: abstract, §1-4; Gemma 3 §3 read |
| 16 | Gemma post-training rewards | Weight-averaged reward models from human data, code-execution feedback, ground-truth math rewards | Gemma 3 §3 | Section cited (extent not stated) |
| 17 | Gemini 2.5 RL | Verifiable rewards plus model-based generative rewards (§2.4); a Data Reward Model amortises human preferences and a rubric-prompted Critic grades responses (§5.3). SFT safety data uses recipes "loosely inspired by Constitutional AI" | Gemini 2.5 §2.4, §5.3 | Part: §2.1-2.5 and §5.3 |
| 18 | Quantization-aware training | Gemma 3 fine-tunes about 5,000 steps with the non-quantized checkpoint's probabilities as targets (int4, block-int4, fp8). Gemma 4 adds mobile int2/int4 and Q4_0 | Gemma 3 §2.3; Gemma 4 §2.5 | Sections cited (extent not stated) |
| 19 | MTP drafter for speculative decoding | A small head attends to the main model's KV cache and proposes draft tokens | Gemma 4 §2.6 | Part: Gemma 4 §2.6 read |
| 20 | Thinking models and budgets | Trained with RL to spend inference compute. Gemini 2.5 reports accuracy rising with thinking budget (Fig. 4). The current API uses `thinking_level` low to xhigh. Gemma 4 adds a thinking mode. How budgets are trained or enforced is not described | Gemini 2.5 §2.5; [thinking docs](https://ai.google.dev/gemini-api/docs/thinking) (read 30 Nov 2026); Gemma 4 §1, §3 | Part: §2.5; docs page; Gemma 4 §1, §3 |
| 21 | Deep Think (parallel thinking) | Multiple hypotheses generated and critiqued before answering. Method not described | Gemini 2.5 §2.7 | Section read |
| 22 | AlphaEvolve in training | Found a matmul tiling heuristic for a Gemini training kernel: 23% kernel speedup, 1% less total training time. This is kernel tuning, not data or weight self-improvement | [AlphaEvolve](https://arxiv.org/abs/2506.13131) (June 2025) §3.3.2 | Section cited (extent not stated) |
| 23 | Infrastructure | Gemini 2.5 trained synchronously on 8,960-chip TPUv5p pods, with slice-granularity elasticity and silent-data-corruption mitigation. Gemma uses ZeRO-3-style optimizer sharding | Gemini 2.5 §2.3; Gemma 2 §3.3 | Sections cited (extent not stated) |
| 24 | Gemini 3 and 4 architecture | Sparse MoE, not a fine-tune of a prior model. Post-training uses instruction-tuning, RL and human-preference data | Gemini 3 Pro and 4 Argon cards | Model cards; no technical report found |
| 25 | [Tuning Playbook](https://github.com/google-research/tuning_playbook) | Practical advice on optimizers, batch size, warmup and clipping, summarised below | Google Research Brain Team; "not an officially supported Google product"; date not found | README only |

The Tuning Playbook, as read from its README:

| Topic | Advice |
|---|---|
| Optimizer | Start with the most popular one for the problem. Adam has 4 hyperparameters and all can matter. Tuning budget: under 10 trials tune only the learning rate; 10-25 add β1; 25+ add ε; far more adds β2 |
| Batch size | Not a validation-performance knob. Use the largest size that raises throughput. Perfect scaling holds only up to a critical batch size |
| Gradient accumulation | Gives no throughput benefit and "should generally be avoided in applied work". minigpt uses it, but on one 24 GB card it is the only way to a larger effective batch, so the advice does not apply cleanly here (the report's note) |
| Warmup | Find the unstable learning rate, then ramp to about 10× that. Sweep `warmup_steps` over orders of magnitude (the example is 10, 10³, 10⁴, 10⁵). The largest feasible value should not exceed 10% of steps. Transformers can need 40k+ steps |
| Decay | Linear or cosine; a non-constant schedule matters |
| Clipping | Choose the threshold from the 90th percentile of gradient norms; the Playbook calls 90% "a good starting point" and says the threshold is workload dependent |

## 3. Alibaba Qwen

| # | Stage | What it does | Source (date) | P/T | Read depth |
|---|---|---|---|---|---|
| 1 | Qwen3 pretraining | 36T tokens in three stages: 30T at 4K context; 5T of STEM, code and synthetic data; then long context at 32K (RoPE base 10k→1M, YaRN, DCA). Data mix is set per instance using labels from small proxy runs. Byte-level BPE, 151,669 vocab, QK-Norm, global-batch load balancing | [arXiv 2505.09388](https://arxiv.org/abs/2505.09388) (14 May 2025), §2-3 | P | Part: abstract, §1-3 (lines 1-300 of 1,282), rest keyword-searched |
| 2 | Qwen3 four-stage post-training | (1) long-CoT cold start, (2) reasoning RL with GRPO on 3,995 verifier pairs, (3) thinking-mode fusion SFT with a `/think` `/no_think` template, using rejection-sampled data from stage 2, (4) general RL. The thinking-mode AIME'24 and LiveCodeBench scores fell after stages 3-4, and Qwen accepted that (§4.7) | same, §4.1-4.4, §4.7 | P | Part: abstract, §4.1-4.7, read and keyword-searched |
| 3 | Strong-to-weak distillation | Small models first get off-policy SFT on teacher outputs in both modes. They then get on-policy KL to the logits of Qwen3-32B or 235B-A22B, at about 1/10 of the GPU hours of RL (§4.7). Quote (§1): "Distillation from advanced teacher models significantly outperforms reinforcement learning in performance and training efficiency" | same, §1, §4.5, §4.7 | P | Part: §1, §4.5, §4.7 |
| 4 | GSPO | Sequence-level importance ratio and clipping. It stabilises MoE RL and was used for Qwen3 | [arXiv 2507.18071](https://arxiv.org/abs/2507.18071) (Jul 2025, ID month) | P | Abstract |
| 5 | Qwen3.5 | Layout 8×(3×(Gated DeltaNet→FFN) + 1×(Gated Attention→FFN)), MTP, 201 languages, early-fusion multimodal. RL across "million-agent environments" with async RL | [HF card Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Feb 2026 per the Qwen3.8 report's citation). The blog `qwen.ai/blog?id=qwen3.5` returned nothing usable | P | Part: first 300 of 1,181 lines of the card |
| 6 | Qwen3.8-Flash-Next | 125B total, 6B active, plus 51B of off-chip n-gram tables. GDN:attention at 3:1. Full attention is swapped for QSA in continued pretraining: first the indexer is distilled by KL for 1,000 steps (about 2B tokens), then 8,000 sparse steps (about 200B tokens). Gated Residual with 4 branches. Muon is the main optimizer (AdamW for embeddings, head, router and GR low-rank projections), with 8 Newton-Schulz steps and fused parameters split first. A refit LR/batch scaling law; batch-size warmup dropped (it cost 18.8% more steps). 4× LR stress tests; "without a single loss spike… without relying on… qk-clip or SwiGLU-clip" | [report PDF](https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf) (26 Aug 2026) | P | Part: lines 1-483 of 1,110, rest keyword-searched |
| 7 | Qwen3.8-Max RL | 2.4T total, 95B active. RL environments scaled along task, workspace and harness axes. A "Universal Reward System" combines execution checks, rubric adjudication and agentic inspection. An online data balancer shapes each batch | [blog](https://qwen.ai/blog?id=qwen3.8) (3 Aug 2026) | P | Part: lines 1-300 of 466 |
| 8 | Qwen4-Max | 2.4T backbone, 71B active, plus 328B n-gram embeddings. GDN+QSA, four parallel residual branches (Gated Residual), n-gram embedding at the second layer. "No loss spikes throughout the run." The blog has no post-training method detail | [qwen.ai](https://qwen.ai/blog?id=qwen4-max) (page shows 2026/11/16; its metadata field says 2026-08-03); [Alibaba Cloud post](https://www.alibabacloud.com/blog/qwen4-max-one-flagship-for-complex-work-at-a-price-that-scales%5F603806) (rank data dated 17-18 Nov 2026) | P | Full (qwen.ai blog) |

The Qwen Chinese pages did not load: 53ai returned only site navigation. IT之家 and 知乎 are snippet
only.

## 4. Moonshot Kimi

| # | Stage | What it does | Source (date) | P/T | Read depth |
|---|---|---|---|---|---|
| 1 | K1.5 RL | Long-context RL with no MCTS, value function or PRM; long2short transfer | [arXiv 2501.12599](https://arxiv.org/abs/2501.12599) (Jan 2025) | P | Abstract |
| 2 | Muon at scale | Add weight decay and a per-parameter update scale; about 2× compute efficiency over AdamW | [arXiv 2502.16982](https://arxiv.org/abs/2502.16982) (Feb 2025) | P | Abstract |
| 3 | K2 pretraining | MuonClip: Muon plus QK-Clip, which rescales Wq and Wk after each update when max logit exceeds τ=100. 15.5T tokens, WSD schedule (10T at constant 2e-4, then 5.5T cosine to 2e-5), batch 67M tokens, zero loss spikes. A mid-scale Muon run's logits passed 1000. Rephrasing is tested against epoch repetition on SimpleQA (23.76 for 10 raw epochs, 27.39 for one rephrase × 10 epochs, 28.94 for 10 rephrasings × 1 epoch); in the full corpus each corpus is rephrased at most twice | [arXiv 2507.20534](https://arxiv.org/abs/2507.20534) (Jul 2025, ID month) | P | Part: abstract, §1, §2.1-2.5 |
| 4 | K2 agentic data synthesis | Rubric-based task generation. A tool simulator "functionally equivalent to a world model" keeps state and adds controlled stochasticity. An LLM judge keeps only trajectories that meet the rubric. Real sandboxes are used for coding | same | P | Part: abstract, §3.1 |
| 5 | K2 RL | Verifiable rewards plus a Self-Critique Rubric Reward for open-ended tasks | same, §3.2 | P | Part: §1, §3.2.2 |
| 6 | KDA / Kimi Linear | Gated DeltaNet with finer-grained gating, hybridised with MLA. KV cache down up to 75%, up to 6× decode throughput at 1M | [arXiv 2510.26692](https://arxiv.org/abs/2510.26692) (Oct 2025) | P | Abstract and introduction |
| 7 | AttnRes | Softmax attention over earlier layer outputs replaces fixed residual accumulation. A block variant cuts memory | [arXiv 2603.15031](https://arxiv.org/abs/2603.15031) (Mar 2026) | P | Abstract |
| 8 | K2.5 | Joint text-vision pretraining, zero-vision SFT, joint RL, Agent Swarm (up to 4.5× lower latency) | [arXiv 2602.02276](https://arxiv.org/abs/2602.02276) (Feb 2026) | P | Abstract |
| 9 | K3 | 2.8T total, 104B active. Blocks of 3 KDA : 1 gated MLA. AttnRes. Stable LatentMoE with 16 of 896 experts (RMSNorm, SiTU-GLU, Quantile Balancing). Per-Head Muon plus K2 weight clipping. Context 8K→64K in pretraining and 256K→1M in the cooldown | [arXiv 2607.24653](https://arxiv.org/abs/2607.24653) (27 Jul 2026); [CN news](https://www.kimi.com/news/kimi-k3) (17 Jul 2026) | P | Part: abstract, §1, §2.1-2.5, §3.3-3.4, §4.1 (excerpts and keyword); first 30-70 lines of the CN page |
| 10 | K3 post-training | SFT with QAT from the start (MXFP4 expert weights, MXFP8 activations; non-expert parts stay at higher precision). RL gives 3 domains × 3 effort levels (low, high, max) = 9 experts, using partial rollouts and a per-problem token budget. Non-verifiable tasks use an agentic judge that writes a rubric and fills a scorepad. Multi-Teacher On-Policy Distillation then merges the nine | same, §4.1 | P | Part: §4.1.1-4.1.4 (excerpts and keyword) |
| 11 | K3.1 Pro | K3 with much more post-training compute; "hundreds of downstream domains" | [blog](https://www.kimi.ai/blog/kimi-k3-1-pro) (image paths dated 2026-10-23) | P | Part: lines 1-35 |

## 5. Zhipu / Z.ai GLM

| # | Stage | What it does | Source (date) | P/T | Read depth |
|---|---|---|---|---|---|
| 1 | GLM-4.5 | 355B/32B, 23T tokens, hybrid reasoning; expert iteration plus RL | [arXiv 2508.06471](https://arxiv.org/abs/2508.06471) (Aug 2025) | P | Abstract |
| 2 | GLM-5 pretraining | 744B, about 28.5T tokens (§2; §1 and the CN page's introduction also say 27T). DSA sparse attention. Muon as in GLM-4.5. "Muon Split" orthogonalises MLA up-projections per head, so MLA matches GQA-8, and attention logits stay stable "without any clipping strategy". Context 4K→200K in mid-training | [arXiv 2602.15763](https://arxiv.org/abs/2602.15763) (17 Feb 2026), §2 and §A; [CN page](https://www.zhipuai.cn/zh/research/153) (21 Feb 2026) | P | Part: abstract, §1-2 read; §3-4 and the appendix by keyword and targeted reads; CN page: first 64 of 484 lines |
| 3 | GLM-5 post-training | SFT with interleaved and preserved thinking, then Reasoning RL, Agentic RL and General RL. The final step is on-policy cross-stage distillation, with advantage replaced by `sg[log π_teacher/π_train]` | same, §3 | P | Full: key sections |
| 4 | GLM-5 async agent RL | The slime framework with decoupled rollouts, FP8 rollouts, MTP and PD disaggregation. A Token-in-Token-out gateway avoids re-tokenisation mismatch. Direct double-sided importance-sampling masking handles staleness. Stale-version samples are filtered | same, §3.6, §4.1 | P | Full: key sections |
| 5 | GLM-5.2 | IndexShare: one DSA indexer per 4 layers, 2.9× fewer FLOPs at 1M. MTP acceptance length 4.56→5.47 in steps (5.10 with IndexShare and KV sharing, 5.29 with rejection sampling, 5.47 with an end-to-end TV loss). Critic-based PPO (not group-relative) so compacted sub-traces train naturally. Anti-hack guard: a rule filter, then an LLM judge, then block the call and return dummy output. More than ten experts merged by OPD in about two days. MIT licence | [blog](https://z.ai/blog/glm-5.2) (16 Jun 2026) | P | Part: lines 1-300 of 477 |
| 6 | GLM-5.4 | Loop Transformer: 28 layers of the GLM-5 base looped twice, adapted by continued training. Gated progressive updates, a hybrid KV cache and index reuse. A 30B iso-parameter test used about 10% more compute and cut average output length 10-14% on most benchmarks. Weights pending | [blog](https://z.ai/blog/glm-5.4) (23 Nov 2026) | P | Full |

The GLM-5.1 and GLM-5.3 blogs were not read; they are known only through the GLM-5.2 and 5.4 blogs.

## 6. MiniMax

| # | Stage | What it does | Source (date) | P/T | Read depth |
|---|---|---|---|---|---|
| 1 | M1 | Lightning-attention hybrid. CISPO clips importance-sampling weights instead of token updates. Full RL on 512 H800s in 3 weeks, \$534,700 | [arXiv 2506.13585](https://arxiv.org/abs/2506.13585) (16 Jun 2025) | P | Not stated |
| 2 | M2 series | Agent-driven verifiable-trajectory pipelines, Forge (an agent-native RL system), and M2.7, which "takes an early step toward self-evolution" | [arXiv 2605.26494](https://arxiv.org/abs/2605.26494) (May 2026, ID month) | P | Abstract |
| 3 | Interleaved thinking | "Interleaved Thinking 指在显式推理与工具调用之间交替进行，并把推理结果持续带入后续步骤" (alternating explicit reasoning and tool calls and carrying the reasoning forward). Previous-turn reasoning must be passed back or reliability drops | [CN news](https://www.minimax.cn/news/%E5%85%A8%E7%90%83%E8%B0%83%E7%94%A8%E9%87%8F%E5%89%8D%E4%B8%89%E4%BA%A4%E9%94%99%E6%80%9D%E7%BB%B4%E9%93%BE%E8%A7%A3%E9%94%81m2%E7%9A%84agent%E8%83%BD%E5%8A%9B) (date not shown) | P | Not stated |
| 4 | MSA | Block-sparse attention on GQA with an index branch and a main branch. Paper: 28.4× less attention compute at 1M, 14.2× prefill and 7.6× decode on H800, against GQA on a 109B research model trained from scratch. The M3 blog says "1/20" per-token compute, ">9× prefill, >15× decode", against the previous-generation model. **The figures differ, and so do the baselines** | [arXiv 2606.13392](https://arxiv.org/abs/2606.13392) (11 Jun 2026) | P | Part: abstract, §1-3.2; §5 by keyword |
| 5 | M3 | Mixed-modality training "from Step 0". "Interleaved data scales more easily than synthetic data." An interactive user simulator is used in training and evaluation. PostTrainBench 0.37 | [blog](https://www.minimax.io/blog/minimax-m3) (1 Jun 2026); [CN](https://www.minimax.cn/blog/minimax-m3) | P | Full (English blog) |
| 6 | M3.1 Flash | About 3× faster, 70% cheaper. Training details not read | [blog](https://www.minimax.io/blog/minimax-m31f) (19 Oct 2026) | P | Training details not read |

The MSA row keeps both figures: the paper's abstract gives 14.2× prefill and 7.6× decode on H800, and
the M3 blog gives ">9× prefill, >15× decode". The paper's baseline is GQA on a 109B research model; the
blog's is the previous-generation model, so the two are not like-for-like. Do not quote either as a settled figure.

## 7. ByteDance Seed

| # | Stage | What it does | Source (date) | P/T | Read depth |
|---|---|---|---|---|---|
| 1 | verl / HybridFlow | Hybrid single/multi-controller RLHF dataflow, 3D-HybridEngine; 1.53-20.57× throughput | [arXiv 2409.19256](https://arxiv.org/abs/2409.19256) (Sep 2024) | P | Abstract |
| 2 | DAPO | Clip-Higher, Dynamic Sampling, token-level loss, overlong reward shaping. Ablation on AIME24 (Qwen2.5-32B): naive GRPO 30, +overlong filtering 36, +Clip-Higher 38, +soft overlong punishment 41, +token-level loss 42, +Dynamic Sampling 50 | [arXiv 2503.14476](https://arxiv.org/abs/2503.14476) (Mar 2025) | P | Part: abstract, §1-3.2, Table 1 |
| 3 | Seed1.5-Thinking | 20B active / 200B total MoE; AIME24 86.7. VAPO is snippet only | [arXiv 2504.13914](https://arxiv.org/abs/2504.13914) (Apr 2025) | P | Abstract |
| 4 | Seed-OSS-36B | 12T tokens, 512K context, thinking budget. Base released with and without synthetic instruction data | [blog](https://seed.bytedance.com/en/blog/seed-oss-open-source-models-release) (21 Aug 2025) | P | Not stated |
| 5 | Seed Diffusion | Discrete diffusion code model, 2,146 tok/s on H20 | [arXiv 2508.02193](https://arxiv.org/abs/2508.02193) (Aug 2025) | P | Abstract |

Seed2.0 is snippet only.

## 8. Tencent Hunyuan and Baidu ERNIE

| # | Stage | What it does | Source (date) | P/T | Read depth |
|---|---|---|---|---|---|
| 1 | Hunyuan TurboS | Hybrid Mamba2/attention/MoE FFN, 560B total / 56B active, 16T tokens. SFT on 3M instructions, adaptive long-short CoT fusion, multi-round deliberation learning, two-stage RL | [arXiv 2505.15431](https://arxiv.org/abs/2505.15431) (May 2025) | P | Abstract |
| 2 | Hunyuan T1 | 96.7% of compute went to RL training ("我们96.7%的算力投入到了强化学习训练"). Curriculum difficulty, stepwise context growth, data replay and periodic policy reset (long-run stability up by over 50%). Alignment uses self-rewarding plus a reward model | [GitHub page](https://tencent.github.io/llm.hunyuan.T1/) (2025; date not shown); the WeChat post hit a captcha | P | Full |
| 3 | Hunyuan A13B | 80B total / 13B active, 20T tokens, dual-mode CoT | [arXiv 2609.27284](https://arxiv.org/abs/2609.27284) (ID month 2026-09) | P | Abstract |
| 4 | ERNIE 4.5 | Heterogeneous modality MoE: shared parameters plus modality-dedicated ones. 47% MFU. PaddlePaddle with 3D hybrid parallelism and FP8. FP8 QAT cut fine-tuning of the 300B model from 96 to 16 GPUs. Apache 2.0. The phrase "modality-isolated routing" was not on the page read | [GitHub release](https://github.com/PaddlePaddle/ERNIE/releases/tag/ernie-4.5) (2025; date not shown) | P | Not stated |
| 5 | ERNIE 5.0 | Unified next-group-of-tokens autoregression over text, image, video and audio. Modality-agnostic routing over a shared expert pool, "without introducing modality-specific parameters or routing rules" (§6.4.1); this contrasts with 4.5's heterogeneous design, but the 5.0 paper does not describe it as a switch, and it says it reuses 4.5's post-training pipeline and infrastructure. Elastic training: one run yields sub-models of varying depth, experts and routing sparsity | [arXiv 2602.04705](https://arxiv.org/abs/2602.04705) (4 Feb 2026) | P | Abstract; body by keyword (§1, 2.1, 4-6.4) |

Hunyuan 2.0 is snippet only.

## 9. The rest, and DeepSeek's one addition

StepFun, 01.AI, Shanghai AI Lab, Baichuan, Huawei and iFlytek share one table in the report, named by
model. Intern-S1 sits under the Shanghai AI Lab heading, but the report did not read affiliations
and does not attribute it beyond that.

| # | Lab / stage | What it does | Source (date) | P/T | Read depth |
|---|---|---|---|---|---|
| 1 | StepFun Step-3 | 321B VLM; Multi-Matrix Factorization Attention and Attention-FFN Disaggregation; 4,039 tok/s/GPU vs DeepSeek-V3's 2,324 | [arXiv 2507.19427](https://arxiv.org/abs/2507.19427) (Jul 2025) | P | Abstract |
| 2 | StepFun 3.5 Flash | 196B/11B active, 3:1 sliding-window:full attention, MTP-3, RL mixing verifiable and preference signals, stable off-policy | [arXiv 2602.10604](https://arxiv.org/abs/2602.10604) (Feb 2026) | P | Abstract |
| 3 | 01.AI Yi | 3.1T EN+ZH tokens with cascaded dedup and quality filtering; fewer than 10K SFT instances, each checked by an engineer; 200K context by light continued pretraining | [arXiv 2403.04652](https://arxiv.org/abs/2403.04652) (Mar 2024) | P | Abstract |
| 4 | Intern-S1 | 241B/28B, 5T continued-pretraining tokens (over 2.5T science); offline then online RL over more than 1,000 tasks with Mixture-of-Rewards | [arXiv 2508.15763](https://arxiv.org/abs/2508.15763) (Aug 2025) | P | Abstract |
| 5 | Baichuan-M2 | A patient simulator and a rubric generator act as the verifier; improved GRPO | [arXiv 2509.02208](https://arxiv.org/abs/2509.02208) (Sep 2025) | P | Abstract |
| 6 | Huawei Pangu Ultra | 135B dense on 8,192 Ascend NPUs, 13.2T tokens. Depth-scaled sandwich normalisation removed loss spikes | [arXiv 2504.07866](https://arxiv.org/abs/2504.07866) (Apr 2025) | P | Abstract |
| 7 | iFlytek Spark | X1 / X1.5 / X2 on domestic compute | search results only | T | Snippet only; the WeChat pages were not opened |
| 8 | DeepSeek Engram (an addition to `labs.md`) | An N-gram embedding lookup module. Sparsity allocation between MoE and Engram follows a U-shaped law. At 27B it beats an iso-parameter, iso-FLOPs MoE (MMLU +3.4, CMMLU +4.0, BBH +5.0). Lookups are prefetched from host memory | [arXiv 2601.07372](https://arxiv.org/abs/2601.07372) (Jan 2026, ID month) | P | Abstract |

Academic work, abstract only, affiliations not read so none attributed: [LIMO](https://arxiv.org/abs/2502.03387) (Feb 2025) reports 63.3%
AIME24 from SFT on about 1% of the usual data. [SimpleRL-Zoo](https://arxiv.org/abs/2503.18892)
(Mar 2025) runs zero-RL on 10 base models and finds format reward and query difficulty matter and
the "aha moment" is not guaranteed. [Does RLVR elicit new reasoning?](https://arxiv.org/abs/2504.13837)
(Apr 2025) finds base models beat RL models at large pass@k, and that distillation does add new
patterns. Kimi's K3.1 blog benchmarks a "DeepSeek-V4.1-Flash-1017" for which no report was found;
whether DeepSeek released anything after V4.1-Flash is unconfirmed.

## 10. Where the Chinese labs converge, and where they differ

The report's convergence table. "My observation" is the report's wording.

| Practice | Chinese labs (evidence) | Differences |
|---|---|---|
| Muon | K2, GLM-4.5/5, K3, Qwen3.8; DeepSeek V4 (per `labs.md`) | Instability fixes differ: QK-Clip (Kimi), per-head split (GLM, K3), Gated Residual with no clip (Qwen), sandwich norm (Pangu) |
| Hybrid attention | Qwen and Kimi: 3 linear : 1 full. Tencent: Mamba | GLM-5 compared SWA and GDN variants in a 9B test (naive SWA interleave: −30.35 on RULER@128K relative to full attention, 44.93 against 75.28) and validated DSA separately, calling it "lossless by construction". MiniMax moved from linear (M1) to block-sparse (M3) |
| Experts merged by on-policy distillation | DeepSeek V4, K3 (9 experts), GLM-5.2 (more than ten, about two days), Qwen3 | Convergent |
| Effort levels | K3, Qwen4-Max, GLM-5.2, Seed-OSS budget | Convergent |
| Async agent RL with environment scaling | GLM-5, K3, MiniMax Forge, Qwen3.8 | Convergent |
| Rubric / generative reward | K2, K3, Qwen3.8, Baichuan-M2 | Convergent |
| Cross-citation | Qwen cites Kimi's QK-clip, GLM's MTP index reuse, mHC and IndexShare; GLM-5 uses DeepSeek's DSA and credits Anthropic for interleaved thinking | Fast adoption across labs |
| Open publication | Weights plus ablation tables (Qwen3.8 report), recipes, licences (MIT, Apache) | Some weights lag: GLM-5.4 pending; the M3 report was promised later. My observation from `labs.md`: Anthropic and OpenAI publish less of this |
| Domestic hardware | GLM-5 supports 7 domestic chip platforms; Pangu on Ascend; ERNIE on Paddle | Little parallel in Western reports the report's author has seen |
| Safety training | No dedicated stage seen in the passages read. Present: GLM-5.2 anti-hack guard; Qwen3 data labelled for safety; WanJuan "价值对齐" (value alignment) | The report did not keyword-search every report, so "less published safety training" is an impression, not a count |

The report's caveat on safety training stands: it is an impression from the passages read, not a
measured gap. Several rows above rest on abstracts or keyword searches.

Against Google, Anthropic and OpenAI, my cross-reading of the two reports and `labs.md` (not a table
in either report):

| Topic | Chinese labs (rows above) | Google, Anthropic, OpenAI |
|---|---|---|
| Optimizer | Muon named by Kimi, GLM, Qwen3.8 | Google states no optimizer, learning rate, batch size or warmup for Gemma or Gemini. `labs.md` records Anthropic's architecture and RL algorithm, and OpenAI's o-series RL algorithm, as unpublished |
| Stability | QK-Clip, per-head Muon, gated residual, sandwich norm | Gemma 2 soft-capping, then QK-norm in Gemma 3 and 4 (the Qwen3 report also lists QK-Norm) |
| Attention for long context | 3 linear : 1 full (Qwen, Kimi) or sparse indexers (DSA, MSA) | Gemma 3: 5 local : 1 global layers with a 1024 window; Gemma 4 p-RoPE and K=V in global layers |
| Distillation | Qwen strong-to-weak; on-policy merge of experts at several labs | Gemma pretraining distillation from a teacher's token distribution (Gemma 3 stores 256 sampled logits per token); GKD cited in Gemma 2 SFT |
| Quantization-aware training | Kimi K3 (MXFP4 weights, MXFP8 activations), ERNIE 4.5 FP8 QAT | Gemma 3 and 4 QAT; DeepSeek V4 FP4 QAT per `labs.md` |
| Draft models | GLM-5.2 and Step 3.5 MTP | Gemma 4 MTP drafter |

## 11. Techniques not yet in minigpt

Feasibility is for a 5-50M model on one RTX 4090 in under 4 GPU-hours (the report's yardstick).
"Baseline" is the number a lab reports at far larger scale, not a prediction. The last column says
whether the planned work includes the item. The Track 2 labels (a)-(h) are the ones in the plan:
(a) speedrun block and Muon with a 1×/2×/4× learning-rate stress test, (b) 3:1 Gated DeltaNet,
(c) dense vs MoE, (d) masked diffusion, (e) BitNet, (f) looped transformer, (g) n-gram embedding and
residual variants, (h) differential attention.

### From the Chinese labs

| # | Technique | Source | Feasible? | One-line experiment | Planned? |
|---|---|---|---|---|---|
| 1 | Per-head Muon / Muon Split + QK-Clip | K2, K3 §2.5, GLM-5 | Partly. Logits will not reach 1000 at this scale, so stress with a high LR | At 1×, 2× and 4× the best LR, count loss spikes and record max attention logit: Muon vs per-head Muon vs +QK-Clip | Yes, Track 2 (a) |
| 2 | LR/batch scaling-law sweep; drop batch warmup | Qwen3.8 §3.2 | Yes | Sweep LR and batch at 3 sizes under Muon; fit the optimum; compare warmup vs constant batch (baseline: warmup cost 18.8% more steps) | No |
| 3 | GDN hybrid (3 linear : 1 attention) | Qwen3.5/3.8, K3 | Yes for loss and recall; no for speed | Equal-parameter model with 3:1 GDN:attention vs dense attention; report val loss and passkey recall at 4× train length (baseline: avg 53.81 vs 49.87) | Yes, Track 2 (b) |
| 4 | Gated Residual vs hyper-connections vs AttnRes | Qwen3.8 §2.2, Kimi AttnRes | Yes | One 12-24-layer model, 3 residual variants; compare val loss (baseline: pre-norm 1.789, full AttnRes 1.762, GR 1.762) | Yes, Track 2 (g) |
| 5 | N-gram embedding layer | Engram, Qwen3.8 §2.3 | Yes | Hashed bi/tri-gram table at layer 2 vs same-FLOP baseline; val loss plus a downstream score (Qwen: loss falls, accuracy saturates) | Yes, Track 2 (g) |
| 6 | Loop Transformer by continued training | GLM-5.4 | Yes | Loop the middle half of a trained 12-layer model twice with per-iteration gates; val loss and output length vs baseline at about 10% extra compute | Yes, Track 2 (f) |
| 7 | Sparse-attention indexer distilled by KL | DSA, QSA, MSA | Partly: quality yes, speed no | At 4-8K context, train the indexer by KL to dense attention; report top-k attention-mass recall and the loss gap (Qwen: about 1e-4) | No |
| 8 | Elastic / nested training | ERNIE 5.0 | Yes | Train depth-dropout sub-models in one run; compare each sub-model's loss with a separately trained one | No |
| 9 | Clip-Higher, overlong shaping (DAPO) | DAPO | Yes | GRPO with ε_high 0.28 vs 0.2; track policy entropy and final accuracy | Yes, Track 3 (clip-higher). A toy DAPO recipe already ran: see below |
| 10 | Async / stale off-policy RL with double-sided IS masking | GLM-5, K3 partial rollouts | Yes, staleness simulated by lagging the sampler k steps | Reward vs lag k ∈ {0,2,8} with and without masking | Yes, Track 3 |
| 11 | Cross-stage on-policy distillation to undo forgetting | GLM-5 §3.5 | Yes | RL on "+" then on "-"; accuracy on "+" before and after a final OPD from both stage teachers | Yes, Track 3. A toy version already ran: see below |
| 12 | Interleaved / preserved thinking in tool use | GLM-5, MiniMax | Yes | Calculator chains: keep vs drop earlier-turn reasoning; accuracy by chain length | No |
| 13 | Rephrasing vs epoch repetition | K2 §2.2 | Yes | Synthetic facts: 10 epochs of the original vs 1 pass over 10 rephrasings; held-out fact recall | No |
| 14 | MTP drafts with speculative decoding | GLM-5.2, Step 3.5 | Yes | Mean accepted length and wall-clock speedup, greedy vs rejection sampling (GLM-5.2: 4.56→5.47) | Yes, Track 3 |
| 15 | 4-bit QAT (MXFP4-style, fake-quant) | K3, ERNIE FP8 QAT, V4 | Partly: simulated, no real FP8/FP4 kernels | Perplexity after post-training quantization vs QAT at int4 | Yes, Track 3 |
| 16 | pass@k coverage analysis | Tsinghua-style RLVR study | Yes | pass@1…256 for base, SFT and GRPO models on addition; check whether the base wins at large k | No. `reason-eval --pass-k` exists; Track 1 adds pass^k, a different statistic |

The report did not check what minigpt already contains, so rows 9 and 11 were checked against the
README. Both already have a toy run. `grpo --clip-eps-high` (clip-higher) and `--fill-batch` (DAPO
dynamic sampling) exist, and the README's other-labs table has ByteDance Seed DAPO rows (the main
recipe: "no measurable difference"; overlong shaping: L = 20 no measurable difference, L = 40
unstable). Those rows bundle the recipe, and the README says none is an ablation of one idea, so the
isolated ε_high 0.28 vs 0.2 comparison is not in it. The README's consolidation table has a Zhipu
GLM-5 row: GRPO on `+`, then on `-`, then distillation toward both stage checkpoints (see
[`README.md`](../../README.md#other-labs-published-recipes)). Row 10 (stale rollouts, a lagged
sampler) is not in the README.

### From Google

The report ranks five additions; MatFormer comes next. Metrics are the report's.

| # | Technique | One-line experiment (the report's metric) | Planned? |
|---|---|---|---|
| G1 | Pretraining distillation with sampled top-k targets | 50M teacher, 10M students on equal tokens: scratch, full-KL, 256-sampled or top-k. Validation loss and four benchmarks with standard errors, 3 seeds. Add teacher size vs horizon | No |
| G2 | Decontamination and dedup pipeline | Plant ARC-Easy items in the pretraining corpus; build an n-gram detector and MinHash dedup. Detector recall and precision, and accuracy on contaminated vs clean corpora | Yes, Track 1 |
| G3 | QAT, Gemma 3 style | Fine-tune the 50M chat model for about 5,000 steps with the fp checkpoint's probabilities as targets. Share of the int4 post-training-quantization perplexity gap that QAT recovers | Yes, Track 3 (post-training vs QAT) |
| G4 | Stability stack plus playbook warmup sweep | Plain, soft-cap, QK-norm and post-norm at 5 peak learning rates and 3 seeds. Fraction of runs that diverge, and best validation loss | Partly: Track 2 (a) includes QK-norm and a logit softcap in the speedrun block; no post-norm, no warmup sweep |
| G5 | WARM on the existing `hack-demo` | Average K=4 reward models in weight space. Gold accuracy after PPO with a single RM vs the averaged RM. Caveat: minigpt's PPO has been unstable, so the result may be noise | No |
| G6 | MatFormer | Nested FFN widths, with extracted submodels compared against independently trained ones | No |
| G7 | MTP drafter and speculative decoding | Same as Chinese-lab row 14 | Yes, Track 3 |

The report's ranking of Chinese-lab additions, for orientation: (1) Muon hardening, rows 1 and 2;
(2) a data pipeline with dedup, decontamination and rephrasing, rows 13 plus n-gram overlap, "the
biggest gap in minigpt"; (3) GDN hybrid; (4) residual and n-gram embedding bundle; (5) off-policy RL
robustness, rows 9-11; (6) serving basics, rows 14 and 15. Loop Transformer (row 6) is the best
runner-up. Its stated reasons: Yi says data quality drove its results, and a third-party Chinese
corpora guide says Chinese corpora mostly skip decontamination (T).

## 12. Training on Chinese text

Not part of the planned tracks. It is background for the case where a Chinese run is added later.

### Tokenizer vocabulary size

Real vocabularies: Qwen 151,669 (Qwen3 report §2, read); ChatGLM 151,329, Yi
64,000 and Llama 3 128,000 (the MiniMind README's table, T). MiniMind uses 6,400, giving about
1.5-1.7 Chinese characters per token and 4-5 English characters per token. Its README says token-based
metrics such as perplexity depend on the tokenizer, so bits per byte is usually more informative across tokenizers.

- [INFERENCE] A 151k vocab at d=512 puts about 78M parameters in the embedding, more than the whole
  model. Use 16k-32k.
- [INFERENCE] minigpt's byte-level BPE would likely spend 2-3 tokens per Chinese character if
  trained on English only. Retrain it on mixed text.
- Character-level costs about 1.5× the sequence length of BPE. SentencePiece with byte fallback is a
  valid alternative; the report did not test it.
- Extending an English tokenizer has a precedent: Chinese-LLaMA added 20,000 Chinese tokens (merged
  vocabulary 49,953) and then did secondary pre-training on Chinese data ([arXiv 2304.08177](https://arxiv.org/abs/2304.08177),
  abstract and §1-3 read).
- The MiniMind README says "不建议重新训练 tokenizer" (retraining the tokenizer is not recommended).
  Its own reason: vocabulary changes hurt compatibility. minigpt trains its own tokenizer
  (`train-tokenizer --vocab-size`, default 1024; 6,400 for the chat model), and the README states its
  byte-level BPE round-trips CJK text losslessly (tested), so the compatibility argument applies less.

### Corpora and licences

Licences are what the pages state. "Not read" means no licence statement was found.

| Corpus | Size | Licence | Source |
|---|---|---|---|
| [SkyPile-150B](https://huggingface.co/datasets/Skywork/SkyPile-150B) | about 150B tokens, 620GB of plain text (P) | Skywork Community Licence; the card says commercial use is supported (P) | HF card |
| WuDaoCorpora text | 200GB | Application required (T) | [guide](https://www.biaodianfu.com/chinese-and-english-corpora/) (27 Sep 2026) |
| CLUECorpus2020 | 100GB | not read | same guide |
| [WanJuan 1.0 text](https://github.com/opendatalab/WanJuan1.0/blob/main/WanJuan1.0-CN.md) | over 500M documents, over 1TB (P) | licence not seen in the lines read | README |
| CCI3.0-HQ | not read | not stated on the HF card | [arXiv 2410.18505](https://arxiv.org/abs/2410.18505), snippet only |
| [MiniMind data](https://github.com/jingyaogong/minimind) | pretrain_t2t_mini 1.2GB, sft_t2t_mini 1.6GB (file sizes) | code is Apache 2.0; the README says the data come from permissively licensed sources and include much synthetic data from Qwen3 models; no licence is stated for the data itself | README |
| BELLE | 0.5M-3.5M instructions | GPL-3.0 ([HF API tag](https://huggingface.co/api/datasets/BelleGroup/train_3.5M_CN)) | P |
| COIG-PC / Infinity-Instruct | tasks / 7.45M | Apache 2.0 / CC BY-SA 4.0 (T) | guide |
| COIG-CQIA | not read | card says "More Information Needed" ([HF](https://huggingface.co/datasets/m-a-p/COIG-CQIA)) | HF card |
| Firefly | not read | not read | none |

The licences of WanJuan, CCI3.0-HQ, Firefly and the MiniMind data are not confirmed. The COIG-PC and
Infinity-Instruct licences come from one third-party guide. Check licences before any commercial use.

### Evaluation sets and their licences

| Set | Size | Licence | Source |
|---|---|---|---|
| [C-Eval](https://github.com/hkust-nlp/ceval) | 13,948 questions, 52 disciplines | CC BY-NC-SA 4.0 | P |
| [CMMLU](https://github.com/haonan-li/CMMLU) | 67 subjects | CC BY-NC-SA 4.0 | P |

Both are non-commercial, share-alike. minigpt's existing benchmarks are English multiple-choice sets
scored by summed option log-probability with standard errors ([`chat-model.md`](../recipes/chat-model.md#3-benchmarks)).

### Is 3 GB of Chinese text enough? The report's conclusion: yes, with caveats

- [INFERENCE] 3 GB of UTF-8 Chinese is about 1.0G characters at 3 bytes per character. At 1.5-1.7
  characters per token that is roughly 0.6-0.7B tokens, about 13 tokens per parameter for a 50M
  model. That is a little under the usual 20.
- MiniMind trains a 64M model from 1.2 GB of pretraining data and 1.6 GB of SFT data, so there is a
  precedent. The report did not read its output-quality evaluation.
- Suggested split: about 2 GB Chinese pretraining, about 0.5 GB English as replay (minigpt already
  has replay), and about 0.5 GB SFT.
- The English 50M model's embeddings do not transfer to a new vocab, so retrain from scratch.
- [INFERENCE] C-Eval and CMMLU will sit near the 25% chance level at 50M parameters. Use held-out
  Chinese bits per character as the main metric, with multiple-choice standard errors as a sanity
  check.
- The throughput and token-count figures here are the report's estimates, not measurements.

### Chinese quotes the report keeps

| Quote | Translation | Source |
|---|---|---|
| "Kimi K3 是一个 2.8 万亿参数模型，基于 KDA 混合线性注意力机制…和注意力残差…技术构建" | Kimi K3 is a 2.8T-parameter model built on KDA hybrid linear attention and Attention Residuals | [kimi.com](https://www.kimi.com/news/kimi-k3), 17 Jul 2026, P |
| "依次在推理、智能体、通用领域进行强化学习…跨阶段在线蒸馏…有效克服了灾难性遗忘" | RL in sequence on reasoning, agents, general; cross-stage online distillation effectively overcomes catastrophic forgetting | [zhipuai.cn](https://www.zhipuai.cn/zh/research/153), 21 Feb 2026, P |
| "我们96.7%的算力投入到了强化学习训练" | 96.7% of our compute went into RL | [混元-T1](https://tencent.github.io/llm.hunyuan.T1/), P |
| "中文语料基本没有这一步" | Chinese corpora basically skip [test-set removal] | [biaodianfu](https://www.biaodianfu.com/chinese-and-english-corpora/), 27 Sep 2026, T |

## 13. What the reports could not verify

- WeChat posts for Hunyuan-T1 and Baichuan-M3 hit a captcha. iFlytek Spark, Hunyuan 2.0 and Seed2.0
  were not read.
- Post-training of Qwen4-Max, M3.1 Flash and K3.1 Pro was not read. For K3.1 Pro and the Chinese
  Kimi page only the first 30-70 lines were read; for the Zhipu Chinese GLM-5 page the first 64 of
  484.
- Google: no Gemini 3 or 4 technical report was found (the Gemini 3 training-content summary returned
  404); Gemma 3n has only a blog; the Gemma 4 PDF extract read stopped partway through §5; Gemini 2.5
  sections 2.1-2.5 and safety passages only; MatFormer was read only to §3.3 and MRL not opened; the Tuning Playbook
  date was not found. No Google statement of a model generating data for its own successor was found:
  the Gemini 4 Argon safety report mentions synthetic data, thought traces generated by reasoning
  models and closed-loop adversarial generation in post-training, and the Gemini 3 Pro and Argon cards
  list synthetic data in their training sets.

## Can you answer these before running?

1. Which of the Chinese-lab rows rest on an abstract alone, which on partial reads, and what does
   that mean for how much to trust a detail?
2. What do the paper and the M3 blog say about MiniMax MSA speed, and why not quote one?
3. Which three stability fixes for Muon do Kimi, GLM and Qwen use, and which planned experiment tests
   them?
4. Which techniques from this page are in the planned tracks, and which two have already had a toy
   run in the README?
5. Why would a 151k vocabulary be a problem for a 50M model at d=512?
6. What does the report conclude about 3 GB of Chinese text, and which parts are [INFERENCE]?
7. What does the report say about whether Chinese labs publish less safety training than Western
   labs?

<details>
<summary>Answers</summary>

1. Many rows (K1.5, Muon, Kimi Linear, AttnRes, K2.5, HybridFlow, Seed1.5-Thinking, Step-3 and the
   "rest" table) rest on abstracts. Qwen3, Kimi K2 and DAPO were read in sections; each row says which.
   Treat abstract-only rows as pointers to check against the paper.
2. The paper abstract: 28.4× less attention compute at 1M, 14.2× prefill and 7.6× decode on H800.
   The blog: ">9× prefill, >15× decode". The baselines differ (GQA on a 109B research model against the
   previous-generation model), so neither is quoted as settled.
3. Kimi: QK-Clip. GLM and Kimi K3: per-head orthogonalisation (Muon Split, Per-Head Muon). Qwen:
   Gated Residual with no clip. Track 2 (a), the 1×/2×/4× learning-rate stress test.
4. Included: rows 1, 3, 4, 5, 6, 9, 10, 11, 14, 15 and Google items G2, G3, G7, partly G4. Already ran
   at toy scale: DAPO (row 9) and the GLM-5 cross-stage distillation (row 11).
5. The embedding would hold about 78M parameters, more than the whole model.
6. Yes, with caveats: about 0.6-0.7B tokens, about 13 per parameter. The token and character
   estimates are labelled [INFERENCE], as is the expectation of near-chance C-Eval and CMMLU scores.
7. Nothing firm: no dedicated safety stage was seen in the passages read, but not every report was
   keyword-searched, so it is an impression, not a count.

</details>
