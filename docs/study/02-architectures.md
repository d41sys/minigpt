# Architectures: how to compare them fairly, and the eight arms

Track 2 trains about a dozen architecture variants at about 20M parameters and ranks them on one
leaderboard. This page explains what each variant does, who uses it and at what scale, how it can
fail, and how to set up the comparison so that a small difference is not mistaken for a result.
Nothing here is a minigpt result. Numbers from labs are theirs, at their scale.

**Reading time:** about 50 minutes. **You can skip this if** you can already write the Muon update,
the gated delta rule and the MDLM loss from memory, and can say why "equal active parameters" and
"equal total parameters" can give different winners.

![The diagram shows a transformer block as a stack of embedding, attention, residual stream, MLP and head, with the eight architecture arms a to h attached as tags to the part each one changes, and the optimizer and the fixed comparison protocol drawn beside the stack.](../diagrams/minigpt-arch-zoo.svg)

Letters a to h are the arms in the figure. Each claim is one of three kinds: a **source says** it (linked, and
marked "abstract only" or "partly read" when that is all that was read); it is **textbook** knowledge (no link);
or it is a **plan** ("the plan is", "we will"). `[INFERENCE]` marks my own reasoning. "The survey" means the
architecture research notes written for this study; its cost estimates are unmeasured.

## 1. Where the field is

Labs publish `config.json` files and technical reports. The first three rows rest on 13 open-weight
configs and the reports named in each cell. The last row rests mostly on abstracts.

| Status | Ideas | What the sources show |
|---|---|---|
| Settled | RMSNorm, gated SiLU MLP, RoPE with YaRN, GQA | Every config read uses RMSNorm and a gated SiLU-family MLP ([Qwen3.5-397B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/raw/main/config.json), [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json), [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/raw/main/config.json) and others). GQA is the default; DeepSeek, GLM, Kimi and Mistral Small 4 use latent attention (MLA). minigpt has these as flags |
| Now common | Muon; fine-grained MoE; changed residual streams | Muon: [DeepSeek V4](https://arxiv.org/abs/2606.19348), [GLM-5](https://arxiv.org/abs/2602.15763), [Kimi K2](https://arxiv.org/abs/2507.20534), [Qwen3.8](https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf). MoE: 128 to 896 routed experts, 1 to 2 shared; DeepSeek, GLM, Kimi and MiniMax configs show bias-based balancing, Qwen an auxiliary loss. Residual streams changed in 2026 by DeepSeek (mHC), Qwen (Gated Residual) and Kimi (AttnRes) |
| Contested | Cutting long-context cost; MLA against GQA; Muon against AdamW at small scale | Three families: gated-delta (linear) layers (Qwen, Kimi, Olmo Hybrid); learned sparse attention (DeepSeek, GLM, MiniMax); local-global windows (Gemma, gpt-oss, Olmo 3). GLM-5 compared sliding-window and gated-delta variants in a 9B test, validated sparse attention (DSA) separately, and chose sparse; MiniMax moved from linear (M1) to block-sparse (M3). Reports partly read, several abstract only |
| Weak small-scale evidence | nGPT, Differential Transformer, Titans, KAN, MoE as a wall-clock win | nGPT claims 4 to 20 times fewer steps, growing with context length (4, 10 and 20 times at 1k, 4k and 8k tokens, on 0.5B and 1B models; [paper](https://arxiv.org/abs/2410.01131), abstract and results); no third-party reproduction found. Differential Transformer: section 3(h). Titans: a [reimplementation](https://arxiv.org/abs/2510.09551) found it "does not always outperform established baselines due to chunking", though its neural memory "consistently improves performance compared to attention-only models", on masked language modelling, time-series forecasting and recommendation. KAN: the MLP wins at matched parameters and FLOPs except on symbolic formulas ([paper](https://arxiv.org/abs/2407.16674)). MoE: better per step in the [nanochat log](https://raw.githubusercontent.com/karpathy/nanochat/master/dev/LOG.md), but MFU fell from about 46% to 35% at depth 18, so it lost on wall clock |

A small-scale preprint draws the lesson for Track 2: a single-seed difference of 0.02 nats "carries no
information about the architecture" ([Rudy Labs](https://rudylabs.ai/papers/differential-attention-small-scale/)). The comparison must be able to say "no difference".

## 2. How to compare architectures fairly

### 2.1 Which budget is held equal

Two models can match in five ways. Each answers a different question and favours a different design.

| Held equal | Question it answers | Favours | Punishes |
|---|---|---|---|
| Total parameters | Which design stores more skill per stored weight? | Dense models | MoE, n-gram tables |
| Active parameters (used by one token) | Which design learns more for the same per-token compute? | MoE, n-gram tables | Dense models |
| FLOPs per token (about $6N_{\mathrm{active}}$ plus an attention term; textbook) | Which is cheaper in arithmetic? | Linear layers at long context | Looped models |
| Tokens seen | Which learns more from the same data? | Designs that spend more compute per token | Nothing in particular |
| Wall-clock | Which is fastest with this code on this GPU? | Fused kernels | Naive Python loops, such as the toy MoE |

minigpt already has a case where the choice flips the winner. On a 50 MB TinyStories slice, MoE (11.39M
total, 5.08M active) lowers test loss 5.0% against a 5.07M dense model, but "all V4 parts" loses to a 13.03M
dense model by 0.035 to 0.041 at 9 times the wall time ([recipe](../recipes/deepseek-v4.md#size-matched-dense-controls)).
That run changed several parts at once; MoE alone was not run at equal total parameters.

**The plan:** hold **tokens** equal and total parameters within about 5% of the baseline. Report beside
every loss: total and active parameters, estimated FLOPs per token, tokens per second, peak memory and
wall-clock. An arm that breaks the parameter rule on purpose gets one extra control for what it changed:
MoE against dense at equal total parameters; the loop against an unshared model with equal FLOPs and
against the baseline trained for the same extra steps; the n-gram table with its memory declared.

### 2.2 Metric, seeds, tuning, record

**Bits per byte.** Loss per token depends on the tokenizer; bits per byte does not:

$$\mathrm{bpb} = \frac{L_{\mathrm{nats}}}{\ln 2}\cdot\frac{N_{\mathrm{tokens}}}{N_{\mathrm{bytes}}}$$

`minigpt pretrain-eval` already prints it. Use one tokenizer for all arms anyway. For masked diffusion
the loss is an upper bound on the negative log-likelihood, so its bits per byte is too.

**Paired seeds.** Seed $s$ fixes data order and evaluation windows for every arm; each arm is scored by
$`d_s = \mathrm{bpb}_{\mathrm{arm}}(s) - \mathrm{bpb}_{\mathrm{base}}(s)`$. Arms that only add pieces can also share
initial weights, as the Rudy Labs authors did. With $n$ seeds and paired-difference standard deviation
$s_d$, a two-sided 5% test with 80% power detects about

$$\mathrm{MDE} \approx \frac{t_{0.975,\thinspace n-1} + t_{0.80,\thinspace n-1}}{\sqrt{n}}\thinspace  s_d$$

(textbook; the multiplier is 3.10 for $n=3$, 1.66 for $n=5$, 0.99 for $n=10$). With a spread as large as
Rudy Labs saw at 30M parameters ($s_d\approx0.02$ nats), three seeds detect only effects above about 0.06.
So the first Track 2 run is an A/A pair, the baseline against itself with new seeds, to measure $s_d$
before any arm is judged. Statistics are on [page 1](01-foundation.md).

**Learning rate per arm.** An arm run at the baseline's rate faces a baseline at its own best rate and
often loses for that reason alone. nanochat recorded that hyperparameters tuned at depth 12 "actively
hurt" at depth 20 ([log](https://raw.githubusercontent.com/karpathy/nanochat/master/dev/LOG.md)). Wen et al. report Muon's speed-up over tuned AdamW falling from about 1.4 times
at 0.1B parameters to about 1.1 times at 1.2B ([paper](https://arxiv.org/abs/2509.02046)). In minigpt's equation task, AdamW at `--lr 1e-3` in SFT
lifted 3-digit accuracy from 0.39 to 0.60 over the default ([recipe](../recipes/deepseek-v4.md#muon-against-a-tuned-adamw)). **The plan:** per arm, sweep three
rates (half, one, two times a starting value) on seed 0 with a validation split, widen the grid if the best sits at
an edge, then run three paired seeds on a separate test split. This roughly doubles the runs; at about 1B tokens
and under 4 GPU-hours per 20M-parameter run (survey estimate) that is the main cost.

**A leaderboard that records the commit.** nanochat keeps a [leaderboard with commit hashes](https://github.com/karpathy/nanochat);
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) stores each record as a directory with source and log;
[Meta Lingua](https://github.com/facebookresearch/lingua) puts five architectures in one config system and one table. **The plan:** one
row per arm and rate with commit hash, config file, three per-seed bits-per-byte values, mean paired
difference, parameters, FLOPs per token, tokens per second, memory and wall-clock. The decision rule is
written before any arm runs, as in [`../protocol-pretrain-regularization.md`](../protocol-pretrain-regularization.md).

## 3. The eight arms

### (a) Speedrun block crossed with Muon, plus a Muon stress test

**What it is.** Two changes crossed in a 2 by 2. The block bundles five tricks from the modded-nanogpt
speedrun: ReLU² MLP, RMSNorm on queries and keys (QK-norm), extra embedding tables added to the
attention values (value embeddings), learnable scalars on the residual stream and on a skip from the
first embedding $x_0$, and a tanh cap on the output logits. The optimizer is Muon against AdamW. A stress
test then pushes Muon to 2 and 4 times its best learning rate and tests two fixes.

**Why it matters.** modded-nanogpt trains a 124M model to a fixed loss on 8 H100s. Muon alone took a
record from 31.4 to 24.9 minutes; the bundles cut 32% (ReLU², QK-norm, zero-init) and 24% (value residual,
scalars, tanh cap), including systems changes ([README](https://github.com/KellerJordan/modded-nanogpt)). nanochat measured the scalars alone: 0.0103
bits per byte at depth 8, shrinking to 0.0039 at depth 20 ([log](https://raw.githubusercontent.com/karpathy/nanochat/master/dev/LOG.md)). Muon runs DeepSeek V4, GLM-5, Kimi K2, Qwen3.8.

**How it works.** Muon replaces the gradient matrix by a nearly orthogonal one, so every singular
direction gets a step of the same size. For $W$ of shape $n\times m$ (as in `train.py`, $\mu=0.95$, $r=0.18$):

$$M_t = \mu M_{t-1} + G_t,\qquad U_t = G_t + \mu M_t,\qquad O_t = \mathrm{NS}(U_t),\qquad
W_t = (1-\eta\lambda)W_{t-1} - \eta\thinspace  r\sqrt{\max(n,m)}\thinspace O_t$$

Newton–Schulz ($\mathrm{NS}$) starts at $X_0 = U/\lVert U\rVert_F$ and repeats
$X \leftarrow aX + b(XX^{\top})X + c(XX^{\top})^2X$, pushing all singular values towards 1. minigpt runs 8 steps
with $(a,b,c)=(3.4445,-4.7750,2.0315)$, then 2 with $(2,-1.5,0.5)$. Embeddings, head, norms and router
stay on AdamW; Qwen3.8 reports Muon destabilised its router. The two fixes:

```
# QK-clip (Kimi K2, tau = 100), after each optimizer step, for each attention head h
S = max over tokens i, j of (q_i . k_j) / sqrt(d)          # largest attention logit of head h
if S > tau:  gamma = tau / S;  W_q[h] *= sqrt(gamma);  W_k[h] *= sqrt(gamma)
# per-head Muon (GLM-5 "Muon Split"; Qwen3.8 splits fused q/k/v the same way)
for each head block B of a fused matrix:  O_B = NS(momentum_B) * scale(shape of B)
```

**What goes wrong.**
- Attention logits explode under Muon: Kimi saw them pass 1000 in a 9B-active run ([K2 report](https://arxiv.org/abs/2507.20534), section 2.1).
- QK-norm already bounds the logits, so QK-clip has little to do on the speedrun block. [INFERENCE] Run the stress test on the plain block.
- A five-trick bundle cannot say which trick helped, and Muon against an untuned AdamW is an easy win: a fair 2 by 2 needs the tuning of section 2.2.

**What we will measure in minigpt.** The 2 by 2 (modern or speedrun block, AdamW or Muon), three paired seeds, rate
tuned per cell; a leave-one-out over the five tricks only if the bundle beats the MDE. The stress test follows
Qwen3.8: constant rate at 1, 2 and 4 times the best; count loss spikes (a step above the 201-step rolling median
by more than 0.1); log gradient-norm p99.9 and maximum logit; compare Muon, per-head Muon and per-head Muon with
QK-clip (minigpt's `c_attn` is one fused q/k/v matrix, so the split must be written). For scale, at 4 times the best rate Qwen's AdamW spiked
183 times per 10k steps and crossed the gradient-norm clipping threshold (0.5) on 213 of 19,932 steps, while neither Muon run
ever crossed it (that is the gradient clip, not QK-clip) and Muon with Gated Residual had no spikes. Cost: 40 to 60 lines, no kernels.

**Read next.** [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (abstract, 3 min); Qwen3.8 report sections 3.1 and 3.3 ([PDF](https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf), about 15 min); [Keller Jordan's Muon post](https://kellerjordan.github.io/posts/muon/).

### (b) Hybrid: three gated-delta layers to one attention layer

**What it is.** Replace three of every four attention layers with Gated DeltaNet (GDN) layers. A GDN
layer keeps a fixed-size matrix per head as memory and updates it once per token instead of attending
to every earlier token. The remaining attention layer keeps exact token-level lookup.

**Why it matters.** Qwen3.5 and Qwen3.8 use 3:1 GDN to attention; Kimi K3 uses 3 KDA (a finer-gated GDN) to 1
gated MLA; Olmo Hybrid swaps Olmo 3's sliding-window layers for GDN. In the Qwen3.8 report, three 28-layer
25B-A3B models (400B tokens at 4K context, then 80B at 32K) average over nine benchmarks: full attention 49.87,
sliding-window hybrid 51.15, GDN hybrid 53.81; the report notes these comparisons do not isolate which component causes each gain. Small-scale evidence is thin:
Olmo Hybrid's 7B matches Olmo 3 7B on MMLU with 49% fewer training tokens, but its scaling-law fits use models of 60M to 1B parameters and only the data-efficiency coefficient is statistically clear (about 1.3 times fewer tokens at 1B, projected to about 1.9 times at 70B); the other two coefficients are "not statistically conclusive" ([paper](https://arxiv.org/abs/2604.03444), introduction, sections 2.3 and 4.1 read).

**How it works.** Per head, a state $S\in\mathbb{R}^{d_k\times d_v}$; $q$ and $k$ are L2-normalised; decay
$\alpha_t$ and write strength $\beta_t$ lie in $(0,1)$ and come from the input (Qwen3.8 report, equations 1
to 4; first in [Yang et al.](https://arxiv.org/abs/2412.06464)):

```
S = zeros(d_k, d_v)
for t in range(T):
    S    = alpha_t * S                          # decay: forget a little
    pred = S.T @ k_t                            # what the state stores for key k_t
    S    = S + beta_t * outer(k_t, v_t - pred)  # write only the error
    y_t  = S.T @ q_t
```

Compactly, $S_t = \alpha_t(I-\beta_t k_tk_t^{\top})S_{t-1} + \beta_t k_tv_t^{\top}$: decay erases fast, and the delta term
corrects one association instead of piling up outer products. The Gated Delta Networks paper stores the state as $d_v\times d_k$, so its formula is the transpose of this one; $\alpha_t$ multiplies both the old state and the delta term in both. A short convolution and an output gate are added; training uses a chunked parallel form, not this loop.

**What goes wrong.**
- A finite state cannot copy arbitrary text exactly, which is why one layer in four stays attention.
- The loop is $T$ sequential steps per layer; a naive PyTorch version is slow, so wall-clock misleads.
- At 20M parameters and 256 to 1,024 tokens there is no cost to save; minigpt's compressed sparse attention was likewise tested for quality only.

**What we will measure in minigpt.** The modern block against a 3:1 hybrid at matched parameters (widths
adjusted), equal tokens, three paired seeds, bits per byte; plus a synthetic recall test at several times the
training context (none exists yet). Cost: 100 to 150 lines for the chunked rule. Survey hypothesis: a gain within noise at 20M.

**Read next.** Qwen3.8 report section 2.1.1 ([PDF](https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf), about 10 min); [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (abstract, 2 min); [Kimi Linear](https://arxiv.org/abs/2510.26692) (abstract and introduction).

### (c) Dense against MoE at equal active parameters

**What it is.** A mixture-of-experts (MoE) feed-forward layer holds many small MLPs ("experts"), sends each
token to a few of them, and always to one or more shared experts. Total parameters grow with the number
of experts; the parameters one token uses grow only with the number it visits. "Equal active parameters"
gives the dense baseline and the MoE the same per-token parameter count.

**Why it matters.** Every large open model read uses it: Qwen3.5 (512 routed, top 10), Kimi K3 (896, top
16), DeepSeek V4-Pro (384, top 6), GLM-5.3 (256, top 8), gpt-oss-20b (32, top 4; configs in section 1).
Granite and Olmo 3 are dense. Small-scale evidence is mixed: nanochat's wall-clock loss (section 1) and
minigpt's flip (section 2.1).

**How it works.** The toy `MoEFeedForward` follows the DeepSeek-V4 report. For token $x$, $E$ routed experts
with router vectors $w_i$, $k$ chosen:

$$s_i = \sqrt{\mathrm{softplus}(w_i^{\top}x)},\quad \mathcal{T} = \text{the } k \text{ experts with largest } s_i + b_i,\quad
y = \sum_{j\in\mathrm{shared}} E_j(x) + \sum_{i\in\mathcal{T}} \frac{s_i}{\sum_{l\in\mathcal{T}} s_l}E_i(x)$$

The bias $b_i$ picks experts but gets no gradient. Each step $b_i \leftarrow b_i + \gamma\thinspace \mathrm{sign}(\bar c - c_i)$,
with $c_i$ the token count of expert $i$ and $\bar c$ the mean, so overloaded experts become less likely picks
("aux-loss-free" balancing). Active parameters are the total minus the $(E-k)$ unused routed experts per layer, as `count_parameters(active=True)` returns.

**What goes wrong.**
- Load collapse. In minigpt's earlier runs the worst layer carried 1.1 to 1.3 times the mean load with the bias and 2.2 to 2.8 times without.
- Wall-clock loss. The toy loops over experts in Python: 787 s against 155 s for dense on TinyStories. Every expert is also stored: 2.2 times the parameters.
- At 20M parameters 8 to 16 experts are tiny. [INFERENCE] The labs' fine-grained routing (128 to 896 experts) is out of reach.

**What we will measure in minigpt.** Dense 20M against MoE (8 to 16 routed, top 2, one shared) at equal active
parameters, plus a dense control at equal total parameters; equal tokens, three paired seeds; total, active, FLOPs
and tokens per second reported separately. Survey hypothesis: per-step win holds, wall-clock loss holds without a grouped kernel. Cost: existing code.

**Read next.** [`../recipes/deepseek-v4.md`](../recipes/deepseek-v4.md) (toy MoE and its controls); DeepSeek-V4 report section 2.1 ([abstract page](https://arxiv.org/abs/2606.19348)); the MoE entries of the [nanochat log](https://raw.githubusercontent.com/karpathy/nanochat/master/dev/LOG.md).

### (d) Masked diffusion language model (MDLM)

**What it is.** The model sees a sequence in which some tokens are replaced by `[MASK]` and predicts the
hidden ones, all at once. The masked fraction is drawn at random, so one model learns every masking
rate. Text is generated by starting from all masks and revealing tokens over several passes.

**Why it matters.** Diffusion promises parallel decoding. Gemini Diffusion reports 1,479 tokens per second (excluding 0.84 s of overhead); against Gemini 2.0 Flash-Lite it scores 40.4 on GPQA Diamond against 56.5, but 23.3 against 20.0 on AIME 2025 and about the same on several code benchmarks ([page](https://deepmind.google/models/gemini-diffusion/), read). The open DiffusionGemma trails its autoregressive twin on MMLU-Pro (77.6
against 82.6; [Gemma 4 blog](https://huggingface.co/blog/gemma4), read). [LLaDA](https://arxiv.org/abs/2502.09992) (8B, 2.3T tokens) is competitive with LLaMA-3 8B Base in in-context learning and slightly behind LLaMA-3 8B Instruct after fine-tuning (abstract, introduction and results); MDLM "approaches" autoregressive
perplexity at GPT-2 scale ([abstract](https://arxiv.org/abs/2406.07524)). The compute gap is contested: a 16 times figure was revised to 12.8 (exact likelihood), 7.8 (block 32) and 3.0 (block 4), while the same paper's ELBO-scored reproduction gives 17.8, which is the setting this plan's bits per byte uses ([abstract and Figure 1](https://arxiv.org/abs/2610.17590)). Another paper finds diffusion wins "when compute is abundant but data is scarce", that is, with repeated data ([abstract only](https://arxiv.org/abs/2507.15857)).

**How it works.** Mask each token with probability $t$ (MDLM calls $\alpha_t=1-t$ its "log-linear" schedule). The loss is the negative
evidence lower bound (NELBO), an upper bound on negative log-likelihood:

$$\mathcal{L} = \mathbb{E}_{t\sim U(0,1)}\enspace \mathbb{E}_{x_t}\Big[\frac{1}{t}\sum_{i:\enspace x_t^i=[\mathrm{MASK}]} -\log p_\theta\big(x_0^i \mid x_t\big)\Big]$$

The $1/t$ is the MDLM weight $-\alpha_t'/(1-\alpha_t)$ at $\alpha_t=1-t$. Unmasked tokens are copied and add no
loss. The network is a transformer without the causal mask. Sampling:

```
x = [MASK] * L
for step in range(S):                 # S network passes; S may be smaller than L
    probs = model(x)                  # one bidirectional pass over every position
    reveal some masked positions (random, or most confident first)
    x[chosen] = sample(probs[chosen])
```

**What goes wrong.**
- Autoregression needs $L$ cheap sequential passes (KV cache); diffusion needs $S$ full passes with no cache, so it is faster only when $S \lt L$, and quality falls as $S$ falls (textbook).
- Each sequence supervises only its masked part, half the tokens on average: less signal per step than autoregression.
- The loss is a bound, so a bits-per-byte gap smaller than the bound's slack cannot be read. Fixed-length output also makes chat awkward.

**What we will measure in minigpt.** Same width and depth, bidirectional attention, the loss above (60 to 100 lines, no
kernels); bits per byte (a bound) at equal tokens, at one epoch and with repeated data, where the sources say diffusion
catches up. Survey hypothesis: MDLM trails at equal tokens and narrows with repetition.

**Read next.** [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) (section 3, about 20 min); [Scaling Behavior of Discrete Diffusion LMs](https://arxiv.org/abs/2512.10858) (abstract only); the DiffusionGemma part of the [Gemma 4 blog](https://huggingface.co/blog/gemma4).

### (e) BitNet b1.58

**What it is.** Every weight in the linear layers is $-1$, $0$ or $+1$ times one scale per matrix. Three
values carry $\log_2 3 \approx 1.58$ bits. The model trains from scratch under this constraint, keeping a
full-precision "latent" copy of each weight for the optimizer. This is quantization-aware training
(QAT): the forward pass sees the quantized weights.

**Why it matters.** Ternary matrix products need almost no multiplications (the paper's wording), so memory, latency and energy fall.
The [paper](https://arxiv.org/abs/2402.17764) says its models match float baselines "starting from a 3B size": perplexity 9.91 against 10.04 at 3B, but 12.87 against 12.33 at 700M and 11.29 against 11.25 at 1.3B (Table 1, 100B training tokens; read). [2B4T](https://arxiv.org/abs/2504.12285) trains 2B parameters on 4T tokens and reports being "on par with leading open-weight, full-precision LLMs of similar size".
Spectra ([TriLM](https://arxiv.org/abs/2407.12327), 99M to 3.9B, 300B tokens, third party; abstract and appendix tables read) finds that above 1B parameters TriLM beats its float and post-training-quantized counterparts "for a given bit size", and that its 3.9B matches the float 3.9B. Its own 1.1B BitNet replication fell between BitNet's reported 700M and 1.3B scores. At small scale the gap grows: LAMBADA perplexity 172.0 for TriLM against 85.0 for float at 99M, and a six-task average of 43.5 against 44.3.

**How it works.** The absmean quantizer (BitNet b1.58 paper, equations 1 to 3) and a straight-through
estimator (STE): quantize in the forward pass, treat the quantizer as the identity in the backward pass.

```
def bitlinear(x, W):                        # W: full-precision latent weight
    gamma = W.abs().mean()
    Wq = (W / (gamma + eps)).round().clamp(-1, 1) * gamma     # values in {-g, 0, +g}
    Wq = W + (Wq - W).detach()              # STE: forward uses Wq, gradient flows to W
    xn = rmsnorm(x)                         # normalise, then 8-bit absmax per token
    xq = xn + (quant8_absmax(xn) - xn).detach()   # STE again
    return xq @ Wq.T
```

**What goes wrong.**
- Fake quantization is slower than bf16 and plain PyTorch has no ternary kernel: only loss can be tested, not speed or memory.
- Latent weights near zero flip between $0$ and $\pm1$ on tiny updates. Watch the share of zeros and of flips per step.
- At 20M parameters each weight carries more of the function than in a 2B model, and Spectra's 99M and 390M results show a larger gap to float than at 3.9B (above). [INFERENCE] The gap should be largest here. "Equal parameters" also hides unequal bits.

**What we will measure in minigpt.** Every `Linear` in the blocks becomes `bitlinear` (embedding and head stay float, as is usual),
same tokens, three paired seeds, bits per byte; report the gap to the float baseline, the share of zeros and the size in bits.
It also covers the QAT half of quantization on [page 3](03-post-training-and-serving.md). Cost: about 50 lines.

**Read next.** [BitNet b1.58](https://arxiv.org/abs/2402.17764) (section 2, 10 min); [Spectra](https://arxiv.org/abs/2407.12327) (abstract and appendix tables); [2B4T](https://arxiv.org/abs/2504.12285) (abstract and method).

### (f) Looped transformer made by continued training

**What it is.** A group of layers runs more than once with shared weights, so depth grows without parameters. GLM-5.4
does not train a looped model from scratch: it loops a middle group of layers of a finished model and continues training,
with a learned gate per pass that sets how much that pass writes into the residual stream.

**Why it matters.** The [GLM-5.4 post](https://z.ai/blog/glm-5.4) (read in full) loops 28 layers of the GLM-5 base twice. It says looped models
trained from scratch "still lag behind unshared models under the same pre-training compute budget", hence the
adaptation. On a 30B model with identical parameters and about 10% more training compute, the loop gained
on math, science and long context and cut average output length by 10 to 14% on most benchmarks. Weights are not released. Others,
abstract only: [Huginn](https://arxiv.org/abs/2502.05171) (3.5B, 800B tokens), [Ouro](https://arxiv.org/abs/2510.25741) (1.4B and 2.6B, 7.7T tokens). An [ARC Prize analysis](https://arcprize.org/blog/hrm-analysis) found a
plain transformer of the same size within about 5 points of HRM; the outer refinement loop did the work.

**How it works.** The blog gives no formula; this is our reading. Pass $k$ computes a candidate state and
writes back a per-token fraction $g_k$ of the change:

```
h = prelude(x)                              # layers before the loop, run once
for k in range(K):                          # K = 2
    u = loop_layers(h)                      # the same weights in every pass
    g = sigmoid(W_g[k] @ h + b_g[k])        # per-token gate, its own parameters per pass
    h = h + g * (u - h)                     # write back a fraction of the update
y = coda(h)                                 # layers after the loop, run once
```

The blog says directly overwriting hidden states makes activation norms blow up across passes, and that each pass has independent per-token gates. After training, the first pass "writes conservatively with small gate values" and the second opens the gates to write full updates; on harder tokens the first pass writes more aggressively. The plan initialises $g_1\approx1$, $g_2\approx0$, so training starts at the baseline loss. That initialisation is our design, and it is the opposite of the pattern GLM reports after training; GLM does not state its initialisation or the gate's formula.

**What goes wrong.**
- Norm growth across passes without gates; the blog names it as the first problem it solved.
- Hidden compute: looping 6 of 12 layers twice is 18 layer-passes, 50% more FLOPs. Same parameters is not same compute.
- Continued training adds tokens. Without a baseline continued for the same steps, the loop gets credit for them. The claimed gains are on reasoning length, so bits per byte may not move. [INFERENCE]

**What we will measure in minigpt.** Train a 12-layer baseline, then continue it for the same steps three ways: unchanged;
layers 4 to 9 looped twice with gates; an unshared 18-layer model with equal FLOPs. Compare bits per byte and the multi-step
equation tasks (`reason-eval`), three paired seeds. The survey expects a win at equal parameters and a loss at equal FLOPs. Cost: about 40 lines.

**Read next.** The [GLM-5.4 post](https://z.ai/blog/glm-5.4) (10 min); [Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171) (abstract only); the [ARC Prize HRM analysis](https://arcprize.org/blog/hrm-analysis).

### (g) N-gram embedding table and residual-stream variants

**What it is.** Two cheap ways to add capacity outside attention and MLP, run as separate experiments. *N-gram embedding*
hashes the last 2 or 3 token ids into a big table and looks up a learned vector: many parameters, almost no FLOPs.
*Residual variants* change how a layer's output joins the stream: hyper-connections (parallel streams mixed by a
constrained matrix; minigpt has them as mHC), Qwen's Gated Residual, and Kimi's Attention Residuals (AttnRes: each layer
reads a learned softmax mixture of all earlier layer outputs).

**Why it matters.** DeepSeek's [Engram](https://arxiv.org/abs/2601.07372) (abstract and method read) beats an iso-parameter, iso-FLOPs MoE at 27B (MMLU
+3.4, BBH +5.0). Qwen3.8-Flash-Next carries 51B of n-gram tables off the accelerator. modded-nanogpt's
bigram hash embedding took a record from 1.748 to 1.655 minutes; nanochat found bigram embeddings helped
at depth 12 but "disappeared entirely" on wall clock at depth 25. Residuals, Qwen3.8 (28 layers, final
training loss, [table 6](https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf)): pre-norm 1.789, full AttnRes 1.762, Gated Residual 1.762. The same report notes mHC
static against dynamic differs by 0.002 in loss but much on benchmarks. [AttnRes](https://arxiv.org/abs/2603.15031) was read in full. No small-scale
replication of AttnRes or mHC was found.

**How it works.** N-gram lookup, a sketch of Engram's method (its equations 1 to 4):

```
h = 0
for i in range(n): h = (h ^ (g[i] * PRIME[i])) % 2**31     # hash of the last n token ids
row = (h * SALT[k]) % n_buckets                            # head k of K hash heads
e = concat over (n, k) of table[n][k][row]                 # retrieved vectors
a = sigmoid(rms(h_t) . rms(W_K e) / sqrt(d))               # gate from the current hidden state
out = a * (W_V e)                                          # added to the residual stream
```

Residual designs, with $R$ the stream, $F$ a sub-layer and $\hat R$ the RMS-normalised stream:

```math
\text{pre-norm: } x_{l+1} = x_l + F(\mathrm{norm}(x_l)) \qquad \text{mHC: } X' = BX + c\odot F(aX),\enspace  B \text{ doubly stochastic}
```

```math
\text{Gated Residual: } x=\tfrac1n\sum_i G_i\odot\hat R_i,\enspace \enspace  R_i \leftarrow R_i + s_i\thinspace F(x),\enspace \enspace  G=\sigma(W_u\thinspace \mathrm{SiLU}(W_d\thinspace \mathrm{vec}\hat R))
```

```math
\text{AttnRes: } h_l = \sum_{i \lt l}\alpha_{i\to l}\thinspace v_i,\qquad \alpha_{i\to l} = \mathrm{softmax}_i\big(w_l^{\top}\mathrm{RMSNorm}(v_i)\big)
```

In AttnRes the $v_i$ are the embedding and each earlier layer's output; $w_l$ is one vector per layer,
initialised to zero so the start is a uniform average. Gated Residual (simplified from equations 30 to 34
of the Qwen3.8 report, 4 branches) drops the stream-mixing matrix, which the report says "adds little".

**What goes wrong.**
- Tables memorise. tiny-Shakespeare overfits within a few hundred steps (README); a big table memorises faster, so this arm needs a far larger corpus than the 50 MB TinyStories slice.
- Hash collisions mix unrelated n-grams; the gate should suppress them and can suppress useful ones too. Rarely hit rows learn slowly: Qwen trains its table with Adam and no weight decay.
- Loss and benchmarks disagree: Qwen's loss falls steadily with table size while accuracy saturates.

**What we will measure in minigpt.** One 12 to 24 layer model, four residual variants: pre-norm with the speedrun scalars
as the cheap baseline, mHC (`--hc-streams 4`), Gated Residual, full AttnRes (cheap at this depth). Separately, a hashed
bigram and trigram table at layer 2, table size swept, against a FLOPs-matched baseline with the table's parameters
declared. Cost (my estimate): about 30 lines for the table, 40 per residual variant.

**Read next.** Qwen3.8 report sections 2.2 and 2.3 ([PDF](https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf), about 20 min); [Engram](https://arxiv.org/abs/2601.07372) (section 2, 15 min); [Attention Residuals](https://arxiv.org/abs/2603.15031) (section 3, 10 min).

### (h) Differential attention as an exploratory comparator

**What it is.** Each attention head computes two softmax attention maps and subtracts one from the other,
scaled by a learned number. The idea: subtraction cancels attention that every token pays to irrelevant
context. Here it is an exploratory comparator: the A/A pair is the negative control, and differential attention is a published method that may really help, so a win is not an error by itself.

**Why it matters.** The [Differential Transformer](https://arxiv.org/abs/2410.05258) (ICLR 2025) reports gains at 3B parameters and 1T tokens (abstract and section 3). The Rudy Labs preprint (single author; read through its [Zenodo record](https://doi.org/10.5281/zenodo.21570478) and source repository, because [the paper's site](https://rudylabs.ai/papers/differential-attention-small-scale/) could not be opened) started both variants from identical weights and data order. At 30M
parameters and 100M tokens the mean paired validation-loss difference was $-0.016\pm0.023$ nats over four reruns (negative: differential attention lower), from $-0.038$ to
$+0.017$, with one sign flip; the original seed-0 difference was $-0.020$. At 162M and 2B tokens, one seed, differential attention had 0.111 nats lower training loss but 0.035
higher validation loss (3.362 against 3.326). The authors say this refutes nothing at the paper's scale. The 30M mean leans slightly towards differential attention, so the preprint does not show a null.

**How it works.** Split the query and key projections into halves $(Q_1,Q_2)$ and $(K_1,K_2)$:

$$\mathrm{DiffAttn}(X) = \Big(\mathrm{softmax}\big(\tfrac{Q_1K_1^{\top}}{\sqrt{d}}\big) - \lambda\thinspace \mathrm{softmax}\big(\tfrac{Q_2K_2^{\top}}{\sqrt{d}}\big)\Big)V$$

$\lambda$ is a learned scalar per layer (the paper re-parametrises it from small vectors and a
depth-dependent constant); each head's output is then normalised and rescaled. Cost: two maps per head,
so either larger $W_Q,W_K$ or half the heads at equal parameters.

**What goes wrong.**
- Convention bugs: the Rudy Labs authors found two against the reference code (an interleaved head-pair split and a RoPE mismatch).
- A one-seed win is easy to find (section 2.2), and so is a one-seed loss. Lower training loss can also be memorisation, as at 162M.
- Matching parameters needs a choice (fewer heads or wider projections) that can decide the result. Fix and record it first.

**What we will measure in minigpt.** The A/A run, the negative control: it gives $s_d$ and should report "no measurable difference"; if it does not, the harness has a false-positive problem and the other arms' wins could not be trusted. Then differential attention at matched
parameters, three paired seeds, as an exploratory comparator with no predicted sign. Cost: about 25 lines.

**Read next.** [Rudy Labs preprint](https://rudylabs.ai/papers/differential-attention-small-scale/) (about 15 min); [Differential Transformer](https://arxiv.org/abs/2410.05258) (abstract, 2 min).

## 4. Summary table

Arm (a) holds two experiments, so nine rows cover eight arms. "Extra" is relative to the baseline at the
same width and depth. The scale in the last column is where the cited sources ran it.

| Arm | Change in one line | Extra parameters or compute | What we measure | Source (scale) |
|---|---|---|---|---|
| a1 Speedrun block × Muon | ReLU², QK-norm, value embeddings, residual scalars, logit cap; Muon against AdamW | vocab × d_model per value embedding; a few scalars; Muon under 2% | Bits per byte, 2 by 2, tuned per cell, 3 paired seeds | [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) (124M), [nanochat](https://github.com/karpathy/nanochat) (depth 8 to 26) |
| a2 Muon stress test | Constant rate at 1, 2, 4 times best; per-head Muon; QK-clip | Small code additions | Loss spikes per 10k steps, max logit, grad-norm p99.9 | [K2](https://arxiv.org/abs/2507.20534), [GLM-5](https://arxiv.org/abs/2602.15763), Qwen3.8 (28-layer MoE) |
| b 3:1 GDN hybrid | Three gated-delta layers per attention layer | Other projection sizes; chunked kernel for speed | Bits per byte; recall beyond train context | Qwen3.8 (25B-A3B), [Olmo Hybrid](https://arxiv.org/abs/2604.03444) (7B) |
| c MoE | Experts, top-k routing, bias balancing | Total about 2× at equal active; routing overhead | Bits per byte at equal active and equal total; tokens/s | DeepSeek V4, Kimi K3; [nanochat log](https://raw.githubusercontent.com/karpathy/nanochat/master/dev/LOG.md) |
| d MDLM | Masked-token loss, no causal mask, iterative sampling | One mask token; $S$ passes to sample | Bits per byte (bound), one epoch and repeated data | [MDLM](https://arxiv.org/abs/2406.07524) (GPT-2 scale), [LLaDA](https://arxiv.org/abs/2502.09992) (8B) |
| e BitNet b1.58 | Ternary weights, 8-bit activations, STE | Fake-quant adds compute; 1.58 bits per weight in principle | Gap to float, share of zeros, size in bits | [BitNet](https://arxiv.org/abs/2402.17764) (2B), [Spectra](https://arxiv.org/abs/2407.12327) (99M to 3.9B) |
| f Looped by continued training | Loop middle layers twice with per-pass gates | Same parameters; about 50% more FLOPs (6 of 12 layers twice) | Bits per byte and multi-step tasks against three controls | [GLM-5.4](https://z.ai/blog/glm-5.4) (1B to 750B) |
| g Residual variants; n-gram table | Pre-norm, mHC, Gated Residual, AttnRes; hashed n-gram lookup | Small for residuals; table can exceed the model | Bits per byte per variant; table-size sweep | Qwen3.8, [AttnRes](https://arxiv.org/abs/2603.15031), [Engram](https://arxiv.org/abs/2601.07372) (27B) |
| h Differential attention | Difference of two softmax maps | Doubled Q, K width or half the heads | Paired difference; A/A run first | [Rudy Labs](https://rudylabs.ai/papers/differential-attention-small-scale/) (30M, 162M); original 3B |

## 5. Self-check

Can you answer these before running anything?

1. Dense and MoE have equal active parameters. Which wins at equal total parameters, and what does minigpt's own TinyStories result say?
2. With three paired seeds, how many standard deviations of the paired difference must an effect be to be detected, and which run measures that spread first?
3. Write the Muon update for one weight matrix. What does QK-clip do to $W_q$ and $W_k$, and why must the stress test run without QK-norm?
4. Why must the looped model be compared with a baseline also trained for the extra steps?
5. What is the MDLM loss for $\alpha_t = 1-t$, and why is its bits per byte only an upper bound?
6. What does the A/A pair do that differential attention cannot, and what role does differential attention have in the plan?

<details>
<summary>Answers</summary>

1. Dense usually wins. minigpt measured MoE 5.0% better at equal active, but "all V4" lost to dense 13.03M at equal total by 0.035 to 0.041.
2. About 3.1 times (80% power, 5% two-sided). The A/A run (baseline against itself, new seeds).
3. $U=G+\mu M$, $O=\mathrm{NS}(U)$, $W\leftarrow(1-\eta\lambda)W-\eta r\sqrt{\max(n,m)}\thinspace O$; Newton–Schulz pushes the singular values of $U$ towards 1. QK-clip multiplies both by $\sqrt{\tau/S_{\max}}$ when the largest logit exceeds $\tau$; QK-norm already bounds logits, so nothing would be left to clip. [INFERENCE]
4. Continued training adds tokens. Without a continued, unlooped baseline the loop is credited for the extra steps.
5. $\mathbb{E}_t\thinspace \mathbb{E}_{x_t}\big[\tfrac1t\sum_{\text{masked}}-\log p_\theta\big]$. It is a negative ELBO, so it is at least the true negative log-likelihood.
6. The A/A pair is the negative control: it measures $s_d$ and must show no difference. Differential attention is an exploratory comparator with published gains at 3B and an unclear sign at small scale, so a win could be a real effect to be confirmed with more seeds, not a false positive by itself.

</details>
