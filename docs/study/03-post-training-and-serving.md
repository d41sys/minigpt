# Study 3: post-training and serving

This page covers the seven Track 3 items of the [roadmap](../roadmap.md): a sandboxed coding RL
environment, RL that survives stale data, distillation after sequential RL stages, quantization,
batched and speculative decoding, one run on a named RL framework, and one upstream pull request.
Each topic follows one shape. The "will measure" parts are plans; the only minigpt numbers quoted
come from the README and `docs/recipes/`.

**Reading time:** about 35 minutes. **You can skip this if** you can already explain the
importance ratio in GRPO, the accept/reject rule of speculative decoding and the
straight-through estimator without looking them up.

A sentence with a link is what that source says; "abstract only" means the research notes record
only the abstract. A sentence without a link is textbook knowledge. "Plan" marks what minigpt has not
done. Lab numbers are theirs at their scale, not predictions for a 20M-parameter model. A **rollout**
is one completion sampled from the model. An **advantage** says how much better a rollout was than
its group's average. A **verifier** is a program that checks an output and returns a pass or a score.
Paired statistics, used by every plan below, are in [01-foundation.md](01-foundation.md).

## 1. RL environments for coding

**What it is.** An RL environment for code has four parts: a task (a specification and visible
examples), a sandbox (a locked-down process that runs the model's code), a verifier (a program that
runs hidden tests and reports pass or fail) and a reward (a number from that report, usually paid
once at the end of the episode). The sandbox exists because the model's output is untrusted code and
the training machine executes it.

**Why it matters.** Anthropic's Code RL posting (2026-06-11) asks for "Experience with
virtualization and sandboxed code execution environments"
([A15](https://job-boards.greenhouse.io/anthropic/jobs/5254364008)). Of 46 Anthropic and OpenAI
postings read, 8 name RL environments and 5 name sandboxing (`JdFrontierLabs.md`, hand tallies).
Qwen3.8-Max scores with a "Universal Reward System" of execution checks, rubric adjudication and
agentic inspection ([blog](https://qwen.ai/blog?id=qwen3.8), 3 Aug 2026, lines 1 to 300 read).

**How it works.** The repo has the loop shape already. In `src/minigpt/tools.py` the policy writes
`<call>12+7</call>`, generation pauses, the environment appends `<out>19</out>` and generation
resumes. Observation tokens are flagged in `keeps` and removed from every loss term. A coding
environment swaps three pieces and keeps the rest:

| Piece | Calculator loop today | Coding environment (plan) |
|---|---|---|
| Tool | `calculator()`, a regular expression run in-process | a sandbox that runs submitted code under limits |
| Verifier | `correct()`: the answer string equals the truth | hidden unit tests in a fresh sandbox |
| Reward | answer 1.0 + 0.1 format − 0.02 per call − 0.2 if unfinished | fraction of hidden tests passed + format − call cost |

```text
episode(policy, task):
    text = task.prompt
    for turn in 1..MAX_CALLS:
        completion = policy.generate(text)              # policy tokens: inside the loss
        code = extract_code(completion)
        if code is None: break
        result = sandbox.run(code, cpu=2s, memory=256MB, network=off, writable=tmpdir)
        text += completion + observation(result)        # observation tokens: loss mask 0
    reward = hidden_tests(task, last_code)              # separate sandbox, read-only tests
```

**What goes wrong.**

- *Escape and exhaustion.* An infinite loop, a fork bomb, a huge allocation or a write outside the
  temp directory. Needs time and memory limits, no network and a throw-away directory; never `exec`
  model output inside the trainer.
- *Test tampering.* If tests are writable files the policy can edit them; if the verifier reads
  stdout the program can print "PASSED". Guard: hidden, read-only tests, run outside the sandbox.
- *Special-casing.* Code that returns the expected value for each visible example passes visible
  tests and fails hidden ones. Guard: watch the gap between visible and hidden pass rates, as the
  repo's `hack-demo` watches proxy against true reward.
- *A broken task gives no signal.* When every rollout in a group scores the same, the advantage is
  zero. In `tool-rl.md`, GRPO from the no-tool model (0.01 accuracy) had 75% to 100% of groups with
  equal rewards. Anthropic's agent-eval guidance treats 0% pass@100 as a sign of a broken task and
  asks for reference solutions ([9 Jan 2026](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)).

Labs describe two kinds of guard. GLM-5.2 runs a rule filter, then an LLM judge, in front of tool
calls ([blog](https://z.ai/blog/glm-5.2), 16 Jun 2026). OpenAI says flagged RL samples keep their
reward and monitoring runs asynchronously ([29 Oct 2026](https://openai.com/index/how-we-detect-frontier-model-misalignment);
the paper behind it, [2503.11926](https://arxiv.org/abs/2503.11926), was a snippet only).

**What we will measure in minigpt.** Plan: tiny synthetic coding tasks from templates, a subprocess
sandbox with the limits above, and two verifiers: a strict one with hidden read-only tests and a
hackable one with visible writable tests. Report held-out pass rate before and after GRPO on the
strict verifier, and the hack rate (visible pass without hidden pass) under the hackable one, with
the verdict rule written first, as in `tool-rl.md`. The existing `hack-demo` found a hack from a
weak SFT base (hack rate 0.077 to 0.197) and none from a strong one (0.003 to 0.002).

**Read next.** [`../recipes/tool-rl.md`](../recipes/tool-rl.md), the loop being extended (15
minutes); [Anthropic on agent evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents).

## 2. Off-policy robustness in policy-gradient RL

**What it is.** GRPO samples a group of completions from the current policy, turns rewards into
advantages and updates. Data is **off-policy** when it came from a policy other than the one being
updated. That happens when one batch feeds several optimizer steps, and in asynchronous RL, where
the trainer runs while rollouts are generated, so a rollout is older than the weights that use it
(**staleness**). The **importance ratio** is the probability the current policy gives a token divided
by the probability the sampling policy gave it. Clipping or masking stops tokens with an extreme
ratio from dominating the update.

**Why it matters.** DAPO (ByteDance Seed) bundles four changes to GRPO: Clip-Higher, Dynamic
Sampling, a token-level loss and overlong reward shaping
([arXiv 2503.14476](https://arxiv.org/abs/2503.14476), Mar 2025; abstract, sections 1 to 3.2 and Table 1 read). Its AIME24 ablation
on Qwen2.5-32B steps from 30 (naive GRPO) to 36 (overlong filtering), 38 (Clip-Higher), 41 (soft overlong punishment), 42 (token-level loss) and 50 (Dynamic Sampling), at 32B. GLM-5 handles
staleness with "direct double-sided importance-sampling masking" and filters samples from stale
policy versions ([arXiv 2602.15763](https://arxiv.org/abs/2602.15763), 17 Feb 2026, §3.6 and §4.1).
The notes list asynchronous agent RL as convergent across GLM-5, Kimi K3, MiniMax and Qwen3.8.

**How it works.** With ratio $\rho_t$ and advantage $A$, the per-token loss is

```math
\ell_t = -\min\big(\rho_t A,\ \mathrm{clip}(\rho_t,\ 1-\epsilon_{\mathrm{low}},\ 1+\epsilon_{\mathrm{high}})\thinspace A\big),
\qquad \rho_t = \frac{\pi_\theta(y_t \mid x, y_{\lt t})}{\pi_{\mathrm{old}}(y_t \mid x, y_{\lt t})}
```

GRPO uses one $\epsilon$ for both sides. The four DAPO changes map onto existing flags:

| DAPO change | What it does | minigpt flag |
|---|---|---|
| Clip-Higher | $\epsilon_{\mathrm{high}}$ = 0.28, $\epsilon_{\mathrm{low}}$ stays 0.2 | `--clip-eps-high 0.28` |
| Dynamic Sampling | drop groups with all-equal rewards, resample until the batch is full | `--fill-batch` |
| Token-level loss | sum over all tokens of the batch, divided by the token count | `--loss-agg token-mean` |
| Overlong shaping | soft penalty over the last tokens before the length cap | `--overlong-cache N` |

Arithmetic from the formula: one clipped update can raise a token's probability to at most
$p(1+\epsilon_{\mathrm{high}})$, so a token at $p = 0.01$ can reach 0.0120 with $\epsilon$ = 0.2 and
0.0128 with 0.28. DAPO's entropy-collapse motivation was not read in the notes; check the paper. For
stale data the ratio must be taken against the policy that produced the rollout, and tokens outside a
band on both sides are masked; the notes give only the phrase "double-sided masking", so the exact
rule is in the paper, not here.

*Why the ratio only matters with more than one update per batch.* In `grpo_step`
(`src/minigpt/grpo.py`) the old log-probabilities are recomputed by the trainer, dropout off, before
the first inner step, and the docstring says the ratio starts at exactly 1 for an on-policy sampler
(`--lag 0`, temperature 1). With the default `--mu 1` there is one step, so then the ratio is 1 for
the whole run, the clip never fires and the
gradient is the advantage times the gradient of the log-probability: REINFORCE with a group
baseline. `rl-losses.md` ran its loss variants at `--mu 4` for that reason. Two consequences. The
recomputed log-probabilities describe the current policy, not a lagged sampler, so a staleness
experiment must store the sampler's log-probabilities with the tokens. And a clip means something
only when the policy moves: at lr 5e-5 and `--mu 4`, the CISPO cap sweep logged a clip share of
0.003 at the published cap (seed 0 only) and 0.0006 or less at the larger caps.

**What goes wrong.**

- *The ratio is always 1, or always noise.* Variants that differ only in their clip then behave
  identically. The third-party minimind Discussion
  [#848](https://github.com/jingyaogong/minimind/discussions/848) (2026-09-07, read) reports the ratio
  bit-exactly 1 in that repo's default torch rollout, and the PPO clip firing on 75.5% of tokens
  with dropout 0.1, from noise alone.
- *Stale data without correction.* The update pushes on tokens the current policy has moved away
  from. A band that is too tight discards most of the batch; one too loose lets old data in.
- *Dynamic Sampling costs rollouts.* In the README, `--fill-batch` hit its 4-round cap at every late
  step because 97% of groups were all-correct: four times the rollouts for the same result.

**What we will measure in minigpt.** Plan, three parts. (1) The ratio check: a test that the ratio
is exactly 1 at the first inner step and differs at `--mu 2`, with the clip share logged in every
run. (2) A lag sweep: the sampler lags the trainer by $k$ optimizer steps, $k$ in 0, 2 and 8, reward
with and without double-sided masking. (3) Clip-Higher 0.28 against 0.2, tracking accuracy and policy
entropy (not logged by `grpo` today). The repo's DAPO bundle at `--mu 4` showed no measurable
difference from GRPO at `--mu 4` over four seeds, and one cell varies by about 0.2 at 3 digits from
the seed alone, so an effect must exceed that spread.

**Read next.** The method section of [DAPO](https://arxiv.org/abs/2503.14476) (20 minutes);
[GLM-5](https://arxiv.org/abs/2602.15763) §3.6 and §4.1; [`../recipes/rl-losses.md`](../recipes/rl-losses.md).

## 3. Cross-stage on-policy distillation

**What it is.** Labs often run RL in sequence: reasoning, then agents, then general chat. Each stage
can damage the earlier ones. This is **catastrophic forgetting**: skill on old tasks falls after
training on new ones. Cross-stage on-policy distillation repairs it at the end. The student samples
its own completions and, at each token, is pulled toward the checkpoint from the stage that was best
at that kind of prompt. "On-policy" means the student's own samples decide where the teacher is
consulted.

**Why it matters.** GLM-5 runs RL on reasoning, agents and general tasks in turn and ends with
on-policy cross-stage distillation whose advantage is
$\mathrm{sg}[\log \pi_{\mathrm{teacher}} - \log \pi_{\mathrm{train}}]$
([arXiv 2602.15763](https://arxiv.org/abs/2602.15763), §3.5). Zhipu's Chinese page says it
"effectively overcomes catastrophic forgetting" (跨阶段在线蒸馏…有效克服了灾难性遗忘,
[zhipuai.cn](https://www.zhipuai.cn/zh/research/153), 21 Feb 2026; translation from the notes). Kimi
K3 trains nine experts and merges them by multi-teacher on-policy distillation
([arXiv 2607.24653](https://arxiv.org/abs/2607.24653), 27 Jul 2026). Qwen3 reports that distillation
from advanced teachers "significantly outperforms reinforcement learning in performance and training
efficiency" for small models ([arXiv 2505.09388](https://arxiv.org/abs/2505.09388), §1).

**How it works.** minigpt's `opd` minimises, at every completion position of the student's own
sample, the full-vocabulary reverse KL (`src/minigpt/opd.py`, `docs/algorithms.md` row D1):

$$\mathcal{L} = \sum_{v} p_s(v)\thinspace \big[\log p_s(v) - \log p_t(v)\big]$$

with $p_s$ and $p_t$ the student and teacher next-token distributions on the same prefix. GLM-5's
sampled-token form is minigpt's `--estimator token`. Multi-teacher `opd` already routes each prompt
to a teacher with `--teacher OP=PATH`, weighting teachers by their share of the batch's completion
tokens. Cross-stage distillation is that routing with stage snapshots as the teachers:

```text
stage1 = RL(sft_model, tasks_A)            # good at A
stage2 = RL(stage1,    tasks_B)            # good at B, may have forgotten A
student = stage2
repeat:
    y = student.sample(mixture of tasks_A and tasks_B)
    teacher = stage1 if prompt in A else stage2
    update(student, KL(student || teacher) over every token of y)
```

**What goes wrong.**

- *Estimator and learning rate are confounded.* In the repo's E4 run the token estimator used lr
  1e-4 and the full estimator 3e-4, so the arms differ in two ways.
- *Capacity.* The student must hold both skills; a domain with short completions gets fewer tokens
  in the weighted mean.
- *A small signal.* In E4 forgetting showed at 1 digit only, and n = 50 tasks gives about plus or
  minus 0.07. A teacher that never learned its domain distils nothing, so check each snapshot first.

**What we will measure in minigpt.** `docs/recipes/consolidation.md` (E4) ran a first version: `+`
accuracy at 1 digit fell from 0.84 to 0.46 after the `-` stage; full-vocabulary distillation did not
recover it (0.56 and 0.36 on two seeds); the token estimator reached 0.72 on both seeds but lowered
`-` from 0.62 to 0.48 and 0.44. The RL stages had one seed. Plan: repeat with the learning rate
matched across estimators, four seeds, paired per-task differences, and one control that mixes some
`+` tasks into stage 2 (replay). Report `+` accuracy before stage 2, after stage 2 and after
distillation.

**Read next.** [`../recipes/consolidation.md`](../recipes/consolidation.md) section E4 (5 minutes);
[GLM-5](https://arxiv.org/abs/2602.15763) §3.5;
[Thinking Machines, "On-policy distillation"](https://thinkingmachines.ai/blog/on-policy-distillation/).

## 4. Quantization

**What it is.** Quantization stores weights, and sometimes activations, with fewer bits. **int8**
uses 8-bit integers (255 symmetric levels), **int4** 4-bit integers (15 symmetric levels), and
**ternary** three values, −1, 0 and +1 (about 1.58 bits). A group of weights shares a
floating-point **scale** that maps integers back to real values. **Post-training quantization
(PTQ)** rounds a finished model. **Quantization-aware training (QAT)** trains while simulating the
rounding, so the weights adapt to it.

**Why it matters.** Kimi K3 runs SFT with QAT from the start, with MXFP4 weights and MXFP8
activations ([arXiv 2607.24653](https://arxiv.org/abs/2607.24653), §4.1). Gemma 3 fine-tunes about
5,000 steps with the non-quantized checkpoint's probabilities as targets, for int4, block-int4 and
fp8 ([arXiv 2503.19786](https://arxiv.org/abs/2503.19786), §2.3). ERNIE 4.5's FP8 QAT cut fine-tuning
of the 300B model from 96 to 16 GPUs
([release notes](https://github.com/PaddlePaddle/ERNIE/releases/tag/ernie-4.5)). Quantization appears
in 8 of the 43 big-tech postings (42 read in full, 1 partly; hand tally).

**How it works.** For one row $w$ of a weight matrix (per-channel scaling: one scale per output
feature) and $b$ bits, let $q_{\max} = 2^{b-1} - 1$:

$$s = \frac{\max_j \lvert w_j \rvert}{q_{\max}}, \qquad
\hat w = s \cdot \mathrm{clip}\big(\mathrm{round}(w / s),\ -q_{\max},\ q_{\max}\big)$$

PTQ replaces $w$ by $\hat w$ once. QAT keeps full-precision master weights, uses $\hat w$ in the
forward pass ("fake quantization") and sends gradients to $w$. Rounding has zero gradient almost
everywhere, so the **straight-through estimator (STE)** treats it as the identity inside the clip
range:

$$\frac{\partial \hat w}{\partial w} \approx \mathbb{1}\big[\thinspace \lvert w / s \rvert \le q_{\max}\thinspace \big]$$

With the max-abs scale nothing falls outside the range, so the gradient passes unchanged; the
indicator matters when the scale is clipped or learned. Ternary uses $q_{\max} = 1$ and the mean
absolute weight as $s$ ([page 2](02-architectures.md) covers BitNet b1.58). Sizes follow from the bit
widths: 20M parameters take 40 MB in bf16, 20 MB in int8, 10 MB in int4 and about 4 MB as ternary.

**What goes wrong.**

- *Outliers set the scale.* One large weight in a row sets $s$ and pushes the rest toward zero.
  Per-channel or per-block scales help (a 32-weight block with an fp16 scale costs 0.5 bits per
  weight); activations are harder than weights.
- *Sensitive layers.* Embeddings, the tied output head, layer norms and attention logits often need
  more bits; uniform quantization hides which layer hurts.
- *No speed from fake quantization.* It runs in float and adds operations; a real speed-up needs
  low-bit kernels, which this plan will not write. QAT on text that overlaps the test half also
  flatters the result.

**What we will measure in minigpt.** `src/minigpt` has no quantization code today. Plan: take one
trained model from the Track 2 leaderboard, apply per-channel int8 and int4 by PTQ, then QAT with the
full-precision model's probabilities as targets (as Gemma 3 does). Report bits per byte on the test
half (printed by `pretrain-eval`; it compares models whatever the tokenizer), the size from the bit
width, and the share of the PTQ gap that QAT recovers. The saving is storage, not speed.

**Read next.** [Gemma 3 report](https://arxiv.org/abs/2503.19786) §2.3; [Jacob et al. 2018](https://arxiv.org/abs/1712.05877)
(the standard fake-quant reference: it trains with simulated quantization using uint8 weights and activations, an affine scale and zero point per array and moving-average activation ranges; it does not name the straight-through estimator, and the symmetric per-channel scale above is a simpler variant).

## 5. Batched inference and speculative decoding

**What it is.** Generation has two phases. **Prefill** runs the whole prompt through the model once.
**Decode** then produces one token per step. The **KV cache** keeps each layer's keys and values for
past tokens, so a decode step costs work proportional to the length so far instead of re-running the
prefix. Batching generates for many sequences at once. **Speculative decoding** lets a cheap
**draft** model propose several tokens and the **target** model check them in one pass, with an
accept/reject rule that leaves the output distribution unchanged.

**Why it matters.** GLM-5.2 trains its multi-token-prediction (MTP) head and reports mean accepted length rising from 4.56 to 5.47
in steps: 5.10 with IndexShare and KV sharing, 5.29 with rejection sampling, 5.47 with an end-to-end total-variation loss
([blog](https://z.ai/blog/glm-5.2), 16 Jun 2026). Gemma 4 describes a small MTP drafter that attends
to the main model's KV cache ([arXiv 2607.02770](https://arxiv.org/abs/2607.02770), §2.6). Inference
engines (vLLM, SGLang) appear in 11 of the 43 big-tech postings and 5 of 34 Chinese postings (`JdBigTech.md`).

**How it works.** *Batches.* minigpt's `generate` keeps a per-layer cache, and `sample_batch` in
`reason.py` generates many completions in one call, but its docstring requires prompts of one length.
Different lengths need **padding** and an **attention mask**: left-pad so each row's last real token
sits at the right edge, give each row its own position ids and mask the pad keys. *Static batching*
wastes work: a finished row holds its slot until the longest row ends. **Continuous batching** swaps a
finished sequence for a waiting one at every decode step, which needs per-sequence cache bookkeeping.
vLLM introduced PagedAttention, which stores the KV cache in fixed-size, non-contiguous blocks to avoid fragmentation and allow sharing
([paper](https://arxiv.org/abs/2309.06180), read; continuous batching itself comes from Orca, which that paper compares against). SGLang adds prefix reuse, which that paper does not cover.

*Speculative decoding.* The draft proposes $k$ tokens with distribution $q$; the target scores all $k$
positions in one pass and gives $p$. For each drafted token $x$ in order:

$$\text{accept with probability } \min\Big(1,\ \frac{p(x)}{q(x)}\Big); \quad
\text{on rejection, sample from } \frac{\max(0,\ p - q)}{\sum_{x'} \max(0,\ p(x') - q(x'))}$$

If all $k$ are accepted, one more token is sampled from the target for free. *Why the target's
distribution is kept.* Let $Z = \sum_{x'} \min(p(x'), q(x'))$, the chance that a draft token is
accepted. The chance of emitting $x$ is the chance it was proposed and accepted, $\min(p(x), q(x))$,
plus the chance of a rejection, $1 - Z$, times the residual's mass at $x$:

$$\min(p(x), q(x)) + (1 - Z)\thinspace \frac{\max(0,\ p(x) - q(x))}{1 - Z} = \min(p(x), q(x)) + \max(0,\ p(x) - q(x)) = p(x)$$

because the residual's normaliser $\sum_{x'} \max(0, p - q)$ equals $1 - Z$. With greedy decoding the
rule is: accept while the draft token equals the target's argmax. If each token is accepted with
probability $\alpha$, one target pass yields $(1 - \alpha^{k+1}) / (1 - \alpha)$ tokens on average
([Leviathan et al.](https://arxiv.org/abs/2211.17192), 2022; algorithm, theorems and proof read; they report 2 to 3 times acceleration on T5-XXL). An **MTP
head** is an extra module trained to predict tokens two, three, … steps ahead; as the draft it needs
no second model. minigpt trains MTP with `--mtp-depth`, but the `generate` docstring says "MTP is
training-only".

**What goes wrong.**

- *Weak drafts slow things down.* Low acceptance spends target passes on rejected tokens.
- *The distribution is not preserved.* Typical bugs: sampling the residual from the wrong
  distribution, applying temperature or top-k to $q$ but not $p$, or rolling the KV cache back
  wrongly after a rejection. Test: greedy speculative output must equal plain greedy output.
- *Padding bugs and no speed-up.* Wrong position ids or an unmasked pad key change the logits of
  short rows. On a 20M model decoding may be limited by launch overhead, not memory bandwidth, so
  accepted length is the device-independent number and wall-clock may not follow.

**What we will measure in minigpt.** Plan: a batched `generate` with left padding and a
continuous-batching scheduler in plain PyTorch, then a speculative loop that uses the trained MTP
head as the draft. Report mean accepted length (greedy and rejection sampling), tokens per second
against plain decoding, and the greedy-equality test. Engine-level speed is out of scope.

**Read next.** [Leviathan et al.](https://arxiv.org/abs/2211.17192) (30 minutes);
[vLLM paper](https://arxiv.org/abs/2309.06180); the [GLM-5.2 blog](https://z.ai/blog/glm-5.2).

## 6. RL frameworks: verl, slime, OpenRLHF

**What it is.** An RL framework for LLMs couples a **trainer**, which updates the model with sharded
training (FSDP or Megatron, see page 1), and an **inference engine** (vLLM or SGLang) that generates
rollouts quickly. The hard part is moving weights from trainer to engine after each update and
keeping both busy. **Ray** is a Python library that places programs on many machines.

**Why it matters.** Postings name them. Moonshot's RL role asks for a background in "well-known RL
framework teams such as verl, roll, slime" (业界知名RL框架团队（如verl、roll、slime等）, translation
from the notes); an Nvidia posting lists "VeRL, Slime, SkyRL, OpenRLHF" (N2, `JdBigTech.md`). verl
appears in 3 of the 34 Chinese postings read (`CnJobs.md`, hand tally). Snapshot of 2026-11-30 (stars
from the GitHub API that day): verl 24,412; OpenRLHF 10,191; slime 8,893.

What each couples, as the READMEs read on 2026-11-30 describe them:

| Framework | Trainer | Inference engine | Notes |
|---|---|---|---|
| [verl](https://github.com/verl-project/verl) | FSDP, FSDP2 or Megatron | vLLM, SGLang or Hugging Face | HybridFlow dataflow, 3D-HybridEngine ([arXiv 2409.19256](https://arxiv.org/abs/2409.19256), abstract only: 1.53 to 20.57 times throughput) |
| [slime](https://github.com/THUDM/slime) | Megatron | SGLang | README: behind GLM-4.5 to GLM-5.3; GLM-5's paper uses it for asynchronous agent RL |
| [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | DeepSpeed ZeRO-3 | vLLM | Ray-based; asynchronous training (`--train.async_enable`) and agent RL (`--train.agent_func_path`); its README now recommends NVIDIA's Molt for new work |

A third-party walkthrough of verl's source ([part 6](https://swordlidev.github.io/blog/verl-06-rl-algorithms/),
2026-04-01, first 300 lines read) says an algorithm there is an advantage estimator plus a policy
loss, and that Dr. GRPO is a flag turning off standard-deviation normalisation. minigpt's
[`algorithms.md`](../algorithms.md) is the same idea with one flag of `grpo` per slot. A first run
needs prompts with a checkable answer, a reward function, an algorithm, and a split of GPUs between
training and generation. A Datawhale author wrote that the tight coupling of verl, Slime and Areal
kept them from starting (现有框架…高耦合的工程代码，让我迟迟没有动手,
[agentic-rl-lab](https://datawhalechina.github.io/agentic-rl-lab/), README read). Expect the first day
to go to environment and configuration, not algorithms.

**What goes wrong.**

- *Version mismatches.* The libraries pin torch, CUDA and engine versions that may not match the
  server image.
- *Weight sync.* A stale engine silently turns the run into the off-policy case of topic 2.
- *Memory and reward bugs.* A configuration that fits on paper runs out of memory at the first
  step; a reward that never fires gives all-equal groups and a flat curve.

**What we will measure in minigpt.** Plan: one short GRPO run with verl or slime on a small open
model, on prompts with a checkable answer. Log reward, KL, response length, tokens per second and
peak memory, and write down every setup step. This needs a downloaded model of about 0.5B to 1B+
parameters, which the roadmap lists as an open decision: **ask the owner before downloading.**

**Read next.** The [verl](https://github.com/verl-project/verl) README and the
[HybridFlow abstract](https://arxiv.org/abs/2409.19256) (5 minutes); the
[slime](https://github.com/THUDM/slime) README; the walkthrough above (third party).

## 7. Upstream contributions

**What it is.** An upstream contribution is a change to someone else's open-source project that the
maintainers accept: a bug fix, a test, a documentation correction or a small feature. The planned
item is one pull request, and "merged or not" is the measurement.

**Why it matters.** Some postings accept open-source work where others want publications. A
Microsoft Research India posting reads "…or through impactful open-source contributions" (M2,
`JdBigTech.md`); 8 of the 43 big-tech postings mention open-source contributions, and 17 ask for
publications. An Anthropic pretraining posting lists "Contributed to open-source LLM frameworks
(e.g., open_lm, llm-foundry, mesh-transformer-jax)" (A2, 2025-09-30).

**How it works.** The candidates the research found, as read on 2026-11-30; look again before
starting. Steps for any of them, from general practice: read the contribution guide and any rule on
AI-assisted changes, comment on the issue first, write the smallest change with a test. Opening the
pull request is the owner's action.

| Candidate | What it is | Date | State | Note |
|---|---|---|---|---|
| [lm-eval #1558](https://github.com/EleutherAI/lm-evaluation-harness/issues/1558) | defer dataset download (small refactor) | 2024-03-11 | open, labelled "good first issue" | three comments; one contributor wrote "I have started looking into this" on 2024-05-21, the last comment is 2024-09-09; best candidate in `GithubSurvey.md` |
| [minimind #620](https://github.com/jingyaogong/minimind/issues/620) | "help wanted: teaching a model 2-digit arithmetic" | 2026-01-07 | open, 20 comments | only title and counts were read; fits minigpt's arithmetic stack |
| [minimind Discussion #848](https://github.com/jingyaogong/minimind/discussions/848) | add a GRPO inner-update loop or a README note, because the ratio is exactly 1 | 2026-09-07 | open, 1 comment | third-party report; same defect as the ratio check in topic 2 |

**What goes wrong.**

- *Taken in practice.* A "good first issue" may have an unannounced pull request; the survey lists
  nine issues that looked open and were not.
- *Too large or unreproducible.* Prefer a documentation note or a one-function fix with a test, and
  reproduce on the current main branch first. Write the description yourself.

**What we will measure in minigpt.** Plan: one pull request to the candidate that needs the least
new knowledge. For #848 the evidence would be minigpt's own ratio test from topic 2. Report the link
and the outcome (merged, closed or open) with dates. If none of the three is open when work starts,
the survey's other open items (litgpt #1822, axolotl #3998) are the fallback.

**Read next.** The issue you pick (5 minutes), then the contribution guide of that project.

## Self-check: can you answer these before running?

1. In `grpo` with `--mu 1`, `--lag 0` and temperature 1, what is the importance ratio, and what does the loss reduce to?
2. Why must a lagged-sampler experiment store log-probabilities with the rollouts?
3. Name two ways a coding policy can fool a verifier, and one guard for each.
4. Why report bits per byte rather than loss per token for quantized models?
5. What does the straight-through estimator assume?
6. State the accept rule of speculative decoding and say why the output distribution does not change.
7. What does a framework like verl couple, and why does stale weight sync matter?

<details>
<summary>Answers</summary>

1. Exactly 1 on every token when the sampler is the current policy at temperature 1 (`--lag 0`),
   because the old log-probabilities come from the same weights before the
   single update; the loss is advantage times log-probability gradient (REINFORCE with a group baseline).
2. The trainer recomputes them from the current weights, so they describe the current policy.
3. Editing or reading the tests (hidden, read-only tests); special-casing visible examples (score
   hidden tests and compare visible against hidden pass rate).
4. Loss per token depends on the tokenizer; bits per byte does not.
5. That the rounding's gradient is the identity inside the clip range.
6. Accept the draft token with probability $\min(1, p/q)$; on rejection sample from the normalised
   $\max(0, p - q)$. The two cases add up to $p$ for every token.
7. A trainer and an inference engine, and the weight transfer between them; stale weights make
   rollouts off-policy with no visible error.

</details>
