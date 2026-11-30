# Protocol: architecture zoo at about 20M parameters

Written before any seed of any arm below is trained. No result is in this file. It fixes budgets,
learning-rate search, noise floor, seeds and decision rule. The commit that adds it is recorded in every
run's results JSON; a run without that hash does not count. Changing a rule after the first seed needs a
new dated section that says what changed and why, and never touches the rows already run.

Background and sources: [`../study/02-architectures.md`](../study/02-architectures.md). Statistics:
[`../study/01-foundation.md`](../study/01-foundation.md). Same pre-registration style as
[`../protocol-pretrain-regularization.md`](../protocol-pretrain-regularization.md).

## 1. What is held equal

| Quantity | Rule |
|---|---|
| Total parameters | 20M within 5% of the arm's own baseline, counted with `count_parameters` (tied head once), embeddings included. The arm table says how each arm is brought to this. |
| Tokens | One fixed budget for every run and arm: `steps x grad_accum x batch x context` = 1.0B (the study's planning figure). It is set once in the run sheet before the first seed and not changed per arm. |
| Data, tokenizer, context | One tokenizer, one train split, one val half (learning-rate search and nothing else) and one test half (the decision). Same windows for every arm at a given seed. |
| Schedule | Cosine to 0.1 of the peak, warmup `steps / 20`, grad clip 1.0, AdamW decay 0.1, dropout 0, bf16. Peak LR is the only per-arm knob (section 2). |
| Model scored | The final-step model, not a best-val checkpoint (`--final`): the budget is fixed, so there is nothing to select. |
| Metric | Bits per byte on the test half (`pretrain-eval` convention), per seed. Diffusion reports its NELBO bound, labelled as a bound. |
| Seed | Fixes init, data order and eval windows for every arm at that seed. |

Reported beside every loss: total and active parameters, estimated FLOPs per token, tokens per second,
peak memory, wall-clock, commit hash, config. Tokens per second of the pure-PyTorch gated-delta loop,
the fake-quantised layers and the toy MoE say nothing about what a kernel would do; they are recorded,
not used to rank.

### Parameter and FLOP formulas (estimates, nothing measured)

With $d$ = `d_model`, $L$ layers, $V$ vocabulary, $T$ context, $H$ heads, $d_{kv}$ = kv heads times head
dimension, biases and norms ignored (they add about $13d$ per layer):

- Dense block, GELU or ReLU² MLP ($d_{ff}=4d$): $4d^2 + 8d^2 = 12d^2$; with GQA the attention part is
  $2d^2 + 2d\,d_{kv}$. SwiGLU with $d_{ff}\approx 8d/3$: also $12d^2$.
- Gated-delta layer: $5d^2 + 2dH$ against $4d^2$ for dense attention, so the 3:1 hybrid has about
  $3L/4 \cdot d^2$ more parameters than the dense model and must be shrunk (section 3).
- Differential attention layer: same matrices as dense plus $4\,d/H$ lambda parameters and an RMSNorm of width
  $2d/H$ (half the heads, two maps each).
- Speedrun block extras: value embeddings $\min(3,\lceil L/2\rceil)\cdot V\,d_{kv}$ (tables shared by layer
  $j$ and layer $L-1-j$) plus 2 scalars per layer; residual scalars $2\times$ executed layers; ReLU² and
  QK-norm add none.
- Loop: parameters $+K(d+1)$ for $K$ gates; extra layer-passes $(K-1)(e-s)$ per token, a fraction
  $(K-1)(e-s)/L$ of the block FLOPs.
- N-gram table: $2\cdot\text{buckets}\cdot d$ parameters, a gather, about no FLOPs.
- Gated residual with $n$ streams: $2\,(n d H' + 2nH' + 2n)$ per layer, $H'=\max(d/8, 8)$. Attention
  residual: $d$ per module, $L+1$ modules.
- Fake quantisation: parameters unchanged; ideal size $\log_2 3\approx1.585$ bits per ternary weight, 4 or 8
  for int4 or int8 (`quantization.quant_stats`); runtime is higher than float.
- Training FLOPs per token $\approx 6N_{\text{active}} + 6LTd$ (Kaplan et al., textbook; the attention term is
  not halved for the causal mask).

## 2. Learning rate, noise floor, seeds

1. **Learning-rate grid, per arm.** Seed 100 (used nowhere else), val half only. Three rates: half, one and
   two times the baseline's starting rate (AdamW arms start from the baseline's rate; Muon arms from the same
   number, since Muon reuses it with the 0.18 update scale). If the best is at an edge, extend the grid one
   step that way and repeat until the best is interior. The chosen rate is then fixed for all later seeds.
   Each arm and optimizer cell gets its own grid; the baseline gets one too.
2. **A/A first.** The baseline against itself on four seed pairs, `(0,100)`, `(1,101)`, `(2,102)`, `(3,103)`
   at its tuned rate (8 runs): arm and control differ in seed only. One extra pair with the same seed twice
   measures hardware non-determinism. This gives $s_d$ (standard deviation of the paired difference). Because
   the two copies use different seeds, $s_d$ includes init and data-order noise that a same-seed paired
   comparison partly shares, so using it is conservative for additive arms. The minimum detectable effect
   for the four-seed design is $\mathrm{MDE}_4 = \frac{t_{0.975,3}+t_{0.80,3}}{\sqrt4}\,s_d = 2.08\,s_d$.
   An arm is not judged before the A/A is in.
3. **Exploratory stage, 3 paired seeds** (seeds 0, 1, 2). Each arm at its tuned rate against the baseline at the
   same seeds. Three seeds cannot reach 5% (smallest two-sided value $2/\binom63 = 0.10$), so this stage
   only decides which arms get stage 4 and is labelled exploratory in every table. Nothing is adopted here.
4. **Adoption stage, 4 paired seeds** (seeds 10, 11, 12, 13, new). Arms whose three exploratory differences
   share a sign, plus the control arms. An arm is called measurably different only if all three hold:
   (a) the four paired differences have one sign; (b) the 4-seed bits-per-byte ranges of arm and baseline
   do not overlap (the repo's range rule; all four beating all four has probability 1/70 per side, so 1/35
   two-sided, under no difference); (c) $|\overline{d}| > \mathrm{MDE}_4$ from the A/A. Otherwise the row
   reads "no measurable difference at this MDE". With about ten arms the rule is not
   multiplicity-corrected, and "adopted" means "worth a larger-scale check", not a general claim.
5. Differential attention may beat the baseline; that is a finding to report, not proof the harness is
   broken. The true null is the A/A pair.

## 3. Arms: flags, budget match, extra controls

Common baseline "modern block": `--norm rmsnorm --pos-encoding rope --mlp-type swiglu --depth D` with `D`
chosen so the count is 20M (the `--depth` preset gives $d=64D$, $L=D$, heads of 64; explicit
`--d-model`, `--num-layers`, `--num-heads` and `--d-ff` override it). The exact dimensions are written into
the run sheet from a `count_parameters` script before seed 100 runs; no loss is looked at first.

| Arm | Flags added to the baseline | Brought to 20M by | Extra controls |
|---|---|---|---|
| Speedrun x Muon (2x2) | cells: base or `--mlp-type relu2 --qk-norm --value-embeddings --residual-scalars --logit-softcap 15`, crossed with AdamW or `--optimizer muon` | Value-embedding tables are declared and counted; if they push the speedrun cell above +5%, shrink `--d-ff` of that cell and say so. | Leave-one-out over the five tricks only if the bundle beats $\mathrm{MDE}_4$. LR tuned in every cell. |
| Muon stress | plain block (no QK-norm), `--optimizer muon`, `--constant-lr`; variants: Muon, `+ --muon-per-head`, `+ --muon-per-head --qk-clip 100` | identical models | Constant LR at 1, 2 and 4 times each variant's best LR. Log loss-spike count (step above the 201-step rolling median by more than 0.1) and the largest attention logit per step (`train(log_max_logit=True)`). If the maximum never nears 100 at any LR, the clip arm equals per-head Muon; then one more arm with `--qk-clip 30` is added and labelled exploratory. Gradient-norm p99.9 is not logged by `train` and is out of this change. |
| 3:1 gated-delta hybrid | `--attn-type gdn` | Shrink `--d-ff` (or width) until within 5% of the baseline; the 3 GDN layers carry $d^2$ more each. | Pure-PyTorch loop: no speed claim. A recall test at several times the training context does not exist yet and is not claimed. |
| Differential attention | `--attn-type differential` | same matrices as dense | A/A is the null; this arm is a second comparator. |
| Looped, by continued training | 12-layer-equivalent baseline trained to the budget, then each continuation for the same extra tokens: `pretrain --init ckpt --loop-count 2 --loop-start s --loop-end e` (middle block of layers, e.g. layers 4 to 9 of 12) | $+K(d+1)$ parameters | (i) baseline continued unchanged for the same steps (extra tokens); (ii) baseline continued for $\times(L+(K-1)(e-s))/L$ steps (equal FLOPs); (iii) the loop. Gates start at 0.9975 on pass 0 and 0.0025 on later passes, so the start is close to, not exactly, the baseline; the loss at the first step of each is logged. LR re-warms. An unshared deeper model needs a layer-duplication helper that is not part of this change. |
| BitNet b1.58 / int8 / int4 | `--weight-quant ternary --activation-bits 8`, `int8`, `int4` | parameters unchanged | Report the gap to the float baseline, zero share and ideal bits. QAT only; no speed or memory claim. |
| Residual variants | pre-norm with `--residual-scalars` (cheap baseline), `--hc-streams 4` (mHC), `--residual-type gated --hc-streams 4`, `--residual-type attnres` | declared per formulas above | A 12 to 24 layer model; gated residual is not combined with quantisation or loops (rejected). |
| N-gram table | `--ngram-buckets N --ngram-layer 1`, N swept | table parameters declared (a separate row, not the 20M match) | FLOPs-matched baseline with the same total parameters as the table arm. Needs a corpus much larger than a 50 MB slice or it memorises. |
| Masked diffusion | bidirectional model (`causal=False`) trained with the diffusion loss | same dimensions | At one epoch and with repeated data; bits per byte is an upper bound. Sampling steps are reported with every sample-quality number. |

## 4. Validation of the harness

Flags that cannot work together are errors, not silently ignored: GDN or differential attention with
QK-norm, QK-clip, value embeddings or per-head Muon; QK-clip with QK-norm (RMS-normalised queries ignore the
weight scale, so the clip would do nothing); loops with MoE or multi-stream residuals; gated residual with
quantisation; `loop_start` or `ngram_layer` without their switch; `--no-causal` outside diffusion;
`muon_per_head` without `--optimizer muon`. A continued-init run may change only the loop, QK-clip,
per-head, softcap, quantisation, value-embedding, residual-scalar and n-gram fields; anything else exits.

## 5. Limitations known in advance

- 20M parameters and 1B tokens: nothing here is evidence at 1B parameters or more.
- The 3:1 hybrid, the loop and the quantised layers run as plain PyTorch; wall-clock is not a result.
- AttnRes and the gated residual are simplified readings of the Kimi and Qwen reports, not their code.
- Value-embedding tables follow modded-nanogpt's layer sharing, not the speedrun's training schedule.
- Seeds fix init, order and eval windows; GPU non-determinism is measured once (section 2, step 2), not removed.
