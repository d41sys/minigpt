# Protocol: batched generation and MTP speculative decoding

Written before any measurement. No result is in this file: it defines what the code in
`src/minigpt/inference.py` computes and how it is to be benchmarked. Anything quoted later must come
from a run that records the commit hash, device, dtype and the exact arguments below.

## 1. What exists

| Function | What it does |
|---|---|
| `generate_batch(model, prompts, max_new_tokens, *, pad_id, eos_id=None, temperature=1.0, top_k=None, seed=None)` | Variable-length prompts in one left-padded batch with a KV cache. Returns `BatchResult(sequences, stats)`. |
| `generate_speculative(model, prompt, max_new_tokens, *, eos_id=None, temperature=1.0, top_k=None, seed=None, depth=None)` | One prompt, drafted by the model's own `mtp` heads, verified by one target forward per round. Returns `SpeculativeResult(sequence, stats)`. |
| `benchmark_batches(model, prompts, *, max_new_tokens, pad_id, batch_sizes=(1, 8, 32), temperature=0.0, top_k=None, seed=0, warmup=1, repeats=3)` | `BenchRow` per batch size: TTFT, decode tokens/s, prefill tokens/s, end-to-end tokens/s. |
| `benchmark_speculative(model, prompt, max_new_tokens, *, temperature=0.0, top_k=None, seed=0, depth=None, repeats=3)` | Plain `generate` against `generate_speculative` at the same generated-token budget. |
| `verify_draft`, `residual_distribution`, `sampling_probs` | The pieces the tests pin down exactly. |

Model side (`src/minigpt/model.py`): `CausalSelfAttention`, `TransformerBlock`, `GPTModel.hidden_states`
and `GPTModel.forward` take optional `attention_mask` (B, cached + T) bool, `True` = real key, and
`position_ids` (B, T) long. `MTPModule.forward(h, emb, cache=None)` takes an optional dense K/V cache.
All default to `None`: the unpadded fast path, the state dict and checkpoint loading are unchanged.

## 2. Padded batches

- Rows are left-padded; a pad key is never attended; each row's positions count its own real tokens
  (learned `wpe` row or RoPE angle), so a row's tokens equal `GPTModel.generate` on that prompt alone.
  A pad query attends to itself so its softmax is finite; no real token ever reads it.
- Prompts are not regrouped by length, and the output rows hold the original prompt plus the generated
  tokens up to and including the row's first EOS: no pads. `pad_id` is only filler and may also occur in
  prompts.
- Context rollover matches `generate`: once any live row has more than `context_length` tokens the batch
  recomputes every live row's last `context_length` tokens each step, with no cache (`stats.recomputes`).
  Finished rows are all padding and do not trigger it.
- Supported: dense attention with MHA/GQA, learned or RoPE, every residual form (plain, mHC, gated,
  attnres), MoE, looped layers (one cache per pass). Rejected with `ValueError`: `csa`, `gdn`,
  `differential` attention (their caches are not padding-aware) and n-gram embeddings (they hash
  neighbouring ids, so pads would change them).

### Definitions (`BatchStats`)

| Field | Meaning |
|---|---|
| `prompt_tokens` | Real prompt tokens, pads excluded. |
| `prefill_columns` | Positions the prefill forward processed, pads included (batch x longest window). |
| `generated_tokens` | Tokens emitted across rows, an EOS included, pads never. |
| `first_step_tokens` | Of those, the ones sampled from the prefill forward (one per row). |
| `ttft_seconds` | Call start to the first tokens on the host, device synchronised (CUDA `synchronize`, MPS `synchronize`). |
| `decode_tokens_per_second` | (`generated_tokens` - `first_step_tokens`) / (`total_seconds` - `ttft_seconds`). Rollover recomputes are inside it. |
| `prefill_tokens_per_second` | `prompt_tokens` / `ttft_seconds`: real tokens only. |
| `end_to_end_tokens_per_second` (`BenchRow`) | (`prompt_tokens` + `generated_tokens`) / `total_seconds`. |

### Benchmark protocol

Fixed prompt pool of at least 32 prompts of mixed length (the real chat/eval prompts, not random ids),
`batch_sizes=(1, 8, 32)` (row i of a batch is `prompts[i % len(prompts)]`), no EOS so every row generates
exactly `max_new_tokens`, greedy, one warm-up call per size, median of `repeats >= 5`. The device is idle
or its other load is logged; the shared Korea GPU is noisy, so record `nvidia-smi` before each size.
Report `padded_prompt_tokens / prompt_tokens` beside every throughput: a batch of mixed lengths spends
that share of its prefill on pads.

```python
from minigpt.inference import benchmark_batches

rows = benchmark_batches(model, prompts, max_new_tokens=128, pad_id=0, repeats=5)
```

## 3. Speculative decoding

Round, for newest committed token $x_n$ (not yet in the target cache), with $\text{depth} = k$ heads:

1. Head 1 reads the target's hidden state at position $n-1$ and the embedding of $x_n$ and gives the
   draft distribution $q_1$ for $x_{n+1}$; head $d$ reads head $d-1$'s output and the embedding of the
   previous draft ($\texttt{GPTModel.\_aux\_losses}$ is the training-time definition). Each head's block
   attends over its own earlier positions through its K/V cache, so a draft sees the causal prefix it saw in
   training. Draft $y_d \sim q_d$ with the same temperature and top-k as the target.
2. One target forward over $[x_n, y_1, \dots, y_k]$ gives $p_1 \dots p_{k+1}$.
3. Draft $y_i$ is accepted with probability $\min(1, p_i(y_i)/q_i(y_i))$. On the first rejection a token
   is drawn from $\max(p_i - q_i, 0)$ normalised and the round ends; if all $k$ are accepted one more token
   is drawn from $p_{k+1}$. Output marginals are exactly the target's (tested by exact decomposition
   $q\min(1,p/q) + \text{reject}\cdot\text{residual} = p$ and by marginal frequencies over all paths of
   a controlled model). If $\max(p-q,0)$ is identically zero then $p=q$, rejection has probability 0, and
   the draft is kept (no arbitrary fallback token).
4. The target K/V is trimmed to the accepted prefix; head caches only ever keep committed positions.

Greedy (`temperature <= 0`) uses one-hot $p$ and $q$: accept iff the draft is the target's argmax, so the
tokens equal ordinary greedy `generate`, at every context boundary. Block verification is only used while
the verify chunk fits in `context_length`; once the window would slide, steps are ordinary target steps
(`plain_steps`) with `generate`'s crop-and-recompute rule, because a sliding window changes every position.

Limits (all rejected or counted, none hidden): one prompt per call (rows would accept different numbers of
tokens; ragged caches are not implemented); dense attention; no n-gram embedding; the model must have
`mtp_depth > 0`; head $d$ needs $d-1$ earlier positions, so the first rounds draft fewer tokens.

### Definitions (`SpeculativeStats`)

The first token and every correction or bonus token come from the target. They are `target_tokens`, never
`accepted`: `generated_tokens == accepted + target_tokens` and, without EOS,
`generated_tokens == target_forwards + accepted`.

| Field | Meaning |
|---|---|
| `drafted` | Tokens the MTP heads proposed. |
| `accepted` / `rejected` | Proposals kept / replaced. Proposals after a round's first rejection are never judged. |
| `acceptance_rate` | `accepted / drafted`; `None` if nothing was drafted. |
| `judged_acceptance_rate` | `accepted / (accepted + rejected)`. |
| `tokens_per_target_forward` | `generated_tokens / target_forwards`. |
| `draft_forwards` | MTP-module calls, catch-up over committed tokens included. |

### Why pretrained heads, and what is not assumed

The heads are the only drafter. A checkpoint trained with `mtp_depth = 0` has none and is rejected; there
is no random or second downloaded draft model. Heads trained with weight `mtp_weight` next to the LM loss
may predict well or poorly at this scale; heads at random init propose tokens unrelated to the target, so
acceptance is near the chance level and the loop is slower than plain decoding while still returning the
exact target distribution. Whether any minigpt checkpoint's heads give a speedup is not known until
measured, and a faster decode is not assumed anywhere in the code.

### Benchmark protocol

Matched generated-token budget: both sides generate exactly `max_new_tokens` (no EOS), same prompt, same
temperature/top-k, seed set for both; time is synchronised wall-clock around the whole call, so it includes
every catch-up, draft and verify forward and the trim. The ratio is computed from the two measured medians:

```python
from minigpt.inference import benchmark_speculative

res = benchmark_speculative(model, prompt, 128, temperature=0.0, repeats=5)
res.plain_seconds, res.speculative_seconds, res.plain_over_speculative, res.stats
```

Grid: prompt lengths $\{16, 128, 512\}$ clipped to the context, `depth` $\in \{1, \dots, \texttt{mtp\_depth}\}$,
temperature $\{0, 0.7\}$, three prompts per cell. For every cell record `acceptance_rate`,
`judged_acceptance_rate`, `tokens_per_target_forward`, `draft_forwards`, `plain_steps` and, at temperature
0, `tokens_match` (must be true; a false is a bug, not a result). A speedup is reported only for cells where
`plain_over_speculative` exceeds 1 by more than the spread of the repeats; a tiny model on a GPU is
launch-bound, so the ratio there says little about larger models. One cell is one configuration: do not
average across prompt lengths or depths into a single headline number.

## 4. Tests

`tests/test_minigpt_inference.py`: padded-vs-unpadded logits and per-row generation for learned, RoPE,
GQA/modern, SDPA, mHC/gated, attnres, loop and MoE models; context rollover; keys outgrowing the context
after a long row finishes; early EOS; rejected configurations; the exact accept/resample decomposition,
zero-residual edge, greedy equality with `generate` at every context boundary, marginal frequencies of
speculative samples against the target's exact distribution (temperature and top-k), the MTP block cache
against its training forward, and the benchmark accounting.

## 5. Measurement run (#80): protocol, written before any measurement

Issue [#80](https://github.com/d41sys/minigpt/issues/80). This section fixes what is run on the
Korea server and how it is read. The results follow in section 6; this text is not edited after the
first measurement.

**Model.** One TinyStories model with multi-token-prediction heads, trained for this measurement:
the 8-layer, `d_model` 256, 8-head, context-256 modern-block configuration of
[`looped-transformer.md`](looped-transformer.md) (4000 steps, batch 32, lr 1e-3, dropout 0.1, seed 0,
bf16, `--final`) with `--mtp-depth 3` (`mtp_weight` 0.3, the default), scored by the final-step
`last.pt`. One model, one seed: every number below is a single measurement of that model, not a
seed range. Its held-out loss from the training log is reported next to the numbers.

**The draft is the model's own MTP heads.** The code has no separate smaller draft model; adding one
is outside this issue, so "a smaller draft" is not measured and nothing is claimed about one.

**Prompts.** The first 16, 64 or 128 tokens of the held-out stories of the leaderboard's fixed text
(`data/heldout_tinystories.txt`, never trained on), 64 stories cycling through the three lengths. The
speculative grid uses three prompts per cell; the batched benchmark uses all 64, row `i` of a batch
being prompt `i mod 64`. Every row generates exactly 128 new tokens (no EOS).

**What runs** (`docs/recipes/inference_bench.py`): `benchmark_batches` at batch 1, 8, 32 (greedy,
warm-up 1, median of 5); `benchmark_speculative` for prompt length {16, 64, 128} x depth {1, 2, 3}
x temperature {0, 0.7} x 3 prompts (warm-up 1, median of 5). The whole script is run three times
in a row on the same idle-checked card (`nvidia-smi` before each), because one invocation has no
estimate of its own spread; the three invocations are three measurements of one model, not three
models.

**Rules, fixed now.**

1. Correctness. Every temperature-0 cell of every invocation must have `tokens_match` true. A false
   is a bug: it is reported as such, the run is not averaged over, and no speedup is claimed. The
   exact-match test at temperature 0 against greedy `generate` also exists in
   `tests/test_minigpt_inference.py` and is run on the Korea CPU for this commit.
2. Throughput against batch size. Report, per batch size, TTFT, decode tokens per second, prefill
   tokens per second and end-to-end tokens per second as the median over the three invocations with
   the min-max, and the pad share of the prefill. No verdict is attached: one model, shared card.
3. Speculative speed-up. For a (prompt length, depth, temperature) cell take its 3 prompts x 3
   invocations = 9 ratios `plain_over_speculative`. The cell is "faster" only if all nine exceed
   1.05, "slower" only if all nine are below 0.95, otherwise "no measurable speed difference". No
   average over cells is a headline number.
4. Acceptance. Report per cell `acceptance_rate`, `judged_acceptance_rate`, the mean accepted draft
   length per verification round (`accepted / verify_forwards`) and `tokens_per_target_forward`,
   as the median over the nine with the min-max. The issue's reference figure (GLM-5.2's 4.56 to
   5.47 accepted tokens) is a 700B-class model with trained heads: this toy comparison is for the
   mechanism, and a figure far below it is not a failure.
5. Failures. A crash or out-of-memory is reported with the command; the grid is not shrunk after
   seeing results.

Throughput numbers of a tiny model on a shared GPU are launch-bound. [INFERENCE] The speculative
loop may be slower than plain decoding here because every round adds a draft forward, a verify
forward and a cache trim; if it is, that is the result.

```bash
minigpt pretrain --name mtp-base --corpus tinystories --steps 4000 --batch-size 32 \
  --context-length 256 --d-model 256 --num-layers 8 --num-heads 8 --lr 1e-3 --dropout 0.1 \
  --seed 0 --dtype bf16 --final --norm rmsnorm --pos-encoding rope --mlp-type swiglu \
  --mtp-depth 3
for i in 1 2 3; do
  python docs/recipes/inference_bench.py runs/mtp-base/last.pt data/heldout_tinystories.txt \
    runs/inference/bench$i.json
done
```

## 6. Results (#80)

Measured on the Korea server, one RTX 4090 (GPU 1, shared), 2026-12-02, with the code of protocol
commit `eb162f07272b9a3d5d65c84479bdfcb9e0da8fcc` (`src/minigpt/inference.py` on `main` at that
commit; `inference_bench.py` unchanged). The model is the one of section 5: 9.52M parameters
(the 8-layer base plus three MTP blocks), seed 0, final-step `last.pt` (sha256 `c5b5c304...`),
bits per byte 0.8405 on the leaderboard's fixed text (`inference-mtp-score.json`; the MTP-free
8-layer model of the same recipe is 0.8455, one model each, no seed range, no claim). Training took
257 s. The tables are produced by [`inference_summary.py`](inference_summary.py) from the three raw
invocations [`results/inference-bench1.json`](results/inference-bench1.json),
`-bench2.json`, `-bench3.json`. All 81 temperature-0 cells have `tokens_match` true.

**Deviation: the card was not idle.** The protocol says to run on an idle-checked card. `nvidia-smi`
before each invocation showed another user's job on the same GPU for the first two (99% and 97%
utilisation, 11.6 GB) and none for the third (7%, 11 MiB). The invocations were not repeated or
dropped after seeing this; the rules below were applied to all three, as written.

### Correctness

Every temperature-0 cell of every invocation reports `tokens_match` true: 81 of 81 (3 depths x 3
prompt lengths x 3 prompts x 3 invocations). The output equals ordinary greedy `generate`.

### Throughput against batch size (rule 2)

128 new tokens per row, greedy, 64-prompt pool of 16, 64 and 128 tokens. Median over the three
invocations (min-max). `Pad share` is padded prefill columns over real prompt tokens, so 1.90 means
that 47% of the prefill of a batch of 32 mixed-length prompts is padding.

| Batch | Pad share | TTFT s | Decode tok/s | Prefill tok/s | End-to-end tok/s |
|---|---|---|---|---|---|
| 1 | 1.00 | 0.0184 (0.0083-0.0185) | 53.7 (52.7-117.8) | 869 (866-1926) | 60.5 (59.3-132.5) |
| 8 | 2.06 | 0.0168 (0.0087-0.0192) | 427 (419-945) | 29,470 (25,900-57,050) | 634 (621-1401) |
| 32 | 1.90 | 0.0208 (0.0094-0.0208) | 1727 (1641-3672) | 104,000 (103,800-229,300) | 2636 (2505-5605) |

The min-max is wide because the third invocation, on the idle card, is about 2.2 times faster than
the first two on every row (decode tokens per second at batch 1, 8, 32: invocation 1: 53, 419, 1641;
2: 54, 427, 1727; 3: 118, 944, 3672). No verdict is attached, as fixed. Within an invocation, decode
throughput rises about 8 times from batch 1 to 8 and about 32 times from 1 to 32. [INFERENCE] The
batch-1 decode of this 9.5M-parameter model is launch-bound, so extra rows are nearly free; the
batch-32 gain does not carry over to a larger model.

### Speculative decoding (rules 3 and 4)

Plain `generate` against `generate_speculative` with the model's own three MTP heads, 128 new tokens,
median of 5 repeats per call, three prompts per cell, three invocations: nine ratios per cell
(`plain_over_speculative`, above 1 means speculative is faster). Acceptance columns are the median
over the nine (min-max).

| Prompt | Depth | Temp | Ratio plain/spec | Verdict | Accept | Judged accept | Accepted per round | Tokens per target forward | Plain steps |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 1 | 0 | 0.7781 (0.7473-1.537) (n=9) | no measurable difference | 0.8806 (0.8676-0.9242) | 0.8806 (0.8676-0.9242) | 0.8806 (0.8676-0.9242) | 1.855 (1.855-1.91) | 0 (0-1) |
| 16 | 1 | 0.7 | 1.469 (0.7338-1.67) (n=9) | no measurable difference | 0.8806 (0.8406-0.9242) | 0.8806 (0.8406-0.9242) | 0.8806 (0.8406-0.9242) | 1.855 (1.829-1.91) | 0 (0-1) |
| 16 | 2 | 0 | 1.577 (0.8657-1.593) (n=9) | no measurable difference | 0.8041 (0.7959-0.8125) | 0.8571 (0.8571-0.8764) | 1.592 (1.592-1.625) | 2.56 (2.56-2.56) | 0 (0-1) |
| 16 | 2 | 0.7 | 1.469 (0.7699-1.633) (n=9) | no measurable difference | 0.7857 (0.7048-0.8041) | 0.8462 (0.8132-0.8571) | 1.571 (1.396-1.592) | 2.51 (2.37-2.56) | 0 (0-1) |
| 16 | 3 | 0 | 1.59 (0.8672-1.714) (n=9) | no measurable difference | 0.7719 (0.7373-0.8108) | 0.88 (0.8529-0.8911) | 2.316 (2.175-2.432) | 3.2 (3.122-3.368) | 0 (0-1) |
| 16 | 3 | 0.7 | 1.603 (0.8319-1.683) (n=9) | no measurable difference | 0.7565 (0.7436-0.8018) | 0.87 (0.87-0.899) | 2.231 (2.231-2.405) | 3.122 (3.122-3.282) | 1 (1-1) |
| 64 | 1 | 0 | 1.475 (0.8782-1.548) (n=9) | no measurable difference | 0.8676 (0.8529-0.8676) | 0.8676 (0.8529-0.8676) | 0.8676 (0.8529-0.8676) | 1.855 (1.829-1.855) | 0 (0-1) |
| 64 | 1 | 0.7 | 1.408 (0.8012-1.477) (n=9) | no measurable difference | 0.8261 (0.7639-0.8529) | 0.8261 (0.7639-0.8529) | 0.8261 (0.7639-0.8529) | 1.803 (1.753-1.829) | 1 (0-1) |
| 64 | 2 | 0 | 1.551 (0.8614-1.678) (n=9) | no measurable difference | 0.8602 (0.77-0.8696) | 0.9091 (0.837-0.9091) | 1.702 (1.54-1.739) | 2.667 (2.51-2.667) | 0 (0-1) |
| 64 | 2 | 0.7 | 1.486 (0.7911-1.631) (n=9) | no measurable difference | 0.7857 (0.7115-0.8404) | 0.8556 (0.7957-0.908) | 1.571 (1.423-1.681) | 2.51 (2.37-2.612) | 1 (1-1) |
| 64 | 3 | 0 | 1.623 (0.8796-1.677) (n=9) | no measurable difference | 0.7876 (0.7521-0.7946) | 0.89 (0.8713-0.9082) | 2.342 (2.256-2.342) | 3.282 (3.2-3.282) | 0 (0-0) |
| 64 | 3 | 0.7 | 1.581 (0.8135-1.647) (n=9) | no measurable difference | 0.7436 (0.7311-0.7521) | 0.8529 (0.8462-0.8529) | 2.231 (2.175-2.256) | 3.122 (3.122-3.2) | 0 (0-1) |
| 128 | 1 | 0 | 1.374 (0.795-1.446) (n=9) | no measurable difference | 0.7887 (0.726-0.8) | 0.7887 (0.726-0.8) | 0.7887 (0.726-0.8) | 1.778 (1.707-1.778) | 1 (0-1) |
| 128 | 1 | 0.7 | 1.474 (0.8373-1.528) (n=9) | no measurable difference | 0.8955 (0.8406-0.9091) | 0.8955 (0.8406-0.9091) | 0.8955 (0.8406-0.9091) | 1.882 (1.829-1.882) | 0 (0-1) |
| 128 | 2 | 0 | 1.497 (0.8091-1.587) (n=9) | no measurable difference | 0.7525 (0.7115-0.7938) | 0.8261 (0.7957-0.8652) | 1.49 (1.423-1.571) | 2.462 (2.37-2.51) | 1 (0-1) |
| 128 | 2 | 0.7 | 1.599 (0.6305-1.634) (n=9) | no measurable difference | 0.8211 (0.8125-0.8316) | 0.8571 (0.8571-0.8876) | 1.625 (1.625-1.646) | 2.56 (2.56-2.612) | 1 (0-1) |
| 128 | 3 | 0 | 1.426 (0.6288-1.54) (n=9) | no measurable difference | 0.6434 (0.6212-0.7025) | 0.8137 (0.7961-0.8173) | 1.93 (1.864-2.073) | 2.844 (2.783-2.977) | 1 (1-1) |
| 128 | 3 | 0.7 | 1.444 (0.596-1.717) (n=9) | no measurable difference | 0.7586 (0.6336-0.8333) | 0.8627 (0.7905-0.8824) | 2.256 (1.886-2.432) | 3.2 (2.844-3.368) | 0 (0-0) |


By rule 3 **every one of the 18 cells is "no measurable speed difference"**: in every cell at least
one of the nine ratios is below 1.05 (for the first invocation the ratios are 0.63 to 0.94, below
1). The pre-registered result is therefore that no speed-up is established.

Acceptance (rule 4): with depth 1 the heads' proposal is accepted 73% to 92% of the time (medians); with depth
3 the mean accepted draft length per verification round is 1.9 to 2.3 (2.8 to 3.4 target-model
tokens per target forward), against the 4.56 to 5.47 reported for GLM-5.2's trained heads. The
`plain_steps` column counts steps the loop took without a draft because the verify chunk would not
fit in the context (0 or 1 of the 128 here). Acceptance does not fall monotonically with depth: the
per-position rate falls from depth 1 to depth 3 (0.88 to 0.77 at 16 tokens of prompt, greedy), while
the accepted length per round rises from 0.88 to 2.3.

### Post hoc: the three invocations differ, and that explains the null

The following is read from the same files after seeing the verdicts above; it adds no verdict. The
median ratio over the three prompts, per invocation:

| Prompt | Depth | Temp | Ratio, invocation 1 | Ratio, invocation 2 | Ratio, invocation 3 |
|---|---|---|---|---|---|
| 16 | 1 | 0 | 0.78 | 0.76 | 1.49 |
| 16 | 1 | 0.7 | 0.76 | 1.47 | 1.50 |
| 16 | 2 | 0 | 0.87 | 1.58 | 1.59 |
| 16 | 2 | 0.7 | 0.82 | 1.58 | 1.56 |
| 16 | 3 | 0 | 0.89 | 1.63 | 1.64 |
| 16 | 3 | 0.7 | 0.83 | 1.60 | 1.61 |
| 64 | 1 | 0 | 0.89 | 1.49 | 1.49 |
| 64 | 1 | 0.7 | 0.83 | 1.46 | 1.46 |
| 64 | 2 | 0 | 0.94 | 1.66 | 1.66 |
| 64 | 2 | 0.7 | 0.85 | 1.56 | 1.55 |
| 64 | 3 | 0 | 0.91 | 1.68 | 1.66 |
| 64 | 3 | 0.7 | 0.83 | 1.60 | 1.61 |
| 128 | 1 | 0 | 0.83 | 1.43 | 1.42 |
| 128 | 1 | 0.7 | 0.89 | 1.52 | 1.47 |
| 128 | 2 | 0 | 0.84 | 1.54 | 1.53 |
| 128 | 2 | 0.7 | 0.85 | 1.60 | 1.63 |
| 128 | 3 | 0 | 0.63 | 1.44 | 1.47 |
| 128 | 3 | 0.7 | 0.69 | 1.63 | 1.68 |


In invocation 1 (shared card, 99% utilisation by the other job) every cell is below 1 (0.63 to 0.94).
In invocation 2 (shared card, 97%) and invocation 3 (idle) every cell is 1.42 to 1.68 except one
cell of invocation 2 (16 tokens, depth 1, greedy: 0.76). The first invocation's plain decode ran at
the same 53 tokens per second as the second, so the difference is in the speculative side:
[INFERENCE] the speculative loop issues several small kernels per round and a competing process on
the card delays it unevenly; nothing here was measured to confirm that. What the data support: on
this model the speculative loop was 1.4 to 1.7 times faster in two of three invocations and slower
in the third, so the pre-registered rule, which needs all nine, does not call it faster, and a
repeat on a card nobody else uses is the experiment that would settle it. The speed-ups are those
of a 9.5M-parameter model whose plain step is launch-bound; [INFERENCE] they say little about a
larger model, where one target forward costs much more than a head.

### Limits

One model, one seed, one GPU, three invocations of the same script (not three models). The pool of
prompts is TinyStories, the heads are trained at 0.3 weight next to the language loss for 4,000
steps, and no separate smaller draft model was tried. No claim is made about speculative decoding
at scale.
