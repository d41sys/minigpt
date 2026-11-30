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
