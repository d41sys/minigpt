# English/Vietnamese mini language model

Status: data preparation and experiment protocol. No training result is claimed here.
The owner chose Vietnamese instead of Chinese. This is from-scratch mini-model training,
not a Qwen fine-tune; the separately approved Qwen3-1.7B download is for the RL-framework run.

## Read first

- [Foundation and evaluation](foundation.md): resume restrictions, fixed-text bits per byte,
  paired uncertainty and run manifests.
- [Data hygiene](data-hygiene.md): exact/near duplicates and verbatim hold-out overlap.
- [Other labs](../study/05-other-labs.md): multilingual capacity and tokenizer tradeoffs.

## Data and rights

| Language | Source | Subset | Terms |
|---|---|---|---|
| English | [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | `sample-10BT`, train | ODC-By 1.0 and Common Crawl terms; underlying website rights still apply |
| Vietnamese | [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | `vie_Latn`, train | Same caveat: database licensing does not license every underlying page |

The default bounded prefix sample requests at most 6,000 documents and retains at most
50 MB of NFC text per language. It is **not a random sample of either full corpus**.
Source IDs, URLs and dumps stay with every document. The acquisition manifest records
checksums, retrieval time, limits and exact-duplicate counts. Keep these files private;
training approval is not approval to redistribute web text or checkpoints.

```bash
uv run python -m minigpt.bilingual --out data/bilingual --documents 6000 --max-mb 50
```

NFC preserves canonically equivalent Vietnamese tone marks. NFKC is only for hygiene
comparison keys, not for model text. Do not rewrite `hoà` to `hòa` or join syllables with
underscores. SHA-256 of NFC text assigns whole documents to train/validation/test at
90/5/5; an exact duplicate cannot cross splits. Near duplicates can: run hygiene against
validation and test references before building training text, and inspect the removal report.

## Protocol to commit before training

- Shared tokenizer: 2,048 byte-BPE tokens, trained **only on training documents**, with equal
  UTF-8 byte budgets per language. One tokenizer for every arm. Verify exact round-trip
  rate and report tokens/1,000 bytes, tokens/1,000 characters, tokens/space-delimited unit,
  and the single-byte-token fraction separately for EN and VI.
- Model: dense decoder, six layers, width 256, eight heads, context 256, tied embedding/head,
  GELU, LayerNorm, learned positions. Record the actual parameter count, not a rounded label.
- Arms: English only; 80/20 EN/VI by source-text bytes, mixed at document boundaries without
  repeating documents to reach the quota. Report the realised byte **and token** fractions;
  a byte fraction is not a token fraction. Both arms use 3,000 steps, global batch 32,
  AdamW, LR 0.001, the same warmup/cosine schedule and dropout 0.1.
- Four paired seeds, 0–3. Select on validation only. Report final-step held-out EN and VI
  bits per byte at the same context/boundary policy, plus unedited fixed-prompt samples.
  Never compare token perplexity between different tokenizers.
- Call a per-language improvement only when every paired seed improves and the mean gap
  exceeds the wider arm's seed range. Otherwise report no measurable difference. Evaluate
  each language separately; do not hide Vietnamese degradation in a pooled score.

The equal-total-token comparison measures the whole mixture tradeoff, not pure interference:
English exposure changes. A dilution control must match the **measured English token count**
in the mixed arm, not assume that 80% by bytes means 80% by tokens. Any later dilution or
sequential-forgetting experiment needs a separately committed protocol.

A 5M-scale web model is not expected to answer factual questions reliably. Generated
Vietnamese arithmetic is a capability floor, not an uncontaminated benchmark by definition:
its templates and number combinations may also occur in web training text. Aya's
[original human annotations](https://huggingface.co/datasets/CohereLabs/aya_dataset)
(Apache-2.0) are a possible later SFT source, not part of this pretraining comparison.

## Run and retain evidence

```bash
uv run python -m minigpt.bilingual_train --data-dir data/bilingual --out runs/en-vi
```

The pipeline cleans training documents against validation/test references, removes
cross-language exact duplicates, trains the shared tokenizer on equal byte budgets,
then runs both arms for each seed. It uses aligned, shuffled training windows and
SDPA; these choices are identical in both arms. `prepared.json` records actual
mixture fractions, tokenizer metrics and artifact checksums. Every seed has a manifest,
best/latest checkpoints and fixed-text EN/VI scores. `summary.json` includes all seed
deltas and the precommitted range-rule verdict, separately per language.

The best checkpoint (`ckpt.pt`) uses the same fixed validation subset for every arm and seed:
equal numbers of nonoverlapping English and Vietnamese windows, spread across each split and
capped at 20 batches total. If one split is shorter, both contribute the shorter count.

Re-running the identical command reuses verified prepared artifacts and completed seed
results, and resumes an interrupted seed from `last.pt`. Changed source commit, data or
settings require a new output directory. An unrelated nonempty output directory is rejected.
Do not inspect test scores to change the protocol or tune a follow-up on that same test.

### Validate a checkpoint without retraining

Every new seed result includes separate English and Vietnamese validation bits per byte
and four fixed prompts decoded both greedily and with fixed-seed top-k sampling. The same
report can be generated from an existing run, using its own tokenizer:

```bash
uv run python -m minigpt.bilingual_eval --run-dir runs/en-vi \
  --checkpoint runs/en-vi/mixed.s0/last.pt --device cuda
```

The command writes JSON to stdout and never reads the test split. Each sample records the
continuation, whether it stopped at EOS, and the fraction of generated token trigrams that
repeat an earlier trigram. Check readability in both languages: lower repetition alone does
not establish coherence. Use validation, not test scores, to choose training or decoding changes.
Use `--max-new-tokens 160` to inspect longer continuations (default: 60). If a sample
reaches the token limit without EOS, generation was capped; whether it ends mid-sentence
must be checked in the text.

### Training-budget comparison

Compare 3,000 and 6,000 steps under balanced checkpoint selection. Train both data arms
at both budgets from scratch on the same prepared corpus, with paired seeds 0–3. Keep the
architecture, tokenizer, learning rate, batch size and precision fixed. Cosine decay spans
the requested steps, so the comparison changes the schedule as well as total tokens.

Use the final checkpoint and report validation bits per byte by arm, language and seed.
Call the longer budget better only when its range is below the shorter range and the
gap exceeds the wider range. Do not use the already-inspected test split to pick a budget.

For each longer-budget seed, also compare the balanced validation-selected `ckpt.pt` with
`last.pt`. Report validation bits per byte, EOS rate and mean repeated-trigram fraction
separately by language and decoding mode. Read the fixed continuations in both languages:
does the text sustain a topic and complete intelligible sentences, or merely avoid loops?
These four reused prompts are qualitative diagnostics, not a held-out capability benchmark.

#### Results on Korea

All 16 runs completed from `0296190`; protocol `b17432f` preceded training. The tokenizer
and both arms' training-token arrays had identical hashes across budgets. The table shows
the four final-checkpoint validation scores in seed order (0–3); lower is better.

| Training arm / validation language | 3,000 steps (bits/byte) | 6,000 steps (bits/byte) | Gap / wider range | Verdict |
|---|---|---|---|---|
| English-only / EN | 1.9274, 1.9244, 1.9245, 1.9465 | 1.8004, 1.8020, 1.8024, 1.7994 | 0.1220 / 0.0220 | Longer is better |
| English-only / VI | 3.7868, 3.7259, 3.5274, 3.9237 | 3.2558, 3.5697, 3.3452, 3.0988 | −0.0424 / 0.4710 | No measurable difference |
| Mixed / EN | 1.9681, 1.9679, 1.9771, 1.9611 | 1.8192, 1.8184, 1.8232, 1.8186 | 0.1379 / 0.0160 | Longer is better |
| Mixed / VI | 1.7549, 1.7547, 1.7607, 1.7524 | 1.6443, 1.6452, 1.6503, 1.6433 | 0.1021 / 0.0083 | Longer is better |

Negative gap means the score ranges overlap. These are validation findings, not new held-out
test claims.

Repetition and mean validation bits per byte at 6,000 steps (eight continuations per
language and decoding mode: two prompts × four seeds):

| Training arm / validation language | Mean bits/byte best / final | Greedy repetition best / final | Sampled repetition best / final |
|---|---|---|---|
| English-only / EN | 1.8060 / 1.8011 | 72.4% / 74.8% | 0.9% / 3.0% |
| English-only / VI | 3.1078 / 3.3174 | 79.5% / 79.1% | 1.5% / 1.9% |
| Mixed / EN | 1.8198 / 1.8198 | 79.7% / 79.7% | 0.2% / 0.2% |
| Mixed / VI | 1.6458 / 1.6458 | 78.0% / 78.0% | 2.6% / 2.6% |

EOS rate was 0/8 in every 6,000-step group. The mixed arm selected the final checkpoint
on all four seeds and generated identical best/final continuations. The English-only arm
selected earlier checkpoints on all four seeds, but its sampled outputs still lost the
topic and its Vietnamese prompts sometimes led into English.

**Better prediction did not make the models reliable writers.** Mixed-model greedy
Vietnamese repetition rose from 61.2% to 78.0% at the longer budget. Sampling broke most
loops but did not make the text consistently intelligible. For example, at 6,000 steps
seed 0 continued “Hà Nội là” with “Nẵng và tỉnh Di Anh.”, then switched to unrelated
phrases. English outputs also drifted: the continuation of “The history of the city”
included “the boy comes in the mattress.” The four prompts are not a fluency
benchmark. A larger or cleaner corpus and a held-out prompt review would test a different
hypothesis from repeating the same corpus for more steps.

[Raw validation scores and continuations](samples/en-vi-budget-validation.json) contain all
24 checkpoint reports.

Acquisition on 2026-11-30, before quality and contamination filtering:

| Language | Train documents | Validation | Test | Train text, decimal MB |
|---|---|---|---|---|
| English | 5,428 | 289 | 283 | 16.64 |
| Vietnamese | 5,421 | 283 | 296 | 36.59 |

NFC changed no retained document; no within-language exact duplicate was found.
These are data-preparation observations, not model-quality results.

## Results (formal run, 2026-11-30)

Source commit `e24cec7`, 3000 steps, batch 32 × 256 tokens, bf16, 5,328,896 parameters, seeds
0–3, one RTX 4090. Scores are test-set bits per byte of the final-step model (`last.pt`);
lower is better. In the mixed arm's training ids, English is 84.9% of tokens (6,325,527 of
7,454,519, excluding end-of-text).

In this historical run, `ckpt.pt` selection covered only English: the first 20 batches from the
concatenated validation stream ended before the Vietnamese split. The scores below use `last.pt`,
not `ckpt.pt`, and are unchanged.

| Seed | English arm, EN | Mixed arm, EN | Δ EN | English arm, VI | Mixed arm, VI | Δ VI |
|---|---|---|---|---|---|---|
| 0 | 1.9693 | 2.0131 | +0.0438 | 3.6782 | 1.7265 | −1.9517 |
| 1 | 1.9690 | 2.0139 | +0.0448 | 3.6141 | 1.7259 | −1.8881 |
| 2 | 1.9665 | 2.0232 | +0.0566 | 3.4423 | 1.7328 | −1.7095 |
| 3 | 1.9898 | 2.0023 | +0.0125 | 3.7966 | 1.7236 | −2.0730 |
| Mean Δ | | | +0.0394 | | | −1.9056 |

Verdict under the rule committed above (every paired seed moves the same way and the mean gap
exceeds the wider arm's seed range):

- **Vietnamese: mixed is better.** Every seed improves; mean gap 1.906 bits per byte against a
  wider seed range of 0.354.
- **English: mixed is worse.** Every seed is worse; mean gap 0.039 against a wider seed range
  of 0.023.

Cross-check with the stricter range rule used elsewhere in this repo (arm ranges must not
overlap and the gap between them must exceed the wider range): Vietnamese still passes (gap
1.710 > 0.354). English does **not**: the ranges do not overlap, but the gap is 0.0125
(1.9898 to 2.0023), below the wider range 0.0232. Under that rule the English cost is not a
measurable difference; seed 3 drives this.

[INFERENCE] The English cost matches the smaller English share of the mixed arm's training
tokens (about 85%); this run has no dilution control, so it cannot separate dilution from
interference. The English-only arm's Vietnamese scores spread widely (3.44–3.80) because the
language is unseen in training.

### Fixed-prompt samples

Deviation from the protocol: the samples were generated after the scores above were read, and
the four prompts were chosen then, not committed before the run. They were not picked by
looking at outputs, and nothing was rerun or edited. Decoding is greedy (`top_k=1`), 60 new
tokens, from every `last.pt`. All 32 samples are in
[samples/en-vi-formal.jsonl](samples/en-vi-formal.jsonl). Seed 0, unedited but cut short with
`…` (newlines shown as `⏎`; full text in the file):

| Prompt | English-only arm | Mixed arm |
|---|---|---|
| The history of the city | The history of the city of the city.⏎The city of the city is the city of the city of the city, … | The history of the city of the city of the city of the city of the city.⏎The city of … |
| In this article, we | In this article, we have a lot of the lot of the lots of the lots of … | In this article, we have a bigger, and we have a bigger.⏎They are a bigger, but we are not a bigger, … |
| Hà Nội là | Hà Nội làkes, and the main maintaintains of the maintaintaining of … | Hà Nội là một số tiền bán hàng, các nhà hàng, các nhà hàng, các nhà hàng, … |
| Trong bài viết này, chúng tôi | Trong bài viết này, chúng tôi đề, and the market is a market of the market.⏎… | Trong bài viết này, chúng tôi có thể làm việc làm việc làm việc làm việc … |

In seed 0 both arms loop under greedy decoding, the English-only model switches to English
after a Vietnamese prompt, and the mixed model continues in Vietnamese. Samples are qualitative
and carry no verdict.
