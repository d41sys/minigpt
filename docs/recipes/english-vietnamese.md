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

Re-running the identical command reuses verified prepared artifacts and completed seed
results, and resumes an interrupted seed from `last.pt`. Changed source commit, data or
settings require a new output directory. An unrelated nonempty output directory is rejected.
Do not inspect test scores to change the protocol or tune a follow-up on that same test.

Acquisition on 2026-11-30, before quality and contamination filtering:

| Language | Train documents | Validation | Test | Train text, decimal MB |
|---|---|---|---|---|
| English | 5,428 | 289 | 283 | 16.64 |
| Vietnamese | 5,421 | 283 | 296 | 36.59 |

NFC changed no retained document; no within-language exact duplicate was found.
These are data-preparation observations, not model-quality results.
