# Data hygiene: quality filter, dedup and contamination check

`minigpt data-clean` cleans a JSONL text corpus and writes a provenance report
(`src/minigpt/hygiene.py`, tests in `tests/test_minigpt_hygiene.py`). This page documents
the mechanism that is implemented and, under [Results](#results-chat-mix-run), its run on the
chat-model mix (share removed per filter, overlap with four benchmarks, a planted-leak recall
check) and a four-seed retrain of a 5M model on the filtered mix (no measurable difference).
Background: [study 01-foundation, section 5](../study/01-foundation.md); issue #64.

## Usage

```bash
minigpt data-clean --input mix.jsonl --output mix.clean.jsonl --report mix.report.json \
    [--reference arc_easy_test.jsonl --field text --min-chars 20 --jaccard 0.8 --ngram 8 --seed 0]
```

Library: `clean_jsonl(input_path, output_path, report_path, *, reference_path=None,
config=CleanConfig(...))` returns the report dict. Every row is one JSON object with a string
field (`--field`, default `text`); the other fields travel with the row. Kept rows are copied
byte for byte, in input order. Blank lines are skipped and counted.

Safety: the input and reference are only read; the output and report are written to temporary
files next to their targets and renamed at the end, so a failed run leaves the previous
files alone. The command refuses to run when the output or report is the same file as the
input or reference. A malformed row aborts the run with `path:line: reason` (invalid JSON, not
an object, field missing or not a string).

## What each stage does

All stages compare one *normalised* text: NFKC, casefold, every whitespace run replaced by one
space. Fullwidth `２０２４` equals `2024`; `The  Cat` equals `the cat`; text is not stemmed,
transliterated or translated.

A row is removed by the **first** stage that rejects it, in this order, and counted once.

| # | Stage | Rule (defaults) | Config |
|---|---|---|---|
| 1 | Quality | `too_short`: fewer than N code points (20). `non_text`: more than 30% of non-space characters are Unicode category `S*` or `C*` (symbols incl. emoji, control, format, surrogate, private use, unassigned). `repeated_chars`: more than 30% of characters sit in runs of 5+ identical characters. `repeated_words`: with 10+ word tokens, more than 50% of word 3-grams are repeats (`1 - distinct/total`). First failing rule is the reason. | `--min-chars`, `max_non_text`, `max_repeat_char`, `max_repeat_word` |
| 2 | Exact | SHA-256 of the normalised UTF-8 text equals an earlier row's; first copy kept. | none |
| 3 | Near | Jaccard similarity of **character 5-shingles** is at least 0.8 against an earlier kept row. | `--jaccard`, `shingle`, `num_perm` (128), `--seed` |
| 4 | Contamination | The row shares at least one word `--ngram`-gram (8) with any reference row. | `--reference`, `--ngram`, `min_ref_tokens` (4) |

Thresholds are starting points, not tuned values. Nothing here says 0.8, 8 or 20 is right for
a given corpus; the report's counts and examples are how to judge them.

**Word tokens** (quality, contamination): one token per CJK ideograph, kana or hangul syllable,
and one per run of other letters or digits; punctuation and underscores are dropped. So an
8-gram is 8 words in English and 8 characters in Chinese. A Chinese n-gram of 8 characters is
a much shorter span than an English one; choose `--ngram` per language.

**Near duplicates.** Character shingles need no word segmenter, so English and CJK use the same
code. MinHash signatures (128 affine hashes modulo the prime 2^32-5, parameters derived from
`--seed` with BLAKE2b, no numpy RNG) are cut into LSH bands only to *find candidates*. Every
candidate is then verified by the exact Jaccard similarity of the two shingle sets, so a
band collision alone never removes a row. The band shape `bands x rows = num_perm` is the one
with the most rows per band whose candidate probability at the threshold is at least 0.9
(`band_shape`; 16 x 8 for 128 and 0.8, 0.947 at J = 0.8). A pair above the threshold can still
be missed with the remaining probability; the report prints the probability used. A similar
but distinct document (Jaccard below the threshold) is retained. Matching is against kept rows,
first row wins; it is not clustering, so A~B and B~C does not imply A~C.

*Memory.* No pairwise scan and no stored texts. The state is one SHA-256 digest per row, one
byte-string key per LSH band per kept row, and two integers (line, byte offset) per kept row.
A candidate's text is re-read from the input by offset, only when it shares a band. The state
is in RAM and grows linearly with the number of kept rows; throughput and the largest corpus
that fits were not measured.

**Contamination.** Reference n-grams are stored as 64-bit BLAKE2b hashes (a false match needs a
collision, about 2^-64 per comparison). A reference row shorter than `--ngram` tokens but at
least `min_ref_tokens` (4) is matched as one whole short n-gram, so short benchmark questions are
not silently ignored; shorter rows are skipped and counted (`rows_skipped_too_short`). A training
row shorter than the n-gram length cannot match a long reference and is handled without error.
Any shared n-gram removes the row. Short matches are a risk: a 4-token reference such as
"what is the capital" will flag every document containing it. This is verbatim overlap only;
paraphrased or translated benchmark items are not detected. Only rows that reached stage 4 are
tested, so `rows_hit` and the contamination count do not include documents that were already
removed as duplicates or low quality.

**Licences.** The tool does not assess licences and never states that data is safe to train on.
`license.status` is `not_assessed`, or `unverified` when `license_field` names a key whose
values are only counted as recorded (`<missing>` for rows without one; at most 50 distinct
values). Unclear or missing licences stay unclear.

## Report

JSON, deterministic (no timestamp; same input, reference and parameters give the same bytes):

- `parameters`: every config value including `seed`, plus the LSH `bands`, `rows_per_band` and
  `candidate_probability_at_jaccard`.
- `input`, `reference`, `output`: path as given, SHA-256 of the bytes read or written, row counts.
- `counts`: `rows_read`, `kept`, `removed` and `removed_share` per stage, `quality_reasons`, and
  `near_duplicate_pairs_verified` / `..._below_threshold` (candidate pairs the LSH proposed that
  the exact Jaccard accepted or rejected).
- `examples`: at most `max_examples` (5) per stage with line numbers and an 80-character
  preview; for near duplicates the matched line and similarity, for contamination the shared
  n-gram and reference line.
- `semantics`: the comparison rules above, as text, so a report is readable without this page.

## Checks

`tests/test_minigpt_hygiene.py` uses small synthetic rows only: normalised exact duplicates,
a near-duplicate pair removed while a half-overlapping document stays, a shared n-gram rejected
while a 7-token overlap and a short row are kept, Chinese text kept and a fullwidth variant
removed, quality reasons, stage order, report hashes, and error paths that leave the source and
earlier outputs untouched.

## Chat-mix run: protocol (committed before any run)

Issue [#64](https://github.com/d41sys/minigpt/issues/64). Deterministic counting, so there are no
seeds and no verdict rule; the run is one measurement per configuration with the defaults below
(none tuned on this data). Everything runs on CPU on the Korea server.

**Corpus.** The chat-model mix of [chat-model.md](chat-model.md#data-and-licences) rebuilt with the
same command (`minigpt data chatmix --tinystories-bytes 400000000 --fineweb-docs 120000`: the first
400 MB of TinyStories plus the first 120,000 FineWeb-edu `sample-10BT` documents, shuffled with seed
0). The 2026-11-28 file's hash was not recorded, so identity with the file that trained the chat
model is not verified; the rebuilt file's SHA-256 and row counts are recorded. One JSONL row per
document: `{"text": ..., "source": "tinystories" | "fineweb-edu"}`. The source label comes from
re-reading the TinyStories prefix and matching document text exactly; every other document is
FineWeb-edu.

**Stages and settings.** `clean_jsonl` with its defaults: `min_chars` 20, non-text 0.30, repeated
characters 0.30, repeated words 0.50, exact SHA-256 of the normalised text, near duplicates at
character 5-shingle Jaccard 0.8 (128 permutations, seed 0), contamination n-gram 8 words.

**Benchmarks.** ARC-Easy test (2,376), PIQA validation (1,838), HellaSwag validation (10,042) and
OpenBookQA test (500), the rows of `load_benchmark`. One reference JSONL per benchmark, one row per
item: `text` = the context with the harness template removed (`Question: ` and `\nAnswer:`) plus
the correct option. HellaSwag contexts keep their activity-label prefix. Rows with fewer than 4 words
are skipped by the reference loader and counted. Verbatim overlap only; paraphrase is not measured.

**Runs.** Four full-pipeline runs, one per benchmark reference, over the whole mix. Stages 1-3 do
not depend on the reference, so their counts must be identical across the four reports (a
consistency check, stated as part of the result). Two further runs without reference, one per
source file, give the per-source counts. All numbers are exactly as the reports print them.

**What is reported.**

- Share removed by each filter (quality with its four reasons, exact, near, contamination), of the
  rows read, in the pipeline's stage order; a row counts once.
- Per benchmark: documents removed by contamination (and their share of the documents that reached
  stage 4), distinct benchmark items hit by at least one such document (`rows_hit`, as a share of all
  items and of the items long enough to be matched), and up to five bounded examples of shared
  n-grams. A documents-that-were-already-removed exclusion applies (a duplicate document is not
  tested), as documented above.
- Per-source counts from the source runs.

**Planted-leak recall check.** For each benchmark, 100 items drawn with `random.Random(0)` are
inserted (context plus correct option, in the middle of the text) into 100 FineWeb-edu documents
that are not in the scanned slice, and these 100 documents are appended to the first 20,000 rows of
the mix. The benchmark's pipeline is run on that file. Recall = planted documents flagged by the
contamination stage / planted documents that reached it; planted documents removed by an earlier
stage are listed separately. The base rate of the 20,000-row slice without planting is the same
run's contamination count minus the planted hits. Recall below 100% would mean the detector misses
exact verbatim copies and the zero-overlap results would not be interpretable.

## Retrain on the filtered mix: protocol (committed before any seed of this part)

The issue says "if time allows, retrain a 5M model on the filtered mix and compare with the paired
statistics". This part is a four-seed comparison with the repo's range rule.

**Filtered mix.** One more full-pipeline run over the same JSONL with the default settings and one
reference file, the four benchmark references concatenated in the order ARC-Easy, PIQA,
OpenBookQA, HellaSwag. The kept rows (quality, exact, near duplicates and contamination against
all four benchmarks) are joined with `<|endoftext|>` into a `chatmix.txt` of the original format.
The raw arm uses the unchanged `chatmix.txt`. Both arms are tokenised with the chat tokenizer
(6,400 tokens) and cut 90/10 by `pretrain` as usual.

**Model and training.** The repo's 5M shape: 6 layers, d_model 256, 8 heads, context 256, GPT-2 block
(LayerNorm, GELU, learned positions), dropout 0.1, AdamW, learning rate 1e-3, batch 32, 4,000 steps
(32.8M tokens, about 14% of one epoch of the raw mix), `--final`, seeds 0-3, bf16 autocast. A seed
gives the same initial weights in both arms. The parameter count is reported (the 6,400-token
vocabulary makes it larger than the 5.07M of the 1,024-token models). One process per GPU on the
Korea server.

**Held-out text.** One fixed file for both arms: the documents of the raw mix that follow the first
`<|endoftext|>` at or after 95% of its characters, in order, up to 4,000,000 bytes at a document
boundary, joined by a blank line (the depth-scaling run of issue #76 uses the same file).
Neither arm may train on it. Check before scoring: the 90% token cut of each arm's file is mapped
to a position in the raw document order by cumulative characters; if the filtered arm's training
portion reaches the 95% mark of the raw file (which would happen if filtering removed more than
about 5% of the text), the comparison is declared invalid and reported as such; the file is not
moved after the fact.

**Metric and verdict (fixed now).** Bits per byte of the final-step model on that file
(`score-text`, context 256). The filtered mix is better only if the four per-seed ranges of the two
arms do not overlap and the gap between them (the raw arm's minimum minus the filtered arm's maximum)
exceeds the wider of the two ranges; worse by the mirror rule; otherwise no measurable difference.
Per-seed numbers are tabulated.

**Paired benchmark statistics.** Each of the eight models is scored by `minigpt benchmark` on the
four tasks (the items and ids of chat-model.md section 3), and for each seed `benchmark-compare`
gives the filtered-minus-raw paired difference, standard error, 95% interval and minimum
detectable effect per task for `acc` and `acc_norm`. A 5M model near chance makes the minimum
detectable effect large; the result is reported as it is. These intervals cover item sampling for
two models, not seed variation; the four seeds are shown side by side and no benchmark verdict is
claimed beyond whether an interval excludes 0 in every seed.

**Budget.** About 1 GPU-hour (8 runs of a few minutes, 8 benchmark passes), below the ~2 GPU-hour
ceiling.

## Results: chat-mix run

Run on 2026-12-02 (Korea clock), CPU only, source at `main` commit `149604b`, protocol commit
`197e5b7` as pushed before any run (rebased onto `main` afterwards). Reports, manifest and planted
check are in [`data-hygiene/`](../data-hygiene/). The rebuilt file: `chatmix.txt` SHA-256
`7bf2afb82bacd594e0ca258188825f8966841b39e35156a4ae95d0c9908f0fc0`, 978,747,817 bytes, 559,266
documents (439,266 TinyStories by exact match against the re-read 400 MB prefix, 120,000
FineWeb-edu). It has the original's token counts (258,710,199 tokens) with the chat tokenizer; its
identity with the 2026-11-28 file is not shown. The prefix holds 439,320 stories, 54 more than the
mix; not investigated. Default settings, seed 0; the four benchmark runs took about 41 minutes each
when run six at a time, so the pipeline's pure-Python MinHash costs roughly 2 ms per short document.

**Share removed, by filter** (rows read: 559,266; a row counts once, in stage order). Stages 1-3 gave
identical counts in all four benchmark reports, as the protocol required.

| Stage | Rows removed | Share of rows read |
|---|---|---|
| Quality: repeated words 6, repeated characters 1, too short 0, non-text 0 | 7 | 0.0013% |
| Exact duplicate | 13,518 | 2.42% |
| Near duplicate (Jaccard >= 0.8) | 43 | 0.0077% |
| Contamination, ARC-Easy reference | 86 | 0.015% |
| Contamination, PIQA reference | 30 | 0.0054% |
| Contamination, OpenBookQA reference | 0 | 0% |
| Contamination, HellaSwag reference | 1,107 | 0.198% |
| All four references together (the filtered mix of the retrain) | 1,221 | 0.218% |

The contamination rows are separate runs; 1,221 is the combined run (two documents hit more than one
benchmark: 86 + 30 + 0 + 1,107 = 1,223). Kept in the combined run: 544,477 documents (2.65% removed).

**Per source** (runs without reference):

| Source | Rows | Quality | Exact duplicate | Near duplicate | Kept |
|---|---|---|---|---|---|
| TinyStories | 439,266 | 7 | 13,500 (3.07%) | 0 | 425,759 |
| FineWeb-edu | 120,000 | 0 | 18 (0.015%) | 43 (0.036%) | 119,939 |

The totals add up to the mix (13,500 + 18 = 13,518; 43), so no exact or near duplicate crosses the
two sources. The TinyStories near-duplicate stage verified 103,870 candidate pairs and none reached
Jaccard 0.8, so TinyStories' redundancy is exact repetition, not near-repetition, at these settings.
Three of the five FineWeb-edu near-duplicate examples in the report are genealogy-site boilerplate pages.

**Overlap with the benchmarks** (documents that reached stage 4: 545,698):

| Benchmark | Items | Items matchable (>= 4 words) | Distinct reference 8-grams | Documents removed | Items hit by a removed document |
|---|---|---|---|---|---|
| ARC-Easy | 2,376 | 2,376 | 38,618 | 86 (0.016%) | 55 (2.3%) |
| PIQA | 1,838 | 1,828 | 34,519 | 30 (0.0055%) | 25 (1.4% of all, 1.4% of matchable) |
| OpenBookQA | 500 | 499 | 3,466 | 0 | 0 |
| HellaSwag | 10,042 | 10,042 | 569,525 | 1,107 (0.20%) | 461 (4.6%) |

All shown examples (five per benchmark in the reports) are FineWeb-edu documents sharing one generic
8-gram with an item, for example "which of the following is an example of" (ARC-Easy), "look at
something 20 feet away for 20 seconds" (PIQA), "to get from point a to point b" (HellaSwag).
[INFERENCE] most hits are shared stock phrases, not leaked test items; I did not count how many of the
1,221 documents contain a whole item. Verbatim overlap only; paraphrase is not measured. Reading:
at these settings the mix has a verbatim 8-gram overlap with a small share of items (at most 4.6% for
HellaSwag, 0 for OpenBookQA) and removing it costs 0.22% of the documents.

**Planted-leak recall** (first 20,000 rows of the mix plus 100 items per benchmark inserted into
FineWeb-edu documents; benchmark items sampled with `random.Random(0)`):

| Benchmark | Planted | Removed before stage 4 | Reached stage 4 | Flagged by contamination | Recall |
|---|---|---|---|---|---|
| ARC-Easy | 100 | 0 | 100 | 100 | 100% |
| PIQA | 100 | 0 | 100 | 99 | 99% |
| OpenBookQA | 100 | 0 | 100 | 100 | 100% |
| HellaSwag | 100 | 0 | 100 | 100 | 100% |

The one PIQA miss is the item "sofa sits floor " (3 words), below the 4-word floor; exactly one of
the 100 sampled PIQA items is that short and exactly one was missed. So every verbatim item the
detector can match was flagged, and the zero or small overlaps above are interpretable as the
detector's output, not as a blind spot for verbatim copies. The slice itself had 4 / 2 / 0 / 31
documents flagged by ARC-Easy / PIQA / OpenBookQA / HellaSwag, in line with the full-mix rates.

## Results: retrain on the filtered mix

Run on GPU 3 (raw arm) and GPU 2 (filtered arm), one process each, protocol commit `3e7ec3d` as
pushed before any seed (rebased afterwards). The filtered mix is one more pipeline run with all four
references (544,477 documents, 252,685,329 tokens, 2.33% fewer tokens than the raw 258,710,199).
Held-out file: 3,951,022 bytes, 1,053,606 tokens, SHA-256
`3d409a0a8b1cfe50054dc6694a6eeb6ab172abf7dd4ce5e8d453c3680cf0b63d`. **Held-out check (stated in the
protocol): valid.** The 90% token cut of the raw file ends after raw document 503,483 and that of the
filtered file after raw document 502,883 of 559,266, both below the held-out file's first document
(531,218); neither arm trained on it. Both arms have 6,443,008 parameters.

### Per-seed bits per byte (final-step model, `score-text`)

| Arm | Seed | bpb | Params | Tokens/s | Train s |
|---|---|---|---|---|---|
| raw | 0 | 1.4228 | 6,443,008 | 191,240 | 171 |
| raw | 1 | 1.4192 | 6,443,008 | 276,422 | 119 |
| raw | 2 | 1.4236 | 6,443,008 | 174,986 | 187 |
| raw | 3 | 1.4210 | 6,443,008 | 177,742 | 184 |
| filtered | 0 | 1.4208 | 6,443,008 | 185,797 | 176 |
| filtered | 1 | 1.4222 | 6,443,008 | 185,252 | 177 |
| filtered | 2 | 1.4220 | 6,443,008 | 177,410 | 185 |
| filtered | 3 | 1.4215 | 6,443,008 | 177,034 | 185 |

| Arm | bpb range | Mean | Range width |
|---|---|---|---|
| Raw | 1.4192-1.4236 | 1.4216 | 0.0044 |
| Filtered | 1.4208-1.4222 | 1.4216 | 0.0014 |

**Verdict (the range rule committed before the seeds): no measurable difference.** The ranges
overlap (the filtered arm's range lies inside the raw arm's), and the means are equal to four
decimals. Filtering removed 2.65% of the documents (2.33% of the tokens), most of them exact TinyStories
repeats, and 4,000 steps see 14% of one epoch of the raw mix, so a model trained for this budget
sees most documents at most once; this budget cannot show an effect of a few percent of data.
[INFERENCE, untested] That is the likely reason; a longer budget was not run.

### Paired benchmark statistics (`benchmark-compare`, filtered minus raw, per seed)

Each seed's models start from the same initial weights. Intervals cover item sampling for the two
models, not seed variation. A 5M model at 4,000 steps is near chance on all four tasks.

| Task | Metric | Seed | Raw | Filtered | Difference | Paired se | 95% interval | MDE | Excludes 0 |
|---|---|---|---|---|---|---|---|---|---|
| arc_easy | acc | 0 | 0.290 | 0.292 | +0.0013 | 0.0067 | [-0.0120, +0.0145] | 0.0189 | no |
| arc_easy | acc | 1 | 0.286 | 0.280 | -0.0055 | 0.0065 | [-0.0182, +0.0072] | 0.0182 | no |
| arc_easy | acc | 2 | 0.286 | 0.287 | +0.0008 | 0.0068 | [-0.0124, +0.0141] | 0.0189 | no |
| arc_easy | acc | 3 | 0.291 | 0.287 | -0.0042 | 0.0065 | [-0.0170, +0.0086] | 0.0183 | no |
| arc_easy | acc_norm | 0 | 0.298 | 0.301 | +0.0034 | 0.0063 | [-0.0089, +0.0157] | 0.0176 | no |
| arc_easy | acc_norm | 1 | 0.293 | 0.293 | +0.0000 | 0.0062 | [-0.0122, +0.0122] | 0.0175 | no |
| arc_easy | acc_norm | 2 | 0.295 | 0.301 | +0.0051 | 0.0062 | [-0.0072, +0.0173] | 0.0175 | no |
| arc_easy | acc_norm | 3 | 0.301 | 0.295 | -0.0059 | 0.0058 | [-0.0173, +0.0055] | 0.0163 | no |
| piqa | acc | 0 | 0.530 | 0.534 | +0.0038 | 0.0068 | [-0.0095, +0.0171] | 0.0190 | no |
| piqa | acc | 1 | 0.529 | 0.528 | -0.0011 | 0.0071 | [-0.0151, +0.0129] | 0.0200 | no |
| piqa | acc | 2 | 0.523 | 0.534 | +0.0114 | 0.0069 | [-0.0020, +0.0249] | 0.0192 | no |
| piqa | acc | 3 | 0.547 | 0.523 | -0.0234 | 0.0071 | [-0.0372, -0.0096] | 0.0198 | yes |
| piqa | acc_norm | 0 | 0.514 | 0.504 | -0.0098 | 0.0073 | [-0.0241, +0.0045] | 0.0204 | no |
| piqa | acc_norm | 1 | 0.491 | 0.508 | +0.0163 | 0.0082 | [+0.0002, +0.0324] | 0.0230 | yes |
| piqa | acc_norm | 2 | 0.510 | 0.507 | -0.0027 | 0.0075 | [-0.0175, +0.0120] | 0.0211 | no |
| piqa | acc_norm | 3 | 0.516 | 0.511 | -0.0054 | 0.0077 | [-0.0205, +0.0096] | 0.0216 | no |
| openbookqa | acc | 0 | 0.118 | 0.126 | +0.0080 | 0.0085 | [-0.0086, +0.0246] | 0.0238 | no |
| openbookqa | acc | 1 | 0.132 | 0.128 | -0.0040 | 0.0090 | [-0.0215, +0.0135] | 0.0251 | no |
| openbookqa | acc | 2 | 0.112 | 0.116 | +0.0040 | 0.0094 | [-0.0144, +0.0224] | 0.0263 | no |
| openbookqa | acc | 3 | 0.124 | 0.126 | +0.0020 | 0.0087 | [-0.0151, +0.0191] | 0.0244 | no |
| openbookqa | acc_norm | 0 | 0.214 | 0.236 | +0.0220 | 0.0100 | [+0.0025, +0.0415] | 0.0279 | yes |
| openbookqa | acc_norm | 1 | 0.228 | 0.244 | +0.0160 | 0.0098 | [-0.0032, +0.0352] | 0.0274 | no |
| openbookqa | acc_norm | 2 | 0.234 | 0.234 | +0.0000 | 0.0120 | [-0.0235, +0.0235] | 0.0337 | no |
| openbookqa | acc_norm | 3 | 0.238 | 0.226 | -0.0120 | 0.0102 | [-0.0320, +0.0080] | 0.0286 | no |
| hellaswag | acc | 0 | 0.260 | 0.262 | +0.0017 | 0.0018 | [-0.0018, +0.0052] | 0.0050 | no |
| hellaswag | acc | 1 | 0.263 | 0.264 | +0.0005 | 0.0018 | [-0.0029, +0.0039] | 0.0049 | no |
| hellaswag | acc | 2 | 0.259 | 0.259 | -0.0004 | 0.0018 | [-0.0040, +0.0032] | 0.0051 | no |
| hellaswag | acc | 3 | 0.263 | 0.261 | -0.0028 | 0.0017 | [-0.0062, +0.0006] | 0.0049 | no |
| hellaswag | acc_norm | 0 | 0.259 | 0.260 | +0.0012 | 0.0025 | [-0.0037, +0.0061] | 0.0070 | no |
| hellaswag | acc_norm | 1 | 0.259 | 0.261 | +0.0016 | 0.0025 | [-0.0032, +0.0064] | 0.0069 | no |
| hellaswag | acc_norm | 2 | 0.257 | 0.259 | +0.0020 | 0.0024 | [-0.0027, +0.0067] | 0.0068 | no |
| hellaswag | acc_norm | 3 | 0.263 | 0.262 | -0.0011 | 0.0024 | [-0.0059, +0.0037] | 0.0068 | no |

Three of the 32 intervals exclude 0 (PIQA `acc` seed 3: -0.023; PIQA `acc_norm` seed 1: +0.016;
OpenBookQA `acc_norm` seed 0: +0.022), with mixed signs and none in the same task and metric for
every seed; 32 intervals at 5% would exclude 0 about 1.6 times by chance. No benchmark verdict is
claimed beyond: no task and metric has an interval excluding 0 in every seed.

## Deviations and limits

- **Budget.** The retrain protocol estimated about 1 GPU-hour; it took about 1.7 GPU-hours (two arms
  of about 50 minutes each; the final-step scoring of the train, validation and test halves of
  each run takes about 7 minutes of it). Still below the 2 GPU-hour ceiling; nothing was shrunk.
- **Server reboot** at about 00:54 Korea time before these runs started: the hygiene job, which had
  started before it, was relaunched from scratch with the same command and all reported counts come from
  the relaunch.
- A first launch of the raw arm scored `ckpt.pt` (best validation) in `benchmark`; it was stopped
  during its first pretraining and restarted with `last.pt` so that both scores use the
  final-step model, as the protocol says. No result of the stopped launch was used.
- The pipeline's own scripts that wrapped `clean_jsonl`, the planted check and the held-out check were
  throwaway and are not committed; the settings are the defaults and the planted procedure is
  described above. The raw reports are committed.
- One model size (6.4M), one budget (4,000 steps), one mix; paraphrase contamination, other
  benchmarks and larger budgets are not covered. An overlap of 8-grams is not proof that a model
  saw an item.
