# Data hygiene: quality filter, dedup and contamination check

`minigpt data-clean` cleans a JSONL text corpus and writes a provenance report
(`src/minigpt/hygiene.py`, tests in `tests/test_minigpt_hygiene.py`). This page documents
the mechanism that is implemented. **No corpus has been cleaned with it for this page and no
filtered-versus-raw training comparison exists yet** (see [Not done yet](#not-done-yet)).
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

## Not done yet

The issue's "done" condition is still open:

- No run on the chat-model mix (TinyStories + FineWeb-edu), so there is no share removed per filter.
- No overlap rate against ARC-Easy, PIQA, HellaSwag or OpenBookQA. The benchmark test sets must
  first be exported as JSONL with a text field (one file per benchmark gives one report per
  benchmark); this repo does not ship them and the command downloads nothing.
- No planted-leak recall test of the detector on real data, and no retrain of a 5M model on the
  filtered mix. A verdict rule must be committed before any seed runs; none is written yet.

Until those exist, claims about how much the filters remove, or whether filtering helps a model,
would be `[INFERENCE]`.
