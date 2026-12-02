"""Corpus and document files of the experiment-loop run (issue #83), from the TinyStories slice.

Training text: the first ~4 MB of `tinystories.txt` (cut at a story end). Validation documents
(visible to the loop) and held-out test documents (scored once at the end) are 128 stories each,
taken after 92% and after 97% of the file, so they never overlap with each other or with the
training text. Clusters are blocks of 8 consecutive stories.

    python docs/recipes/experiment-loop-run/make_data.py data/raw/tinystories.txt OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EOT = "<|endoftext|>"
TRAIN_BYTES = 4_000_000
DOCS = 128


def docs_after(raw: str, frac: float, prefix: str) -> list[dict[str, str]]:
    start = raw.index(EOT, int(len(raw) * frac)) + len(EOT)
    stories = [s.strip() for s in raw[start:].split(EOT) if 400 < len(s.strip()) < 8000][:DOCS]
    return [
        {"id": f"{prefix}{i}", "text": t, "cluster": f"{prefix}c{i // 8}"}
        for i, t in enumerate(stories)
    ]


def main() -> None:
    raw = Path(sys.argv[1]).read_text(encoding="utf-8")
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cut = raw.index(EOT, TRAIN_BYTES) + len(EOT)
    (out / "train.txt").write_text(raw[:cut], encoding="utf-8")
    val, test = docs_after(raw, 0.92, "v"), docs_after(raw, 0.97, "t")
    assert not {r["text"] for r in val} & {r["text"] for r in test}
    for name, rows in (("validation.jsonl", val), ("heldout_test.jsonl", test)):
        (out / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"train {cut:,} chars, {len(val)} validation and {len(test)} test documents")


if __name__ == "__main__":
    main()
