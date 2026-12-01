"""Fixed held-out text for bits per byte: the last 5% of the TinyStories slice, by characters.

`pretrain --corpus tinystories` trains on the first 90% of the slice's tokens and holds out the
rest, so the last 5% by characters is held out for every run. Stories are joined with a blank
line; the `<|endoftext|>` separators are dropped because `score_text` encodes without special
tokens.

    python docs/recipes/ts_heldout.py data/raw/tinystories.txt data/ts_heldout.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

EOT = "<|endoftext|>"


def heldout_text(raw: str, fraction: float = 0.05) -> str:
    cut = raw.index(EOT, int(len(raw) * (1 - fraction))) + len(EOT)
    stories = [s.strip() for s in raw[cut:].split(EOT)]
    return "\n\n".join(s for s in stories if s) + "\n"


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    text = heldout_text(Path(src).read_text(encoding="utf-8"))
    Path(dst).write_text(text, encoding="utf-8")
    print(f"{dst}: {len(text.encode()):,} bytes")
