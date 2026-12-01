"""One JSONL row per finished GRPO run of the off-policy measurement.

Reads `<root>/<cell>-s<seed>.log` (the `grpo` stdout) and `<root>/<cell>-s<seed>/history.json`,
writes rows `{arm, seed, acc1, acc2, acc3, entropy, clip, masked, kl, lag, reward}` that
`range_rule.py` reads (`--key acc3 --higher-better --min-gap 0.07`, `--key entropy`).
Accuracy is the final greedy accuracy per digit count after RL on the fixed eval tasks; the
history fields are means over the logged steps (entropy and reward over the last 100 steps,
the others over all 200).

    python docs/recipes/off_policy_collect.py runs/off78 > runs/off78/off78.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

LAST = 100


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    root = Path(sys.argv[1])
    for log in sorted(root.glob("*-s*.log")):
        m = re.fullmatch(r"(.+)-s(\d+)\.log", log.name)
        if m is None:
            continue
        cell, seed = m.group(1), int(m.group(2))
        history_path = root / f"{cell}-s{seed}" / "history.json"
        lines = log.read_text(encoding="utf-8").splitlines()
        marker = "greedy on fixed tasks, after RL"
        after = [i for i, ln in enumerate(lines) if ln.startswith(marker)]
        if not after or not history_path.exists():
            print(f"skipped {log.name}: not finished", file=sys.stderr)
            continue
        acc = {}
        for ln in lines[after[-1] + 1 :]:
            d = re.match(r"(\d) digits: accuracy ([\d.]+)", ln)
            if d:
                acc[int(d.group(1))] = float(d.group(2))
        history = json.loads(history_path.read_text(encoding="utf-8"))
        tail = history[-LAST:]
        row = {
            "arm": cell,
            "seed": seed,
            "status": "keep",
            "acc1": acc[1],
            "acc2": acc[2],
            "acc3": acc[3],
            "entropy": mean([h["entropy"] for h in tail]),
            "reward": mean([h["reward"] for h in tail]),
            "clip": mean([h["clip"] for h in history]),
            "masked": mean([h["masked"] for h in history]),
            "kl": mean([h["kl"] for h in history]),
            "lag": mean([h["lag"] for h in history]),
        }
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
