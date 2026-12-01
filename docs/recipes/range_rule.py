"""Per-arm per-seed table and the repo's range-rule verdict for named pairs.

Reads JSONL records (`arm`, `seed`, and the metric key, default `bpb`; lower is better unless
`--higher-better`) such as the leaderboard ledger written by `score-text --ledger`.
X is better than Y only if the per-arm seed ranges do not overlap and the gap between them
exceeds the wider of the two ranges (and exceeds `--min-gap`, e.g. 0.05 for accuracy at n=200).
Otherwise: no measurable difference.

    python docs/recipes/range_rule.py runs/loop.jsonl --pair loop:continued --pair loop:deeper
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def verdict(
    x: list[float], y: list[float], *, higher_better: bool = False, min_gap: float = 0.0
) -> tuple[str, float, float]:
    """(verdict, gap, wider range) for arm values x against y."""
    if higher_better:
        x, y = [-v for v in x], [-v for v in y]
    wider = max(max(x) - min(x), max(y) - min(y))
    if max(x) < min(y):
        gap, winner = min(y) - max(x), "X better"
    elif max(y) < min(x):
        gap, winner = min(x) - max(y), "Y better"
    else:
        return "no measurable difference (ranges overlap)", 0.0, wider
    if gap > wider and gap > min_gap:
        return winner, gap, wider
    return "no measurable difference (gap too small)", gap, wider


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ledger")
    p.add_argument("--key", default="bpb")
    p.add_argument("--pair", action="append", default=[], help="X:Y arm names")
    p.add_argument("--higher-better", action="store_true")
    p.add_argument("--min-gap", type=float, default=0.0)
    p.add_argument("--arms", default="", help="comma list: only these arms, in this order")
    args = p.parse_args()
    by_arm: dict[str, dict[int, float]] = defaultdict(dict)
    for line in Path(args.ledger).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status", "keep") == "keep" and r.get(args.key) is not None:
                by_arm[r["arm"]][int(r["seed"])] = float(r[args.key])
    arms = [a for a in args.arms.split(",") if a] or sorted(by_arm)
    seeds = sorted({s for a in arms for s in by_arm[a]})
    print("| arm | " + " | ".join(f"seed {s}" for s in seeds) + " | min-max | mean |")
    print("|---|" + "---|" * (len(seeds) + 2))
    for a in arms:
        v = by_arm[a]
        cells = " | ".join(f"{v[s]:.4f}" if s in v else "-" for s in seeds)
        vals = list(v.values())
        print(f"| {a} | {cells} | {min(vals):.4f}-{max(vals):.4f} | {sum(vals) / len(vals):.4f} |")
    for pair in args.pair:
        xa, ya = pair.split(":")
        x, y = list(by_arm[xa].values()), list(by_arm[ya].values())
        text, gap, wider = verdict(x, y, higher_better=args.higher_better, min_gap=args.min_gap)
        mean_diff = sum(x) / len(x) - sum(y) / len(y)
        print(
            f"{xa} (X) vs {ya} (Y): {text}; gap {gap:.4f} vs wider range {wider:.4f}; "
            f"mean X-Y {mean_diff:+.4f}"
        )


if __name__ == "__main__":
    main()
