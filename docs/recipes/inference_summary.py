"""Summarise the invocations of `inference_bench.py` with the rules of `inference.md` section 5.

    python docs/recipes/inference_summary.py runs/inference/bench1.json bench2.json bench3.json

Prints Markdown tables: throughput per batch size (median over invocations, min-max), speculative
cells (speed verdict from every ratio, acceptance statistics from every prompt and invocation), and
the temperature-0 `tokens_match` check. Standard library only.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FASTER, SLOWER = 1.05, 0.95  # rule 3 of section 5, fixed before any run


def med(xs: list[float]) -> str:
    return f"{statistics.median(xs):.4g} ({min(xs):.4g}-{max(xs):.4g})"


def main() -> None:
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:]]
    head = f"{len(runs)} invocations; device {runs[0]['device']}; "
    print(head + f"mtp_depth {runs[0]['mtp_depth']}\n")
    print("| Batch | Pad share | TTFT s | Decode tok/s | Prefill tok/s | End-to-end tok/s |")
    print("|---|---|---|---|---|---|")
    for i, row in enumerate(runs[0]["batched"]):
        rows = [r["batched"][i] for r in runs]
        cols = ("ttft_seconds", "decode_tokens_per_second", "prefill_tokens_per_second")
        cells = [med([r[c] for r in rows]) for c in cols]
        cells.append(med([r["end_to_end_tokens_per_second"] for r in rows]))
        print(f"| {row['batch_size']} | {row['pad_share']:.2f} | " + " | ".join(cells) + " |")
    cells_by_key: dict[tuple[int, int, float], list[dict]] = defaultdict(list)
    for r in runs:
        for c in r["speculative"]:
            cells_by_key[(c["prompt_tokens"], c["depth"], c["temperature"])].append(c)
    zero = [c for cs in cells_by_key.values() for c in cs if c["temperature"] == 0]
    bad = [c for c in zero if not c["tokens_match"]]
    n0 = len(zero)
    print(f"\ntemperature-0 tokens_match: {n0 - len(bad)}/{n0} true\n")
    print(
        "| Prompt | Depth | Temp | Ratio plain/spec | Verdict | Accept | Judged accept "
        "| Accepted per round | Tokens per target forward | Plain steps |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (length, depth, temp), cs in sorted(cells_by_key.items()):
        ratios = [c["plain_over_speculative"] for c in cs]
        verdict = (
            "faster" if all(x > FASTER for x in ratios)
            else "slower" if all(x < SLOWER for x in ratios)
            else "no measurable difference"
        )  # fmt: skip
        acc = [c["acceptance_rate"] for c in cs if c["acceptance_rate"] is not None]
        jud = [c["judged_acceptance_rate"] for c in cs if c["judged_acceptance_rate"] is not None]
        per_round = [c["accepted"] / c["verify_forwards"] for c in cs if c["verify_forwards"]]
        print(
            f"| {length} | {depth} | {temp:g} | {med(ratios)} (n={len(ratios)}) | {verdict} | "
            f"{med(acc)} | {med(jud)} | {med(per_round)} | "
            f"{med([c['tokens_per_target_forward'] for c in cs])} | "
            f"{med([float(c['plain_steps']) for c in cs])} |"
        )

    print("\nPost hoc, descriptive (no verdict): per invocation, median over the three prompts.\n")
    names = [f"invocation {i + 1}" for i in range(len(runs))]
    print("| Prompt | Depth | Temp | " + " | ".join(f"Ratio, {n}" for n in names) + " |")
    print("|---|---|---|" + "---|" * len(runs))
    for (length, depth, temp), cs in sorted(cells_by_key.items()):
        per = [
            statistics.median(c["plain_over_speculative"] for c in cs[i * 3 : i * 3 + 3])
            for i in range(len(runs))
        ]
        print(f"| {length} | {depth} | {temp:g} | " + " | ".join(f"{x:.2f}" for x in per) + " |")
    print("\n| Batch | " + " | ".join(f"Decode tok/s, {n}" for n in names) + " |")
    print("|---|" + "---|" * len(runs))
    for i, row in enumerate(runs[0]["batched"]):
        vals = [r["batched"][i]["decode_tokens_per_second"] for r in runs]
        print(f"| {row['batch_size']} | " + " | ".join(f"{v:.0f}" for v in vals) + " |")


if __name__ == "__main__":
    main()
