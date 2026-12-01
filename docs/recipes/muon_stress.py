"""Issue #68: Muon stability stress test. See muon-stress.md for the protocol.

PYTHONPATH=src python docs/recipes/muon_stress.py calibrate
PYTHONPATH=src python docs/recipes/muon_stress.py run --tau 20
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from arch_exp import (
    compare,
    finished,
    load_corpus,
    read_ledger,
    run_arm,
    run_key,
)

STEPS = 2000
DIMS = {"d_model": 384, "num_layers": 6, "num_heads": 6}
MULTIPLES = (1, 2, 4)
WINDOW, MARGIN, FIRST = 201, 0.1, 200  # spike definition, fixed in muon-stress.md
SUMMARY_67 = Path("docs/recipes/results/speedrun-muon.summary.json")


def count_spikes(loss: list[float | None]) -> dict[str, int]:
    """Spikes of one run: step s >= FIRST is a spike step when its training loss exceeds the
    median of the WINDOW steps ending at s (s - 200 .. s) by more than MARGIN. `events` counts
    maximal runs of consecutive spike steps, so one excursion counts once."""
    steps, events, previous = 0, 0, False
    for s in range(FIRST, len(loss)):
        window = [x for x in loss[s - WINDOW + 1 : s + 1] if x is not None]
        current = loss[s]
        spike = current is not None and current > statistics.median(window) + MARGIN
        steps += spike
        events += spike and not previous
        previous = spike
    return {"events": events, "steps": steps}


def arms(tau: float) -> dict[str, dict[str, Any]]:
    return {
        "muon": {},
        "muon_clip": {"qk_clip": tau},
        "muon_perhead": {"muon_per_head": True},
    }


def best_lr() -> float:
    return float(json.loads(SUMMARY_67.read_text())["learning_rates"]["modern_muon"])


def one(
    corpus: Any,
    ledger: Path,
    work: Path,
    arm: str,
    flags: dict[str, Any],
    mult: int,
    seed: int,
    split: str,
) -> None:
    lr = best_lr() * mult
    if finished(ledger, run_key(f"{arm}_x{mult}", lr, seed, split)):
        return
    run_arm(
        corpus,
        arm=f"{arm}_x{mult}",
        flags=flags,
        dims=DIMS,
        lr=lr,
        seed=seed,
        steps=STEPS,
        split=split,
        ledger=ledger,
        work=work,
        optim="muon",
        constant_lr=True,
        train_kwargs={"log_max_logit": True},
    )


def summarise(ledger: Path, tau: float, seeds: list[int]) -> dict[str, Any]:
    rows = [r for r in read_ledger(ledger) if r["split"] == "test"]
    table: dict[str, Any] = {}
    for mult in MULTIPLES:
        for arm in arms(tau):
            runs = {}
            for r in rows:
                if r["arm"] == f"{arm}_x{mult}" and r["seed"] in seeds:
                    loss = r["step_loss"]
                    logit = [x for x in r["step_max_logit"] if x is not None]
                    runs[r["seed"]] = {
                        "diverged": r["status"] != "keep",
                        "bpb": r["bpb"],
                        "max_logit": max(logit) if logit else None,
                        "final_logit": logit[-1] if logit else None,
                        **{f"spike_{k}": v for k, v in count_spikes(loss).items()},
                    }
            table[f"{arm}_x{mult}"] = runs
    verdicts: dict[str, Any] = {}
    for mult in MULTIPLES:
        base = table[f"muon_x{mult}"]
        for arm in ("muon_clip", "muon_perhead"):
            other = table[f"{arm}_x{mult}"]
            for metric in ("spike_events", "max_logit", "bpb"):
                seeds_ok = sorted(
                    s
                    for s in set(base) & set(other)
                    if base[s][metric] is not None and other[s][metric] is not None
                )
                if len(seeds_ok) >= 2:
                    verdicts[f"{arm}_x{mult}/{metric}"] = compare(
                        [other[s][metric] for s in seeds_ok],
                        [base[s][metric] for s in seeds_ok],
                    ) | {"seeds": seeds_ok}
    return {"tau": tau, "base_lr": best_lr(), "runs": table, "verdicts": verdicts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["calibrate", "run"])
    parser.add_argument("--tau", type=float, default=0.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--ledger", default="docs/recipes/results/muon-stress.jsonl")
    parser.add_argument("--work", default="runs/muon-stress")
    args = parser.parse_args()
    ledger, work = Path(args.ledger), Path(args.work)
    corpus = load_corpus()
    if args.phase == "calibrate":
        for mult in MULTIPLES:
            one(corpus, ledger, work, "muon", {}, mult, 100, "val")
        peaks = []
        for r in read_ledger(ledger):
            if r["seed"] == 100:
                peaks += [x for x in r["step_max_logit"] if x is not None]
        peak = max(peaks)
        print(f"largest finite attention logit of the seed-100 runs: {peak:.3f}")
        print(f"tau = max(1, round(0.5 * peak)) = {max(1, round(0.5 * peak))}")
        return
    if args.tau <= 0:
        raise SystemExit("run needs --tau from the calibration (see muon-stress.md)")
    for seed in args.seeds:
        for mult in MULTIPLES:
            for arm, flags in arms(args.tau).items():
                one(corpus, ledger, work, arm, flags, mult, seed, "test")
    summary = summarise(ledger, args.tau, args.seeds)
    Path(args.ledger).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
