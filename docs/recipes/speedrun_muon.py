"""Issue #67: speedrun block crossed with Muon vs AdamW. See speedrun-muon.md for the protocol.

PYTHONPATH=src python docs/recipes/speedrun_muon.py [--seeds 0 1 2 3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from arch_exp import (
    Corpus,
    compare,
    finished,
    load_corpus,
    run_arm,
    run_key,
    seed_scores,
    tune_lr,
)

STEPS = 2000
BASE_DIMS = {"d_model": 384, "num_layers": 6, "num_heads": 6}
# value-embedding tables add 3 x 1024 x 384 parameters; d_ff 1536 -> 1280 pays for them
SPEED_DIMS = BASE_DIMS | {"d_ff": 1280}
SPEED_FLAGS = {
    "mlp_type": "relu2",
    "qk_norm": True,
    "value_embeddings": True,
    "residual_scalars": True,
    "logit_softcap": 15.0,
}
CELLS = {
    "modern_adamw": ({}, BASE_DIMS, "adamw"),
    "modern_muon": ({}, BASE_DIMS, "muon"),
    "speedrun_adamw": (SPEED_FLAGS, SPEED_DIMS, "adamw"),
    "speedrun_muon": (SPEED_FLAGS, SPEED_DIMS, "muon"),
}
CONTRASTS = [  # (name, arm cell, baseline cell)
    ("block, AdamW", "speedrun_adamw", "modern_adamw"),
    ("block, Muon", "speedrun_muon", "modern_muon"),
    ("optimizer, modern block", "modern_muon", "modern_adamw"),
    ("optimizer, speedrun block", "speedrun_muon", "speedrun_adamw"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--ledger", default="docs/recipes/results/speedrun-muon.jsonl")
    parser.add_argument("--work", default="runs/speedrun-muon")
    args = parser.parse_args()
    ledger, work = Path(args.ledger), Path(args.work)
    corpus: Corpus = load_corpus()
    chosen: dict[str, float] = {}
    for cell, (flags, dims, optim) in CELLS.items():
        common = dict(flags=flags, dims=dims, steps=STEPS, work=work, optim=optim)
        chosen[cell] = tune_lr(corpus, arm=cell, ledger=ledger, **common)
        print(f"{cell}: best learning rate {chosen[cell]:g}", flush=True)
    for seed in args.seeds:
        for cell, (flags, dims, optim) in CELLS.items():
            if finished(ledger, run_key(cell, chosen[cell], seed, "test")):
                continue
            run_arm(
                corpus,
                arm=cell,
                flags=flags,
                dims=dims,
                lr=chosen[cell],
                seed=seed,
                steps=STEPS,
                split="test",
                ledger=ledger,
                work=work,
                optim=optim,
            )
    scores = {c: seed_scores(ledger, c, chosen[c]) for c in CELLS}
    summary = {"learning_rates": chosen, "bpb": scores, "contrasts": {}}
    for name, arm, base in CONTRASTS:
        seeds = sorted(set(scores[arm]) & set(scores[base]))
        a, b = [scores[arm][s] for s in seeds], [scores[base][s] for s in seeds]
        summary["contrasts"][name] = compare(a, b)
    print(json.dumps(summary, indent=1))
    Path(args.ledger).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
