"""Shared driver of the Track 2 architecture experiments (issues #67 to #75).

One process trains many (arm, learning rate, seed) runs one after another on one GPU. Every run
uses the repo's `train` loop, scores the FINAL-step model on a fixed held-out text with
`leaderboard.score_text`, and appends one row to a JSONL ledger with `leaderboard.append_record`.
A run whose key is already in the ledger is skipped, so an interrupted queue resumes.

Data: the 50 MB TinyStories slice and the byte-BPE tokenizer of `runs/tokenizer.json` that the rest
of the repo uses, cut like `minigpt pretrain --corpus tinystories`: 90% train, then the held-out
10% split in half, first half = validation text (learning-rate search only), second half = test
text (the decision). Both texts are the decoded tokens, so every arm scores the same bytes.

Run from the repository root with `PYTHONPATH=src`; see the recipe of each issue for the queue.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from minigpt.bpe import BPETokenizer
from minigpt.cli import TOKENIZER_PATH, seed_everything, tinystories_splits
from minigpt.data import create_dataloader, split_val_test
from minigpt.leaderboard import append_record, git_commit, score_text
from minigpt.model import GPTConfig, GPTModel, count_parameters
from minigpt.stats import paired_difference, t_quantile
from minigpt.train import get_device, train

CONTEXT = 256
BATCH = 32
SCORE_BATCH = 32


@dataclass
class Corpus:
    tokenizer: BPETokenizer
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray
    texts: dict[str, str]  # "val" and "test": decoded held-out halves


def held_text(tok: BPETokenizer, ids: list[int]) -> str:
    """Decoded held-out half. The end-of-story marker is a special token in training but plain
    bytes to `score_text` (it encodes without special tokens), which no model has seen as bytes;
    it is replaced by a newline so every arm is scored on text it can model."""
    return tok.decode(ids).replace("<|endoftext|>", "\n")


def load_corpus(cache: Path = Path("data/raw/tinystories.ids.npy")) -> Corpus:
    """Token ids of the TinyStories slice (cached on disk) and the two held-out texts."""
    tok = BPETokenizer.load(TOKENIZER_PATH)
    if cache.exists():
        ids = np.load(cache).astype(np.int64)
    else:
        train_ids, held = tinystories_splits(tok)
        ids = np.asarray([*train_ids, *held], dtype=np.int64)
        np.save(cache, ids.astype(np.int32))
    n = int(len(ids) * 0.9)
    val, test = split_val_test(ids[n:].tolist())
    return Corpus(
        tokenizer=tok,
        train_ids=ids[:n],
        val_ids=np.asarray(val),
        test_ids=np.asarray(test),
        texts={"val": held_text(tok, val), "test": held_text(tok, test)},
    )


def run_key(arm: str, lr: float, seed: int, split: str) -> str:
    return f"{arm}|lr={lr:g}|seed={seed}|{split}"


def finished(ledger: Path, key: str) -> bool:
    if not ledger.exists():
        return False
    return any(
        json.loads(line).get("key") == key for line in ledger.read_text().splitlines() if line
    )


def read_ledger(ledger: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in ledger.read_text().splitlines() if line]


def make_config(corpus: Corpus, dims: dict[str, int], flags: dict[str, Any]) -> GPTConfig:
    """The shared modern block (RMSNorm, RoPE, SwiGLU, SDPA, no dropout) plus an arm's flags."""
    base: dict[str, Any] = {"norm": "rmsnorm", "pos_encoding": "rope", "mlp_type": "swiglu"}
    return GPTConfig(
        vocab_size=corpus.tokenizer.vocab_size,
        context_length=CONTEXT,
        dropout=0.0,
        use_sdpa=True,
        **dims,
        **(base | flags),
    )


def run_arm(
    corpus: Corpus,
    *,
    arm: str,
    flags: dict[str, Any],
    dims: dict[str, int],
    lr: float,
    seed: int,
    steps: int,
    split: str,
    ledger: Path,
    work: Path,
    optim: str = "adamw",
    constant_lr: bool = False,
    extra: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    train_loader: Any = None,
    keep_model: bool = False,
) -> tuple[dict[str, Any], GPTModel | None]:
    """Train one run, score its final-step model on `split` text and append the ledger row."""
    key = run_key(arm, lr, seed, split)
    device = get_device()
    seed_everything(seed)
    cfg = make_config(corpus, dims, flags)
    model = GPTModel(cfg)
    params, active = count_parameters(model), count_parameters(model, active=True)
    loader = train_loader or create_dataloader(
        corpus.train_ids, CONTEXT, BATCH, stride=1, shuffle=True, seed=seed
    )
    val_loader = create_dataloader(corpus.val_ids, CONTEXT, BATCH, shuffle=False, drop_last=False)
    ckpt_dir = work / key.replace("|", "_").replace("=", "")
    record: dict[str, Any] = {
        "key": key,
        "arm": arm,
        "seed": seed,
        "split": split,
        "lr": lr,
        "optim": optim,
        "steps": steps,
        "constant_lr": constant_lr,
        "batch": BATCH,
        "context": CONTEXT,
        "dims": dims,
        "flags": flags,
        "params": params,
        "active_params": active,
        "commit": git_commit(),
        **(extra or {}),
    }
    t0 = time.perf_counter()
    try:
        res = train(
            model,
            loader,
            val_loader,
            max_steps=steps,
            warmup_steps=0 if constant_lr else max(1, steps // 20),
            learning_rate=lr,
            eval_interval=max(1, steps // 5),
            checkpoint_dir=ckpt_dir,
            device=device,
            bf16=True,
            optim=optim,
            min_lr_ratio=1.0 if constant_lr else 0.1,
            **(train_kwargs or {}),
        )
        final_train = res["history"][-1]["train_loss"] if res["history"] else float("nan")
        bad = not math.isfinite(final_train)
        score = (
            None
            if bad
            else score_text(
                model, corpus.tokenizer, corpus.texts[split], CONTEXT, SCORE_BATCH, device
            )
        )
        if score is not None and not math.isfinite(score["bpb"]):
            score, bad = None, True
    except Exception:
        record |= {"status": "crash", "bpb": None, "error": traceback.format_exc()[-1500:]}
        append_record(ledger, record)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        raise
    record |= {
        "tokens_per_second": res["tokens_per_second"],
        "cuda_peak_bytes": res["cuda_peak_bytes"],
        "train_seconds": res["train_seconds"],
        "wall_seconds": time.perf_counter() - t0,
        "flops_per_token": res["flops_per_token"],
        "history": res["history"],
        "initial_val_loss": res["initial_val_loss"],
        "final_train_loss": final_train,
    }
    if score is None:
        record |= {"status": "crash", "bpb": None, "error": "non-finite loss during training"}
    else:
        record |= score | {"status": "keep"}
    append_record(ledger, record)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(
        f"{key}: bpb={record['bpb']} params={params:,} tok/s={res['tokens_per_second']:.0f}",
        flush=True,
    )
    return record, (model if keep_model else None)


def range_rule(arm: list[float], base: list[float], min_gap: float = 0.0) -> dict[str, Any]:
    """The repo's range rule: ranges must not overlap and the gap between them must exceed the
    wider range (and `min_gap`). Lower is better. `verdict` is arm_better, arm_worse or none."""
    lo_a, hi_a, lo_b, hi_b = min(arm), max(arm), min(base), max(base)
    wider = max(hi_a - lo_a, hi_b - lo_b)
    if hi_a < lo_b:
        gap, side = lo_b - hi_a, "arm_better"
    elif hi_b < lo_a:
        gap, side = lo_a - hi_b, "arm_worse"
    else:
        gap, side = 0.0, "none"
    ok = side != "none" and gap > wider and gap > min_gap
    return {
        "verdict": side if ok else "none",
        "gap": gap,
        "wider_range": wider,
        "overlap": side == "none",
    }


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tune_lr(
    corpus: Corpus,
    *,
    arm: str,
    ledger: Path,
    start: tuple[float, ...] = (5e-4, 1e-3, 2e-3),
    max_extensions: int = 2,
    seed: int = 100,
    **run_kwargs: Any,
) -> float:
    """Learning-rate search on validation text with one seed used nowhere else.

    Runs the three starting rates; while the best (lowest validation bits per byte of the
    final-step model) sits at an edge of the grid, adds the next rate (a factor 2) beyond it, at
    most `max_extensions` times in total. Returns the best rate, which is then fixed for the arm.
    Rows already in the ledger are reused, so an interrupted search resumes where it stopped.
    """
    grid = sorted(start)
    scores: dict[float, float] = {}

    def score(lr: float) -> float:
        key = run_key(arm, lr, seed, "val")
        if lr not in scores:
            if not finished(ledger, key):
                run_arm(corpus, arm=arm, lr=lr, seed=seed, split="val", ledger=ledger, **run_kwargs)
            rows = [r for r in read_ledger(ledger) if r["key"] == key]
            scores[lr] = rows[-1]["bpb"] if rows[-1]["bpb"] is not None else math.inf
        return scores[lr]

    extensions = 0
    while True:
        best = min(grid, key=score)
        if extensions >= max_extensions or grid[0] < best < grid[-1]:
            return best
        grid = sorted([*grid, best / 2 if best == grid[0] else best * 2])
        extensions += 1


def seed_scores(ledger: Path, arm: str, lr: float, split: str = "test") -> dict[int, float]:
    """bits per byte of each finished seed of an arm at a rate."""
    return {
        r["seed"]: r["bpb"]
        for r in read_ledger(ledger)
        if r["arm"] == arm and r["lr"] == lr and r["split"] == split and r["status"] == "keep"
    }


def compare(arm: list[float], base: list[float], min_gap: float = 0.0) -> dict[str, Any]:
    """Verdict of the range rule plus the paired difference (arm - base, same seeds) with its
    standard error from `stats.paired_difference` and a Student-t 95% interval (n - 1 df)."""
    out = range_rule(arm, base, min_gap)
    d = paired_difference(arm, base)
    half = t_quantile(0.975, d.n - 1) * d.se
    out |= {
        "per_seed_delta": [a - b for a, b in zip(arm, base, strict=True)],
        "mean_delta": d.mean,
        "se": d.se,
        "t_ci95": [d.mean - half, d.mean + half],
    }
    return out
