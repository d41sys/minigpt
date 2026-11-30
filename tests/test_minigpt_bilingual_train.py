"""Train both real tiny models: language mixing and fixed-byte scoring must reach consumers."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from minigpt.bilingual_train import train_bilingual
from minigpt.train import load_model


def _data(root: Path) -> Path:
    root.mkdir()
    for lang, prefix in (("en", "English"), ("vi", "Việt")):
        for split, n in (("train", 12), ("val", 2), ("test", 2)):
            rows = [
                {
                    "text": " ".join(f"{prefix}{split}{i}{letter}" for letter in "abcdef")
                    + ("\r\nfinish" if split == "test" else "")
                }
                for i in range(n)
            ]
            (root / f"{lang}.{split}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
    return root


def _options() -> dict[str, Any]:
    return {
        "steps": 2,
        "seeds": (0,),
        "context": 8,
        "width": 16,
        "layers": 1,
        "heads": 2,
        "vocab_size": 280,
        "batch_size": 2,
        "dtype": "fp32",
        "tokenizer_bytes": 1000,
        "workers": 1,
        "device": torch.device("cpu"),
    }


def test_real_mixed_model_differs_and_scores_exact_test_bytes(tmp_path: Path) -> None:
    data, out = _data(tmp_path / "data"), tmp_path / "run"
    result = train_bilingual(data, out, **_options())
    english = load_model(out / "english.s0/last.pt", device=torch.device("cpu"))
    mixed = load_model(out / "mixed.s0/last.pt", device=torch.device("cpu"))
    assert not torch.equal(english.wte.weight, mixed.wte.weight)
    for run in result["runs"]:
        for lang in ("en", "vi"):
            raw = (out / f"{lang}.test.txt").read_bytes()
            assert b"\r\n" in raw
            assert run["test"][lang]["text_sha256"] == hashlib.sha256(raw).hexdigest()
            assert run["test"][lang]["bytes"] == len(raw)
        assert result["comparison"]["vi"]["verdict"] == "insufficient_seeds"
    (data / "vi.test.jsonl").write_text('{"text":"a different held-out test"}\n')
    with pytest.raises(ValueError, match="settings/data/source commit changed"):
        train_bilingual(data, out, **_options())


def test_nonempty_output_directory_is_not_overwritten(tmp_path: Path) -> None:
    data, out = _data(tmp_path / "data"), tmp_path / "occupied"
    out.mkdir()
    sentinel = out / "tokenizer.json"
    sentinel.write_text("keep this unrelated tokenizer")
    with pytest.raises(ValueError, match="not empty"):
        train_bilingual(data, out, **_options())
    assert sentinel.read_text() == "keep this unrelated tokenizer"
