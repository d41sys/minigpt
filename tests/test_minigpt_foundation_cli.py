import json
import math
from pathlib import Path

import pytest
import torch

import minigpt.cli as cli
from minigpt.bpe import BPETokenizer
from minigpt.model import GPTConfig, GPTModel
from minigpt.train import save_checkpoint


def test_score_text_records_partial_window_and_model_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = BPETokenizer()
    tok.initialize()
    monkeypatch.setattr(cli, "load_tokenizer", lambda: tok)
    monkeypatch.setattr(cli, "get_device", lambda: torch.device("cpu"))
    model = GPTModel(
        GPTConfig(vocab_size=tok.vocab_size, context_length=4, d_model=8, num_layers=1, num_heads=2)
    )
    for parameter in model.parameters():
        parameter.data.zero_()
    ckpt, source = tmp_path / "model.pt", tmp_path / "input.txt"
    save_checkpoint(ckpt, model, None, 0, 0.0)
    source.write_text("你好a", encoding="utf-8")
    ledger = tmp_path / "scores.jsonl"
    args = cli.build_parser().parse_args(
        [
            "score-text",
            "--checkpoint",
            str(ckpt),
            "--text",
            str(source),
            "--ledger",
            str(ledger),
            "--arm",
            "uniform",
            "--seed",
            "3",
        ]
    )
    args.func(args)
    record = json.loads(ledger.read_text())
    assert record["bpb"] == pytest.approx(math.log2(tok.vocab_size), abs=1e-6)
    assert record["tokens"] == 7 and record["bytes"] == 7
    assert record["arm"] == "uniform" and record["seed"] == 3
    assert record["context_length"] == 4


def test_data_clean_command_writes_filtered_corpus_and_report(tmp_path: Path) -> None:
    source, output, report = (tmp_path / name for name in ("in.jsonl", "out.jsonl", "report.json"))
    text = "A deliberately long example of normal training text, unique enough to retain."
    source.write_text("\n".join(json.dumps({"text": value}) for value in [text, text]) + "\n")
    args = cli.build_parser().parse_args(
        [
            "data-clean",
            "--input",
            str(source),
            "--output",
            str(output),
            "--report",
            str(report),
        ]
    )
    args.func(args)
    assert [json.loads(row)["text"] for row in output.read_text().splitlines()] == [text]
    assert json.loads(report.read_text())
