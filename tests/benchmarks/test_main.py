# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.benchmarks.__main__."""

from __future__ import annotations

from pathlib import Path

import pytest

from ofold.benchmarks import FoldBench
from ofold.benchmarks import __main__ as cli


class TestBenchmarkCli:
    def test_score_device(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        calls: list[dict] = []

        def run(workflow, **settings):
            del workflow
            calls.append(settings)
            return settings["output_dir"] / "evaluation"

        monkeypatch.setattr(FoldBench, "run", run)
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        code = cli.main(["run", "foldbench", "--model", "mock", "--output", str(tmp_path), "--score-device", "cpu"])
        assert code == 0
        assert calls[0]["device"] == "cuda"
        assert calls[0]["score_device"] == "cpu"

    def test_predict_phase(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        calls: list[dict] = []

        def predict(workflow, **settings):
            del workflow
            calls.append(settings)
            return settings["output_dir"] / "predictions.jsonl"

        monkeypatch.setattr(FoldBench, "predict", predict)
        code = cli.main(
            [
                "predict",
                "foldbench",
                "--model",
                "mock",
                "--output",
                str(tmp_path),
                "--device",
                "cpu",
                "--precision",
                "bf16",
            ]
        )
        assert code == 0
        assert calls[0]["device"] == "cpu"
        assert calls[0]["precision"] == "bf16"

    @pytest.mark.parametrize("command", ["run", "score"])
    def test_help_flags(self, command: str, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as error:
            cli.main([command, "foldbench", "--help"])
        assert error.value.code == 0
        assert "--workers" in capsys.readouterr().out
