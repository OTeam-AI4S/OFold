# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""CLI confidence, matrix, top-k, and ranking export controls for ``ofold pred``."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ofold import cli
from ofold.data.molecular import ComponentRef
from ofold.results import FoldPrediction, FoldResult, Metric, PairMetric, Score
from ofold.runners.dataset import InferenceCase


class _FakeRecord:
    def __init__(self, index: int, name: str, structure: Any) -> None:
        self.index = index
        self.name = name
        self.structure = structure
        self.structure_path = f"{name}.cif"

    def load_input(self, **kwargs: Any) -> InferenceCase:
        del kwargs
        return InferenceCase(
            index=self.index,
            name=self.name,
            structure_path=self.structure_path,
            structure=self.structure,
        )


class _ExportFolder:
    def __init__(self, calls: list[tuple[Any, dict[str, Any]]], *, omit_score: str | None = None) -> None:
        self.calls = calls
        self.omit_score = omit_score
        self.model = SimpleNamespace(config=SimpleNamespace(template=None))
        self.processor = SimpleNamespace(config=SimpleNamespace(template_distogram=None))

    def __call__(self, structure: Any, **kwargs: Any) -> FoldResult:
        self.calls.append((structure, kwargs))
        seed = int(kwargs.get("seed") or 0)
        samples = int(kwargs.get("num_samples", 1))
        predictions = []
        for index in range(samples):
            scores = {
                "ranking_score": Score(seed + float(index) / 10.0, preferred="higher"),
                "quality": Score(float(index) + seed / 100.0, preferred="higher"),
                "rmsd": Score(float(samples - index) + seed / 100.0, preferred="lower"),
            }
            if self.omit_score is not None:
                scores.pop(self.omit_score, None)
            predictions.append(
                FoldPrediction(
                    structure=structure,
                    scores=scores,
                    metrics={"plddt": Metric(np.array([0.8], dtype=np.float32), ("A",))},
                    pair_metrics={
                        "pae": PairMetric(
                            np.array([[0.1]], dtype=np.float32),
                            (ComponentRef("A", 0),),
                            (ComponentRef("A", 0),),
                            unit="Å",
                        ),
                        "contact_probs": PairMetric(
                            np.array([[1.0]], dtype=np.float32),
                            (ComponentRef("A", 0),),
                            (ComponentRef("A", 0),),
                        ),
                    },
                )
            )
        return FoldResult(tuple(predictions))


def _install(monkeypatch, records: list[_FakeRecord], folder: _ExportFolder) -> None:
    import ofold.pipelines as pipelines_module
    import ofold.runners.dataset as dataset_module

    monkeypatch.setattr(dataset_module, "resolve_records", lambda source: records)
    monkeypatch.setattr(dataset_module, "build_msa_loader", lambda *args: None)
    monkeypatch.setattr(pipelines_module, "pipeline", lambda **kwargs: folder)


def _predict(output: Path, *extra: str) -> int:
    return cli.predict(["-i", "input", "-m", "model", "-o", str(output), "--device", "cpu", *extra])


def _rows(output: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_predict_forwards_export_options(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    calls: list[tuple[Any, dict[str, Any]]] = []
    _install(monkeypatch, records, _ExportFolder(calls))
    import ofold.runners.infer as infer_module

    captured: dict[str, Any] = {}

    def fake_write(*args: Any, **kwargs: Any) -> list[Any]:
        del args
        captured.update(kwargs)
        return []

    monkeypatch.setattr(infer_module, "write_case_predictions", fake_write)
    output = tmp_path / "out"
    assert (
        _predict(
            output,
            "-s",
            "7",
            "--no-save-confidence",
            "--save-full-confidence",
            "--save-pae",
            "--save-pde",
            "--save-contact-probs",
            "--save-top-k",
            "2",
            "--rank-by",
            "quality",
        )
        == 0
    )
    assert captured["save_confidence"] is False
    assert captured["save_full_confidence"] is True
    assert captured["save_pae"] is True
    assert captured["save_pde"] is True
    assert captured["save_contact_probs"] is True
    assert captured["top_k"] == 2
    assert captured["rank_by"] == "quality"


def test_pred_parser_confidence_defaults() -> None:
    args = cli._pred_parser().parse_args(["-i", "input.cif", "-m", "./ofold-medium"])
    assert args.save_confidence is True
    assert args.save_full_confidence is False
    assert args.save_pae is False
    assert args.save_pde is False
    assert args.save_contact_probs is False
    assert args.save_top_k is None
    assert args.rank_by is None


def test_pred_parser_confidence_options() -> None:
    parser = cli._pred_parser()
    args = parser.parse_args(
        [
            "-i",
            "input.cif",
            "-m",
            "./ofold-medium",
            "--no-save-confidence",
            "--save-full-confidence",
            "--save-pae",
            "--save-pde",
            "--save-contact-probs",
            "--save-top-k",
            "3",
            "--rank-by",
            "rmsd",
        ]
    )
    assert args.save_confidence is False
    assert args.save_full_confidence is True
    assert args.save_pae is True
    assert args.save_pde is True
    assert args.save_contact_probs is True
    assert args.save_top_k == 3
    assert args.rank_by == "rmsd"
    assert parser.parse_args(["-i", "x", "-m", "m", "--save-confidence"]).save_confidence is True
    assert (
        parser.parse_args(["-i", "x", "-m", "m", "--no-save-confidence", "--save-confidence"]).save_confidence is True
    )


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_pred_parser_rejects_invalid_top_k(value: str) -> None:
    parser = cli._pred_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "input.cif", "-m", "./ofold-medium", "--save-top-k", value])


def test_predict_defaults_write_compact_confidence_without_matrices(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    calls: list[tuple[Any, dict[str, Any]]] = []
    _install(monkeypatch, records, _ExportFolder(calls))
    output = tmp_path / "out"
    assert _predict(output, "-s", "7", "--num-samples", "2") == 0
    rows = _rows(output)
    assert [row["sample"] for row in rows] == ["1", "0"]
    assert [row["rank"] for row in rows] == [1, 2]
    assert not list(output.rglob("*.matrices.npz"))
    for row in rows:
        assert row["confidence_path"]
        assert "matrices_path" not in row
        document = json.loads((output / row["confidence_path"]).read_text(encoding="utf-8"))
        assert "values" not in document["metrics"]["plddt"]
        assert "matrices" not in document


def test_predict_exports_selected_matrices_top_k_and_rank_by(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    calls: list[tuple[Any, dict[str, Any]]] = []
    _install(monkeypatch, records, _ExportFolder(calls))
    output = tmp_path / "out"
    argc = [
        "-s",
        "7",
        "9",
        "--num-samples",
        "2",
        "--rank-by",
        "quality",
        "--save-top-k",
        "1",
        "--save-pae",
        "--save-contact-probs",
    ]
    assert _predict(output, *argc) == 0
    assert len(calls) == 2
    rows = _rows(output)
    assert len(rows) == 1
    assert rows[0]["rank"] == 1
    assert rows[0]["confidence_path"]
    assert rows[0]["matrices_path"]
    document = json.loads((output / rows[0]["confidence_path"]).read_text(encoding="utf-8"))
    assert document["rank"] == 1
    assert "values" not in document["metrics"]["plddt"]
    assert set(document["matrices"]["metrics"]) == {"contact_probs", "pae"}
    with np.load(output / rows[0]["matrices_path"]) as arrays:
        assert set(arrays.files) == {"contact_probs", "pae"}
    candidate_dir = output / "structures" / "000000"
    assert len(list(candidate_dir.glob("*.cif"))) == 1
    assert len(list(candidate_dir.glob("*.confidence.json"))) == 1
    assert len(list(candidate_dir.glob("*.matrices.npz"))) == 1


def test_predict_no_save_confidence_writes_only_matrix_bundle(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    calls: list[tuple[Any, dict[str, Any]]] = []
    _install(monkeypatch, records, _ExportFolder(calls))
    output = tmp_path / "out"
    assert _predict(output, "-s", "7", "--no-save-confidence", "--save-pae") == 0
    rows = _rows(output)
    assert len(rows) == 1
    assert "confidence_path" not in rows[0]
    assert rows[0]["matrices_path"]
    assert not list(output.rglob("*.confidence.json"))
    with np.load(output / rows[0]["matrices_path"]) as arrays:
        assert set(arrays.files) == {"pae"}


def test_predict_rank_by_lower_prefers_smallest_score(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    calls: list[tuple[Any, dict[str, Any]]] = []
    _install(monkeypatch, records, _ExportFolder(calls))
    output = tmp_path / "out"
    assert _predict(output, "-s", "7", "--num-samples", "2", "--rank-by", "rmsd") == 0
    rows = _rows(output)
    assert [row["sample"] for row in rows] == ["1", "0"]
    assert [row["rank"] for row in rows] == [1, 2]
    assert rows[0]["ranking_score"] > rows[1]["ranking_score"]


def test_predict_rank_by_missing_score_fails_clearly(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    calls: list[tuple[Any, dict[str, Any]]] = []
    _install(monkeypatch, records, _ExportFolder(calls, omit_score="quality"))
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="rank_by score 'quality' is missing"):
        _predict(output, "-s", "7", "--rank-by", "quality")
    assert not list(output.rglob("*.cif"))
