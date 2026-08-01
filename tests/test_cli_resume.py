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

r"""Automatic resume behavior of ``ofold pred`` and its progress files."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ofold import __version__, cli
from ofold.errors import RequestRef, fail
from ofold.results import FoldPrediction, FoldResult, Score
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


class _FakeFolder:
    def __init__(
        self,
        calls: list[tuple[Any, int | None, int | None]],
        *,
        fail_after: int | None = None,
        version: str = "v1",
        fail_structures: set[int] | None = None,
    ) -> None:
        self.calls = calls
        self.fail_after = fail_after
        self.source = Path(version)
        self.fail_structures = fail_structures or set()
        self.model = SimpleNamespace(config=SimpleNamespace(template=None))
        self.processor = SimpleNamespace(config=SimpleNamespace(template_distogram=None))

    def __call__(self, structure, **kwargs):
        seed = kwargs.get("seed")
        samples = kwargs.get("num_samples", 1)
        self.calls.append((structure, seed, samples))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise RuntimeError("interrupted")
        if id(structure) in self.fail_structures:
            fail("search_binary_missing", RequestRef("nhmmer", "missing"))
        predictions = tuple(
            FoldPrediction(
                structure,
                scores={"ranking_score": Score(float(seed or 0) + 0.1 * (samples - index), preferred="higher")},
            )
            for index in range(samples)
        )
        return FoldResult(predictions)


def _install(monkeypatch, records: list[_FakeRecord], folder: _FakeFolder) -> None:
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


def _failures(output: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (output / "inference-failures.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_cli_resumes_completed_case_after_interruption(peptide, tmp_path: Path, monkeypatch) -> None:
    first_structure, second_structure = peptide("ALA"), peptide("GLY")
    records = [_FakeRecord(0, "first", first_structure), _FakeRecord(1, "second", second_structure)]
    output = tmp_path / "out"
    calls: list[tuple[Any, int | None, int | None]] = []
    folder = _FakeFolder(calls, fail_after=1)
    _install(monkeypatch, records, folder)

    with pytest.raises(RuntimeError, match="interrupted"):
        _predict(output, "-s", "7")
    assert len(calls) == 2 and calls[0][0] is first_structure and calls[1][0] is second_structure
    assert (output / "progress/000000/7.json").is_file()
    assert not (output / "predictions.jsonl").exists()

    resumed_calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(resumed_calls))
    assert _predict(output, "-s", "7") == 0
    assert [(call[0] is second_structure, call[1]) for call in resumed_calls] == [(True, 7)]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ofold_version"] == __version__
    assert manifest["inference_backend"]["device"] == "cpu"
    rows = _rows(output)
    assert [row["case_id"] for row in rows] == ["first", "second"]
    assert all(row["rank"] == 1 for row in rows)
    assert all(row["confidence_path"] and (output / row["confidence_path"]).is_file() for row in rows)
    assert _failures(output) == []
    assert (output / "progress/000001/7.json").is_file()

    replay_calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(replay_calls))
    assert _predict(output, "-s", "7") == 0
    assert replay_calls == []
    assert _rows(output) == rows


def test_cli_resumes_partial_seeds_and_reranks_case(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    output = tmp_path / "out"
    calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(calls, fail_after=1))

    with pytest.raises(RuntimeError, match="interrupted"):
        _predict(output, "-s", "7", "9", "--num-samples", "2")
    assert [(call[1], call[2]) for call in calls] == [(7, 2), (9, 2)]
    assert (output / "progress/000000/7.json").is_file()

    resumed_calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(resumed_calls))
    assert _predict(output, "-s", "7", "9", "--num-samples", "2") == 0
    assert [(call[1], call[2]) for call in resumed_calls] == [(9, 2)]

    rows = _rows(output)
    assert [(row["seed"], row["sample"], row["rank"]) for row in rows] == [
        ("9", "0", 1),
        ("9", "1", 2),
        ("7", "0", 3),
        ("7", "1", 4),
    ]
    for row in rows:
        assert (output / row["prediction_path"]).is_file()
        assert row["confidence_path"] and (output / row["confidence_path"]).is_file()
        confidence = json.loads((output / row["confidence_path"]).read_text(encoding="utf-8"))
        assert confidence["rank"] == row["rank"]

    replay_calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(replay_calls))
    assert _predict(output, "-s", "7", "9", "--num-samples", "2") == 0
    assert replay_calls == []


@pytest.mark.parametrize("damage", ["prediction", "confidence"])
def test_cli_recomputes_seed_with_corrupt_or_missing_output(peptide, tmp_path: Path, monkeypatch, damage: str) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    output = tmp_path / "out"
    calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(calls))
    assert _predict(output, "-s", "7", "--num-samples", "2") == 0
    assert [(call[1], call[2]) for call in calls] == [(7, 2)]
    row = _rows(output)[0]
    relative = row["prediction_path"] if damage == "prediction" else row["confidence_path"]
    assert relative is not None
    path = output / relative
    if damage == "prediction":
        path.write_text("corrupt", encoding="utf-8")
    else:
        path.unlink()

    resumed_calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(resumed_calls))
    assert _predict(output, "-s", "7", "--num-samples", "2") == 0
    assert [(call[1], call[2]) for call in resumed_calls] == [(7, 2)]
    assert len(_rows(output)) == 2
    assert path.is_file()
    if damage == "confidence":
        json.loads(path.read_text(encoding="utf-8"))


def test_cli_signature_mismatch_recomputes_options_model_and_seed(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]

    options_output = tmp_path / "options"
    calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(calls))
    assert _predict(options_output, "-s", "7", "--num-samples", "1") == 0
    assert [(call[1], call[2]) for call in calls] == [(7, 1)]
    calls.clear()
    assert _predict(options_output, "-s", "7", "--num-samples", "2") == 0
    assert [(call[1], call[2]) for call in calls] == [(7, 2)]
    assert len(_rows(options_output)) == 2

    model_output = tmp_path / "model"
    calls.clear()
    _install(monkeypatch, records, _FakeFolder(calls, version="v1"))
    assert _predict(model_output, "-s", "7", "--num-samples", "1") == 0
    calls.clear()
    _install(monkeypatch, records, _FakeFolder(calls, version="v2"))
    assert _predict(model_output, "-s", "7", "--num-samples", "1") == 0
    assert [(call[1], call[2]) for call in calls] == [(7, 1)]

    seed_output = tmp_path / "seed"
    calls.clear()
    _install(monkeypatch, records, _FakeFolder(calls))
    assert _predict(seed_output, "-s", "7", "--num-samples", "1") == 0
    calls.clear()
    assert _predict(seed_output, "-s", "9", "--num-samples", "1") == 0
    assert [(call[1], call[2]) for call in calls] == [(9, 1)]
    assert [row["seed"] for row in _rows(seed_output)] == ["9"]


def test_cli_no_resume_recomputes_all(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    output = tmp_path / "out"
    calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(calls))
    assert _predict(output, "-s", "7", "9", "--num-samples", "1") == 0
    assert [call[1] for call in calls] == [7, 9]

    calls.clear()
    assert _predict(output, "-s", "7", "9", "--num-samples", "1", "--no-resume") == 0
    assert [call[1] for call in calls] == [7, 9]
    assert len(_rows(output)) == 2


def test_cli_allow_incomplete_preserves_failures_and_retries_failed_seed(peptide, tmp_path: Path, monkeypatch) -> None:
    first_structure, second_structure = peptide("ALA"), peptide("GLY")
    records = [_FakeRecord(0, "first", first_structure), _FakeRecord(1, "second", second_structure)]
    output = tmp_path / "out"
    calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(calls, fail_structures={id(second_structure)}))
    assert _predict(output, "-s", "7", "--allow-incomplete") == 3
    assert len(calls) == 2
    assert [row["case_id"] for row in _rows(output)] == ["first"]
    failures = _failures(output)
    assert [(row["case_id"], row["seed"]) for row in failures] == [("second", 7)]

    resume_calls: list[tuple[Any, int | None, int | None]] = []
    _install(
        monkeypatch,
        records,
        _FakeFolder(resume_calls, fail_structures={id(second_structure)}),
    )
    assert _predict(output, "-s", "7", "--allow-incomplete") == 3
    assert [(call[0] is second_structure, call[1]) for call in resume_calls] == [(True, 7)]
    assert [row["case_id"] for row in _rows(output)] == ["first"]
    assert [(row["case_id"], row["seed"]) for row in _failures(output)] == [("second", 7)]

    final_calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(final_calls))
    assert _predict(output, "-s", "7", "--allow-incomplete") == 0
    assert [(call[0] is second_structure, call[1]) for call in final_calls] == [(True, 7)]
    assert [row["case_id"] for row in _rows(output)] == ["first", "second"]
    assert _failures(output) == []


def test_cli_resume_signature_tracks_export_options(peptide, tmp_path: Path, monkeypatch) -> None:
    structure = peptide("ALA")
    records = [_FakeRecord(0, "case", structure)]
    output = tmp_path / "out"
    calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(calls))
    args = ["-s", "7", "--num-samples", "2", "--save-top-k", "1", "--rank-by", "ranking_score"]
    assert _predict(output, *args) == 0
    assert [(call[1], call[2]) for call in calls] == [(7, 2)]
    rows = _rows(output)
    assert len(rows) == 1 and rows[0]["rank"] == 1

    replay_calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(replay_calls))
    assert _predict(output, *args) == 0
    assert replay_calls == []
    assert _rows(output) == rows

    changed_calls: list[tuple[Any, int | None, int | None]] = []
    _install(monkeypatch, records, _FakeFolder(changed_calls))
    assert _predict(output, *args, "--save-pde") == 0
    assert [(call[1], call[2]) for call in changed_calls] == [(7, 2)]
    assert _rows(output)[0]["rank"] == 1


def test_top_k_changes_seeds(peptide, tmp_path, monkeypatch):
    calls = []
    _install(monkeypatch, [_FakeRecord(0, "case", peptide("ALA"))], _FakeFolder(calls))
    args = ["--num-samples", "2", "--save-top-k", "1"]
    assert _predict(tmp_path, "-s", "7", "9", *args) == 0
    assert [row["seed"] for row in _rows(tmp_path)] == ["9"]
    calls.clear()
    assert _predict(tmp_path, "-s", "7", "9", *args) == 0
    assert not calls
    assert _predict(tmp_path, "-s", "7", *args) == 0
    assert [(row["seed"], row["sample"]) for row in _rows(tmp_path)] == [("7", "0")]
    assert [call[1] for call in calls] == [7]


def test_resume_common_score(peptide, tmp_path, monkeypatch):
    class Folder(_FakeFolder):
        def __call__(self, structure, *, seed, **options):
            self.calls.append(seed)
            scores = {"ptm": Score(0.2 if seed == 7 else 0.7, preferred="higher")}
            if seed == 7:
                scores["ranking_score"] = Score(0.9, preferred="higher")
            return FoldResult((FoldPrediction(structure, scores=scores),))

    calls = []
    _install(monkeypatch, [_FakeRecord(0, "case", peptide("ALA"))], Folder(calls))
    assert _predict(tmp_path, "-s", "7") == 0
    assert _predict(tmp_path, "-s", "7", "9") == 0
    assert calls == [7, 9]
    rows = _rows(tmp_path)
    assert [(r["seed"], r["ranking_score"]) for r in rows] == [("9", 0.7), ("7", 0.2)]
    for row in rows:
        confidence = json.loads((tmp_path / row["confidence_path"]).read_text())
        assert (confidence["rank"], confidence["ranking_score"]) == (row["rank"], row["ranking_score"])
