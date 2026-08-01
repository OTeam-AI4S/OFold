# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""CLI inference exit codes for success, failure, partial success, and input errors."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ofold import cli
from ofold.errors import RequestRef, fail
from ofold.results import FoldPrediction, FoldResult, Score
from ofold.runners.dataset import InferenceCase


class _Record:
    def __init__(self, index: int, name: str, structure: Any) -> None:
        self.index = index
        self.name = name
        self.structure = structure
        self.structure_path = f"{name}.cif"

    def load_input(self, **kwargs: Any) -> InferenceCase:
        del kwargs
        return InferenceCase(
            index=self.index, name=self.name, structure_path=self.structure_path, structure=self.structure
        )


class _Folder:
    def __init__(self, fail: set[int] | None = None) -> None:
        self.fail = fail or set()
        self.model = SimpleNamespace(config=SimpleNamespace(template=None))
        self.processor = SimpleNamespace(config=SimpleNamespace(template_distogram=None))

    def __call__(self, structure, **kwargs: Any) -> FoldResult:
        seed = kwargs.get("seed")
        if id(structure) in self.fail:
            fail("search_binary_missing", RequestRef("nhmmer", "missing"))
        return FoldResult(
            (
                FoldPrediction(
                    structure,
                    scores={"ranking_score": Score(float(seed or 0) + 0.5, preferred="higher")},
                ),
            )
        )


def _install(monkeypatch, records: list[_Record], folder: _Folder) -> None:
    import ofold.pipelines as pipelines
    import ofold.runners.dataset as dataset

    monkeypatch.setattr(dataset, "resolve_records", lambda source: records)
    monkeypatch.setattr(dataset, "build_msa_loader", lambda *args: None)
    monkeypatch.setattr(pipelines, "pipeline", lambda **kwargs: folder)


def _predict(output: Path, *extra: str) -> int:
    return cli.predict(["-i", "input", "-m", "model", "-o", str(output), "--device", "cpu", *extra])


def test_exit_code_all_success(peptide, tmp_path, monkeypatch) -> None:
    _install(monkeypatch, [_Record(0, "case", peptide("ALA"))], _Folder())
    assert _predict(tmp_path / "out", "-s", "7") == 0


def test_exit_code_all_failed_with_allow_incomplete(peptide, tmp_path, monkeypatch) -> None:
    structure = peptide("ALA")
    _install(monkeypatch, [_Record(0, "case", structure)], _Folder(fail={id(structure)}))
    assert _predict(tmp_path / "out", "-s", "7", "--allow-incomplete") == 1


def test_exit_code_partial_and_compat_flag(peptide, tmp_path, monkeypatch) -> None:
    first, second = peptide("ALA"), peptide("GLY")
    records = [_Record(0, "first", first), _Record(1, "second", second)]
    _install(monkeypatch, records, _Folder(fail={id(second)}))
    assert _predict(tmp_path / "out", "-s", "7", "--allow-incomplete") == 3
    assert _predict(tmp_path / "out2", "-s", "7", "--allow-incomplete", "--partial-success-exit-zero") == 0


def test_exit_code_input_config_error(monkeypatch, tmp_path, capsys) -> None:
    import ofold.pipelines as pipelines
    import ofold.runners.dataset as dataset

    monkeypatch.setattr(dataset, "resolve_records", lambda source: [])
    monkeypatch.setattr(pipelines, "pipeline", lambda **kwargs: _Folder())
    assert _predict(tmp_path / "out", "--dtype", "int8") == 2
    assert "Unsupported inference dtype" in capsys.readouterr().err


def test_missing_input_fails_before_the_model_is_loaded(monkeypatch, tmp_path, capsys) -> None:
    import ofold.pipelines as pipelines

    def load_model(**kwargs: Any) -> _Folder:
        raise AssertionError("the model was loaded before the input was validated")

    monkeypatch.setattr(pipelines, "pipeline", load_model)
    argv = ["-i", str(tmp_path / "missing.json"), "-m", "model", "-o", str(tmp_path / "out"), "--device", "cpu"]
    assert cli.predict(argv) == 2
    assert "ofold pred: error" in capsys.readouterr().err
