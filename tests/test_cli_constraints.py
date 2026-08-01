# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""Explicit distance-constraint behavior of the unified CLI."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ofold import cli


class TestCliPredConstraints:
    def test_pred_parser_accepts_constraints(self) -> None:
        default = cli._pred_parser().parse_args(["-i", "input.cif", "-m", "model"])
        assert default.constraints is None
        args = cli._pred_parser().parse_args(["-i", "input.cif", "-m", "model", "--constraints", "constraints.json"])
        assert args.constraints == "constraints.json"

    def test_predict_help_mentions_constraints(self, capsys) -> None:
        with pytest.raises(SystemExit) as exited:
            cli._pred_parser().parse_args(["--help"])
        assert exited.value.code == 0
        assert "--constraints" in capsys.readouterr().out

    def test_predict_forwards_constraints(self, tmp_path: Path, monkeypatch) -> None:
        calls: list[str] = []
        constraint = SimpleNamespace(first="A:1", second="B:2", min_distance=1.0, max_distance=4.0, weight=1.0)

        def fake_load_constraints(path):
            calls.append(path)
            return (constraint,)

        _install_constraints(monkeypatch, fake_load_constraints)
        folder = _install_predict_fakes(monkeypatch)

        constraints_path = tmp_path / "constraints.json"
        constraints_path.write_text("[]", encoding="utf-8")
        status = cli.predict(
            [
                "-i",
                "x.cif",
                "-m",
                "model",
                "-o",
                str(tmp_path),
                "--device",
                "cpu",
                "--constraints",
                str(constraints_path),
            ]
        )

        assert status == 0
        assert calls == [str(constraints_path)]
        assert len(folder.calls) == 1
        assert folder.calls[0][1]["constraints"] == (constraint,)

    @pytest.mark.parametrize("empty", [False, True])
    def test_predict_omits_constraints_when_absent_or_empty(self, tmp_path: Path, monkeypatch, empty: bool) -> None:
        _install_constraints(monkeypatch, lambda path: ())
        folder = _install_predict_fakes(monkeypatch)

        argv = ["-i", "x.cif", "-m", "model", "-o", str(tmp_path / ("empty" if empty else "none")), "--device", "cpu"]
        if empty:
            constraints_path = tmp_path / "constraints.json"
            constraints_path.write_text("[]", encoding="utf-8")
            argv += ["--constraints", str(constraints_path)]

        assert cli.predict(argv) == 0
        assert len(folder.calls) == 1
        assert "constraints" not in folder.calls[0][1]


class _FakeFolder:
    def __init__(self) -> None:
        self.model = SimpleNamespace(config=SimpleNamespace(template=None))
        self.processor = SimpleNamespace(config=SimpleNamespace(template_distogram=None))
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def __call__(self, structure, **kwargs):
        self.calls.append((structure, kwargs))
        return object()


def _install_predict_fakes(monkeypatch) -> _FakeFolder:
    import ofold.pipelines as pipelines_module
    import ofold.runners.dataset as dataset_module
    import ofold.runners.infer as infer_module
    from ofold.runners.dataset import InferenceCase

    structure = SimpleNamespace()

    class FakeRecord:
        def load_input(self, **kwargs):
            return InferenceCase(index=0, name="case", structure_path="x.cif", structure=structure)

    folder = _FakeFolder()
    monkeypatch.setattr(dataset_module, "resolve_records", lambda source: [FakeRecord()])
    monkeypatch.setattr(dataset_module, "build_msa_loader", lambda *args: None)
    monkeypatch.setattr(pipelines_module, "pipeline", lambda **kwargs: folder)
    monkeypatch.setattr(infer_module, "write_case_predictions", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        infer_module,
        "publish_inference_manifests",
        lambda output, results: Path(output) / "done.jsonl",
    )
    return folder


def _install_constraints(monkeypatch, loader) -> None:
    import ofold.pipelines as pipelines_module

    try:
        import ofold.pipelines.constraints as constraints_module
    except ImportError:
        constraints_module = types.ModuleType("ofold.pipelines.constraints")
        monkeypatch.setitem(sys.modules, "ofold.pipelines.constraints", constraints_module)
        monkeypatch.setattr(pipelines_module, "constraints", constraints_module, raising=False)
    monkeypatch.setattr(constraints_module, "load_constraints", loader)
