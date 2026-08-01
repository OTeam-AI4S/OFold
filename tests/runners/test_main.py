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
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Behavior of ofold.runners.__main__."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ofold.runners import __main__ as cli


class TestRunnerCli:
    def test_offline_unranked_predictions(self, tmp_path: Path, artifact: Path, manifest, capsys) -> None:
        predictions = manifest(
            *({"case_id": artifact.stem, "sample": sample, "prediction_path": artifact.name} for sample in (0, 1))
        )
        config = tmp_path / "eval.yaml"
        config.write_text(
            json.dumps(
                {
                    "stack": "torch",
                    "device": "cpu",
                    "data": {"val": str(artifact), "infer": str(tmp_path / "unused.safetensors")},
                    "eval": {"predictions": str(predictions), "metrics": ["lddt"]},
                    "logging": {"enabled": False},
                    "workspace": {"root": str(tmp_path / "ws")},
                }
            ),
            encoding="utf-8",
        )

        assert cli.evaluate(["-c", str(config)]) == 0
        output = capsys.readouterr().out
        assert json.loads(output[output.index("{") :]) == {"val": {"lddt": None, "best_lddt": 1.0}}

    def test_metrics_require_names(self) -> None:
        with pytest.raises(ValueError, match="unsupported metric"):
            cli.evaluate(["--model.architecture", "ofold", "--eval.metrics", "l", "d", "d", "t"])

    def test_eval_requires_split(self, tmp_path: Path, artifact: Path) -> None:
        with pytest.raises(ValueError, match="requires at least one evaluation split"):
            cli.evaluate(
                [
                    "--stack",
                    "torch",
                    "--device",
                    "cpu",
                    "--model.architecture",
                    "ofold",
                    "--data.train",
                    str(artifact),
                    "--logging.enabled",
                    "false",
                    "--workspace.dir",
                    str(tmp_path / "ws"),
                ]
            )
