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

from __future__ import annotations

from pathlib import Path

import pytest

from ofold.runners.config import DatasetConfig, EvalConfig, InferConfig, RunnerConfig

STRUCTURE = Path(__file__).resolve().parents[2] / "examples" / "data" / "tripeptide.pdb"


class TestDatasetConfig:
    def test_structure_options(self) -> None:
        with pytest.raises(ValueError, match="offline preparation"):
            DatasetConfig({"source": str(STRUCTURE), "structure": {"model": 1}})

    def test_processing(self) -> None:
        config = DatasetConfig({"processing": {"filter_by_occupancy": False}})

        assert not config.processing.filter_by_occupancy


class TestRunnerConfig:
    def test_merged_data(self) -> None:
        config = RunnerConfig({"model": {"architecture": "ofold"}})
        config.merge({"data": {"train": str(STRUCTURE)}})

        config.boot()

        assert isinstance(config.data.train, DatasetConfig)
        assert config.model.architecture == "ofold"
        assert config.data.train.source == str(STRUCTURE)
        with pytest.raises(ValueError, match="backend"):
            RunnerConfig({"model": {"architecture": "ofold"}, "backend": "unknown"})

    def test_training_options_round_trip(self, tmp_path: Path) -> None:
        config = RunnerConfig(
            model={"architecture": "ofold"},
            crop={
                "type": "mixture",
                "max_tokens": 128,
                "probabilities": {"continuous": 0.2, "spatial": 0.4, "interface": 0.4},
            },
            objective={"alpha_bond": 1.0},
            model_output="trained-model",
            sample_interactions=True,
        )
        path = tmp_path / "runner.yaml"
        config.yaml(path)
        restored = RunnerConfig().parse(["--config", str(path)], default_config="config")
        restored.boot()
        assert restored.crop.max_tokens == 128
        assert restored.crop.probabilities.interface == 0.4
        assert restored.objective.alpha_bond == 1.0
        assert restored.model_output == "trained-model"
        assert restored.sample_interactions is True

    def test_compile_scope(self) -> None:
        config = RunnerConfig(
            {
                "model": {"architecture": "ofold"},
                "compile": {
                    "enabled": True,
                    "scope": "regions",
                    "fullgraph": True,
                    "dynamic": True,
                },
            }
        )

        assert config.compile.scope == "regions"
        with pytest.raises(ValueError, match="compile.scope"):
            RunnerConfig(
                {
                    "model": {"architecture": "ofold"},
                    "compile": {"scope": "blocks"},
                }
            )
        with pytest.raises(ValueError, match="compile.fullgraph"):
            RunnerConfig(
                {
                    "model": {"architecture": "ofold"},
                    "compile": {
                        "enabled": True,
                        "scope": "regions",
                        "dynamic": True,
                    },
                }
            )


class TestInferConfig:
    def test_seed_round_trip(self, tmp_path: Path) -> None:
        config = RunnerConfig(infer={"seeds": [11, 0], "pipeline": "local"})
        path = tmp_path / "runner.yaml"
        config.yaml(path)
        restored = RunnerConfig().parse(["--config", str(path)], default_config="config")

        assert config.infer.seeds == restored.infer.seeds == (11, 0)

    @pytest.mark.parametrize("seeds", [(-1,), (11, 11), (True, False), "123", ("7", ",", "1", "1")])
    def test_invalid_seeds(self, seeds) -> None:
        with pytest.raises(ValueError, match="distinct nonnegative integers"):
            InferConfig(seeds=seeds)


class TestEvalConfig:
    def test_metric_parsing(self) -> None:
        cfg = EvalConfig(metrics="lddt, ilddt, tm_score, lddt")
        assert cfg.metrics == ("lddt", "interchain_lddt", "tm_score")
        all_cfg = EvalConfig(metrics="all")
        assert {"lddt", "tm_score", "dockq", "ligand_rmsd", "sequence_recovery"} <= set(all_cfg.metrics)

    @pytest.mark.parametrize("metrics", ["not_a_metric", ["a", "l", "l"]], ids=["unknown", "characters"])
    def test_invalid_metric(self, metrics) -> None:
        with pytest.raises(ValueError, match="unsupported metric"):
            EvalConfig(metrics=metrics)
