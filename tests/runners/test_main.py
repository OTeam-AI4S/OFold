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

r"""Behavior of ofold.runners.__main__."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from danling.utils import RoundDict

from ofold.repository import load_model, load_processor
from ofold.runners import __main__ as cli


class TestRunnerCli:
    @pytest.mark.parametrize("mode", ["steps", "epoch", "early_stop", "occupied"])
    def test_training_exports_loadable_model(self, tmp_path: Path, local_ccd, mode: str, monkeypatch, capsys) -> None:
        root = Path(__file__).resolve().parents[2]
        tiny = {
            "architecture": "ofold",
            "single_size": 16,
            "pair_size": 8,
            "num_recycles": 2,
            "template": {"hidden_size": 8, "num_blocks": 1},
            "trunk": {
                "num_pairformer_blocks": 1,
                "num_pair_attention_heads": 2,
                "trunk_triangle_multiplication_hidden_size": 8,
                "trunk_triangle_attention_head_size": 4,
                "num_trunk_triangle_attention_heads": 2,
                "msa_size": 8,
                "num_msa_stages": 1,
                "msa_outer_product_hidden_size": 4,
                "num_msa_attention_heads": 2,
                "msa_attention_head_size": 4,
                "msa_triangle_multiplication_hidden_size": 8,
                "msa_triangle_attention_head_size": 4,
                "num_msa_triangle_attention_heads": 2,
            },
            "input_embeddings": {
                "atom_hidden_size": 16,
                "atom_pair_hidden_size": 8,
                "num_atom_encoder_blocks": 1,
                "num_atom_encoder_attention_heads": 2,
            },
            "denoiser": {
                "atom_hidden_size": 16,
                "atom_pair_hidden_size": 8,
                "token_hidden_size": 16,
                "num_token_encoder_blocks": 1,
                "num_token_encoder_attention_heads": 4,
                "num_atom_encoder_blocks": 1,
                "num_atom_encoder_attention_heads": 2,
                "num_atom_decoder_blocks": 1,
                "num_atom_decoder_attention_heads": 2,
            },
            "confidence": {
                "num_pairformer_blocks": 1,
                "triangle_multiplication_hidden_size": 8,
                "triangle_attention_head_size": 4,
                "num_triangle_attention_heads": 2,
                "num_pair_attention_heads": 2,
            },
        }
        output = tmp_path / "model"
        if mode == "occupied":
            output.write_text("existing file", encoding="utf-8")
        config = tmp_path / "train.json"
        settings = {
            "stack": "torch",
            "device": "cpu",
            "backend": "eager",
            "steps": 1,
            "model": tiny,
            "model_output": str(output),
            "data": {"train": str(root / "examples/data/tripeptide.pdb")},
            "search": {"enabled": False},
            "optim": {"type": "adamw", "lr": 1e-4},
            "dataloader": {"batch_size": 1, "num_workers": 0},
            "logging": {"enabled": False},
            "ckpt": {"enabled": False},
            "workspace": {"root": str(tmp_path / "workspace")},
        }
        if mode in {"epoch", "early_stop"}:
            settings.pop("steps")
            settings["epochs"] = 1 if mode == "epoch" else 5
        evaluated = []
        if mode == "early_stop":
            settings["data"]["val"] = str(root / "examples/data/tripeptide.pdb")
            settings["score"] = {"split": "val", "metric": "loss", "mode": "min", "patience": 0}

            def evaluate_epoch(runner, split):
                evaluated.append(runner.train_state.epoch)
                return RoundDict(loss=float(runner.train_state.epoch))

            monkeypatch.setattr(cli.Runner, "evaluate_epoch", evaluate_epoch)
        config.write_text(json.dumps(settings), encoding="utf-8")
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            if mode == "occupied":
                with pytest.raises(OSError):
                    cli.train(["-c", str(config)])
            else:
                assert cli.train(["-c", str(config)]) == 0
        finally:
            torch.set_num_threads(threads)
        if mode == "occupied":
            assert output.read_text(encoding="utf-8") == "existing file"
            return
        model, processor = load_model(output), load_processor(output)
        processor.validate_model_input_layout(model)
        if mode == "early_stop":
            assert evaluated == [0, 1]
            assert "train: early-stop triggered" in capsys.readouterr().out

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
