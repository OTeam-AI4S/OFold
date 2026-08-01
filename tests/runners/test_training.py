# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""End-to-end behavior of the OFold pretraining Runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ofold.data import Structure
from ofold.data.structure import ResolutionKind
from ofold.io import save_structure
from ofold.provenance import Basis, Resolution, state
from ofold.repository import load_model, load_processor, save_model
from ofold.runners import Runner


class TestTraining:
    def test_one_step_and_model_export(self, tmp_path: Path, local_ccd, peptide) -> None:
        """Train a real tiny model on an observed complex and reload its exported weights."""
        structure = peptide("ALA", "GLY", "LYS", ligands=("ACT",))
        arrays = structure.build()
        arrays.columns["system_resolution_ptr"] = np.array([0, 1])
        arrays.columns["resolution"] = np.array([2.5])
        arrays.columns["resolution_kind"] = np.array([ResolutionKind.REFINEMENT], dtype=np.uint8)
        arrays.columns["resolution_state"] = np.array([state(Resolution.KNOWN, Basis.DECLARED)], dtype=np.uint8)
        structure = Structure.from_arrays(structure.system, arrays)
        source = tmp_path / "train.safetensors"
        save_structure(structure, source)

        example = Path(__file__).resolve().parents[2] / "examples" / "mini-train.yaml"
        config = yaml.safe_load(example.read_text())
        config["data"]["train"]["source"] = str(source)
        config["workspace"]["dir"] = str(tmp_path / "run")
        config["ckpt"] = {"enabled": True, "backend": "file", "interval": 1, "async_mode": "disabled"}
        config["model_output"] = str(tmp_path / "model")
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        runner = None
        try:
            runner = Runner(config)
            batch = next(iter(runner.dataloaders["train"]))
            output = runner.model(**batch["input"])
            losses = runner.pretraining_objective.terms(output, batch["target"]["input"], batch["target"]["target"])
            expected = {
                "diffusion": "coordinate_denoiser.",
                "smooth_lddt": "coordinate_denoiser.",
                "bond": "coordinate_denoiser.",
                "distogram": "distogram_head.",
                "plddt": "confidence_head.atom_projector.plddt_weight",
                "pde": "confidence_head.pair_projector.pde_projection.",
                "pae": "confidence_head.pair_projector.pae_projection.",
                "resolved": "confidence_head.atom_projector.resolved_weight",
            }
            for name, prefix in expected.items():
                term = losses.terms[name]
                assert term.valid.all(), f"{name} has no eligible supervision"
                assert torch.isfinite(term.mean), name
                parameters = [
                    parameter
                    for path, parameter in runner.model.named_parameters()
                    if path.startswith(prefix) and parameter.requires_grad
                ]
                assert parameters, prefix
                gradients = torch.autograd.grad(term.mean, parameters, retain_graph=True, allow_unused=True)
                assert any(
                    grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in gradients
                ), name
            original = {name: parameter.detach().clone() for name, parameter in runner.model.named_parameters()}
            runner.train()
            assert runner.train_state.global_step == 1
            updated = {
                name
                for name, parameter in runner.model.named_parameters()
                if not torch.equal(parameter.detach(), original[name])
            }
            assert any(name.startswith("coordinate_denoiser.") for name in updated)
            assert any(name.startswith("distogram_head.") for name in updated)
            assert any(name.startswith("confidence_head.") for name in updated)
            save_model(tmp_path / "model", model=runner.unwrap(runner.model), processor=runner.processor)
            assert runner.checkpoint_manager.wait()
            checkpoint = Path(runner.workspace.checkpoint_dir) / "latest.pth"
            assert checkpoint.is_file()
            trained = {name: parameter.detach().clone() for name, parameter in runner.model.named_parameters()}
        finally:
            if runner is not None:
                runner.close()
            torch.set_num_threads(threads)

        restored = Runner(config)
        try:
            restored.load_checkpoint(checkpoint)
            assert restored.train_state.global_step == 1
            for name, parameter in restored.model.named_parameters():
                torch.testing.assert_close(parameter, trained[name])
        finally:
            restored.close()

        model = load_model(tmp_path / "model")
        processor = load_processor(tmp_path / "model")
        prepared = processor.prepare_input(structure)
        with torch.inference_mode():
            result = model.sample(prepared.features, num_samples=1, num_sampling_steps=2)
        assert torch.isfinite(result.coordinates).all()
        assert torch.isfinite(result.plddt_logits).all()

    def test_interrupted_training_matches_continuous(
        self, tmp_path: Path, local_ccd, artifact: Path, monkeypatch
    ) -> None:
        """An interrupted training run continues from the same optimizer and RNG state."""
        import copy

        import pytest

        example = Path(__file__).resolve().parents[2] / "examples" / "mini-train.yaml"
        base = yaml.safe_load(example.read_text())
        base["data"]["train"]["source"] = str(artifact)
        base["steps"] = 2
        base["model_output"] = None
        base["ckpt"] = {"enabled": True, "backend": "file", "interval": 1, "async_mode": "disabled"}
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            uninterrupted_config = copy.deepcopy(base)
            uninterrupted_config["workspace"]["dir"] = str(tmp_path / "continuous")
            continuous = Runner(uninterrupted_config)
            try:
                continuous.train()
                expected = {name: value.detach().clone() for name, value in continuous.model.state_dict().items()}
                expected_optimizer = copy.deepcopy(continuous.optimizer.state_dict())
            finally:
                continuous.close()

            interrupted_config = copy.deepcopy(base)
            interrupted_config["workspace"]["dir"] = str(tmp_path / "interrupted")
            interrupted = Runner(interrupted_config)
            try:
                original_step = interrupted.train_step

                def interrupt(data):
                    if interrupted.train_state.global_step == 1:
                        raise RuntimeError("test interruption")
                    return original_step(data)

                monkeypatch.setattr(interrupted, "train_step", interrupt)
                with pytest.raises(RuntimeError, match="test interruption"):
                    interrupted.train()
                assert interrupted.checkpoint_manager.wait()
                checkpoint = Path(interrupted.workspace.checkpoint_dir) / "latest.pth"
                assert checkpoint.is_file()
            finally:
                interrupted.close()

            resumed = Runner(interrupted_config)
            try:
                resumed.load_checkpoint(checkpoint)
                assert resumed.train_state.global_step == 1
                resumed.train()
                assert resumed.train_state.global_step == 2
                for name, value in resumed.model.state_dict().items():
                    torch.testing.assert_close(value, expected[name])
                torch.testing.assert_close(resumed.optimizer.state_dict(), expected_optimizer)
            finally:
                resumed.close()
        finally:
            torch.set_num_threads(threads)

    @pytest.mark.parametrize("same_length", [True, False])
    def test_structure_batches(self, tmp_path: Path, local_ccd, peptide, same_length: bool) -> None:
        """A real multi-structure step preserves per-structure loss and VJP reduction."""
        structures = [
            peptide("ALA", "GLY", "LYS"),
            peptide("ALA", "GLY", "LYS") if same_length else peptide("ALA", "GLY"),
        ]
        arrays = structures[0].build()
        arrays.columns["system_resolution_ptr"] = np.array([0, 1])
        arrays.columns["resolution"] = np.array([2.5])
        arrays.columns["resolution_kind"] = np.array([ResolutionKind.REFINEMENT], dtype=np.uint8)
        arrays.columns["resolution_state"] = np.array([state(Resolution.KNOWN, Basis.DECLARED)], dtype=np.uint8)
        structures[0] = Structure.from_arrays(structures[0].system, arrays)
        paths = [tmp_path / f"input-{i}.safetensors" for i in range(2)]
        for structure, path in zip(structures, paths, strict=True):
            save_structure(structure, path)
        manifest = tmp_path / "train.jsonl"
        manifest.write_text("".join(json.dumps({"structure": str(path)}) + "\n" for path in paths))
        example = Path(__file__).resolve().parents[2] / "examples" / "mini-train.yaml"
        config = yaml.safe_load(example.read_text())
        config["data"]["train"]["source"] = str(manifest)
        config["dataloader"]["batch_size"] = 2
        config["objective"]["include_unknown_resolution"] = False
        config["workspace"]["dir"] = str(tmp_path / "run")
        config["model_output"] = None
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        runner = None
        try:
            runner = Runner(config)
            batch = next(iter(runner.dataloaders["train"]))
            output = runner.model(**batch["input"])
            input, target = batch["target"]["input"], batch["target"]["target"]
            result = runner.pretraining_objective.terms(output, input, target)
            for name in ("plddt", "pde", "pae", "resolved"):
                assert result.terms[name].valid.sum().item() == 1
            combined = result.loss
            from types import SimpleNamespace

            from danling.tensors import NestedTensor

            def select(value, index):
                if isinstance(value, NestedTensor):
                    return value[index].unsqueeze(0)
                if isinstance(value, torch.Tensor):
                    return value[index : index + 1]
                if hasattr(value, "keys"):
                    return SimpleNamespace(**{key: select(value.get(key), index) for key in value.keys()})
                return value

            separate = (
                sum(
                    runner.pretraining_objective(select(output, i), select(input, i), select(target, i))
                    for i in range(2)
                )
                / 2
            )
            torch.testing.assert_close(combined, separate)
            parameters = tuple(p for p in runner.model.parameters() if p.requires_grad)
            batched_grads = torch.autograd.grad(combined, parameters, retain_graph=True, allow_unused=True)
            separate_grads = torch.autograd.grad(separate, parameters, allow_unused=True)
            for batched, individual in zip(batched_grads, separate_grads, strict=True):
                if batched is None or individual is None:
                    assert batched is None and individual is None
                else:
                    torch.testing.assert_close(batched, individual, rtol=1e-5, atol=1e-6)
            runner.train()
            assert runner.train_state.global_step == 1
        finally:
            if runner is not None:
                runner.close()
            torch.set_num_threads(threads)


def test_muon_ema_tracks_routing_and_resumes(tmp_path, local_ccd, artifact):
    """EMA includes the current MoE routing state and survives checkpoint reload."""
    from ofold.modules.moe.experts import MoEExperts

    example = Path(__file__).resolve().parents[2] / "examples" / "mini-train.yaml"
    config = yaml.safe_load(example.read_text())
    config["data"]["train"]["source"] = str(artifact)
    config["model"]["moe"] = {"num_experts": 2, "top_k": 1, "hidden_divisor": 4, "floor_min_effective_experts": 1.0}
    config["steps"] = 2
    config["forward"]["confidence_rollout_steps"] = 1
    config["optim"] = {"type": "ofold_muon_adamw", "lr": 0.001}
    config["ema"] = {"enabled": True, "decay": 0.9}
    config["workspace"]["dir"] = str(tmp_path / "run")
    config["ckpt"] = {"enabled": True, "backend": "file", "interval": 1, "async_mode": "disabled"}
    config["model_output"] = None
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runner = Runner(config)
        try:
            runner.train()
            assert int(runner.ema.n_averaged) == 2
            online = dict(runner.unwrap(runner.model).named_modules())
            shadow = dict(runner.ema.module.named_modules())
            routers = [name for name, module in online.items() if isinstance(module, MoEExperts)]
            assert routers
            for name in routers:
                torch.testing.assert_close(online[name].global_routing_bias, shadow[name].global_routing_bias)
                torch.testing.assert_close(online[name].global_bias_update_steps, shadow[name].global_bias_update_steps)
            assert any(
                not torch.equal(a, b)
                for a, b in zip(runner.model.parameters(), runner.ema.module.parameters(), strict=True)
            )
            assert runner.checkpoint_manager.wait()
            checkpoint = Path(runner.workspace.checkpoint_dir) / "latest.pth"
            saved_ema = {k: v.detach().clone() for k, v in runner.ema.state_dict().items()}
            assert any(int(online[name].global_bias_update_steps) > 0 for name in routers)
            windows = {name: online[name].load_window.clone() for name in routers}
            assert any(bool(value.any()) for value in windows.values())
            runner.update_ema()
            for name in routers:
                torch.testing.assert_close(online[name].load_window, windows[name])
        finally:
            runner.close()
        restored = Runner(config)
        try:
            restored.load_checkpoint(checkpoint)
            for key, value in restored.ema.state_dict().items():
                torch.testing.assert_close(value, saved_ema[key])
            assert restored.train_state.global_step == 2
        finally:
            restored.close()
    finally:
        torch.set_num_threads(threads)
