# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of conditional training preparation and interaction objectives."""

import json
from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ofold.chemistry import PolymerSequence, Recipe, build_system
from ofold.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofold.io import save_structure
from ofold.model import OFoldInteractionConfig, OFoldProcessor, OFoldProcessorConfig
from ofold.model.training import interaction_terms, pretraining_batch
from ofold.runners.dataset import StructureDataset
from ofold.runners.runner import Runner, _prepare


def make_complex(library, *, extra_copies=False):
    entities = {
        "first": PolymerSequence("polypeptide(L)", ("ALA", "GLY")),
        "second": PolymerSequence("polypeptide(L)", ("ALA", "SER")),
    }
    instances = {"A": "first", "B": "second"}
    if extra_copies:
        entities["extra"] = PolymerSequence("polypeptide(L)", ("GLY",))
        instances["C"] = "extra"
        instances["D"] = "extra"
    recipe = Recipe(entities, instances)
    system, _, _ = build_system(recipe, library)
    coords, _ = system.reference_coordinates()
    result, _ = replace_coordinates(
        Structure.unobserved(system),
        np.arange(len(coords)),
        coords,
        scope=np.ones(len(coords), dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    return result


@pytest.fixture
def complex_structure(library):
    return make_complex(library)


@pytest.fixture
def processor():
    return OFoldProcessor(OFoldProcessorConfig(interactions=True, augment_reference_positions=False))


@pytest.fixture
def contact():
    return {
        "sites": [{"source": ["A", 0], "partner": "B"}],
        "contacts": [{"first": ["A", 0], "second": ["B", 0]}],
    }


class TestConditionalPretraining:
    def test_explicit_and_unsampled_constraints(self, complex_structure, processor, contact):
        cfg = OFoldInteractionConfig()
        plain = _prepare(processor, complex_structure, alignment=True, interaction_config=cfg)
        conditioned = _prepare(
            processor, complex_structure, alignment=True, interaction_config=cfg, interaction_constraints=contact
        )
        assert not plain[3][0].contacts
        assert not torch.count_nonzero(plain[0].interaction_pair)
        assert conditioned[3][0].contacts
        assert conditioned[3][0].sites
        assert torch.count_nonzero(conditioned[0].interaction_pair)

    def test_sampling_is_opt_in_and_reproducible(self, complex_structure, processor):
        cfg = OFoldInteractionConfig(mode_probs=[0, 0, 0, 1])
        first = _prepare(
            processor,
            complex_structure,
            alignment=True,
            interaction_config=cfg,
            sample_interactions=True,
            generator=np.random.default_rng(5),
        )
        second = _prepare(
            processor,
            complex_structure,
            alignment=True,
            interaction_config=cfg,
            sample_interactions=True,
            generator=np.random.default_rng(5),
        )
        assert first[3][0].mode == "contact"
        assert first[3][0].contacts
        torch.testing.assert_close(first[0].interaction_pair, second[0].interaction_pair)

    def test_manifest_empty_constraints_suppress_sampling(self, complex_structure, processor, tmp_path):
        structure_file = tmp_path / "input.safetensors"
        save_structure(complex_structure, structure_file)
        manifest = tmp_path / "train.jsonl"
        manifest.write_text(json.dumps({"structure": str(structure_file), "interaction_constraints": {}}) + "\n")
        cfg = OFoldInteractionConfig(mode_probs=[0, 0, 0, 1])
        dataset = StructureDataset(
            manifest,
            partial(_prepare, processor, alignment=True, interaction_config=cfg, sample_interactions=True),
            seed=5,
        )
        prepared, _, _ = dataset[0]
        assert not prepared[3][0].contacts
        assert not torch.count_nonzero(prepared[0].interaction_pair)

    def test_independent_target_is_refused(self, complex_structure, processor, contact):
        independent = deepcopy(complex_structure)
        with pytest.raises(ValueError, match="independent target"):
            _prepare(
                processor,
                complex_structure,
                target=independent,
                alignment=True,
                interaction_config=OFoldInteractionConfig(),
                interaction_constraints=contact,
            )

    def test_unrelated_chain_symmetry_is_allowed(self, library, processor, contact):
        structure = make_complex(library, extra_copies=True)
        prepared = _prepare(
            processor,
            structure,
            alignment=True,
            interaction_config=OFoldInteractionConfig(),
            interaction_constraints=contact,
        )
        assert prepared[0].interaction_pair is not None
        assert prepared[0].interaction_pair.count_nonzero() > 0
        assert prepared[3][0].contacts and prepared[3][0].sites

    def test_conditioned_chain_swap_is_refused(self, peptide, processor, contact):
        structure = peptide("ALA", "GLY", copies=2)
        with pytest.raises(ValueError, match="ambiguous chain or atom alignment"):
            _prepare(
                processor,
                structure,
                alignment=True,
                interaction_config=OFoldInteractionConfig(),
                interaction_constraints=contact,
            )

    def test_per_structure_terms_and_gradients(self, complex_structure, processor, contact):
        cfg = OFoldInteractionConfig()
        constrained = _prepare(
            processor, complex_structure, alignment=True, interaction_config=cfg, interaction_constraints=contact
        )
        plain = _prepare(processor, complex_structure, alignment=True, interaction_config=cfg)
        batch = pretraining_batch([constrained, plain])
        inputs = batch["target"]["input"]
        atom_count = constrained[0].atom_mask.shape[-1]
        coordinates = torch.zeros(2, 1, atom_count, 3, requires_grad=True)
        slots = constrained[3][1]
        second_chain_atoms = set(constrained[3][0].contacts[0].atoms_j) | set(constrained[3][0].sites[0].partner_atoms)
        with torch.no_grad():
            for slot, atom in enumerate(slots.atom):
                if int(atom) in second_chain_atoms:
                    coordinates[0, :, slot, 0] = 20.0
        terms = interaction_terms(
            SimpleNamespace(coordinates=coordinates), inputs, batch["target"]["interactions"], cfg
        )
        assert terms["contact"].valid.tolist() == [True, False]
        assert terms["site"].valid.tolist() == [True, False]
        assert terms["contact"].values[0] > 0
        assert terms["site"].values[0] > 0
        assert terms["contact"].values[1] == 0
        (terms["contact"].mean + terms["site"].mean).backward()
        assert coordinates.grad[0].abs().sum() > 0
        assert coordinates.grad[1].abs().sum() == 0

    def test_runner_step_updates_conditioned_model(self, complex_structure, contact, tmp_path, local_ccd):
        structure = tmp_path / "input.safetensors"
        save_structure(complex_structure, structure)
        manifest = tmp_path / "train.jsonl"
        manifest.write_text(json.dumps({"structure": str(structure), "interaction_constraints": contact}) + "\n")
        model = {
            "architecture": "ofold",
            "single_size": 16,
            "pair_size": 8,
            "num_recycles": 1,
            "interactions": {"enabled": True},
            "template": None,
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
        runner = Runner(
            {
                "stack": "torch",
                "device": "cpu",
                "backend": "eager",
                "steps": 1,
                "seed": 42,
                "model": model,
                "data": {"train": str(manifest)},
                "search": {"enabled": False},
                "forward": {"confidence_rollout_steps": 1},
                "optim": {"type": "adamw", "lr": 1e-3},
                "dataloader": {"batch_size": 1, "num_workers": 0},
                "logging": {"enabled": False},
                "ckpt": {"enabled": False},
                "workspace": {"root": str(tmp_path / "workspace")},
            }
        )
        try:
            before = runner.model.interaction_site.weight.detach().clone()
            runner.train()
            assert runner.train_state.global_step == 1
            assert runner.meters["coverage_site"].avg == 1
            assert runner.meters["coverage_contact"].avg == 1
            assert not torch.equal(before, runner.model.interaction_site.weight)
        finally:
            runner.close()
