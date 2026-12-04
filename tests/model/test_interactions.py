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

r"""Behavior of learned SITE and CONTACT trunk interaction conditioning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ofold import cli
from ofold.chemistry import ComponentLibrary, Molecule, PolymerSequence, Recipe, build_system
from ofold.data.molecular import AtomSite, ComponentRef
from ofold.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofold.errors import ContradictionError, InvalidRequestError
from ofold.model import (
    INTERACTION_CHANNELS,
    InteractionConstraints,
    OFoldConfig,
    OFoldInteractionConfig,
    OFoldModel,
    OFoldPipeline,
    OFoldProcessor,
    SiteConstraint,
    TokenContactConstraint,
    evaluate_interaction_constraints,
    interaction_losses,
    load_interaction_constraints,
    resolve_interaction_constraints,
    sample_evaluation_interactions,
    sample_training_interactions,
)
from ofold.model.convert import _config_from_variant, _resolve_converted_interactions, convert_ofold_model
from ofold.model.layout import OFOLD_LAYOUT, slot_map, token_layout
from ofold.model.training import collate
from ofold.results import FoldPrediction, FoldResult
from ofold.runners.dataset import resolve_records
from ofold.runners.infer import write_case_predictions


def _tiny_config(*, interactions: dict | OFoldInteractionConfig | None = None) -> OFoldConfig:
    return OFoldConfig(
        single_size=16,
        pair_size=8,
        num_recycles=2,
        interactions=interactions,
        template={"hidden_size": 8, "num_blocks": 1},
        trunk={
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
        input_embeddings={
            "atom_hidden_size": 16,
            "atom_pair_hidden_size": 8,
            "num_atom_encoder_blocks": 1,
            "num_atom_encoder_attention_heads": 2,
        },
        denoiser={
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
        confidence={
            "num_pairformer_blocks": 1,
            "triangle_multiplication_hidden_size": 8,
            "triangle_attention_head_size": 4,
            "num_triangle_attention_heads": 2,
            "num_pair_attention_heads": 2,
        },
    )


def _protein_ligand_structure(library: ComponentLibrary) -> Structure:
    recipe = Recipe(
        {
            "prot_a": PolymerSequence("polypeptide(L)", ("ALA", "GLY")),
            "prot_b": PolymerSequence("polypeptide(L)", ("ALA", "MSE")),
            "lig": Molecule(("ACT",)),
        },
        {"A": "prot_a", "B": "prot_b", "L": "lig"},
    )
    system, _, _ = build_system(recipe, library)
    ref_coords, _ = system.reference_coordinates()
    comp_of = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
    inst_of = np.repeat(np.arange(len(system.instance_symbol)), np.diff(system.instance_component_ptr))[comp_of]
    coords = ref_coords.copy()
    # Place chain A near chain B residue 0 and ligand L within 4.5 Å, chain B residue 1 farther away.
    coords[inst_of == 0] += np.array([0.0, 0.0, 0.0])
    coords[comp_of == 2] += np.array([2.5, 0.0, 0.0])
    coords[comp_of == 3] += np.array([15.0, 0.0, 0.0])
    coords[inst_of == 2] += np.array([0.0, 2.5, 0.0])
    placed, _ = replace_coordinates(
        Structure.unobserved(system),
        np.arange(len(coords)),
        coords,
        scope=np.ones(len(coords), dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    return placed


class TestInteractionConfig:
    def test_defaults_and_validation(self) -> None:
        cfg = OFoldInteractionConfig()
        assert cfg.enabled is True
        assert cfg.schema_version == 1
        assert cfg.threshold == 4.5
        assert cfg.mode_probs == [0.5, 0.2, 0.2, 0.1]
        assert INTERACTION_CHANNELS == ("SITE_forward", "SITE_transpose", "CONTACT_symmetric")

        for bad in (
            {"schema_version": 2},
            {"threshold": 8.0},
            {"mode_probs": [0.5, 0.5, 0.5, 0.0]},
            {"site_keep_fraction": 0.0},
            {"contact_max_count": 0},
            {"site_loss_weight": -0.1},
        ):
            with pytest.raises(InvalidRequestError):
                OFoldInteractionConfig(**bad)


class TestLoadAndResolveInteractions:
    def test_polymer_and_ligand_sites_and_contacts(self, library: ComponentLibrary) -> None:
        structure = _protein_ligand_structure(library)
        system = structure.system
        layout = token_layout(system, OFOLD_LAYOUT)

        payload = {
            "sites": [
                # Multi-component native 0-based addressing: instance A components [0, 1] -> instance B
                {
                    "source": {"instance": "A", "components": [0, 1]},
                    "partner": "B",
                },
                # Modified residue MSE (instance B component 1) tokenized per-atom: whole-residue SITE
                {
                    "source": ["B", 1],
                    "partner": {"instance": "A"},
                },
                # Ligand named heavy-atom token SITE (instance L component 0 atom O -> instance A)
                {
                    "source": ["L", 0, "O"],
                    "partner": "A",
                },
            ],
            "contacts": [
                # Residue token <-> ligand atom token (plus reversed duplicate to verify deduplication)
                {
                    "first": ["A", 0],
                    "second": ["L", 0, "C"],
                },
                {
                    "first": {"instance": "L", "component": 0, "atom": "C"},
                    "second": {"instance": "A", "component": 0},
                },
                # Intra-chain polymer residue contact allowed at inference
                {
                    "first": ["A", 0],
                    "second": ["A", 1],
                },
            ],
        }

        parsed = load_interaction_constraints(payload)
        assert parsed.sites[0] == SiteConstraint(source=ComponentRef("A", 0), partner="B")
        assert parsed.sites[3] == SiteConstraint(source=AtomSite("L", 0, "O"), partner="A")
        assert parsed.contacts[0] == TokenContactConstraint(first=ComponentRef("A", 0), second=AtomSite("L", 0, "C"))

        resolved = resolve_interaction_constraints(payload, system, layout)
        assert resolved.pair.shape == (len(layout.token_component), len(layout.token_component), 3)
        assert len(resolved.sites) == 4
        assert len(resolved.contacts) == 2
        assert resolved.sites[0].key == "SITE:A:0->B"
        assert resolved.sites[3].key == "SITE:L:0:O->A"

        # MSE on chain B (component 1) is per-atom tokenized -> multiple source tokens in one SITE obligation!
        mse_site = resolved.sites[2]
        assert len(mse_site.source_tokens) > 1
        for s_tok in mse_site.source_tokens:
            for p_tok in mse_site.partner_tokens:
                assert resolved.pair[s_tok, p_tok, 0].item() == 1.0
                assert resolved.pair[p_tok, s_tok, 1].item() == 1.0

        # CONTACT channel is symmetric and separate from SITE channels.
        for contact in resolved.contacts:
            assert resolved.pair[contact.token_i, contact.token_j, 2].item() == 1.0
            assert resolved.pair[contact.token_j, contact.token_i, 2].item() == 1.0

    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"exclusions": []},
            {"unknown_key": []},
            # Non-native 1-based entity/copy/position and left/right keys rejected
            {"sites": [{"source": {"entity": 1, "copy": 1, "position": 1}, "partner": "B"}]},
            {"sites": [{"source": ["A", 0], "partner": {"entity": 2, "copy": 1}}]},
            {"contacts": [{"left": ["A", 0], "right": ["B", 0]}]},
            # Same-chain SITE rejected
            {"sites": [{"source": ["A", 0], "partner": "A"}]},
            # Polymer SITE with atom rejected
            {"sites": [{"source": ["A", 0, "CA"], "partner": "B"}]},
            # Ligand SITE without atom rejected
            {"sites": [{"source": ["L", 0], "partner": "A"}]},
            # CONTACT targeting internal atom of residue token rejected
            {"contacts": [{"first": ["A", 0, "CA"], "second": ["B", 0]}]},
            # CONTACT without atom on multi-atom ligand rejected
            {"contacts": [{"first": ["A", 0], "second": ["L", 0]}]},
            # Self-contact rejected
            {"contacts": [{"first": ["A", 0], "second": {"instance": "A", "component": 0}}]},
        ],
    )
    def test_validation_rejects_invalid_obligations(self, library: ComponentLibrary, bad_payload: dict) -> None:
        structure = _protein_ligand_structure(library)
        with pytest.raises(InvalidRequestError):
            resolve_interaction_constraints(bad_payload, structure.system)


class TestSamplingLossesAndEvaluation:
    def test_sampling_losses_and_satisfaction_report(self, library: ComponentLibrary) -> None:
        structure = _protein_ligand_structure(library)
        system = structure.system
        layout = token_layout(system, OFOLD_LAYOUT)
        slots = slot_map(system, layout)

        det_site = sample_evaluation_interactions(
            structure,
            layout,
            mode="single_source",
            seed=42,
            case_id="demo",
            prefer_polymer_source_for_ligand=True,
        )
        assert det_site.sites and not det_site.contacts
        det_site_repeat = sample_evaluation_interactions(
            structure,
            layout,
            mode="single_source",
            seed=42,
            case_id="demo",
            prefer_polymer_source_for_ligand=True,
        )
        assert torch.equal(det_site.pair, det_site_repeat.pair)

        det_contact = sample_evaluation_interactions(structure, layout, mode="contact", seed=42, case_id="demo")
        assert det_contact.contacts and not det_contact.sites

        rng = np.random.default_rng(1016)
        modes_seen = {sample_training_interactions(structure, layout, generator=rng).mode for _ in range(40)}
        assert "none" in modes_seen

        # Evaluate satisfied structure: sampled obligations come from <= 4.5 Å truth -> 100% satisfied, 0 loss!
        report_ok = evaluate_interaction_constraints(structure, det_site, layout=layout)
        assert report_ok.summary["sites"]["satisfaction_rate"] == 1.0

        slot_coords = torch.from_numpy(structure.coordinates[slots.atom]).to(torch.float32).unsqueeze(0)
        slot_coords.requires_grad_(True)
        zero_losses = interaction_losses(slot_coords, det_site, slots=slots)
        assert zero_losses["site_loss"].item() == pytest.approx(0.0, abs=1e-6)

        # Pull chain A 20 Å away -> obligations violated -> positive differentiable hinge loss!
        far_coords = slot_coords.detach().clone()
        comp_of_slot = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))[
            slots.atom
        ]
        inst_of_slot = np.repeat(np.arange(len(system.instance_symbol)), np.diff(system.instance_component_ptr))[
            comp_of_slot
        ]
        far_coords[:, inst_of_slot == 0, 0] -= 25.0
        far_coords.requires_grad_(True)
        combined = resolve_interaction_constraints(
            {
                "sites": [{"source": ["A", 0], "partner": "B"}],
                "contacts": [{"first": ["A", 0], "second": ["B", 0]}],
            },
            system,
            layout,
        )
        pos_losses = interaction_losses(far_coords, combined, slots=slots)
        assert pos_losses["site_loss"].item() > 0.0
        assert pos_losses["contact_loss"].item() > 0.0
        pos_losses["interaction_loss"].backward()
        assert far_coords.grad is not None and torch.isfinite(far_coords.grad).all()
        assert far_coords.grad.abs().sum().item() > 0.0


class TestModelPipelineCollateAndCLI:
    def test_zero_init_equivalence_nonzero_effect_and_ragged_collate(self, library: ComponentLibrary) -> None:
        structure_1 = _protein_ligand_structure(library)
        recipe_2 = Recipe(
            {
                "p1": PolymerSequence("polypeptide(L)", ("ALA", "GLY", "ALA")),
                "p2": PolymerSequence("polypeptide(L)", ("GLY", "ALA")),
            },
            {"A": "p1", "B": "p2"},
        )
        system_2, _, _ = build_system(recipe_2, library)
        structure_2 = Structure.unobserved(system_2)

        model = OFoldModel(_tiny_config(interactions={})).eval().set_backend("eager")
        assert model.interaction_site is not None and model.interaction_contact is not None
        assert torch.count_nonzero(model.interaction_site.weight).item() == 0
        assert torch.count_nonzero(model.interaction_contact.weight).item() == 0

        processor = OFoldProcessor.from_model(model)
        processor.config.augment_reference_positions = False
        ic_1 = {
            "sites": [{"source": ["A", 0], "partner": "B"}],
            "contacts": [{"first": ["A", 0], "second": ["L", 0, "O"]}],
        }
        prep_empty = processor.prepare_input(structure_1)
        prep_ic = processor.prepare_input(structure_1, interaction_constraints=ic_1)
        assert prep_empty.features.interaction_pair is not None
        assert prep_ic.features.interaction_pair is not None
        assert prep_ic.features.interaction_pair.sum().item() > 0.0

        # At zero initialization, active interaction_pair produces identical trunk representations.
        with torch.no_grad():
            out_empty = model.sample(
                prep_empty.features,
                num_samples=1,
                num_sampling_steps=2,
                generator=torch.Generator().manual_seed(7),
            )
            out_zero_init = model.sample(
                prep_ic.features,
                num_samples=1,
                num_sampling_steps=2,
                generator=torch.Generator().manual_seed(7),
            )
        torch.testing.assert_close(out_empty.pair, out_zero_init.pair)
        torch.testing.assert_close(out_empty.coordinates, out_zero_init.coordinates)

        # With trained non-zero weights, conditioning changes trunk pair and receives gradients in forward().
        with torch.no_grad():
            model.interaction_site.weight.fill_(0.25)
            model.interaction_contact.weight.fill_(-0.35)
            out_active = model.sample(
                prep_ic.features,
                num_samples=1,
                num_sampling_steps=2,
                generator=torch.Generator().manual_seed(7),
            )
        assert not torch.allclose(out_empty.pair, out_active.pair)

        # Ragged batch collation of two different-sized structures (one constrained, one unconstrained).
        prep_2 = processor.prepare_input(structure_2)
        batched_input = collate([prep_ic.features, prep_2.features])
        with torch.no_grad():
            batched_out = model.sample(
                batched_input,
                num_samples=1,
                num_sampling_steps=1,
                generator=torch.Generator().manual_seed(11),
            )
        assert len(batched_out.coordinates.unbind(0)) == 2

        # Training forward backpropagates into interaction_site.weight and interaction_contact.weight.
        model.train()
        target_1 = processor.prepare_target(structure_1, prepared=prep_ic)
        train_out = model(
            prep_ic.features,
            target_1,
            num_samples=1,
            compute_auxiliary_heads=False,
            generator=torch.Generator().manual_seed(5),
        )
        train_out.coordinates.square().mean().backward()
        assert model.interaction_site.weight.grad is not None
        assert model.interaction_site.weight.grad.abs().sum().item() > 0.0
        assert model.interaction_contact.weight.grad is not None
        assert model.interaction_contact.weight.grad.abs().sum().item() > 0.0

    def test_unconstrained_model_refuses_interaction_constraints(self, library: ComponentLibrary) -> None:
        structure = _protein_ligand_structure(library)
        model = OFoldModel(_tiny_config(interactions=None)).eval().set_backend("eager")
        folder = OFoldPipeline(model=model, processor=OFoldProcessor.from_model(model))
        with pytest.raises(InvalidRequestError):
            folder.prepare(
                structure,
                interaction_constraints={"sites": [{"source": ["A", 0], "partner": "B"}]},
            )

    def test_converter_detection_and_mismatch(self, tmp_path: Path) -> None:
        cfg = _config_from_variant(medium=True, interactions=_resolve_converted_interactions(None, detected=True))
        assert cfg.interactions is not None and cfg.interactions.enabled is True
        cfg_off = _config_from_variant(medium=True, interactions=_resolve_converted_interactions(None, detected=False))
        assert cfg_off.interactions is None

        bad_ckpt = tmp_path / "partial.pt"
        torch.save({"model": {"interaction_site.weight": torch.zeros(512, 2)}}, bad_ckpt)
        with pytest.raises(ContradictionError) as caught:
            convert_ofold_model(bad_ckpt)
        assert caught.value.code == "checkpoint_invalid"

    def test_manifest_export_and_cli_forwarding(
        self, library: ComponentLibrary, ccd_artifact: Path, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("OFOLD_CCD_ARTIFACT", str(ccd_artifact))
        structure = _protein_ligand_structure(library)
        ic_payload = {"sites": [{"source": ["A", 0], "partner": "B"}]}
        native_job = {
            "name": "native_ic_case",
            "entities": [
                {"id": "A", "protein": "AG"},
                {"id": "B", "protein": "AA"},
            ],
            "interaction_constraints": ic_payload,
        }
        job_path = tmp_path / "job.json"
        job_path.write_text(json.dumps(native_job), encoding="utf-8")
        records = resolve_records(job_path)
        assert len(records) == 1
        case = records[0].load_input(include_msa=False)
        assert isinstance(case.interaction_constraints, InteractionConstraints)
        assert len(case.interaction_constraints.sites) == 1

        saved = write_case_predictions(
            {1016: FoldResult((FoldPrediction(structure),))},
            case_id="native_ic_case",
            case_index=0,
            output_dir=tmp_path / "export",
            interaction_constraints=case.interaction_constraints,
        )
        assert len(saved) == 1
        assert saved[0].interaction_constraint_path == "structures/000000/1016-0.interaction_constraints.json"
        report = json.loads((tmp_path / "export" / saved[0].interaction_constraint_path).read_text(encoding="utf-8"))
        assert report["summary"]["sites"]["total"] == 1

        ic_file = tmp_path / "cli_ic.json"
        ic_file.write_text(json.dumps(ic_payload), encoding="utf-8")
        args = cli._pred_parser().parse_args(
            ["-i", str(job_path), "-m", "./model", "--interaction-constraints", str(ic_file)]
        )
        assert args.interaction_constraints == str(ic_file)


class TestTrainingRollout:
    def test_detached_confidence_rollout(self, library: ComponentLibrary) -> None:
        structure = _protein_ligand_structure(library)
        model = OFoldModel(_tiny_config()).train().set_backend("eager")
        processor = OFoldProcessor.from_model(model)
        prepared = processor.prepare_input(structure)
        target = processor.prepare_target(structure, prepared=prepared)
        output = model(
            prepared.features,
            target,
            num_samples=2,
            confidence_rollout_steps=2,
            generator=torch.Generator().manual_seed(7),
        )
        assert output.coordinates.shape[1] == 2
        assert output.augmented_target_coordinates.shape[1] == 2
        assert output.confidence_coordinates.shape[1] == 1
        assert output.plddt_logits.shape[1] == 1
        assert output.matched_target is not None
        assert not output.confidence_coordinates.requires_grad
        output.plddt_logits.sum().backward()
        assert model.confidence_head.atom_projector.plddt_weight.grad is not None
        assert all(parameter.grad is None for parameter in model.input_embeddings.parameters())
        assert all(parameter.grad is None for parameter in model.coordinate_denoiser.parameters())
        assert all(parameter.grad is None for parameter in model.pairformer_stack.parameters())

    def test_alignment_requires_rollout(self, library: ComponentLibrary) -> None:
        structure = _protein_ligand_structure(library)
        model = OFoldModel(_tiny_config()).train().set_backend("eager")
        processor = OFoldProcessor.from_model(model)
        prepared = processor.prepare_input(structure)
        target = processor.prepare_target(structure, prepared=prepared)
        with pytest.raises(ValueError, match="alignment plans require a confidence rollout"):
            model(prepared.features, target, alignment_plans=[])

    def test_rollout_matches_target_before_diffusion(self, library: ComponentLibrary) -> None:
        from ofold.model.alignment_plan import AlignmentPlan

        structure = _protein_ligand_structure(library)
        model = OFoldModel(_tiny_config()).train().set_backend("eager")
        processor = OFoldProcessor.from_model(model)
        prepared = processor.prepare_input(structure)
        target = processor.prepare_target(structure, prepared=prepared)
        output = model(
            prepared.features,
            target,
            num_samples=2,
            confidence_rollout_steps=1,
            alignment_plans=[AlignmentPlan(atoms=())],
            generator=torch.Generator().manual_seed(8),
        )
        torch.testing.assert_close(output.matched_target.coordinates, target.coordinates)
        torch.testing.assert_close(output.matched_target.coordinate_mask, target.coordinate_mask)
        assert output.confidence_coordinates.shape[1] == 1
        assert output.coordinates.shape[1] == 2
