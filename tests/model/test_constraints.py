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

r"""Behavior of explicit user distance constraints."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from ofold.data.molecular import AtomSite
from ofold.errors import InvalidRequestError
from ofold.model import (
    OFoldDistanceRestraintPotential,
    OFoldDistanceRestraintTerm,
    OFoldModel,
    OFoldPipeline,
    OFoldProcessor,
    OFoldTfgGuidance,
    OFoldTfgPotential,
)
from ofold.pipelines import ContactConstraint, load_constraints, resolve_constraint_atoms


class TestLoadConstraints:
    def test_contacts_and_interfaces(self, tmp_path):
        payload = {
            "contacts": [
                {
                    "first": ["A", 0, "CA"],
                    "second": {"instance": "B", "component": 1, "atom": "CB"},
                    "min_distance": 2.0,
                    "max_distance": 6.0,
                    "weight": 2.5,
                },
                {
                    "first": ["A", 0, "CA"],
                    "second": ["B", 0, "CA"],
                    "min": 1.0,
                    "max": 4.0,
                    "weight": 0.5,
                },
                {"first": ["A", 1, "N"], "second": ["B", 1, "N"]},
            ],
            "interfaces": [
                {
                    "first_instance": "A",
                    "second_instance": "B",
                    "pairs": [
                        [["A", 0, "CA"], ["B", 0, "CA"]],
                        [
                            {"instance": "A", "component": 1, "atom": "CB"},
                            {"instance": "B", "component": 1, "atom": "CB"},
                        ],
                    ],
                    "min_distance": 3.0,
                    "max_distance": 7.0,
                    "weight": 1.5,
                },
                {
                    "first": "A",
                    "second": "B",
                    "first_residues": [[0], [1, "CB"]],
                    "second_residues": [[0, "CA"]],
                    "weight": 2.0,
                },
            ],
        }
        path = tmp_path / "constraints.json"
        path.write_text(json.dumps(payload))

        constraints = load_constraints(path)

        assert len(constraints) == 7
        first = constraints[0]
        assert first.first == AtomSite("A", 0, "CA")
        assert first.second == AtomSite("B", 1, "CB")
        assert (first.min_distance, first.max_distance, first.weight) == (2.0, 6.0, 2.5)
        alias = constraints[1]
        assert (alias.min_distance, alias.max_distance, alias.weight) == (1.0, 4.0, 0.5)
        default = constraints[2]
        assert (default.min_distance, default.max_distance, default.weight) == (0.0, 8.0, 1.0)
        assert constraints[3].first == AtomSite("A", 0, "CA")
        assert constraints[3].second == AtomSite("B", 0, "CA")
        assert (constraints[3].min_distance, constraints[3].max_distance, constraints[3].weight) == (3.0, 7.0, 1.5)
        assert constraints[4].first == AtomSite("A", 1, "CB")
        assert constraints[4].second == AtomSite("B", 1, "CB")
        assert constraints[5].first == AtomSite("A", 0, "CA")
        assert constraints[5].second == AtomSite("B", 0, "CA")
        assert constraints[6].first == AtomSite("A", 1, "CB")
        assert constraints[6].second == AtomSite("B", 0, "CA")
        assert (constraints[6].min_distance, constraints[6].max_distance, constraints[6].weight) == (0.0, 8.0, 2.0)

    def test_bare_list_and_mapping(self):
        entries = [{"first": ["A", 0, "CA"], "second": ["B", 0, "CA"]}]
        assert len(load_constraints(entries)) == 1
        assert len(load_constraints({"contacts": entries})) == 1

    @pytest.mark.parametrize(
        "payload",
        [
            {"contacts": [{"first": ["A", 0, "CA"]}]},
            {"contacts": [{"first": ["A", 0, "CA"], "second": ["A", 0, "CA"], "min_distance": 5, "max_distance": 2}]},
            {"contacts": [{"first": ["A", -1, "CA"], "second": ["A", 0, "CA"]}]},
            {"contacts": [{"first": ["A", 0, "CA"], "second": ["A", 0, "CA"], "weight": 0}]},
            {"contacts": [{"first": ["A", 0, "CA"], "second": ["A", 0, "CA"], "weight": float("inf")}]},
            {"interfaces": [{"first_instance": "A", "second_instance": "B", "pairs": []}]},
            {"unknown": []},
        ],
    )
    def test_malformed_value(self, payload):
        with pytest.raises(InvalidRequestError) as error:
            load_constraints(payload)
        assert error.value.code == "value_invalid"

    def test_malformed_json(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{")
        with pytest.raises(InvalidRequestError) as error:
            load_constraints(path)
        assert error.value.code == "value_invalid"

    def test_contact_construction_forms(self):
        constraint = ContactConstraint(
            ["A", 0, "CA"],
            {"instance": "B", "component": 1, "atom": "CB"},
            min_distance=1,
            max_distance=3,
            weight=2,
        )
        assert constraint.first == AtomSite("A", 0, "CA")
        assert constraint.second == AtomSite("B", 1, "CB")
        assert constraint.min_distance == 1.0
        assert constraint.max_distance == 3.0


class TestResolveConstraintAtoms:
    def test_resolves_canonical_indices(self, peptide):
        structure = peptide("ALA", "GLY")
        system = structure.system
        constraints = (
            ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA")),
            ContactConstraint(AtomSite("A", 0, "N"), AtomSite("A", 1, "O")),
        )
        resolved = resolve_constraint_atoms(constraints, system)
        expected = np.array(
            [
                [
                    system.atom_index([AtomSite("A", 0, "CA")])[0],
                    system.atom_index([AtomSite("A", 0, "N")])[0],
                ],
                [
                    system.atom_index([AtomSite("A", 1, "CA")])[0],
                    system.atom_index([AtomSite("A", 1, "O")])[0],
                ],
            ],
            dtype=np.int64,
        )
        assert resolved.shape == (2, 2)
        np.testing.assert_array_equal(resolved, expected)

    def test_empty(self, peptide):
        resolved = resolve_constraint_atoms((), peptide("ALA").system)
        assert resolved.shape == (2, 0)
        assert resolved.dtype == np.int64

    @pytest.mark.parametrize(
        "site",
        [AtomSite("Z", 0, "CA"), AtomSite("A", 9, "CA"), AtomSite("A", 0, "ZZ")],
    )
    def test_unknown_site(self, peptide, site):
        constraint = ContactConstraint(AtomSite("A", 0, "CA"), site)
        with pytest.raises(InvalidRequestError) as error:
            resolve_constraint_atoms((constraint,), peptide("ALA").system)
        assert error.value.code == "value_invalid"


class TestDistanceRestraintPotential:
    def potential(self, lower: float, upper: float, weight: float = 1.0) -> OFoldDistanceRestraintPotential:
        return OFoldDistanceRestraintPotential(
            torch.tensor([[0], [1]], dtype=torch.long),
            torch.tensor([lower], dtype=torch.float64),
            torch.tensor([upper], dtype=torch.float64),
            torch.tensor([weight], dtype=torch.float64),
        )

    def test_inside_bounds_zero(self):
        potential = self.potential(1.0, 2.0, 2.0)
        coordinates = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=torch.float64)
        assert potential(coordinates).item() == 0.0
        energy, gradient = potential.energy_and_gradient(coordinates)
        assert energy.item() == 0.0
        assert torch.equal(gradient, torch.zeros_like(coordinates))
        assert torch.equal(potential.project(coordinates), torch.zeros_like(coordinates))

    def test_above_upper_bound_energy_and_gradient(self):
        potential = self.potential(1.5, 2.5, 2.0)
        coordinates = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=torch.float64)
        expected = 0.5 * 2.0 * (10.0 - 2.5) ** 2
        assert potential(coordinates).item() == pytest.approx(expected)
        energy, gradient = potential.energy_and_gradient(coordinates)
        assert energy.item() == pytest.approx(expected)
        assert torch.isfinite(gradient).all()
        expected_gradient = torch.tensor([[-15.0, 0.0, 0.0], [15.0, 0.0, 0.0]], dtype=torch.float64)
        assert torch.allclose(gradient, expected_gradient)

    def test_below_lower_bound_energy_and_gradient(self):
        potential = self.potential(1.0, 2.0, 1.0)
        coordinates = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float64)
        energy, gradient = potential.energy_and_gradient(coordinates)
        assert energy.item() == pytest.approx(0.125)
        expected_gradient = torch.tensor([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=torch.float64)
        assert torch.allclose(gradient, expected_gradient)

    def test_projection_reduces_violation(self):
        potential = self.potential(1.5, 2.5, 2.0)
        coordinates = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=torch.float64)
        delta = potential.project(coordinates)
        projected = coordinates + delta
        distance = torch.linalg.vector_norm(projected[0] - projected[1])
        assert distance.item() < 10.0
        assert distance.item() == pytest.approx(2.5, abs=1e-4)
        assert potential(projected).item() == pytest.approx(0.0, abs=1e-4)


class TestPreparation:
    def test_processor_features(self, peptide):
        structure = peptide("ALA", "GLY")
        constraint = ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA"), 1.0, 4.0, 2.0)
        processor = OFoldProcessor()
        prepared = processor.prepare_input(structure, constraints=(constraint,))
        features = prepared.features.tfg_features
        assert features is not None
        slots = prepared.context.slots
        slot_of = np.full(len(structure.system.atom_symbol), -1, dtype=np.int64)
        slot_of[slots.atom] = np.arange(len(slots.atom))
        expected = slot_of[resolve_constraint_atoms((constraint,), structure.system)]
        assert features.restraint_index.shape == (2, 1)
        assert features.restraint_index.dtype == torch.long
        np.testing.assert_array_equal(features.restraint_index.cpu().numpy(), expected)
        assert torch.allclose(features.restraint_lower_bound, torch.tensor([1.0], dtype=torch.float32))
        assert torch.allclose(features.restraint_upper_bound, torch.tensor([4.0], dtype=torch.float32))
        assert torch.allclose(features.restraint_weight, torch.tensor([2.0], dtype=torch.float32))

        unconstrained = processor.prepare_input(structure)
        assert unconstrained.features.tfg_features is None
        guided = processor.prepare_input(structure, tfg_guidance=True)
        assert guided.features.tfg_features is not None
        assert guided.features.tfg_features.restraint_index.shape == (2, 0)
        assert guided.features.tfg_features.restraint_lower_bound.shape == (0,)

    def test_processor_rejects_unaddressed_atom(self, peptide):
        structure = peptide("ALA", "GLY")
        names = structure.system.text("atom", structure.system.atom_symbol).tolist()
        assert "H" in names
        constraint = ContactConstraint(AtomSite("A", 0, "H"), AtomSite("A", 1, "CA"))
        with pytest.raises(InvalidRequestError) as error:
            OFoldProcessor().prepare_input(structure, constraints=(constraint,))
        assert error.value.code == "value_invalid"

    def test_tfg_potential_distance_only_guidance(self, peptide):
        structure = peptide("ALA", "GLY")
        constraint = ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA"), 1.0, 2.0, 2.0)
        prepared = OFoldProcessor().prepare_input(structure, constraints=(constraint,))
        features = prepared.features.tfg_features
        assert features is not None
        guidance = OFoldTfgGuidance(
            vina_steric=None,
            experimental_torsion=None,
            interchain_bond=None,
            pairwise_distance=None,
            chiral_atom=None,
            stereobond=None,
            planar_improper=None,
            linear_bond=None,
            distance_restraints=OFoldDistanceRestraintTerm(weight=1.0),
        )
        potential = OFoldTfgPotential(features, guidance)
        coordinates = torch.zeros((len(prepared.context.slots.atom), 3), dtype=torch.float32)
        first, second = (int(value) for value in features.restraint_index[:, 0])
        coordinates[first] = torch.tensor([0.0, 0.0, 0.0])
        coordinates[second] = torch.tensor([10.0, 0.0, 0.0])
        energy = potential(coordinates, time=0.5, step_index=0)
        assert energy.item() > 0.0
        energy, gradient = potential.energy_and_gradient(coordinates, time=0.5, step_index=0)
        assert energy.item() > 0.0
        assert torch.isfinite(gradient).all()
        delta = potential.project(coordinates, time=0.5, step_index=0)
        projected = coordinates + delta
        distance = torch.linalg.vector_norm(projected[first] - projected[second])
        assert distance.item() == pytest.approx(2.0, abs=1e-3)

        invalid = OFoldTfgGuidance(
            vina_steric=None,
            experimental_torsion=None,
            interchain_bond=None,
            pairwise_distance=None,
            chiral_atom=None,
            stereobond=None,
            planar_improper=None,
            linear_bond=None,
            distance_restraints=OFoldDistanceRestraintTerm(interval=0),
        )
        with pytest.raises(InvalidRequestError) as error:
            OFoldTfgPotential(features, invalid)
        assert error.value.code == "value_invalid"

    def test_pipeline_prepare_enables_constraint_guidance(self, library, peptide):
        with torch.device("meta"):
            model = OFoldModel()
        pipeline = OFoldPipeline(model=model, processor=OFoldProcessor())
        structure = peptide("ALA", "GLY")
        constraint = ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA"))

        prepared = pipeline.prepare(structure, constraints=(constraint,))
        guidance = prepared.tfg_guidance
        assert guidance is not None
        assert guidance.distance_restraints == OFoldDistanceRestraintTerm()
        for term in (
            guidance.vina_steric,
            guidance.experimental_torsion,
            guidance.interchain_bond,
            guidance.pairwise_distance,
            guidance.chiral_atom,
            guidance.stereobond,
            guidance.planar_improper,
            guidance.linear_bond,
        ):
            assert term is None
        assert prepared.prepared.features.tfg_features is not None
        assert prepared.prepared.features.tfg_features.restraint_index.shape == (2, 1)

        supplied = OFoldTfgGuidance()
        with_constraints = pipeline.prepare(structure, tfg_guidance=supplied, constraints=(constraint,))
        assert with_constraints.tfg_guidance is not supplied
        assert with_constraints.tfg_guidance is not None
        assert with_constraints.tfg_guidance.distance_restraints == OFoldDistanceRestraintTerm()
        assert with_constraints.tfg_guidance.vina_steric == supplied.vina_steric
