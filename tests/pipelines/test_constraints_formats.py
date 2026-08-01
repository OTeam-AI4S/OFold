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

r"""External constraint formats and constraint satisfaction reports."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ofold.data.molecular import AtomSite
from ofold.data.structure import Structure
from ofold.errors import InvalidRequestError
from ofold.pipelines import (
    ConstraintReport,
    constraints_from_external,
    evaluate_constraints,
)
from ofold.pipelines.constraint_report import (
    constraint_report_to_dict,
    constraint_report_to_json,
    evaluate_prediction_constraints,
)
from ofold.pipelines.constraints import (
    ContactConstraint,
    resolve_constraint_atoms,
)
from ofold.pipelines.input import resolve_structure_input


@pytest.fixture
def protein_ligand(peptide):
    r"""Entity 1: protein chain A with ALA-ALA; entity 2: ligand chain B with ZN."""
    return peptide("ALA", "ALA", ligands=("ZN",))


@pytest.fixture
def two_copies(peptide):
    r"""One protein entity with two copies: chain A and chain B, each ALA-ALA."""
    return peptide("ALA", "ALA", copies=2)


@pytest.fixture
def two_proteins(polymers):
    r"""Entity 1: protein chain A with ALA-GLY; entity 2: protein chain B with ALA-GLY."""
    return Structure.unobserved(polymers(("A", "P", ("ALA", "GLY")), ("B", "Q", ("ALA", "GLY"))))


class TestExternalConstraints:
    def test_public_exports(self):
        import ofold.pipelines as pipelines

        assert pipelines.constraints_from_external is constraints_from_external
        assert pipelines.evaluate_constraints is evaluate_constraints
        assert pipelines.ConstraintReport is ConstraintReport

    def test_example_contact_with_atoms_and_bounds(self, protein_ligand):
        spec = {
            "constraint": {
                "contact": [
                    {
                        "entity1": 1,
                        "copy1": 1,
                        "position1": 1,
                        "atom1": "CB",
                        "entity2": 2,
                        "copy2": 1,
                        "position2": 1,
                        "atom2": "ZN",
                        "min_distance": 3,
                        "max_distance": 5,
                    }
                ]
            }
        }

        constraints = constraints_from_external(spec, protein_ligand)

        assert len(constraints) == 1
        constraint = constraints[0]
        assert constraint.first == AtomSite("A", 0, "CB")
        assert constraint.second == AtomSite("B", 0, "ZN")
        assert (constraint.min_distance, constraint.max_distance, constraint.weight) == (3.0, 5.0, 1.0)

    def test_standard_protein_token_contact_defaults_and_aliases(self, two_proteins):
        entry = {
            "entity1": 1,
            "copy1": 1,
            "position1": 2,
            "entity2": 2,
            "copy2": 1,
            "position2": 1,
            "max_distance": 6,
        }
        payload = {"contact": [entry]}

        constraints = constraints_from_external(payload, two_proteins)

        assert len(constraints) == 1
        constraint = constraints[0]
        assert constraint.first == AtomSite("A", 1, "CA")
        assert constraint.second == AtomSite("B", 0, "CA")
        assert (constraint.min_distance, constraint.max_distance, constraint.weight) == (0.0, 6.0, 1.0)

        assert constraints_from_external({"constraint": payload}, two_proteins) == constraints
        assert constraints_from_external({"constraints": {"contacts": [entry]}}, two_proteins) == constraints
        assert constraints_from_external({"constraint": [entry]}, two_proteins) == constraints
        assert constraints_from_external([entry], two_proteins) == constraints

    def test_copy_ordinal_and_component_position(self, two_copies):
        spec = {
            "constraint": {
                "contact": [
                    {
                        "entity1": 1,
                        "copy1": 2,
                        "position1": 2,
                        "entity2": 1,
                        "copy2": 1,
                        "position2": 1,
                        "max_distance": 15,
                    }
                ]
            }
        }

        (constraint,) = constraints_from_external(spec, two_copies)

        assert constraint.first == AtomSite("B", 1, "CA")
        assert constraint.second == AtomSite("A", 0, "CA")
        assert constraint.max_distance == 15.0

    def test_job_metadata_is_accepted(self, protein_ligand):
        spec = {
            "name": "example",
            "sequences": [{"proteinChain": {"sequence": "AA", "count": 1}}],
            "modelSeeds": [],
            "constraint": {
                "contact": [
                    {
                        "entity1": 1,
                        "copy1": 1,
                        "position1": 1,
                        "atom1": "CA",
                        "entity2": 2,
                        "copy2": 1,
                        "position2": 1,
                        "atom2": "ZN",
                        "max_distance": 7,
                    }
                ]
            },
        }

        (constraint,) = constraints_from_external(spec, protein_ligand)

        assert constraint.first == AtomSite("A", 0, "CA")
        assert constraint.second == AtomSite("B", 0, "ZN")
        assert (constraint.min_distance, constraint.max_distance) == (0.0, 7.0)

    @pytest.mark.parametrize(
        ("kind", "key"),
        [("rna", "A"), ("dna", "A")],
    )
    def test_nucleic_acid_token_contact_default_is_c1_prime(self, library, kind, key):
        structure, _ = resolve_structure_input(
            {"entities": [{"id": ["N1", "N2"], kind: key * 2}]},
            library=library,
        )
        spec = {
            "contact": [
                {
                    "entity1": 1,
                    "copy1": 1,
                    "position1": 1,
                    "entity2": 1,
                    "copy2": 2,
                    "position2": 2,
                    "max_distance": 8,
                }
            ]
        }

        (constraint,) = constraints_from_external(spec, structure)

        assert constraint.first == AtomSite("N1", 0, "C1'")
        assert constraint.second == AtomSite("N2", 1, "C1'")

    @pytest.mark.parametrize(
        "missing",
        ["entity1", "copy1", "position1", "entity2", "copy2", "position2", "max_distance"],
    )
    def test_required_contact_fields(self, two_proteins, missing):
        entry = {
            "entity1": 1,
            "copy1": 1,
            "position1": 1,
            "entity2": 2,
            "copy2": 1,
            "position2": 1,
            "max_distance": 8,
        }
        del entry[missing]

        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external({"contact": [entry]}, two_proteins)

        assert error.value.code == "value_invalid"
        assert missing in str(error.value)

    def test_same_chain_contact_is_rejected(self, two_proteins):
        entry = {
            "entity1": 1,
            "copy1": 1,
            "position1": 1,
            "entity2": 1,
            "copy2": 1,
            "position2": 2,
            "max_distance": 8,
        }

        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external({"contact": [entry]}, two_proteins)

        assert error.value.code == "value_invalid"
        assert "same chain" in str(error.value)

    @pytest.mark.parametrize(
        "atoms",
        [{"atom1": "CA"}, {"atom2": "CA"}],
    )
    def test_one_sided_atom_contact_is_rejected(self, two_proteins, atoms):
        entry = {
            "entity1": 1,
            "copy1": 1,
            "position1": 1,
            "entity2": 2,
            "copy2": 1,
            "position2": 1,
            "max_distance": 8,
        }
        entry.update(atoms)

        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external({"contact": [entry]}, two_proteins)

        assert error.value.code == "value_invalid"
        assert "atom1 and atom2" in str(error.value)

    def test_integer_atom_selector_is_rejected(self, protein_ligand):
        entry = {
            "entity1": 1,
            "copy1": 1,
            "position1": 1,
            "atom1": 0,
            "entity2": 2,
            "copy2": 1,
            "position2": 1,
            "atom2": 1,
            "max_distance": 8,
        }

        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external({"contact": [entry]}, protein_ligand)

        assert error.value.code == "value_invalid"
        assert "atom_map_to_atom_name" in str(error.value)

    def test_non_polymer_token_default_is_rejected(self, protein_ligand):
        entry = {
            "entity1": 1,
            "copy1": 1,
            "position1": 1,
            "entity2": 2,
            "copy2": 1,
            "position2": 1,
            "max_distance": 8,
        }

        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external({"contact": [entry]}, protein_ligand)

        assert error.value.code == "value_invalid"
        assert "token-level contact default is unsupported" in str(error.value)
        assert "ZN" in str(error.value)

    def test_modified_residue_token_default_is_rejected(self, peptide):
        structure = peptide("MSE", copies=2)
        entry = {
            "entity1": 1,
            "copy1": 1,
            "position1": 1,
            "entity2": 1,
            "copy2": 2,
            "position2": 1,
            "max_distance": 8,
        }

        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external({"contact": [entry]}, structure)

        assert error.value.code == "value_invalid"
        assert "token-level contact default is unsupported" in str(error.value)
        assert "MSE" in str(error.value)

    @pytest.mark.parametrize(
        "spec",
        [
            None,
            {},
            [],
            {"constraint": {}},
            {"constraint": {"contact": []}},
            {"constraint": None},
            {"contact": None},
        ],
    )
    def test_empty_inputs(self, two_proteins, spec):
        assert constraints_from_external(spec, two_proteins) == ()

    @pytest.mark.parametrize(
        ("change", "fragment"),
        [
            ({"entity1": 0}, "entity1"),
            ({"entity1": 3}, "unknown entity"),
            ({"copy1": 2}, "unknown copy"),
            ({"copy1": 0}, "copy1"),
            ({"position1": 3}, "unknown residue position"),
            ({"atom1": "ZZ"}, "unknown atom"),
            ({"position2": 2}, "unknown residue position"),
        ],
    )
    def test_invalid_addressing(self, protein_ligand, change, fragment):
        entry = {
            "entity1": 1,
            "copy1": 1,
            "position1": 1,
            "atom1": "CB",
            "entity2": 2,
            "copy2": 1,
            "position2": 1,
            "atom2": "ZN",
            "max_distance": 8,
        }
        entry.update(change)

        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external({"contact": [entry]}, protein_ligand)

        assert error.value.code == "value_invalid"
        assert fragment in str(error.value)

    @pytest.mark.parametrize(
        "spec",
        [
            {"contact": [{"entity1": 1, "position1": 1}]},
            {
                "contact": [
                    {
                        "entity1": 1,
                        "copy1": 1,
                        "position1": 1,
                        "entity2": 2,
                        "copy2": 1,
                        "position2": 1,
                        "max_distance": 8,
                        "extra": 1,
                    }
                ]
            },
            {
                "contact": [
                    {
                        "entity1": 1,
                        "copy1": 1,
                        "position1": 1,
                        "entity2": 2,
                        "copy2": 1,
                        "position2": 1,
                        "max": 6,
                    }
                ]
            },
            {
                "contact": [
                    {
                        "entity1": 1,
                        "copy1": 1,
                        "position1": 1,
                        "entity2": 2,
                        "copy2": 1,
                        "position2": 1,
                        "max_distance": 8,
                        "weight": 2,
                    }
                ]
            },
            {"contact": {"entity1": 1, "position1": 1}},
            {"unknown": []},
            {"constraint": {"contact": []}, "constraints": {"contact": []}},
            [{"sequences": [], "constraint": {"contact": []}}],
            "not a mapping",
        ],
    )
    def test_malformed_spec(self, two_proteins, spec):
        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external(spec, two_proteins)
        assert error.value.code == "value_invalid"

    @pytest.mark.parametrize(
        "spec",
        [
            {
                "constraint": {
                    "pocket": {
                        "binder_chain": {"entity": 2, "copy": 1},
                        "contact_residues": [{"entity": 1, "copy": 1, "position": 1}],
                        "max_distance": 8,
                    }
                }
            },
            {
                "pocket": {
                    "binder_chain": {"entity": 2, "copy": 1},
                    "contact_residues": [],
                    "max_distance": 8,
                }
            },
        ],
    )
    def test_pocket_is_explicitly_unsupported(self, two_proteins, spec):
        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external(spec, two_proteins)
        assert error.value.code == "value_invalid"
        assert "constraint.pocket" in str(error.value)

    def test_explicit_atom_must_exist(self, peptide):
        structure = peptide("GLY", copies=2)
        spec = {
            "contact": [
                {
                    "entity1": 1,
                    "copy1": 1,
                    "position1": 1,
                    "atom1": "CB",
                    "entity2": 1,
                    "copy2": 2,
                    "position2": 1,
                    "atom2": "CA",
                    "max_distance": 8,
                }
            ]
        }
        with pytest.raises(InvalidRequestError) as error:
            constraints_from_external(spec, structure)
        assert error.value.code == "value_invalid"
        assert "unknown atom" in str(error.value)


class TestConstraintReport:
    def test_satisfied_violated_and_counts(self, peptide):
        structure = peptide("ALA", "GLY")
        first = AtomSite("A", 0, "CA")
        second = AtomSite("A", 1, "CA")
        probe = ContactConstraint(first, second)
        indices = resolve_constraint_atoms((probe,), structure.system)
        distance = float(
            np.linalg.norm(structure.coordinates[int(indices[0, 0])] - structure.coordinates[int(indices[1, 0])])
        )
        assert distance > 0.0
        satisfied = ContactConstraint(first, second, 0.0, distance + 1.0)
        above = ContactConstraint(first, second, 0.0, max(distance - 1.0, 0.0))
        below = ContactConstraint(first, second, distance + 1.0, distance + 2.0)

        report = evaluate_constraints(structure, (satisfied, above, below))

        assert isinstance(report, ConstraintReport)
        assert len(report.constraints) == 3
        assert [item.index for item in report.constraints] == [0, 1, 2]
        assert [item.satisfied for item in report.constraints] == [True, False, False]
        assert report.constraints[0].distance == pytest.approx(distance)
        assert report.constraints[0].violation == 0.0
        assert report.constraints[1].distance == pytest.approx(distance)
        assert report.constraints[1].violation == pytest.approx(distance - max(distance - 1.0, 0.0))
        assert report.constraints[2].distance == pytest.approx(distance)
        assert report.constraints[2].violation == pytest.approx(1.0)
        assert report.constraints[0].first == first
        assert report.constraints[0].second == second
        assert (report.total, report.satisfied, report.violated, report.missing) == (3, 1, 2, 0)
        assert report.summary.to_dict() == {"total": 3, "satisfied": 1, "violated": 2, "missing": 0}
        assert report.summary["total"] == 3
        assert report.summary.total == 3

    def test_missing_coordinates_are_unavailable(self, peptide):
        observed = peptide("ALA", "GLY")
        unobserved = Structure.unobserved(observed.system)
        constraint = ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA"))

        report = evaluate_constraints(unobserved, (constraint,))

        assert len(report.constraints) == 1
        item = report.constraints[0]
        assert item.distance is None
        assert item.violation is None
        assert item.satisfied is False
        assert item.available is False
        assert (report.total, report.satisfied, report.violated, report.missing) == (1, 0, 0, 1)

        payload = report.to_dict()
        assert payload["constraints"][0]["distance"] is None
        assert payload["constraints"][0]["violation"] is None
        assert payload["constraints"][0]["satisfied"] is False

    def test_json_is_deterministic_and_json_round_trips(self, peptide):
        structure = peptide("ALA", "GLY")
        unobserved = Structure.unobserved(structure.system)
        constraint = ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA"), 0.0, 1.0)

        observed_report = evaluate_constraints(structure, (constraint,))
        missing_report = evaluate_constraints(unobserved, (constraint,))

        first_json = constraint_report_to_json(observed_report)
        assert first_json == observed_report.to_json()
        assert first_json == constraint_report_to_json(observed_report)
        decoded = json.loads(first_json)
        assert decoded["summary"] == {"total": 1, "satisfied": 0, "violated": 1, "missing": 0}
        assert decoded["constraints"][0]["index"] == 0
        assert decoded["constraints"][0]["first"] == {"instance": "A", "component": 0, "atom": "CA"}
        assert decoded["constraints"][0]["second"] == {"instance": "A", "component": 1, "atom": "CA"}
        assert decoded["constraints"][0]["max_distance"] == 1.0
        assert decoded["constraints"][0]["distance"] > 1.0
        assert decoded["constraints"][0]["violation"] > 0.0
        assert decoded["constraints"][0]["satisfied"] is False
        assert list(decoded) == ["constraints", "summary"]
        assert constraint_report_to_dict(observed_report) == observed_report.to_dict()

        missing_json = json.loads(constraint_report_to_json(missing_report))
        assert missing_json["summary"] == {"total": 1, "satisfied": 0, "violated": 0, "missing": 1}
        assert missing_json["constraints"][0]["distance"] is None
        assert missing_json["constraints"][0]["satisfied"] is False

    def test_empty_and_candidate_reports(self, peptide):
        structure = peptide("ALA", "GLY")
        unobserved = Structure.unobserved(structure.system)
        constraint = ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA"), 0.0, 100.0)

        empty = evaluate_constraints(structure, ())
        assert empty.constraints == ()
        assert (empty.total, empty.satisfied, empty.violated, empty.missing) == (0, 0, 0, 0)
        assert json.loads(empty.to_json()) == {
            "constraints": [],
            "summary": {"total": 0, "satisfied": 0, "violated": 0, "missing": 0},
        }

        reports = evaluate_prediction_constraints([structure, unobserved], (constraint,))
        assert len(reports) == 2
        assert [item.missing for item in reports] == [0, 1]
        assert reports[0].satisfied == 1
        assert reports[1].satisfied == 0
        assert evaluate_prediction_constraints(structure, (constraint,))[0] == reports[0]
