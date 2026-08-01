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

r"""Behavior of ofold.model.targets."""

from __future__ import annotations

import numpy as np
import pytest

from ofold.data.molecular import MolecularSystem, MonomerType
from ofold.data.projection import project_atoms
from ofold.data.structure import CoordinateEvidence, ResolutionKind, Structure, replace_coordinates
from ofold.data.tokenization import select_tokens
from ofold.errors import InvalidRequestError
from ofold.model.layout import LayoutTable, slot_map, token_layout
from ofold.model.preparation import PreparationContext, PreparationRecord, PreparedInput
from ofold.model.targets import SymmetryPolicy, TruthState, prepare_target
from ofold.provenance import Basis, Records, Resolution, state

PROTEIN = MonomerType.PROTEIN
TABLE = LayoutTable(
    centre_atom={PROTEIN: "CA"},
    frame_atoms={},
    representative={},
    representative_default={},
)
POLICY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)


@pytest.fixture
def task():
    def prepare(structure, *, cropped=False):
        layout = token_layout(structure.system, TABLE)
        if cropped:
            layout = select_tokens(layout, np.arange(len(layout.token_component)) == 0)
        return PreparedInput(
            None,
            PreparationContext(
                structure,
                slot_map(structure.system, layout),
                PreparationRecord(Records.empty(), np.zeros(len(structure.system.component_symbol), dtype=np.uint8)),
            ),
        )

    return prepare


class TestPrepareTarget:
    def test_predicted_coordinates_are_not_resolved_labels(self, peptide, task):
        structure = peptide("ALA")
        predicted, _ = replace_coordinates(
            structure,
            np.array([0]),
            structure.coordinates[[0]],
            scope=np.arange(len(structure.coordinates)) == 0,
            evidence=CoordinateEvidence.PREDICTED,
        )
        target = prepare_target(task(predicted), predicted, symmetry=POLICY)
        assert target.coordinate_evidence[0] == CoordinateEvidence.PREDICTED
        assert not target.resolved_label_mask.any()

    def test_unoccupied_is_not_a_resolved_negative(self, peptide, task):
        structure = peptide("ALA")
        arrays = structure.build()
        arrays.columns["occupancy_state"][0] = state(Resolution.KNOWN, Basis.DECLARED)
        arrays.columns["occupancy"][0] = 0.0
        truth = Structure.from_arrays(structure.system, arrays)
        target = prepare_target(task(truth), truth, symmetry=POLICY)
        assert target.truth[0] == TruthState.OBSERVED_UNOCCUPIED
        assert target.coordinate_evidence[0] == CoordinateEvidence.OBSERVED
        assert not target.resolved_label_mask[0]
        assert target.resolved_label_mask[1:].any()

    def test_truth_states(self, peptide, task):
        structure = peptide("ALA", ligands=("ACT",))
        hidden = np.zeros(len(structure.coordinates), dtype=bool)
        hidden[1] = True
        unobserved, _ = replace_coordinates(
            structure, np.zeros(0, dtype=np.int64), np.zeros((0, 3)), scope=hidden, evidence=CoordinateEvidence.OBSERVED
        )
        prepared = task(unobserved)
        target = prepare_target(prepared, unobserved, symmetry=POLICY)
        assert target.truth[1] == TruthState.UNOBSERVED
        assert (target.truth[prepared.context.slots.unaddressed] == TruthState.EXCLUDED_BY_LAYOUT).all()
        assert (target.coordinates[target.truth != TruthState.OBSERVED] == 0).all()

    @pytest.mark.parametrize("case", ["reordered", "missing", "cropped", "unoccupied"])
    def test_independent_truth(self, polymers, task, case):
        source = Structure.unobserved(polymers(("A", "P", ("ALA",)), ("B", "P", ("ALA",))))
        arrays = polymers(("B", "P", ("ALA",)), ("A", "P", ("ALA",))).build()
        arrays.columns["atom_symbol"][:] = [1, 0, 1, 0]
        truth = Structure.unobserved(MolecularSystem.from_arrays(arrays))
        truth, _ = replace_coordinates(
            truth,
            np.arange(4),
            np.array([[40, 0, 0], [30, 0, 0], [20, 0, 0], [10, 0, 0]]),
            scope=np.ones(4, dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        expected = np.array([[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0]], dtype=float)
        states = np.full(4, TruthState.OBSERVED)
        if case == "missing":
            truth, _ = project_atoms(truth, np.array([True, True, False, True]))
            states[1] = TruthState.UNOBSERVED
        elif case == "cropped":
            states[2:] = TruthState.EXCLUDED_BY_LAYOUT
        elif case == "unoccupied":
            observation = truth.build()
            observation.columns["occupancy_state"][3] = state(Resolution.KNOWN, Basis.DECLARED)
            observation.columns["system_resolution_ptr"] = np.array([0, 1])
            observation.columns["resolution"] = np.array([2.5])
            observation.columns["resolution_kind"] = np.array([ResolutionKind.REFINEMENT], dtype=np.uint8)
            observation.columns["resolution_state"] = np.array(
                [state(Resolution.KNOWN, Basis.DECLARED)], dtype=np.uint8
            )
            truth = Structure.from_arrays(truth.system, observation)
            states[0] = TruthState.OBSERVED_UNOCCUPIED
        expected[states != TruthState.OBSERVED] = 0

        prepared = task(source, cropped=case == "cropped")
        target = prepare_target(prepared, truth, symmetry=POLICY)

        np.testing.assert_array_equal(target.truth, states)
        np.testing.assert_array_equal(target.coordinates, expected)
        assert target.resolution == (2.5 if case == "unoccupied" else None)
        assert not prepared.context.structure.coordinate_mask.any()


def test_same_system_atom_matching(peptide):
    from ofold.model.targets import match_atoms

    structure = peptide("ALA", "GLY")
    system = structure.system
    separate_system = MolecularSystem.from_arrays(system.build())
    equivalent = Structure.from_arrays(separate_system, structure.build())
    atoms = np.array([len(system.atom_symbol) - 1, 0, -1, 0], dtype=np.int64)
    np.testing.assert_array_equal(match_atoms(system, atoms, structure), match_atoms(system, atoms, equivalent))
    for target in (structure, equivalent):
        with pytest.raises(IndexError):
            match_atoms(system, np.array([len(system.atom_symbol)]), target)
        with pytest.raises(InvalidRequestError, match="shape"):
            match_atoms(system, np.array([[0]]), target)
