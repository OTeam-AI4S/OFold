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

r"""Behavior of ofold.model.preparation."""

from __future__ import annotations

import numpy as np
import pytest

from ofold.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
from ofold.chemistry.definitions import ChemicalComponent, define_component
from ofold.data.molecular import AtomSite, DefinitionScope, EndpointState, EntityType, MolecularSystem, MonomerType
from ofold.data.structure import CoordinateEvidence, Structure
from ofold.errors import ContradictionError, InsufficientInformationError, RecordKind
from ofold.model.layout import LayoutTable, slot_map, token_layout
from ofold.model.preparation import (
    ConformerSource,
    GatingPolicy,
    PreparationContext,
    PreparationRecord,
    PreparedInput,
    decode_coordinates,
    gate,
    missing_reference,
    reference_conformers,
)
from ofold.model.processor import OFoldProcessor
from ofold.provenance import SubjectKind
from tests.chemistry.builders import make_items

PROTEIN = MonomerType.PROTEIN
TABLE = LayoutTable(
    centre_atom={PROTEIN: "CA"},
    frame_atoms={},
    representative={},
    representative_default={},
)


def prepared(structure: Structure) -> PreparedInput[None]:
    slots = slot_map(structure.system, token_layout(structure.system, TABLE))
    record = PreparationRecord(gate(structure, slots, GatingPolicy()), np.zeros(0, dtype=np.uint8))
    return PreparedInput(None, PreparationContext(structure, slots, record))


def rebuilt(structure: Structure, **cells) -> Structure:
    arrays = structure.system.build()
    for column, (index, value) in cells.items():
        arrays.columns[column][index] = value
    return Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())


def water_structure(peptide) -> Structure:
    structure = peptide("ALA", ligands=("HOH",))
    arrays = structure.system.build()
    arrays.columns["entity_type"][1] = int(EntityType.WATER)
    return Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())


def mos_component(charges: tuple[object, ...] = ("?", -1, -2, -2, 0)) -> ChemicalComponent:
    r"""wwPDB CCD ``MOS`` (dioxidosulfanylidenemolybdenum), whose transition-metal ``MO`` charge is ``?``."""
    return define_component(
        make_items(
            {"id": "MOS", "type": "NON-POLYMER"},
            atoms={
                "atom_id": ("MO", "S", "O1", "O2", "H1"),
                "type_symbol": ("MO", "S", "O", "O", "H"),
                "charge": charges,
                "pdbx_aromatic_flag": ("N",) * 5,
                "pdbx_leaving_atom_flag": ("N",) * 5,
                "pdbx_stereo_config": ("N",) * 5,
                "pdbx_model_Cartn_x_ideal": (0.202, -0.758, -1.175, 0.840, -1.979),
                "pdbx_model_Cartn_y_ideal": (0.135, 0.633, 0.674, 1.666, 0.612),
                "pdbx_model_Cartn_z_ideal": (-0.296, 1.813, -1.050, -0.367, 1.721),
            },
            bonds={
                "atom_id_1": ("MO", "MO", "MO", "S"),
                "atom_id_2": ("S", "O1", "O2", "H1"),
                "value_order": ("SING", "DOUB", "DOUB", "SING"),
                "pdbx_aromatic_flag": ("N",) * 4,
                "pdbx_stereo_config": ("N",) * 4,
            },
        ),
        scope=DefinitionScope.ARCHIVE,
    )


class TestDecode:
    def test_unpredicted_atoms_invalid(self, peptide):
        structure = peptide("ALA")
        task = prepared(structure)
        decoded, report = decode_coordinates(task, np.ones((len(task.context.slots.atom), 3)))
        assert (decoded.coordinate_evidence[task.context.slots.atom] == CoordinateEvidence.PREDICTED).all()
        assert len(report.invalidated_unwritten) == len(structure.coordinates) - len(task.context.slots.atom)
        assert report.frame_withdrawn

    def test_input_coordinates_ignored(self, peptide):
        structure = peptide("ALA", "GLY")
        moved = structure.build()
        moved.columns["coordinates"] += 10.0
        size = len(prepared(structure).context.slots.atom)
        output = np.arange(size * 3, dtype=np.float64).reshape(size, 3)
        first = decode_coordinates(prepared(structure), output)[0]
        other = Structure.from_arrays(structure.system, moved)
        second = decode_coordinates(prepared(other), output)[0]
        assert first.digest() == second.digest()


class TestGate:
    def test_conflict_outside_slots(self, peptide):
        structure = water_structure(peptide)
        ligand_atom = int(structure.system.component_atom_ptr[1])
        conflicted = rebuilt(
            structure, atom_endpoint_state=(ligand_atom, EndpointState.CONFLICT), component_topology_complete=(1, False)
        )
        task = prepared(conflicted)
        assert task.context.record.records.counts() == {"prepare_accepted_incomplete": 1}

    def test_conflict_bonded_to_slot(self, peptide):
        structure = peptide("ALA")
        beta = int(np.flatnonzero(structure.system.text("atom", structure.system.atom_symbol) == "CB")[0])
        conflicted = rebuilt(
            structure, atom_endpoint_state=(beta, EndpointState.CONFLICT), component_topology_complete=(0, False)
        )
        with pytest.raises(ContradictionError, match="prepare_source_conflict"):
            prepared(conflicted)

    def test_incomplete_outside_slots(self, peptide):
        structure = water_structure(peptide)
        open_ligand = rebuilt(structure, component_topology_complete=(1, False))
        task = prepared(open_ligand)
        assert task.context.record.records.counts() == {"prepare_accepted_incomplete": 1}

    def test_unknown_required_state(self, peptide):
        structure = peptide("ALA")
        unknown = rebuilt(structure, formal_charge_state=(1, 8), formal_charge=(1, 0))
        slots = slot_map(unknown.system, token_layout(unknown.system, TABLE))
        with pytest.raises(InsufficientInformationError, match="prepare_unknown_feature"):
            gate(unknown, slots, GatingPolicy(required_states=frozenset({"formal_charge"})))

    def test_unknown_metal_charge_admission(self, library, placed):
        mos = mos_component()
        recipe = Recipe(
            {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY")), "L": Molecule(("MOS",))},
            {"A": "P", "B": "L"},
        )
        system, _, _ = build_system(recipe, library, components={"MOS": mos})
        structure = placed(system)
        slots = slot_map(system, token_layout(system, TABLE))
        required = frozenset({"atomic_number", "formal_charge"})
        with pytest.raises(InsufficientInformationError, match="prepare_unknown_feature") as refused:
            gate(structure, slots, GatingPolicy(required_states=required))
        assert refused.value.detail["column"] == "formal_charge"

        metal_policy = GatingPolicy(required_states=required, allow_unknown_metal_charge=True)
        records = gate(structure, slots, metal_policy)
        mo = int(system.atom_index([AtomSite("B", 0, "MO")])[0])
        findings = records.where(code="prepare_unknown_metal_charge")
        assert len(findings) == 1
        assert findings[0].kind is RecordKind.FINDING
        assert findings[0].subject == (SubjectKind.ATOM, mo)

        nonmetal_unknown = mos_component(charges=(0, "?", -2, -2, 0))
        bad_system, _, _ = build_system(recipe, library, components={"MOS": nonmetal_unknown})
        bad_slots = slot_map(bad_system, token_layout(bad_system, TABLE))
        with pytest.raises(InsufficientInformationError, match="prepare_unknown_feature") as nonmetal_refused:
            gate(placed(bad_system), bad_slots, metal_policy)
        assert nonmetal_refused.value.detail["column"] == "formal_charge"


class TestReferenceConformers:
    def test_definition_charge(self, peptide):
        structure = peptide("ALA", ligands=("ACT",))
        oxygen = int(structure.system.atom_index([AtomSite("B", 0, "OXT")])[0])
        target = rebuilt(structure, formal_charge=(oxygen, 0))
        task = OFoldProcessor().prepare_input(target)
        slot = task.context.slots.atom == oxygen
        assert task.features.reference_charges[0, slot].item() == -1
        assert target.system.formal_charge[oxygen] == 0

    def test_pool_coordinates(self, peptide):
        structure = peptide("ALA")
        slots = prepared(structure).context.slots
        coordinates, source, _ = reference_conformers(structure, slots, embed=np.zeros(1, dtype=bool), seed=1016)
        pool, _ = structure.system.reference_coordinates()
        np.testing.assert_array_equal(coordinates, pool[slots.atom])
        assert (source == ConformerSource.REFERENCE).all()

    def test_unconsumed_atom_ignored(self, peptide):
        structure = peptide("ALA")
        hydrogen = int(np.flatnonzero(structure.system.text("atom", structure.system.atom_symbol) == "H")[0])
        extra = rebuilt(structure, atom_reference_row=(hydrogen, -1))
        slots = prepared(extra).context.slots
        _, source, _ = reference_conformers(extra, slots, embed=np.zeros(1, dtype=bool), seed=1016)
        assert (source == ConformerSource.REFERENCE).all()

    def test_missing_not_embedded(self, peptide):
        structure = peptide("ALA")
        missing = rebuilt(structure, atom_reference_row=(slice(None), -1))
        assert missing_reference(missing.system).tolist() == [True]
        slots = prepared(missing).context.slots
        with pytest.raises(InsufficientInformationError, match="prepare_reference_missing"):
            reference_conformers(missing, slots, embed=np.zeros(1, dtype=bool), seed=1016)
