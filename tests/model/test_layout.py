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

r"""Behavior of ofold.model.layout."""

from __future__ import annotations

import numpy as np
import pytest

from ofold.data.molecular import EntityType, MolecularSystem, MonomerType
from ofold.data.structure import Structure
from ofold.data.tokenization import TOKEN_INDEX, Encoding
from ofold.model.layout import LayoutTable, model_tokens, slot_map, token_frames, token_layout, token_representatives

PROTEIN = MonomerType.PROTEIN


def table(**changes) -> LayoutTable:
    values = {
        "centre_atom": {PROTEIN: "CA"},
        "frame_atoms": {PROTEIN: ("N", "CA", "C")},
        "representative": {TOKEN_INDEX["G"]: "CA"},
        "representative_default": {PROTEIN: "CB"},
    }
    return LayoutTable(**(values | changes))


def names(structure, atoms) -> list[str]:
    return structure.system.text("atom", structure.system.atom_symbol[atoms]).tolist()


class TestTokenLayout:
    def test_nonstandard_per_atom(self, peptide):
        structure = peptide("ALA", "MSE", "GLY")
        layout = token_layout(structure.system, table())
        counts = np.bincount(layout.token_component, minlength=3)
        assert counts[0] == counts[2] == 1
        assert counts[1] > 1

    def test_unaddressed_atoms(self, peptide):
        structure = peptide("ALA", "GLY")
        layout = token_layout(structure.system, table())
        addressed = names(structure, layout.token_atoms)
        assert "OXT" in addressed
        assert not any(name.startswith("H") for name in addressed)

    def test_excludes_water(self, peptide):
        structure = peptide("ALA", ligands=("HOH",))
        arrays = structure.system.build()
        arrays.columns["entity_type"][1] = int(EntityType.WATER)
        water = Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())
        layout = token_layout(water.system, table())
        assert layout.token_component.tolist() == [0]


class TestSlotMap:
    def test_canonical_atom_slots(self, peptide):
        structure = peptide("ALA", "GLY")
        layout = token_layout(structure.system, table())
        slots = slot_map(structure.system, layout)
        assert slots.atom.tolist() == layout.token_atoms.tolist()
        assert (slots.atom >= 0).all()
        assert len(slots.atom) + len(slots.unaddressed) == len(structure.system.atom_symbol)


class TestModelTokens:
    def test_parent_encoding_loss(self, peptide):
        structure = peptide("ALA", "MSE")
        layout = token_layout(structure.system, table())
        tokens, loss = model_tokens(structure.system, layout)
        assert tokens[0] == TOKEN_INDEX["A"]
        assert set(tokens[1:].tolist()) == {TOKEN_INDEX["M"]}
        assert len(tokens) > 2
        assert loss.component.tolist() == [1]
        assert loss.encoding.tolist() == [Encoding.PARENT]


class TestTokenGeometry:
    @pytest.mark.parametrize("residue,expected", [("GLY", "CA"), ("ALA", "CB")])
    def test_representative_atom(self, peptide, residue, expected):
        structure = peptide(residue)
        layout = token_layout(structure.system, table())
        assert names(structure, token_representatives(structure.system, layout, table())) == [expected]

    def test_frame_atoms(self, peptide):
        structure = peptide("ALA")
        layout = token_layout(structure.system, table())
        assert names(structure, token_frames(structure.system, layout, table())[0]) == ["N", "CA", "C"]
