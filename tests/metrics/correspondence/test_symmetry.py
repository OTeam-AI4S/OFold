# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.metrics.correspondence.symmetry."""

from __future__ import annotations

import numpy as np

from ofold.chemistry.construction import PolymerSequence, Recipe, build_system
from ofold.data.structure import Structure
from ofold.metrics.correspondence import allowed_atom_swaps, polymer_atoms, symmetric_atom_pairs


class TestSymmetricAtomPairs:
    def test_phosphate_oxygen_swaps(self, library) -> None:
        seq = PolymerSequence("polydeoxyribonucleotide", ("DA", "DA"))
        system, _, _ = build_system(Recipe({"D": seq}, {"A": "D"}), library)
        structure = Structure.unobserved(system)
        atoms, residue, names, _, _ = polymer_atoms(structure)
        pairs = symmetric_atom_pairs(structure, atoms, residue)
        assert len(pairs) >= 1
        assert {str(names[pairs[0, 0]]), str(names[pairs[0, 1]])} == {"OP1", "OP2"}
        allowed = allowed_atom_swaps(structure, atoms[pairs], residue[pairs[:, 0]])
        assert np.all(allowed)
