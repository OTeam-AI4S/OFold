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

r"""PDB export of modified residues: MODRES from occurrence annotations or definition parents."""

from __future__ import annotations

import numpy as np

from ofold.data.molecular import MolecularSystem
from ofold.data.structure import Structure
from ofold.io import assign_author_identifiers, parse_source, read_structure
from ofold.io.pdb.encode import encode_pdb


def modified_lines(data: bytes) -> list[list[str]]:
    return [line.split()[1:] for line in data.decode().splitlines() if line.startswith("MODRES")]


def replaced(structure: Structure, *, parents: tuple[str, ...], values: list[int], occurrence: bool) -> Structure:
    r"""``structure`` with MSE's definition parents or occurrence parent replaced."""
    arrays = structure.system.build()
    symbols = [*arrays.symbols["parent"], *parents]
    arrays.symbols["parent"] = tuple(symbols)
    if occurrence:
        arrays.columns["component_parent_ptr"] = np.array([0, 0, len(values), len(values)], dtype=np.int64)
        arrays.columns["component_parent"] = np.array(values, dtype=np.int32)
    else:
        arrays.columns["component_definition_parent_ptr"] = np.array([0, 0, len(values), len(values)], dtype=np.int64)
        arrays.columns["component_definition_parent"] = np.array(values, dtype=np.int32)
    return Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())


class TestModresExport:
    def test_definition_parent_fallback_written(self, library, peptide):
        structure = assign_author_identifiers(peptide("ALA", "MSE", "GLY"))
        data, _ = encode_pdb(structure, identity="source", chains=None, library=library)
        assert modified_lines(data) == [["MSE", "A", "2", "MET"]]
        again, _ = read_structure(parse_source(data, format="pdb"), library=library)
        assert again.system.text("component", again.system.component_symbol).tolist() == ["ALA", "MSE", "GLY"]
        assert again.system.text("parent", again.system.component_parent).tolist() == ["MET"]
        assert again.system.text("parent", again.system.component_definition_parent).tolist() == ["MET"]

    def test_definition_parent_fallback_multiple_and_wide(self, library, peptide):
        structure = assign_author_identifiers(peptide("ALA", "MSE", "GLY"))
        symbols = [*structure.system.symbols()["parent"], "ALA", "LONGPAR"]
        parents = ("ALA", "LONGPAR")
        edited = replaced(
            structure,
            parents=parents,
            values=[
                symbols.index("MET"),
                symbols.index("ALA"),
                symbols.index("LONGPAR"),
            ],
            occurrence=False,
        )
        data, records = encode_pdb(edited, identity="source", chains=None, library=library)
        assert modified_lines(data) == [["MSE", "A", "2", "MET"], ["MSE", "A", "2", "ALA"]]
        assert any(record.detail["family"] == "width" and record.detail["item"] == "stdRes" for record in records)

    def test_occurrence_parent_takes_precedence(self, library, peptide):
        structure = assign_author_identifiers(peptide("ALA", "MSE", "GLY"))
        symbols = [*structure.system.symbols()["parent"], "GLY"]
        edited = replaced(
            structure,
            parents=("GLY",),
            values=[symbols.index("GLY")],
            occurrence=True,
        )
        data, _ = encode_pdb(edited, identity="source", chains=None, library=library)
        assert modified_lines(data) == [["MSE", "A", "2", "GLY"]]
        again, _ = read_structure(parse_source(data, format="pdb"), library=library)
        assert again.system.text("parent", again.system.component_parent).tolist() == ["GLY"]
