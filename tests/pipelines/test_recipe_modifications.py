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

r"""Inline OFold recipe components, site-level modifications and bonds to modified residues."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from ofold.chemistry.definitions import ChemicalComponent, define_component
from ofold.data.molecular import AtomSite, BondOrigin, DefinitionScope, MonomerType
from ofold.errors import InsufficientInformationError, InvalidRequestError
from ofold.pipelines.input import resolve_structure_input
from ofold.runners.dataset import resolve_records
from tests.chemistry.builders import glycine_columns, make_items


def _custom_component() -> ChemicalComponent:
    r"""A caller-supplied nonstandard peptide residue ``MYG`` whose definition parent is ``MET``."""
    columns = glycine_columns()
    columns["component"] = {
        **columns["component"],
        "id": "MYG",
        "one_letter_code": "M",
        "mon_nstd_parent_comp_id": "MET",
    }
    return define_component(make_items(**columns), scope=DefinitionScope.ARCHIVE)


def _definition_parents(system, component: int) -> list[str]:
    r"""The definition parents of one component occurrence, from the built system."""
    pointer = system.component_definition_parent_ptr
    codes = system.component_definition_parent[pointer[component] : pointer[component + 1]]
    return system.text("parent", codes).tolist()


class TestNonStandardPolymerLists:
    @pytest.mark.parametrize(
        ("kind", "value", "components", "polymer_type", "monomer"),
        [
            (
                "protein",
                ["ALA", "MSE", "GLY"],
                ["ALA", "MSE", "GLY"],
                "polypeptide(L)",
                MonomerType.PROTEIN,
            ),
            ("rna", ["A", "U", "G"], ["A", "U", "G"], "polyribonucleotide", MonomerType.RNA),
            (
                "dna",
                ["DA", "DC", "DG", "DT"],
                ["DA", "DC", "DG", "DT"],
                "polydeoxyribonucleotide",
                MonomerType.DNA,
            ),
        ],
    )
    def test_component_lists(self, library, kind, value, components, polymer_type, monomer):
        target = {"entities": [{"id": "A", kind: value}]}

        structure, definitions = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("instance", system.instance_symbol).tolist() == ["A"]
        assert system.text("component", system.component_symbol).tolist() == components
        assert system.text("polymer_type", system.entity_polymer_type).tolist() == [polymer_type]
        assert system.component_monomer_type.tolist() == [monomer] * len(components)
        assert set(definitions.by_id) == set(components)

    def test_duplicate_component_ids(self, library):
        target = {"entities": [{"id": "A", "protein": ["ALA", "ALA", "GLY"]}]}

        structure, _ = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("component", system.component_symbol).tolist() == ["ALA", "ALA", "GLY"]

    def test_custom_caller_component(self, library):
        target = {"entities": [{"id": "A", "protein": "GG", "modifications": [{"position": 0, "ccd": "MYG"}]}]}

        structure, definitions = resolve_structure_input(
            target, library=library, components={"MYG": _custom_component()}
        )

        system = structure.system
        assert system.text("component", system.component_symbol).tolist() == ["MYG", "GLY"]
        assert _definition_parents(system, 0) == ["MET"]
        assert system.component_definition_scope[0] == DefinitionScope.CALLER
        assert system.component_monomer_type[0] == MonomerType.PROTEIN
        assert definitions.by_id["MYG"].scope == DefinitionScope.CALLER


class TestModifications:
    def test_polymer_modification_parent_and_class(self, library):
        target = {"entities": [{"id": "A", "protein": "GG", "modifications": [{"position": 1, "ccd": "MSE"}]}]}

        structure, definitions = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("component", system.component_symbol).tolist() == ["GLY", "MSE"]
        assert _definition_parents(system, 0) == []
        assert _definition_parents(system, 1) == ["MET"]
        assert system.component_monomer_type.tolist() == [MonomerType.PROTEIN, MonomerType.PROTEIN]
        assert system.text("polymer_type", system.entity_polymer_type).tolist() == ["polypeptide(L)"]
        assert definitions.by_id["MSE"].parents == ("MET",)
        assert definitions.by_id["MSE"].scope == DefinitionScope.ARCHIVE
        assert system.component_definition_scope[1] == DefinitionScope.ARCHIVE

    @pytest.mark.parametrize(
        ("position", "components"),
        [(0, ["MSE", "GLY"]), (1, ["GLY", "MSE"])],
    )
    def test_zero_based_positions(self, library, position, components):
        target = {"entities": [{"id": "A", "protein": "GG", "modifications": [{"position": position, "ccd": "MSE"}]}]}

        structure, _ = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("component", system.component_symbol).tolist() == components

    @pytest.mark.parametrize(
        ("kind", "sequence", "position", "replacement", "expected", "polymer_type", "monomer"),
        [
            ("rna", "AG", 1, "U", ["A", "U"], "polyribonucleotide", MonomerType.RNA),
            ("dna", "AT", 0, "DG", ["DG", "DT"], "polydeoxyribonucleotide", MonomerType.DNA),
        ],
    )
    def test_nucleic_modification(
        self, library, kind, sequence, position, replacement, expected, polymer_type, monomer
    ):
        target = {
            "entities": [{"id": "N", kind: sequence, "modifications": [{"position": position, "ccd": replacement}]}]
        }

        structure, _ = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("component", system.component_symbol).tolist() == expected
        assert system.text("polymer_type", system.entity_polymer_type).tolist() == [polymer_type]
        assert system.component_monomer_type[position] == monomer

    def test_modification_with_component_list(self, library):
        target = {
            "entities": [
                {
                    "id": "A",
                    "protein": ["GLY", "ALA"],
                    "modifications": [{"position": 1, "ccd": "MSE"}],
                }
            ]
        }

        structure, _ = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("component", system.component_symbol).tolist() == ["GLY", "MSE"]

    def test_empty_modifications_is_noop(self, library):
        target = {"entities": [{"id": "A", "protein": "GG", "modifications": []}]}

        structure, _ = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("component", system.component_symbol).tolist() == ["GLY", "GLY"]

    @pytest.mark.parametrize(
        "modifications",
        [
            [{"position": 2, "ccd": "MSE"}],
            [{"position": -1, "ccd": "MSE"}],
            [{"position": True, "ccd": "MSE"}],
            [{"position": 1, "ccd": "MSE"}, {"position": 1, "ccd": "MSE"}],
            [{"position": 1, "ccd": ""}],
            [{"position": 1, "ccd": 1}],
            [{"position": "1", "ccd": "MSE"}],
            [{"position": 1}],
            [{"ccd": "MSE"}],
            [{"position": 1, "ccd": "MSE", "extra": True}],
            {"position": 1, "ccd": "MSE"},
        ],
    )
    def test_invalid_modifications(self, invalid, library, modifications):
        target = {"entities": [{"id": "A", "protein": "GG", "modifications": modifications}]}

        invalid(resolve_structure_input, target, library=library)

    @pytest.mark.parametrize(
        "row",
        [
            {"id": "A", "protein": "GG", "unknown": True},
            {"id": "A", "protein": "GG", "rna": "AG"},
            {"id": "A", "protein": "GG", "modifications": "not-a-list"},
            {"id": "A", "protein": []},
            {"id": "A", "protein": ["ALA", ""]},
            {"id": "A", "protein": [1]},
            {"id": "A", "protein": None},
        ],
    )
    def test_invalid_rows(self, invalid, library, row):
        invalid(resolve_structure_input, {"entities": [row]}, library=library)

    @pytest.mark.parametrize(("kind", "value"), [("ccd", "ZN"), ("smiles", "CCO")])
    def test_ligand_modifications_rejected(self, library, kind, value):
        target = {"entities": [{"id": "L", kind: value, "modifications": [{"position": 0, "ccd": "MSE"}]}]}

        with pytest.raises(InvalidRequestError) as caught:
            resolve_structure_input(target, library=library)

        assert caught.value.code == "value_invalid"
        assert "modifications" in str(caught.value)

    def test_top_level_unknown_key_rejected(self, invalid, library):
        target = {"entities": [{"id": "A", "protein": "GG"}], "extra": True}

        invalid(resolve_structure_input, target, library=library)

    @pytest.mark.parametrize(
        "target",
        [
            {"entities": [{"id": "A", "protein": ["ALA", "NOPE", "GLY"]}]},
            {"entities": [{"id": "A", "protein": "GG", "modifications": [{"position": 1, "ccd": "NOPE"}]}]},
            {"entities": [{"id": "A", "rna": ["A", "NOPE"]}]},
        ],
    )
    def test_missing_component_definition(self, library, target):
        with pytest.raises(InsufficientInformationError) as caught:
            resolve_structure_input(target, library=library)
        assert caught.value.code == "component_not_in_library"


class TestModifiedResidueBonds:
    def test_bond_to_modified_component(self, library):
        target = {
            "entities": [{"id": "A", "protein": "CG", "modifications": [{"position": 1, "ccd": "MSE"}]}],
            "bonds": [
                {
                    "first": ["A", 0, "SG"],
                    "second": ["A", 1, "SE"],
                    "order": 1,
                    "leaving": [["HG"], []],
                }
            ],
        }

        structure, _ = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("component", system.component_symbol).tolist() == ["CYS", "MSE"]
        edges = system.bond_origin == BondOrigin.RECIPE
        assert system.bond_order[edges].tolist() == [1]
        assert set(system.edge_index[:, edges].ravel()) == set(
            system.atom_index([AtomSite("A", 0, "SG"), AtomSite("A", 1, "SE")])
        )
        assert system.atom_index([AtomSite("A", 0, "HG")]).tolist() == [-1]

    @pytest.mark.parametrize("atom", ["NOPE", "SG"])
    def test_bond_to_unknown_or_wrong_atom(self, invalid, library, atom):
        target = {
            "entities": [{"id": "A", "protein": "CG", "modifications": [{"position": 1, "ccd": "MSE"}]}],
            "bonds": [{"first": ["A", 0, "SG"], "second": ["A", 1, atom], "order": 1}],
        }

        invalid(resolve_structure_input, target, library=library)


class TestDatasetRecipeModifications:
    def test_manifest_recipe_preserves_modifications(self, tmp_path, ccd_artifact, monkeypatch):
        monkeypatch.setenv("OFOLD_CCD_ARTIFACT", str(ccd_artifact))
        recipe: Mapping[str, object] = {
            "entities": [{"id": "A", "protein": "GG", "modifications": [{"position": 1, "ccd": "MSE"}]}]
        }
        path = tmp_path / "modified.json"
        path.write_text(json.dumps({"name": "modified", **recipe}), encoding="utf-8")

        records = resolve_records(path)
        assert records[0].recipe == recipe
        case = records[0].load_input()

        assert case.error is None
        assert case.structure is not None
        system = case.structure.system
        assert system.text("component", system.component_symbol).tolist() == ["GLY", "MSE"]
        assert _definition_parents(system, 1) == ["MET"]
        assert case.definitions is not None
        assert case.definitions.by_id["MSE"].parents == ("MET",)
