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

from __future__ import annotations

import pytest

from ofold.chemistry.construction import (
    Molecule,
    PolymerSequence,
    Recipe,
    RecipeBond,
    build_system,
    instantiate_component,
    polymer_sequence,
)
from ofold.chemistry.definitions import ChemicalComponent, define_component
from ofold.chemistry.smiles import read_smiles
from ofold.data.molecular import AtomSite, BondKind, BondOrigin, DefinitionScope, EndpointState, MonomerType
from ofold.errors import ContradictionError, InvalidRequestError

from .builders import make_items


def _ccs_component() -> ChemicalComponent:
    r"""Synthetic ``CCS`` L-peptide residue with a carboxymethyl sidechain (``CE=OZ1``, ``CE-OZ2-HZ2``)."""
    atom_ids = (
        "N",
        "CA",
        "C",
        "O",
        "OXT",
        "CB",
        "SG",
        "CD",
        "CE",
        "OZ1",
        "OZ2",
        "H",
        "H2",
        "HA",
        "HXT",
        "HB2",
        "HB3",
        "HD2",
        "HD3",
        "HZ2",
    )
    elements = (
        "N",
        "C",
        "C",
        "O",
        "O",
        "C",
        "S",
        "C",
        "C",
        "O",
        "O",
        "H",
        "H",
        "H",
        "H",
        "H",
        "H",
        "H",
        "H",
        "H",
    )
    leaving = tuple("Y" if name in {"H2", "OXT", "HXT"} else "N" for name in atom_ids)
    coords = tuple((float(i) * 0.8, float((i % 3) - 1) * 0.7, float((i % 5) - 2) * 0.4) for i in range(len(atom_ids)))
    bonds = (
        ("N", "CA", "SING"),
        ("CA", "C", "SING"),
        ("C", "O", "DOUB"),
        ("C", "OXT", "SING"),
        ("CA", "CB", "SING"),
        ("CB", "SG", "SING"),
        ("SG", "CD", "SING"),
        ("CD", "CE", "SING"),
        ("CE", "OZ1", "DOUB"),
        ("CE", "OZ2", "SING"),
        ("N", "H", "SING"),
        ("N", "H2", "SING"),
        ("CA", "HA", "SING"),
        ("OXT", "HXT", "SING"),
        ("CB", "HB2", "SING"),
        ("CB", "HB3", "SING"),
        ("CD", "HD2", "SING"),
        ("CD", "HD3", "SING"),
        ("OZ2", "HZ2", "SING"),
    )
    return define_component(
        make_items(
            {"id": "CCS", "type": "L-PEPTIDE LINKING"},
            atoms={
                "atom_id": atom_ids,
                "type_symbol": elements,
                "charge": (0,) * len(atom_ids),
                "pdbx_aromatic_flag": ("N",) * len(atom_ids),
                "pdbx_leaving_atom_flag": leaving,
                "pdbx_stereo_config": ("N",) * len(atom_ids),
                "pdbx_model_Cartn_x_ideal": tuple(c[0] for c in coords),
                "pdbx_model_Cartn_y_ideal": tuple(c[1] for c in coords),
                "pdbx_model_Cartn_z_ideal": tuple(c[2] for c in coords),
            },
            bonds={
                "atom_id_1": tuple(b[0] for b in bonds),
                "atom_id_2": tuple(b[1] for b in bonds),
                "value_order": tuple(b[2] for b in bonds),
                "pdbx_aromatic_flag": ("N",) * len(bonds),
                "pdbx_stereo_config": ("N",) * len(bonds),
            },
        ),
        scope=DefinitionScope.ARCHIVE,
    )


def names(system, component: int) -> set[str]:
    start, stop = system.component_atom_ptr[component : component + 2]
    return set(system.text("atom", system.atom_symbol[start:stop]).tolist())


@pytest.fixture
def dipeptide(archive, library):
    r"""``G-A`` built from the CCD subset definitions."""
    recipe = Recipe({"1": polymer_sequence("GA", MonomerType.PROTEIN)}, {"A": "1"})
    system, _, _ = build_system(recipe, library([archive("GLY"), archive("ALA")]))
    return system


class TestPolymerSequence:
    @pytest.mark.parametrize(
        ("text", "monomer", "components", "polymer_type"),
        [
            ("GUOX", MonomerType.PROTEIN, ("GLY", "SEC", "PYL", "UNK"), "polypeptide(L)"),
            ("ACTN", MonomerType.RNA, ("A", "C", "U", "N"), "polyribonucleotide"),
            ("ACUI", MonomerType.DNA, ("DA", "DC", "DT", "DI"), "polydeoxyribonucleotide"),
        ],
        ids=["protein", "rna", "dna"],
    )
    def test_symbols_to_components(self, text, monomer, components, polymer_type):
        sequence = polymer_sequence(text, monomer)
        assert (sequence.components, sequence.polymer_type) == (components, polymer_type)

    @pytest.mark.parametrize("text", ["AB", "A-", "Ag"])
    def test_ambiguous_symbol_refused(self, text):
        with pytest.raises(InvalidRequestError) as caught:
            polymer_sequence(text, MonomerType.PROTEIN)
        assert caught.value.code == "request_invalid_sequence"
        assert caught.value.detail["position"] == 1


class TestBuildSystem:
    def test_junction_removes_leaving_atoms(self, dipeptide):
        assert not {"OXT", "HXT"} & names(dipeptide, 0)
        assert "H2" not in names(dipeptide, 1)
        junction = dipeptide.bond_origin == BondOrigin.JUNCTION
        assert junction.sum() == 1
        assert dipeptide.component_topology_complete.all()

    def test_smiles_ligand_component(self, ligand):
        system = ligand("OCC")
        assert len(system.atom_symbol) == 9
        assert system.text("component", system.component_symbol).tolist() == ["LIG"]

    def test_recipe_bond_unknown_atom(self, library):
        component = read_smiles("CC", component_id="LIG").component
        recipe = Recipe(
            {"L": Molecule(("LIG", "LIG"))},
            {"L": "L"},
            (RecipeBond(AtomSite("L", 0, "C1"), AtomSite("L", 1, "X9"), 1, BondKind.COVALENT),),
        )
        with pytest.raises(InvalidRequestError) as caught:
            build_system(recipe, library([]), {"LIG": component})
        assert caught.value.code == "value_invalid"

    def test_conflicting_caller_refused(self, archive, library):  # F2: no component is left without its atoms
        component = read_smiles("N[C@@H](C)C(=O)O", component_id="ALA").component
        with pytest.raises(ContradictionError) as caught:
            build_system(Recipe({"L": Molecule(("ALA",))}, {"L": "L"}), library([archive("ALA")]), {"ALA": component})
        assert caught.value.code == "read_conflicts"


class TestInstantiateComponent:
    @pytest.mark.parametrize(
        ("linked", "absent"),
        [((False, False), set()), ((True, False), {"H2"}), ((True, True), {"H2", "OXT", "HXT"})],
        ids=["free", "previous", "both"],
    )
    def test_linked_ports_lose_leaving(self, archive, linked, absent):
        rows = instantiate_component(archive("ALA"), linked=linked)
        assert set(archive("ALA").atom_names) - set(rows.names) == absent
        assert rows.claims == (True, True)

    def test_unverified_port_refused(self):
        component = read_smiles("CC", component_id="LIG").component
        with pytest.raises(InvalidRequestError) as caught:
            instantiate_component(component, linked=(True, False))
        assert caught.value.code == "value_invalid"


class TestRecipe:
    @pytest.mark.parametrize("broken_side", ["previous", "next"])
    def test_unverified_junction(self, items, glycine, define, library, broken_side):
        columns = glycine()
        atoms = columns["atoms"]
        names = atoms["atom_id"]
        leaving = atoms["pdbx_leaving_atom_flag"]
        leaving[names.index("H2" if broken_side == "previous" else "OXT")] = "N"
        component = define(items(**columns))
        definitions = library([component])
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("GLY", "GLY"))}, {"A": "P"})
        with pytest.raises(InvalidRequestError) as caught:
            build_system(recipe, definitions)
        assert caught.value.code == "value_invalid"
        assert "UNVERIFIED" in str(caught.value)
        assert caught.value.detail["condition"] == "LEAVING_GROUP"

        separate = Recipe({"P": PolymerSequence("polypeptide(L)", ("GLY", "GLY"), (False,))}, {"A": "P"})
        system, _, _ = build_system(separate, definitions)
        assert not (system.bond_origin == BondOrigin.JUNCTION).any()

    def test_wrong_way_cap(self, archive, library):
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("GLY", "ACE"))}, {"A": "P"})
        with pytest.raises(InvalidRequestError) as caught:
            build_system(recipe, library([archive("GLY"), archive("ACE")]))
        assert caught.value.code == "value_invalid"

    @pytest.mark.parametrize(
        ("polymer", "components"),
        [
            ("polypeptide(L)", ("GLY", "DA")),
            ("polypeptide(L)", ("DA", "DA")),
            ("polyribonucleotide", ("GLY", "GLY")),
        ],
    )
    def test_cross_family_junction(self, archive, library, polymer, components):
        definitions = library([archive(name) for name in set(components)])
        recipe = Recipe({"P": PolymerSequence(polymer, components)}, {"A": "P"})
        with pytest.raises(InvalidRequestError) as caught:
            build_system(recipe, definitions)
        assert caught.value.code == "value_invalid"
        assert caught.value.detail["reason"] == "junction_family"

        separated = Recipe({"P": PolymerSequence(polymer, components, (False,))}, {"A": "P"})
        system, _, _ = build_system(separated, definitions)
        assert not (system.bond_origin == BondOrigin.JUNCTION).any()

    def test_nucleic_family_junction(self, archive, library):
        recipe = Recipe({"P": PolymerSequence("polyribonucleotide", ("A", "DA"))}, {"A": "P"})
        system, _, _ = build_system(recipe, library([archive("A"), archive("DA")]))
        assert (system.bond_origin == BondOrigin.JUNCTION).sum() == 1

    @pytest.mark.parametrize(
        ("leaving", "retention_basis", "drops_leaving"),
        [
            pytest.param((("H2",), ("OZ2", "HZ2")), None, True, id="explicit-leaving"),
            pytest.param(((), ()), (True, True), True, id="retention-basis-true"),
            pytest.param(((), ()), None, False, id="raw-backcompat"),
        ],
    )
    def test_recipe_bond_retention_basis_ccs(self, archive, library, leaving, retention_basis, drops_leaving):
        ccs = _ccs_component()
        bond = RecipeBond(
            AtomSite("A", 0, "N"),
            AtomSite("A", 1, "CE"),
            1,
            BondKind.COVALENT,
            leaving=leaving,
            retention_basis=retention_basis,
        )
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "CCS"))}, {"A": "P"}, (bond,))
        system, _, _ = build_system(recipe, library([archive("ALA"), ccs]))
        assert (system.bond_origin == BondOrigin.RECIPE).sum() == 1
        assert "H2" not in names(system, 0)
        assert (not {"OZ2", "HZ2"} & names(system, 1)) is drops_leaving
        ce_idx = int(system.atom_index([AtomSite("A", 1, "CE")])[0])
        if drops_leaving:
            assert int(system.atom_endpoint_state[ce_idx]) != int(EndpointState.UNKNOWN)
        else:
            assert int(system.atom_endpoint_state[ce_idx]) == int(EndpointState.UNKNOWN)
