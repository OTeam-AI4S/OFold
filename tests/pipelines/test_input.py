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

import numpy as np
import pytest

from ofold.chemistry.construction import Molecule, Recipe, polymer_sequence
from ofold.chemistry.definitions import ChemicalComponent, ComponentLibrary, artifact_columns, define_component
from ofold.chemistry.smiles import read_smiles
from ofold.data.molecular import AtomSite, BondOrigin, DefinitionScope, MonomerType
from ofold.errors import ContradictionError, InsufficientInformationError, InvalidRequestError
from ofold.msa import MSA, MsaCollection, save_msa_collection
from ofold.pipelines.input import entity_pools, resolve_msa_input, resolve_polymer_input, resolve_structure_input
from tests.chemistry.builders import make_items


def _dux_component() -> ChemicalComponent:
    r"""Synthetic DNA nucleotide ``DUX`` whose 3' ``O3'``/``HO3'`` port fails leaving-group verification."""
    atom_ids = ("P", "OP1", "OP2", "OP3", "HOP3", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "HO3'", "C2'", "C1'")
    elements = ("P", "O", "O", "O", "H", "O", "C", "C", "O", "C", "O", "H", "C", "C")
    leaving = tuple("Y" if name in {"OP3", "HOP3"} else "N" for name in atom_ids)
    coords = tuple((float(i) * 0.8, float((i % 3) - 1) * 0.6, float((i % 4) - 1) * 0.5) for i in range(len(atom_ids)))
    bonds = (
        ("P", "OP1", "DOUB"),
        ("P", "OP2", "SING"),
        ("P", "OP3", "SING"),
        ("OP3", "HOP3", "SING"),
        ("P", "O5'", "SING"),
        ("O5'", "C5'", "SING"),
        ("C5'", "C4'", "SING"),
        ("C4'", "O4'", "SING"),
        ("C4'", "C3'", "SING"),
        ("C3'", "O3'", "SING"),
        ("O3'", "HO3'", "SING"),
        ("C3'", "C2'", "SING"),
        ("C2'", "C1'", "SING"),
        ("C1'", "O4'", "SING"),
    )
    return define_component(
        make_items(
            {"id": "DUX", "type": "DNA LINKING"},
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


@pytest.fixture
def system(polymers):
    r"""Proteins A and B (entity P, AG) and a ligand L."""
    return polymers(("A", "P", ("ALA", "GLY")), ("B", "P", ("ALA", "GLY")), ("L", "Z", ("ZN",)))


@pytest.fixture
def a3m(tmp_path):
    path = tmp_path / "input.a3m"
    path.write_text(">query\nAG\n>first\nAA\n>second\nGG\n")
    return path


class TestPolymerInput:
    @pytest.mark.parametrize("copies", [1, 100], ids=["short", "long"])
    def test_inline_protein(self, library, copies):
        structure = resolve_polymer_input("GAK" * copies, library=library)

        system = structure.system
        assert system.text("instance", system.instance_symbol).tolist() == ["chain_1"]
        assert system.text("component", system.component_symbol).tolist() == ["GLY", "ALA", "LYS"] * copies

    def test_missing_fasta(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError):
            resolve_polymer_input("missing.fasta")

    @pytest.mark.parametrize("symbol", ["-", "*"], ids=["gap", "stop"])
    def test_invalid_inline_sequence(self, invalid, symbol):
        invalid(resolve_polymer_input, "GAK" * 100 + symbol, code="request_invalid_sequence")

    def test_fasta_entities(self, tmp_path, library):
        path = tmp_path / "input.faa"
        path.write_text(">first\nGA\n>second\nKA\n>third\nGA\n")

        system = resolve_polymer_input(path, library=library).system

        assert system.text("instance", system.instance_symbol).tolist() == ["first", "second", "third"]
        assert system.instance_entity.tolist() == [0, 1, 0]

    @pytest.mark.parametrize("text", [">A\nGA\n>A\nKA\n", ">chain_2\nGA\n>\nKA\n"])
    def test_duplicate_name(self, tmp_path, library, text):
        path = tmp_path / "input.faa"
        path.write_text(text)

        with pytest.raises(ContradictionError) as caught:
            resolve_polymer_input(path, library=library)
        assert caught.value.code == "sequence_name_duplicate"

    def test_nucleotide_fasta(self, tmp_path, invalid):
        path = tmp_path / "input.fna"
        path.write_text(">chain\nACG\n")

        invalid(resolve_polymer_input, path, code="format_unknown")

    def test_structure(self, peptide):
        structure = peptide("ALA")

        assert resolve_polymer_input(structure) is structure


class TestStructureInput:
    def test_typed_polymers(self, library):
        polymers = [polymer_sequence("A", monomer) for monomer in (MonomerType.RNA, MonomerType.DNA)]

        structure, definitions = resolve_structure_input(polymers, library=library)

        assert set(definitions.by_id) == {"A", "DA"}
        assert structure.system.component_monomer_type.tolist() == [MonomerType.RNA, MonomerType.DNA]

    def test_recipe_components(self, library):
        ligand = read_smiles("C[C@H](O)F", component_id="MYLIG").component
        recipe = Recipe({"drug": Molecule(("MYLIG",))}, {"L": "drug"})

        structure, definitions = resolve_structure_input(recipe, library=library, components={"MYLIG": ligand})

        assert definitions.by_id["MYLIG"].digest == ligand.digest
        assert len(structure.system.atom_symbol) == len(ligand.atom_names)

    def test_complex(self, library):
        target = {
            "entities": [
                {"id": ["A", "B"], "protein": "ga"},
                {"id": "R", "rna": "A"},
                {"id": "D", "dna": "A"},
                {"id": "L", "smiles": "C[C@H](O)F"},
                {"id": "Z", "ccd": "ZN"},
            ]
        }

        structure, definitions = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("instance", system.instance_symbol).tolist() == ["A", "B", "R", "D", "L", "Z"]
        assert system.instance_entity.tolist() == [0, 0, 1, 2, 3, 4]
        names = system.text("component", system.component_symbol).tolist()
        assert names[:6] == ["GLY", "ALA", "GLY", "ALA", "A", "DA"]
        assert names[7:] == ["ZN"]
        assert len(definitions.by_id[names[6]].stereo_centre) == 1

    def test_smiles_collisions(self, library):
        archived = read_smiles("O", component_id="S0001").component
        caller = read_smiles("N", component_id="S0002").component
        ligand = read_smiles("CO", component_id="S0003").component
        ccd = ComponentLibrary(artifact_columns([archived, ligand]), library.provenance)
        target = {
            "entities": [
                {"id": "L", "smiles": "CCO"},
                {"id": "M", "smiles": "CC"},
                {"id": "A", "ccd": "S0003"},
            ]
        }

        structure, definitions = resolve_structure_input(target, library=ccd, components={"S0002": caller})

        assert {"S0001", "S0002"}.isdisjoint(definitions.by_id)
        assert definitions.by_id["S0003"].digest == ligand.digest
        assert len(set(structure.system.component_symbol)) == 3

    @pytest.mark.parametrize(
        "target",
        [
            Recipe({"M": Molecule(("S0001",))}, {"Z": "M"}),
            {"entities": [{"id": "L", "smiles": "CCO"}, {"id": "Z", "ccd": "S0001"}]},
        ],
    )
    def test_unknown_component(self, library, target):
        with pytest.raises(InsufficientInformationError) as caught:
            resolve_structure_input(target, library=library)
        assert caught.value.code == "component_not_in_library"

    def test_disulfide(self, library):
        bond = {"first": ["A", 0, "SG"], "second": ["B", 0, "SG"], "order": 1, "leaving": [["HG"], ["HG"]]}
        target = {"entities": [{"id": ["A", "B"], "protein": "C"}], "bonds": [bond]}

        structure, _ = resolve_structure_input(target, library=library)

        system = structure.system
        edges = system.bond_origin == BondOrigin.RECIPE
        assert system.bond_order[edges].tolist() == [1]
        assert set(system.edge_index[:, edges].ravel()) == set(system.atom_index([AtomSite(c, 0, "SG") for c in "AB"]))
        assert system.atom_index([AtomSite(c, 0, "HG") for c in "AB"]).tolist() == [-1, -1]

    def test_duplicate_instance(self, invalid, library):
        entities = [{"id": "A", "protein": "GA"}, {"id": "A", "rna": "A"}]
        invalid(resolve_structure_input, {"entities": entities}, library=library)

    @pytest.mark.parametrize(
        ("recipe", "period"),
        [
            pytest.param(
                {"entities": [{"id": "A", "protein": "AG"}], "token_bonds": [{"first": ["A", 0], "second": ["A", 1]}]},
                [2],
                id="mode1-L2",
            ),
            pytest.param(
                {
                    "entities": [{"id": "A", "protein": "AGSK"}],
                    "token_bonds": [{"first": ["A", 0], "second": ["A", 3]}],
                },
                [4],
                id="mode1-L4",
            ),
            pytest.param(
                {
                    "entities": [
                        {"id": "A", "protein": "AG", "modifications": [{"position": 1, "ccd": "MSE"}]},
                    ],
                    "token_bonds": [{"first": ["A", 0], "second": ["A", 1, "C"]}],
                },
                [2],
                id="mode3-modifications",
            ),
            pytest.param(
                {
                    "entities": [
                        {"id": "A", "protein": ["MSE", "CCS"]},
                    ],
                    "token_bonds": [{"first": ["A", 0, "N"], "second": ["A", 1, "CE"]}],
                },
                [0],
                id="mode2-mse-ccs-ce",
            ),
        ],
    )
    def test_inline_token_bonds(self, library, recipe, period):
        ccs = _ccs_component()
        structure, _ = resolve_structure_input(recipe, library=library, components={"CCS": ccs})
        assert (structure.system.bond_origin == BondOrigin.RECIPE).sum() == 1
        assert structure.system.instance_cyclic_period.tolist() == period

    def test_token_bonds_kwarg_on_recipe_sequence_and_structure(self, library):
        seq = polymer_sequence("AGSK", MonomerType.PROTEIN)
        s_seq, _ = resolve_structure_input(
            seq,
            library=library,
            token_bonds=[{"first": ["chain_1", 0], "second": ["chain_1", 3]}],
        )
        assert s_seq.system.instance_cyclic_period.tolist() == [4]

        recipe = Recipe({"P": seq}, {"A": "P"})
        s_recipe, _ = resolve_structure_input(
            recipe,
            library=library,
            token_bonds=[{"first": ["A", 0], "second": ["A", 3]}],
        )
        assert s_recipe.system.instance_cyclic_period.tolist() == [4]

        s_linear, _ = resolve_structure_input(recipe, library=library)
        s_patched, _ = resolve_structure_input(
            s_linear,
            library=library,
            token_bonds=[{"first": ["A", 0], "second": ["A", 3]}],
        )
        assert s_patched.system.instance_cyclic_period.tolist() == [4]

    def test_inline_bonds_ccs_ce_with_leaving(self, library):
        ccs = _ccs_component()
        target = {
            "entities": [{"id": "A", "protein": ["ALA", "CCS"]}],
            "bonds": [
                {
                    "first": ["A", 0, "N"],
                    "second": ["A", 1, "CE"],
                    "order": 1,
                    "leaving": [["H2"], ["OZ2", "HZ2"]],
                }
            ],
        }
        structure, _ = resolve_structure_input(target, library=library, components={"CCS": ccs})
        system = structure.system
        assert (system.bond_origin == BondOrigin.RECIPE).sum() == 1
        assert system.atom_index(
            [AtomSite("A", 0, "H2"), AtomSite("A", 1, "OZ2"), AtomSite("A", 1, "HZ2")]
        ).tolist() == [
            -1,
            -1,
            -1,
        ]

    @pytest.mark.parametrize(
        "bad_token_bonds",
        [
            pytest.param("bad", id="non-list"),
            pytest.param([{"first": ["A", 0], "second": ["A", 1, "BAD"]}], id="bad-atom"),
            pytest.param([{"first": ["A", 0, "C"], "second": ["A", 1, "N"]}], id="junction-dup"),
        ],
    )
    def test_invalid_inline_token_bonds(self, library, invalid, bad_token_bonds):
        target = {"entities": [{"id": "A", "protein": "AG"}], "token_bonds": bad_token_bonds}
        invalid(resolve_structure_input, target, library=library)

    def test_inline_unverified_dna_junction_unlinked_by_explicit_bond(self, library):
        dux = _dux_component()
        target = {
            "entities": [{"id": "B", "dna": ["DUX", "DA"]}],
            "bonds": [
                {
                    "first": ["B", 0, "O3'"],
                    "second": ["B", 1, "P"],
                    "order": 1,
                    "leaving": [["HO3'"], ["OP3", "HOP3"]],
                }
            ],
        }
        structure, _ = resolve_structure_input(target, library=library, components={"DUX": dux})
        system = structure.system
        assert (system.bond_origin == BondOrigin.RECIPE).sum() == 1
        assert (system.bond_origin == BondOrigin.JUNCTION).sum() == 0
        assert bool(system.component_topology_complete.all())
        assert system.atom_index([AtomSite("B", 0, "HO3'"), AtomSite("B", 1, "OP3")]).tolist() == [-1, -1]

    @pytest.mark.parametrize(
        "bonds",
        [
            pytest.param([], id="missing-bond"),
            pytest.param(
                [{"first": ["B", 0, "O4'"], "second": ["B", 1, "OP1"], "order": 1}],
                id="non-backbone-bond",
            ),
            pytest.param(
                [{"first": ["B", 0, "P"], "second": ["B", 1, "O3'"], "order": 1}],
                id="reversed-bond",
            ),
        ],
    )
    def test_inline_unverified_dna_junction_still_fails_without_forward_bond(self, library, bonds):
        dux = _dux_component()
        target = {"entities": [{"id": "B", "dna": ["DUX", "DA"]}], "bonds": bonds}
        with pytest.raises(InvalidRequestError) as caught:
            resolve_structure_input(target, library=library, components={"DUX": dux})
        assert caught.value.code == "value_invalid"

    def test_cross_family_pair_still_rejected_with_explicit_bond(self, library):
        target = {
            "entities": [{"id": "A", "protein": ["GLY", "DA"]}],
            "bonds": [{"first": ["A", 0, "C"], "second": ["A", 1, "P"], "order": 1}],
        }
        with pytest.raises(InvalidRequestError) as caught:
            resolve_structure_input(target, library=library)
        assert caught.value.code == "value_invalid"

    def test_l2_peptide_closure_bond_keeps_linear_junction(self, library):
        target = {
            "entities": [{"id": "A", "protein": "AG"}],
            "bonds": [
                {
                    "first": ["A", 0, "N"],
                    "second": ["A", 1, "C"],
                    "order": 1,
                    "leaving": [["H2"], ["OXT", "HXT"]],
                }
            ],
        }
        structure, _ = resolve_structure_input(target, library=library)
        system = structure.system
        assert (system.bond_origin == BondOrigin.JUNCTION).sum() == 1
        assert (system.bond_origin == BondOrigin.RECIPE).sum() == 1


class TestMsaInput:
    def test_every_instance(self, a3m, system):
        pools = resolve_msa_input(a3m, system, monomer_types={MonomerType.PROTEIN})

        assert sorted(pools) == ["A", "B"]
        assert {pool.entity_id for pool in pools.values()} == {"P"}
        assert {pool.unpaired_sequences for pool in pools.values()} == {("AG", "AA", "GG")}

    def test_ambiguous_entity(self, a3m, polymers):
        system = polymers(("A", "P", ("ALA", "GLY")), ("B", "Q", ("GLY", "ALA")))

        with pytest.raises(InsufficientInformationError) as caught:
            resolve_msa_input(a3m, system, monomer_types={MonomerType.PROTEIN})
        assert caught.value.code == "msa_entity_unresolved"
        assert len(caught.value.candidates) == 2

    @pytest.mark.parametrize("suffix", ["safetensors", "SAFETENSORS"])
    def test_native_collection(self, tmp_path, system, suffix):
        counts = np.zeros((2, 2), dtype=np.uint32)
        msa = MSA("P", ("AG", "AA"), counts, ("AG",), counts[:1])
        path = tmp_path / f"input.msa.{suffix}"
        save_msa_collection(MsaCollection((msa,), np.array([[0], [1]]), np.array([[True], [False]])), path)

        restored = resolve_msa_input(path, system, monomer_types={MonomerType.PROTEIN})

        assert isinstance(restored, MsaCollection)
        assert restored.msas[0].unpaired_sequences == ("AG", "AA")

    def test_unknown_entity(self, system, invalid):
        counts = np.zeros((1, 2), dtype=np.uint32)

        invalid(entity_pools, MSA("X", ("AG",), counts, ("AG",), counts), system, code="msa_entity_unknown")
