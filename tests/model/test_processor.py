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

r"""End-to-end tests for ``OFoldProcessor`` cyclic and explicit ``token_bonds`` features."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofold.chemistry.construction import PolymerSequence, Recipe, RecipeBond, build_system
from ofold.chemistry.definitions import ChemicalComponent, define_component
from ofold.data.molecular import AtomSite, BondKind, BondOrigin, ComponentRef, DefinitionScope, MolecularSystem
from ofold.data.structure import Structure
from ofold.errors import InvalidRequestError
from ofold.model.processor import OFoldProcessor
from ofold.pipelines.input import resolve_structure_input
from ofold.pipelines.token_bonds import apply_token_bonds
from ofold.provenance import Basis, Resolution, known, state
from tests.chemistry.builders import make_items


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


def _token_of(prepared, instance: str, component: int, atom: str | None = None) -> int:
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    if atom is None:
        c = int(system.component_index([ComponentRef(instance, component)])[0])
        tokens = np.flatnonzero((layout.token_component == c) & layout.token_is_residue)
        assert len(tokens) == 1
        return int(tokens[0])
    atom_idx = int(system.atom_index([AtomSite(instance, component, atom)])[0])
    assert atom_idx >= 0
    tok = int(layout.atom_token[atom_idx])
    assert tok >= 0
    return tok


def _assert_symmetric_zero_diag(matrix: torch.Tensor) -> None:
    assert torch.equal(matrix, matrix.T)
    assert torch.equal(torch.diag(matrix), torch.zeros(matrix.shape[0], dtype=matrix.dtype))


class TestProcessorTokenBonds:
    @pytest.mark.parametrize("comps", [("ALA", "GLY"), ("ALA", "GLY", "SER", "LYS")], ids=["L2", "L4"])
    def test_linear_peptides_have_zero_inter_residue_token_bonds(self, library, comps):
        structure, _ = resolve_structure_input({"entities": [{"id": "A", "protein": list(comps)}]}, library=library)
        prepared = OFoldProcessor().prepare_input(structure)
        tb = prepared.features.token_bonds[0]
        _assert_symmetric_zero_diag(tb)
        assert torch.count_nonzero(tb).item() == 0

    @pytest.mark.parametrize("comps", [("ALA", "GLY"), ("ALA", "GLY", "SER", "LYS")], ids=["L2", "L4"])
    def test_mode1_backbone_closure(self, library, comps):
        length = len(comps)
        recipe = {
            "entities": [{"id": "A", "protein": list(comps)}],
            "token_bonds": [{"first": ["A", 0], "second": ["A", length - 1]}],
        }
        structure, _ = resolve_structure_input(recipe, library=library)
        prepared = OFoldProcessor().prepare_input(structure)
        tb = prepared.features.token_bonds[0]
        _assert_symmetric_zero_diag(tb)
        assert tb[0, length - 1].item() == 1.0
        assert torch.count_nonzero(tb).item() == 2
        if length == 4:
            for i in range(3):
                assert tb[i, i + 1].item() == 0.0

    @pytest.mark.parametrize(
        ("comps", "first", "second", "other_atom"),
        [
            pytest.param(("MSE", "CCS"), ["A", 0, "N"], ["A", 1, "C"], "OZ1", id="L2-mse-ccs-bb"),
            pytest.param(("MSE", "ALA", "CCS"), ["A", 0, "N"], ["A", 2, "CE"], "OZ1", id="L3-mse-ala-ccs-ce"),
        ],
    )
    def test_mode2_nonstandard_residues(self, library, comps, first, second, other_atom):
        ccs = _ccs_component()
        recipe = {
            "entities": [{"id": "A", "protein": list(comps)}],
            "token_bonds": [{"first": first, "second": second}],
        }
        structure, _ = resolve_structure_input(recipe, library=library, components={"CCS": ccs})
        prepared = OFoldProcessor().prepare_input(structure)
        tb = prepared.features.token_bonds[0]
        _assert_symmetric_zero_diag(tb)
        t_first = _token_of(prepared, first[0], first[1], first[2])
        t_second = _token_of(prepared, second[0], second[1], second[2])
        t_other = _token_of(prepared, second[0], second[1], other_atom)
        assert tb[t_first, t_second].item() == 1.0
        assert tb[t_first, t_other].item() == 0.0
        # Adjacent linear peptide junction stays 0.
        t_0c = _token_of(prepared, "A", 0, "C")
        t_1n = _token_of(prepared, "A", 1, "N") if comps[1] != "ALA" else _token_of(prepared, "A", 1)
        assert tb[t_0c, t_1n].item() == 0.0
        # Intra-residue heavy-atom bond inside CCS stays 1.
        t_ce = _token_of(prepared, "A", len(comps) - 1, "CE")
        t_oz1 = _token_of(prepared, "A", len(comps) - 1, "OZ1")
        assert tb[t_ce, t_oz1].item() == 1.0
        # Leaving atoms removed.
        assert structure.system.atom_index([AtomSite("A", 0, "H2")])[0] == -1
        assert (
            structure.system.atom_index([AtomSite("A", len(comps) - 1, "OZ2" if second[2] == "CE" else "OXT")])[0] == -1
        )

    @pytest.mark.parametrize(
        ("comps", "first", "second", "std_idx", "nstd_idx", "nstd_atom", "other_atom"),
        [
            pytest.param(("ALA", "MSE"), ["A", 0], ["A", 1, "C"], 0, 1, "C", "CE", id="L2-std-mse"),
            pytest.param(("MSE", "ALA"), ["A", 0, "N"], ["A", 1], 1, 0, "N", "CE", id="L2-mse-std"),
            pytest.param(("ALA", "CCS"), ["A", 0], ["A", 1, "CE"], 0, 1, "CE", "OZ1", id="L2-std-ccs-ce"),
            pytest.param(("CCS", "ALA"), ["A", 0, "CE"], ["A", 1], 1, 0, "CE", "OZ1", id="L2-ccs-ce-std"),
            pytest.param(("ALA", "GLY", "SER", "CCS"), ["A", 0], ["A", 3, "CE"], 0, 3, "CE", "OZ1", id="L4-std-ccs-ce"),
        ],
    )
    def test_mode3_mixed_standard_and_nonstandard(
        self, library, comps, first, second, std_idx, nstd_idx, nstd_atom, other_atom
    ):
        ccs = _ccs_component()
        recipe = {
            "entities": [{"id": "A", "protein": list(comps)}],
            "token_bonds": [{"first": first, "second": second}],
        }
        structure, _ = resolve_structure_input(recipe, library=library, components={"CCS": ccs})
        prepared = OFoldProcessor().prepare_input(structure)
        tb = prepared.features.token_bonds[0]
        _assert_symmetric_zero_diag(tb)
        t_std = _token_of(prepared, "A", std_idx)
        t_nstd = _token_of(prepared, "A", nstd_idx, nstd_atom)
        t_other = _token_of(prepared, "A", nstd_idx, other_atom)
        assert tb[t_std, t_nstd].item() == 1.0
        assert tb[t_std, t_other].item() == 0.0
        system = prepared.context.structure.system
        assert bool(system.component_topology_complete.all())
        if nstd_atom == "CE":
            assert system.atom_index([AtomSite("A", nstd_idx, "OZ2")])[0] == -1
            assert system.atom_index([AtomSite("A", nstd_idx, "HZ2")])[0] == -1
            # When CCS precedes ALA, CCS:C is linked to ALA:N so CCS:HXT is also removed;
            # when CCS is C-terminal, CCS:C stays free while the standard residue loses H2.
            if nstd_idx < len(comps) - 1:
                assert system.atom_index([AtomSite("A", nstd_idx, "HXT")])[0] == -1
                assert system.atom_index([AtomSite("A", std_idx, "HXT")])[0] == -1
            else:
                assert system.atom_index([AtomSite("A", std_idx, "H2")])[0] == -1

    def test_standard_atom_level_and_direct_structure_matches_inline(self, library):
        comps = ["ALA", "GLY", "SER", "LYS"]
        inline = {
            "entities": [{"id": "A", "protein": comps}],
            "token_bonds": [{"first": ["A", 0, "N"], "second": ["A", 3, "C"]}],
        }
        s_inline, _ = resolve_structure_input(inline, library=library)
        s_linear, _ = resolve_structure_input({"entities": [{"id": "A", "protein": comps}]}, library=library)
        p_inline = OFoldProcessor().prepare_input(s_inline)
        p_direct = OFoldProcessor().prepare_input(
            s_linear,
            token_bonds=[{"first": ["A", 0, "N"], "second": ["A", 3, "C"]}],
            library=library,
        )
        assert torch.equal(p_inline.features.token_bonds, p_direct.features.token_bonds)
        assert p_direct.features.token_bonds[0, 0, 3].item() == 1.0

    def test_preexisting_l2_connection_closure_keeps_origin(self, library):
        closure = RecipeBond(
            AtomSite("A", 0, "N"),
            AtomSite("A", 1, "C"),
            1,
            BondKind.COVALENT,
            leaving=(("H2",), ("OXT", "HXT")),
        )
        system, _, _ = build_system(
            Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))}, {"A": "P"}, (closure,)),
            library,
        )
        arrays = system.build()
        inserted = int(np.flatnonzero(arrays.columns["bond_origin"] == BondOrigin.RECIPE)[0])
        arrays.columns["bond_origin"][inserted] = np.uint8(BondOrigin.CONNECTION)
        structure = Structure.unobserved(MolecularSystem.from_arrays(arrays))

        # Without token_bonds, legacy adjacent suppression keeps (0, 1) == 0.
        plain = OFoldProcessor().prepare_input(structure)
        assert plain.features.token_bonds[0, 0, 1].item() == 0.0

        # With token_bonds, (0, 1) becomes 1 without rewriting bond_origin.
        active = OFoldProcessor().prepare_input(structure, token_bonds=[{"first": ["A", 0], "second": ["A", 1]}])
        assert active.features.token_bonds[0, 0, 1].item() == 1.0
        assert active.features.token_bonds[0, 1, 0].item() == 1.0
        assert active.context.structure.system.bond_origin[inserted] == BondOrigin.CONNECTION

    def test_upgrade_unknown_order_connection_passes_gating(self, library):
        closure = RecipeBond(
            AtomSite("A", 0, "N"),
            AtomSite("A", 1, "C"),
            1,
            BondKind.COVALENT,
            leaving=(("H2",), ("OXT", "HXT")),
        )
        system, _, _ = build_system(
            Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))}, {"A": "P"}, (closure,)),
            library,
        )
        arrays = system.build()
        edge = int(np.flatnonzero(arrays.columns["bond_origin"] == BondOrigin.RECIPE)[0])
        arrays.columns["bond_origin"][edge] = np.uint8(BondOrigin.CONNECTION)
        arrays.columns["bond_order"][edge] = np.uint8(0)
        arrays.columns["bond_order_state"][edge] = np.uint8(state(Resolution.UNKNOWN, Basis.NONE))
        patched = Structure.unobserved(MolecularSystem.from_arrays(arrays))

        # Pass reversed endpoint order to also verify declared leaving orientation is preserved.
        upgraded, defs = apply_token_bonds(
            patched,
            [{"first": ["A", 1], "second": ["A", 0], "order": 1}],
            library=library,
        )
        assert upgraded is not patched
        assert defs is not None
        out_sys = upgraded.system
        out_edge = int(np.flatnonzero(out_sys.bond_origin == BondOrigin.RECIPE)[0])
        assert bool(known(out_sys.bond_order_state[out_edge : out_edge + 1])[0])
        assert int(out_sys.bond_order[out_edge]) == 1
        assert int(out_sys.bond_kind[out_edge]) == int(BondKind.COVALENT)
        assert out_sys.atom_index([AtomSite("A", 0, "H2")])[0] == -1
        assert all(out_sys.atom_index([AtomSite("A", 1, atom)])[0] == -1 for atom in ("OXT", "HXT"))
        prepared = OFoldProcessor().prepare_input(upgraded)
        assert prepared.features.token_bonds[0, 0, 1].item() == 1.0

    @pytest.mark.parametrize(
        "second",
        [
            pytest.param(["A", 1], id="omitted-atom-on-nonstandard"),
            pytest.param(["A", 1, "MISSING"], id="unknown-atom-name"),
        ],
    )
    def test_missing_atom_name_on_nonstandard_raises(self, library, second):
        structure, _ = resolve_structure_input({"entities": [{"id": "A", "protein": ["ALA", "MSE"]}]}, library=library)
        with pytest.raises(InvalidRequestError) as caught:
            OFoldProcessor().prepare_input(
                structure,
                token_bonds=[{"first": ["A", 0], "second": second}],
                library=library,
            )
        assert caught.value.code == "value_invalid"

    def test_adjacent_forward_backbone_recipe_bond_stays_zero(self, library):
        # 1. Forward peptide (C -> N) RecipeBond stays 0.0, while L=2 closure (N -> C) and (SG -> SG) stay 1.0.
        peptide_bond = RecipeBond(
            AtomSite("A", 0, "C"),
            AtomSite("A", 1, "N"),
            1,
            BondKind.COVALENT,
            leaving=(("OXT", "HXT"), ("H2",)),
        )
        pep_sys, _, _ = build_system(
            Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"), (False,))}, {"A": "P"}, (peptide_bond,)),
            library,
        )
        pep_prep = OFoldProcessor().prepare_input(Structure.unobserved(pep_sys))
        assert pep_prep.features.token_bonds[0, 0, 1].item() == 0.0

        closure_sys, _ = resolve_structure_input(
            {
                "entities": [{"id": "A", "protein": "AG"}],
                "bonds": [
                    {"first": ["A", 0, "N"], "second": ["A", 1, "C"], "order": 1, "leaving": [["H2"], ["OXT", "HXT"]]}
                ],
            },
            library=library,
        )
        closure_prep = OFoldProcessor().prepare_input(closure_sys)
        assert closure_prep.features.token_bonds[0, 0, 1].item() == 1.0

        disulf_sys, _ = resolve_structure_input(
            {
                "entities": [{"id": "A", "protein": "CC"}],
                "bonds": [{"first": ["A", 0, "SG"], "second": ["A", 1, "SG"], "order": 1, "leaving": [["HG"], ["HG"]]}],
            },
            library=library,
        )
        disulf_prep = OFoldProcessor().prepare_input(disulf_sys)
        assert disulf_prep.features.token_bonds[0, 0, 1].item() == 1.0

        # 2. Forward DNA (O3' -> P) RecipeBond stays 0.0.
        atom_ids = ("P", "OP1", "OP2", "OP3", "HOP3", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "HO3'", "C2'", "C1'")
        elements = ("P", "O", "O", "O", "H", "O", "C", "C", "O", "C", "O", "H", "C", "C")
        leaving = tuple("Y" if name in {"OP3", "HOP3"} else "N" for name in atom_ids)
        coords = tuple(
            (float(i) * 0.8, float((i % 3) - 1) * 0.6, float((i % 4) - 1) * 0.5) for i in range(len(atom_ids))
        )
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
        dux = define_component(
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
        dna_struct, _ = resolve_structure_input(
            {
                "entities": [{"id": "B", "dna": ["DUX", "DA"]}],
                "bonds": [
                    {
                        "first": ["B", 0, "O3'"],
                        "second": ["B", 1, "P"],
                        "order": 1,
                        "leaving": [["HO3'"], ["OP3", "HOP3"]],
                    }
                ],
            },
            library=library,
            components={"DUX": dux},
        )
        dna_prep = OFoldProcessor().prepare_input(dna_struct)
        # DUX is tokenized atom-wise; its atoms still belong to a DNA entity.
        assert (dna_prep.features.atom_modality == 2).all()
        atoms = dna_prep.context.slots.atom
        names = dna_prep.context.structure.system.text("atom", dna_prep.context.structure.system.atom_symbol[atoms])
        np.testing.assert_array_equal(dna_prep.features.plddt_center_mask[0].cpu().numpy(), names == "C1'")
        t_o3 = _token_of(dna_prep, "B", 0, "O3'")
        t_da = _token_of(dna_prep, "B", 1)
        assert dna_prep.features.token_bonds[0, t_o3, t_da].item() == 0.0
        assert dna_prep.features.token_bonds[0, t_da, t_o3].item() == 0.0
