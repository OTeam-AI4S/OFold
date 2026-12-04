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

r"""Modified-residue handling: custom atom-name encodings and residue-token identity."""

from __future__ import annotations

import numpy as np

from ofold.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
from ofold.chemistry.definitions import ChemicalComponent, DefinitionScope, define_component
from ofold.data.molecular import AtomSite, ComponentRef
from ofold.data.tokenization import select_tokens
from ofold.model.layout import token_layout
from ofold.model.pipeline import _axes
from ofold.model.processor import OFOLD_LAYOUT, OFoldProcessor, _atom_names, atom_tokens
from tests.chemistry.builders import make_items


def custom_atom_component() -> ChemicalComponent:
    r"""A non-polymer component with long, lowercase and non-ASCII atom names beside standard ones."""
    names = ("LONGNAME", "lower", "Cα", "CA", "N")
    symbols = ("C", "C", "C", "C", "N")
    coords = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0), (4.0, 0.0, 0.0))
    bonds = len(names) - 1
    return define_component(
        make_items(
            {"id": "CUS", "type": "NON-POLYMER"},
            atoms={
                "atom_id": names,
                "type_symbol": symbols,
                "charge": (0,) * len(names),
                "pdbx_aromatic_flag": ("N",) * len(names),
                "pdbx_leaving_atom_flag": ("N",) * len(names),
                "pdbx_stereo_config": ("N",) * len(names),
                "pdbx_model_Cartn_x_ideal": tuple(xyz[0] for xyz in coords),
                "pdbx_model_Cartn_y_ideal": tuple(xyz[1] for xyz in coords),
                "pdbx_model_Cartn_z_ideal": tuple(xyz[2] for xyz in coords),
            },
            bonds={
                "atom_id_1": names[:-1],
                "atom_id_2": names[1:],
                "value_order": ("SING",) * bonds,
                "pdbx_aromatic_flag": ("N",) * bonds,
                "pdbx_stereo_config": ("N",) * bonds,
            },
        ),
        scope=DefinitionScope.ARCHIVE,
    )


def single_atom_component() -> ChemicalComponent:
    r"""A nonstandard protein-like component (parent MET) whose only atom is ``CA``."""
    return define_component(
        make_items(
            {
                "id": "ONE",
                "type": "L-PEPTIDE LINKING",
                "one_letter_code": "M",
                "mon_nstd_parent_comp_id": "MET",
            },
            atoms={
                "atom_id": ("CA",),
                "type_symbol": ("C",),
                "charge": (0,),
                "pdbx_aromatic_flag": ("N",),
                "pdbx_leaving_atom_flag": ("N",),
                "pdbx_stereo_config": ("N",),
                "pdbx_model_Cartn_x_ideal": (0.0,),
                "pdbx_model_Cartn_y_ideal": (0.0,),
                "pdbx_model_Cartn_z_ideal": (0.0,),
            },
            bonds={},
        ),
        scope=DefinitionScope.ARCHIVE,
    )


def decode_atom_names(features, atom_name_vocab_size: int = 64) -> list[str]:
    r"""The atom names read from the one-hot atom-name characters of prepared features."""
    characters = features[:, 1 + 128 :].reshape(-1, 4, atom_name_vocab_size).argmax(-1)
    return ["".join(chr(int(c) + 32) if c else " " for c in row).rstrip() for row in characters]


class TestAtomNameEncoding:
    def test_standard_names_unchanged(self, peptide):
        structure = peptide("ALA", "MSE", "GLY")
        system = structure.system
        atoms = np.arange(len(system.atom_symbol))
        expected = system.text("atom", system.atom_symbol).tolist()
        assert all(len(name) <= 4 and all(32 <= ord(character) < 96 for character in name) for name in expected)
        assert _atom_names(system, atoms) == expected

        prepared = OFoldProcessor().prepare_input(structure)
        canonical = prepared.features.atom_index[0].numpy()
        features = prepared.features.atom_features[0].detach().numpy()
        assert decode_atom_names(features) == [expected[int(atom)] for atom in canonical]

    def test_exceptional_names_are_unique_per_instance(self, library, placed):
        component = custom_atom_component()
        recipe = Recipe(
            {"L1": Molecule(("CUS",)), "L2": Molecule(("CUS",))},
            {"A": "L1", "B": "L2"},
        )
        system, _, _ = build_system(recipe, library, components={"CUS": component})
        atoms = np.arange(len(system.atom_symbol))
        expected = ["C1", "C2", "C3", "CA", "N"]
        assert _atom_names(system, atoms) == expected * 2
        assert len(set(expected)) == len(expected)

        structure = placed(system)
        prepared = OFoldProcessor().prepare_input(structure)
        canonical = prepared.features.atom_index[0].numpy()
        features = prepared.features.atom_features[0].detach().numpy()
        decoded = decode_atom_names(features)
        assert decoded == _atom_names(system, canonical)
        assert len(set(decoded[: len(expected)])) == len(expected)


class TestTokenIsResidue:
    def test_standard_residue_and_nonstandard_mse_tokens(self, peptide):
        structure = peptide("ALA", "MSE", "GLY")
        layout = token_layout(structure.system, OFOLD_LAYOUT)
        assert layout.token_is_residue[layout.token_component == 0].tolist() == [True]
        mse = layout.token_component == 1
        assert int(mse.sum()) > 1
        assert not layout.token_is_residue[mse].any()
        assert layout.token_is_residue[layout.token_component == 2].tolist() == [True]
        assert atom_tokens(layout).tolist() == (~layout.token_is_residue).tolist()

        kept = select_tokens(layout, layout.token_is_residue)
        assert kept.token_is_residue.tolist() == [True, True]

    def test_single_visible_atom_nonstandard_component_is_an_atom_token(self, library, placed):
        component = single_atom_component()
        recipe = Recipe(
            {"P": PolymerSequence("polypeptide(L)", ("ALA",)), "L": Molecule(("ONE",))},
            {"A": "P", "B": "L"},
        )
        system, _, _ = build_system(recipe, library, components={"ONE": component})
        structure = placed(system)
        prepared = OFoldProcessor().prepare_input(structure)
        layout = prepared.context.slots.layout
        assert layout.token_component.tolist() == [0, 1]
        assert layout.token_is_residue.tolist() == [True, False]
        assert atom_tokens(layout).tolist() == [False, True]

        every_atom = np.ones(len(prepared.context.slots.atom), dtype=bool)
        every_token = np.ones(len(layout.token_component), dtype=bool)
        tokens = _axes(prepared, every_atom, every_token)[1]
        assert isinstance(tokens[0], ComponentRef)
        assert isinstance(tokens[1], AtomSite) and tokens[1].atom == "CA"
