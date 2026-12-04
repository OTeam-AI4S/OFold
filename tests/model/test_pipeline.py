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
import torch

from ofold.chemistry.construction import Molecule, Recipe, polymer_sequence
from ofold.chemistry.definitions import ChemicalComponent, define_component
from ofold.chemistry.smiles import read_smiles
from ofold.data.molecular import AtomSite, ComponentRef, DefinitionScope, MonomerType
from ofold.model import OFoldModel, OFoldPipeline, OFoldProcessor
from ofold.model.model import OFoldSamplingOutput
from ofold.pipelines.input import resolve_structure_input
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


def test_prepare_recipe(library):
    with torch.device("meta"):
        model = OFoldModel()
    pipeline = OFoldPipeline(model=model, processor=OFoldProcessor())
    recipe = Recipe({"P": polymer_sequence("GA", MonomerType.PROTEIN), "M": Molecule(("MYLIG",))}, {"A": "P", "L": "M"})
    ligand = read_smiles("C[C@H](O)F", component_id="MYLIG").component

    prepared = pipeline.prepare(recipe, library=library, components={"MYLIG": ligand})

    assert prepared.prepared.features.token_mask.sum().item() == 6


@pytest.mark.parametrize(
    ("recipe", "first", "second"),
    [
        pytest.param(
            {"entities": [{"id": "A", "protein": "AG"}], "token_bonds": [{"first": ["A", 0], "second": ["A", 1]}]},
            ("A", 0, None),
            ("A", 1, None),
            id="mode1",
        ),
        pytest.param(
            {
                "entities": [{"id": "A", "protein": ["MSE", "CCS"]}],
                "token_bonds": [{"first": ["A", 0, "N"], "second": ["A", 1, "CE"]}],
            },
            ("A", 0, "N"),
            ("A", 1, "CE"),
            id="mode2",
        ),
        pytest.param(
            {
                "entities": [{"id": "A", "protein": ["ALA", "CCS"]}],
                "token_bonds": [{"first": ["A", 0], "second": ["A", 1, "CE"]}],
            },
            ("A", 0, None),
            ("A", 1, "CE"),
            id="mode3",
        ),
    ],
)
def test_prepare_inline_token_bonds(library, recipe, first, second):
    with torch.device("meta"):
        model = OFoldModel()
    pipeline = OFoldPipeline(model=model, processor=OFoldProcessor())
    ccs = _ccs_component()
    prepared = pipeline.prepare(recipe, library=library, components={"CCS": ccs})
    system = prepared.prepared.context.structure.system
    layout = prepared.prepared.context.slots.layout

    def tok(inst, comp, atom):
        if atom is None:
            c = int(system.component_index([ComponentRef(inst, comp)])[0])
            return int(np.flatnonzero((layout.token_component == c) & layout.token_is_residue)[0])
        return int(layout.atom_token[int(system.atom_index([AtomSite(inst, comp, atom)])[0])])

    tb = prepared.prepared.features.token_bonds[0]
    ta, tb_idx = tok(*first), tok(*second)
    assert tb[ta, tb_idx].item() == 1.0
    assert tb[tb_idx, ta].item() == 1.0


def test_prepare_structure_with_token_bonds_kwarg(library):
    with torch.device("meta"):
        model = OFoldModel()
    pipeline = OFoldPipeline(model=model, processor=OFoldProcessor())
    ccs = _ccs_component()

    s_l2, _ = resolve_structure_input({"entities": [{"id": "A", "protein": "AG"}]}, library=library)
    p_l2 = pipeline.prepare(s_l2, library=library, token_bonds=[{"first": ["A", 0], "second": ["A", 1]}])
    assert p_l2.prepared.features.token_bonds[0, 0, 1].item() == 1.0

    s_ccs, _ = resolve_structure_input(
        {"entities": [{"id": "A", "protein": ["ALA", "CCS"]}]},
        library=library,
        components={"CCS": ccs},
    )
    p_ccs = pipeline.prepare(
        s_ccs,
        library=library,
        components={"CCS": ccs},
        token_bonds=[{"first": ["A", 0], "second": ["A", 1, "CE"]}],
    )
    system = p_ccs.prepared.context.structure.system
    layout = p_ccs.prepared.context.slots.layout
    t_ce = int(layout.atom_token[int(system.atom_index([AtomSite("A", 1, "CE")])[0])])
    assert p_ccs.prepared.features.token_bonds[0, 0, t_ce].item() == 1.0


def test_fold_forwards_token_bonds(library):
    class _RecordingModel(OFoldModel):
        def sample(self, features, **kwargs):
            self.captured_token_bonds = features.token_bonds.detach().clone()
            num_tokens = int(features.token_mask.shape[1])
            num_atoms = int(features.atom_mask.shape[1])
            return OFoldSamplingOutput(
                single=torch.zeros(1, num_tokens, 4),
                pair=torch.zeros(1, num_tokens, num_tokens, 4),
                coordinates=torch.zeros(1, 1, num_atoms, 3),
                distogram_logits=torch.zeros(1, num_tokens, num_tokens, 64),
                plddt_logits=torch.zeros(1, 1, num_atoms, 50),
                pae_logits=torch.zeros(1, 1, num_tokens, num_tokens, 64),
                pde_logits=torch.zeros(1, 1, num_tokens, num_tokens, 64),
                resolved_logits=torch.zeros(1, 1, num_atoms, 2),
                batch_size=[1],
            )

    with torch.device("meta"):
        model = _RecordingModel()
    pipeline = OFoldPipeline(model=model, processor=OFoldProcessor())

    result = pipeline.fold(
        {"entities": [{"id": "A", "protein": "AG"}]},
        library=library,
        token_bonds=[{"first": ["A", 0], "second": ["A", 1]}],
        num_samples=1,
        seed=0,
    )

    assert len(result.predictions) == 1
    assert model.captured_token_bonds[0, 0, 1].item() == 1.0
    assert model.captured_token_bonds[0, 1, 0].item() == 1.0
