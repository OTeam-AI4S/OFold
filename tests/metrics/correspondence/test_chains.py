# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.metrics.correspondence.chains."""

from __future__ import annotations

import pytest
import torch

from ofold.data.molecular import AtomSite
from ofold.metrics.correspondence import (
    chain_signature,
    coordinates_on_axis,
    polymer_atoms,
    qs_score,
    select_chain_mappings,
)


class TestChainAssignment:
    def test_qs_perfect_score(self) -> None:
        coords = torch.tensor([[0.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        score = qs_score(coords[None], coords, torch.tensor([0, 1]))
        assert score.item() == pytest.approx(1.0)

    def test_homooligomer_mapping(self, peptide) -> None:
        structure = peptide("ALA", "GLY", "SER", copies=2)
        atoms, residue, names, nucleic, _ = polymer_atoms(structure)
        system = structure.system
        refs = system.component_refs(residue)
        sites = [AtomSite(ref.instance, ref.component, name) for ref, name in zip(refs, names.tolist(), strict=True)]
        components = system.text("component", system.component_symbol[residue])
        coords = torch.as_tensor(coordinates_on_axis(structure, atoms))
        half = len(coords) // 2
        swapped = torch.cat((coords[half:], coords[:half]), dim=0)
        mappings = select_chain_mappings(
            structure,
            sites,
            names,
            components,
            nucleic,
            torch.stack((coords, coords, swapped)),
            model_structures=[structure, structure],
        )
        assert mappings == [{}, {"A": "B", "B": "A"}]
        assert chain_signature(structure, "A") == chain_signature(structure, "B")
