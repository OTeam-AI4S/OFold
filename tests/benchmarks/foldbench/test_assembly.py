# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.benchmarks.foldbench.assembly."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofold.benchmarks.foldbench.assembly import evaluate_assembly_geometry
from ofold.data.structure import CoordinateEvidence, replace_coordinates


class TestEvaluateAssemblyGeometry:
    def test_homodimer_chain_swap(self, peptide) -> None:
        reference = peptide("ALA", "LYS", "SER", copies=2)
        system = reference.system
        half = len(system.atom_symbol) // 2
        swapped_coords = reference.coordinates.copy()
        swapped_coords[:half] = reference.coordinates[half:]
        swapped_coords[half:] = reference.coordinates[:half]
        candidate, _ = replace_coordinates(
            reference,
            np.arange(len(swapped_coords)),
            swapped_coords,
            scope=np.ones(len(swapped_coords), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )

        geometry = evaluate_assembly_geometry(
            reference,
            [candidate],
            torch.device("cpu"),
            None,
            interfaces=[("A", "B")],
        )
        assert geometry.scores[0]["lddt"] == pytest.approx(1.0)
        assert geometry.mappings[0] == {"A": "B", "B": "A"}
