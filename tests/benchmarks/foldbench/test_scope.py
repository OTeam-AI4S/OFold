# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.benchmarks.foldbench.scope."""

from __future__ import annotations

import numpy as np
import pytest

from ofold.benchmarks.foldbench import CandidateIdentityError, FoldBenchTarget, GeometryScope


class TestGeometryScope:
    def test_monomer_scope_match(self, peptide) -> None:
        structure = peptide("ALA", "GLY", "SER")
        scope = GeometryScope.prepare(structure, FoldBenchTarget("monomer_protein", ("A",), ("protein",)))
        matched = scope.match(structure, {"A": "A"})
        assert int(scope.anchors.sum()) == 3
        assert matched.coordinates.shape == scope.coordinates.shape

    def test_missing_chain_rejected(self, peptide) -> None:
        structure = peptide("ALA", "GLY")
        scope = GeometryScope.prepare(structure, FoldBenchTarget("monomer_protein", ("A",), ("protein",)))
        with pytest.raises(CandidateIdentityError, match="Missing structure label chain"):
            scope.match(structure, {"A": "Z"})

    def test_unnumbered_anchor_trace(self, peptide) -> None:
        structure = peptide(*(("ALA", "GLY") * 10))
        scope = GeometryScope.prepare(structure, FoldBenchTarget("monomer_protein", ("A",), ("protein",)))
        trace, mapping = scope.model_anchor_trace(scope.match(structure, {"A": "A"}))
        assert mapping.tolist() == list(range(20))
        np.testing.assert_allclose(trace, scope.coordinates[scope.anchors])
