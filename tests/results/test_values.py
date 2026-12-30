# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from ofold.results.values import FoldPrediction, FoldResult, Score


@pytest.fixture
def structure(peptide):
    return peptide("ALA")


class TestFoldResult:
    def test_best_by(self, structure) -> None:
        first = FoldPrediction(structure, scores={"quality": Score(1.0, preferred="higher")})
        second = FoldPrediction(structure, scores={"quality": Score(2.0, preferred="higher")})
        tied = FoldPrediction(structure, scores={"quality": Score(2.0, preferred="higher")})

        assert FoldResult((first, second, tied)).best_by("quality") is second

    def test_direction(self, structure) -> None:
        higher = FoldPrediction(structure, scores={"quality": Score(1.0, preferred="higher")})
        lower = FoldPrediction(structure, scores={"quality": Score(2.0, preferred="lower")})

        with pytest.raises(ValueError):
            FoldResult((higher, lower)).best_by("quality")

    def test_nan_skipped_before_scope(self, structure) -> None:
        monomer = FoldPrediction(structure, scores={"iptm": Score(float("nan"), preferred="higher")})
        dimer = FoldPrediction(structure, scores={"iptm": Score(0.8, preferred="higher", scope=frozenset({"A", "B"}))})
        assert FoldResult((monomer, dimer)).best_by("iptm") is dimer
        with pytest.raises(ValueError, match="empty"):
            FoldResult(()).best_by("iptm")
