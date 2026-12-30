# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.metrics.diversity."""

from __future__ import annotations

import numpy as np
import pytest

from ofold.metrics import normalized_psd_projection, sequence_vendi_score, vendi_score


class TestVendiScore:
    @pytest.mark.parametrize(
        ("kernel", "expected"),
        [
            (np.empty((0, 0)), 0.0),
            (np.ones((4, 4)), 1.0),
            (np.eye(4), 4.0),
        ],
    )
    def test_extremes(self, kernel: np.ndarray, expected: float) -> None:
        assert vendi_score(kernel) == pytest.approx(expected)

    def test_indefinite_rejected(self) -> None:
        indefinite = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
        with pytest.raises(ValueError, match="positive semidefinite"):
            vendi_score(indefinite)

    def test_psd_projection(self) -> None:
        indefinite = np.array([[1.0, 0.9, -0.8], [0.9, 1.0, 0.9], [-0.8, 0.9, 1.0]])
        projected = normalized_psd_projection(indefinite)
        assert np.allclose(np.diag(projected), 1.0)
        assert vendi_score(projected) >= 1.0


class TestSequenceVendiScore:
    def test_duplicate_invariance(self) -> None:
        assert sequence_vendi_score(["ACDE", "ACDE", "ACDE"]) == pytest.approx(1.0)
        assert sequence_vendi_score(["AAAA", "WWWW"]) > 1.9
