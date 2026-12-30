# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.metrics.distances."""

from __future__ import annotations

import pytest
import torch

from ofold.metrics.distances import strict_contacts, strict_distance_error_counts


class TestStrictDistances:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_strict_boundary(self, dtype: torch.dtype) -> None:
        distance = torch.tensor([[5.0, 4.9]], dtype=dtype)
        assert strict_contacts(distance, 5.0).tolist() == [[False, True]]
        cutoff = 5.0 + 2**-30
        assert strict_contacts(distance, cutoff).tolist() == [[dtype == torch.float64, True]]
        # A vector cutoff participates in tensor promotion, unlike a scalar.
        assert strict_contacts(distance, torch.tensor([cutoff], dtype=torch.float64)).all()

    def test_error_threshold_counts(self) -> None:
        predicted = torch.tensor([[4.5, 4.75, 5.0]])
        reference = torch.full_like(predicted, 4.0)
        contacts = torch.tensor([[True, False, True]])
        counts = strict_distance_error_counts(predicted, reference, contacts)
        assert counts.tolist() == [[3, 0, 2]]
