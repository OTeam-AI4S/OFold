# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.benchmarks.base."""

from __future__ import annotations

import pytest

from ofold.benchmarks import InferenceSettings


class TestInferenceSettings:
    @pytest.mark.parametrize(
        ("kwargs", "pattern"),
        [
            ({"seeds": ()}, "distinct nonnegative seeds"),
            ({"seeds": (42, 42)}, "distinct nonnegative seeds"),
            ({"seeds": (-1,)}, "distinct nonnegative seeds"),
            ({"samples": 0}, "must be positive"),
            ({"recycles": 0}, "must be positive"),
            ({"diffusion_steps": 0}, "must be positive"),
        ],
    )
    def test_validation(self, kwargs: dict, pattern: str) -> None:
        with pytest.raises(ValueError, match=pattern):
            InferenceSettings(model="mock", **kwargs)
