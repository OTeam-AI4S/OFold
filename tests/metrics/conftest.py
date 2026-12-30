# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Shared geometric and molecular fixtures for metrics tests."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor


@pytest.fixture
def rigid_transform() -> tuple[Tensor, Tensor]:
    angle = math.radians(37.0)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rotation = torch.tensor(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    translation = torch.tensor([4.5, -2.0, 7.25], dtype=torch.float64)
    return rotation, translation


@pytest.fixture
def helix_trace() -> Tensor:
    steps = torch.arange(24, dtype=torch.float64)
    theta = steps * (2.0 * math.pi / 3.6)
    return torch.stack((2.3 * torch.cos(theta), 2.3 * torch.sin(theta), 1.5 * steps), dim=-1)
