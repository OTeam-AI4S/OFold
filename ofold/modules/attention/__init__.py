# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Reusable attention blocks."""

from __future__ import annotations

from .multihead import (
    GatedMultiheadAttentionProjection,
    GlobalAttention,
    MultiheadAttention,
    MultiheadAttentionProjection,
    ProjectedAttention,
    QueryKeyNormGatedMultiheadAttentionProjection,
)
from .pair_bias import PairBiasedSelfAttention, PerBlockPairBiasProjection
from .triangle import TriangleAttention
