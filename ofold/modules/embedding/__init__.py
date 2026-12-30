# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Reusable input-embedding components."""

from __future__ import annotations

from .factorized import FactorizedPairLinear
from .fourier import FrozenFourierEmbedding
from .normalized import NormalizedFeatureProjection
from .position import RelativePositionBuckets, RelativePositionEmbedder, generate_relative_position_features
