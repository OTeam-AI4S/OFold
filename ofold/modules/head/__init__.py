# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Reusable learned prediction heads."""

from __future__ import annotations

from .confidence import (
    AtomConfidenceProjector,
    ConfidenceHead,
    ConfidencePairEmbedder,
    PairConfidenceProjector,
)
from .distogram import DistogramHead
