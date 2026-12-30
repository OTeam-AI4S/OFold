# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Strict comparisons on computed distances."""

from __future__ import annotations

import torch
from torch import Tensor

from ..modules.backend.metrics import LDDT_THRESHOLDS


def strict_contacts(distances: Tensor, cutoff: float | Tensor) -> Tensor:
    r"""Compare distances with a scalar or broadcast cutoff using PyTorch type promotion."""
    if isinstance(cutoff, Tensor):
        cutoff = cutoff.to(device=distances.device)
    return distances < cutoff


def strict_distance_error_counts(predicted_distance: Tensor, reference_distance: Tensor, contacts: Tensor) -> Tensor:
    r"""Count strict lDDT thresholds satisfied by the computed distance error."""
    error = (predicted_distance - reference_distance).abs()
    counts = torch.zeros_like(error, dtype=torch.int8)
    for threshold in LDDT_THRESHOLDS:
        counts += error < threshold
    return counts.masked_fill(~contacts, 0)
