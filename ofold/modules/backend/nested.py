# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Metadata-preserving NestedTensor construction helpers."""

from __future__ import annotations

from collections.abc import Iterable

from danling.tensors import NestedTensor
from torch import Tensor


def nested_like(
    reference: NestedTensor,
    values: Iterable[Tensor],
    *,
    ragged_dims: tuple[int, ...] | None = None,
    batch_first: bool | None = None,
) -> NestedTensor:
    r"""
    Build a ``NestedTensor`` preserving ``(batch_first, padding_value, mask_value)`` from ``reference``.

    Args:
        reference: Source ``NestedTensor`` supplying batch layout and padding/mask metadata.
        values: Per-sample element tensors.
        ragged_dims: Optional ragged element axes; defaults to ``reference.ragged_dims``.
        batch_first: Optional batch-axis placement override; defaults to ``reference.batch_first``.

    Returns:
        A ``NestedTensor`` carrying ``values`` and ``reference``'s metadata.
    """
    elements = values if isinstance(values, (list, tuple)) else list(values)
    return NestedTensor(
        elements,
        ragged_dims=reference.ragged_dims if ragged_dims is None else ragged_dims,
        batch_first=reference.batch_first if batch_first is None else batch_first,
        padding_value=reference.padding_value,
        mask_value=reference.mask_value,
    )
