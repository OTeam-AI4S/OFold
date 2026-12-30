# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Pairwise distance prediction."""

from __future__ import annotations

from torch import Tensor, nn


class DistogramHead(nn.Module):
    r"""
    Project pair representations and add the transposed distance-bin logits.

    The projection's bias contributes twice. A checkpoint that projects the
    symmetrized pair representation maps its source bias to half this value.

    Examples:
        >>> import torch
        >>> from ofold.modules.head import DistogramHead
        >>> DistogramHead(pair_size=8, num_bins=16)(torch.randn(1, 4, 4, 8)).shape
        torch.Size([1, 4, 4, 16])
    """

    def __init__(self, pair_size: int = 128, num_bins: int = 64, bias: bool = True) -> None:
        super().__init__()
        self.projection = nn.Linear(pair_size, num_bins, bias=bias)

    def forward(self, pair: Tensor) -> Tensor:
        logits = self.projection(pair)
        return logits + logits.transpose(-2, -3)
