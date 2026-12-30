# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behaviour of ofold.modules.head.distogram: symmetric pairwise distance-bin logits."""

from __future__ import annotations

import pytest
import torch

from ofold.modules.head.distogram import DistogramHead

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestDistogramHead:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("bias", [False, True])
    def test_symmetric_logits_and_gradients(self, dtype: torch.dtype, bias: bool) -> None:
        torch.manual_seed(1016)
        head = DistogramHead(pair_size=6, num_bins=4, bias=bias).to(dtype=dtype)
        pair = torch.randn(2, 5, 5, 6, dtype=dtype, requires_grad=True)

        logits = head(pair)
        assert logits.shape == (2, 5, 5, 4) and logits.dtype == dtype
        torch.testing.assert_close(logits, logits.transpose(-2, -3))

        if bias:
            assert head.projection.bias is not None
            zero_logits = head(torch.zeros_like(pair))
            torch.testing.assert_close(zero_logits, (2 * head.projection.bias).expand_as(zero_logits))

        logits.float().square().sum().backward()
        assert pair.grad is not None and torch.isfinite(pair.grad).all()
