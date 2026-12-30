# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behaviour of ofold.modules.embedding.fourier: frozen periodic Fourier feature embeddings."""

from __future__ import annotations

import pytest
import torch

from ofold.modules.embedding.fourier import FrozenFourierEmbedding

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestFrozenFourierEmbedding:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_bounded_features_and_gradients(self, dtype: torch.dtype) -> None:
        embedding = FrozenFourierEmbedding(6).to(dtype=dtype)
        assert not embedding.projection.weight.requires_grad
        assert not embedding.projection.bias.requires_grad

        times = torch.linspace(-1.0, 2.0, 4, dtype=dtype, requires_grad=True)
        output = embedding(times)
        assert output.shape == (4, 6) and output.dtype == dtype
        assert bool((output.abs() <= 1.0).all())

        grad = torch.autograd.grad(output.float().sum(), times)[0]
        assert torch.isfinite(grad).all()
