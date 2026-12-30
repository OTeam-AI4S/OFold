# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Backend-dispatched categorical MSA projection."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch.nn.functional as F
from torch import Tensor

from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_categorical_msa_projection = cast(Callable[..., Tensor], oops_kernel("categorical_msa_projection"))


def categorical_msa_projection(
    tokens: Tensor,
    continuous_features: Tensor,
    weight: Tensor,
    *,
    backend: str,
) -> Tensor:
    r"""
    Project categorical MSA tokens and two continuous features without materializing one-hot vectors.

    Args:
        tokens: MSA token indices with shape ``[..., M, N]``.
        continuous_features: Continuous MSA features with shape ``[..., M, N, 2]``.
        weight: Packed projection weight with shape ``[C, V + 2]``.
        backend: Operator provider; see [ofold.modules.backend][].

    Returns:
        Projected MSA features with shape ``[..., M, N, C]``.
    """
    expected_continuous_shape = (*tokens.shape, 2)
    if continuous_features.shape != expected_continuous_shape:
        raise ValueError(
            f"continuous_features must have shape {expected_continuous_shape}; "
            f"got {tuple(continuous_features.shape)}"
        )

    resolved = resolve_tensor_backend(
        backend,
        tensors=(tokens, continuous_features, weight),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_categorical_msa_projection,
    )
    if resolved == "oops":
        try:
            return _oops_categorical_msa_projection(tokens, continuous_features, weight)
        except OOpsUnsupportedError:
            if backend != "auto":
                raise

    continuous_projection = F.linear(
        continuous_features,
        weight[:, -2:],
    )
    categorical_table = weight[:, :-2].to(dtype=continuous_projection.dtype).T
    categorical_projection = F.embedding(tokens, categorical_table)
    return categorical_projection + continuous_projection
