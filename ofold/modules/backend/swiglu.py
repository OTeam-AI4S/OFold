# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Backend-dispatched SwiGLU feed-forward computation."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor

from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_swiglu = cast(Callable[..., Tensor], oops_kernel("swiglu"))


def swiglu(
    hidden: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    *,
    backend: str,
) -> Tensor:
    r"""Apply a bias-free SwiGLU feed-forward update."""
    supported = ("eager",) if backend == "auto" and hidden.dtype == torch.float64 else ("oops", "eager")
    provider = resolve_tensor_backend(
        backend, tensors=(hidden,), supported=supported, public_default="eager", oops=_oops_swiglu
    )
    if provider == "oops":
        try:
            return _oops_swiglu(hidden, gate_weight=gate_weight, up_weight=up_weight, down_weight=down_weight)
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return F.linear(F.silu(F.linear(hidden, gate_weight)) * F.linear(hidden, up_weight), down_weight)
