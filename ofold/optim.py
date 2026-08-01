# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Muon for hidden matrices and AdamW for other parameters."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.adamw import adamw


class MuonAdamW(Optimizer):
    r"""Update 2D/packed-3D hidden matrices with Muon, and the remainder with AdamW.

    Mark a parameter group ``use_muon=False`` to select AdamW even for a matrix.
    Muon uses five Newton–Schulz iterations and independent expert matrices.
    """

    def __init__(
        self,
        params: Iterable[Any],
        *,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
    ) -> None:
        defaults = {"lr": lr, "weight_decay": weight_decay, "momentum": momentum, "betas": betas, "use_muon": True}
        super().__init__(params, defaults)

    @staticmethod
    def _validate_group(group: dict[str, Any]) -> None:
        def valid_number(value: Any, *, upper: float | None = None) -> bool:
            return (
                isinstance(value, (float, int))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value >= 0
                and (upper is None or value < upper)
            )

        if not valid_number(group["lr"]) or not valid_number(group["weight_decay"]):
            raise ValueError("MuonAdamW learning rate and weight decay must be finite and nonnegative")
        if not valid_number(group["momentum"], upper=1):
            raise ValueError("MuonAdamW momentum must be finite and in [0, 1)")
        betas = group["betas"]
        if (
            not isinstance(betas, (tuple, list))
            or len(betas) != 2
            or not all(valid_number(value, upper=1) for value in betas)
        ):
            raise ValueError("MuonAdamW betas must be two finite values in [0, 1)")
        if type(group["use_muon"]) is not bool:
            raise ValueError("MuonAdamW use_muon must be a boolean")

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        self._validate_group({**self.defaults, **param_group})
        super().add_param_group(param_group)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            self._validate_group(group)
        for group in self.param_groups:
            matrices: dict[tuple[int, ...], list[Tensor]] = defaultdict(list)
            adamw_params: list[Tensor] = []
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("MuonAdamW does not support sparse gradients")
                if group["use_muon"] and param.ndim in (2, 3):
                    matrices[tuple(param.shape)].append(param)
                else:
                    adamw_params.append(param)
            for shape, params in matrices.items():
                chunk = 32 if len(shape) == 2 else 1
                for start in range(0, len(params), chunk):
                    self._step_matrices(params[start : start + chunk], group)
            if adamw_params:
                self._step_adamw(adamw_params, group)
        return loss

    def _step_matrices(self, params: list[Tensor], group: dict[str, Any]) -> None:
        buffers = []
        for param in params:
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(param)
            buffers.append(state["momentum_buffer"])
        grads = [p.grad for p in params]
        momentum = group["momentum"]
        torch._foreach_lerp_(buffers, grads, 1 - momentum)
        updates = torch._foreach_lerp(grads, buffers, momentum)
        packed = params[0].ndim == 3
        x = updates[0] if packed else torch.stack(updates)
        x = x.bfloat16() if x.is_cuda else x
        transpose = x.shape[-2] > x.shape[-1]
        if transpose:
            x = x.mT
        x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
        for _ in range(5):
            gram = x @ x.mT
            x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315), x, beta=3.4445)
        if transpose:
            x = x.mT
        rate = group["lr"]
        scale = 0.2 * math.sqrt(max(x.shape[-2:]))
        torch._foreach_mul_(params, 1 - rate * group["weight_decay"])
        torch._foreach_add_(params, [x] if packed else list(x.unbind()), alpha=-rate * scale)

    def _step_adamw(self, params: list[Tensor], group: dict[str, Any]) -> None:
        for param in params:
            state = self.state[param]
            if not state:
                state["step"] = torch.zeros((), device="cpu")
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
        states = [self.state[p] for p in params]
        beta1, beta2 = group["betas"]
        adamw(
            params,
            [p.grad for p in params],
            [s["exp_avg"] for s in states],
            [s["exp_avg_sq"] for s in states],
            [],
            [s["step"] for s in states],
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            beta1=beta1,
            beta2=beta2,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
        )
