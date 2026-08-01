# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Mixture-of-experts transition and atom-pair modules."""

from __future__ import annotations

from typing import Any, cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from .config import MoEConfig, MoERoutingKind
from .experts import MoEExperts
from .routing import MODALITIES, PAIR_ROUTING_GROUPS, moe_routing_context


class MoETransition(nn.Module):
    r"""Normalized or conditioned transition whose feed-forward core uses routed [`MoEExperts`][]."""

    def __init__(
        self,
        dense: nn.Module,
        config: MoEConfig,
        kind: MoERoutingKind | str = "token",
    ) -> None:
        super().__init__()
        if kind not in {"token", "pair", "atom"}:
            raise ValueError(f"Unsupported MoE transition routing kind: {kind!r}")
        self.kind = kind
        dense_any = cast(Any, dense)
        self.conditioned = hasattr(dense, "conditioned_norm")
        if self.conditioned:
            self.conditioned_norm = dense_any.conditioned_norm
            self.conditioning_gate_projection = dense_any.conditioning_gate_projection
        else:
            self.input_norm = dense_any.input_norm
        projection = dense_any.feed_forward.gate_projection
        groups = len(PAIR_ROUTING_GROUPS) if kind == "pair" else len(MODALITIES)
        self.feed_forward = MoEExperts(
            projection.in_features,
            projection.out_features,
            config,
            groups,
            "swiglu",
            backend=dense_any.feed_forward.backend,
        )

    def forward(
        self,
        hidden: Tensor,
        conditioning: Tensor | None = None,
        *,
        routing: Any | None = None,
        expert_weights: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        r"""Apply the transition with explicit routing or the active eager routing context."""
        if routing is None:
            routing = moe_routing_context.get()
        if routing is None:
            raise RuntimeError("MoETransition requires an active MoE routing context or explicit `routing`")
        raw_groups = getattr(routing, self.kind, None)
        if raw_groups is None:
            raise RuntimeError(f"Active MoE routing context does not define {self.kind!r} groups")
        raw_mask = getattr(routing, f"{self.kind}_mask", None)
        collect_stats = bool(getattr(routing, "collect_stats", True))
        dimensions = 2 if self.kind == "pair" else 1
        shape = hidden.shape[:-1]
        groups = _broadcast(raw_groups, shape, dimensions)
        mask = None if raw_mask is None else _broadcast(raw_mask, shape, dimensions).bool()
        incoming = hidden.dtype

        fixed_routes = torch.compiler.is_compiling() or (hidden.is_cuda and torch.cuda.is_current_stream_capturing())
        chunk_size = self.feed_forward.inference_position_chunk_size
        if (
            not self.conditioned
            and not self.training
            and not self.feed_forward.training
            and not torch.is_grad_enabled()
            and not fixed_routes
            and not isinstance(hidden, NestedTensor)
            and chunk_size is not None
            and hidden[..., 0].numel() > chunk_size
        ):
            flat_hidden = hidden.reshape(-1, hidden.shape[-1])
            flat_groups = groups.reshape(-1)
            flat_valid = None if mask is None else mask.reshape(-1)
            output = torch.empty_like(flat_hidden)
            for start in range(0, flat_hidden.shape[0], chunk_size):
                page = slice(start, start + chunk_size)
                chunk_hidden = flat_hidden[page]
                chunk_valid = None if flat_valid is None else flat_valid[page]
                if chunk_valid is not None:
                    chunk_hidden = torch.where(chunk_valid[:, None], chunk_hidden, 0)
                chunk_hidden = self.input_norm(chunk_hidden)
                chunk_out = self.feed_forward(
                    chunk_hidden,
                    flat_groups[page],
                    chunk_valid,
                    collect_stats=False,
                    expert_weights=expert_weights,
                )
                output[page] = chunk_out if chunk_out.dtype == incoming else chunk_out.to(incoming)
            return output.reshape(hidden.shape)

        if mask is not None and not isinstance(hidden, NestedTensor):
            hidden = torch.where(mask.unsqueeze(-1), hidden, 0)
            if conditioning is not None:
                conditioning = torch.where(mask.unsqueeze(-1), conditioning, 0)
        if self.conditioned:
            if conditioning is None:
                raise ValueError("Conditioned MoETransition requires `conditioning`")
            hidden = self.conditioned_norm(hidden, conditioning)
        else:
            hidden = self.input_norm(hidden)
        output = self.feed_forward(
            hidden,
            groups,
            mask,
            collect_stats=collect_stats,
            expert_weights=expert_weights,
        )
        if self.conditioned:
            output = output * torch.sigmoid(self.conditioning_gate_projection(conditioning))
        return output if output.dtype == incoming else output.to(incoming)


class MoEAtomPair(nn.Module):
    r"""Routed three-layer ReLU updates for local atom pairs across 14 modality-pair groups."""

    def __init__(self, dense: nn.Module, config: MoEConfig) -> None:
        super().__init__()
        projection = cast(Any, dense).input_projection
        self.feed_forward = MoEExperts(
            projection.in_features,
            projection.out_features,
            config,
            len(PAIR_ROUTING_GROUPS),
            "relu",
        )

    def forward(
        self,
        hidden: Tensor,
        *,
        routing: Any | None = None,
        expert_weights: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        r"""Update atom-pair representations with explicit routing or the active eager routing context."""
        if routing is None:
            routing = moe_routing_context.get()
        raw_groups = getattr(routing, "atom_pair", None)
        if raw_groups is None:
            raise RuntimeError("MoEAtomPair requires an active MoE routing context with `atom_pair` groups")
        shape = hidden.shape[:-1]
        groups = _broadcast(raw_groups, shape, 3)
        raw_mask = getattr(routing, "atom_pair_mask", None)
        mask = None if raw_mask is None else _broadcast(raw_mask, shape, 3)
        collect_stats = bool(getattr(routing, "collect_stats", True))
        return self.feed_forward(
            hidden,
            groups,
            mask,
            collect_stats=collect_stats,
            expert_weights=expert_weights,
        )


def _broadcast(value: Tensor, shape: torch.Size, dimensions: int) -> Tensor:
    prefix = value.shape[:-dimensions]
    return value.reshape(*prefix, *((1,) * (len(shape) - value.ndim)), *value.shape[-dimensions:]).expand(shape)
