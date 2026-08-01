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

r"""Configuration and public routing types for mixture-of-experts modules."""

from __future__ import annotations

from typing import Literal

from chanfig import Config

from ...errors import RequestRef, fail

MoEActivation = Literal["swiglu", "relu"]
MoERoutingKind = Literal["token", "pair", "atom"]


class MoEConfig(Config):
    r"""
    Configure multimodal routed experts and modality-floor load balancing.

    Attributes:
        num_experts: Number of routed experts per layer.
        top_k: Number of routed experts selected per position.
        hidden_divisor: Divisor applied to the dense hidden width for each expert.
        routed_scale: Multiplicative scale applied to the combined routed expert output.
        bias_update_rate: Sign-feedback learning rate for ``global_routing_bias``.
        floor_ema_beta: Exponential moving-average decay for per-modality expert loads.
        floor_min_effective_experts: Minimum effective expert count targeted per modality.
        floor_update_rate: Update step size for modality-specific ``routing_bias``.
        floor_bias_decay: L2-like decay applied to modality-specific ``routing_bias``.
        floor_max_bias: Maximum absolute magnitude of modality-specific ``routing_bias``.
        floor_min_positions: Minimum observed positions before updating a modality's bias.
    """

    num_experts: int = 64
    top_k: int = 7
    hidden_divisor: int = 8
    routed_scale: float = 1.0
    bias_update_rate: float = 0.001
    floor_ema_beta: float = 0.9
    floor_min_effective_experts: float = 12.0
    floor_update_rate: float = 0.0001
    floor_bias_decay: float = 0.01
    floor_max_bias: float = 0.05
    floor_min_positions: int = 128

    def validate(self) -> None:
        super().validate()
        if self.num_experts < 1:
            fail("value_invalid", RequestRef("num_experts", str(self.num_experts)), minimum=1)
        if self.top_k < 1 or self.top_k > self.num_experts:
            fail("value_invalid", RequestRef("top_k", str(self.top_k)), maximum=self.num_experts)
        if self.hidden_divisor < 1:
            fail("value_invalid", RequestRef("hidden_divisor", str(self.hidden_divisor)), minimum=1)
        if self.routed_scale < 0.0:
            fail("value_invalid", RequestRef("routed_scale", str(self.routed_scale)), minimum=0.0)
        if self.bias_update_rate < 0.0:
            fail("value_invalid", RequestRef("bias_update_rate", str(self.bias_update_rate)), minimum=0.0)
        if not (0.0 <= self.floor_ema_beta < 1.0):
            fail("value_invalid", RequestRef("floor_ema_beta", str(self.floor_ema_beta)))
        if self.floor_min_effective_experts <= 0.0:
            fail(
                "value_invalid",
                RequestRef("floor_min_effective_experts", str(self.floor_min_effective_experts)),
            )
        if self.floor_update_rate < 0.0:
            fail("value_invalid", RequestRef("floor_update_rate", str(self.floor_update_rate)), minimum=0.0)
        if not (0.0 <= self.floor_bias_decay < 1.0):
            fail("value_invalid", RequestRef("floor_bias_decay", str(self.floor_bias_decay)))
        if self.floor_max_bias <= 0.0:
            fail("value_invalid", RequestRef("floor_max_bias", str(self.floor_max_bias)))
        if self.floor_min_positions < 1:
            fail("value_invalid", RequestRef("floor_min_positions", str(self.floor_min_positions)), minimum=1)
