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

r"""Multimodal mixture-of-experts transitions, routing, and load-balancing primitives."""

from __future__ import annotations

from .config import MoEActivation, MoEConfig, MoERoutingKind
from .experts import (
    MoEExpert,
    MoEExperts,
    clear_moe_pending_counts,
    enable_moe_gradient_checkpointing,
    update_moe_after_optimizer_step,
)
from .routing import (
    MODALITIES,
    PAIR_ROUTING_GROUPS,
    MoERouting,
    build_atom_window_routing,
    build_pair_routing,
    moe_checkpoint,
    moe_routing_context,
    multimodal_moe_routing,
    restore_moe_routing,
    token_modalities_from_classes,
)
from .transitions import MoEAtomPair, MoETransition
