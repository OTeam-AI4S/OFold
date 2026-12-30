# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
