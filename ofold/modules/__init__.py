# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Shared mathematical modules."""

from __future__ import annotations

from .attention import GatedMultiheadAttentionProjection, MultiheadAttention, MultiheadAttentionProjection
from .batch import nested_like
from .dropout import StructuredDropout
from .feed_forward import FeedForward, SwiGluFeedForward
from .geometry import (
    atom37_to_torsion_angles,
    dihedral_angle,
    frames_to_atom14_positions,
    rotation_from_two_vectors,
    torsion_angles_to_frames,
    uniform_random_rotation,
    virtual_beta_carbon,
    weighted_rigid_align,
)
from .moe import (
    MODALITIES,
    PAIR_ROUTING_GROUPS,
    MoEAtomPair,
    MoEConfig,
    MoEExpert,
    MoEExperts,
    MoERouting,
    MoETransition,
    build_atom_window_routing,
    build_pair_routing,
    clear_moe_pending_counts,
    enable_moe_gradient_checkpointing,
    moe_checkpoint,
    moe_routing_context,
    multimodal_moe_routing,
    restore_moe_routing,
    token_modalities_from_classes,
    update_moe_after_optimizer_step,
)
from .transition import ConditionedTransition, FeedForwardTransition, Transition
