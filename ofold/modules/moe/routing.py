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

r"""Multimodal mixture-of-experts routing, contexts, and checkpointing."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from threading import local
from typing import Any

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from ...data.molecular import MonomerType
from ...data.tokenization import CLASS_MONOMER
from ..atom import LocalAtomWindowing

MODALITIES: tuple[str, ...] = ("protein", "dna", "rna", "ligand")
PAIR_ROUTING_GROUPS: tuple[str, ...] = (
    "intra_protein",
    "intra_dna",
    "intra_rna",
    "intra_ligand",
    "inter_protein_protein",
    "inter_protein_dna",
    "inter_protein_rna",
    "inter_protein_ligand",
    "inter_dna_dna",
    "inter_dna_rna",
    "inter_dna_ligand",
    "inter_rna_rna",
    "inter_rna_ligand",
    "inter_ligand_ligand",
)
_INTER_PAIR_GROUP_TABLE: tuple[tuple[int, int, int, int], ...] = (
    (4, 5, 6, 7),
    (5, 8, 9, 10),
    (6, 9, 11, 12),
    (7, 10, 12, 13),
)


@dataclass
class MoERouting:
    r"""Active expert-routing decisions across token, pair, atom, and atom-pair axes."""

    token: Tensor
    token_mask: Tensor | None = None
    pair: Tensor | None = None
    pair_mask: Tensor | None = None
    atom: Tensor | None = None
    atom_mask: Tensor | None = None
    atom_pair: Tensor | None = None
    atom_pair_mask: Tensor | None = None
    collect_stats: bool = True


moe_routing_context: ContextVar[MoERouting | None] = ContextVar("ofold_moe_routing", default=None)
# Dynamo can guard thread-local flags when a compiled module runs inside moe_checkpoint.
_CHECKPOINT = local()


@contextmanager
def restore_moe_routing(context: MoERouting) -> Iterator[MoERouting]:
    r"""Bind or restore ``context`` as the active thread-local MoE routing state."""
    handle = moe_routing_context.set(context)
    try:
        yield context
    finally:
        moe_routing_context.reset(handle)


def token_modalities_from_classes(token_ids: Tensor) -> Tensor:
    r"""
    Map canonical token vocabulary indices ``[..., N]`` to modality IDs in ``0..3``.

    The modality IDs are ``0 = protein``, ``1 = dna``, ``2 = rna``, and
    ``3 = ligand`` (including ions, glycans, and non-polymers).
    """
    categories = torch.tensor(CLASS_MONOMER, device=token_ids.device)[token_ids]
    modalities = torch.full_like(token_ids, 3)
    modalities = torch.where(categories == MonomerType.PROTEIN, 0, modalities)
    modalities = torch.where(categories == MonomerType.DNA, 1, modalities)
    modalities = torch.where(categories == MonomerType.RNA, 2, modalities)
    return modalities


def build_pair_routing(
    token_modalities: Tensor,
    chain_index: Tensor,
    token_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    r"""
    Classify ordered token pairs into 4 intra-chain and 10 inter-chain modality groups.

    Args:
        token_modalities: Token modality IDs in ``0..3`` with shape ``[..., N]``.
        chain_index: Molecular-instance chain IDs with shape ``[..., N]``.
        token_mask: Optional valid-token boolean mask with shape ``[..., N]``.

    Returns:
        ``(pair_groups, pair_mask)`` with shape ``[..., N, N]`` and group IDs in ``0..13``.
    """
    valid = None if token_mask is None else token_mask.bool()
    safe_tokens = token_modalities.long()
    if valid is not None:
        safe_tokens = torch.where(valid, safe_tokens, 0)
    safe_tokens = safe_tokens.clamp(0, len(MODALITIES) - 1)
    matrix = torch.tensor(_INTER_PAIR_GROUP_TABLE, device=safe_tokens.device, dtype=safe_tokens.dtype)
    left, right = safe_tokens.unsqueeze(-1), safe_tokens.unsqueeze(-2)
    same_chain = chain_index.unsqueeze(-1) == chain_index.unsqueeze(-2)
    pair_groups = torch.where(same_chain, left, matrix[left, right])
    pair_mask = None if valid is None else (valid.unsqueeze(-1) & valid.unsqueeze(-2))
    return pair_groups, pair_mask


def build_atom_window_routing(
    token_modalities: Tensor,
    chain_index: Tensor,
    token_mask: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor,
    *,
    query_size: int,
    key_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""
    Build local atom-window and atom-pair routing metadata from token-level modalities.

    Returns:
        ``(atom_groups, atom_window_mask, atom_pair_groups, atom_pair_mask)`` aligned
        to ``LocalAtomWindowing(query_size, key_size)``.
    """
    valid_tokens = token_mask.bool()
    safe_tokens = torch.where(valid_tokens, token_modalities.long(), 0).clamp(0, len(MODALITIES) - 1)
    atom_index = atom_to_token.long()
    atom_type = safe_tokens.gather(-1, atom_index)
    atom_chain = chain_index.gather(-1, atom_index)
    atom_valid = atom_mask.bool() & valid_tokens.gather(-1, atom_index)
    window = LocalAtomWindowing(query_size, key_size).window_info(atom_valid)
    query_type, key_type = window.gather(atom_type.unsqueeze(-1))
    query_chain, key_chain = window.gather(atom_chain.unsqueeze(-1))
    query_type = query_type.squeeze(-1).clamp(0, len(MODALITIES) - 1)
    key_type = key_type.squeeze(-1).clamp(0, len(MODALITIES) - 1)
    matrix = torch.tensor(_INTER_PAIR_GROUP_TABLE, device=safe_tokens.device, dtype=query_type.dtype)
    same_atom_chain = query_chain.squeeze(-1).unsqueeze(-1) == key_chain.squeeze(-1).unsqueeze(-2)
    atom_pair = torch.where(
        same_atom_chain,
        query_type.unsqueeze(-1),
        matrix[query_type.unsqueeze(-1), key_type.unsqueeze(-2)],
    )
    query_valid, _ = window.gather(atom_valid.unsqueeze(-1))
    return (
        query_type.reshape(-1, query_size),
        query_valid.squeeze(-1).reshape(-1, query_size).bool(),
        atom_pair,
        window.attention_mask,
    )


@contextmanager
def multimodal_moe_routing(
    *,
    token_ids: Tensor | None = None,
    token_modalities: Tensor | None = None,
    token_mask: Tensor,
    chain_index: Tensor,
    atom_to_token: Tensor | None = None,
    atom_mask: Tensor | None = None,
    query_size: int | None = None,
    key_size: int | None = None,
    collect_stats: bool = True,
) -> Iterator[MoERouting]:
    r"""Compute and bind multimodal token, pair, and optional local-atom MoE routing."""
    if token_modalities is None:
        if token_ids is None:
            raise ValueError("either token_ids or token_modalities must be provided")
        token = token_modalities_from_classes(token_ids)
    else:
        token = token_modalities
    valid_tokens = token_mask.bool()
    pair, pair_mask = build_pair_routing(token, chain_index, valid_tokens)
    atom: Tensor | None = None
    atom_window_mask: Tensor | None = None
    atom_pair: Tensor | None = None
    atom_pair_mask: Tensor | None = None
    if atom_to_token is not None and atom_mask is not None and query_size is not None and key_size is not None:
        atom, atom_window_mask, atom_pair, atom_pair_mask = build_atom_window_routing(
            token,
            chain_index,
            valid_tokens,
            atom_to_token,
            atom_mask,
            query_size=query_size,
            key_size=key_size,
        )
    context = MoERouting(
        token=token,
        token_mask=valid_tokens,
        pair=pair,
        pair_mask=pair_mask,
        atom=atom,
        atom_mask=atom_window_mask,
        atom_pair=atom_pair,
        atom_pair_mask=atom_pair_mask,
        collect_stats=collect_stats,
    )
    with restore_moe_routing(context):
        yield context


def moe_checkpoint(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    r"""Run non-reentrant gradient checkpointing while suppressing duplicate routing stats on replay."""
    context = moe_routing_context.get()
    replay = False

    def run(*inputs: Any, **options: Any) -> Any:
        if not replay:
            return function(*inputs, **options)
        # A retained graph can replay repeatedly, each time in a different routing scope.
        handle = moe_routing_context.set(None if context is None else replace(context, collect_stats=False))
        previous = getattr(_CHECKPOINT, "replaying", False)
        _CHECKPOINT.replaying = True
        try:
            return function(*inputs, **options)
        finally:
            _CHECKPOINT.replaying = previous
            moe_routing_context.reset(handle)

    result = checkpoint(run, *args, use_reentrant=False, **kwargs)
    replay = True
    return result
