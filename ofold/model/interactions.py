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
# <https://ofold.valtech.ai/about/license-faq/>.

r"""
Learned ``SITE`` and ``CONTACT`` trunk interaction conditioning for OFold (schema v1).

Interaction conditioning injects three binary token-pair channels
``(SITE_forward, SITE_transpose, CONTACT_symmetric)`` into the trunk initial pair
representation before recycling via two independent, zero-initialized, bias-free
linear projections (``interaction_site`` and ``interaction_contact``):

* ``SITE`` expresses directional interface membership: a polymer residue (all tokens
  of one chemical polymer component) or a named non-polymer heavy-atom token on one
  physical chain instance is within ``threshold`` (``4.5 Å``) of any heavy atom on a
  distinct partner physical chain instance.
* ``CONTACT`` expresses an unordered heavy-atom contact (``<= 4.5 Å``) between two
  distinct tokens in the token layout.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from numpy.typing import NDArray
from torch import Tensor

from ..data.molecular import AtomSite, ComponentRef, EntityType, MolecularSystem
from ..data.structure import Structure
from ..data.tokenization import TokenLayout
from ..data.validation import pointer_to_index
from ..errors import RequestRef, fail
from ..provenance import known
from .config import OFoldInteractionConfig
from .layout import OFOLD_LAYOUT, token_layout
from .preparation import SlotMap

INTERACTION_CHANNELS: tuple[str, str, str] = ("SITE_forward", "SITE_transpose", "CONTACT_symmetric")
INTERACTION_MODES: tuple[str, str, str, str] = ("none", "single_source", "random_site", "contact")


def _validate_target(target: object, ref: RequestRef) -> ComponentRef | AtomSite:
    if isinstance(target, AtomSite):
        if not isinstance(target.instance, str) or not target.instance:
            fail("value_invalid", ref, reason="instance must be a nonempty string")
        _nonnegative_int(target.component, RequestRef(f"{ref.argument}.component", str(target.component)), "component")
        if not isinstance(target.atom, str) or not target.atom:
            fail(
                "value_invalid",
                RequestRef(f"{ref.argument}.atom", str(target.atom)),
                reason="atom must be a nonempty string",
            )
        return target
    if isinstance(target, ComponentRef):
        if not isinstance(target.instance, str) or not target.instance:
            fail("value_invalid", ref, reason="instance must be a nonempty string")
        _nonnegative_int(target.component, RequestRef(f"{ref.argument}.component", str(target.component)), "component")
        return target
    fail("value_invalid", ref, reason="expected ComponentRef or AtomSite")


def _target_to_dict(target: ComponentRef | AtomSite) -> dict[str, Any]:
    if isinstance(target, AtomSite):
        return {"instance": target.instance, "component": target.component, "atom": target.atom}
    return {"instance": target.instance, "component": target.component}


@dataclass(frozen=True, slots=True)
class SiteConstraint:
    r"""
    Directional ``SITE`` obligation from a 0-based residue or ligand atom token to a partner chain instance.

    Attributes:
        source: Polymer residue (``ComponentRef(instance, component)``) or named ligand heavy atom
            (``AtomSite(instance, component, atom)``), using 0-based component indices.
        partner: Partner physical chain instance name (for example ``"B"``).
    """

    source: ComponentRef | AtomSite
    partner: str

    def __post_init__(self) -> None:
        source = _validate_target(self.source, RequestRef("SiteConstraint.source", str(self.source)))
        if not isinstance(self.partner, str) or not self.partner:
            fail(
                "value_invalid",
                RequestRef("SiteConstraint.partner", str(self.partner)),
                reason="partner must be a nonempty instance name",
            )
        object.__setattr__(self, "source", source)

    def to_dict(self) -> dict[str, Any]:
        return {"source": _target_to_dict(self.source), "partner": self.partner}


@dataclass(frozen=True, slots=True)
class TokenContactConstraint:
    r"""
    Symmetric ``CONTACT`` obligation between two distinct tokens using 0-based native references.

    Attributes:
        first: First endpoint (``ComponentRef`` for single-token residues, ``AtomSite`` for atom tokens).
        second: Second endpoint (``ComponentRef`` for single-token residues, ``AtomSite`` for atom tokens).
    """

    first: ComponentRef | AtomSite
    second: ComponentRef | AtomSite

    def __post_init__(self) -> None:
        first = _validate_target(self.first, RequestRef("TokenContactConstraint.first", str(self.first)))
        second = _validate_target(self.second, RequestRef("TokenContactConstraint.second", str(self.second)))
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)

    def to_dict(self) -> dict[str, Any]:
        return {"first": _target_to_dict(self.first), "second": _target_to_dict(self.second)}


@dataclass(frozen=True, slots=True)
class InteractionConstraints:
    r"""
    Collection of ``SITE`` and ``CONTACT`` obligations for trunk pair conditioning.

    Attributes:
        sites: Directional residue/ligand-atom -> partner-chain obligations.
        contacts: Symmetric token-pair contact obligations.
        schema_version: Interaction conditioning schema version (``1``).
    """

    sites: tuple[SiteConstraint, ...] = ()
    contacts: tuple[TokenContactConstraint, ...] = ()
    schema_version: int = 1

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != 1
        ):
            fail(
                "value_invalid",
                RequestRef("InteractionConstraints.schema_version", str(self.schema_version)),
                reason="unsupported interaction_constraints schema_version; expected 1",
            )
        sites = tuple(self.sites)
        contacts = tuple(self.contacts)
        for index, site in enumerate(sites):
            if not isinstance(site, SiteConstraint):
                fail("value_invalid", RequestRef(f"sites[{index}]", str(site)), reason="expected SiteConstraint")
        for index, contact in enumerate(contacts):
            if not isinstance(contact, TokenContactConstraint):
                fail(
                    "value_invalid",
                    RequestRef(f"contacts[{index}]", str(contact)),
                    reason="expected TokenContactConstraint",
                )
        object.__setattr__(self, "sites", sites)
        object.__setattr__(self, "contacts", contacts)

    @property
    def is_empty(self) -> bool:
        r"""Whether neither ``SITE`` nor ``CONTACT`` obligations are present."""
        return not self.sites and not self.contacts

    def __bool__(self) -> bool:
        return not self.is_empty

    def __add__(self, other: InteractionConstraints) -> InteractionConstraints:
        if not isinstance(other, InteractionConstraints):
            return NotImplemented
        return InteractionConstraints(
            sites=self.sites + other.sites,
            contacts=self.contacts + other.contacts,
            schema_version=self.schema_version,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sites": [site.to_dict() for site in self.sites],
            "contacts": [contact.to_dict() for contact in self.contacts],
        }


@dataclass(frozen=True, slots=True)
class ResolvedSiteObligation:
    r"""One deduplicated ``SITE`` obligation resolved onto a system and token layout."""

    key: str
    source_instance: int
    partner_instance: int
    source_component: int
    source_atom: str | None
    source_tokens: tuple[int, ...]
    partner_tokens: tuple[int, ...]
    source_atoms: tuple[int, ...]
    partner_atoms: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ResolvedContactObligation:
    r"""One deduplicated ``CONTACT`` obligation resolved onto two distinct tokens."""

    key: str
    token_i: int
    token_j: int
    atoms_i: tuple[int, ...]
    atoms_j: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ResolvedInteractions:
    r"""
    Resolved ``(N, N, 3)`` interaction pair tensor and canonical sparse obligations.

    Attributes:
        pair: Float tensor with shape ``(N, N, 3)`` and channels
            ``[SITE_forward, SITE_transpose, CONTACT_symmetric]``.
        sites: Deduplicated ``SITE`` obligations in first-seen order.
        contacts: Deduplicated ``CONTACT`` obligations in first-seen order.
        mode: Conditioning mode (``"none"``, ``"inference"``, ``"single_source"``,
            ``"random_site"``, or ``"contact"``).
        diagnostics: Counts and drop diagnostics.
    """

    pair: Tensor
    sites: tuple[ResolvedSiteObligation, ...] = ()
    contacts: tuple[ResolvedContactObligation, ...] = ()
    mode: str = "none"
    diagnostics: Mapping[str, Any] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.diagnostics, Mapping):
            object.__setattr__(self, "diagnostics", {})


@dataclass(frozen=True, slots=True)
class InteractionObligationEvaluation:
    r"""Evaluation of one ``SITE`` or ``CONTACT`` obligation against a structure at ``<= threshold``."""

    kind: str
    index: int
    key: str
    threshold: float
    distance: float | None
    violation: float | None
    satisfied: bool

    @property
    def available(self) -> bool:
        return self.distance is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "index": self.index,
            "key": self.key,
            "threshold": self.threshold,
            "distance": self.distance,
            "violation": self.violation,
            "satisfied": self.satisfied,
        }


@dataclass(frozen=True, slots=True)
class InteractionConstraintReport:
    r"""Per-obligation minimum heavy-atom distances and satisfaction summary."""

    threshold: float
    sites: tuple[InteractionObligationEvaluation, ...]
    contacts: tuple[InteractionObligationEvaluation, ...]

    @property
    def all_obligations(self) -> tuple[InteractionObligationEvaluation, ...]:
        return self.sites + self.contacts

    @property
    def summary(self) -> dict[str, Any]:
        def _stats(items: Sequence[InteractionObligationEvaluation]) -> dict[str, Any]:
            total = len(items)
            satisfied = sum(item.satisfied for item in items)
            missing = sum(not item.available for item in items)
            violated = total - satisfied - missing
            available = total - missing
            return {
                "total": total,
                "satisfied": satisfied,
                "violated": violated,
                "missing": missing,
                "satisfaction_rate": (satisfied / available) if available > 0 else None,
            }

        return {
            "threshold": self.threshold,
            "sites": _stats(self.sites),
            "contacts": _stats(self.contacts),
            "overall": _stats(self.all_obligations),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "sites": [item.to_dict() for item in self.sites],
            "contacts": [item.to_dict() for item in self.contacts],
            "summary": self.summary,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)


def empty_interaction_pair(
    num_tokens: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    r"""Return an all-zero ``(N, N, 3)`` interaction pair feature tensor."""
    if num_tokens < 0:
        fail("value_invalid", RequestRef("num_tokens", str(num_tokens)), reason="num_tokens cannot be negative")
    return torch.zeros((num_tokens, num_tokens, len(INTERACTION_CHANNELS)), device=device, dtype=dtype)


def load_interaction_constraints(
    source: InteractionConstraints | str | PathLike[str] | Mapping[str, Any] | None,
) -> InteractionConstraints:
    r"""
    Load ``SITE`` and ``CONTACT`` interaction constraints from a JSON file, mapping, or typed value.

    Accepts ``{"sites": [...], "contacts": [...]}`` directly or wrapped inside
    ``{"interaction_constraints": {...}}`` (with optional external/native job metadata).
    """
    if source is None:
        return InteractionConstraints()
    if isinstance(source, InteractionConstraints):
        return source
    if isinstance(source, str | PathLike):
        location = Path(source).expanduser()
        try:
            data = json.loads(location.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            fail(
                "value_invalid",
                RequestRef("interaction_constraints", str(location)),
                reason=f"invalid interaction_constraints file: {error}",
            )
    elif isinstance(source, Mapping):
        data = source
    else:
        fail(
            "value_invalid",
            RequestRef("interaction_constraints", str(source)),
            reason="expected an InteractionConstraints value, file path, or JSON object",
        )

    ref = RequestRef("interaction_constraints", str(data))
    if not isinstance(data, Mapping):
        fail("value_invalid", ref, reason="interaction_constraints must be a JSON object")

    if "exclusions" in data:
        fail(
            "value_invalid",
            RequestRef("interaction_constraints.exclusions", str(data["exclusions"])),
            reason="interaction_constraints exclusions are unsupported in schema v1",
        )
    allowed_top = {"sites", "contacts", "schema_version"}
    unknown = set(data) - allowed_top
    if unknown:
        fail("value_invalid", ref, reason=f"unsupported interaction_constraints keys: {sorted(map(str, unknown))}")

    schema_version = data.get("schema_version", 1)
    raw_sites = data.get("sites", [])
    raw_contacts = data.get("contacts", [])
    if not isinstance(raw_sites, list):
        fail(
            "value_invalid",
            RequestRef("interaction_constraints.sites", str(raw_sites)),
            reason="sites must be a list",
        )
    if not isinstance(raw_contacts, list):
        fail(
            "value_invalid",
            RequestRef("interaction_constraints.contacts", str(raw_contacts)),
            reason="contacts must be a list",
        )

    sites: list[SiteConstraint] = []
    for index, entry in enumerate(raw_sites):
        sites.extend(_parse_site_entry(entry, index))
    contacts = tuple(_parse_contact_entry(entry, index) for index, entry in enumerate(raw_contacts))
    return InteractionConstraints(sites=tuple(sites), contacts=contacts, schema_version=schema_version)


def resolve_interaction_constraints(
    constraints: InteractionConstraints | str | PathLike[str] | Mapping[str, Any] | None,
    system: MolecularSystem,
    layout: TokenLayout | None = None,
    *,
    config: OFoldInteractionConfig | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> ResolvedInteractions:
    r"""
    Resolve identity-based ``SITE`` and ``CONTACT`` constraints onto ``(system, layout)``.

    This operation uses molecular and token layout identity only — never reference or
    ground-truth coordinates, and never randomness.
    """
    parsed = load_interaction_constraints(constraints)
    resolved_layout = token_layout(system, OFOLD_LAYOUT) if layout is None else layout
    num_tokens = len(resolved_layout.token_component)
    enabled = True if config is None else bool(config.enabled)
    site_enabled = True if config is None else bool(config.site_enabled)
    contact_enabled = True if config is None else bool(config.contact_enabled)

    if not parsed.is_empty and not enabled:
        fail(
            "value_invalid",
            RequestRef("interaction_constraints", "nonempty"),
            reason="nonempty interaction_constraints require model interactions.enabled=True",
        )
    if parsed.is_empty:
        return ResolvedInteractions(
            pair=empty_interaction_pair(num_tokens, device=device, dtype=dtype),
            mode="none",
            diagnostics={"sites_provided": 0, "contacts_provided": 0},
        )
    if parsed.sites and not site_enabled:
        fail(
            "value_invalid",
            RequestRef("interaction_constraints.sites", str(len(parsed.sites))),
            reason="SITE constraints require interactions.site_enabled=True",
        )
    if parsed.contacts and not contact_enabled:
        fail(
            "value_invalid",
            RequestRef("interaction_constraints.contacts", str(len(parsed.contacts))),
            reason="CONTACT constraints require interactions.contact_enabled=True",
        )

    helper = _SystemLayoutIndex(system, resolved_layout)
    sites: list[ResolvedSiteObligation] = []
    seen_sites: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for index, site in enumerate(parsed.sites):
        ref = RequestRef(f"interaction_constraints.sites[{index}]", str(site.to_dict()))
        partner_instance, partner_tokens, partner_atoms = helper.resolve_partner(
            site.partner, RequestRef(f"{ref.argument}.partner", site.partner)
        )
        source_instance, source_component, source_tokens, source_atoms = helper.resolve_target(
            site.source,
            RequestRef(f"{ref.argument}.source", str(_target_to_dict(site.source))),
            for_site=True,
        )
        if source_instance == partner_instance:
            fail(
                "value_invalid",
                ref,
                reason="SITE source and partner must belong to different physical chain instances",
            )
        dedup_key = (source_tokens, partner_tokens)
        if dedup_key in seen_sites:
            continue
        seen_sites.add(dedup_key)
        src_name = helper.instance_names[source_instance]
        dst_name = helper.instance_names[partner_instance]
        comp_ord = source_component - int(system.instance_component_ptr[source_instance])
        source_atom = site.source.atom if isinstance(site.source, AtomSite) else None
        atom_part = f":{source_atom}" if source_atom is not None else ""
        key = f"SITE:{src_name}:{comp_ord}{atom_part}->{dst_name}"
        sites.append(
            ResolvedSiteObligation(
                key=key,
                source_instance=source_instance,
                partner_instance=partner_instance,
                source_component=source_component,
                source_atom=source_atom,
                source_tokens=source_tokens,
                partner_tokens=partner_tokens,
                source_atoms=source_atoms,
                partner_atoms=partner_atoms,
            )
        )

    contacts: list[ResolvedContactObligation] = []
    seen_contacts: set[tuple[int, int]] = set()
    for index, contact in enumerate(parsed.contacts):
        ref = RequestRef(f"interaction_constraints.contacts[{index}]", str(contact.to_dict()))
        _, _, first_tokens, first_atoms = helper.resolve_target(
            contact.first,
            RequestRef(f"{ref.argument}.first", str(_target_to_dict(contact.first))),
            for_site=False,
        )
        _, _, second_tokens, second_atoms = helper.resolve_target(
            contact.second,
            RequestRef(f"{ref.argument}.second", str(_target_to_dict(contact.second))),
            for_site=False,
        )
        if len(first_tokens) != 1 or len(second_tokens) != 1 or first_tokens[0] == second_tokens[0]:
            fail(
                "value_invalid",
                ref,
                reason="CONTACT endpoints must resolve to two distinct single tokens",
            )
        tok_i, tok_j = first_tokens[0], second_tokens[0]
        atoms_i, atoms_j = first_atoms, second_atoms
        if tok_i > tok_j:
            tok_i, tok_j = tok_j, tok_i
            atoms_i, atoms_j = atoms_j, atoms_i
        pair_key = (tok_i, tok_j)
        if pair_key in seen_contacts:
            continue
        seen_contacts.add(pair_key)
        contacts.append(
            ResolvedContactObligation(
                key=f"CONTACT:{tok_i}:{tok_j}",
                token_i=tok_i,
                token_j=tok_j,
                atoms_i=atoms_i,
                atoms_j=atoms_j,
            )
        )

    return _materialize_resolved(
        num_tokens,
        sites=tuple(sites),
        contacts=tuple(contacts),
        mode="inference",
        diagnostics={"sites_provided": len(sites), "contacts_provided": len(contacts)},
        device=device,
        dtype=dtype,
    )


def sample_training_interactions(
    structure: Structure,
    layout: TokenLayout,
    *,
    config: OFoldInteractionConfig | None = None,
    full_layout: TokenLayout | None = None,
    generator: np.random.Generator | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> ResolvedInteractions:
    r"""
    Sample one mutually exclusive interaction conditioning mode from ``structure``.

    Follows the AlloFold Stage 2.5 schema v1 training distribution:
    ``50% none / 20% single_source / 20% random_site / 10% contact`` with no re-roll
    when a sampled mode has an empty candidate pool.
    """
    cfg = OFoldInteractionConfig() if config is None else config
    num_tokens = len(layout.token_component)
    if not cfg.enabled:
        return ResolvedInteractions(
            pair=empty_interaction_pair(num_tokens, device=device, dtype=dtype),
            mode="none",
            diagnostics={"enabled": False},
        )
    rng = np.random.default_rng() if generator is None else generator
    probs = np.asarray(cfg.mode_probs, dtype=np.float64)
    probs = probs / probs.sum()
    mode = str(rng.choice(INTERACTION_MODES, p=probs))
    if mode == "none":
        return ResolvedInteractions(
            pair=empty_interaction_pair(num_tokens, device=device, dtype=dtype),
            mode="none",
            diagnostics={"candidates": "not_evaluated"},
        )
    return _sample_from_structure(
        structure,
        layout,
        full_layout=full_layout,
        cfg=cfg,
        mode=mode,
        rng=rng,
        prefer_polymer_source=False,
        device=device,
        dtype=dtype,
    )


def sample_evaluation_interactions(
    structure: Structure,
    layout: TokenLayout | None = None,
    *,
    mode: str = "single_source",
    seed: int = 0,
    case_id: str = "",
    sample_key: str = "0",
    prefer_polymer_source_for_ligand: bool = False,
    config: OFoldInteractionConfig | None = None,
    full_layout: TokenLayout | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> ResolvedInteractions:
    r"""Deterministically sample evaluation interaction constraints from a SHA-256 per-case stream."""
    if mode not in INTERACTION_MODES[1:]:
        fail(
            "value_invalid",
            RequestRef("mode", str(mode)),
            reason="evaluation interaction mode must be single_source, random_site, or contact",
        )
    cfg = OFoldInteractionConfig() if config is None else config
    resolved_layout = token_layout(structure.system, OFOLD_LAYOUT) if layout is None else layout
    if not cfg.enabled:
        return ResolvedInteractions(
            pair=empty_interaction_pair(len(resolved_layout.token_component), device=device, dtype=dtype),
            mode="none",
            diagnostics={"enabled": False},
        )
    digest = hashlib.sha256(f"{seed}:{case_id}:{sample_key}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return _sample_from_structure(
        structure,
        resolved_layout,
        full_layout=full_layout,
        cfg=cfg,
        mode=mode,
        rng=rng,
        prefer_polymer_source=prefer_polymer_source_for_ligand,
        device=device,
        dtype=dtype,
    )


def interaction_losses(
    predicted_coordinates: Tensor,
    resolved: ResolvedInteractions | Sequence[ResolvedInteractions],
    *,
    slots: SlotMap | Sequence[SlotMap],
    atom_mask: Tensor | None = None,
    config: OFoldInteractionConfig | None = None,
) -> dict[str, Tensor]:
    r"""
    Compute auxiliary ``L_SITE`` and ``L_CONTACT`` heavy-atom hinge losses.

    ``predicted_coordinates`` has shape ``(S, A, 3)`` (single example) or ``(B, S, A, 3)``
    (dense or ``NestedTensor`` batch).

    * ``L_SITE = mean(relu(d_min - threshold) / threshold)``
    * ``L_CONTACT = mean(relu(d_min - threshold))``
    * ``interaction_loss = site_loss_weight * L_SITE + contact_loss_weight * L_CONTACT``

    Reduction averages over obligations within each sample, then over diffusion samples ``S``,
    and finally over all batch examples ``B`` (including examples with zero obligations).
    """
    cfg = OFoldInteractionConfig() if config is None else config
    threshold = float(cfg.threshold)
    coords = predicted_coordinates
    unbatched = not isinstance(coords, NestedTensor) and coords.dim() == 3
    if unbatched:
        coords_list = [coords]
        mask_list = [None if atom_mask is None else atom_mask]
    elif isinstance(coords, NestedTensor):
        coords_list = list(coords.unbind(0))
        mask_list = [None] * len(coords_list) if atom_mask is None else list(atom_mask.unbind(0))
    else:
        if coords.dim() != 4:
            fail(
                "value_invalid",
                RequestRef("predicted_coordinates", str(tuple(coords.shape))),
                reason="expected shape (S, A, 3) or (B, S, A, 3)",
            )
        coords_list = list(coords.unbind(0))
        mask_list = [None] * len(coords_list) if atom_mask is None else list(atom_mask.unbind(0))

    resolved_list = (resolved,) if isinstance(resolved, ResolvedInteractions) else tuple(resolved)
    slots_list = (slots,) if isinstance(slots, SlotMap) else tuple(slots)
    batch_size = len(coords_list)
    if len(resolved_list) != batch_size or len(slots_list) != batch_size:
        fail(
            "value_invalid",
            RequestRef("resolved", f"{len(resolved_list)} vs batch {batch_size}"),
            reason="resolved interactions and slots must match batch size",
        )

    anchor = coords.values() if isinstance(coords, NestedTensor) else coords
    zero = anchor.sum() * 0.0
    if not cfg.enabled or batch_size == 0:
        return {
            "site_loss": zero,
            "contact_loss": zero,
            "interaction_loss": zero,
        }

    site_terms: list[Tensor] = []
    contact_terms: list[Tensor] = []
    for sample_coords, sample_mask, item, item_slots in zip(coords_list, mask_list, resolved_list, slots_list):
        slot_of = _slot_lookup(item_slots, sample_mask)
        if cfg.site_enabled and cfg.site_loss_enabled and item.sites:
            per_site: list[Tensor] = []
            for site in item.sites:
                left_slots = _mapped_slots(slot_of, site.source_atoms, sample_coords.device)
                right_slots = _mapped_slots(slot_of, site.partner_atoms, sample_coords.device)
                if left_slots.numel() > 0 and right_slots.numel() > 0:
                    d_min = _min_slot_distance(sample_coords, left_slots, right_slots)
                    per_site.append((F.relu(d_min - threshold) / threshold).mean())
            site_terms.append(torch.stack(per_site).mean() if per_site else zero)
        else:
            site_terms.append(zero)

        if cfg.contact_enabled and cfg.contact_loss_enabled and item.contacts:
            per_contact: list[Tensor] = []
            for contact in item.contacts:
                left_slots = _mapped_slots(slot_of, contact.atoms_i, sample_coords.device)
                right_slots = _mapped_slots(slot_of, contact.atoms_j, sample_coords.device)
                if left_slots.numel() > 0 and right_slots.numel() > 0:
                    d_min = _min_slot_distance(sample_coords, left_slots, right_slots)
                    per_contact.append(F.relu(d_min - threshold).mean())
            contact_terms.append(torch.stack(per_contact).mean() if per_contact else zero)
        else:
            contact_terms.append(zero)

    site_loss = torch.stack(site_terms).mean() if (cfg.site_enabled and cfg.site_loss_enabled) else zero
    contact_loss = torch.stack(contact_terms).mean() if (cfg.contact_enabled and cfg.contact_loss_enabled) else zero
    total_loss = float(cfg.site_loss_weight) * site_loss + float(cfg.contact_loss_weight) * contact_loss
    return {
        "site_loss": site_loss,
        "contact_loss": contact_loss,
        "interaction_loss": total_loss,
    }


def evaluate_interaction_constraints(
    structure: Structure,
    constraints: InteractionConstraints | ResolvedInteractions | str | PathLike[str] | Mapping[str, Any] | None,
    *,
    layout: TokenLayout | None = None,
    config: OFoldInteractionConfig | None = None,
) -> InteractionConstraintReport:
    r"""
    Evaluate ``SITE`` and ``CONTACT`` obligations against a predicted or reference ``Structure``.
    """
    if not isinstance(structure, Structure):
        fail("value_invalid", RequestRef("structure", str(structure)), reason="expected a Structure")
    cfg = OFoldInteractionConfig() if config is None else config
    threshold = float(cfg.threshold)
    resolved = (
        constraints
        if isinstance(constraints, ResolvedInteractions)
        else resolve_interaction_constraints(constraints, structure.system, layout=layout, config=cfg)
    )
    coordinates = np.asarray(structure.coordinates, dtype=np.float64)
    mask = np.asarray(structure.coordinate_mask, dtype=bool)
    finite_mask = mask & np.isfinite(coordinates).all(axis=-1)

    def _eval_group(
        kind: str, index: int, key: str, left_atoms: Sequence[int], right_atoms: Sequence[int]
    ) -> InteractionObligationEvaluation:
        left = [atom for atom in left_atoms if 0 <= atom < len(finite_mask) and bool(finite_mask[atom])]
        right = [atom for atom in right_atoms if 0 <= atom < len(finite_mask) and bool(finite_mask[atom])]
        if not left or not right:
            return InteractionObligationEvaluation(
                kind=kind,
                index=index,
                key=key,
                threshold=threshold,
                distance=None,
                violation=None,
                satisfied=False,
            )
        distance = _min_coord_distance_np(coordinates, left, right)
        violation = max(0.0, distance - threshold)
        return InteractionObligationEvaluation(
            kind=kind,
            index=index,
            key=key,
            threshold=threshold,
            distance=distance,
            violation=violation,
            satisfied=distance <= threshold,
        )

    site_evals = tuple(
        _eval_group("SITE", idx, item.key, item.source_atoms, item.partner_atoms)
        for idx, item in enumerate(resolved.sites)
    )
    contact_evals = tuple(
        _eval_group("CONTACT", idx, item.key, item.atoms_i, item.atoms_j) for idx, item in enumerate(resolved.contacts)
    )
    return InteractionConstraintReport(threshold=threshold, sites=site_evals, contacts=contact_evals)


class _SystemLayoutIndex:
    r"""Precomputed lookup tables over ``(MolecularSystem, TokenLayout)``."""

    def __init__(self, system: MolecularSystem, layout: TokenLayout) -> None:
        self.system = system
        self.layout = layout
        s = system.arrays()
        self.instance_names = [str(name) for name in system.text("instance", system.instance_symbol)]
        self.atom_names = [str(name) for name in system.text("atom", system.atom_symbol)]
        self.component_instance = pointer_to_index(s["instance_component_ptr"])
        self.atom_component = pointer_to_index(s["component_atom_ptr"])
        entity_of_instance = s["instance_entity"]
        self.instance_is_polymer = known(s["entity_type_state"][entity_of_instance]) & (
            s["entity_type"][entity_of_instance] == EntityType.POLYMER
        )
        is_water_entity = known(s["entity_type_state"][entity_of_instance]) & (
            s["entity_type"][entity_of_instance] == EntityType.WATER
        )
        self.visible_heavy_atom = (s["atomic_number"] != 1) & ~(
            is_water_entity[self.component_instance][self.atom_component]
        )
        self.token_instance = self.component_instance[layout.token_component]

    def resolve_instance(self, instance: str, ref: RequestRef) -> int:
        matches = [i for i, name in enumerate(self.instance_names) if name == instance]
        if not matches:
            fail("value_invalid", ref, reason=f"unknown instance {instance!r}")
        if len(matches) > 1:
            fail("value_invalid", ref, reason=f"ambiguous instance {instance!r}")
        return matches[0]

    def resolve_partner(self, partner: str, ref: RequestRef) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        instance_row = self.resolve_instance(partner, ref)
        tokens = tuple(int(t) for t in np.flatnonzero(self.token_instance == instance_row).tolist())
        if not tokens:
            fail("value_invalid", ref, reason="partner chain instance has no tokens in layout")
        comp_start = int(self.system.instance_component_ptr[instance_row])
        comp_stop = int(self.system.instance_component_ptr[instance_row + 1])
        atom_start = int(self.system.component_atom_ptr[comp_start])
        atom_stop = int(self.system.component_atom_ptr[comp_stop])
        atoms = [
            atom
            for atom in range(atom_start, atom_stop)
            if bool(self.visible_heavy_atom[atom]) and int(self.layout.atom_token[atom]) >= 0
        ]
        if not atoms:
            fail("value_invalid", ref, reason="partner chain instance has no addressed heavy atoms")
        return instance_row, tokens, tuple(atoms)

    def resolve_target(
        self,
        target: ComponentRef | AtomSite,
        ref: RequestRef,
        *,
        for_site: bool,
    ) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
        instance_row = self.resolve_instance(target.instance, ref)
        comp_start = int(self.system.instance_component_ptr[instance_row])
        comp_stop = int(self.system.instance_component_ptr[instance_row + 1])
        comp_count = comp_stop - comp_start
        comp_ord = target.component
        if comp_ord < 0 or comp_ord >= comp_count:
            fail(
                "value_invalid",
                ref,
                reason=f"component ordinal {comp_ord} out of bounds for instance with {comp_count} components",
            )
        component = comp_start + comp_ord
        is_polymer = bool(self.instance_is_polymer[instance_row])
        atom_start = int(self.system.component_atom_ptr[component])
        atom_stop = int(self.system.component_atom_ptr[component + 1])
        atom_name = target.atom if isinstance(target, AtomSite) else None

        if atom_name is not None:
            if for_site and is_polymer:
                fail(
                    "value_invalid",
                    ref,
                    reason="polymer SITE source selects an entire chemical residue without an atom selector",
                )
            matched = [atom for atom in range(atom_start, atom_stop) if self.atom_names[atom] == atom_name]
            if len(matched) != 1:
                fail("value_invalid", ref, reason=f"unknown atom {atom_name!r} in component")
            atom_idx = matched[0]
            if not bool(self.visible_heavy_atom[atom_idx]):
                fail("value_invalid", ref, reason=f"atom {atom_name!r} is not an addressed heavy atom")
            tok = int(self.layout.atom_token[atom_idx])
            if tok < 0:
                fail("value_invalid", ref, reason=f"atom {atom_name!r} has no token in layout")
            tok_atom_count = int(self.layout.token_atom_ptr[tok + 1] - self.layout.token_atom_ptr[tok])
            if bool(self.layout.token_is_residue[tok]) or tok_atom_count != 1:
                fail(
                    "value_invalid",
                    ref,
                    reason=f"atom {atom_name!r} belongs to a whole-residue token and is not an individual atom token",
                )
            return instance_row, component, (tok,), (atom_idx,)

        if for_site and not is_polymer:
            fail(
                "value_invalid",
                ref,
                reason="non-polymer SITE source requires an explicit atom name",
            )

        heavy_atoms = [atom for atom in range(atom_start, atom_stop) if bool(self.visible_heavy_atom[atom])]
        if not heavy_atoms:
            fail("value_invalid", ref, reason="selected component contains no addressed heavy atoms")
        atom_tokens = [int(self.layout.atom_token[atom]) for atom in heavy_atoms]
        if any(tok < 0 for tok in atom_tokens):
            fail("value_invalid", ref, reason="selected component has heavy atoms outside the active token layout")
        tokens = tuple(sorted(set(atom_tokens)))
        return instance_row, component, tokens, tuple(heavy_atoms)


def _materialize_resolved(
    num_tokens: int,
    *,
    sites: tuple[ResolvedSiteObligation, ...],
    contacts: tuple[ResolvedContactObligation, ...],
    mode: str,
    diagnostics: Mapping[str, Any],
    device: torch.device | str | None,
    dtype: torch.dtype,
) -> ResolvedInteractions:
    pair = empty_interaction_pair(num_tokens, device="cpu", dtype=torch.float32)
    for site in sites:
        src = torch.as_tensor(site.source_tokens, dtype=torch.long)
        dst = torch.as_tensor(site.partner_tokens, dtype=torch.long)
        pair[src[:, None], dst[None, :], 0] = 1.0
        pair[dst[:, None], src[None, :], 1] = 1.0
    for contact in contacts:
        pair[contact.token_i, contact.token_j, 2] = 1.0
        pair[contact.token_j, contact.token_i, 2] = 1.0
    if device is not None or dtype != torch.float32:
        pair = pair.to(device=device, dtype=dtype)
    return ResolvedInteractions(
        pair=pair,
        sites=sites,
        contacts=contacts,
        mode=mode,
        diagnostics=dict(diagnostics),
    )


def _sample_from_structure(
    structure: Structure,
    layout: TokenLayout,
    *,
    full_layout: TokenLayout | None,
    cfg: OFoldInteractionConfig,
    mode: str,
    rng: np.random.Generator,
    prefer_polymer_source: bool,
    device: torch.device | str | None,
    dtype: torch.dtype,
) -> ResolvedInteractions:
    system = structure.system
    reference_layout = token_layout(system, OFOLD_LAYOUT) if full_layout is None else full_layout
    num_tokens = len(layout.token_component)
    s = system.arrays()
    coords = np.asarray(structure.coordinates, dtype=np.float64)
    resolved_heavy = (
        np.asarray(structure.coordinate_mask, dtype=bool) & np.isfinite(coords).all(axis=-1) & (s["atomic_number"] != 1)
    )
    component_instance = pointer_to_index(s["instance_component_ptr"])
    atom_component = pointer_to_index(s["component_atom_ptr"])
    entity_of_instance = s["instance_entity"]
    is_water_entity = known(s["entity_type_state"][entity_of_instance]) & (
        s["entity_type"][entity_of_instance] == EntityType.WATER
    )
    resolved_heavy &= ~(is_water_entity[component_instance][atom_component])
    instance_is_polymer = known(s["entity_type_state"][entity_of_instance]) & (
        s["entity_type"][entity_of_instance] == EntityType.POLYMER
    )
    instance_names = [str(name) for name in system.text("instance", system.instance_symbol)]
    atom_names = [str(name) for name in system.text("atom", system.atom_symbol)]

    token_instance = component_instance[layout.token_component]
    active_atoms = np.zeros(len(s["atom_symbol"]), dtype=bool)
    active_atoms[layout.token_atoms] = True
    crop_heavy = resolved_heavy & active_atoms

    retained_instances = sorted({int(i) for i in token_instance.tolist()})
    partner_tokens_by_inst: dict[int, tuple[int, ...]] = {}
    partner_crop_atoms_by_inst: dict[int, list[int]] = {}
    partner_full_atoms_by_inst: dict[int, list[int]] = {}
    for inst in retained_instances:
        toks = tuple(int(t) for t in np.flatnonzero(token_instance == inst).tolist())
        comp_start = int(s["instance_component_ptr"][inst])
        comp_stop = int(s["instance_component_ptr"][inst + 1])
        atom_start = int(s["component_atom_ptr"][comp_start])
        atom_stop = int(s["component_atom_ptr"][comp_stop])
        c_atoms = [a for a in range(atom_start, atom_stop) if bool(crop_heavy[a])]
        f_atoms = [
            a
            for a in range(atom_start, atom_stop)
            if bool(resolved_heavy[a]) and int(reference_layout.atom_token[a]) >= 0
        ]
        if toks and c_atoms and f_atoms:
            partner_tokens_by_inst[inst] = toks
            partner_crop_atoms_by_inst[inst] = c_atoms
            partner_full_atoms_by_inst[inst] = f_atoms

    threshold = float(cfg.threshold)
    if mode in ("single_source", "random_site"):
        if not cfg.site_enabled:
            return ResolvedInteractions(
                pair=empty_interaction_pair(num_tokens, device=device, dtype=dtype),
                mode=mode,
                diagnostics={"site_enabled": False, "empty_selected_mode": 1},
            )
        candidates: list[ResolvedSiteObligation] = []
        seen_keys: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        for src_inst in retained_instances:
            if src_inst not in partner_tokens_by_inst:
                continue
            comp_start = int(s["instance_component_ptr"][src_inst])
            comp_stop = int(s["instance_component_ptr"][src_inst + 1])
            is_poly = bool(instance_is_polymer[src_inst])
            source_units: list[tuple[str | None, tuple[int, ...], list[int]]]
            for comp in range(comp_start, comp_stop):
                atom_start = int(s["component_atom_ptr"][comp])
                atom_stop = int(s["component_atom_ptr"][comp + 1])
                if is_poly:
                    full_comp_atoms = [
                        a
                        for a in range(atom_start, atom_stop)
                        if (s["atomic_number"][a] != 1) and int(reference_layout.atom_token[a]) >= 0
                    ]
                    if not full_comp_atoms:
                        continue
                    # Complete source group in crop: every visible heavy atom of the residue must be in layout.
                    if any(int(layout.atom_token[a]) < 0 for a in full_comp_atoms):
                        continue
                    src_resolved = [a for a in full_comp_atoms if bool(crop_heavy[a])]
                    if not src_resolved:
                        continue
                    src_toks = tuple(sorted({int(layout.atom_token[a]) for a in full_comp_atoms}))
                    source_units = [(None, src_toks, src_resolved)]
                else:
                    source_units = []
                    for a in range(atom_start, atom_stop):
                        tok = int(layout.atom_token[a])
                        if (
                            tok >= 0
                            and bool(crop_heavy[a])
                            and not bool(layout.token_is_residue[tok])
                            and int(layout.token_atom_ptr[tok + 1] - layout.token_atom_ptr[tok]) == 1
                        ):
                            source_units.append((atom_names[a], (tok,), [a]))

                for atom_name, src_toks, src_atoms in source_units:
                    for dst_inst in retained_instances:
                        if dst_inst == src_inst or dst_inst not in partner_tokens_by_inst:
                            continue
                        if not _within_threshold(coords, src_atoms, partner_full_atoms_by_inst[dst_inst], threshold):
                            continue
                        if not _within_threshold(coords, src_atoms, partner_crop_atoms_by_inst[dst_inst], threshold):
                            continue
                        dst_toks = partner_tokens_by_inst[dst_inst]
                        dedup = (src_toks, dst_toks)
                        if dedup in seen_keys:
                            continue
                        seen_keys.add(dedup)
                        comp_ord = comp - comp_start
                        atom_part = f":{atom_name}" if atom_name is not None else ""
                        key = f"SITE:{instance_names[src_inst]}:{comp_ord}{atom_part}->{instance_names[dst_inst]}"
                        candidates.append(
                            ResolvedSiteObligation(
                                key=key,
                                source_instance=src_inst,
                                partner_instance=dst_inst,
                                source_component=comp,
                                source_atom=atom_name,
                                source_tokens=src_toks,
                                partner_tokens=dst_toks,
                                source_atoms=tuple(src_atoms),
                                partner_atoms=tuple(partner_crop_atoms_by_inst[dst_inst]),
                            )
                        )

        if not candidates:
            return ResolvedInteractions(
                pair=empty_interaction_pair(num_tokens, device=device, dtype=dtype),
                mode=mode,
                diagnostics={"site_candidates": 0, "empty_selected_mode": 1},
            )
        if mode == "single_source":
            by_source: dict[int, list[ResolvedSiteObligation]] = {}
            for item in candidates:
                by_source.setdefault(item.source_instance, []).append(item)
            eligible = sorted(by_source)
            if prefer_polymer_source:
                has_ligand = any(not bool(instance_is_polymer[i]) for i in retained_instances)
                poly_eligible = [i for i in eligible if bool(instance_is_polymer[i])]
                if has_ligand and poly_eligible:
                    eligible = poly_eligible
            chosen_inst = eligible[int(rng.integers(0, len(eligible)))]
            pool = by_source[chosen_inst]
        else:
            pool = candidates

        keep_count = min(len(pool), max(1, int(math.ceil(float(cfg.site_keep_fraction) * len(pool)))))
        chosen_indices = sorted(int(i) for i in rng.choice(len(pool), size=keep_count, replace=False).tolist())
        selected_sites = tuple(pool[i] for i in chosen_indices)
        return _materialize_resolved(
            num_tokens,
            sites=selected_sites,
            contacts=(),
            mode=mode,
            diagnostics={"site_candidates": len(candidates), "sites_selected": len(selected_sites)},
            device=device,
            dtype=dtype,
        )

    # CONTACT mode
    if not cfg.contact_enabled:
        return ResolvedInteractions(
            pair=empty_interaction_pair(num_tokens, device=device, dtype=dtype),
            mode=mode,
            diagnostics={"contact_enabled": False, "empty_selected_mode": 1},
        )
    token_resolved_atoms: list[list[int]] = []
    for tok in range(num_tokens):
        start, stop = int(layout.token_atom_ptr[tok]), int(layout.token_atom_ptr[tok + 1])
        atoms = [int(a) for a in layout.token_atoms[start:stop].tolist() if bool(crop_heavy[int(a)])]
        token_resolved_atoms.append(atoms)

    inter_pool: list[ResolvedContactObligation] = []
    intra_pool: list[ResolvedContactObligation] = []
    min_sep = int(cfg.min_polymer_separation)
    for tok_i in range(num_tokens):
        atoms_i = token_resolved_atoms[tok_i]
        if not atoms_i:
            continue
        inst_i = int(token_instance[tok_i])
        comp_i = int(layout.token_component[tok_i])
        poly_i = bool(instance_is_polymer[inst_i])
        for tok_j in range(tok_i + 1, num_tokens):
            atoms_j = token_resolved_atoms[tok_j]
            if not atoms_j:
                continue
            inst_j = int(token_instance[tok_j])
            comp_j = int(layout.token_component[tok_j])
            if inst_i == inst_j:
                if not poly_i or abs(comp_i - comp_j) <= min_sep:
                    continue
                if _within_threshold(coords, atoms_i, atoms_j, threshold):
                    intra_pool.append(
                        ResolvedContactObligation(
                            key=f"CONTACT:{tok_i}:{tok_j}",
                            token_i=tok_i,
                            token_j=tok_j,
                            atoms_i=tuple(atoms_i),
                            atoms_j=tuple(atoms_j),
                        )
                    )
            else:
                if _within_threshold(coords, atoms_i, atoms_j, threshold):
                    inter_pool.append(
                        ResolvedContactObligation(
                            key=f"CONTACT:{tok_i}:{tok_j}",
                            token_i=tok_i,
                            token_j=tok_j,
                            atoms_i=tuple(atoms_i),
                            atoms_j=tuple(atoms_j),
                        )
                    )

    total_candidates = len(inter_pool) + len(intra_pool)
    if total_candidates == 0:
        return ResolvedInteractions(
            pair=empty_interaction_pair(num_tokens, device=device, dtype=dtype),
            mode=mode,
            diagnostics={"contact_candidates": 0, "empty_selected_mode": 1},
        )
    upper = min(int(cfg.contact_max_count), total_candidates)
    draw_count = int(rng.integers(1, upper + 1))
    inter_work = list(inter_pool)
    intra_work = list(intra_pool)
    p_inter = float(cfg.contact_inter_fraction)
    p_intra = 1.0 - p_inter
    selected_contacts: list[ResolvedContactObligation] = []
    for _ in range(draw_count):
        has_inter = bool(inter_work) and p_inter > 0.0
        has_intra = bool(intra_work) and p_intra > 0.0
        if has_inter and has_intra:
            choose_inter = float(rng.random()) < (p_inter / (p_inter + p_intra))
            bucket = inter_work if choose_inter else intra_work
        elif inter_work:
            bucket = inter_work
        elif intra_work:
            bucket = intra_work
        else:
            break
        pick = int(rng.integers(0, len(bucket)))
        selected_contacts.append(bucket.pop(pick))

    selected_contacts.sort(key=lambda item: (item.token_i, item.token_j))
    return _materialize_resolved(
        num_tokens,
        sites=(),
        contacts=tuple(selected_contacts),
        mode=mode,
        diagnostics={
            "inter_candidates": len(inter_pool),
            "intra_candidates": len(intra_pool),
            "contacts_selected": len(selected_contacts),
        },
        device=device,
        dtype=dtype,
    )


def _within_threshold(coords: NDArray[np.float64], left: Sequence[int], right: Sequence[int], threshold: float) -> bool:
    if not left or not right:
        return False
    limit_sq = threshold * threshold
    for start in range(0, len(left), 64):
        a = coords[left[start : start + 64]]
        for stop in range(0, len(right), 256):
            b = coords[right[stop : stop + 256]]
            if bool(np.any(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1) <= limit_sq)):
                return True
    return False


def _min_coord_distance_np(coords: NDArray[np.float64], left: Sequence[int], right: Sequence[int]) -> float:
    best_sq = math.inf
    for start in range(0, len(left), 64):
        a = coords[left[start : start + 64]]
        for stop in range(0, len(right), 256):
            b = coords[right[stop : stop + 256]]
            sq = float(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1).min())
            if sq < best_sq:
                best_sq = sq
    return math.sqrt(max(0.0, best_sq))


def _slot_lookup(slots: SlotMap, atom_mask: Tensor | None) -> dict[int, int]:
    valid_mask = None if atom_mask is None else atom_mask.detach().cpu().numpy().astype(bool)
    table: dict[int, int] = {}
    for slot_idx, canonical_atom in enumerate(slots.atom.tolist()):
        if canonical_atom < 0:
            continue
        if valid_mask is not None and (slot_idx >= len(valid_mask) or not bool(valid_mask[slot_idx])):
            continue
        table[int(canonical_atom)] = slot_idx
    return table


def _mapped_slots(slot_of: Mapping[int, int], canonical_atoms: Sequence[int], device: torch.device) -> Tensor:
    indices = [slot_of[int(atom)] for atom in canonical_atoms if int(atom) in slot_of]
    return torch.tensor(indices, dtype=torch.long, device=device)


def _min_slot_distance(sample_coords: Tensor, left_slots: Tensor, right_slots: Tensor) -> Tensor:
    r"""Exact minimum pairwise Euclidean distance ``(S,)`` in block chunks without ``O(A^2)`` memory."""
    best_sq: Tensor | None = None
    for left_chunk in left_slots.split(64):
        a = sample_coords.index_select(-2, left_chunk)
        for right_chunk in right_slots.split(256):
            b = sample_coords.index_select(-2, right_chunk)
            diff = a.unsqueeze(-2) - b.unsqueeze(-3)
            chunk_min = diff.square().sum(dim=-1).amin(dim=(-2, -1))
            best_sq = chunk_min if best_sq is None else torch.minimum(best_sq, chunk_min)
    assert best_sq is not None
    return best_sq.clamp_min(0.0).sqrt()


def _parse_site_entry(entry: object, index: int) -> list[SiteConstraint]:
    ref = RequestRef(f"interaction_constraints.sites[{index}]", str(entry))
    if isinstance(entry, SiteConstraint):
        return [entry]
    if not isinstance(entry, Mapping):
        fail("value_invalid", ref, reason="expected a SITE object with source and partner")
    unknown = set(entry) - {"source", "partner"}
    if unknown:
        fail("value_invalid", ref, reason=f"unsupported SITE keys: {sorted(map(str, unknown))}")
    if "source" not in entry or "partner" not in entry:
        fail("value_invalid", ref, reason="SITE requires both source and partner")
    partner = _parse_partner(entry["partner"], RequestRef(f"{ref.argument}.partner", str(entry["partner"])))
    sources = _parse_source_targets(entry["source"], RequestRef(f"{ref.argument}.source", str(entry["source"])))
    return [SiteConstraint(source=source, partner=partner) for source in sources]


def _parse_contact_entry(entry: object, index: int) -> TokenContactConstraint:
    ref = RequestRef(f"interaction_constraints.contacts[{index}]", str(entry))
    if isinstance(entry, TokenContactConstraint):
        return entry
    if isinstance(entry, list | tuple) and len(entry) == 2:
        first_raw, second_raw = entry
    elif isinstance(entry, Mapping):
        unknown = set(entry) - {"first", "second"}
        if unknown:
            fail("value_invalid", ref, reason=f"unsupported CONTACT keys: {sorted(map(str, unknown))}")
        if "first" not in entry or "second" not in entry:
            fail("value_invalid", ref, reason="CONTACT requires both first and second endpoints")
        first_raw, second_raw = entry["first"], entry["second"]
    else:
        fail("value_invalid", ref, reason="expected a CONTACT object with first and second endpoints")
    first = _parse_single_target(first_raw, RequestRef(f"{ref.argument}.first", str(first_raw)))
    second = _parse_single_target(second_raw, RequestRef(f"{ref.argument}.second", str(second_raw)))
    return TokenContactConstraint(first=first, second=second)


def _parse_partner(value: object, ref: RequestRef) -> str:
    if isinstance(value, str):
        if not value:
            fail("value_invalid", ref, reason="partner must be a nonempty instance name")
        return value
    if isinstance(value, Mapping):
        if set(value) != {"instance"}:
            fail("value_invalid", ref, reason="partner object must contain only 'instance'")
        inst = value["instance"]
        if not isinstance(inst, str) or not inst:
            fail("value_invalid", ref, reason="partner instance must be a nonempty string")
        return inst
    fail("value_invalid", ref, reason="partner must be an instance name or {'instance': ...}")


def _parse_source_targets(value: object, ref: RequestRef) -> list[ComponentRef | AtomSite]:
    if isinstance(value, (ComponentRef, AtomSite, list, tuple)):
        return [_parse_single_target(value, ref)]
    if not isinstance(value, Mapping):
        fail("value_invalid", ref, reason="source must be an endpoint object or [instance, component(, atom)]")
    allowed = {"instance", "component", "components", "atom"}
    unknown = set(value) - allowed
    if unknown:
        fail("value_invalid", ref, reason=f"unsupported source keys: {sorted(map(str, unknown))}")
    has_single = "component" in value
    has_multi = "components" in value
    if has_single == has_multi:
        fail("value_invalid", ref, reason="specify exactly one of 0-based 'component' or 'components'")
    if has_multi:
        if value.get("atom") is not None:
            fail("value_invalid", ref, reason="multi-component SITE source ('components') cannot specify 'atom'")
        inst = value.get("instance")
        if not isinstance(inst, str) or not inst:
            fail("value_invalid", ref, reason="instance must be a nonempty string")
        raw_items = value["components"]
        if not isinstance(raw_items, list) or not raw_items:
            fail(
                "value_invalid",
                RequestRef(f"{ref.argument}.components", str(raw_items)),
                reason="components must be a nonempty list of 0-based integers",
            )
        return [
            _validate_target(
                ComponentRef(
                    inst,
                    _nonnegative_int(item, RequestRef(f"{ref.argument}.components[{i}]", str(item)), "component"),
                ),
                RequestRef(f"{ref.argument}.components[{i}]", str(item)),
            )
            for i, item in enumerate(raw_items)
        ]
    return [_parse_single_target(value, ref)]


def _parse_single_target(value: object, ref: RequestRef) -> ComponentRef | AtomSite:
    if isinstance(value, (ComponentRef, AtomSite)):
        return _validate_target(value, ref)
    if isinstance(value, list | tuple):
        if len(value) == 2:
            inst, comp = value
            return _validate_target(ComponentRef(inst, comp), ref)  # type: ignore[arg-type]
        if len(value) == 3:
            inst, comp, atom = value
            return _validate_target(AtomSite(inst, comp, atom), ref)  # type: ignore[arg-type]
        fail("value_invalid", ref, reason="expected [instance, component] or [instance, component, atom]")
    if isinstance(value, Mapping):
        allowed = {"instance", "component", "atom"}
        unknown = set(value) - allowed
        if unknown:
            fail("value_invalid", ref, reason=f"unsupported endpoint keys: {sorted(map(str, unknown))}")
        if "instance" not in value or "component" not in value:
            fail("value_invalid", ref, reason="endpoint requires 'instance' and 0-based 'component'")
        atom = value.get("atom")
        if atom is None:
            return _validate_target(ComponentRef(value["instance"], value["component"]), ref)  # type: ignore[arg-type]
        return _validate_target(AtomSite(value["instance"], value["component"], atom), ref)  # type: ignore[arg-type]
    fail("value_invalid", ref, reason="expected an endpoint object or [instance, component(, atom)]")


def _nonnegative_int(value: object, ref: RequestRef, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        fail("value_invalid", ref, reason=f"{name} must be a nonnegative 0-based integer")
    return value
