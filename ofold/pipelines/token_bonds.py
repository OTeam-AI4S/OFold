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

r"""User-specified covalent token and atom bond specifications, resolution, and structure patching."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from ..chemistry.construction import (
    INHERITED_COLUMNS,
    InheritedEdges,
    Molecule,
    PolymerSequence,
    Recipe,
    RecipeBond,
    build_system,
)
from ..chemistry.definitions import (
    ChemicalComponent,
    ComponentLibrary,
    DefinitionRows,
    Definitions,
    configured_library,
    get_component,
    resolve_definitions,
)
from ..chemistry.fragments import FAMILY_TABLE, POLYMER_FAMILIES, TERMINAL_CAPS, PortStatus, cap_link, junction_ports
from ..chemistry.fragments import ports as component_ports
from ..data.molecular import (
    AtomSite,
    BondKind,
    BondOrigin,
    ComponentRef,
    EntityType,
    MolecularSystem,
    MonomerType,
)
from ..data.structure import Structure, StructureArrays
from ..data.tokenization import (
    CLASS_MONOMER,
    Encoding,
    TokenLayout,
    is_exact_standard_component,
    polymer_monomer_type,
    token_classes,
)
from ..data.validation import STRUCTURE_COLUMNS, pointer_to_index
from ..errors import RecordKind, RequestRef, fail
from ..provenance import Basis, Resolution, known, state

TokenBondEndpoint: TypeAlias = AtomSite | ComponentRef

_KNOWN_DECLARED = state(Resolution.KNOWN, Basis.DECLARED)
_CENTRE_ATOMS = {MonomerType.PROTEIN: "CA", MonomerType.RNA: "C1'", MonomerType.DNA: "C1'"}
_SEQUENCE_ORIGINS = (BondOrigin.JUNCTION, BondOrigin.CAP)
_BOND_KEYS = frozenset({"first", "second", "order", "leaving"})
_SITE_KEYS = frozenset({"instance", "component", "atom"})
_COMP_KEYS = frozenset({"instance", "component"})


@dataclass(frozen=True, slots=True)
class TokenBond:
    r"""
    A user-specified covalent bond connecting residue-level or atom-level endpoints.

    Standard single-token polymer residues may be referenced as ``ComponentRef(instance, component)`` when exactly
    one backbone port is unlinked and verified. Atom-level endpoints ``AtomSite(instance, component, atom)`` are
    supported for any heavy atom on standard, non-standard, or non-polymer components.

    Attributes:
        first: First bond endpoint (``AtomSite`` or ``ComponentRef``). ``__post_init__`` also coerces 2-/3-element
            sequences and ``{"instance", "component"[, "atom"]}`` mappings at runtime.
        second: Second bond endpoint (``AtomSite`` or ``ComponentRef``).
        order: Covalent bond order from 1 to 4 inclusive (default ``1``).
        leaving: Per-side tuples of declared leaving atom names (default ``((), ())``).

    Raises:
        InvalidRequestError: ``value_invalid`` when any endpoint, order, or leaving specification is malformed.

    Examples:
        >>> bond = TokenBond(ComponentRef("A", 0), ComponentRef("A", 3))
        >>> (bond.first, bond.second, bond.order, bond.leaving)
        (ComponentRef(instance='A', component=0), ComponentRef(instance='A', component=3), 1, ((), ()))
    """

    first: TokenBondEndpoint
    second: TokenBondEndpoint
    order: int = 1
    leaving: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())

    def __post_init__(self) -> None:
        first = _parse_endpoint(self.first, RequestRef("TokenBond.first", str(self.first)))
        second = _parse_endpoint(self.second, RequestRef("TokenBond.second", str(self.second)))
        order = _parse_order(self.order, RequestRef("TokenBond.order", str(self.order)))
        leaving = _parse_leaving(self.leaving, RequestRef("TokenBond.leaving", str(self.leaving)))
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "leaving", leaving)


def parse_token_bonds(entries: Sequence[TokenBond | Mapping[str, Any]]) -> tuple[TokenBond, ...]:
    r"""
    Parse and validate a sequence of ``TokenBond`` objects or bond specification mappings.

    Each mapping requires ``"first"`` and ``"second"`` and accepts optional ``"order"`` (default or ``None`` ->
    ``1``) and ``"leaving"`` (default or ``None`` -> ``((), ())``).

    Args:
        entries: Sequence of ``TokenBond`` instances or JSON-like mappings.

    Returns:
        Validated ``TokenBond`` tuple in input order.

    Raises:
        InvalidRequestError: ``value_invalid`` if ``entries`` is not a sequence or any entry is malformed.

    Examples:
        >>> bond = parse_token_bonds([{"first": ["A", 0], "second": ["A", 1, "C"], "order": None}])[0]
        >>> (bond.first, bond.second, bond.order, bond.leaving)
        (ComponentRef(instance='A', component=0), AtomSite(instance='A', component=1, atom='C'), 1, ((), ()))
    """
    if isinstance(entries, str | bytes | Mapping) or not isinstance(entries, Sequence):
        fail("value_invalid", RequestRef("token_bonds", str(entries)), reason="expected a sequence of token bonds")
    parsed: list[TokenBond] = []
    for index, entry in enumerate(entries):
        ref = RequestRef(f"token_bonds[{index}]", str(entry))
        if isinstance(entry, TokenBond):
            parsed.append(entry)
            continue
        if not isinstance(entry, Mapping):
            fail("value_invalid", ref, reason="expected a TokenBond or mapping")
        keys = set(entry)
        if keys - _BOND_KEYS or "first" not in entry or "second" not in entry:
            fail("value_invalid", ref, reason="expected first, second and optional order and leaving")
        order = 1 if entry.get("order") is None else entry["order"]
        leaving = ((), ()) if entry.get("leaving") is None else entry["leaving"]
        first = _parse_endpoint(entry["first"], RequestRef(f"token_bonds[{index}].first", str(entry["first"])))
        second = _parse_endpoint(entry["second"], RequestRef(f"token_bonds[{index}].second", str(entry["second"])))
        parsed.append(TokenBond(first=first, second=second, order=order, leaving=leaving))
    return tuple(parsed)


def resolve_token_bonds(
    token_bonds: Sequence[TokenBond | Mapping[str, Any]],
    recipe: Recipe,
    definitions: Mapping[str, ChemicalComponent],
) -> tuple[RecipeBond, ...]:
    r"""
    Resolve ``token_bonds`` against a construction ``Recipe`` and component ``definitions``.

    Each ``ComponentRef`` endpoint must target an exact standard single-token polymer residue with exactly one
    unlinked verified backbone port. Each ``AtomSite`` endpoint must target a heavy atom present in the component
    definition. Duplicate polymer junctions, self-bonds, and intra-token standard residue bonds are rejected.

    Args:
        token_bonds: Sequence of ``TokenBond`` objects or specification mappings.
        recipe: Target molecular recipe containing entities and instances.
        definitions: Mapping from CCD component identifier to ``ChemicalComponent``.

    Returns:
        Tuple of resolved ``RecipeBond`` instances with ``retention_basis=(True, True)``.

    Raises:
        InvalidRequestError: ``value_invalid`` when any endpoint or bond pair violates resolution rules.

    Examples:
        ```python
        resolved = resolve_token_bonds([{"first": ["A", 0], "second": ["A", 3]}], recipe, definitions.by_id)
        ```
    """
    bonds = parse_token_bonds(token_bonds)
    if not bonds:
        return ()

    resolved: list[RecipeBond] = []
    for index, bond in enumerate(bonds):
        ref = RequestRef(f"token_bonds[{index}]", str(bond))
        first_site, first_std = _resolve_recipe_endpoint(
            bond.first, recipe, definitions, RequestRef(f"token_bonds[{index}].first", str(bond.first))
        )
        second_site, second_std = _resolve_recipe_endpoint(
            bond.second, recipe, definitions, RequestRef(f"token_bonds[{index}].second", str(bond.second))
        )
        if first_site == second_site:
            fail("value_invalid", ref, reason="token bond endpoints must be distinct atoms")
        if (
            first_site.instance == second_site.instance
            and first_site.component == second_site.component
            and (first_std or second_std)
        ):
            fail("value_invalid", ref, reason="both endpoints map to the same residue token")
        if _matches_recipe_junction(first_site, second_site, recipe, definitions):
            fail("value_invalid", ref, reason="endpoints are already joined by a polymer junction")
        resolved.append(
            RecipeBond(
                first=first_site,
                second=second_site,
                order=bond.order,
                kind=BondKind.COVALENT,
                leaving=bond.leaving,
                retention_basis=(True, True),
            )
        )
    return tuple(resolved)


def token_bond_atom_pairs(
    system: MolecularSystem,
    token_bonds: Sequence[TokenBond | Mapping[str, Any]],
    *,
    layout: TokenLayout | None = None,
) -> NDArray[np.int64]:
    r"""
    Resolve ``token_bonds`` directly to canonical atom index pairs on a ``MolecularSystem``.

    Args:
        system: Molecular system containing the addressed instances, components, and atoms.
        token_bonds: Sequence of ``TokenBond`` objects or specification mappings.
        layout: Optional ``TokenLayout`` used to confirm that ``ComponentRef`` targets occupy a single residue token.

    Returns:
        ``int64`` array of shape ``(M, 2)`` containing canonical ``(atom_a, atom_b)`` index pairs.

    Raises:
        InvalidRequestError: ``value_invalid`` when any endpoint or bond pair cannot be validly resolved.

    Examples:
        ```python
        pairs = token_bond_atom_pairs(structure.system, [{"first": ["A", 0], "second": ["A", 3]}])
        ```
    """
    bonds = parse_token_bonds(token_bonds)
    if not bonds:
        return np.empty((0, 2), dtype=np.int64)

    s = system.arrays()
    atom_comp = pointer_to_index(s["component_atom_ptr"])
    comp_inst = pointer_to_index(s["instance_component_ptr"])
    classes = token_classes(system)
    previous_linked, next_linked, junction_pairs = _system_sequence_links(s, atom_comp, comp_inst)
    atom_names = system.text("atom", s["atom_symbol"])

    pairs: list[tuple[int, int]] = []
    for index, bond in enumerate(bonds):
        ref = RequestRef(f"token_bonds[{index}]", str(bond))
        ia, comp_a, std_a = _resolve_system_endpoint(
            system,
            s,
            classes,
            atom_names,
            previous_linked,
            next_linked,
            layout,
            bond.first,
            RequestRef(f"token_bonds[{index}].first", str(bond.first)),
        )
        ib, comp_b, std_b = _resolve_system_endpoint(
            system,
            s,
            classes,
            atom_names,
            previous_linked,
            next_linked,
            layout,
            bond.second,
            RequestRef(f"token_bonds[{index}].second", str(bond.second)),
        )
        if ia == ib:
            fail("value_invalid", ref, reason="token bond endpoints must be distinct atoms")
        if comp_a == comp_b and (std_a or std_b):
            fail("value_invalid", ref, reason="both endpoints map to the same residue token")
        if (min(ia, ib), max(ia, ib)) in junction_pairs:
            fail("value_invalid", ref, reason="endpoints are already joined by a polymer junction")
        pairs.append((ia, ib))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def apply_token_bonds(
    structure: Structure,
    token_bonds: Sequence[TokenBond | Mapping[str, Any]],
    *,
    library: ComponentLibrary | None = None,
    components: Mapping[str, ChemicalComponent] | None = None,
) -> tuple[Structure, Definitions | None]:
    r"""
    Return a structure with ``token_bonds`` added as covalent edges, preserving surviving observation columns.

    If every requested bond already exists in ``structure.system`` as a non-junction, non-cap known covalent edge
    with a compatible bond order, ``(structure, None)`` is returned immediately without consulting ``library``.

    Args:
        structure: Single-system input ``Structure``.
        token_bonds: Sequence of ``TokenBond`` objects or specification mappings.
        library: Component library for rebuilding when new bonds must be added (defaults to configured CCD).
        components: Optional caller-supplied component definitions merged at archive scope.

    Returns:
        ``(updated_structure, definitions)``, where ``definitions`` is ``None`` when no rebuild was needed.

    Raises:
        InvalidRequestError: ``value_invalid`` for batched or symmetry-external structures, or invalid bonds.
        InsufficientInformationError: ``component_not_in_library`` when rebuilding requires an unknown component.
        ContradictionError: ``read_conflicts`` when definitions or merged edge fields conflict.

    Examples:
        ```python
        cyclized, definitions = apply_token_bonds(
            structure, [{"first": ["A", 0], "second": ["A", 3]}], library=library
        )
        ```
    """
    bonds = parse_token_bonds(token_bonds)
    if not bonds:
        return structure, None

    system = structure.system
    s = system.arrays()
    if len(s["system_instance_ptr"]) > 2:
        fail(
            "value_invalid",
            RequestRef("structure", "batch"),
            reason="apply_token_bonds requires a single molecular system",
        )

    pairs = token_bond_atom_pairs(system, bonds)
    edge_map = _edge_lookup(s)
    if _all_bonds_present(s, edge_map, bonds, pairs):
        return structure, None

    if len(s["external_atom"]) > 0:
        fail(
            "value_invalid",
            RequestRef("structure", "external"),
            reason=(
                "cannot add token_bonds to a structure with external symmetry connections; declare them in the recipe"
            ),
        )

    base_recipe, instance_symbols = _reconstruct_recipe(system, s)
    lib = configured_library() if library is None else library
    caller = {} if components is None else dict(components)
    all_cids = sorted({cid for entity in base_recipe.entities.values() for cid in entity.components})
    for cid in sorted(set(all_cids) - set(caller)):
        get_component(cid, library=lib)
    defs = resolve_definitions(all_cids, DefinitionRows(MappingProxyType({})), lib, caller)
    def_conflicts = defs.records.where(kind=RecordKind.CONFLICT)
    if len(def_conflicts):
        fail("read_conflicts", conflicts=tuple(def_conflicts[k] for k in range(len(def_conflicts))))

    new_bonds = resolve_token_bonds(bonds, base_recipe, defs.by_id)
    kept_recipe_bonds, added_bonds, inherited = _partition_edges(system, s, instance_symbols, new_bonds)

    rebuild_recipe = Recipe(base_recipe.entities, base_recipe.instances, (*kept_recipe_bonds, *added_bonds))
    new_system, _, build_records = build_system(rebuild_recipe, lib, caller, inherited=inherited)
    build_conflicts = build_records.where(kind=RecordKind.CONFLICT)
    if len(build_conflicts):
        fail("read_conflicts", conflicts=tuple(build_conflicts[k] for k in range(len(build_conflicts))))

    new_system = _preserve_nonpolymer_entity_metadata(system, s, new_system)
    updated = _transfer_structure(structure, system, new_system)
    return updated, defs


def _parse_endpoint(site: object, ref: RequestRef) -> TokenBondEndpoint:
    if isinstance(site, AtomSite):
        _validate_instance(site.instance, ref)
        _validate_component(site.component, ref)
        _validate_atom_name(site.atom, ref)
        return site
    if isinstance(site, ComponentRef):
        _validate_instance(site.instance, ref)
        _validate_component(site.component, ref)
        return site
    if isinstance(site, Mapping):
        keys = set(site)
        if keys == _COMP_KEYS:
            _validate_instance(site["instance"], ref)
            _validate_component(site["component"], ref)
            return ComponentRef(site["instance"], site["component"])
        if keys == _SITE_KEYS:
            _validate_instance(site["instance"], ref)
            _validate_component(site["component"], ref)
            _validate_atom_name(site["atom"], ref)
            return AtomSite(site["instance"], site["component"], site["atom"])
        fail("value_invalid", ref, reason="expected {instance, component} or {instance, component, atom}")
    if isinstance(site, list | tuple):
        if len(site) == 2:
            _validate_instance(site[0], ref)
            _validate_component(site[1], ref)
            return ComponentRef(site[0], site[1])
        if len(site) == 3:
            _validate_instance(site[0], ref)
            _validate_component(site[1], ref)
            _validate_atom_name(site[2], ref)
            return AtomSite(site[0], site[1], site[2])
    fail(
        "value_invalid",
        ref,
        reason="expected [instance, component], [instance, component, atom], ComponentRef, AtomSite, or mapping",
    )


def _validate_instance(value: object, ref: RequestRef) -> None:
    if not isinstance(value, str) or not value or any(ch.isspace() for ch in value):
        fail("value_invalid", ref, reason="instance must be a nonempty string with no whitespace")


def _validate_component(value: object, ref: RequestRef) -> None:
    if type(value) is not int or value < 0:
        fail("value_invalid", ref, reason="component ordinal must be a nonnegative integer")


def _validate_atom_name(value: object, ref: RequestRef) -> None:
    if not isinstance(value, str) or not value.strip():
        fail("value_invalid", ref, reason="atom name must be a nonempty string")


def _parse_order(value: object, ref: RequestRef) -> int:
    if type(value) is not int or value not in range(1, 5):
        fail("value_invalid", ref, reason="bond order must be an integer from 1 to 4")
    return value


def _parse_leaving(value: object, ref: RequestRef) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 2:
        fail("value_invalid", ref, reason="leaving must be a 2-element sequence of atom-name sequences")
    sides: list[tuple[str, ...]] = []
    for side in value:
        if isinstance(side, str | bytes) or not isinstance(side, Sequence):
            fail("value_invalid", ref, reason="each leaving side must be a sequence of atom names")
        normalized: list[str] = []
        for atom in side:
            if not isinstance(atom, str) or not atom.strip():
                fail("value_invalid", ref, reason="leaving atom names must be nonempty strings")
            normalized.append(atom)
        sides.append(tuple(normalized))
    return (sides[0], sides[1])


def _is_known(value: int) -> bool:
    return bool(known(np.array([value], dtype=np.uint8))[0])


def _component_is_standard_single_token(
    entity: PolymerSequence | Molecule,
    component: ChemicalComponent,
) -> bool:
    if not isinstance(entity, PolymerSequence):
        return False
    rule = (
        FAMILY_TABLE.get((component.chem_comp_type or "").strip().upper())
        if _is_known(component.chem_comp_type_state)
        else None
    )
    own_monomer = rule[1] if rule is not None else MonomerType.NONE
    if not is_exact_standard_component(
        component.component_id, monomer_type=own_monomer, polymer_type=entity.polymer_type
    ):
        return False
    monomer = own_monomer if own_monomer != MonomerType.NONE else polymer_monomer_type(entity.polymer_type)
    centre = _CENTRE_ATOMS.get(monomer)
    return centre is not None and centre in component.atom_names


def _resolve_recipe_endpoint(
    endpoint: TokenBondEndpoint,
    recipe: Recipe,
    definitions: Mapping[str, ChemicalComponent],
    ref: RequestRef,
) -> tuple[AtomSite, bool]:
    entity_symbol = recipe.instances.get(endpoint.instance)
    if entity_symbol is None:
        fail("value_invalid", ref, reason=f"unknown instance {endpoint.instance!r}")
    entity = recipe.entities[entity_symbol]
    if endpoint.component >= len(entity.components):
        fail(
            "value_invalid",
            ref,
            reason=f"component index {endpoint.component} out of range for instance {endpoint.instance!r}",
        )
    component_id = entity.components[endpoint.component]
    if component_id not in definitions:
        fail("value_invalid", ref, reason=f"missing component definition {component_id!r}")
    comp = definitions[component_id]
    is_standard = _component_is_standard_single_token(entity, comp)

    if isinstance(endpoint, ComponentRef):
        if not is_standard:
            fail(
                "value_invalid",
                ref,
                reason=(
                    f"token-level endpoint [{endpoint.instance!r}, {endpoint.component}] is only supported for "
                    f"exact standard polymer residues; component {component_id!r} is tokenized per atom, "
                    "so specify [instance, component, atom]"
                ),
            )
        assert isinstance(entity, PolymerSequence)
        previous_linked = endpoint.component > 0 and (entity.linked is None or entity.linked[endpoint.component - 1])
        next_linked = endpoint.component < len(entity.components) - 1 and (
            entity.linked is None or entity.linked[endpoint.component]
        )
        record = component_ports(comp)
        open_sides: list[str] = []
        if not previous_linked and record.status[0] == PortStatus.VERIFIED:
            open_sides.append(comp.atom_names[record.previous])
        if not next_linked and record.status[1] == PortStatus.VERIFIED:
            open_sides.append(comp.atom_names[record.next])
        if len(open_sides) == 1:
            return AtomSite(endpoint.instance, endpoint.component, open_sides[0]), True
        if len(open_sides) == 2:
            fail(
                "value_invalid",
                ref,
                reason=(
                    "standard residue has both previous and next backbone ports open; "
                    "specify [instance, component, atom] explicitly"
                ),
            )
        if previous_linked and next_linked:
            fail(
                "value_invalid",
                ref,
                reason=(
                    f"internal residue [{endpoint.instance!r}, {endpoint.component}] has no open backbone port; "
                    "specify [instance, component, atom] explicitly"
                ),
            )
        fail(
            "value_invalid",
            ref,
            reason=f"residue [{endpoint.instance!r}, {endpoint.component}] has no verified open backbone port",
        )

    if endpoint.atom not in comp.atom_names:
        fail(
            "value_invalid",
            ref,
            reason=f"unknown atom {endpoint.atom!r} on component {component_id!r}",
        )
    atom_index = comp.atom_names.index(endpoint.atom)
    if int(comp.element[atom_index]) == 1:
        fail("value_invalid", ref, reason=f"token_bonds endpoint {endpoint.atom!r} must be a heavy atom")
    return endpoint, is_standard


def _matches_recipe_junction(
    first_site: AtomSite,
    second_site: AtomSite,
    recipe: Recipe,
    definitions: Mapping[str, ChemicalComponent],
) -> bool:
    if first_site.instance != second_site.instance:
        return False
    if abs(first_site.component - second_site.component) != 1:
        return False
    entity = recipe.entities[recipe.instances[first_site.instance]]
    if not isinstance(entity, PolymerSequence):
        return False
    left_site, right_site = (
        (first_site, second_site) if first_site.component < second_site.component else (second_site, first_site)
    )
    left_idx = left_site.component
    if entity.linked is not None and not entity.linked[left_idx]:
        return False
    left_comp = definitions[entity.components[left_idx]]
    right_comp = definitions[entity.components[left_idx + 1]]
    capped = {left_comp.component_id, right_comp.component_id} & set(TERMINAL_CAPS)
    if capped:
        pairing = cap_link(left_comp, right_comp)
        if pairing is None:
            return False
        cap_atom, port = pairing
        cap = TERMINAL_CAPS.get(left_comp.component_id)
        left_atom_idx, right_atom_idx = (cap_atom, port) if cap is not None and cap.side == "next" else (port, cap_atom)
        return (left_site.atom, right_site.atom) == (
            left_comp.atom_names[left_atom_idx],
            right_comp.atom_names[right_atom_idx],
        )
    family = POLYMER_FAMILIES.get(entity.polymer_type)
    j_ports = junction_ports(left_comp, right_comp, family) if family is not None else None
    if j_ports is None or j_ports[0] < 0 or j_ports[1] < 0:
        return False
    return (left_site.atom, right_site.atom) == (
        left_comp.atom_names[j_ports[0]],
        right_comp.atom_names[j_ports[1]],
    )


def _system_sequence_links(
    s: Mapping[str, NDArray[Any]],
    atom_comp: NDArray[np.int64],
    comp_inst: NDArray[np.int64],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], set[tuple[int, int]]]:
    n_comp = len(s["component_symbol"])
    previous_linked = np.zeros(n_comp, dtype=bool)
    next_linked = np.zeros(n_comp, dtype=bool)
    junction_pairs: set[tuple[int, int]] = set()
    first, second = s["edge_index"].astype(np.int64)
    seq_edges = np.flatnonzero(np.isin(s["bond_origin"], _SEQUENCE_ORIGINS))
    for edge in seq_edges.tolist():
        u, v = int(first[edge]), int(second[edge])
        junction_pairs.add((min(u, v), max(u, v)))
        ca, cb = int(atom_comp[u]), int(atom_comp[v])
        if comp_inst[ca] == comp_inst[cb] and abs(ca - cb) == 1:
            left = min(ca, cb)
            next_linked[left] = True
            previous_linked[left + 1] = True
    return previous_linked, next_linked, junction_pairs


def _resolve_system_endpoint(
    system: MolecularSystem,
    s: Mapping[str, NDArray[Any]],
    classes: Any,
    atom_names: NDArray[np.str_],
    previous_linked: NDArray[np.bool_],
    next_linked: NDArray[np.bool_],
    layout: TokenLayout | None,
    endpoint: TokenBondEndpoint,
    ref: RequestRef,
) -> tuple[int, int, bool]:
    inst_idx = int(system.instance_index([endpoint.instance])[0])
    if inst_idx < 0:
        fail("value_invalid", ref, reason=f"unknown instance {endpoint.instance!r}")
    inst_start = int(s["instance_component_ptr"][inst_idx])
    inst_stop = int(s["instance_component_ptr"][inst_idx + 1])
    if endpoint.component >= inst_stop - inst_start:
        fail(
            "value_invalid",
            ref,
            reason=f"component index {endpoint.component} out of range for instance {endpoint.instance!r}",
        )
    comp_idx = inst_start + endpoint.component
    comp_start = int(s["component_atom_ptr"][comp_idx])
    comp_stop = int(s["component_atom_ptr"][comp_idx + 1])
    monomer = MonomerType(int(CLASS_MONOMER[int(classes.token[comp_idx])]))
    centre_name = _CENTRE_ATOMS.get(monomer)
    has_centre = centre_name is not None and bool(
        ((atom_names[comp_start:comp_stop] == centre_name) & (s["atomic_number"][comp_start:comp_stop] != 1)).any()
    )
    is_standard = int(classes.encoding[comp_idx]) == Encoding.EXACT and int(monomer) > 0 and has_centre
    if is_standard and layout is not None:
        comp_tokens = np.unique(layout.atom_token[comp_start:comp_stop])
        comp_tokens = comp_tokens[comp_tokens >= 0]
        is_standard = len(comp_tokens) == 1 and bool(layout.token_is_residue[int(comp_tokens[0])])

    if isinstance(endpoint, ComponentRef):
        if not is_standard:
            comp_id = str(system.symbols()["component"][int(s["component_symbol"][comp_idx])])
            fail(
                "value_invalid",
                ref,
                reason=(
                    f"token-level endpoint [{endpoint.instance!r}, {endpoint.component}] is only supported for "
                    f"exact standard polymer residues; component {comp_id!r} is tokenized per atom, "
                    "so specify [instance, component, atom]"
                ),
            )
        open_sides: list[int] = []
        if not previous_linked[comp_idx] and int(s["component_port"][comp_idx, 0]) >= 0:
            open_sides.append(int(s["component_port"][comp_idx, 0]))
        if not next_linked[comp_idx] and int(s["component_port"][comp_idx, 1]) >= 0:
            open_sides.append(int(s["component_port"][comp_idx, 1]))
        if len(open_sides) == 1:
            return open_sides[0], comp_idx, True
        if len(open_sides) == 2:
            fail(
                "value_invalid",
                ref,
                reason=(
                    "standard residue has both previous and next backbone ports open; "
                    "specify [instance, component, atom] explicitly"
                ),
            )
        if previous_linked[comp_idx] and next_linked[comp_idx]:
            fail(
                "value_invalid",
                ref,
                reason=(
                    f"internal residue [{endpoint.instance!r}, {endpoint.component}] has no open backbone port; "
                    "specify [instance, component, atom] explicitly"
                ),
            )
        fail(
            "value_invalid",
            ref,
            reason=f"residue [{endpoint.instance!r}, {endpoint.component}] has no verified open backbone port",
        )

    atom_idx = int(system.atom_index([endpoint])[0])
    if atom_idx < 0:
        fail(
            "value_invalid",
            ref,
            reason=f"unknown atom {endpoint.atom!r} on {endpoint.instance!r}:{endpoint.component}",
        )
    if int(s["atomic_number"][atom_idx]) == 1:
        fail("value_invalid", ref, reason=f"token_bonds endpoint {endpoint.atom!r} must be a heavy atom")
    return atom_idx, comp_idx, is_standard


def _edge_lookup(s: Mapping[str, NDArray[Any]]) -> dict[tuple[int, int], int]:
    first, second = s["edge_index"].astype(np.int64)
    return {(min(int(u), int(v)), max(int(u), int(v))): idx for idx, (u, v) in enumerate(zip(first, second))}


def _all_bonds_present(
    s: Mapping[str, NDArray[Any]],
    edge_map: Mapping[tuple[int, int], int],
    bonds: Sequence[TokenBond],
    pairs: NDArray[np.int64],
) -> bool:
    for bond, pair in zip(bonds, pairs.tolist()):
        key = (min(pair[0], pair[1]), max(pair[0], pair[1]))
        edge = edge_map.get(key)
        if edge is None:
            return False
        if int(s["bond_origin"][edge]) in _SEQUENCE_ORIGINS:
            return False
        if not (
            _is_known(int(s["bond_kind_state"][edge]))
            and int(s["bond_kind"][edge]) == BondKind.COVALENT
            and _is_known(int(s["bond_order_state"][edge]))
            and int(s["bond_order"][edge]) == bond.order
        ):
            return False
    return True


def _reconstruct_recipe(system: MolecularSystem, s: Mapping[str, NDArray[Any]]) -> tuple[Recipe, tuple[str, ...]]:
    entity_symbols = tuple(system.text("entity", s["entity_symbol"]).tolist())
    instance_symbols = tuple(system.text("instance", s["instance_symbol"]).tolist())
    comp_ids_all = system.text("component", s["component_symbol"]).tolist()
    atom_comp = pointer_to_index(s["component_atom_ptr"])
    comp_inst = pointer_to_index(s["instance_component_ptr"])
    _, next_linked, _ = _system_sequence_links(s, atom_comp, comp_inst)

    entity_instances: list[list[int]] = [[] for _ in entity_symbols]
    for inst_idx, entity_idx in enumerate(s["instance_entity"].tolist()):
        entity_instances[int(entity_idx)].append(inst_idx)

    entities: dict[str, PolymerSequence | Molecule] = {}
    for entity_idx, entity_sym in enumerate(entity_symbols):
        inst_rows = entity_instances[entity_idx]
        if not inst_rows:
            fail("value_invalid", RequestRef("entity", entity_sym), reason="entity has no instances")
        first_inst = inst_rows[0]
        f_start, f_stop = int(s["instance_component_ptr"][first_inst]), int(s["instance_component_ptr"][first_inst + 1])
        components = tuple(comp_ids_all[f_start:f_stop])
        for inst_idx in inst_rows[1:]:
            start, stop = int(s["instance_component_ptr"][inst_idx]), int(s["instance_component_ptr"][inst_idx + 1])
            if tuple(comp_ids_all[start:stop]) != components:
                fail(
                    "value_invalid",
                    RequestRef("entity", entity_sym),
                    reason="instances of the same entity have different component sequences",
                )
        etype_known = _is_known(int(s["entity_type_state"][entity_idx]))
        etype = EntityType(int(s["entity_type"][entity_idx])) if etype_known else None
        if etype == EntityType.POLYMER:
            link_patterns = [
                tuple(
                    bool(next_linked[int(s["instance_component_ptr"][inst_idx]) + pos])
                    for pos in range(max(len(components) - 1, 0))
                )
                for inst_idx in inst_rows
            ]
            linked = link_patterns[0]
            if any(pattern != linked for pattern in link_patterns[1:]):
                fail(
                    "value_invalid",
                    RequestRef("entity", entity_sym),
                    reason="instances of the same polymer entity disagree on backbone linkages",
                )
            ptype_code = int(s["entity_polymer_type"][entity_idx])
            if _is_known(int(s["entity_polymer_type_state"][entity_idx])) and ptype_code >= 0:
                polymer_type = str(system.symbols()["polymer_type"][ptype_code])
            elif any(linked):
                fail(
                    "value_invalid",
                    RequestRef("entity", entity_sym),
                    reason="linked polymer entity has unknown polymer_type",
                )
            else:
                polymer_type = "other"
            entities[entity_sym] = PolymerSequence(polymer_type, components, linked)
        else:
            entities[entity_sym] = Molecule(components)

    instances = {
        inst_sym: entity_symbols[int(s["instance_entity"][inst_idx])]
        for inst_idx, inst_sym in enumerate(instance_symbols)
    }
    return Recipe(entities, instances), instance_symbols


def _site_pair_key(first: AtomSite, second: AtomSite) -> tuple[tuple[str, int, str], tuple[str, int, str]]:
    a = (first.instance, first.component, first.atom)
    b = (second.instance, second.component, second.atom)
    return (a, b) if a <= b else (b, a)


def _atom_site_of(
    atom_idx: int,
    s: Mapping[str, NDArray[Any]],
    atom_comp: NDArray[np.int64],
    comp_inst: NDArray[np.int64],
    instance_symbols: tuple[str, ...],
    atom_table: tuple[str, ...],
) -> AtomSite:
    comp_idx = int(atom_comp[atom_idx])
    inst_idx = int(comp_inst[comp_idx])
    ordinal = comp_idx - int(s["instance_component_ptr"][inst_idx])
    return AtomSite(instance_symbols[inst_idx], ordinal, atom_table[int(s["atom_symbol"][atom_idx])])


def _edge_leaving(
    edge: int,
    s: Mapping[str, NDArray[Any]],
    atom_table: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    start = int(s["bond_declared_leaving_ptr"][edge])
    stop = int(s["bond_declared_leaving_ptr"][edge + 1])
    codes = s["bond_declared_leaving"][start:stop].tolist()
    sides = s["bond_declared_leaving_side"][start:stop].tolist()
    side0 = tuple(atom_table[int(code)] for code, side in zip(codes, sides) if int(side) == 0)
    side1 = tuple(atom_table[int(code)] for code, side in zip(codes, sides) if int(side) == 1)
    return (side0, side1)


def _partition_edges(
    system: MolecularSystem,
    s: Mapping[str, NDArray[Any]],
    instance_symbols: tuple[str, ...],
    new_bonds: tuple[RecipeBond, ...],
) -> tuple[tuple[RecipeBond, ...], tuple[RecipeBond, ...], InheritedEdges | None]:
    atom_comp = pointer_to_index(s["component_atom_ptr"])
    comp_inst = pointer_to_index(s["instance_component_ptr"])
    atom_table = system.symbols()["atom"]
    conn_table = system.symbols()["connection_type"]
    first_arr, second_arr = s["edge_index"].astype(np.int64)

    junction_keys: set[tuple[tuple[str, int, str], tuple[str, int, str]]] = set()
    existing_records: list[tuple[int, AtomSite, AtomSite, tuple[tuple[str, ...], tuple[str, ...]]]] = []
    existing_by_key: dict[
        tuple[tuple[str, int, str], tuple[str, int, str]],
        tuple[int, AtomSite, AtomSite, tuple[tuple[str, ...], tuple[str, ...]]],
    ] = {}

    for edge in range(len(first_arr)):
        origin = int(s["bond_origin"][edge])
        if origin == BondOrigin.REFERENCE:
            continue
        site_a = _atom_site_of(int(first_arr[edge]), s, atom_comp, comp_inst, instance_symbols, atom_table)
        site_b = _atom_site_of(int(second_arr[edge]), s, atom_comp, comp_inst, instance_symbols, atom_table)
        key = _site_pair_key(site_a, site_b)
        if origin in _SEQUENCE_ORIGINS:
            junction_keys.add(key)
            continue
        record = (edge, site_a, site_b, _edge_leaving(edge, s, atom_table))
        existing_records.append(record)
        existing_by_key[key] = record

    superseded: set[int] = set()
    added_bonds: list[RecipeBond] = []
    for bond in new_bonds:
        key = _site_pair_key(bond.first, bond.second)
        ref = RequestRef("token_bonds", f"{bond.first} {bond.second}")
        if key in junction_keys:
            fail("value_invalid", ref, reason="endpoints are already joined by a polymer junction")
        existing = existing_by_key.get(key)
        if existing is not None:
            edge, site_a, _site_b, old_leaving = existing
            kind_known = _is_known(int(s["bond_kind_state"][edge]))
            kind_val = int(s["bond_kind"][edge])
            order_known = _is_known(int(s["bond_order_state"][edge]))
            order_val = int(s["bond_order"][edge])
            if kind_known and kind_val != BondKind.COVALENT:
                fail("value_invalid", ref, reason="endpoints are already joined by a non-covalent bond")
            if kind_known and order_known:
                if order_val != bond.order:
                    fail(
                        "value_invalid",
                        ref,
                        reason=f"token bond order {bond.order} conflicts with existing bond order {order_val}",
                    )
                continue
            superseded.add(edge)
            oriented_old = old_leaving if bond.first == site_a else (old_leaving[1], old_leaving[0])
            merged_leaving = (
                bond.leaving[0] if bond.leaving[0] else oriented_old[0],
                bond.leaving[1] if bond.leaving[1] else oriented_old[1],
            )
            added_bonds.append(
                RecipeBond(
                    first=bond.first,
                    second=bond.second,
                    order=bond.order,
                    kind=BondKind.COVALENT,
                    leaving=merged_leaving,
                    retention_basis=(True, True),
                )
            )
            continue
        added_bonds.append(bond)

    kept_recipe_bonds: list[RecipeBond] = []
    inherited_indices: list[int] = []
    inherited_first: list[AtomSite] = []
    inherited_second: list[AtomSite] = []
    inherited_leaving: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    inherited_types: list[str | None] = []
    for edge, site_a, site_b, old_leaving in existing_records:
        if edge in superseded:
            continue
        origin = int(s["bond_origin"][edge])
        if (
            origin == BondOrigin.RECIPE
            and _is_known(int(s["bond_kind_state"][edge]))
            and int(s["bond_kind"][edge]) == BondKind.COVALENT
            and int(s["bond_order_state"][edge]) == _KNOWN_DECLARED
        ):
            kept_recipe_bonds.append(
                RecipeBond(
                    first=site_a,
                    second=site_b,
                    order=int(s["bond_order"][edge]),
                    kind=BondKind.COVALENT,
                    leaving=old_leaving,
                    retention_basis=(True, True),
                )
            )
        else:
            inherited_indices.append(edge)
            inherited_first.append(site_a)
            inherited_second.append(site_b)
            inherited_leaving.append(old_leaving)
            code = int(s["bond_connection_type"][edge])
            inherited_types.append(None if code < 0 else conn_table[code])

    inherited: InheritedEdges | None = None
    if inherited_indices:
        idx = np.array(inherited_indices, dtype=np.int64)
        inherited = InheritedEdges(
            first=tuple(inherited_first),
            second=tuple(inherited_second),
            columns={column: s[column][idx] for column in INHERITED_COLUMNS},
            connection_type=tuple(inherited_types),
            leaving=tuple(inherited_leaving),
        )
    return tuple(kept_recipe_bonds), tuple(added_bonds), inherited


def _preserve_nonpolymer_entity_metadata(
    old_system: MolecularSystem,
    old_s: Mapping[str, NDArray[Any]],
    new_system: MolecularSystem,
) -> MolecularSystem:
    nonpolymer = [
        idx
        for idx in range(len(old_s["entity_symbol"]))
        if not (
            _is_known(int(old_s["entity_type_state"][idx])) and int(old_s["entity_type"][idx]) == EntityType.POLYMER
        )
    ]
    if not nonpolymer:
        return new_system

    arrays = new_system.build()
    cols = arrays.columns
    symbols = dict(arrays.symbols)
    polymer_types = list(symbols["polymer_type"])
    old_polymer_types = old_system.symbols()["polymer_type"]
    changed = False
    for idx in nonpolymer:
        old_code = int(old_s["entity_polymer_type"][idx])
        if old_code >= 0:
            text = old_polymer_types[old_code]
            if text not in polymer_types:
                polymer_types.append(text)
            mapped_code = polymer_types.index(text)
        else:
            mapped_code = -1
        updates = (
            ("entity_type", int(old_s["entity_type"][idx])),
            ("entity_type_state", int(old_s["entity_type_state"][idx])),
            ("entity_polymer_type", mapped_code),
            ("entity_polymer_type_state", int(old_s["entity_polymer_type_state"][idx])),
            ("entity_nstd_linkage", int(old_s["entity_nstd_linkage"][idx])),
            ("entity_nstd_linkage_state", int(old_s["entity_nstd_linkage_state"][idx])),
        )
        for name, value in updates:
            if int(cols[name][idx]) != value:
                cols[name][idx] = value
                changed = True
    if not changed:
        return new_system
    symbols["polymer_type"] = tuple(polymer_types)
    return MolecularSystem.from_arrays(type(arrays)(symbols, cols))


def _transfer_structure(structure: Structure, old_system: MolecularSystem, new_system: MolecularSystem) -> Structure:
    old_s = old_system.arrays()
    new_s = new_system.arrays()
    old_atom_comp = pointer_to_index(old_s["component_atom_ptr"])
    old_comp_inst = pointer_to_index(old_s["instance_component_ptr"])
    old_atom_table = old_system.symbols()["atom"]
    old_lookup: dict[tuple[int, int, str], int] = {}
    for old_idx in range(len(old_s["atom_symbol"])):
        comp_idx = int(old_atom_comp[old_idx])
        inst_idx = int(old_comp_inst[comp_idx])
        ordinal = comp_idx - int(old_s["instance_component_ptr"][inst_idx])
        old_lookup[(inst_idx, ordinal, old_atom_table[int(old_s["atom_symbol"][old_idx])])] = old_idx

    new_atom_comp = pointer_to_index(new_s["component_atom_ptr"])
    new_comp_inst = pointer_to_index(new_s["instance_component_ptr"])
    new_atom_table = new_system.symbols()["atom"]
    mapping = np.full(len(new_s["atom_symbol"]), -1, dtype=np.int64)
    for new_idx in range(len(new_s["atom_symbol"])):
        comp_idx = int(new_atom_comp[new_idx])
        inst_idx = int(new_comp_inst[comp_idx])
        ordinal = comp_idx - int(new_s["instance_component_ptr"][inst_idx])
        mapping[new_idx] = old_lookup.get(
            (inst_idx, ordinal, new_atom_table[int(new_s["atom_symbol"][new_idx])]),
            -1,
        )

    old_struct = structure.build()
    defaults = Structure.unobserved(new_system).build().columns
    new_cols = dict(old_struct.columns)
    surviving = mapping >= 0
    old_indices = mapping[surviving]
    for name, (_, axis, *_) in STRUCTURE_COLUMNS.items():
        if axis != "atom":
            continue
        column = defaults[name].copy()
        column[surviving] = old_struct.columns[name][old_indices]
        new_cols[name] = column
    return Structure.from_arrays(new_system, StructureArrays(old_struct.symbols, new_cols))


__all__ = [
    "TokenBond",
    "TokenBondEndpoint",
    "apply_token_bonds",
    "parse_token_bonds",
    "resolve_token_bonds",
    "token_bond_atom_pairs",
]
