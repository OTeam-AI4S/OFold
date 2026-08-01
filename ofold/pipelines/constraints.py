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

r"""User distance and contact restraints for the OFold pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..data.molecular import AtomSite, MolecularSystem, MonomerType
from ..data.structure import Structure
from ..data.tokenization import CLASS_MONOMER, Encoding, token_classes
from ..errors import RequestRef, fail


@dataclass(frozen=True, slots=True)
class ContactConstraint:
    r"""
    A distance restraint between two named atoms.

    Attributes:
        first: First restrained atom.
        second: Second restrained atom.
        min_distance: Lower bound in angstroms.
        max_distance: Upper bound in angstroms.
        weight: Positive restraint weight.
    """

    first: AtomSite
    second: AtomSite
    min_distance: float = 0.0
    max_distance: float = 8.0
    weight: float = 1.0

    def __post_init__(self) -> None:
        first = _parse_atom_site(self.first, RequestRef("ContactConstraint.first", str(self.first)))
        second = _parse_atom_site(self.second, RequestRef("ContactConstraint.second", str(self.second)))
        min_distance = _finite_number(
            self.min_distance,
            RequestRef("ContactConstraint.min_distance", str(self.min_distance)),
            name="min_distance",
        )
        max_distance = _finite_number(
            self.max_distance,
            RequestRef("ContactConstraint.max_distance", str(self.max_distance)),
            name="max_distance",
        )
        weight = _finite_number(
            self.weight,
            RequestRef("ContactConstraint.weight", str(self.weight)),
            name="weight",
        )
        if min_distance < 0.0:
            fail(
                "value_invalid",
                RequestRef("ContactConstraint.min_distance", str(self.min_distance)),
                reason="min_distance must be nonnegative",
            )
        if min_distance > max_distance:
            fail(
                "value_invalid",
                RequestRef("ContactConstraint", str(self)),
                reason="min_distance must not exceed max_distance",
            )
        if weight <= 0.0:
            fail(
                "value_invalid",
                RequestRef("ContactConstraint.weight", str(self.weight)),
                reason="weight must be positive",
            )
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)
        object.__setattr__(self, "min_distance", min_distance)
        object.__setattr__(self, "max_distance", max_distance)
        object.__setattr__(self, "weight", weight)


def load_constraints(path: str | PathLike[str] | Mapping[str, Any] | Sequence[Any]) -> tuple[ContactConstraint, ...]:
    r"""
    Load distance restraints from JSON, a mapping, or a sequence of contact entries.

    A top-level object accepts ``contacts`` and ``interfaces`` lists. Contacts are
    flattened before interfaces, preserving input order. A bare list is read as
    contacts.

    Args:
        path: Path to a JSON file, an already loaded mapping, or a sequence of
            contact entries.

    Returns:
        The validated constraints in input order.

    Raises:
        InvalidRequestError: ``value_invalid`` when the input or any entry is malformed.
    """
    if isinstance(path, Mapping):
        data: Any = path
    elif isinstance(path, str | PathLike):
        location = Path(path).expanduser()
        try:
            data = json.loads(location.read_text())
        except (OSError, json.JSONDecodeError) as error:
            fail(
                "value_invalid",
                RequestRef("constraints", str(location)),
                reason=f"invalid constraints file: {error}",
            )
    elif isinstance(path, Sequence):
        data = path
    else:
        fail("value_invalid", RequestRef("constraints", str(path)), reason="expected a path, mapping or list")

    if isinstance(data, Sequence) and not isinstance(data, str | bytes | bytearray):
        entries = data
        return tuple(_load_contact(entry, index) for index, entry in enumerate(entries))
    if not isinstance(data, Mapping):
        fail("value_invalid", RequestRef("constraints", str(data)), reason="expected a top-level object or list")

    unknown = set(data) - {"contacts", "interfaces"}
    if unknown:
        fail(
            "value_invalid",
            RequestRef("constraints", str(data)),
            reason=f"unknown top-level keys: {sorted(map(str, unknown))}",
        )
    if "contacts" not in data and "interfaces" not in data:
        fail("value_invalid", RequestRef("constraints", str(data)), reason="expected contacts or interfaces")
    contacts = data.get("contacts", [])
    interfaces = data.get("interfaces", [])
    if not isinstance(contacts, list):
        fail("value_invalid", RequestRef("contacts", str(contacts)), reason="expected a list")
    if not isinstance(interfaces, list):
        fail("value_invalid", RequestRef("interfaces", str(interfaces)), reason="expected a list")

    constraints: list[ContactConstraint] = [_load_contact(entry, index) for index, entry in enumerate(contacts)]
    for index, entry in enumerate(interfaces):
        constraints.extend(_load_interface(entry, index))
    return tuple(constraints)


def resolve_constraint_atoms(constraints: Sequence[ContactConstraint], system: MolecularSystem) -> NDArray[np.int64]:
    r"""
    Resolve each constraint endpoint to its canonical system atom index.

    Args:
        constraints: Restraints to resolve.
        system: Molecular system whose instance, component and atom names are matched.

    Returns:
        Atom indices with shape ``(2, M)`` and dtype ``int64``.

    Raises:
        InvalidRequestError: ``value_invalid`` when an endpoint names an unknown
            instance, component ordinal, or atom.
    """
    instance_names = system.text("instance", system.instance_symbol)
    instance_ptr = system.instance_component_ptr
    component_ptr = system.component_atom_ptr
    atom_names = system.text("atom", system.atom_symbol)
    rows = np.zeros((2, len(constraints)), dtype=np.int64)
    for column, constraint in enumerate(constraints):
        for row, site in enumerate((constraint.first, constraint.second)):
            ref = RequestRef(
                f"constraints[{column}].{'first' if row == 0 else 'second'}",
                f"{site.instance}:{site.component}:{site.atom}",
            )
            instances = np.flatnonzero(instance_names == site.instance)
            if len(instances) == 0:
                fail("value_invalid", ref, reason="unknown instance")
            if len(instances) > 1:
                fail("value_invalid", ref, reason="ambiguous instance")
            instance = int(instances[0])
            start, stop = int(instance_ptr[instance]), int(instance_ptr[instance + 1])
            if site.component >= stop - start:
                fail("value_invalid", ref, reason="unknown component")
            component = start + site.component
            atom_start, atom_stop = int(component_ptr[component]), int(component_ptr[component + 1])
            names = atom_names[atom_start:atom_stop]
            atoms = np.flatnonzero(names == site.atom)
            if len(atoms) == 0:
                fail("value_invalid", ref, reason="unknown atom")
            rows[row, column] = atom_start + int(atoms[0])
    return rows


def _finite_number(value: object, ref: RequestRef, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        fail("value_invalid", ref, reason=f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        fail("value_invalid", ref, reason=f"{name} must be finite")
    return number


def _parse_atom_site(site: object, ref: RequestRef) -> AtomSite:
    if isinstance(site, AtomSite):
        return _validate_atom_site(site, ref)
    if isinstance(site, Mapping):
        if set(site) != {"instance", "component", "atom"}:
            fail("value_invalid", ref, reason="expected instance, component and atom")
        return _validate_atom_site(
            AtomSite(site["instance"], site["component"], site["atom"]),  # type: ignore[arg-type]
            ref,
        )
    if not isinstance(site, list | tuple) or len(site) != 3:
        fail("value_invalid", ref, reason="expected [instance, component index, atom name]")
    return _validate_atom_site(AtomSite(site[0], site[1], site[2]), ref)  # type: ignore[arg-type]


def _validate_atom_site(site: object, ref: RequestRef) -> AtomSite:
    if not isinstance(site, AtomSite):
        fail("value_invalid", ref, reason="expected an AtomSite")
    if not isinstance(site.instance, str) or not site.instance:
        fail("value_invalid", ref, reason="expected a nonempty instance name")
    if type(site.component) is not int or site.component < 0:
        fail("value_invalid", ref, reason="component ordinal must be a nonnegative integer")
    if not isinstance(site.atom, str) or not site.atom:
        fail("value_invalid", ref, reason="expected a nonempty atom name")
    return site


def _pick(entry: Mapping[str, Any], primary: str, alias: str, default: Any, ref: RequestRef) -> Any:
    if primary in entry and alias in entry:
        fail("value_invalid", ref, reason=f"expected only one of {primary} and {alias}")
    if primary in entry:
        return entry[primary]
    if alias in entry:
        return entry[alias]
    return default


def _load_contact(entry: object, index: int) -> ContactConstraint:
    ref = RequestRef(f"contacts[{index}]", str(entry))
    if isinstance(entry, ContactConstraint):
        return entry
    if not isinstance(entry, Mapping):
        fail("value_invalid", ref, reason="expected a contact object")
    allowed = {"first", "second", "min_distance", "max_distance", "min", "max", "weight"}
    unknown = set(entry) - allowed
    if unknown:
        fail("value_invalid", ref, reason=f"unknown keys: {sorted(map(str, unknown))}")
    if "first" not in entry or "second" not in entry:
        fail("value_invalid", ref, reason="both endpoints are required")
    first = _parse_atom_site(entry["first"], RequestRef(f"{ref.argument}.first", str(entry["first"])))
    second = _parse_atom_site(entry["second"], RequestRef(f"{ref.argument}.second", str(entry["second"])))
    minimum = _pick(entry, "min_distance", "min", 0.0, ref)
    maximum = _pick(entry, "max_distance", "max", 8.0, ref)
    weight = entry.get("weight", 1.0)
    return ContactConstraint(first, second, minimum, maximum, weight)


def _load_interface(entry: object, index: int) -> tuple[ContactConstraint, ...]:
    ref = RequestRef(f"interfaces[{index}]", str(entry))
    if not isinstance(entry, Mapping):
        fail("value_invalid", ref, reason="expected an interface object")
    allowed = {
        "first_instance",
        "second_instance",
        "first",
        "second",
        "pairs",
        "first_residues",
        "second_residues",
        "min_distance",
        "max_distance",
        "min",
        "max",
        "weight",
    }
    unknown = set(entry) - allowed
    if unknown:
        fail("value_invalid", ref, reason=f"unknown keys: {sorted(map(str, unknown))}")
    first_instance = _pick(entry, "first_instance", "first", None, ref)
    second_instance = _pick(entry, "second_instance", "second", None, ref)
    if not isinstance(first_instance, str) or not first_instance:
        fail("value_invalid", ref, reason="first_instance must be a nonempty string")
    if not isinstance(second_instance, str) or not second_instance:
        fail("value_invalid", ref, reason="second_instance must be a nonempty string")
    minimum = _pick(entry, "min_distance", "min", 0.0, ref)
    maximum = _pick(entry, "max_distance", "max", 8.0, ref)
    weight = entry.get("weight", 1.0)

    pairs: list[tuple[AtomSite, AtomSite]] = []
    if "pairs" in entry:
        if "first_residues" in entry or "second_residues" in entry:
            fail("value_invalid", ref, reason="use pairs or residue lists, not both")
        raw_pairs = entry["pairs"]
        if not isinstance(raw_pairs, list):
            fail("value_invalid", RequestRef(f"{ref.argument}.pairs", str(raw_pairs)), reason="expected a list")
        for pair_index, pair in enumerate(raw_pairs):
            pair_ref = RequestRef(f"{ref.argument}.pairs[{pair_index}]", str(pair))
            if isinstance(pair, Mapping):
                if set(pair) != {"first", "second"}:
                    fail("value_invalid", pair_ref, reason="expected first and second endpoints")
                first_spec, second_spec = pair["first"], pair["second"]
            elif isinstance(pair, list | tuple) and len(pair) == 2:
                first_spec, second_spec = pair
            else:
                fail("value_invalid", pair_ref, reason="expected two site specs")
            first = _parse_atom_site(first_spec, RequestRef(f"{pair_ref.argument}.first", str(first_spec)))
            second = _parse_atom_site(second_spec, RequestRef(f"{pair_ref.argument}.second", str(second_spec)))
            pairs.append((first, second))
    else:
        if "first_residues" not in entry or "second_residues" not in entry:
            fail("value_invalid", ref, reason="expected pairs or first_residues and second_residues")
        first_residues = entry["first_residues"]
        second_residues = entry["second_residues"]
        if not isinstance(first_residues, list) or not isinstance(second_residues, list):
            fail("value_invalid", ref, reason="expected first_residues and second_residues lists")
        first_sites = [
            _residue_site(spec, first_instance, RequestRef(f"{ref.argument}.first_residues[{i}]", str(spec)))
            for i, spec in enumerate(first_residues)
        ]
        second_sites = [
            _residue_site(spec, second_instance, RequestRef(f"{ref.argument}.second_residues[{i}]", str(spec)))
            for i, spec in enumerate(second_residues)
        ]
        pairs = [(first, second) for first in first_sites for second in second_sites]
    if not pairs:
        fail("value_invalid", ref, reason="at least one pair is required")
    return tuple(ContactConstraint(first, second, minimum, maximum, weight) for first, second in pairs)


def _residue_site(spec: object, instance: str, ref: RequestRef) -> AtomSite:
    if isinstance(spec, Mapping):
        if not set(spec) <= {"component", "atom"} or "component" not in spec:
            fail("value_invalid", ref, reason="expected [component_index] or [component_index, atom_name]")
        component, atom = spec["component"], spec.get("atom", "CA")
    elif isinstance(spec, list | tuple) and len(spec) in (1, 2):
        component = spec[0]
        atom = spec[1] if len(spec) == 2 else "CA"
    else:
        fail("value_invalid", ref, reason="expected [component_index] or [component_index, atom_name]")
    return _validate_atom_site(AtomSite(instance, component, atom), ref)  # type: ignore[arg-type]


#: Keys accepted by an external Protenix/OpenDDE-style contact entry.
_EXTERNAL_CONTACT_KEYS = frozenset(
    {
        "entity1",
        "copy1",
        "position1",
        "atom1",
        "entity2",
        "copy2",
        "position2",
        "atom2",
        "min_distance",
        "max_distance",
    }
)
_EXTERNAL_CONTAINER_KEYS = frozenset({"contact", "contacts", "pocket"})
_EXTERNAL_BUNDLE_KEYS = frozenset({"constraint", "constraints"})
_EXTERNAL_JOB_METADATA_KEYS = frozenset({"sequences", "modelSeeds", "name"})


def constraints_from_external(
    spec: Mapping[str, Any] | Sequence[Any] | None,
    structure: Structure,
) -> tuple[ContactConstraint, ...]:
    r"""
    Convert Protenix/Mol-1/OpenDDE/AF3-style constraint JSON to internal contact restraints.

    Supported input forms are a bare list of contact entries, a top-level container
    ``{"contact": [...]}`` (also ``contacts``), and the same container nested under
    ``constraint`` or ``constraints``. A mapping carrying one bound job (with optional
    ``sequences``, ``name`` and ``modelSeeds`` metadata alongside ``constraint``) is also
    accepted; a list of full job objects is rejected because it cannot describe one target.

    The conversion follows Protenix/OpenDDE contact semantics exactly. External coordinates
    use 1-based ordinals and all six address fields are required:

    * ``entity1``/``entity2`` index the structure's entity rows in order. Structures built
      from the input entity/sequence list preserve that input order, so entity 1 is the first
      input entity. The pipeline's input builder is responsible for preserving that order.
    * ``copy1``/``copy2`` index the instances (copies) of that entity in instance order.
    * ``position1``/``position2`` index components (residues of a polymer) inside the selected
      instance, starting at 1.
    * Both endpoints must belong to different chains: a pair with equal ``(entity, copy)`` is
      rejected as Protenix rejects same-chain contact pairs.
    * ``max_distance`` is required and ``min_distance`` defaults to 0 Å. The internal
      ``weight`` remains 1.

    A contact is an atom contact only when both ``atom1`` and ``atom2`` are supplied as atom
    name strings. Supplying only one of them is rejected instead of guessing at Protenix's
    mixed atom/token fallback. Integer atom selectors require the input sequence's
    ``atom_map_to_atom_name`` mapping, which this structure-only conversion does not receive,
    so they are rejected and callers must pass atom names.

    When both ``atom1`` and ``atom2`` are omitted, Protenix creates a token-centre contact.
    For standard single-token polymer components this is represented exactly by the centre
    atom ``CA`` for a protein and ``C1'`` for RNA/DNA, provided that atom exists. Any
    non-polymer ligand or component that is not an exact standard polymer residue token is
    rejected: its token contact semantics cannot be reduced to one representative atom.

    ``constraint.pocket`` is recognised but rejected with ``value_invalid``: its binder-wide
    "somewhere near these residues" meaning cannot be represented as exact pairwise distance
    restraints without changing the semantics.

    Args:
        spec: Constraint mapping/sequence in external schema, or ``None``.
        structure: Structure whose entities, instances, components and atoms are addressed.

    Returns:
        The converted constraints in input order, empty for ``None``, ``{}`` or ``[]``.

    Raises:
        InvalidRequestError: ``value_invalid`` for malformed or unsupported schemas and for
            any entity, copy, residue position or atom that does not exist.
    """
    if spec is None:
        return ()
    if isinstance(spec, str | bytes | bytearray):
        fail("value_invalid", RequestRef("constraints", str(spec)), reason="expected a constraint mapping or list")
    system = _external_system(structure)
    if isinstance(spec, Mapping):
        return _external_mapping(spec, system, RequestRef("constraints", str(spec)))
    if isinstance(spec, Sequence):
        return _external_sequence(spec, system, RequestRef("constraints", str(spec)))
    fail("value_invalid", RequestRef("constraints", str(spec)), reason="expected a constraint mapping or list")


def _external_system(structure: Structure | MolecularSystem) -> MolecularSystem:
    if isinstance(structure, Structure):
        return structure.system
    if isinstance(structure, MolecularSystem):
        return structure
    fail("value_invalid", RequestRef("structure", str(structure)), reason="expected a Structure")


def _external_mapping(
    mapping: Mapping[str, Any],
    system: MolecularSystem,
    ref: RequestRef,
) -> tuple[ContactConstraint, ...]:
    if not mapping:
        return ()
    bundles = [key for key in _EXTERNAL_BUNDLE_KEYS if key in mapping]
    if len(bundles) > 1:
        fail("value_invalid", ref, reason="expected only one of constraint and constraints")
    if bundles:
        key = bundles[0]
        unknown = set(mapping) - {key} - _EXTERNAL_JOB_METADATA_KEYS
        if unknown:
            fail("value_invalid", ref, reason=f"unknown top-level keys: {sorted(map(str, unknown))}")
        value = mapping[key]
        value_ref = RequestRef(key, str(value))
        return _external_value(value, system, value_ref)
    return _external_container(mapping, system, ref)


def _external_value(
    value: object,
    system: MolecularSystem,
    ref: RequestRef,
) -> tuple[ContactConstraint, ...]:
    if value is None:
        return ()
    if isinstance(value, Mapping):
        return _external_container(value, system, ref)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return _external_sequence(value, system, ref)
    fail("value_invalid", ref, reason="expected a constraint object or list")


def _external_sequence(
    items: Sequence[Any],
    system: MolecularSystem,
    ref: RequestRef,
) -> tuple[ContactConstraint, ...]:
    entries = list(items)
    if entries and all(isinstance(item, Mapping) and ("sequences" in item or "modelSeeds" in item) for item in entries):
        fail("value_invalid", ref, reason="expected one constraint specification, not a list of job objects")
    constraints: list[ContactConstraint] = []
    for index, item in enumerate(entries):
        item_ref = RequestRef(f"{ref.argument}[{index}]", str(item))
        if isinstance(item, Mapping):
            if any(key in item for key in ("entity1", "entity2", "position1", "position2")):
                constraints.append(_external_contact(item, index, system, f"{ref.argument}"))
            else:
                constraints.extend(_external_mapping(item, system, item_ref))
        else:
            fail("value_invalid", item_ref, reason="expected a constraint object")
    return tuple(constraints)


def _external_container(
    container: Mapping[str, Any],
    system: MolecularSystem,
    ref: RequestRef,
) -> tuple[ContactConstraint, ...]:
    if not container:
        return ()
    unknown = set(container) - _EXTERNAL_CONTAINER_KEYS
    if unknown:
        fail("value_invalid", ref, reason=f"unknown constraint keys: {sorted(map(str, unknown))}")
    if "pocket" in container:
        fail(
            "value_invalid",
            RequestRef("constraint.pocket", str(container["pocket"])),
            reason=(
                "unsupported constraint.pocket: pocket constraints cannot be represented as exact pairwise distances"
            ),
        )
    contacts = [key for key in ("contact", "contacts") if key in container]
    if len(contacts) > 1:
        fail("value_invalid", ref, reason="expected only one of contact and contacts")
    if not contacts:
        return ()
    key = contacts[0]
    raw = container[key]
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray):
        fail("value_invalid", RequestRef(f"{ref.argument}.{key}", str(raw)), reason="expected a list of contacts")
    prefix = f"constraint.{key}" if ref.argument in ("constraint", "constraints") else f"{ref.argument}.{key}"
    return tuple(_external_contact(entry, index, system, prefix) for index, entry in enumerate(raw))


def _external_contact(
    entry: object,
    index: int,
    system: MolecularSystem,
    prefix: str,
) -> ContactConstraint:
    ref = RequestRef(f"{prefix}[{index}]", str(entry))
    if not isinstance(entry, Mapping):
        fail("value_invalid", ref, reason="expected a contact object")
    unknown = set(entry) - _EXTERNAL_CONTACT_KEYS
    if unknown:
        fail("value_invalid", ref, reason=f"unknown contact keys: {sorted(map(str, unknown))}")
    required = ("entity1", "copy1", "position1", "entity2", "copy2", "position2", "max_distance")
    missing = [key for key in required if key not in entry]
    if missing:
        fail("value_invalid", ref, reason=f"missing required contact keys: {missing}")

    has_atom1 = entry.get("atom1") is not None
    has_atom2 = entry.get("atom2") is not None
    if has_atom1 != has_atom2:
        fail(
            "value_invalid",
            ref,
            reason="atom1 and atom2 must both be supplied for an atom contact or both omitted for a token contact",
        )
    token_contact = not has_atom1

    first_identity = (
        _external_positive_int(entry["entity1"], f"{ref.argument}.entity1", "entity1"),
        _external_positive_int(entry["copy1"], f"{ref.argument}.copy1", "copy1"),
    )
    second_identity = (
        _external_positive_int(entry["entity2"], f"{ref.argument}.entity2", "entity2"),
        _external_positive_int(entry["copy2"], f"{ref.argument}.copy2", "copy2"),
    )
    if first_identity == second_identity:
        fail(
            "value_invalid",
            ref,
            reason="contact pair cannot be specified on the same chain (entity and copy must differ)",
        )

    minimum = _finite_number(
        entry.get("min_distance", 0.0),
        RequestRef(f"{ref.argument}.min_distance", str(entry.get("min_distance", 0.0))),
        name="min_distance",
    )
    maximum = _finite_number(
        entry["max_distance"],
        RequestRef(f"{ref.argument}.max_distance", str(entry["max_distance"])),
        name="max_distance",
    )
    first = _external_site(entry, 1, system, ref, token_contact=token_contact)
    second = _external_site(entry, 2, system, ref, token_contact=token_contact)
    return ContactConstraint(first, second, minimum, maximum, 1.0)


def _external_site(
    entry: Mapping[str, Any],
    side: int,
    system: MolecularSystem,
    ref: RequestRef,
    *,
    token_contact: bool,
) -> AtomSite:
    entity_key, copy_key = f"entity{side}", f"copy{side}"
    position_key, atom_key = f"position{side}", f"atom{side}"
    entity = _external_positive_int(entry[entity_key], f"{ref.argument}.{entity_key}", entity_key)
    entity_count = len(system.entity_symbol)
    if entity > entity_count:
        fail(
            "value_invalid",
            RequestRef(f"{ref.argument}.{entity_key}", str(entry[entity_key])),
            reason=f"unknown entity {entity}; structure has {entity_count} entities",
        )
    instances = np.flatnonzero(system.instance_entity == entity - 1)
    if not len(instances):
        fail(
            "value_invalid",
            RequestRef(f"{ref.argument}.{entity_key}", str(entry[entity_key])),
            reason=f"entity {entity} has no instances",
        )
    raw_copy = entry[copy_key]
    copy = _external_positive_int(raw_copy, f"{ref.argument}.{copy_key}", copy_key)
    if copy > len(instances):
        fail(
            "value_invalid",
            RequestRef(f"{ref.argument}.{copy_key}", str(raw_copy)),
            reason=f"unknown copy {copy} for entity {entity}; entity has {len(instances)} copies",
        )
    instance_row = int(instances[copy - 1])
    position = _external_positive_int(entry[position_key], f"{ref.argument}.{position_key}", position_key)
    start, stop = (int(value) for value in system.instance_component_ptr[instance_row : instance_row + 2])
    component_count = stop - start
    if position > component_count:
        fail(
            "value_invalid",
            RequestRef(f"{ref.argument}.{position_key}", str(entry[position_key])),
            reason=f"unknown residue position {position}; instance has {component_count} components",
        )
    component_ordinal = position - 1
    component = start + component_ordinal
    atom_start, atom_stop = (int(value) for value in system.component_atom_ptr[component : component + 2])
    names = [str(name) for name in system.text("atom", system.atom_symbol[atom_start:atom_stop])]
    if token_contact:
        atom_ref = RequestRef(f"{ref.argument}.{atom_key}", "<token-centre>")
        atom = _external_token_centre_atom(system, component, names, atom_ref)
    else:
        atom = entry[atom_key]
        atom_ref = RequestRef(f"{ref.argument}.{atom_key}", str(atom))
        if isinstance(atom, int) and not isinstance(atom, bool):
            fail(
                "value_invalid",
                atom_ref,
                reason=(
                    f"integer {atom_key} selector requires the input entity atom_map_to_atom_name mapping; "
                    "pass an atom name string instead"
                ),
            )
        if not isinstance(atom, str) or not atom:
            fail("value_invalid", atom_ref, reason=f"{atom_key} must be a nonempty atom name string")
        if atom not in names:
            fail("value_invalid", atom_ref, reason=f"unknown atom {atom!r} in component")
    instance_name = str(system.text("instance", system.instance_symbol[instance_row : instance_row + 1])[0])
    return AtomSite(instance_name, component_ordinal, atom)


def _external_positive_int(value: object, argument: str, name: str) -> int:
    ref = RequestRef(argument, str(value))
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        fail("value_invalid", ref, reason=f"{name} must be a positive integer")
    return int(value)


def _external_token_centre_atom(
    system: MolecularSystem,
    component: int,
    names: Sequence[str],
    ref: RequestRef,
) -> str:
    component_id = str(system.text("component", system.component_symbol[component : component + 1])[0])
    classes = token_classes(system)
    token = int(classes.token[component])
    encoding = int(classes.encoding[component])
    monomer = int(CLASS_MONOMER[token])
    if encoding != Encoding.EXACT or monomer not in (MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA):
        fail(
            "value_invalid",
            ref,
            reason=(
                f"token-level contact default is unsupported for component {component_id!r}: only exact standard "
                "protein/RNA/DNA single-token residues have a CA/C1' token centre; specify both atom1 and atom2 "
                "or use native constraints"
            ),
        )
    candidate = "CA" if monomer == MonomerType.PROTEIN else "C1'"
    if candidate not in names:
        fail(
            "value_invalid",
            ref,
            reason=(
                f"default token centre atom {candidate!r} is not present in component {component_id!r}; "
                "specify both atom1 and atom2 or use native constraints"
            ),
        )
    return candidate
