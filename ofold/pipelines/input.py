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
Sequence, recipe, MSA and template conveniences for the OFold pipeline.

The input helpers take a ``Structure`` (models never import ``ofold.io``); structure files are read above them
(``ofold.io``, ``ofold.runners``). A ``.safetensors`` path is a native OFold artifact.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from os import PathLike
from pathlib import Path, PureWindowsPath
from types import MappingProxyType
from typing import Any

import numpy as np
from multimolecule.io import read_fasta_records

from ..chemistry.construction import (
    _POLYMER_TYPES,
    Molecule,
    PolymerSequence,
    Recipe,
    RecipeBond,
    build_system,
    polymer_sequence,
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
from ..chemistry.fragments import FAMILY_TABLE, POLYMER_FAMILIES, TERMINAL_CAPS, PortStatus, ports
from ..chemistry.smiles import read_smiles
from ..data.molecular import AtomSite, BondKind, MolecularSystem, MonomerType
from ..data.structure import Structure
from ..errors import RecordKind, RequestRef, SourceRef, StructureRef, fail
from ..msa import MSA, MsaCollection, load_msa_collection, read_msa
from ..msa.alignment import instance_monomer
from ..provenance import known
from .token_bonds import TokenBond, apply_token_bonds, parse_token_bonds, resolve_token_bonds

PROTEIN_FASTA_SUFFIXES = (".fa", ".faa", ".fasta", ".seq")

PolymerInput = PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str]
StructureInput = Structure | PolymerInput | Recipe | Mapping[str, object]

_POLYMERS = {"protein": MonomerType.PROTEIN, "rna": MonomerType.RNA, "dna": MonomerType.DNA}
_ENTITY_KINDS = (*_POLYMERS, "ccd", "smiles")
_NO_MODIFICATIONS = object()


def resolve_structure_input(
    input: StructureInput,
    *,
    library: ComponentLibrary | None = None,
    components: Mapping[str, ChemicalComponent] | None = None,
    token_bonds: Sequence[TokenBond | Mapping[str, Any]] = (),
) -> tuple[Structure, Definitions | None]:
    r"""
    Return the target and the component definitions to retain for export.

    A ``Structure`` passes through with no new definitions unless ``token_bonds`` is nonempty, in which case
    ``apply_token_bonds`` attaches or verifies them. A ``Recipe``, a typed polymer sequence or sequence of
    them, protein text or FASTA (see ``resolve_polymer_input``), or an inline recipe builds an unobserved structure.
    ``library`` defaults to the configured CCD. ``components`` supplies caller definitions to ``build_system``.

    Inline recipes contain an ``entities`` list and optional ``bonds`` and ``token_bonds``. Each entity has an ``id``
    (instance name or list of copies) and exactly one of ``protein``, ``rna``, ``dna``, ``ccd`` or ``smiles``. Entity
    numbers start at 1 in list order. A ``protein``, ``rna`` or ``dna`` value is either a one-letter sequence string
    or a nonempty JSON list of CCD component ids in polymer order (repeated ids are allowed), e.g. ``{"id": "A",
    "protein": ["ALA", "MSE", "GLY"]}``. Polymer rows may also carry ``modifications``, a list of
    ``{"position": zero_based_index, "ccd": component_id}`` replacements applied after the base sequence is built;
    each position is a zero-based index within that entity's polymer sequence (the same zero-based component indices
    used by ``AtomSite.component`` and recipe bonds) and must name an existing residue in the base sequence. A
    replacement keeps the chain length and its ``ccd`` may name a library component or a caller ``components`` entry;
    duplicate positions are rejected, and ``modifications`` is not accepted for ``ccd`` or ``smiles`` entities.
    SMILES components get unused five-character ids. Use isomeric SMILES to specify stereochemistry.

    A covalent bond names ``first`` and ``second`` as ``[instance, zero-based component index, atom name]``.
    Optional ``order`` (1–4, otherwise unspecified) and ``leaving`` (two lists of atom names, one per endpoint)
    follow ``RecipeBond``. Consecutive polymer pairs with an ``UNVERIFIED`` facing port are automatically unlinked
    when every instance of the entity supplies an explicit forward covalent backbone bond in ``bonds``.
    ``token_bonds`` entries additionally accept residue-level ``[instance, zero-based
    component index]`` endpoints for exact standard polymer residues with a single open verified backbone port.

    Args:
        input: Input ``Structure``, sequence/FASTA path, ``Recipe``, or inline recipe mapping.
        library: Component library for resolving definitions. Defaults to the configured CCD.
        components: Caller-supplied component definitions merged at archive scope.
        token_bonds: Optional sequence of ``TokenBond`` objects or bond specification mappings.

    Returns:
        ``(structure, definitions)``, where ``definitions`` is ``None`` when an existing ``Structure`` is returned
        without rebuilding.

    Raises:
        InvalidRequestError: ``value_invalid`` for malformed recipes, bonds, or ``token_bonds``.
        InsufficientInformationError: ``component_not_in_library`` when a referenced component lacks a definition.
        ContradictionError: ``read_conflicts`` when definitions or bond declarations conflict.

    Examples:
        ```python
        target = {
            "entities": [
                {"id": ["A", "B"], "protein": "MG", "modifications": [{"position": 1, "ccd": "MSE"}]},
                {"id": "L", "smiles": "C[C@H](O)F"},
            ]
        }
        structure, definitions = resolve_structure_input(target)
        ```
    """
    if isinstance(input, Structure):
        parsed_kw = parse_token_bonds(token_bonds)
        if not parsed_kw:
            return input, None
        return apply_token_bonds(input, parsed_kw, library=library, components=components)
    if components is None:
        components = {}
    inline_token_bonds: tuple[TokenBond, ...] = ()
    if isinstance(input, Mapping):
        recipe, components, library, inline_token_bonds = _inline_recipe(input, components, library)
    elif isinstance(input, Recipe):
        recipe = input
    else:
        recipe = _polymer_recipe(input)
    extra_token_bonds = (*inline_token_bonds, *parse_token_bonds(token_bonds))
    lib = configured_library() if library is None else library
    # Missing component definitions would silently omit the corresponding atoms.
    component_ids = {cid for entity in recipe.entities.values() for cid in entity.components}
    for cid in sorted(component_ids - components.keys()):
        get_component(cid, library=lib)
    if extra_token_bonds or recipe.bonds:
        defs = resolve_definitions(sorted(component_ids), DefinitionRows(MappingProxyType({})), lib, components)
        def_conflicts = defs.records.where(kind=RecordKind.CONFLICT)
        if len(def_conflicts):
            fail("read_conflicts", conflicts=tuple(def_conflicts[k] for k in range(len(def_conflicts))))
        if recipe.bonds:
            recipe = _unlink_explicit_unverified_junctions(recipe, defs.by_id)
        if extra_token_bonds:
            resolved_bonds = resolve_token_bonds(extra_token_bonds, recipe, defs.by_id)
            recipe = Recipe(recipe.entities, recipe.instances, (*recipe.bonds, *resolved_bonds))
    system, definitions, records = build_system(recipe, lib, components)
    # build_system raises on definition conflicts and reports attachment conflicts separately.
    conflicts = records.where(kind=RecordKind.CONFLICT)
    if len(conflicts):
        fail("read_conflicts", conflicts=tuple(conflicts))
    return Structure.unobserved(system), definitions


def resolve_polymer_input(
    input: Structure | PolymerInput,
    *,
    library: ComponentLibrary | None = None,
) -> Structure:
    r"""
    A structure as given, or one built from polymer sequences with nothing observed.

    Inline text and protein FASTA files (``.fa``, ``.faa``, ``.fasta``, ``.seq``) are protein one-letter sequences
    (``polymer_sequence``); nucleic acids need a typed ``PolymerSequence``, because one-letter text alone does not
    distinguish DNA from RNA. Bare strings without a file suffix are sequences.
    Instances are named by the FASTA record ids, else ``chain_1``, ``chain_2``, …;
    identical sequences are one entity.

    Raises:
        InvalidRequestError: ``format_unknown`` for a path that is not a protein FASTA file.
            ``request_invalid_sequence`` for an unsupported inline sequence symbol.
        ContradictionError: ``sequence_name_duplicate`` when two FASTA records name one instance.
    """
    if isinstance(input, Structure):
        return input
    system, _, _ = build_system(_polymer_recipe(input), library)
    return Structure.unobserved(system)


def entity_pools(msa: MSA, system: MolecularSystem) -> dict[str, MSA]:
    r"""
    ``msa`` bound to every instance of its entity (``msa.entity_id``).

    Raises:
        InvalidRequestError: ``msa_entity_unknown`` when no instance belongs to that entity.
    """
    entity = system.text("entity", system.entity_symbol) == msa.entity_id
    instances = np.flatnonzero(entity[system.instance_entity])
    if not len(instances):
        fail("msa_entity_unknown", RequestRef("entity_id", msa.entity_id))
    return dict.fromkeys(system.text("instance", system.instance_symbol[instances]).tolist(), msa)


def resolve_msa_input(
    msa: Mapping[str, MSA] | MsaCollection | str | PathLike[str] | None,
    system: MolecularSystem,
    *,
    monomer_types: Collection[MonomerType],
) -> Mapping[str, MSA] | MsaCollection | None:
    r"""
    Pools by instance or an exact plan; a path is read.

    A ``.safetensors`` path is a native ``MsaCollection``, loaded exactly. Any other path is a text alignment (A3M or
    aligned FASTA, every row as written) of the one entity whose instances are of ``monomer_types``
    (``instance_monomer``), bound to every instance of that entity.

    Raises:
        InsufficientInformationError: ``msa_entity_unresolved`` when no entity or several entities match.
    """
    if not isinstance(msa, str | PathLike):
        return msa
    path = Path(msa).expanduser()
    if path.suffix.lower() == ".safetensors":
        return load_msa_collection(path)
    matching = np.isin(instance_monomer(system), [int(monomer) for monomer in monomer_types])
    entities, first = np.unique(system.instance_entity[matching], return_index=True)
    if len(entities) != 1:
        instances = np.flatnonzero(matching)[first]
        fail(
            "msa_entity_unresolved",
            RequestRef("msa", str(path)),
            candidates=tuple(StructureRef(instance=int(instance)) for instance in instances),
        )
    entity_id = str(system.text("entity", system.entity_symbol[entities[:1]])[0])
    return entity_pools(read_msa(path, entity_id=entity_id), system)


def _polymer_recipe(input: PolymerInput) -> Recipe:
    r"""One entity per distinct polymer sequence, in first occurrence order."""
    if isinstance(input, PolymerSequence):
        named = [("chain_1", input)]
    elif not isinstance(input, str | PathLike):
        named = [(f"chain_{index + 1}", sequence) for index, sequence in enumerate(input)]
    else:
        path = Path(input)
        if any(suffix.lower() in PROTEIN_FASTA_SUFFIXES for suffix in path.suffixes):
            path = path.expanduser()
            named = [
                (
                    record.id or f"chain_{index + 1}",
                    polymer_sequence(record.sequence.strip().upper(), MonomerType.PROTEIN),
                )
                for index, record in enumerate(read_fasta_records(path))
            ]
            names = [name for name, _ in named]
            for index, name in enumerate(names):
                if name in names[:index]:
                    fail("sequence_name_duplicate", SourceRef(str(path), index), instance=name)
        elif isinstance(input, str) and not path.suffix and PureWindowsPath(input).name == input:
            named = [("chain_1", polymer_sequence(input.strip().upper(), MonomerType.PROTEIN))]
        else:
            fail("format_unknown", RequestRef("input", str(path)))
    if not named or any(not isinstance(seq, PolymerSequence) or not seq.components for _, seq in named):
        fail("value_invalid", RequestRef("input", str(input)), reason="expected nonempty polymer sequences")
    entities = {sequence: str(index + 1) for index, sequence in enumerate(dict.fromkeys(s for _, s in named))}
    return Recipe({entity: sequence for sequence, entity in entities.items()}, {n: entities[s] for n, s in named})


def _unlink_explicit_unverified_junctions(
    recipe: Recipe,
    definitions: Mapping[str, ChemicalComponent],
) -> Recipe:
    r"""Unlink consecutive polymer pairs with an ``UNVERIFIED`` facing port when covered by explicit forward bonds."""
    bond_atoms: dict[tuple[str, int], set[tuple[str, str]]] = {}
    for bond in recipe.bonds:
        if (
            bond.kind != BondKind.COVALENT
            or bond.first.instance != bond.second.instance
            or abs(bond.first.component - bond.second.component) != 1
        ):
            continue
        if bond.first.component < bond.second.component:
            key = (bond.first.instance, bond.first.component)
            pair = (bond.first.atom, bond.second.atom)
        else:
            key = (bond.second.instance, bond.second.component)
            pair = (bond.second.atom, bond.first.atom)
        bond_atoms.setdefault(key, set()).add(pair)

    if not bond_atoms:
        return recipe

    entities = dict(recipe.entities)
    changed = False
    for entity_id, entity in recipe.entities.items():
        if not isinstance(entity, PolymerSequence) or entity.linked is not None:
            continue
        family = POLYMER_FAMILIES.get(entity.polymer_type)
        if family is None:
            continue
        entity_instances = [inst for inst, eid in recipe.instances.items() if eid == entity_id]
        if not entity_instances:
            continue
        linked = [True] * max(len(entity.components) - 1, 0)
        for i in range(len(linked)):
            left_id, right_id = entity.components[i], entity.components[i + 1]
            if left_id in TERMINAL_CAPS or right_id in TERMINAL_CAPS:
                continue
            left_comp, right_comp = definitions.get(left_id), definitions.get(right_id)
            if left_comp is None or right_comp is None:
                continue
            if not (
                bool(known(np.array([left_comp.chem_comp_type_state], dtype=np.uint8))[0])
                and bool(known(np.array([right_comp.chem_comp_type_state], dtype=np.uint8))[0])
                and left_comp.chem_comp_type is not None
                and right_comp.chem_comp_type is not None
            ):
                continue
            left_rule = FAMILY_TABLE.get(left_comp.chem_comp_type.strip().upper())
            right_rule = FAMILY_TABLE.get(right_comp.chem_comp_type.strip().upper())
            if left_rule is None or right_rule is None or left_rule[0] != family or right_rule[0] != family:
                continue
            if (
                ports(left_comp).status[1] != PortStatus.UNVERIFIED
                and ports(right_comp).status[0] != PortStatus.UNVERIFIED
            ):
                continue
            expected = (left_rule[2][1], right_rule[2][0])
            if (
                expected[0] is not None
                and expected[1] is not None
                and all(expected in bond_atoms.get((inst, i), ()) for inst in entity_instances)
            ):
                linked[i] = False
        if not all(linked):
            entities[entity_id] = PolymerSequence(entity.polymer_type, entity.components, tuple(linked))
            changed = True
    return Recipe(entities, recipe.instances, recipe.bonds) if changed else recipe


def _inline_recipe(
    source: Mapping[str, object],
    components: Mapping[str, ChemicalComponent],
    library: ComponentLibrary | None,
) -> tuple[Recipe, Mapping[str, ChemicalComponent], ComponentLibrary, tuple[TokenBond, ...]]:
    r"""Parse one complex, allocating SMILES ids against the same CCD used for construction."""
    rows, bonds, raw_token_bonds = source.get("entities"), source.get("bonds", []), source.get("token_bonds", [])
    if (
        set(source) - {"entities", "bonds", "token_bonds"}
        or not isinstance(rows, list)
        or not rows
        or not isinstance(bonds, list)
        or not isinstance(raw_token_bonds, list)
    ):
        fail(
            "value_invalid",
            RequestRef("recipe", str(source)),
            reason="expected entities and optional bonds and token_bonds",
        )
    parsed_token_bonds = parse_token_bonds(raw_token_bonds)
    instances: dict[str, str] = {}
    specs: list[tuple[str, str | PolymerSequence]] = []
    for index, row in enumerate(rows):
        ref = RequestRef(f"entities[{index}]", str(row))
        if not isinstance(row, Mapping) or "id" not in row:
            fail("value_invalid", ref, reason="expected id and one entity type")
        keys = set(row) - {"id"}
        kinds = keys & set(_ENTITY_KINDS)
        unknown = keys - set(_ENTITY_KINDS) - {"modifications"}
        if not kinds:
            reason = (
                "expected protein, rna, dna, ccd or smiles text"
                if len(keys) == 1 and "modifications" not in keys
                else "expected id and one entity type"
            )
            fail("value_invalid", ref, reason=reason)
        if len(kinds) != 1 or unknown:
            fail("value_invalid", ref, reason="expected id and one entity type")
        (kind,) = kinds
        if "modifications" in row and kind not in _POLYMERS:
            fail("value_invalid", ref, reason="modifications are only supported for protein, rna and dna")
        value = row[kind]
        if kind in _POLYMERS:
            modifications = row["modifications"] if "modifications" in row else _NO_MODIFICATIONS
            specs.append((kind, _inline_polymer(kind, value, modifications, ref)))
        elif not isinstance(value, str) or not value.strip():
            fail("value_invalid", ref, reason="expected protein, rna, dna, ccd or smiles text")
        else:
            specs.append((kind, value))
        names = row["id"] if isinstance(row["id"], list) else [row["id"]]
        if not names:
            fail("value_invalid", ref, reason="empty instance list")
        for name in names:
            if not isinstance(name, str) or not name or name.split() != [name] or name in instances:
                fail("value_invalid", ref, reason="expected unique nonempty instance ids")
            instances[name] = str(index + 1)

    links = tuple(_recipe_bond(index, bond) for index, bond in enumerate(bonds))
    library = configured_library() if library is None else library
    reserved = set(components)
    for kind, value in specs:
        if isinstance(value, PolymerSequence):
            reserved.update(value.components)
        elif kind == "ccd":
            assert isinstance(value, str)
            reserved.add(value)
    ids = (f"S{i:04d}" for i in range(1, 10000))
    entities: dict[str, PolymerSequence | Molecule] = {}
    definitions = dict(components)
    for number, (kind, value) in enumerate(specs, 1):
        if isinstance(value, PolymerSequence):
            entities[str(number)] = value
        elif kind == "ccd":
            assert isinstance(value, str)
            entities[str(number)] = Molecule((value,))
        else:
            assert isinstance(value, str)
            cid = next((key for key in ids if key not in reserved and key not in library), None)
            if cid is None:
                fail("value_invalid", RequestRef("smiles", value), reason="no unused SMILES component ids")
            definitions[cid] = read_smiles(value, component_id=cid).component
            entities[str(number)] = Molecule((cid,))
    return Recipe(entities, instances, links), definitions, library, parsed_token_bonds


def _inline_polymer(kind: str, value: object, modifications: object, ref: RequestRef) -> PolymerSequence:
    r"""
    A polymer row value as a ``PolymerSequence``.

    The value is one-letter sequence text or a nonempty list of CCD component ids; optional ``modifications``
    replace components at zero-based positions after the base sequence is built.
    """
    if isinstance(value, str):
        if not value.strip():
            fail("value_invalid", ref, reason="expected protein, rna, dna, ccd or smiles text")
        sequence = polymer_sequence(value.strip().upper(), _POLYMERS[kind])
    elif isinstance(value, list):
        if not value:
            fail("value_invalid", ref, reason="expected nonempty list of CCD component ids")
        component_ids: list[str] = []
        for component_id in value:
            if not isinstance(component_id, str) or not component_id.strip():
                fail("value_invalid", ref, reason="expected nonempty CCD component id strings")
            component_ids.append(component_id)
        sequence = PolymerSequence(_POLYMER_TYPES[_POLYMERS[kind]], tuple(component_ids))
    else:
        fail("value_invalid", ref, reason="expected protein, rna, dna, ccd or smiles text")
    if modifications is _NO_MODIFICATIONS:
        return sequence
    return _apply_modifications(sequence, modifications, ref)


def _apply_modifications(sequence: PolymerSequence, modifications: object, ref: RequestRef) -> PolymerSequence:
    r"""
    Apply zero-based component replacements from a polymer row's ``modifications`` list.

    Each entry is ``{"position": int, "ccd": str}``; the position indexes the base polymer sequence (zero-based,
    matching ``AtomSite.component`` and recipe bonds). Chain length and order are unchanged.
    """
    base = f"{ref.argument}.modifications"
    if not isinstance(modifications, list):
        fail("value_invalid", RequestRef(base, str(modifications)), reason="expected a list of {position, ccd} entries")
    components = list(sequence.components)
    seen: set[int] = set()
    for index, modification in enumerate(modifications):
        entry = RequestRef(f"{base}[{index}]", str(modification))
        if not isinstance(modification, Mapping) or set(modification) != {"position", "ccd"}:
            fail("value_invalid", entry, reason="expected position and ccd")
        position, ccd = modification["position"], modification["ccd"]
        if type(position) is not int or not 0 <= position < len(components):
            fail(
                "value_invalid",
                entry,
                reason="position must be a zero-based index within the polymer sequence",
            )
        if not isinstance(ccd, str) or not ccd.strip():
            fail("value_invalid", entry, reason="expected nonempty CCD component id")
        if position in seen:
            fail("value_invalid", entry, reason="duplicate modification position")
        seen.add(position)
        components[position] = ccd
    return PolymerSequence(sequence.polymer_type, tuple(components), sequence.linked)


def _recipe_bond(index: int, bond: object) -> RecipeBond:
    r"""Read a covalent link using the zero-based component ordinals of AtomSite."""
    ref = RequestRef(f"bonds[{index}]", str(bond))
    if not isinstance(bond, Mapping) or set(bond) - {"first", "second", "order", "leaving"}:
        fail("value_invalid", ref, reason="expected first, second and optional order and leaving")

    def endpoint(site: object) -> AtomSite:
        r"""Validate one instance, component ordinal and atom name."""
        if not isinstance(site, list) or len(site) != 3:
            fail("value_invalid", ref, reason="expected [instance, component index, atom name]")
        name, position, atom = site
        if not isinstance(name, str) or type(position) is not int or position < 0 or not isinstance(atom, str):
            fail("value_invalid", ref, reason="expected instance, zero-based component index and atom name")
        return AtomSite(name, position, atom)

    first, second = endpoint(bond.get("first")), endpoint(bond.get("second"))
    order = bond.get("order")
    if order is not None and (type(order) is not int or order not in range(1, 5)):
        fail("value_invalid", ref, reason="bond order must be an integer from 1 to 4")
    leaving = bond.get("leaving", [[], []])
    if (
        not isinstance(leaving, list)
        or len(leaving) != 2
        or not all(isinstance(side, list) and all(isinstance(atom, str) for atom in side) for side in leaving)
    ):
        fail("value_invalid", ref, reason="expected two lists of leaving atom names")
    return RecipeBond(first, second, order, BondKind.COVALENT, (tuple(leaving[0]), tuple(leaving[1])))
