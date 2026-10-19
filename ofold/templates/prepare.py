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
Reusable preparation of a native template artifact from a template structure and a target structure.

The template chain is projected with ``chain_coordinates``, the target entity and instance are selected from the
target system's symbols, both polymer types are checked against OFold's protein/RNA/DNA monomer types, and the
target query sequence is aligned to the template chain (identity, caller-supplied pairs, a caller-supplied aligner,
or lazily resolved ``kalign``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..data.molecular import EntityType, MonomerType
from ..data.structure import Structure
from ..data.tokenization import CLASS_MONOMER, class_sequence, token_classes
from ..errors import OFoldError, RequestRef, fail
from ..provenance import known
from .alignment import Template, TemplateAlignment
from .coordinates import ChainCoordinates, PolymerCoordinates, chain_coordinates

_MONOMER_BY_POLYMER_TYPE = {
    "polypeptide(L)": MonomerType.PROTEIN,
    "polypeptide(D)": MonomerType.PROTEIN,
    "polyribonucleotide": MonomerType.RNA,
    "polydeoxyribonucleotide": MonomerType.DNA,
}
_SUPPORTED_MONOMERS = frozenset((MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA))


def _is_polymer(structure: Structure, entity: int) -> bool:
    r"""Whether ``entity`` is a KNOWN polymer entity of ``structure``."""
    s = structure.system.arrays()
    return bool(known(s["entity_type_state"])[entity] and int(s["entity_type"][entity]) == int(EntityType.POLYMER))


def _entity_polymer_type(structure: Structure, entity: int) -> str | None:
    r"""The stated polymer type of ``entity``, or ``None`` when unstated."""
    s = structure.system.arrays()
    code = int(s["entity_polymer_type"][entity])
    family = structure.system.symbols().get("polymer_type", ())
    return str(family[code]) if 0 <= code < len(family) else None


def _polymer_chain_names(structure: Structure, namespace: Literal["author", "label"]) -> list[str]:
    r"""Distinct polymer chain names of ``structure`` in ``namespace``, in instance order."""
    s = structure.system.arrays()
    entity = s["instance_entity"]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    if namespace == "author":
        codes = structure.instance_author_chain
        present = known(structure.instance_author_chain_state)
        family = structure.symbols().get("chain", ())
    else:
        codes = structure.instance_source_asym
        present = codes >= 0
        family = structure.symbols().get("asym", ())
    names: list[str] = []
    for instance in np.flatnonzero(present & polymer).tolist():
        code = int(codes[instance])
        if 0 <= code < len(family):
            name = str(family[code])
            if name not in names:
                names.append(name)
    return names


def _select_template_chain(
    structure: Structure,
    template_chain: str | None,
    namespace: Literal["author", "label"],
) -> tuple[str, ChainCoordinates]:
    r"""Select and project the template polymer chain in ``namespace``."""
    if namespace not in ("author", "label"):
        fail("value_invalid", RequestRef("namespace", str(namespace)))
    if template_chain is None:
        names = _polymer_chain_names(structure, namespace)
        if len(names) != 1:
            fail(
                "value_invalid",
                RequestRef("template_chain", "None"),
                invariant="unique_polymer_chain",
                namespace=namespace,
                candidates=tuple(names),
            )
        selected = names[0]
    else:
        if not isinstance(template_chain, str):
            fail("value_invalid", RequestRef("template_chain", str(template_chain)))
        selected = template_chain
    try:
        coordinates = chain_coordinates(structure, [selected], namespace=namespace)
    except OFoldError as error:
        fail(
            "value_invalid",
            RequestRef("template_chain", selected),
            invariant="polymer_chain",
            namespace=namespace,
            cause=error.code,
        )
    return selected, coordinates.chains[selected]


def _select_target(
    structure: Structure,
    target_entity_id: str | None,
    target_instance_id: str | None,
) -> tuple[str, str | None, int]:
    r"""Resolve the target entity id, alignment instance id (``None`` broadcasts) and query instance index."""
    system = structure.system
    s = system.arrays()
    entity_names = system.symbols().get("entity", ())
    entity_codes = {name: code for code, name in enumerate(entity_names)}
    if target_instance_id is not None:
        if not isinstance(target_instance_id, str):
            fail("value_invalid", RequestRef("target_instance_id", str(target_instance_id)))
        instance = int(system.instance_index([target_instance_id])[0])
        if instance < 0:
            fail(
                "value_invalid",
                RequestRef("target_instance_id", target_instance_id),
                invariant="known_instance",
            )
        entity = int(s["instance_entity"][instance])
        derived_entity = str(entity_names[entity])
        if target_entity_id is not None and target_entity_id != derived_entity:
            fail(
                "value_invalid",
                RequestRef("target_entity_id", target_entity_id),
                RequestRef("target_instance_id", target_instance_id),
                invariant="instance_entity_mismatch",
                instance_entity=derived_entity,
            )
        if not _is_polymer(structure, entity):
            fail(
                "value_invalid",
                RequestRef("target_instance_id", target_instance_id),
                invariant="polymer",
            )
        return derived_entity, target_instance_id, instance
    if target_entity_id is not None:
        if not isinstance(target_entity_id, str) or target_entity_id not in entity_codes:
            fail(
                "value_invalid",
                RequestRef("target_entity_id", str(target_entity_id)),
                invariant="known_entity",
            )
        entity = entity_codes[target_entity_id]
        if not _is_polymer(structure, entity):
            fail(
                "value_invalid",
                RequestRef("target_entity_id", target_entity_id),
                invariant="polymer",
            )
    else:
        polymer_entities = [entity for entity in range(len(entity_names)) if _is_polymer(structure, entity)]
        if len(polymer_entities) != 1:
            fail(
                "value_invalid",
                RequestRef("target_entity_id", "None"),
                invariant="unique_polymer_entity",
                candidates=tuple(str(entity_names[entity]) for entity in polymer_entities),
            )
        entity = polymer_entities[0]
        target_entity_id = str(entity_names[entity])
    instances = np.flatnonzero(s["instance_entity"] == entity)
    if not len(instances):
        fail(
            "value_invalid",
            RequestRef("target_entity_id", target_entity_id),
            invariant="entity_instance_missing",
        )
    return target_entity_id, None, int(instances[0])


def _polymer_monomer_type(token_class: NDArray[np.uint8], polymer_type: str | None, ref: RequestRef) -> MonomerType:
    r"""The single supported protein/RNA/DNA monomer type of ``token_class``, checked against ``polymer_type``."""
    if not len(token_class):
        fail("value_invalid", ref, invariant="nonempty_polymer")
    kinds = {int(value) for value in np.unique(CLASS_MONOMER[token_class])}
    if 0 in kinds or len(kinds) != 1:
        fail("value_invalid", ref, invariant="polymer_monomer")
    kind = MonomerType(kinds.pop())
    if kind not in _SUPPORTED_MONOMERS:
        fail("value_invalid", ref, invariant="polymer_monomer")
    if polymer_type is not None:
        expected = _MONOMER_BY_POLYMER_TYPE.get(polymer_type)
        if expected is None or expected != kind:
            fail("value_invalid", ref, invariant="polymer_monomer", polymer_type=polymer_type)
    return kind


def _normalize_residue_pairs(
    residue_pairs: Sequence[tuple[int, int]],
    target_length: int,
    template_length: int,
) -> tuple[tuple[int, int], ...]:
    r"""Validate explicit ``(target, template)`` residue pairs, including both position bounds."""
    if isinstance(residue_pairs, (str, bytes)) or not isinstance(residue_pairs, Sequence) or not len(residue_pairs):
        fail("value_invalid", RequestRef("residue_pairs", str(residue_pairs)), invariant="nonempty_pairs")
    normalized: list[tuple[int, int]] = []
    for pair in residue_pairs:
        if (
            isinstance(pair, (str, bytes))
            or not isinstance(pair, Sequence)
            or len(pair) != 2
            or any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in pair)
        ):
            fail("value_invalid", RequestRef("residue_pairs", str(residue_pairs)), invariant="integer")
        normalized.append((int(pair[0]), int(pair[1])))
    pairs = tuple(normalized)
    array = np.array(pairs, dtype=np.int64)
    if (array < 0).any() or (array[1:] <= array[:-1]).any():
        fail("value_invalid", RequestRef("residue_pairs", str(pairs)), invariant="strictly_increasing")
    target_past = array[:, 0] >= target_length
    if target_past.any():
        position = int(array[target_past, 0][0])
        fail(
            "value_invalid",
            RequestRef("residue_pairs", str(position)),
            invariant="target_position",
            position=position,
            length=target_length,
        )
    template_past = array[:, 1] >= template_length
    if template_past.any():
        position = int(array[template_past, 1][0])
        fail(
            "value_invalid",
            RequestRef("residue_pairs", str(position)),
            invariant="template_position",
            position=position,
            length=template_length,
        )
    return pairs


def _alignment_pairs(
    query_sequence: str,
    template_sequence: str,
    aligner: Any | None,
    kalign_binary: str | None,
) -> tuple[tuple[int, int], ...]:
    r"""Compute ``(target, template)`` pairs by identity or an aligner's gapped rows."""
    if query_sequence == template_sequence:
        if not query_sequence:
            fail("value_invalid", RequestRef("target", "empty"), invariant="nonempty_sequence")
        return tuple((index, index) for index in range(len(query_sequence)))
    if aligner is None:
        from ..search.common import Kalign
        from ..search.config import resolve_binary

        aligner = Kalign(binary_path=resolve_binary(kalign_binary, "kalign"))
    try:
        result = aligner.align([query_sequence, template_sequence])
    except OFoldError:
        raise
    except Exception as error:
        fail("value_invalid", RequestRef("aligner", str(error)), invariant="alignment_failed")
    try:
        rows = list(result)
    except TypeError:
        fail("value_invalid", RequestRef("aligner", str(result)), invariant="alignment_rows")
    if len(rows) != 2 or any(not isinstance(row, str) for row in rows):
        fail("value_invalid", RequestRef("aligner", str(rows)), invariant="alignment_rows")
    query_row, template_row = rows
    if len(query_row) != len(template_row):
        fail("value_invalid", RequestRef("aligner", str(rows)), invariant="alignment_row_length")
    if query_row.replace("-", "") != query_sequence or template_row.replace("-", "") != template_sequence:
        fail("value_invalid", RequestRef("aligner", str(rows)), invariant="alignment_rows")
    mapping: dict[int, int] = {}
    query_index = template_index = -1
    for query_symbol, template_symbol in zip(query_row, template_row):
        if query_symbol != "-":
            query_index += 1
        if template_symbol != "-":
            template_index += 1
        if query_symbol != "-" and template_symbol != "-":
            mapping[query_index] = template_index
    if not mapping:
        fail("value_invalid", RequestRef("aligner", str(rows)), invariant="empty_alignment")
    return tuple(sorted(mapping.items()))


def prepare_template(
    template: Structure,
    target: Structure,
    *,
    template_chain: str | None = None,
    target_entity_id: str | None = None,
    target_instance_id: str | None = None,
    namespace: Literal["author", "label"] = "author",
    residue_pairs: Sequence[tuple[int, int]] | None = None,
    aligner: Any | None = None,
    kalign_binary: str | None = None,
) -> Template:
    r"""
    Prepare a native template from a template structure and a target structure.

    The template chain is named in ``namespace`` (or selected when it is the sole polymer chain). The target entity
    and instance are resolved from the target system's symbols: a supplied instance derives its entity and must match
    ``target_entity_id`` when both are given; a supplied entity broadcasts when no instance is given; with neither,
    the target must have exactly one polymer entity.

    Args:
        template: Structure providing the template polymer chain.
        target: Structure providing the target query entity and query sequence.
        template_chain: Template polymer chain name in ``namespace``, or ``None`` for the sole polymer chain.
        target_entity_id: Target entity id, or ``None`` to derive or select it.
        target_instance_id: Target instance id, or ``None`` to broadcast (or select the first entity instance).
        namespace: Chain namespace of ``template_chain``: ``"author"`` or ``"label"``.
        residue_pairs: Explicit zero-based ``(target, template)`` residue pairs, or ``None`` to align by identity or
            ``aligner``.
        aligner: Object whose ``align([query, template])`` returns two aligned rows (``-`` gaps), or ``None`` for
            identity or lazily constructed ``kalign``.
        kalign_binary: Optional explicit ``kalign`` binary path used when constructing the default aligner.

    Returns:
        The template with one chain and one alignment.

    Raises:
        InvalidRequestError: ``value_invalid`` for an invalid chain, target entity/instance, incompatible or
            unrepresentable monomer type, malformed/out-of-bounds residue pairs, or failed/empty alignment.
        UnsupportedError: ``search_binary_missing`` when the default ``kalign`` binary cannot be resolved.
    """
    selected_chain, chain = _select_template_chain(template, template_chain, namespace)
    entity_id, alignment_instance_id, target_instance = _select_target(target, target_entity_id, target_instance_id)
    classes = token_classes(target.system)
    pointer = target.system.instance_component_ptr
    start, stop = int(pointer[target_instance]), int(pointer[target_instance + 1])
    target_classes = classes.token[start:stop]
    target_entity = int(target.system.arrays()["instance_entity"][target_instance])
    target_monomer = _polymer_monomer_type(
        target_classes,
        _entity_polymer_type(target, target_entity),
        RequestRef("target_entity_id", entity_id),
    )
    template_monomer = _polymer_monomer_type(
        chain.token_class,
        chain.polymer_type,
        RequestRef("template_chain", selected_chain),
    )
    if target_monomer != template_monomer:
        fail(
            "value_invalid",
            RequestRef("target_entity_id", entity_id),
            RequestRef("template_chain", selected_chain),
            invariant="monomer_mismatch",
            target=target_monomer.name,
            template=template_monomer.name,
        )
    target_sequence = class_sequence(target_classes)
    template_sequence = class_sequence(chain.token_class)
    if residue_pairs is None:
        pairs = _alignment_pairs(target_sequence, template_sequence, aligner, kalign_binary)
    else:
        pairs = _normalize_residue_pairs(residue_pairs, len(target_sequence), len(chain.token_class))
    alignment = TemplateAlignment(entity_id, alignment_instance_id, selected_chain, pairs)
    return Template(PolymerCoordinates({selected_chain: chain}), (alignment,))
