# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""
Automatic protein, RNA and DNA MSA and structural-template search.

Search is a fallback: explicitly supplied MSA pools, indexed MSA evidence and template artifacts take precedence.
The low-level dataset and record loaders keep search opt-in (``search=None``); the CLI and Runner enable it by
default when evidence is missing. External tools, databases and network services are touched lazily only when a
missing chain needs to be searched.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..data.molecular import MonomerType
from ..data.tokenization import class_sequence, token_classes
from ..errors import StructureRef, UnsupportedError
from ..msa import MSA, MsaCollection
from ..templates import Template
from .common import msa_to_a3m
from .config import (
    DEFAULT_SEQRES_DATABASE,
    RNA_DATABASE_SOURCE,
    RNA_DATABASES,
    NucleicMsaConfig,
    ProteinMsaConfig,
    SearchConfig,
    TemplateSearchConfig,
)
from .nucleic import NucleicMsaSearcher
from .protein import ProteinMsaSearcher, ProteinMsaSearchResult
from .template import (
    HitMetadata,
    TemplateHit,
    TemplateHitFilter,
    TemplateHitProcessor,
    TemplateSearcher,
    TemplateSearchResult,
    parse_hit_description,
    parse_hmmsearch_a3m,
)

__all__ = [
    "DEFAULT_SEQRES_DATABASE",
    "HitMetadata",
    "NucleicMsaConfig",
    "NucleicMsaSearcher",
    "ProteinMsaConfig",
    "ProteinMsaSearchResult",
    "ProteinMsaSearcher",
    "RNA_DATABASES",
    "RNA_DATABASE_SOURCE",
    "SearchConfig",
    "SearchEvidence",
    "TemplateHit",
    "TemplateHitFilter",
    "TemplateHitProcessor",
    "TemplateSearchConfig",
    "TemplateSearchResult",
    "TemplateSearcher",
    "msa_to_a3m",
    "parse_hmmsearch_a3m",
    "parse_hit_description",
    "search_missing_evidence",
]


@dataclass(frozen=True, slots=True)
class SearchEvidence:
    r"""
    Evidence after an automatic-search pass.

    Attributes:
        msa: Explicit or merged MSA pools, an exact plan, or ``None``.
        templates: Explicit or searched native templates, or ``None`` when templates were not available.
        msa_entities: Entity identifiers whose MSA pools were searched during this pass.
        template_entities: Entity identifiers whose templates were searched during this pass.
    """

    msa: Mapping[str, MSA] | MsaCollection | None = None
    templates: tuple[Template, ...] | None = None
    msa_entities: tuple[str, ...] = ()
    template_entities: tuple[str, ...] = ()


class _MergedMsaMapping(Mapping[str, MSA]):
    r"""Instance-keyed mapping that keeps explicit pools and adds searched pools lazily."""

    def __init__(self, base: Mapping[str, MSA], extra: Mapping[str, MSA]) -> None:
        self.base = base
        self.extra = dict(extra)

    def __getitem__(self, key: str) -> MSA:
        if key in self.base:
            return self.base[key]
        return self.extra[key]

    def __iter__(self) -> Iterator[str]:
        yield from self.base
        yield from (key for key in self.extra if key not in self.base)

    def __len__(self) -> int:
        return len(self.base) + sum(1 for key in self.extra if key not in self.base)

    def __contains__(self, key: object) -> bool:
        return key in self.extra or key in self.base


def _structure_queries(structure: Any, min_length: int) -> dict[str, tuple[MonomerType, str, tuple[str, ...]]]:
    r"""
    Map each eligible polymer entity to its monomer type, query sequence and instance names.

    Entities whose canonical sequence has no representable one-letter form or that are shorter than
    ``min_length`` are skipped rather than blocking automatic search for the remaining chains.
    """
    system = structure.system
    arrays = system.arrays()
    symbols = system.symbols()
    pointer = arrays["instance_component_ptr"]
    entity_codes = arrays["instance_entity"]
    instance_codes = arrays["instance_symbol"]
    entity_names = symbols["entity"]
    instance_names = symbols["instance"]
    classes = token_classes(system).token
    instance_monomer = _instance_monomers(system)
    queries: dict[str, tuple[MonomerType, str, tuple[str, ...], list[str]]] = {}
    for instance in range(len(pointer) - 1):
        monomer_code = int(instance_monomer[instance])
        if monomer_code not in (
            int(MonomerType.PROTEIN),
            int(MonomerType.RNA),
            int(MonomerType.DNA),
        ):
            continue
        start, stop = int(pointer[instance]), int(pointer[instance + 1])
        if stop - start < min_length:
            continue
        entity_id = str(entity_names[int(entity_codes[instance])])
        name = str(instance_names[int(instance_codes[instance])])
        if entity_id not in queries:
            try:
                sequence = class_sequence(classes[start:stop], StructureRef(instance=instance))
            except UnsupportedError:
                continue
            queries[entity_id] = (
                MonomerType(monomer_code),
                sequence,
                (name,),
                [name],
            )
        else:
            monomer, sequence, _names, names = queries[entity_id]
            if monomer_code == int(monomer):
                names.append(name)
    return {
        entity: (monomer, sequence, tuple(names)) for entity, (monomer, sequence, _initial, names) in queries.items()
    }


def _instance_monomers(system: Any) -> Any:
    from ..msa.alignment import instance_monomer

    return instance_monomer(system)


def _covered_entities(
    existing: Mapping[str, MSA] | MsaCollection | None,
    structure: Any,
    instance_entity: Mapping[str, str],
) -> set[str]:
    if existing is None or isinstance(existing, MsaCollection):
        return set()
    instances_by_entity: dict[str, set[str]] = {}
    for instance, entity in instance_entity.items():
        instances_by_entity.setdefault(entity, set()).add(instance)
    covered: set[str] = set()
    for entity, instances in instances_by_entity.items():
        if instances.issubset(existing.keys()):
            covered.add(entity)
    return covered


def _instance_entity_map(structure: Any) -> dict[str, str]:
    arrays = structure.system.arrays()
    symbols = structure.system.symbols()
    names = symbols["instance"]
    entities = symbols["entity"]
    instance_codes = arrays["instance_symbol"]
    entity_codes = arrays["instance_entity"]
    return {
        str(names[int(instance_codes[instance])]): str(entities[int(entity_codes[instance])])
        for instance in range(len(instance_codes))
    }


def _search_msa(
    structure: Any,
    existing: Mapping[str, MSA] | MsaCollection | None,
    *,
    config: SearchConfig,
    protein_searcher: ProteinMsaSearcher | None,
    nucleic_searcher: NucleicMsaSearcher | None,
) -> tuple[Mapping[str, MSA] | MsaCollection | None, tuple[str, ...]]:
    if existing is not None and isinstance(existing, MsaCollection):
        return existing, ()
    queries = _structure_queries(structure, config.min_chain_length)
    if not queries:
        return existing, ()
    entity_of_instance = _instance_entity_map(structure)
    covered = _covered_entities(existing, structure, entity_of_instance)
    missing = {entity: info for entity, info in queries.items() if entity not in covered}
    if not missing:
        return existing, ()
    protein_queries = {
        entity: sequence for entity, (monomer, sequence, _names) in missing.items() if monomer == MonomerType.PROTEIN
    }
    rna_queries = {
        entity: sequence for entity, (monomer, sequence, _names) in missing.items() if monomer == MonomerType.RNA
    }
    dna_queries = {
        entity: sequence for entity, (monomer, sequence, _names) in missing.items() if monomer == MonomerType.DNA
    }
    results: dict[str, MSA] = {}
    searched: list[str] = []
    if protein_queries:
        if protein_searcher is None:
            protein_searcher = ProteinMsaSearcher(config)
        pools = protein_searcher.search(protein_queries)
        for entity in protein_queries:
            if entity in pools:
                results[entity] = pools[entity]
                searched.append(entity)
    if rna_queries or dna_queries:
        if nucleic_searcher is None:
            nucleic_searcher = NucleicMsaSearcher(config)
        for monomer, group in ((MonomerType.RNA, rna_queries), (MonomerType.DNA, dna_queries)):
            if not group:
                continue
            pools = nucleic_searcher.search(group, monomer)
            for entity in group:
                if entity in pools:
                    results[entity] = pools[entity]
                    searched.append(entity)
    if not results:
        return existing, tuple(searched)
    extra: dict[str, MSA] = {}
    arrays = structure.system.arrays()
    symbols = structure.system.symbols()
    instances = symbols["instance"]
    entities = symbols["entity"]
    instance_symbols = arrays["instance_symbol"]
    entity_symbols = arrays["instance_entity"]
    for entity, pool in results.items():
        for instance in range(len(instance_symbols)):
            if str(entities[int(entity_symbols[instance])]) == entity:
                extra[str(instances[int(instance_symbols[instance])])] = pool
    if existing is None:
        merged: Mapping[str, MSA] = extra
    else:
        merged = _MergedMsaMapping(existing, extra)
    return merged, tuple(dict.fromkeys(searched))


def _msa_a3m_for_entity(msa: Mapping[str, MSA] | MsaCollection | None, entity_id: str) -> str | None:
    if msa is None:
        return None
    if isinstance(msa, MsaCollection):
        for pool in msa.msas:
            if pool.entity_id == entity_id:
                return msa_to_a3m(pool)
        return None
    seen: set[int] = set()
    for pool in msa.values():
        identity = id(pool)
        if identity in seen:
            continue
        seen.add(identity)
        if pool.entity_id == entity_id:
            return msa_to_a3m(pool)
    return None


def _search_templates(
    structure: Any,
    existing: Sequence[Template] | None,
    msa: Mapping[str, MSA] | MsaCollection | None,
    *,
    config: SearchConfig,
    template_searcher: TemplateSearcher | None,
) -> tuple[tuple[Template, ...] | None, tuple[str, ...]]:
    if existing is not None:
        return tuple(existing), ()
    if not config.templates:
        return None, ()
    queries = _structure_queries(structure, config.min_chain_length)
    if not queries:
        return None, ()
    searcher = TemplateSearcher(config) if template_searcher is None else template_searcher
    templates: list[Template] = []
    searched: list[str] = []
    for entity, (monomer, sequence, _names) in queries.items():
        result = searcher.search(
            sequence,
            entity_id=entity,
            monomer=monomer,
            target_instance_id=None,
            msa_a3m=_msa_a3m_for_entity(msa, entity),
        )
        templates.extend(result.templates)
        searched.append(entity)
    return tuple(templates), tuple(searched)


def search_missing_evidence(
    structure: Any,
    *,
    msa: Mapping[str, MSA] | MsaCollection | None = None,
    templates: Sequence[Template] | None = None,
    config: SearchConfig | Mapping[str, Any] | None = None,
    include_msa: bool = True,
    include_templates: bool = True,
    protein_searcher: ProteinMsaSearcher | None = None,
    nucleic_searcher: NucleicMsaSearcher | None = None,
    template_searcher: TemplateSearcher | None = None,
) -> SearchEvidence:
    r"""
    Fill missing MSA and template evidence for a structure.

    Explicit ``msa`` pools/plans and explicit ``templates`` always win: MSA search runs only for entities without
    supplied pools, and template search runs only when ``templates is None``. When ``include_templates`` is false,
    for example for a model without template support, template search is skipped and explicit templates are left
    unchanged for the caller to accept or reject.

    Args:
        structure: Target structure whose polymer entities are searched.
        msa: Explicit MSA pools by instance, an exact plan, or ``None``.
        templates: Explicit native templates, or ``None`` to search.
        config: Search configuration; defaults to a new ``SearchConfig``.
        include_msa: Whether missing MSAs should be searched.
        include_templates: Whether missing templates should be searched.
        protein_searcher: Optional protein MSA searcher override (for tests or shared clients).
        nucleic_searcher: Optional nucleic-acid MSA searcher override.
        template_searcher: Optional template searcher override.

    Returns:
        The resolved evidence and the entity identifiers searched.
    """
    if config is None:
        resolved = SearchConfig()
    elif isinstance(config, SearchConfig):
        resolved = config
    else:
        resolved = SearchConfig(config)
    if not resolved.enabled:
        return SearchEvidence(msa=msa, templates=None if templates is None else tuple(templates))
    resolved_msa: Mapping[str, MSA] | MsaCollection | None = msa
    msa_entities: tuple[str, ...] = ()
    if include_msa and resolved.msa:
        resolved_msa, msa_entities = _search_msa(
            structure,
            msa,
            config=resolved,
            protein_searcher=protein_searcher,
            nucleic_searcher=nucleic_searcher,
        )
    resolved_templates: tuple[Template, ...] | None = None if templates is None else tuple(templates)
    template_entities: tuple[str, ...] = ()
    if include_templates:
        resolved_templates, template_entities = _search_templates(
            structure,
            resolved_templates,
            resolved_msa,
            config=resolved,
            template_searcher=template_searcher,
        )
    return SearchEvidence(
        msa=resolved_msa,
        templates=resolved_templates,
        msa_entities=msa_entities,
        template_entities=template_entities,
    )
