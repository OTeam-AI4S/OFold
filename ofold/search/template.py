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

r"""Automatic structural template search, filtering, download and native template conversion."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..data.molecular import EntityType, MonomerType
from ..data.tokenization import CLASS_MONOMER, class_sequence, token_classes
from ..errors import OFoldError, RequestRef, fail
from ..io import parse_source, publish, read_structure
from ..provenance import known
from ..templates import ChainCoordinates, PolymerCoordinates, Template, TemplateAlignment, chain_coordinates
from .common import HmmsearchConfig, Kalign, parse_fasta, run_hmmsearch_with_a3m, write_text
from .config import SearchConfig
from .http import HttpTransport, urllib_transport

_DEFAULT_RELEASE_DATE = "9999-12-31"
_HIT_NAME = re.compile(r"^([A-Za-z\d]{4})_([A-Za-z0-9.]+)")
_DESCRIPTION = re.compile(
    r"^>?([A-Za-z0-9]+)_([A-Za-z0-9.]+)(?:/([0-9]+)-([0-9]+))?"
    r"(?:\s+\[[^\]]+\])*"
    r"\s+(?:(?:mol:(protein|rna|dna)|protein)\s+)?length:([0-9]+)\s*(.*)$",
    re.IGNORECASE,
)
_MOLECULE_BY_MONOMER = {
    MonomerType.PROTEIN: "protein",
    MonomerType.RNA: "rna",
    MonomerType.DNA: "dna",
}


class TemplateSkipError(Exception):
    r"""A single template hit cannot be used; callers record it and continue with other hits."""


class PrefilterError(Exception):
    r"""A template hit was rejected by the cheap prefilter."""


class DateError(PrefilterError):
    r"""A template entry fails the release-date cutoff or lacks a known date."""


class AlignRatioError(PrefilterError):
    r"""A template hit covers too little of the query."""


class LengthError(PrefilterError):
    r"""A template hit is shorter than the configured minimum."""


class DuplicateError(PrefilterError):
    r"""A template hit is a near-duplicate of the query sequence."""


@dataclass(frozen=True, slots=True)
class HitMetadata:
    r"""Fields parsed from a PDB SEQRES description in an hmmsearch A3M result."""

    pdb_id: str
    chain: str
    start: int
    end: int
    length: int
    text: str
    molecule: str = "protein"


@dataclass(frozen=True, slots=True)
class TemplateHit:
    r"""One hmmsearch template hit with its query/template alignment indices."""

    index: int
    name: str
    aligned_cols: int
    sum_probs: float | None
    query: str
    hit_sequence: str
    indices_query: tuple[int, ...]
    indices_hit: tuple[int, ...]
    metadata: HitMetadata | None = None

    @property
    def query_to_hit_mapping(self) -> dict[int, int]:
        r"""Map zero-based query indices to zero-based template indices over aligned positions."""
        return {query: hit for query, hit in zip(self.indices_query, self.indices_hit) if query != -1 and hit != -1}


@dataclass(frozen=True, slots=True)
class PrefilterResult:
    r"""Outcome of the cheap template-hit prefilter."""

    valid: bool
    error: str | None = None
    warning: str | None = None


@dataclass(frozen=True, slots=True)
class ProcessedTemplate:
    r"""A converted native template and the facts used to select and deduplicate it."""

    template: Template
    hit: TemplateHit
    sequence_key: bytes
    chain_id: str
    release_date: str


@dataclass(frozen=True, slots=True)
class SingleTemplateResult:
    r"""Outcome of processing one template hit."""

    processed: ProcessedTemplate | None
    error: str | None = None
    warning: str | None = None


@dataclass(frozen=True, slots=True)
class TemplateSearchResult:
    r"""Native templates found for one query and per-hit diagnostic messages."""

    templates: tuple[Template, ...]
    hits: tuple[TemplateHit, ...]
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _get_indices(sequence: str, start: int) -> tuple[int, ...]:
    r"""
    Residue indices of an A3M/alignment row, as in Mol-1.

    Gaps emit ``-1``; uppercase letters emit and increment the counter; lowercase insertion letters increment the
    counter without emitting an index.
    """
    if not sequence:
        return ()
    codes = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    gap = codes == ord("-")
    lower = (codes >= ord("a")) & (codes <= ord("z"))
    upper = ~gap & ~lower
    output = gap | upper
    increments = upper | lower
    # Value at each position is the number of prior increments plus ``start`` (zero-based when ``start=0``).
    counter = np.cumsum(increments) - increments + start
    values = np.where(gap[output], -1, counter[output])
    return tuple(int(value) for value in values)


def parse_hit_description(description: str) -> HitMetadata:
    r"""Parse a PDB SEQRES hmmsearch description into its PDB id, chain, range, length and molecule type."""
    match = _DESCRIPTION.match(description.strip())
    if match is None:
        fail("search_output_invalid", RequestRef("hmmsearch_description", description[:120]), reason="description")
    pdb_id = match[1].lower()
    chain = match[2]
    molecule = (match[5] or "protein").lower()
    length = int(match[6])
    start = int(match[3]) if match[3] is not None else 1
    end = int(match[4]) if match[4] is not None else start + max(length, 1) - 1
    return HitMetadata(pdb_id, chain, start, end, length, match[7].strip(), molecule)


def parse_hmmsearch_a3m(
    query_sequence: str,
    a3m_text: str,
    *,
    molecules: Sequence[str] = ("protein",),
    skip_first: bool = True,
) -> list[TemplateHit]:
    r"""
    Parse hmmsearch A3M output into template hits.

    The first record is skipped when ``skip_first`` is true and it is a query-profile row rather than a PDB hit
    description. HMMER's Stockholm alignment may contain only hit rows. Records are filtered by their ``mol:<type>``
    tag (``protein``, ``rna`` or ``dna``) before their description is parsed, matching Mol-1's protein parser
    generalized to nucleic-acid templates.
    """
    records = parse_fasta(a3m_text)
    if skip_first and records and _DESCRIPTION.match(records[0].header.strip()) is None:
        records = records[1:]
    wanted = {molecule.lower() for molecule in molecules}
    query_indices = _get_indices(query_sequence, 0)
    hits: list[TemplateHit] = []
    for position, record in enumerate(records, start=1):
        description = record.header
        lowered = description.lower()
        tagged = re.search(r"mol:(protein|rna|dna)\b", lowered)
        molecule = tagged.group(1) if tagged is not None else ("protein" if "protein length:" in lowered else "")
        if molecule not in wanted:
            continue
        metadata = parse_hit_description(description)
        hit_sequence = record.sequence
        aligned_columns = sum(1 for symbol in hit_sequence if symbol.isupper() and symbol != "-")
        hit_indices = _get_indices(hit_sequence, metadata.start - 1)
        hits.append(
            TemplateHit(
                index=position,
                name=f"{metadata.pdb_id}_{metadata.chain}",
                aligned_cols=aligned_columns,
                sum_probs=None,
                query=query_sequence,
                hit_sequence=hit_sequence.upper(),
                indices_query=query_indices,
                indices_hit=hit_indices,
                metadata=metadata,
            )
        )
    return hits


def get_pdb_id_and_chain(hit: TemplateHit) -> tuple[str, str]:
    r"""Extract the lowercase PDB id and author chain id from a template hit name."""
    match = _HIT_NAME.match(hit.name)
    if match is None:
        raise TemplateSkipError(f"Invalid hit name format: {hit.name}")
    return match.group(1).lower(), match.group(2)


def _parse_date(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.strptime(str(value), "%Y-%m-%d")
    except ValueError as error:
        raise TemplateSkipError(f"Invalid template date: {value!r}") from error


class TemplateHitFilter:
    r"""Cheap prefilter for template hits by date, alignment fraction, length and query duplication."""

    def __init__(
        self,
        *,
        release_dates: Mapping[str, datetime] | None = None,
        obsolete_pdbs: Mapping[str, str] | None = None,
        min_alignment_ratio: float = 0.1,
        min_hit_length: int = 10,
        max_subsequence_ratio: float = 0.95,
        strict: bool = False,
    ) -> None:
        self.release_dates = dict(release_dates or {})
        self.obsolete_pdbs = {str(key).lower(): str(value).lower() for key, value in (obsolete_pdbs or {}).items()}
        self.min_alignment_ratio = min_alignment_ratio
        self.min_hit_length = min_hit_length
        self.max_subsequence_ratio = max_subsequence_ratio
        self.strict = strict

    def _assess_hit(self, hit: TemplateHit, pdb_code: str, query_sequence: str, cutoff: datetime | None) -> None:
        release = self.release_dates.get(pdb_code)
        if cutoff is not None and release is not None and release > cutoff:
            raise DateError(f"Release date for {pdb_code} is after cutoff.")
        query_length = len(query_sequence)
        if query_length == 0:
            raise AlignRatioError("Empty query sequence.")
        alignment_ratio = hit.aligned_cols / query_length
        if alignment_ratio <= self.min_alignment_ratio:
            raise AlignRatioError(f"Align ratio {alignment_ratio:.2f} <= {self.min_alignment_ratio}")
        target_sequence = hit.hit_sequence.replace("-", "")
        length_ratio = len(target_sequence) / query_length
        if target_sequence in query_sequence and length_ratio > self.max_subsequence_ratio:
            raise DuplicateError("Hit is a large duplicate of the query.")
        if len(target_sequence) < self.min_hit_length:
            raise LengthError("Template sequence too short.")

    def prefilter(self, query_sequence: str, hit: TemplateHit, max_date: datetime | None) -> PrefilterResult:
        r"""Validate and prefilter one hit, resolving obsolete PDB ids when a release-date table is configured."""
        try:
            pdb_id, chain_id = get_pdb_id_and_chain(hit)
        except TemplateSkipError as error:
            return PrefilterResult(False, error=str(error))
        has_release_table = bool(self.release_dates)
        if has_release_table:
            if pdb_id not in self.release_dates:
                pdb_id = self.obsolete_pdbs.get(pdb_id, pdb_id)
                if pdb_id not in self.release_dates:
                    return PrefilterResult(False, error=f"{pdb_id} date unknown.")
        else:
            pdb_id = self.obsolete_pdbs.get(pdb_id, pdb_id)
        try:
            self._assess_hit(hit, pdb_id, query_sequence, max_date)
        except PrefilterError as error:
            message = f"Hit {pdb_id}_{chain_id} failed prefilter: {error}"
            if self.strict and isinstance(error, (DateError, DuplicateError)):
                return PrefilterResult(False, error=message)
            return PrefilterResult(False, warning=message)
        return PrefilterResult(True)


class TemplateHitProcessor:
    r"""
    Download/read template mmCIF entries, align query and template chains, and build native ``Template`` values.

    The processor keeps an injectable HTTP transport and model-chain aligner for tests. Missing or unusable entries
    are reported per hit and never abort the surrounding search.
    """

    def __init__(
        self,
        config: SearchConfig,
        *,
        transport: HttpTransport | None = None,
        aligner: Any | None = None,
        library: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        mmcif_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.config = config
        self.settings = config.template
        self.mmcif_dir = (
            Path(mmcif_dir) if mmcif_dir is not None else Path(config.resolved_cache_dir) / "templates" / "mmcif"
        )
        self.transport: HttpTransport = urllib_transport if transport is None else transport
        self._aligner = aligner
        self.library = library
        self.sleep = sleep

    def _aligner_instance(self) -> Any:
        if self._aligner is None:
            binary = self.config.require_binary(self.settings.kalign_binary, "kalign")
            self._aligner = Kalign(binary_path=binary)
        return self._aligner

    def _download(self, pdb_id: str) -> bytes:
        path = self.mmcif_dir / f"{pdb_id.lower()}.cif"
        if path.is_file():
            return path.read_bytes()
        url = self.settings.pdbe_url.format(pdb_id=pdb_id.lower())
        last_error: str | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                response = self.transport(
                    "GET",
                    url,
                    data=None,
                    headers={},
                    auth=None,
                    timeout=self.settings.timeout,
                )
            except OSError as error:
                last_error = str(error)
                if attempt < self.settings.max_retries:
                    self.sleep(self.settings.retry_delay)
                continue
            if response.status >= 500 or response.status == 429:
                last_error = f"HTTP {response.status}"
                if attempt < self.settings.max_retries:
                    self.sleep(self.settings.retry_delay)
                continue
            if response.status != 200:
                raise TemplateSkipError(f"CIF download failed for {pdb_id}: HTTP {response.status}")
            if not response.body:
                raise TemplateSkipError(f"Empty CIF download for {pdb_id}")
            path.parent.mkdir(parents=True, exist_ok=True)
            publish(path, response.body)
            return response.body
        raise TemplateSkipError(f"CIF download failed for {pdb_id}: {last_error}")

    @staticmethod
    def _monomer_matches(chain: Any, monomer: MonomerType) -> bool:
        chain_monomers = {int(value) for value in np.unique(CLASS_MONOMER[chain.token_class]) if int(value) != 0}
        return not chain_monomers or chain_monomers == {int(monomer)}

    def _select_chain(self, structure: Any, requested: str, monomer: MonomerType) -> tuple[str, Any]:
        r"""Select the template polymer chain by author name (then label, then a sole polymer chain)."""
        candidates: list[tuple[str, str]] = [("author", requested)]
        available = _polymer_chain_names(structure)
        author_names = [name for namespace, name, _ in available if namespace == "author"]
        label_names = [name for namespace, name, _ in available if namespace == "label"]
        for namespace, names in (("author", author_names), ("label", label_names)):
            exact = [name for name in names if name == requested]
            if exact:
                for name in exact:
                    candidates.append((namespace, name))
            else:
                folded = [name for name in names if name.lower() == requested.lower()]
                for name in folded:
                    candidates.append((namespace, name))
        polymer_instances = _polymer_instances(structure)
        if len(polymer_instances) == 1:
            for namespace, name, _instance in available:
                candidates.append((namespace, name))
        errors: list[str] = []
        for namespace, name in dict.fromkeys(candidates):
            try:
                coordinates = chain_coordinates(structure, [name], namespace=namespace)  # type: ignore[arg-type]
            except OFoldError as error:
                errors.append(f"{namespace}:{name} ({error.code})")
                continue
            chain = coordinates.chains[name]
            if not self._monomer_matches(chain, monomer):
                errors.append(f"{namespace}:{name} (monomer mismatch)")
                continue
            return name, chain
        if len(polymer_instances) == 1:
            chain = _chain_from_instance(structure, polymer_instances[0])
            if self._monomer_matches(chain, monomer):
                return requested, chain
            errors.append(f"instance {polymer_instances[0]} (monomer mismatch)")
        raise TemplateSkipError(
            f"Template chain {requested!r} not found or ambiguous ({', '.join(errors) or 'no polymer chain'})"
        )

    def _align_mapping(self, query_sequence: str, target_sequence: str, *, min_ratio: float = 0.0) -> dict[int, int]:
        if len(query_sequence) < 6 or len(target_sequence) < 6:
            raise TemplateSkipError("Kalign requires sequences of at least six residues")
        try:
            rows = self._aligner_instance().align([query_sequence, target_sequence])
        except Exception as error:
            raise TemplateSkipError(f"Query alignment failed: {error}") from error
        if len(rows) < 2:
            raise TemplateSkipError("Query alignment returned fewer than two rows")
        query_row, target_row = rows[0], rows[1]
        if len(query_row) != len(target_row):
            raise TemplateSkipError("Query alignment rows have different widths")
        mapping: dict[int, int] = {}
        query_index = target_index = -1
        same = count = 0
        for query_symbol, target_symbol in zip(query_row, target_row):
            if query_symbol != "-":
                query_index += 1
            if target_symbol != "-":
                target_index += 1
            if query_symbol != "-" and target_symbol != "-":
                mapping[query_index] = target_index
                count += 1
                if query_symbol == target_symbol:
                    same += 1
        if count > 0 and same / count < min_ratio:
            raise TemplateSkipError("Insufficient similarity to query.")
        if not mapping:
            raise TemplateSkipError("Query and template share no aligned positions")
        if max(mapping) >= len(query_sequence) or max(mapping.values()) >= len(target_sequence):
            raise TemplateSkipError("Alignment mapping index out of bounds")
        return mapping

    @staticmethod
    def _mapped_atom_count(chain: Any, mapping: Mapping[int, int]) -> int:
        mapped = set(mapping.values())
        if not mapped:
            return 0
        mask = np.asarray(chain.coordinate_mask, dtype=bool)
        components = np.asarray(chain.component_index, dtype=np.int64)
        names = chain.atom_symbols
        codes = np.asarray(chain.atom_name, dtype=np.int64)
        coordinates = np.asarray(chain.coordinates, dtype=np.float64)
        count = 0
        for row in np.flatnonzero(mask).tolist():
            if int(components[row]) not in mapped:
                continue
            if names[int(codes[row])].startswith("H"):
                continue
            if not np.isfinite(coordinates[row]).all():
                continue
            count += 1
        return count

    def process(
        self,
        query_sequence: str,
        hit: TemplateHit,
        *,
        entity_id: str,
        target_instance_id: str | None,
        monomer: MonomerType,
        max_date: datetime | None = None,
        obsolete_pdbs: Mapping[str, str] | None = None,
    ) -> SingleTemplateResult:
        r"""Process one hit into a native template, returning an error result when the hit cannot be used."""
        try:
            pdb_id, chain_id = get_pdb_id_and_chain(hit)
        except TemplateSkipError as error:
            return SingleTemplateResult(None, error=str(error))
        if obsolete_pdbs:
            pdb_id = str(obsolete_pdbs.get(pdb_id, pdb_id)).lower()
        try:
            data = self._download(pdb_id)
        except (TemplateSkipError, OSError) as error:
            return SingleTemplateResult(None, error=str(error))
        try:
            source = parse_source(data, format="mmcif")
            release_date = source.metadata.release_date or _DEFAULT_RELEASE_DATE
            if max_date is not None and source.metadata.release_date:
                hit_date = _parse_date(source.metadata.release_date)
                if hit_date is not None and hit_date > max_date:
                    return SingleTemplateResult(None, error=f"Hit {pdb_id} date {hit_date} > {max_date}")
            structure, _report = read_structure(source, library=self.library)
            chain_name, chain = self._select_chain(structure, chain_id, monomer)
            target_sequence = class_sequence(chain.token_class)
            mapping = self._align_mapping(query_sequence, target_sequence)
            if self._mapped_atom_count(chain, mapping) < 5:
                raise TemplateSkipError("Insufficient mapped template atoms (fewer than five)")
            pairs = tuple(sorted(mapping.items()))
            if not pairs or pairs[-1][1] >= len(chain.component_ids):
                raise TemplateSkipError("Residue mapping out of template bounds")
            alignment = TemplateAlignment(entity_id, target_instance_id, chain_name, pairs)
            template = Template(PolymerCoordinates({chain_name: chain}), (alignment,))
            out_sequence = ["-"] * len(query_sequence)
            for query_index, template_index in mapping.items():
                if 0 <= query_index < len(out_sequence) and 0 <= template_index < len(target_sequence):
                    out_sequence[query_index] = target_sequence[template_index]
            sequence_key = "".join(out_sequence).encode("ascii")
            metadata = hit.metadata
            if metadata is not None:
                hit = TemplateHit(
                    hit.index,
                    hit.name,
                    len(mapping),
                    hit.sum_probs,
                    hit.query,
                    target_sequence,
                    tuple(range(len(hit.query))),
                    tuple(mapping.get(index, -1) for index in range(len(hit.query))),
                    metadata,
                )
            return SingleTemplateResult(ProcessedTemplate(template, hit, sequence_key, chain_name, release_date))
        except (OFoldError, TemplateSkipError) as error:
            return SingleTemplateResult(None, error=str(error))
        except Exception as error:
            return SingleTemplateResult(None, error=f"Error processing hit {pdb_id}_{chain_id}: {error}")


def _polymer_instances(structure: Any) -> list[int]:
    r"""Zero-based indices of the known polymer instances of ``structure``."""
    s = structure.system.arrays()
    entity = s["instance_entity"]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    return np.flatnonzero(polymer).tolist()


def _polymer_chain_names(structure: Any) -> list[tuple[str, str, int]]:
    r"""Author and label chain names, with their instance index, of all known polymer instances in ``structure``."""
    s = structure.system.arrays()
    polymer = np.zeros(len(s["instance_entity"]), dtype=bool)
    polymer[_polymer_instances(structure)] = True
    symbols = structure.symbols()
    names: list[tuple[str, str, int]] = []
    author_codes = structure.instance_author_chain
    author_present = known(structure.instance_author_chain_state)
    if "chain" in symbols:
        for instance in np.flatnonzero(author_present & polymer).tolist():
            code = int(author_codes[instance])
            if code >= 0:
                names.append(("author", str(symbols["chain"][code]), int(instance)))
    asym_codes = structure.instance_source_asym
    if "asym" in symbols:
        for instance in np.flatnonzero((asym_codes >= 0) & polymer).tolist():
            names.append(("label", str(symbols["asym"][int(asym_codes[instance])]), int(instance)))
    return list(dict.fromkeys(names))


def _chain_from_instance(structure: Any, instance: int) -> ChainCoordinates:
    r"""Project one polymer instance of ``structure`` to ``ChainCoordinates`` without needing a chain name."""
    system, s = structure.system, structure.system.arrays()
    symbols = system.symbols()
    start, stop = int(s["instance_component_ptr"][instance]), int(s["instance_component_ptr"][instance + 1])
    first, last = int(s["component_atom_ptr"][start]), int(s["component_atom_ptr"][stop])
    classes = token_classes(system)
    entity = s["instance_entity"]
    polymer_type = int(s["entity_polymer_type"][entity[instance]])
    parent_ptr = s["component_definition_parent_ptr"]
    components = range(start, stop)
    return ChainCoordinates(
        polymer_type=symbols["polymer_type"][polymer_type] if polymer_type >= 0 else None,
        component_ids=tuple(str(symbols["component"][int(s["component_symbol"][c])]) for c in components),
        token_class=classes.token[start:stop],
        encoding=classes.encoding[start:stop],
        atom_name=s["atom_symbol"][first:last],
        atom_symbols=tuple(symbols["atom"]),
        component_index=np.repeat(
            np.arange(stop - start, dtype=np.int64), np.diff(s["component_atom_ptr"][start : stop + 1])
        ),
        coordinates=structure.coordinates[first:last],
        coordinate_mask=structure.coordinate_mask[first:last],
        parent_component_ids=tuple(
            tuple(
                str(symbols["parent"][int(p)])
                for p in s["component_definition_parent"][parent_ptr[c] : parent_ptr[c + 1]]
            )
            for c in components
        ),
    )


class TemplateSearcher:
    r"""
    Search structural templates for polymer sequences with HMMER and convert hits to native ``Template`` values.

    Search uses the PDB SEQRES FASTA configured in ``SearchConfig.template``. Hits are prefetched, sorted by
    probability, filtered, deduplicated, downloaded from PDBe (cached under the search cache directory), aligned to
    the query chain with ``kalign`` and converted to OFold's native template representation.
    """

    def __init__(
        self,
        config: SearchConfig,
        *,
        transport: HttpTransport | None = None,
        aligner: Any | None = None,
        library: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        hmmsearch_runner: Callable[[str, MonomerType], str] | None = None,
    ) -> None:
        self.config = config
        self.settings = config.template
        self.cache = Path(config.resolved_cache_dir) / "templates"
        self.transport = transport
        self.aligner = aligner
        self.library = library
        self.sleep = sleep
        self._hmmsearch_runner = hmmsearch_runner
        self._release_dates: dict[str, datetime] | None = None
        self._obsolete_pdbs: dict[str, str] | None = None
        self._processor: TemplateHitProcessor | None = None

    def _load_json_table(self, path: str | None, name: str) -> dict[str, Any]:
        if path is None:
            return {}
        expanded = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(expanded):
            fail("search_database_missing", RequestRef(name, expanded), database=name)
        with open(expanded, encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            fail("search_output_invalid", RequestRef(name, expanded), reason="json_not_object")
        return data

    def _tables(self) -> tuple[dict[str, datetime], dict[str, str]]:
        if self._release_dates is None or self._obsolete_pdbs is None:
            raw_dates = self._load_json_table(self.settings.release_dates_path, "release_dates")
            release_dates: dict[str, datetime] = {}
            for pdb_id, value in raw_dates.items():
                raw = value.get("release_date") if isinstance(value, Mapping) else value
                if raw:
                    try:
                        release_dates[str(pdb_id).lower()] = datetime.strptime(str(raw), "%Y-%m-%d")
                    except ValueError:
                        continue
            obsolete = self._load_json_table(self.settings.obsolete_pdbs_path, "obsolete_pdbs")
            self._release_dates = release_dates
            self._obsolete_pdbs = {str(key).lower(): str(value).lower() for key, value in obsolete.items()}
        return self._release_dates, self._obsolete_pdbs

    def _max_date(self) -> datetime | None:
        return _parse_date(self.settings.max_template_date)

    def _search_output(self, query_sequence: str, a3m: str | None, monomer: MonomerType) -> str:
        template_a3m = a3m if a3m and a3m.strip() else f">query\n{query_sequence}\n"
        if not template_a3m.endswith("\n"):
            template_a3m += "\n"
        settings = self.settings
        config = HmmsearchConfig(
            alphabet="amino" if monomer == MonomerType.PROTEIN else _MOLECULE_BY_MONOMER[monomer],
            e_value=settings.e_value,
            inc_e=settings.inc_e,
            dom_e=settings.dom_e,
            incdom_e=settings.incdom_e,
            filter_f1=settings.filter_f1,
            filter_f2=settings.filter_f2,
            filter_f3=settings.filter_f3,
        )
        identity = json.dumps(
            {
                "database": self.config.resolved_seqres_path,
                "max_msa_sequences": settings.max_msa_sequences,
                "hmmsearch": asdict(config),
                "hmmsearch_binary": settings.hmmsearch_binary,
                "hmmbuild_binary": settings.hmmbuild_binary,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(identity.encode("utf-8"))
        digest.update(template_a3m.encode("utf-8"))
        target = self.cache / "hmmsearch" / f"{digest.hexdigest()[:24]}.a3m"
        if target.is_file():
            return target.read_text(encoding="utf-8")
        if self._hmmsearch_runner is not None:
            output = self._hmmsearch_runner(template_a3m, monomer)
        else:
            output = run_hmmsearch_with_a3m(
                self.config.seqres_path(),
                config,
                settings.max_msa_sequences,
                template_a3m,
                hmmsearch_binary_path=self.config.require_binary(settings.hmmsearch_binary, "hmmsearch"),
                hmmbuild_binary_path=self.config.require_binary(settings.hmmbuild_binary, "hmmbuild"),
                cpu=settings.max_cpu,
            )
        write_text(target, output)
        return output

    def _processor_instance(self) -> TemplateHitProcessor:
        if self._processor is None:
            self._processor = TemplateHitProcessor(
                self.config,
                transport=self.transport,
                aligner=self.aligner,
                library=self.library,
                sleep=self.sleep,
            )
        return self._processor

    def search(
        self,
        query_sequence: str,
        *,
        entity_id: str,
        monomer: MonomerType = MonomerType.PROTEIN,
        target_instance_id: str | None = None,
        msa_a3m: str | None = None,
    ) -> TemplateSearchResult:
        r"""Search templates for one query sequence and return native templates aligned to its entity."""
        if monomer not in _MOLECULE_BY_MONOMER:
            return TemplateSearchResult((), ())
        if len(query_sequence) < self.settings.min_query_length:
            return TemplateSearchResult((), ())
        a3m = self._search_output(query_sequence, msa_a3m, monomer)
        if not a3m.strip():
            return TemplateSearchResult((), ())
        raw_hits = parse_hmmsearch_a3m(
            query_sequence,
            a3m,
            molecules=(_MOLECULE_BY_MONOMER[monomer],),
            skip_first=True,
        )
        release_dates, obsolete_pdbs = self._tables()
        max_date = self._max_date()
        hit_filter = TemplateHitFilter(
            release_dates=release_dates,
            obsolete_pdbs=obsolete_pdbs,
            min_alignment_ratio=self.settings.min_alignment_ratio,
            min_hit_length=self.settings.min_hit_length,
            max_subsequence_ratio=self.settings.max_subsequence_ratio,
            strict=self.settings.strict,
        )
        valid: list[TemplateHit] = []
        errors: list[str] = []
        warnings: list[str] = []
        for hit in raw_hits:
            filtered = hit_filter.prefilter(query_sequence, hit, max_date)
            if filtered.error:
                errors.append(filtered.error)
            if filtered.warning:
                warnings.append(filtered.warning)
            if filtered.valid:
                valid.append(hit)
        valid.sort(key=lambda hit: hit.sum_probs if hit.sum_probs is not None else 0.0, reverse=True)
        deduped: list[TemplateHit] = []
        seen_sequences: set[str] = set()
        for hit in valid:
            sequence = hit.hit_sequence.replace("-", "")
            if sequence in seen_sequences:
                continue
            seen_sequences.add(sequence)
            deduped.append(hit)
        templates: list[Template] = []
        final_hits: list[TemplateHit] = []
        seen_keys: set[bytes] = set()
        processor = self._processor_instance()
        for hit in deduped:
            if len(templates) >= self.settings.max_templates:
                break
            result = processor.process(
                query_sequence,
                hit,
                entity_id=entity_id,
                target_instance_id=target_instance_id,
                monomer=monomer,
                max_date=max_date,
                obsolete_pdbs=obsolete_pdbs,
            )
            if result.error:
                errors.append(result.error)
            if result.warning:
                warnings.append(result.warning)
            processed = result.processed
            if processed is None:
                continue
            if processed.sequence_key in seen_keys:
                continue
            seen_keys.add(processed.sequence_key)
            templates.append(processed.template)
            final_hits.append(processed.hit)
        return TemplateSearchResult(tuple(templates), tuple(final_hits), tuple(errors), tuple(warnings))
