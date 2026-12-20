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

r"""RNA and DNA MSA search through HMMER ``nhmmer``/``hmmbuild``/``hmmalign``."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import re
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..data.molecular import MonomerType
from ..errors import RequestRef, fail
from ..msa import MSA
from .common import (
    FastaRecord,
    Hmmalign,
    Hmmbuild,
    build_msa,
    parse_fasta,
    run_command,
    stockholm_to_a3m,
    write_text,
)
from .config import RNA_DATABASES, SearchConfig

_SHORT_SEQ_LIMIT = 50
_LOWERCASE = re.compile(r"[a-z]")


@dataclass(frozen=True, slots=True)
class HmmerBinaries:
    r"""Resolved HMMER executables used by nucleic-acid MSA searching."""

    nhmmer: str
    hmmbuild: str
    hmmalign: str


class Nhmmer:
    r"""
    Query one nucleotide database with ``nhmmer`` and align hits with ``hmmbuild``/``hmmalign``.

    The workflow follows Mol-1: search the database, convert hits to A3M projected on the query, build a profile from
    the query alone and realign the hits to it.

    Attributes:
        binary: Path to ``nhmmer``.
        hmmbuild_binary: Path to ``hmmbuild``.
        hmmalign_binary: Path to ``hmmalign``.
        database: Database FASTA path.
        alphabet: HMMER alphabet, ``"rna"`` or ``"dna"``.
        cpu: Worker threads passed to ``nhmmer``.
        e_value: E-value threshold.
        filter_f3: F3 filter threshold for long sequences.
        max_sequences: Maximum hit rows retained.
        strand: Optional ``"watson"``/``"crick"``/``"both"`` strand option.
    """

    def __init__(
        self,
        *,
        binary: str,
        hmmbuild_binary: str,
        hmmalign_binary: str,
        database: str,
        alphabet: str,
        cpu: int = 8,
        e_value: float = 1e-3,
        filter_f3: float = 1e-5,
        max_sequences: int = 10_000,
        strand: str | None = None,
    ) -> None:
        self.binary = binary
        self.hmmbuild_binary = hmmbuild_binary
        self.hmmalign_binary = hmmalign_binary
        self.database = database
        self.alphabet = alphabet
        self.cpu = cpu
        self.e_value = e_value
        self.filter_f3 = filter_f3
        self.max_sequences = max_sequences
        self.strand = strand

    def query(self, sequence: str) -> str:
        r"""Search the database for ``sequence`` and return the aligned A3M text without a trailing newline."""
        with tempfile.TemporaryDirectory() as tmp:
            fasta = Path(tmp) / "query.fasta"
            hits = Path(tmp) / "hits.sto"
            fasta.write_text(f">query\n{sequence}\n", encoding="utf-8")
            command = [
                self.binary,
                "-o",
                "/dev/null",
                "--noali",
                "--cpu",
                str(self.cpu),
                "-E",
                str(self.e_value),
            ]
            if self.alphabet:
                command.append(f"--{self.alphabet}")
            if self.strand:
                command.append(f"--{self.strand}")
            f3 = 0.02 if self.alphabet == "rna" and len(sequence) < _SHORT_SEQ_LIMIT else self.filter_f3
            command.extend(["-A", str(hits), "--F3", str(f3), str(fasta), self.database])
            run_command(command, tool="nhmmer")
            if hits.is_file() and hits.stat().st_size > 0:
                limit = self.max_sequences - 1
                if limit <= 0:
                    return f">query\n{sequence}"
                a3m = stockholm_to_a3m(
                    hits.read_text(encoding="utf-8"),
                    max_sequences=limit,
                )
                if not a3m.strip():
                    return f">query\n{sequence}"
                profile = _build_profile_from_a3m(
                    f">query\n{sequence}\n",
                    binary=self.hmmbuild_binary,
                    alphabet=self.alphabet,
                )
                aligned = _align_sequences_to_profile(
                    profile,
                    a3m,
                    binary=self.hmmalign_binary,
                )
                records = parse_fasta(f">query\n{sequence}\n{aligned}")
                final_a3m = "\n".join(f">{record.header}\n{record.sequence}" for record in records)
            else:
                final_a3m = f">query\n{sequence}"
            return final_a3m


def _build_profile_from_a3m(
    a3m: str,
    *,
    binary: str,
    alphabet: str | None,
    model: str = "fast",
    singlemx: bool = False,
) -> str:
    r"""Build an HMM profile string from A3M text with lowercase insertions removed."""
    return Hmmbuild(binary, singlemx=singlemx, alphabet=alphabet).build_profile_from_a3m(a3m)


def _build_profile_from_sto(
    sto: str,
    *,
    binary: str,
    alphabet: str | None,
    model: str = "fast",
    singlemx: bool = False,
) -> str:
    r"""Build an HMM profile string directly from Stockholm text."""
    return Hmmbuild(binary, singlemx=singlemx, alphabet=alphabet).build_profile_from_sto(sto, model)


def _align_sequences_to_profile(profile: str, a3m: str, *, binary: str) -> str:
    r"""Strip gaps from A3M rows and align them to an HMM profile with ``hmmalign``."""
    return Hmmalign(binary).align_sequences_to_profile(profile, a3m)


class NucleicMsaSearcher:
    r"""
    Search nucleotide MSAs for RNA or DNA sequences.

    RNA uses the three configured AlphaFold 3 databases and merges their hits in Mol-1's order (``rfam``,
    ``rnacentral``, ``nt_rna``). DNA uses the explicitly configured DNA databases in their configured order and
    resolves the same HMMER tools. Results are cached under ``cache_dir/nucleic``.
    """

    def __init__(self, config: SearchConfig) -> None:
        self.config = config
        self.settings = config.nucleic
        self.cache = Path(config.resolved_cache_dir) / "nucleic"
        self._binaries: HmmerBinaries | None = None

    def search(self, queries: Mapping[str, str], monomer: MonomerType) -> dict[str, MSA]:
        r"""Return one ``MSA`` per entity ID for RNA or DNA query sequences."""
        if not queries:
            return {}
        if monomer not in (MonomerType.RNA, MonomerType.DNA):
            fail("value_invalid", RequestRef("monomer", str(monomer)), invariant="nucleic_monomer")
        alphabet = "rna" if monomer == MonomerType.RNA else "dna"
        databases = self._databases(monomer)
        unique = tuple(dict.fromkeys(queries.values()))
        merged: dict[str, tuple[FastaRecord, ...]] = {}
        for sequence in unique:
            merged[sequence] = self._merged_records(sequence, alphabet, databases)
        results: dict[str, MSA] = {}
        for entity_id, sequence in queries.items():
            records = merged[sequence]
            results[entity_id] = build_msa(
                entity_id,
                sequence,
                paired=(),
                unpaired=records,
                max_rows=self.config.max_rows,
            )
        return results

    def _databases(self, monomer: MonomerType) -> tuple[tuple[str, str], ...]:
        r"""Resolve databases with their merge order; missing databases raise ``search_database_missing``."""
        if monomer == MonomerType.RNA:
            paths = self.config.rna_databases()
            named = {name: path for (name, _), path in zip(RNA_DATABASES, paths)}
            return tuple((name, named[name]) for name in ("rfam", "rnacentral", "nt_rna"))
        paths = self.config.dna_databases()
        return tuple((f"dna_{index}", path) for index, path in enumerate(paths))

    def _ensure_binaries(self) -> HmmerBinaries:
        if self._binaries is None:
            self._binaries = HmmerBinaries(
                nhmmer=self.config.require_binary(self.settings.nhmmer_binary, "nhmmer"),
                hmmbuild=self.config.require_binary(self.settings.hmmbuild_binary, "hmmbuild"),
                hmmalign=self.config.require_binary(self.settings.hmmalign_binary, "hmmalign"),
            )
        return self._binaries

    def _merged_records(
        self, sequence: str, alphabet: str, databases: Sequence[tuple[str, str]]
    ) -> tuple[FastaRecord, ...]:
        r"""Return the cached or freshly computed deduplicated merge of all database hits."""
        cache_key = _cache_key(
            sequence,
            alphabet,
            databases,
            e_value=self.settings.e_value,
            filter_f3=self.settings.filter_f3,
            max_sequences=self.settings.max_sequences,
        )
        target = self.cache / alphabet / f"{cache_key}.a3m"
        if target.is_file():
            try:
                cached = parse_fasta(target.read_text(encoding="utf-8"))
            except Exception:
                cached = []
            if cached and cached[0].sequence == sequence:
                return tuple(cached)
        binaries = self._ensure_binaries()
        cpu = self.settings.cpu or min(multiprocessing.cpu_count(), 8)

        def run(database: str) -> str:
            return Nhmmer(
                binary=binaries.nhmmer,
                hmmbuild_binary=binaries.hmmbuild,
                hmmalign_binary=binaries.hmmalign,
                database=database,
                alphabet=alphabet,
                cpu=cpu,
                e_value=self.settings.e_value,
                filter_f3=self.settings.filter_f3,
                max_sequences=self.settings.max_sequences,
            ).query(sequence)

        with ThreadPoolExecutor(max_workers=max(1, len(databases))) as executor:
            future_rows = [executor.submit(run, path) for _, path in databases]
            outputs = [future.result() for future in future_rows]
        records: list[FastaRecord] = []
        seen: set[str] = set()
        for text in outputs:
            for record in parse_fasta(text):
                key = _LOWERCASE.sub("", record.sequence)
                if key in seen:
                    continue
                seen.add(key)
                records.append(record)
        if not records or records[0].sequence != sequence:
            records.insert(0, FastaRecord("query", sequence))
        text = "\n".join(f">{record.header}\n{record.sequence}" for record in records) + "\n"
        write_text(target, text)
        return tuple(records)


def _cache_key(
    sequence: str,
    alphabet: str,
    databases: Sequence[tuple[str, str]],
    *,
    e_value: float,
    filter_f3: float,
    max_sequences: int,
) -> str:
    payload = json.dumps(
        {
            "sequence": sequence,
            "alphabet": alphabet,
            "databases": list(databases),
            "e_value": e_value,
            "filter_f3": filter_f3,
            "max_sequences": max_sequences,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
