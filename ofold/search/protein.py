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

r"""Protein MSA search through the ColabFold MMseqs2 HTTP service."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from filelock import FileLock

from ..errors import OFoldError, RequestRef, fail
from ..io import publish
from ..msa import MSA
from .common import FastaRecord, build_msa, parse_fasta, parse_fasta_dict, render_fasta, safe_extract_tar, write_text
from .config import SearchConfig
from .http import HttpResponse, HttpTransport, urllib_transport

_BASIC_USERNAME = "example_user"
_BASIC_PASSWORD = "example_password"
_ENV_A3M = "bfd.mgnify30.metaeuk30.smag30.a3m"
_UNIREF_A3M = "uniref.a3m"
_PAIR_A3M = "pair.a3m"


@dataclass(frozen=True, slots=True)
class ProteinMsaSearchResult:
    r"""Cached unpaired and paired alignment files for one ordered unique sequence list."""

    sequences: tuple[str, ...]
    unpaired_paths: tuple[Path, ...]
    paired_paths: tuple[Path, ...]


class ProteinMsaSearcher:
    r"""
    Search protein MSAs through the ColabFold MMseqs2 HTTP service.

    Unique sequences are searched individually on the unpaired endpoint, preserving their first-appearance order.
    When there is more than one unique sequence, the ordered complex is also submitted to the paired endpoint and
    each chain receives its paired alignment. Results are cached under ``cache_dir/protein`` in the Mol-1 result
    layout: ``unpaired/<digest>/<index>/non_pairing.a3m`` and ``paired/<digest>/<index>/pairing.a3m`` (with a
    single-sequence paired alignment under ``paired/single``), so later runs can reuse them safely.
    """

    def __init__(
        self,
        config: SearchConfig,
        *,
        transport: HttpTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.settings = config.protein
        self.cache = Path(config.resolved_cache_dir) / "protein"
        self.transport: HttpTransport = urllib_transport if transport is None else transport
        self.sleep = sleep

    def search(self, queries: Mapping[str, str]) -> dict[str, MSA]:
        r"""Return one ``MSA`` per entity ID for the given protein query sequences."""
        if not queries:
            return {}
        result = self.search_records(queries)
        entities: dict[str, MSA] = {}
        for entity_id, sequence in queries.items():
            index = result.sequences.index(sequence)
            paired = parse_fasta(result.paired_paths[index].read_text(encoding="utf-8"))
            unpaired = parse_fasta(result.unpaired_paths[index].read_text(encoding="utf-8"))
            entities[entity_id] = build_msa(
                entity_id,
                sequence,
                paired=paired,
                unpaired=unpaired,
                max_rows=self.config.max_rows,
            )
        return entities

    def search_records(self, queries: Mapping[str, str]) -> ProteinMsaSearchResult:
        r"""Ensure and return the cached alignment files for every unique query sequence."""
        sequences = tuple(dict.fromkeys(queries.values()))
        if not sequences:
            return ProteinMsaSearchResult((), (), ())
        unpaired_paths = tuple(self._unpaired(sequence, index) for index, sequence in enumerate(sequences))
        paired_paths = (self._single_paired(sequences[0]),) if len(sequences) == 1 else self._paired(sequences)
        return ProteinMsaSearchResult(sequences, unpaired_paths, paired_paths)

    def _unpaired(self, sequence: str, index: int) -> Path:
        r"""Share the service result across requests for the same sequence."""
        prefix = self.cache / "unpaired" / _digest(sequence)
        target = prefix / str(index) / "non_pairing.a3m"
        if self._cache_valid(target, sequence):
            return target
        prefix.mkdir(parents=True, exist_ok=True)
        with FileLock(prefix.with_suffix(".lock")):
            if not self._cache_valid(target, sequence):
                self._ensure_service_result(f">query_{index}\n{sequence}", prefix, pairing=False)
                self._write_unpaired(prefix, sequence, index)
        return target

    def _single_paired(self, sequence: str) -> Path:
        r"""Write the query-only paired alignment used for a single unique sequence."""
        target = self.cache / "paired" / "single" / _digest(sequence) / "0" / "pairing.a3m"
        expected = f">query\n{sequence}\n"
        if not target.is_file() or target.read_text(encoding="utf-8") != expected:
            write_text(target, expected)
        return target

    def _paired(self, sequences: tuple[str, ...]) -> tuple[Path, ...]:
        r"""Fetch and publish paired alignments once per ordered set of queries."""
        query_text = "\n".join(f">query_{index}\n{sequence}" for index, sequence in enumerate(sequences))
        prefix = self.cache / "paired" / _digest(query_text)
        targets = tuple(prefix / str(index) / "pairing.a3m" for index in range(len(sequences)))
        if all(self._cache_valid(path, seq) for path, seq in zip(targets, sequences)):
            return targets
        prefix.mkdir(parents=True, exist_ok=True)
        with FileLock(prefix.with_suffix(".lock")):
            if not all(self._cache_valid(path, seq) for path, seq in zip(targets, sequences)):
                self._ensure_service_result(query_text, prefix, pairing=True)
                self._write_paired(prefix / _PAIR_A3M, sequences, targets)
        return targets

    def _ensure_service_result(self, query_text: str, prefix: Path, *, pairing: bool) -> None:
        r"""Ensure the service archive is extracted into ``prefix``, downloading it when missing."""
        archive = prefix / "out.tar.gz"
        expected = prefix / (_PAIR_A3M if pairing else _ENV_A3M)
        alternative = prefix / _UNIREF_A3M
        complete = expected.is_file() or (not pairing and alternative.is_file())
        if not complete and archive.is_file():
            try:
                safe_extract_tar(archive.read_bytes(), prefix)
                complete = expected.is_file() or (not pairing and alternative.is_file())
            except OFoldError:
                archive.unlink(missing_ok=True)
        if not complete:
            data = self._download_result(query_text, pairing=pairing)
            publish(archive, data)
            safe_extract_tar(data, prefix)
        if not expected.is_file() and (pairing or not alternative.is_file()):
            fail(
                "search_output_invalid",
                RequestRef("msa_output", expected.name),
                reason="missing_file",
            )

    def _write_unpaired(self, prefix: Path, sequence: str, index: int) -> None:
        r"""Write the Mol-1 ``<prefix>/<index>/non_pairing.a3m`` from extracted env/uniref alignments."""
        env_path = prefix / _ENV_A3M
        uniref_path = prefix / _UNIREF_A3M
        records: list[FastaRecord] = [FastaRecord("query", sequence)]
        for path in (env_path, uniref_path):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8").replace("\x00", "")
            for header, row in parse_fasta_dict(text).items():
                if header.startswith("query_"):
                    if row != sequence:
                        _query_mismatch(path)
                    continue
                records.append(FastaRecord(header, row))
        target = prefix / str(index) / "non_pairing.a3m"
        write_text(target, render_fasta(records))

    @staticmethod
    def _write_paired(path: Path, sequences: tuple[str, ...], targets: tuple[Path, ...]) -> None:
        r"""Validate every returned chunk before publishing the ordered paired alignments."""
        queries = {f"query_{index}": sequence for index, sequence in enumerate(sequences)}
        alignments = {}
        for chunk in path.read_text(encoding="utf-8").split("\x00"):
            records = parse_fasta_dict(chunk)
            if not records:
                continue
            query = next(iter(records))
            if query not in queries:
                _discard_reply(path)
                fail("search_output_invalid", RequestRef("pair.a3m", query[:80]), reason="query_index")
            if records.pop(query) != queries[query]:
                _query_mismatch(path)
            lines = []
            for row_index, (header, row) in enumerate(records.items(), 1):
                # Mol-1 includes the row index in both the accession and the full header.
                parts = header.split("\t")
                parts[0] = f"{parts[0]}_{row_index}/"
                transformed = "\t".join(parts)
                lines.append(f">{transformed}_{row_index}\n{row}\n")
            alignments[query] = "".join(lines)

        for target, (query, sequence) in zip(targets, queries.items()):
            write_text(target, f">query\n{sequence}\n" + alignments.get(query, ""))

    @staticmethod
    def _cache_valid(path: Path, sequence: str) -> bool:
        r"""Whether ``path`` exists and has the requested sequence as its first row."""
        if not path.is_file():
            return False
        try:
            records = parse_fasta(path.read_text(encoding="utf-8"))
        except (OFoldError, UnicodeDecodeError):
            return False
        return bool(records) and records[0].header == "query" and records[0].sequence == sequence

    def _download_result(self, query_text: str, *, pairing: bool) -> bytes:
        r"""Submit one search, poll its ticket, download and return the result archive."""
        endpoint = "ticket/pair" if pairing else "ticket/msa"
        mode = "pairgreedy" if pairing else "env"
        headers = {"User-Agent": self.settings.user_agent} if self.settings.user_agent else {}
        auth = (_BASIC_USERNAME, _BASIC_PASSWORD)
        url = f"{self.settings.host_url}/{endpoint}"
        payload = query_text + "\n"
        for submit_attempt in range(self.settings.max_poll_attempts):
            response = self._request(
                "POST",
                url,
                data={"q": payload, "mode": mode, "email": self.settings.email},
                headers=headers,
                auth=auth,
            )
            result = self._json(response, "submit")
            status = result.get("status")
            if status in ("UNKNOWN", "RATELIMIT"):
                if submit_attempt + 1 >= self.settings.max_poll_attempts:
                    fail(
                        "search_network_failed",
                        RequestRef("msa_service", url),
                        status=str(status),
                        reason="poll_attempts_exhausted",
                    )
                self.sleep(self.settings.poll_interval)
                continue
            if status in ("ERROR", "MAINTENANCE"):
                fail("search_network_failed", RequestRef("msa_service", url), status=str(status))
            identifier = result.get("id")
            if not identifier:
                fail("search_network_failed", RequestRef("msa_service", url), status=str(status))
            break
        else:
            fail("search_network_failed", RequestRef("msa_service", url), reason="poll_attempts_exhausted")

        if status != "COMPLETE":
            status_url = f"{self.settings.host_url}/ticket/{identifier}"
            for _poll_attempt in range(self.settings.max_poll_attempts):
                if status not in ("UNKNOWN", "RUNNING", "PENDING"):
                    break
                self.sleep(self.settings.poll_interval)
                response = self._request("GET", status_url, headers=headers, auth=auth)
                result = self._json(response, "status")
                status = result.get("status")
                if status in ("ERROR", "MAINTENANCE"):
                    fail(
                        "search_network_failed",
                        RequestRef("msa_service", status_url),
                        status=str(status),
                    )
            else:
                if status in ("UNKNOWN", "RUNNING", "PENDING"):
                    fail(
                        "search_network_failed",
                        RequestRef("msa_service", status_url),
                        status=str(status),
                        reason="poll_attempts_exhausted",
                    )
            if status != "COMPLETE":
                fail(
                    "search_network_failed",
                    RequestRef("msa_service", status_url),
                    status=str(status),
                )
        download_url = f"{self.settings.host_url}/result/download/{identifier}"
        response = self._request("GET", download_url, headers=headers, auth=auth)
        if response.status != 200:
            fail(
                "search_network_failed",
                RequestRef("msa_service", download_url),
                status=response.status,
            )
        return response.body

    def _request(
        self,
        method: str,
        url: str,
        *,
        data: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
    ) -> HttpResponse:
        last_error: OSError | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                response = self.transport(
                    method,
                    url,
                    data=data,
                    headers=headers,
                    auth=auth,
                    timeout=self.settings.timeout,
                )
            except OSError as error:
                last_error = error
                if attempt < self.settings.max_retries:
                    self.sleep(self.settings.retry_delay)
                continue
            if response.status >= 500 or response.status == 429:
                last_error = OSError(f"HTTP {response.status}")
                if attempt < self.settings.max_retries:
                    self.sleep(self.settings.retry_delay)
                continue
            if response.status != 200:
                fail(
                    "search_network_failed",
                    RequestRef("msa_service", url),
                    status=response.status,
                    body=response.text[:200],
                )
            return response
        fail("search_network_failed", RequestRef("msa_service", url), reason=str(last_error))

    @staticmethod
    def _json(response: HttpResponse, stage: str) -> dict[str, Any]:
        try:
            value = json.loads(response.text)
        except json.JSONDecodeError:
            fail(
                "search_network_failed",
                RequestRef("msa_service", stage),
                reason="invalid_json",
                body=response.text[:200],
            )
        if not isinstance(value, dict):
            fail("search_network_failed", RequestRef("msa_service", stage), reason="json_not_object")
        return value


def _discard_reply(path: Path) -> None:
    r"""Discard the extracted reply so a later request can fetch it again."""
    members = (_PAIR_A3M,) if path.name == _PAIR_A3M else (_ENV_A3M, _UNIREF_A3M)
    for name in (*members, "out.tar.gz"):
        path.with_name(name).unlink(missing_ok=True)


def _query_mismatch(path: Path) -> NoReturn:
    r"""Discard the mismatched reply so a later request can fetch it again."""
    _discard_reply(path)
    fail("search_output_invalid", RequestRef("msa_output", path.name), reason="query_mismatch")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
