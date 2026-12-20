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

r"""Shared FASTA/A3M/Stockholm conversion and external command helpers for automatic search."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import RequestRef, fail
from ..io import publish
from ..msa.alignment import MSA, unique_rows

_A3M_INVALID = re.compile(r"[^A-Za-z.\-]")
_A3M_QUERY_INVALID = re.compile(r"[^A-Z.]")
_A3M_INSERTION = re.compile(r"[a-z]")
_QUERY_VALID = re.compile(r"^[A-Z]+$")


@dataclass(frozen=True, slots=True)
class FastaRecord:
    r"""One FASTA/A3M record with its full header text and sequence letters."""

    header: str
    sequence: str


def parse_fasta(text: str) -> list[FastaRecord]:
    r"""Parse FASTA/A3M text into records, ignoring blank lines and ``#`` comments."""
    records: list[FastaRecord] = []
    header: str | None = None
    sequence: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if header is not None:
                records.append(FastaRecord(header, "".join(sequence)))
            header, sequence = line[1:].strip(), []
        else:
            if header is None:
                fail("search_output_invalid", RequestRef("fasta", line[:80]), reason="sequence_before_defline")
            sequence.append(line)
    if header is not None:
        records.append(FastaRecord(header, "".join(sequence)))
    return records


def parse_fasta_dict(text: str) -> dict[str, str]:
    r"""Parse FASTA/A3M text into an insertion-ordered mapping of header to sequence."""
    return {record.header: record.sequence for record in parse_fasta(text)}


def parse_fasta_lists(text: str) -> tuple[list[str], list[str]]:
    r"""Parse FASTA/A3M text into parallel sequences and full description lists, as in Mol-1."""
    records = parse_fasta(text)
    return [record.sequence for record in records], [record.header for record in records]


def parse_kalign_a3m(text: str) -> list[str]:
    r"""Parse a KA-align A3M result into its ordered sequences."""
    return parse_fasta_lists(text)[0]


def render_fasta(records: Iterable[FastaRecord]) -> str:
    r"""Render records as FASTA text with a trailing newline."""
    return "".join(f">{record.header}\n{record.sequence}\n" for record in records)


def to_a3m(sequences: Sequence[str]) -> str:
    r"""Render plain sequences as a numbered A3M input, one ``sequence <index>`` record each."""
    return "".join(f">sequence {index + 1}\n{sequence}\n" for index, sequence in enumerate(sequences))


def project_a3m_row(sequence: str, *, query: bool = False, source: str = "a3m") -> tuple[str, list[int]]:
    r"""
    Project one A3M row onto query columns and its deletion counts.

    Uppercase letters and ``-`` are alignment columns; ``.`` is dropped; lowercase letters are insertions counted on
    the preceding query position exactly as ``ofold.msa.files`` records them.
    """
    invalid = (_A3M_QUERY_INVALID if query else _A3M_INVALID).search(sequence)
    if invalid is not None:
        fail("search_output_invalid", RequestRef(source, sequence[:80]), symbol=invalid[0])
    cleaned = sequence.replace(".", "")
    if _A3M_INSERTION.search(cleaned) is None:
        return cleaned, [0] * len(cleaned)
    codes = np.frombuffer(cleaned.encode("ascii"), dtype=np.uint8)
    emitted = np.flatnonzero(codes <= ord("Z"))
    projected = codes[emitted].tobytes().decode("ascii")
    counts = (np.diff(emitted, prepend=-1) - 1).tolist()
    return projected, counts


def build_msa(
    entity_id: str,
    query: str,
    *,
    paired: Sequence[FastaRecord] = (),
    unpaired: Sequence[FastaRecord] = (),
    max_rows: int | None = None,
) -> MSA:
    r"""
    Construct an OFold ``MSA`` from paired and unpaired A3M records.

    The query is always row 0 of both pools. The paired pool keeps the supplied paired rows in source order; the
    unpaired pool is the deduplicated union of the paired and unpaired rows in source order, excluding duplicate query
    rows. ``paired_headers`` retains the paired headers so species pairing can use them.
    """
    query = query.upper()
    if not query or _QUERY_VALID.fullmatch(query) is None:
        fail("search_output_invalid", RequestRef("query", query[:80]), reason="gapped_or_empty_query")
    if max_rows is not None and max_rows < 1:
        fail("value_invalid", RequestRef("max_rows", str(max_rows)), minimum=1)

    def project(record: FastaRecord) -> tuple[str, list[int]]:
        return project_a3m_row(record.sequence, source=record.header)

    paired_rows: list[tuple[str, list[int], str]] = [(query, [0] * len(query), "query")]
    for record in paired:
        projected, counts = project(record)
        if not projected or projected == query:
            continue
        if len(projected) != len(query):
            fail(
                "search_output_invalid",
                RequestRef("query", query[:80]),
                reason="row_width",
                header=record.header,
                width=len(projected),
            )
        paired_rows.append((projected, counts, record.header))

    # Keep the paired rows as written, but deduplicate the union that populates the unpaired pool, matching the
    # indexed MSA layout.
    supplied_rows: list[tuple[str, list[int]]] = [(row, counts) for row, counts, _ in paired_rows]
    for record in unpaired:
        projected, counts = project(record)
        if not projected or projected == query:
            continue
        if len(projected) != len(query):
            fail(
                "search_output_invalid",
                RequestRef("query", query[:80]),
                reason="row_width",
                header=record.header,
                width=len(projected),
            )
        supplied_rows.append((projected, counts))

    if len(supplied_rows) > 1:
        rows = np.array([row for row, _ in supplied_rows], dtype="S")
        keep = unique_rows(rows)
        unpaired_rows = [supplied_rows[int(index)] for index in keep]
    else:
        unpaired_rows = supplied_rows

    if max_rows is not None:
        paired_rows = paired_rows[:max_rows]
        unpaired_rows = unpaired_rows[:max_rows]

    paired_sequences = tuple(row for row, _, _ in paired_rows)
    paired_counts = np.array([counts for _, counts, _ in paired_rows], dtype=np.uint32).reshape(
        len(paired_rows), len(query)
    )
    unpaired_sequences = tuple(row for row, _ in unpaired_rows)
    unpaired_counts = np.array([counts for _, counts in unpaired_rows], dtype=np.uint32).reshape(
        len(unpaired_rows), len(query)
    )
    return MSA(
        entity_id,
        unpaired_sequences,
        unpaired_counts,
        paired_sequences,
        paired_counts,
        tuple(header for _, _, header in paired_rows),
    )


def msa_to_a3m(msa: MSA, *, header_prefix: str = "sequence") -> str:
    r"""Render an OFold ``MSA`` as equal-width A3M text, paired rows first then remaining unpaired rows."""
    records: list[FastaRecord] = []
    seen: set[str] = set()

    def add(sequence: str, header: str) -> None:
        if sequence in seen:
            return
        seen.add(sequence)
        records.append(FastaRecord(header, sequence))

    headers = msa.paired_headers
    for index, sequence in enumerate(msa.paired_sequences):
        if index == 0:
            add(sequence, "query")
        else:
            header = headers[index] if headers is not None and index < len(headers) else f"{header_prefix}_{index}"
            add(sequence, header)
    for index, sequence in enumerate(msa.unpaired_sequences):
        if index == 0:
            continue
        add(sequence, f"{header_prefix}_{index}")
    return render_fasta(records)


def expand_a3m_rows(rows: Sequence[str]) -> list[str]:
    r"""Expand A3M rows with lowercase insertions into equal-width aligned rows."""
    if not rows:
        return []
    cursors = [list(row) for row in rows]
    output = [""] * len(rows)
    while any(cursors):
        insertion = any(cursor and cursor[0].islower() for cursor in cursors)
        for index, cursor in enumerate(cursors):
            if insertion:
                if cursor and cursor[0].islower():
                    output[index] += cursor.pop(0).upper()
                else:
                    output[index] += "-"
            else:
                if not cursor:
                    fail("search_output_invalid", RequestRef("a3m", ""), reason="inconsistent_row_lengths")
                output[index] += cursor.pop(0)
    return output


def a3m_to_stockholm(a3m: str, max_seqs: int | None = None, *, max_sequences: int | None = None) -> str:
    r"""Convert A3M text to Stockholm 1.0, retaining descriptions in ``#=GS DE`` annotations."""
    limit = max_sequences if max_sequences is not None else max_seqs
    records = parse_fasta(a3m)
    if limit:
        records = records[:limit]
    if not records:
        fail("search_output_invalid", RequestRef("a3m", ""), reason="empty_alignment")
    names = []
    for index, record in enumerate(records):
        token = record.header.split()[0] if record.header.split() else ""
        if not token:
            fail("search_output_invalid", RequestRef("a3m", record.header), reason="empty_defline")
        names.append(f"{token}_{index}")
    descriptions = [record.header.partition(" ")[2].strip() or "<EMPTY>" for record in records]
    aligned = expand_a3m_rows([record.sequence for record in records])
    width = max(len(name) for name in [*names, "#=GC RF"])
    lines = ["# STOCKHOLM 1.0", ""]
    lines.extend(f"#=GS {name} DE {description}" for name, description in zip(names, descriptions))
    lines.append("")
    lines.extend(f"{name:<{width}} {sequence}" for name, sequence in zip(names, aligned))
    reference = "".join("." if symbol == "-" else "x" for symbol in aligned[0])
    lines.extend((f"{'#=GC RF':<{width}} {reference}", "//"))
    return "\n".join(lines)


def stockholm_to_a3m(
    text: str | Iterable[str],
    max_seqs: int | None = None,
    *,
    max_sequences: int | None = None,
    remove_gaps: bool = True,
    linewidth: int | None = None,
) -> str:
    r"""Convert Stockholm to A3M, preserving descriptions and optionally removing query gaps."""
    limit = max_sequences if max_sequences is not None else max_seqs
    lines: Iterable[str] = text.splitlines() if isinstance(text, str) else text
    sequences: dict[str, str] = {}
    descriptions: dict[str, str] = {}
    for raw in lines:
        line = str(raw).strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("#=GS"):
            parts = line.split(maxsplit=3)
            if len(parts) >= 3 and parts[2] == "DE":
                descriptions[parts[1]] = parts[3] if len(parts) == 4 else ""
        elif not line.startswith("#"):
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            name, sequence = parts
            if name not in sequences and limit and len(sequences) >= limit:
                continue
            sequences[name] = sequences.get(name, "") + sequence
    if not sequences:
        return ""
    query = next(iter(sequences.values()))
    chunks: list[str] = []
    for name, sequence in sequences.items():
        if len(sequence) != len(query):
            fail("search_output_invalid", RequestRef("stockholm", name), reason="inconsistent_row_width")
        final = align_to_query(sequence, query).replace(".", "") if remove_gaps else sequence.replace(".", "")
        chunks.append(f">{name} {descriptions.get(name, '')}")
        if linewidth:
            chunks.extend(final[index : index + linewidth] for index in range(0, len(final), linewidth))
        else:
            chunks.append(final)
    return "\n".join(chunks) + "\n"


def align_to_query(sequence: str, query: str) -> str:
    r"""Lowercase residues aligned to a query gap and remove query-gap columns from ``sequence``."""
    if len(sequence) != len(query):
        fail("search_output_invalid", RequestRef("alignment", ""), reason="length_mismatch")
    return "".join(
        symbol if q != "-" else (symbol.lower() if symbol != "-" else "") for symbol, q in zip(sequence, query)
    )


def run_command(
    argv: Sequence[str],
    *,
    tool: str,
    input_text: str | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    r"""Run an external search command, translating launch and status failures to typed OFold errors."""
    command = [os.fspath(part) for part in argv]
    try:
        completed = subprocess.run(
            command,
            input=input_text,
            stdin=subprocess.DEVNULL if input_text is None else None,
            capture_output=True,
            text=True,
            check=False,
            cwd=None if cwd is None else os.fspath(cwd),
        )
    except OSError as error:
        fail(
            "search_binary_missing",
            RequestRef(tool, command[0] if command else tool),
            tool=tool,
            reason=str(error),
        )
    if completed.returncode != 0:
        fail(
            "search_process_failed",
            RequestRef(tool, command[0] if command else tool),
            tool=tool,
            returncode=completed.returncode,
            stderr=(completed.stderr or "").strip()[-500:],
        )
    return completed


def write_text(path: str | os.PathLike[str], text: str) -> Path:
    r"""Publish UTF-8 cache text, creating parent directories, and return the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    publish(target, text.encode("utf-8"))
    return target


def read_text(path: str | os.PathLike[str]) -> str:
    r"""Read UTF-8 text from ``path``."""
    return Path(path).read_text(encoding="utf-8")


def safe_extract_tar(data: bytes, destination: str | os.PathLike[str]) -> Path:
    r"""Extract a tar archive into ``destination``, refusing traversal and absolute member paths."""
    import io
    import tarfile

    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            for member in archive.getmembers():
                name = member.name
                if not name or name.startswith(("/", "\\")) or ".." in Path(name).parts:
                    fail("search_output_invalid", RequestRef("archive", name), reason="unsafe_member")
                if member.issym() or member.islnk():
                    fail("search_output_invalid", RequestRef("archive", name), reason="link_member")
                target = (root / name).resolve()
                if not target.is_relative_to(root):
                    fail("search_output_invalid", RequestRef("archive", name), reason="unsafe_member")
            archive.extractall(root, filter="data")
    except (tarfile.TarError, OSError) as error:
        fail("search_output_invalid", RequestRef("archive", ""), reason=str(error))
    return root


class Kalign:
    r"""Python wrapper of the ``kalign`` binary used to align a query and template chain."""

    def __init__(self, *, binary_path: str) -> None:
        self.path = binary_path

    def align(self, sequences: Sequence[str]) -> list[str]:
        r"""Align equal-input sequences and return the resulting A3M rows."""
        if any(len(sequence) < 6 for sequence in sequences):
            raise ValueError("Kalign requires all sequences to be at least 6 residues long")
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "input.fasta"
            output_path = Path(tmp) / "output.a3m"
            input_path.write_text(to_a3m(sequences), encoding="utf-8")
            run_command(
                [self.path, "-i", str(input_path), "-o", str(output_path), "-format", "fasta"],
                tool="kalign",
            )
            if not output_path.is_file():
                fail("search_output_invalid", RequestRef("kalign", str(output_path)), reason="missing_file")
            return parse_kalign_a3m(output_path.read_text(encoding="utf-8"))


def lazy_fasta_parse(text: str):
    r"""Yield ``(sequence, description)`` pairs from FASTA/A3M text, mirroring Mol-1's streaming parser."""
    header: str | None = None
    sequence: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header:
                yield "".join(sequence), header
            header = line[1:].strip()
            sequence = []
        else:
            sequence.append(line)
    if header:
        yield "".join(sequence), header


@dataclass(frozen=True, slots=True)
class HmmsearchConfig:
    r"""HMMER ``hmmsearch`` filter and E-value thresholds, matching Mol-1 defaults."""

    e_value: float | None = 100.0
    inc_e: float | None = 100.0
    dom_e: float | None = 100.0
    incdom_e: float | None = 100.0
    alphabet: str = "amino"
    filter_f1: float | None = 0.1
    filter_f2: float | None = 0.1
    filter_f3: float | None = 0.1
    filter_max: bool = False


class Hmmbuild:
    r"""Python wrapper of the HMMER ``hmmbuild`` binary."""

    def __init__(self, binary_path: str, *, singlemx: bool = False, alphabet: str | None = None) -> None:
        self.path = binary_path
        self.opts = (["--singlemx"] if singlemx else []) + ([f"--{alphabet}"] if alphabet else [])

    def build(self, msa: str, informat: str, model: str = "fast") -> str:
        r"""Build an HMM profile string from aligned text of format ``informat``."""
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input"
            profile = Path(tmp) / "profile.hmm"
            source.write_text(msa, encoding="utf-8")
            command = [self.path, "--informat", informat, *self.opts]
            if model == "hand":
                command.append("--hand")
            command.extend([str(profile), str(source)])
            run_command(command, tool="hmmbuild")
            return profile.read_text(encoding="utf-8")

    def build_profile_from_a3m(self, a3m: str) -> str:
        r"""Build an HMM from A3M text with lowercase insertions removed (``--informat afa``)."""
        clean = "".join(
            f">{description}\n{re.sub(r'[a-z]+', '', sequence)}\n" for sequence, description in lazy_fasta_parse(a3m)
        )
        if not clean:
            fail("search_output_invalid", RequestRef("a3m", ""), reason="empty_alignment")
        return self.build(clean, "afa")

    def build_profile_from_sto(self, sto: str, model: str = "fast") -> str:
        r"""Build an HMM from Stockholm text (``--informat stockholm``)."""
        return self.build(sto, "stockholm", model)


class Hmmalign:
    r"""Python wrapper of the HMMER ``hmmalign`` binary."""

    def __init__(self, binary_path: str) -> None:
        self.path = binary_path

    def align(self, a3m: str, profile: str, flags: Mapping[str, str] | None = None) -> str:
        r"""Align sequences given in ``a3m`` to ``profile`` and return the A2M/Stockholm output."""
        with tempfile.TemporaryDirectory() as tmp:
            profile_path = Path(tmp) / "profile.hmm"
            input_path = Path(tmp) / "input.a3m"
            output_path = Path(tmp) / "output.a2m"
            profile_path.write_text(profile, encoding="utf-8")
            input_path.write_text(a3m, encoding="utf-8")
            command = [self.path, "-o", str(output_path), "--outformat", "A2M"]
            if flags:
                for key, value in flags.items():
                    command.extend([key, value])
            command.extend([str(profile_path), str(input_path)])
            run_command(command, tool="hmmalign")
            return output_path.read_text(encoding="utf-8")

    def align_sequences_to_profile(self, profile: str, a3m: str) -> str:
        r"""Strip gaps from A3M rows and realign them to ``profile``."""
        clean = "\n".join(
            f">{description}\n{sequence.replace('-', '')}" for sequence, description in lazy_fasta_parse(a3m)
        )
        return self.align(clean, profile)


class Hmmsearch:
    r"""Python wrapper of the HMMER ``hmmsearch`` binary."""

    _FLAG_MAP = (
        ("e_value", "-E"),
        ("inc_e", "--incE"),
        ("dom_e", "--domE"),
        ("incdom_e", "--incdomE"),
        ("filter_f1", "--F1"),
        ("filter_f2", "--F2"),
        ("filter_f3", "--F3"),
    )

    def __init__(
        self,
        *,
        binary_path: str,
        hmmbuild_binary_path: str,
        database_path: str,
        config: HmmsearchConfig | None = None,
        cpu: int = 8,
        builder: Hmmbuild | None = None,
    ) -> None:
        self.path = binary_path
        self.db = database_path
        settings = HmmsearchConfig() if config is None else config
        self.builder = Hmmbuild(hmmbuild_binary_path, alphabet=settings.alphabet) if builder is None else builder
        self.cpu = cpu
        self.flags = ["--max"] if settings.filter_max else []
        if not settings.filter_max:
            for name, flag in self._FLAG_MAP:
                value = getattr(settings, name)
                if value is not None:
                    self.flags.extend([flag, str(value)])

    def query_with_hmm(self, hmm: str) -> str:
        r"""Search the database with an HMM profile string and return hits in A3M format."""
        with tempfile.TemporaryDirectory() as tmp:
            hmm_path = Path(tmp) / "query.hmm"
            sto_path = Path(tmp) / "hits.sto"
            hmm_path.write_text(hmm, encoding="utf-8")
            command = [
                self.path,
                "--noali",
                "--cpu",
                str(self.cpu),
                *self.flags,
                "-A",
                str(sto_path),
                str(hmm_path),
                self.db,
            ]
            run_command(command, tool="hmmsearch")
            if not sto_path.is_file():
                fail("search_output_invalid", RequestRef("hmmsearch", str(sto_path)), reason="missing_file")
            with sto_path.open(encoding="utf-8") as stream:
                return stockholm_to_a3m(stream, remove_gaps=False, linewidth=60)

    def query_with_sto(self, sto: str, model: str = "fast") -> str:
        r"""Build a profile from Stockholm text and search the database."""
        return self.query_with_hmm(self.builder.build_profile_from_sto(sto, model))


def run_hmmsearch_with_a3m(
    database_path: str,
    config: HmmsearchConfig,
    max_a3m_query_sequences: int | None,
    a3m: str,
    *,
    hmmsearch_binary_path: str,
    hmmbuild_binary_path: str,
    cpu: int = 8,
) -> str:
    r"""Convert A3M to Stockholm, build a hand HMM, and search a sequence database."""
    searcher = Hmmsearch(
        binary_path=hmmsearch_binary_path,
        hmmbuild_binary_path=hmmbuild_binary_path,
        database_path=database_path,
        config=config,
        cpu=cpu,
    )
    sto = a3m_to_stockholm(a3m, max_seqs=max_a3m_query_sequences)
    return searcher.query_with_sto(sto, model="hand")


# Mol-1-compatible names used by the template and MSA search workflows.
convert_a3m_to_stockholm = a3m_to_stockholm
convert_stockholm_to_a3m = stockholm_to_a3m
a3m_to_sto_list = expand_a3m_rows
