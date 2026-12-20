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

r"""Configuration values for automatic protein/nucleic-acid MSA and template searching."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import chanfig

from ..errors import RequestRef, fail
from ..repository import default_cache_root

#: AlphaFold 3 RNA databases distributed under the public database bucket.
RNA_DATABASE_SOURCE = "https://storage.googleapis.com/alphafold-databases/v3.0"

#: Default RNA database filenames and their CLI-style labels.
RNA_DATABASES = (
    ("nt_rna", "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta"),
    ("rfam", "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"),
    ("rnacentral", "rnacentral_active_seq_id_90_cov_80_linclust.fasta"),
)

DEFAULT_SEQRES_DATABASE = "pdb_seqres_20261001.fasta"


class ProteinMsaConfig(chanfig.Config):
    r"""
    Configure protein MSA search through the ColabFold MMseqs2 HTTP service.

    Attributes:
        host_url: Base URL of the MMseqs2 service.
        user_agent: User agent sent with service requests.
        email: Optional contact email included in submissions.
        timeout: Per-request timeout in seconds.
        poll_interval: Seconds waited before polling or resubmitting a pending ticket.
        max_poll_attempts: Maximum pending submissions or status polls before failing.
        max_retries: Attempts made for one transient network request.
        retry_delay: Seconds waited after a failed transient request.
    """

    host_url: str = "https://api.colabfold.com"
    user_agent: str = "ofold/1.0"
    email: str = ""
    timeout: float = 6.02
    poll_interval: float = 60.0
    max_poll_attempts: int = 100
    max_retries: int = 5
    retry_delay: float = 5.0

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        self.host_url = str(self.host_url).rstrip("/")
        if not self.host_url:
            raise ValueError("search.protein.host_url must not be empty")
        if self.timeout <= 0 or self.poll_interval < 0 or self.retry_delay < 0:
            raise ValueError("search.protein timeouts must be nonnegative")
        if self.max_poll_attempts < 1:
            raise ValueError("search.protein.max_poll_attempts must be positive")
        if self.max_retries < 0:
            raise ValueError("search.protein.max_retries must be nonnegative")


class NucleicMsaConfig(chanfig.Config):
    r"""
    Configure RNA/DNA MSA search through HMMER's ``nhmmer`` against sequence databases.

    RNA defaults to the three clustered AlphaFold 3 RNA databases resolved under the search database
    directory. DNA search needs one or more explicitly configured ``dna_databases``; the release does not
    distribute a DNA database.

    Attributes:
        ntrna_database: Path to the NT-RNA database.
        rfam_database: Path to the Rfam database.
        rnacentral_database: Path to the RNAcentral database.
        dna_databases: Paths of DNA search databases searched for DNA chains.
        e_value: HMMER E-value threshold.
        filter_f3: Default HMMER F3 filter threshold.
        max_sequences: Maximum rows retained in a merged nucleic-acid MSA.
        cpu: Number of worker threads passed to the tools; None uses at most eight CPUs.
        nhmmer_binary: Optional explicit ``nhmmer`` executable.
        hmmbuild_binary: Optional explicit ``hmmbuild`` executable.
        hmmalign_binary: Optional explicit ``hmmalign`` executable.
    """

    ntrna_database: str | None = None
    rfam_database: str | None = None
    rnacentral_database: str | None = None
    dna_databases: Sequence[str] = ()
    e_value: float = 1e-3
    filter_f3: float = 1e-5
    max_sequences: int = 10_000
    cpu: int | None = None
    nhmmer_binary: str | None = None
    hmmbuild_binary: str | None = None
    hmmalign_binary: str | None = None

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        for name in (
            "ntrna_database",
            "rfam_database",
            "rnacentral_database",
            "nhmmer_binary",
            "hmmbuild_binary",
            "hmmalign_binary",
        ):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, os.fspath(value))
        raw = (self.dna_databases,) if isinstance(self.dna_databases, str | os.PathLike) else self.dna_databases
        self.dna_databases = tuple(os.fspath(path) for path in raw)
        if self.max_sequences < 1:
            raise ValueError("search.nucleic.max_sequences must be positive")
        if self.cpu is not None and self.cpu < 1:
            raise ValueError("search.nucleic.cpu must be positive")


class TemplateSearchConfig(chanfig.Config):
    r"""
    Configure structural template search and template structure retrieval.

    Attributes:
        seqres_database: Path to the PDB SEQRES FASTA database used for HMM searches.
        hmmsearch_binary: Optional explicit ``hmmsearch`` executable.
        hmmbuild_binary: Optional explicit ``hmmbuild`` executable.
        kalign_binary: Optional explicit ``kalign`` executable used to align query and template chains.
        max_msa_sequences: Maximum MSA rows used to build the template search HMM.
        max_templates: Maximum templates retained per target entity.
        max_cpu: Number of worker threads passed to HMMER.
        min_query_length: Minimum query chain length eligible for template search.
        min_hit_length: Minimum template chain length retained.
        min_alignment_ratio: Minimum aligned query fraction retained.
        max_subsequence_ratio: Maximum target/query length ratio still rejected as a query duplicate.
        strict: Whether date and duplicate rejections are reported as errors instead of warnings.
        e_value: HMMER E-value threshold.
        inc_e: HMMER inclusion E-value threshold.
        dom_e: HMMER domain E-value threshold.
        incdom_e: HMMER inclusion domain E-value threshold.
        filter_f1: HMMER F1 filter threshold.
        filter_f2: HMMER F2 filter threshold.
        filter_f3: HMMER F3 filter threshold.
        pdbe_url: Template mmCIF download URL template containing ``{pdb_id}``.
        timeout: HTTP download timeout in seconds.
        max_retries: HTTP download attempts.
        retry_delay: Seconds waited between failed download attempts.
        release_dates_path: Optional JSON table mapping PDB ids to release dates.
        obsolete_pdbs_path: Optional JSON table mapping obsolete PDB ids to replacements.
        max_template_date: Optional inclusive ``YYYY-MM-DD`` template release cutoff.
    """

    seqres_database: str | None = None
    hmmsearch_binary: str | None = None
    hmmbuild_binary: str | None = None
    kalign_binary: str | None = None
    max_msa_sequences: int = 300
    max_templates: int = 4
    max_cpu: int = 8
    min_query_length: int = 10
    min_hit_length: int = 10
    min_alignment_ratio: float = 0.1
    max_subsequence_ratio: float = 0.95
    strict: bool = False
    e_value: float = 100.0
    inc_e: float = 100.0
    dom_e: float = 100.0
    incdom_e: float = 100.0
    filter_f1: float = 0.1
    filter_f2: float = 0.1
    filter_f3: float = 0.1
    pdbe_url: str = "https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb_id}.cif"
    timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 2.0
    release_dates_path: str | None = None
    obsolete_pdbs_path: str | None = None
    max_template_date: str | None = None

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        for name in (
            "seqres_database",
            "hmmsearch_binary",
            "hmmbuild_binary",
            "kalign_binary",
            "release_dates_path",
            "obsolete_pdbs_path",
        ):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, os.fspath(value))
        if self.max_template_date is not None:
            self.max_template_date = str(self.max_template_date)
            from datetime import datetime

            try:
                datetime.strptime(self.max_template_date, "%Y-%m-%d")
            except ValueError as error:
                raise ValueError("search.template.max_template_date must be YYYY-MM-DD") from error
        if not 1 <= self.max_templates <= 4:
            raise ValueError("search.template.max_templates must be between one and four")
        if self.max_msa_sequences < 1 or self.max_cpu < 1:
            raise ValueError("search.template row and CPU limits must be positive")
        if self.min_query_length < 1 or self.min_hit_length < 1:
            raise ValueError("search.template length limits must be positive")
        if not 0.0 <= self.min_alignment_ratio <= 1.0:
            raise ValueError("search.template.min_alignment_ratio must be between zero and one")
        if not 0.0 <= self.max_subsequence_ratio <= 1.0:
            raise ValueError("search.template.max_subsequence_ratio must be between zero and one")
        self.strict = bool(self.strict)
        if self.timeout <= 0 or self.retry_delay < 0 or self.max_retries < 0:
            raise ValueError("search.template timeouts must be nonnegative")


class SearchConfig(chanfig.Config):
    r"""
    Configure automatic MSA and template search.

    Search is a fallback: explicitly supplied MSA or template evidence always takes precedence, and search
    fills only missing chains or evidence when enabled. Both MSA and template searching are enabled by default
    at the CLI and inference Runner boundary.

    Attributes:
        enabled: Master switch for automatic search.
        msa: Search missing MSA pools for protein, RNA and DNA chains.
        templates: Search missing structural templates.
        min_chain_length: Minimum polymer chain length searched.
        max_rows: Optional row cap for generated MSA pools.
        cache_dir: Cache directory for search artifacts and downloaded template structures.
        database_dir: Directory holding default search databases.
        protein: Protein MSA service settings.
        nucleic: Nucleic-acid MSA tool and database settings.
        template: Template search settings.
    """

    enabled: bool = True
    msa: bool = True
    templates: bool = True
    min_chain_length: int = 5
    max_rows: int | None = None
    cache_dir: str | None = None
    database_dir: str | None = None
    protein: ProteinMsaConfig = ProteinMsaConfig()
    nucleic: NucleicMsaConfig = NucleicMsaConfig()
    template: TemplateSearchConfig = TemplateSearchConfig()

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        for name in ("cache_dir", "database_dir"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, os.fspath(value))
        if self.min_chain_length < 1:
            raise ValueError("search.min_chain_length must be positive")
        if self.max_rows is not None and self.max_rows < 1:
            raise ValueError("search.max_rows must be positive")
        for name, cls in (
            ("protein", ProteinMsaConfig),
            ("nucleic", NucleicMsaConfig),
            ("template", TemplateSearchConfig),
        ):
            value = getattr(self, name)
            if not isinstance(value, cls):
                setattr(self, name, cls(value if isinstance(value, Mapping) else vars(value)))

    @property
    def resolved_cache_dir(self) -> str:
        r"""Absolute cache directory, honoring ``OFOLD_SEARCH_CACHE`` and ``OFOLD_CACHE_DIR``."""
        raw = self.cache_dir or os.environ.get("OFOLD_SEARCH_CACHE") or os.fspath(default_cache_root() / "search")
        return os.path.abspath(os.path.expanduser(raw))

    @property
    def resolved_database_dir(self) -> str:
        r"""Absolute search database directory, honoring ``OFOLD_SEARCH_DATABASE`` and ``OFOLD_CACHE_DIR``."""
        raw = (
            self.database_dir
            or os.environ.get("OFOLD_SEARCH_DATABASE")
            or os.fspath(default_cache_root() / "databases")
        )
        return os.path.abspath(os.path.expanduser(raw))

    def require_binary(self, explicit: str | None, name: str) -> str:
        r"""Return the executable path for ``name`` or raise ``search_binary_missing``."""
        return resolve_binary(explicit, name)

    @property
    def resolved_seqres_path(self) -> str:
        r"""Absolute PDB SEQRES path, including when only cached search results are available."""
        path = self.template.seqres_database or os.path.join(self.resolved_database_dir, DEFAULT_SEQRES_DATABASE)
        return os.path.abspath(os.path.expanduser(path))

    def seqres_path(self) -> str:
        r"""Path of the PDB SEQRES database, raising ``search_database_missing`` when absent."""
        path = self.resolved_seqres_path
        if not os.path.isfile(path):
            fail(
                "search_database_missing",
                RequestRef("seqres_database", path),
                database="seqres",
                hint=(
                    f"place the PDB SEQRES FASTA at {path}, "
                    "or pass --seqres-database / search.template.seqres_database"
                ),
            )
        return path

    def rna_databases(self) -> tuple[str, ...]:
        r"""Paths of the three RNA databases, reporting every missing path at once."""
        configured = (self.nucleic.ntrna_database, self.nucleic.rfam_database, self.nucleic.rnacentral_database)
        paths = [
            os.path.abspath(
                os.path.expanduser(path if path is not None else os.path.join(self.resolved_database_dir, filename))
            )
            for path, (_, filename) in zip(configured, RNA_DATABASES)
        ]
        missing = [(path, filename) for path, (_, filename) in zip(paths, RNA_DATABASES) if not os.path.isfile(path)]
        if missing:
            lines = [
                f"{path} (from {RNA_DATABASE_SOURCE}/{filename}.zst, decompress with `zstd -d`)"
                for path, filename in missing
            ]
            fail(
                "search_database_missing",
                RequestRef("rna_databases", ", ".join(paths)),
                database="rna",
                missing=", ".join(lines),
            )
        return tuple(paths)

    def dna_databases(self) -> tuple[str, ...]:
        r"""Paths of configured DNA databases, raising ``search_database_missing`` when none exist."""
        configured = self.nucleic.dna_databases
        if not configured:
            fail(
                "search_database_missing",
                RequestRef("dna_databases", ""),
                database="dna",
                hint="configure search.nucleic.dna_databases or --dna-database for DNA MSA search",
            )
        paths = [os.path.abspath(os.path.expanduser(path)) for path in configured]
        missing = [path for path in paths if not os.path.isfile(path)]
        if missing:
            fail(
                "search_database_missing",
                RequestRef("dna_databases", ", ".join(missing)),
                database="dna",
                hint="copy the DNA search database locally or update search.nucleic.dna_databases",
            )
        return tuple(paths)


def resolve_binary(explicit: str | None, name: str) -> str:
    r"""
    Locate an external search binary.

    An explicit path is accepted as a filesystem path or as a command name found on ``PATH``. Missing tools raise
    ``UnsupportedError(search_binary_missing)`` with the tool name and an installation hint.
    """
    import shutil

    if explicit is not None:
        candidate = os.path.expanduser(os.fspath(explicit))
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
        found = shutil.which(candidate)
        if found is not None:
            return found
        fail(
            "search_binary_missing",
            RequestRef(name, str(explicit)),
            tool=name,
            hint=f"install {name} (for example `apt-get install hmmer` or conda/bioconda) or configure its path",
        )
    found = shutil.which(name)
    if found is None:
        fail(
            "search_binary_missing",
            RequestRef(name, name),
            tool=name,
            hint=f"install {name} (for example `apt-get install hmmer` or conda/bioconda) or configure its path",
        )
    return found
