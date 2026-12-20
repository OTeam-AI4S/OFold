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
Environment and asset diagnostics for ``ofold doctor``.

Every probe is lazy and injectable so the doctor never imports accelerator libraries eagerly, never downloads or
builds assets while checking, and can be exercised without network access in tests.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike, fspath
from pathlib import Path
from typing import Any

OK = "ok"
WARN = "warn"
FAIL = "fail"
SKIP = "skip"
_STATUSES = frozenset({OK, WARN, FAIL, SKIP})

#: Optional accelerator operator packages reported by the accelerators check.
ACCELERATOR_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("oops", ("oops",)),
    ("cueq", ("cuequivariance_torch", "cuequivariance", "cueq")),
    ("apex", ("apex",)),
    ("deepspeed", ("deepspeed",)),
)

#: Search binaries checked by :func:`check_binaries`.
SEARCH_BINARIES: tuple[str, ...] = ("nhmmer", "hmmbuild", "hmmalign", "hmmsearch", "kalign")

CCD_ARTIFACT_FILENAME = "components.safetensors"
CCD_PROVENANCE_FILENAME = "components.safetensors.provenance.json"


@dataclass(frozen=True)
class CheckResult:
    r"""One diagnostic check entry."""

    name: str
    status: str
    detail: str
    required: bool = True
    hint: str | None = None

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise ValueError(f"invalid check status {self.status!r}; expected one of: {', '.join(sorted(_STATUSES))}")

    @property
    def optional(self) -> bool:
        r"""Whether this check is optional (the inverse of ``required``)."""
        return not self.required

    @property
    def ok(self) -> bool:
        r"""Whether this entry has status ``ok``."""
        return self.status == OK

    def to_dict(self) -> dict[str, object]:
        r"""Return a deterministic JSON-serializable representation."""
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "required": self.required,
            "optional": self.optional,
            "hint": self.hint,
        }


#: Compatibility aliases for callers that prefer a different entry name.
DoctorCheck = CheckResult
Check = CheckResult


@dataclass(frozen=True)
class DoctorReport:
    r"""Structured result of :func:`run_doctor`."""

    checks: tuple[CheckResult, ...] = ()

    @property
    def entries(self) -> tuple[CheckResult, ...]:
        r"""Alias of ``checks``."""
        return self.checks

    def __iter__(self):
        return iter(self.checks)

    def __len__(self) -> int:
        return len(self.checks)

    def __getitem__(self, index: int | str) -> Any:
        if isinstance(index, str):
            return self.to_dict()[index]
        return self.checks[index]

    @property
    def counts(self) -> dict[str, int]:
        r"""Number of checks in each status."""
        counts = {OK: 0, WARN: 0, FAIL: 0, SKIP: 0}
        for check in self.checks:
            counts[check.status] += 1
        return counts

    @property
    def success(self) -> bool:
        r"""True when no required check failed."""
        return not any(check.required and check.status == FAIL for check in self.checks)

    @property
    def exit_code(self) -> int:
        r"""Process exit code: 0 on success, 1 when a required check failed."""
        return 0 if self.success else 1

    def to_dict(self) -> dict[str, object]:
        r"""Return a deterministic JSON-serializable report dictionary."""
        return {
            "success": self.success,
            "exit_code": self.exit_code,
            "counts": self.counts,
            "checks": [check.to_dict() for check in self.checks],
        }

    def format_text(self) -> str:
        r"""Render a concise human-readable report."""
        labels = {OK: "OK", WARN: "WARN", FAIL: "FAIL", SKIP: "SKIP"}
        lines: list[str] = []
        for check in self.checks:
            requirement = "required" if check.required else "optional"
            lines.append(f"[{labels[check.status]}] {check.name} ({requirement}): {check.detail}")
            if check.hint:
                lines.append(f"       hint: {check.hint}")
        counts = self.counts
        lines.append(
            f"Summary: {counts[FAIL]} failed, {counts[WARN]} warnings, {counts[OK]} ok, {counts[SKIP]} skipped"
        )
        lines.append("Status: OK" if self.success else "Status: FAILED")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format_text()


def _load_torch() -> Any:
    import importlib

    return importlib.import_module("torch")


def _format_bytes(value: float | int | None) -> str:
    if value is None:
        return "unknown"
    value = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TiB"


def check_torch(*, torch_module: Any | None = None) -> CheckResult:
    r"""Check that PyTorch imports and report its version and CUDA build."""
    try:
        module = _load_torch() if torch_module is None else torch_module
    except ModuleNotFoundError as error:
        return CheckResult(
            "torch",
            FAIL,
            f"PyTorch is not installed ({error})",
            required=True,
            hint="install PyTorch, for example `pip install torch`",
        )
    except Exception as error:
        return CheckResult(
            "torch",
            FAIL,
            f"could not import PyTorch: {type(error).__name__}: {error}",
            required=True,
            hint="reinstall PyTorch (`pip install torch`)",
        )
    version = getattr(module, "__version__", "unknown")
    cuda_version = getattr(getattr(module, "version", None), "cuda", None)
    suffix = f" (CUDA {cuda_version} build)" if cuda_version else " (CPU/no CUDA build)"
    return CheckResult("torch", OK, f"PyTorch {version}{suffix}", required=True)


def check_cuda(*, torch_module: Any | None = None) -> CheckResult:
    r"""Check CUDA availability and report the first device's available VRAM without initializing a CUDA context."""
    try:
        module = _load_torch() if torch_module is None else torch_module
    except Exception:
        return CheckResult("cuda", SKIP, "PyTorch is unavailable; skipping CUDA check", required=False)
    cuda = getattr(module, "cuda", None)
    if cuda is None:
        return CheckResult(
            "cuda",
            WARN,
            "PyTorch does not expose torch.cuda; CPU execution only",
            required=False,
            hint="install a CUDA-enabled PyTorch build for GPU acceleration",
        )
    try:
        available = bool(cuda.is_available())
    except Exception as error:
        return CheckResult(
            "cuda",
            WARN,
            f"could not query CUDA availability: {type(error).__name__}: {error}",
            required=False,
            hint="check the NVIDIA driver and CUDA-enabled PyTorch installation",
        )
    if not available:
        return CheckResult(
            "cuda",
            WARN,
            "CUDA is not available; CPU execution only",
            required=False,
            hint="install a CUDA-enabled PyTorch build and a compatible NVIDIA driver for GPU acceleration",
        )
    details: list[str] = []
    try:
        count = int(cuda.device_count())
        details.append(f"{count} device(s)")
    except Exception:
        count = 0
    try:
        name = str(cuda.get_device_name(0))
        if name:
            details.append(name)
    except Exception:
        pass
    total_memory: int | None = None
    free_memory: int | None = None
    try:
        memory = cuda.mem_get_info(0)
        if isinstance(memory, (tuple, list)) and len(memory) >= 2:
            free_memory, total_memory = int(memory[0]), int(memory[1])
    except Exception:
        pass
    if total_memory is None:
        try:
            properties = cuda.get_device_properties(0)
            raw_total = getattr(properties, "total_memory", None)
            if raw_total is not None:
                total_memory = int(raw_total)
        except Exception:
            pass
    if total_memory is not None:
        if free_memory is not None:
            details.append(f"{_format_bytes(free_memory)} free / {_format_bytes(total_memory)} total VRAM")
        else:
            details.append(f"{_format_bytes(total_memory)} total VRAM")
    else:
        details.append("VRAM size unknown")
    return CheckResult("cuda", OK, "; ".join(details), required=False)


def _module_available(name: str, importer: Callable[[str], Any] | None = None) -> bool:
    if importer is not None:
        try:
            result = importer(name)
        except Exception:
            return False
        if isinstance(result, bool):
            return result
        return result is not None
    import importlib
    import importlib.util
    import sys

    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return False
    if spec is None:
        return False
    try:
        importlib.import_module(name)
    except Exception:
        return False
    return True


def check_accelerators(importer: Callable[[str], Any] | None = None) -> CheckResult:
    r"""Best-effort detection of optional accelerator operator packages (oops, cueq, apex, deepspeed)."""
    available: list[str] = []
    missing: list[str] = []
    for label, modules in ACCELERATOR_MODULES:
        found = any(_module_available(module, importer) for module in modules)
        (available if found else missing).append(label)
    if not available:
        return CheckResult(
            "accelerators",
            WARN,
            "no optional accelerator operators detected (oops, cueq, apex, deepspeed); eager/sdpa remain available",
            required=False,
            hint="optionally install `ooperators` or another supported accelerated operator package",
        )
    detail = f"available: {', '.join(available)}"
    if missing:
        detail += f"; unavailable: {', '.join(missing)}"
    return CheckResult("accelerators", OK, detail, required=False)


def check_model(
    reference: str | PathLike[str] = "medium",
    *,
    cache_dir: str | PathLike[str] | None = None,
    model_cache_dir: str | PathLike[str] | None = None,
) -> CheckResult:
    r"""Inspect model weights and repository metadata in a local path or the unified cache without downloading."""
    from . import repository

    raw = fspath(reference) if reference is not None else "medium"
    repo_id = repository.model_repo_id(raw)
    roots: list[Path] = []
    if model_cache_dir is not None:
        roots.append(Path(model_cache_dir).expanduser())
    if cache_dir is not None:
        base = Path(cache_dir).expanduser()
        roots.extend((base / "models", base))
    if not roots:
        roots.append(repository.default_model_cache_dir())
    path = repository.find_cached_model(raw, cache_dirs=roots)
    if path is None:
        label = f"{raw!r} ({repo_id})" if repo_id and repo_id != raw else repr(raw)
        cache_text = ", ".join(os.fspath(root) for root in roots)
        alias = raw.strip().lower()
        command = (
            f"ofold download --model {alias}" if alias in repository.MODEL_ALIASES else f"ofold download --model {raw}"
        )
        return CheckResult(
            "model",
            FAIL,
            f"model {label} was not found locally or in cache ({cache_text})",
            required=True,
            hint=f"run `{command}` or pass a local --model path",
        )
    if not path.is_dir():
        return CheckResult(
            "model",
            FAIL,
            f"model repository path is not a directory: {path}",
            required=True,
            hint="pass a model directory or download one with `ofold download --model medium`",
        )
    missing: list[str] = []
    metadata: dict[str, dict[str, Any]] = {}
    for filename in ("model.json", "processor.json"):
        file = path / filename
        if not file.is_file():
            missing.append(filename)
            continue
        try:
            values = json.loads(file.read_text(encoding="utf-8"))
        except Exception as error:
            return CheckResult(
                "model",
                FAIL,
                f"invalid {filename} in {path}: {type(error).__name__}: {error}",
                required=True,
                hint="re-download or rebuild the model repository",
            )
        if not isinstance(values, dict):
            return CheckResult(
                "model",
                FAIL,
                f"invalid {filename} in {path}: expected a JSON object",
                required=True,
                hint="re-download or rebuild the model repository",
            )
        metadata[filename] = values
    single_weights = path / "model.safetensors"
    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            index_values = json.loads(index_file.read_text(encoding="utf-8"))
            weight_map = index_values.get("weight_map") if isinstance(index_values, dict) else None
            if not isinstance(weight_map, dict):
                raise ValueError("weight_map is not an object")
            shard_names = sorted({str(name) for name in weight_map.values()})
            missing_shards = [name for name in shard_names if not (path / name).is_file()]
            if missing_shards:
                missing.append(f"weight shards: {', '.join(missing_shards)}")
        except Exception as error:
            return CheckResult(
                "model",
                FAIL,
                f"invalid model.safetensors.index.json in {path}: {type(error).__name__}: {error}",
                required=True,
                hint="re-download or rebuild the model repository",
            )
    elif not single_weights.is_file():
        missing.append("model.safetensors or model.safetensors.index.json")
    if missing:
        return CheckResult(
            "model",
            FAIL,
            f"incomplete model repository at {path}: missing {', '.join(missing)}",
            required=True,
            hint="re-download the model with `ofold download --model medium`",
        )
    metadata_note: str | None = None
    version: object = None
    meta_file = path / "meta.yaml"
    if meta_file.is_file():
        try:
            text = meta_file.read_text(encoding="utf-8")
            try:
                import yaml

                parsed = yaml.safe_load(text)
                if isinstance(parsed, dict):
                    version = parsed.get("version")
            except ImportError:
                match = re.search(r"^\s*version\s*:\s*([^\s#]+)", text, re.MULTILINE)
                if match:
                    version = match.group(1).strip("\"'")
        except Exception as error:
            metadata_note = f"meta.yaml unreadable: {type(error).__name__}: {error}"
    else:
        metadata_note = "meta.yaml missing"
    model_values = metadata.get("model.json", {})
    processor_values = metadata.get("processor.json", {})
    architecture = model_values.get("architecture", "unknown")
    dtype = processor_values.get("dtype", "unknown")
    detail = (
        f"{path} (version={version if version is not None else 'unknown'}, architecture={architecture}, dtype={dtype})"
    )
    if metadata_note:
        detail += f"; {metadata_note}"
    status = WARN if metadata_note else OK
    return CheckResult("model", status, detail, required=True)


def check_ccd(
    ccd_path: str | PathLike[str] | None = None,
    *,
    discover: Callable[[], Path | None] | None = None,
    validator: Callable[[Path], Any] | None = None,
    loader: Callable[[Path], Any] | None = None,
) -> CheckResult:
    r"""
    Check that a local CCD artifact exists and passes integrity validation without downloading or building.

    Uses ``OFOLD_CCD_ARTIFACT``, ``discover_ccd_artifact()`` and ``validate_library``/``load_library``.
    """
    candidate: Path | None
    if ccd_path is not None:
        candidate = Path(ccd_path).expanduser()
    else:
        env_artifact = os.environ.get("OFOLD_CCD_ARTIFACT", "").strip()
        if env_artifact:
            candidate = Path(env_artifact).expanduser()
        else:
            if discover is None:
                try:
                    from .chemistry.definitions import discover_ccd_artifact as discover_fn
                except Exception as error:
                    return CheckResult(
                        "ccd",
                        FAIL,
                        f"could not inspect CCD discovery: {type(error).__name__}: {error}",
                        required=True,
                        hint="run `ofold download --ccd`",
                    )
            else:
                discover_fn = discover
            try:
                found = discover_fn()
            except Exception as error:
                return CheckResult(
                    "ccd",
                    FAIL,
                    f"could not discover CCD artifact: {type(error).__name__}: {error}",
                    required=True,
                    hint="run `ofold download --ccd`",
                )
            candidate = Path(found).expanduser() if found is not None else None
    if candidate is None:
        return CheckResult(
            "ccd",
            FAIL,
            "CCD artifact not found in ./ccd or ~/.cache/ofold/ccd",
            required=True,
            hint="run `ofold download --ccd` (or set OFOLD_CCD_ARTIFACT / OFOLD_CCD_DOWNLOAD_URL)",
        )
    if candidate.is_dir():
        artifact = candidate / CCD_ARTIFACT_FILENAME
    else:
        artifact = candidate
    if not artifact.is_file():
        return CheckResult(
            "ccd",
            FAIL,
            f"CCD artifact not found: {artifact}",
            required=True,
            hint="run `ofold download --ccd` (or set OFOLD_CCD_ARTIFACT / OFOLD_CCD_DOWNLOAD_URL)",
        )
    directory = artifact.parent
    sidecar = directory / f"{artifact.name}.provenance.json"
    try:
        if artifact.name == CCD_ARTIFACT_FILENAME and (sidecar.is_file() or validator is not None):
            if validator is None:
                from .chemistry.definitions import validate_library

                validate_library(directory)
            else:
                validator(directory)
        if loader is None:
            from .chemistry.definitions import load_library

            library = load_library(artifact)
        else:
            library = loader(artifact)
    except FileNotFoundError as error:
        if artifact.name == CCD_ARTIFACT_FILENAME and not sidecar.is_file() and validator is None:
            try:
                if loader is None:
                    from .chemistry.definitions import load_library

                    library = load_library(artifact)
                else:
                    library = loader(artifact)
            except Exception as load_error:
                return CheckResult(
                    "ccd",
                    FAIL,
                    f"invalid CCD artifact at {artifact}: {type(load_error).__name__}: {load_error}",
                    required=True,
                    hint="run `ofold download --ccd --force` to rebuild the artifact",
                )
            version = getattr(getattr(library, "provenance", None), "content_version", "unknown")
            return CheckResult(
                "ccd",
                OK,
                f"{artifact} (content_version={version}); provenance sidecar not present: {error}",
                required=True,
            )
        return CheckResult(
            "ccd",
            FAIL,
            f"CCD artifact failed validation at {artifact}: {type(error).__name__}: {error}",
            required=True,
            hint="run `ofold download --ccd --force` to rebuild the artifact",
        )
    except Exception as error:
        return CheckResult(
            "ccd",
            FAIL,
            f"CCD artifact failed validation at {artifact}: {type(error).__name__}: {error}",
            required=True,
            hint="run `ofold download --ccd --force` to rebuild the artifact",
        )
    version = getattr(getattr(library, "provenance", None), "content_version", "unknown")
    if artifact.name != CCD_ARTIFACT_FILENAME or not sidecar.is_file():
        detail = f"{artifact} (content_version={version}); provenance sidecar not validated"
        return CheckResult("ccd", OK, detail, required=True)
    return CheckResult("ccd", OK, f"{artifact} (content_version={version})", required=True)


def check_binaries(
    binaries: Sequence[str] | None = None,
    *,
    which: Callable[[str], str | None] | None = None,
) -> CheckResult:
    r"""Check optional search binaries (HMMER suite and Kalign) on PATH."""
    names = tuple(SEARCH_BINARIES if binaries is None else binaries)
    which_fn = shutil.which if which is None else which
    found: list[str] = []
    missing: list[str] = []
    for name in names:
        try:
            resolved = which_fn(name)
        except Exception:
            resolved = None
        (found if resolved else missing).append(name)
    if not missing:
        return CheckResult("binaries", OK, f"found: {', '.join(found) or 'none'}", required=False)
    detail = f"missing: {', '.join(missing)}"
    if found:
        detail += f"; found: {', '.join(found)}"
    return CheckResult(
        "binaries",
        WARN,
        detail,
        required=False,
        hint="install HMMER and Kalign (for example `apt-get install hmmer kalign` or conda/bioconda)",
    )


_HMMER_PARSER_SAMPLE_STO = """# STOCKHOLM 1.0
#=GF AU HMMER 3.3.2
#=GF SQ 2
#=GS 5b83_A/77-152 DE [subseq from] mol:protein length:304 tetra ubiquitin
#=GS 1pga_A/1-56 DE [subseq from] mol:protein length:56 PROTEIN G
5b83_A/77-152  AC-DEF
1pga_A/1-56    ACDE-F
//
"""


def check_search_parser() -> CheckResult:
    r"""Exercise the template-hit parser on real HMMER/PDB SEQRES hit descriptions."""
    try:
        from .search.common import stockholm_to_a3m
        from .search.template import parse_hmmsearch_a3m

        a3m = stockholm_to_a3m(_HMMER_PARSER_SAMPLE_STO, remove_gaps=False)
        hits = parse_hmmsearch_a3m("ACDEFG", a3m)
    except Exception as error:
        return CheckResult(
            "search",
            FAIL,
            f"HMMER template-hit parser failed: {type(error).__name__}: {error}",
            required=True,
            hint="check the OFold installation and HMMER search parser",
        )
    if len(hits) != 2 or hits[0].metadata is None or hits[0].metadata.pdb_id != "5b83":
        return CheckResult(
            "search",
            FAIL,
            f"HMMER template-hit parser returned {len(hits)} unexpected hit(s)",
            required=True,
            hint="check the OFold installation and HMMER search parser",
        )
    return CheckResult(
        "search",
        OK,
        "HMMER template-hit parser accepted real PDB SEQRES hit descriptions",
        required=True,
    )


def _database_paths(
    search_config: Any | None,
    database_dir: str | PathLike[str] | None,
) -> tuple[Any, Path, list[tuple[str, Path]]]:
    from .search.config import DEFAULT_SEQRES_DATABASE, RNA_DATABASES, SearchConfig

    if search_config is None:
        configured_dir = database_dir
        if configured_dir is None and not os.environ.get("OFOLD_SEARCH_DATABASE"):
            from .download import databases_cache_dir

            configured_dir = databases_cache_dir()
        config = SearchConfig(database_dir=os.fspath(configured_dir) if configured_dir is not None else None)
    else:
        config = search_config
    if database_dir is not None:
        base = Path(database_dir).expanduser().absolute()
        base_string = os.fspath(base)
        seqres_configured = config.template.seqres_database
        seqres = (
            Path(seqres_configured).expanduser().absolute()
            if seqres_configured
            else Path(os.path.join(base_string, DEFAULT_SEQRES_DATABASE))
        )
        configured_rna = (
            config.nucleic.ntrna_database,
            config.nucleic.rfam_database,
            config.nucleic.rnacentral_database,
        )
        rna = [
            (
                label,
                Path(configured).expanduser().absolute() if configured else Path(os.path.join(base_string, filename)),
            )
            for configured, (label, filename) in zip(configured_rna, RNA_DATABASES)
        ]
        return config, seqres, rna
    seqres = Path(config.resolved_seqres_path)
    base_string = config.resolved_database_dir
    configured_rna = (
        config.nucleic.ntrna_database,
        config.nucleic.rfam_database,
        config.nucleic.rnacentral_database,
    )
    rna = [
        (
            label,
            Path(configured).expanduser().absolute() if configured else Path(os.path.join(base_string, filename)),
        )
        for configured, (label, filename) in zip(configured_rna, RNA_DATABASES)
    ]
    return config, seqres, rna


def check_databases(
    *,
    search_config: Any | None = None,
    database_dir: str | PathLike[str] | None = None,
) -> CheckResult:
    r"""Check that the default RNA databases and PDB SEQRES FASTA exist in the search database directory."""
    try:
        _, seqres, rna = _database_paths(search_config, database_dir)
    except Exception as error:
        return CheckResult(
            "databases",
            WARN,
            f"could not resolve search database paths: {type(error).__name__}: {error}",
            required=False,
            hint="run `ofold download --databases`",
        )
    missing: list[str] = []
    for label, path in rna:
        if not path.is_file():
            missing.append(f"{label} ({path})")
    if not seqres.is_file():
        missing.append(f"seqres ({seqres})")
    if missing:
        return CheckResult(
            "databases",
            WARN,
            f"missing: {', '.join(missing)}",
            required=False,
            hint="run `ofold download --databases` or configure search.database_dir / --search-database-dir",
        )
    return CheckResult(
        "databases",
        OK,
        f"all {len(rna) + 1} default databases present under {seqres.parent}",
        required=False,
    )


def probe_msa_service(host_url: str, timeout: float = 2.0) -> dict[str, object]:
    r"""Default HTTP probe for the MSA service; any response with a status below 500 counts as reachable.

    The service only answers its ``ticket/*`` endpoints, so the root URL returns a 4xx status on a healthy host.
    A 5xx status or a connection error means the service is down.
    """
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    request = Request(host_url, method="HEAD", headers={"User-Agent": "ofold-doctor"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return {"reachable": True, "status": getattr(response, "status", None)}
    except HTTPError as error:
        return {"reachable": error.code < 500, "status": error.code}


def _invoke_service_probe(probe: Callable[..., Any], host_url: str, timeout: float) -> Any:
    try:
        signature = inspect.signature(probe)
    except (TypeError, ValueError):
        return probe(host_url, timeout=timeout)
    parameters = signature.parameters
    if "timeout" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    ):
        return probe(host_url, timeout=timeout)
    positional = [
        parameter
        for parameter in parameters.values()
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return probe(host_url, timeout)
    return probe(host_url)


def check_msa_service(
    *,
    search_config: Any | None = None,
    database_dir: str | PathLike[str] | None = None,
    host_url: str | None = None,
    probe: Callable[..., Any] | None = None,
    timeout: float = 2.0,
) -> CheckResult:
    r"""Check reachability of the configured protein MSA HTTP service with a short-timeout probe."""
    if host_url is None:
        try:
            if search_config is not None:
                config = search_config
            else:
                from .search.config import SearchConfig

                config = SearchConfig()
            host_url = str(config.protein.host_url)
        except Exception as error:
            return CheckResult(
                "msa_service",
                WARN,
                f"could not resolve MSA service URL: {type(error).__name__}: {error}",
                required=False,
                hint="configure search.protein.host_url",
            )
    probe_fn = probe_msa_service if probe is None else probe
    try:
        result = _invoke_service_probe(probe_fn, host_url, timeout)
    except Exception as error:
        return CheckResult(
            "msa_service",
            WARN,
            f"{host_url} unreachable: {type(error).__name__}: {error}",
            required=False,
            hint="check network/proxy access or configure search.protein.host_url",
        )
    status_code: object = None
    error_text: str | None = None
    reachable: bool
    if isinstance(result, bool):
        reachable = result
    elif isinstance(result, int):
        status_code = result
        reachable = 100 <= result < 400
    elif isinstance(result, Mapping):
        error_text = str(result.get("error")) if result.get("error") else None
        status_code = result.get("status", result.get("status_code"))
        if "reachable" in result:
            reachable = bool(result["reachable"])
        elif "ok" in result:
            reachable = bool(result["ok"])
        elif isinstance(status_code, int):
            reachable = 100 <= status_code < 400
        elif error_text:
            reachable = False
        else:
            reachable = True
    elif result is None:
        reachable = True
    elif isinstance(result, (tuple, list)) and result:
        reachable = bool(result[0])
        if len(result) > 1:
            status_code = result[1]
    elif isinstance(result, str):
        reachable = result.strip().lower() not in {"", "error", "false", "unreachable", "failed"}
        if not reachable:
            error_text = result
    else:
        reachable = bool(result)
    if reachable:
        detail = f"{host_url} reachable"
        if isinstance(status_code, int):
            detail += f" (HTTP {status_code})"
        return CheckResult("msa_service", OK, detail, required=False)
    detail = f"{host_url} unreachable"
    if isinstance(status_code, int):
        detail += f" (HTTP {status_code})"
    if error_text:
        detail += f": {error_text}"
    return CheckResult(
        "msa_service",
        WARN,
        detail,
        required=False,
        hint="check network/proxy access or configure search.protein.host_url",
    )


def _call_with_context(function: Callable[..., Any], context: Mapping[str, Any]) -> Any:
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(**context)
    parameters = signature.parameters
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return function(**context)
    accepted = {
        name: value
        for name, value in context.items()
        if name in parameters
        and parameters[name].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return function(**accepted)


def _coerce_check(value: Any, fallback_name: str) -> CheckResult:
    if isinstance(value, CheckResult):
        return value
    if isinstance(value, Mapping):
        status = str(value.get("status", FAIL))
        return CheckResult(
            name=str(value.get("name", fallback_name)),
            status=status,
            detail=str(value.get("detail", "")),
            required=bool(value.get("required", True)),
            hint=value.get("hint"),
        )
    if isinstance(value, bool):
        return CheckResult(
            fallback_name, OK if value else FAIL, "probe returned true" if value else "probe returned false"
        )
    if isinstance(value, tuple) and len(value) >= 2:
        return CheckResult(
            fallback_name, str(value[0]), str(value[1]), required=bool(value[2]) if len(value) > 2 else True
        )
    raise TypeError(f"check returned unsupported value: {type(value).__name__}")


def _evaluate_check(
    candidate: Callable[..., Any] | CheckResult,
    context: Mapping[str, Any],
    fallback_name: str,
) -> list[CheckResult]:
    if isinstance(candidate, CheckResult):
        return [candidate]
    try:
        result = _call_with_context(candidate, context)
    except Exception as error:
        return [
            CheckResult(
                fallback_name,
                FAIL,
                f"check failed: {type(error).__name__}: {error}",
                required=True,
            )
        ]
    if (
        isinstance(result, (list, tuple))
        and result
        and all(isinstance(item, (CheckResult, Mapping)) for item in result)
    ):
        entries: list[CheckResult] = []
        for item in result:
            entries.append(_coerce_check(item, fallback_name))
        return entries
    try:
        return [_coerce_check(result, fallback_name)]
    except Exception as error:
        return [
            CheckResult(
                fallback_name,
                FAIL,
                f"check returned an invalid result: {type(error).__name__}: {error}",
                required=True,
            )
        ]


def run_doctor(
    model: str | PathLike[str] | None = "medium",
    *,
    cache_dir: str | PathLike[str] | None = None,
    model_cache_dir: str | PathLike[str] | None = None,
    ccd_path: str | PathLike[str] | None = None,
    database_dir: str | PathLike[str] | None = None,
    search_config: Any | None = None,
    binaries: Sequence[str] | None = None,
    checks: Mapping[str, Callable[..., Any] | CheckResult] | None = None,
    torch_check: Callable[..., Any] | CheckResult | None = None,
    cuda_check: Callable[..., Any] | CheckResult | None = None,
    accelerator_check: Callable[..., Any] | CheckResult | None = None,
    model_check: Callable[..., Any] | CheckResult | None = None,
    ccd_check: Callable[..., Any] | CheckResult | None = None,
    binary_check: Callable[..., Any] | CheckResult | None = None,
    search_check: Callable[..., Any] | CheckResult | None = None,
    database_check: Callable[..., Any] | CheckResult | None = None,
    msa_check: Callable[..., Any] | CheckResult | None = None,
    msa_probe: Callable[..., Any] | None = None,
    msa_timeout: float = 2.0,
    torch_probe: Callable[..., Any] | CheckResult | None = None,
    cuda_probe: Callable[..., Any] | CheckResult | None = None,
    accelerator_probe: Callable[..., Any] | CheckResult | None = None,
    operator_probe: Callable[..., Any] | CheckResult | None = None,
    model_probe: Callable[..., Any] | CheckResult | None = None,
    ccd_probe: Callable[..., Any] | CheckResult | None = None,
    binary_probe: Callable[..., Any] | CheckResult | None = None,
    database_probe: Callable[..., Any] | CheckResult | None = None,
    extra_checks: Sequence[Callable[..., Any] | CheckResult] = (),
) -> DoctorReport:
    r"""
    Run all diagnostics and return a structured :class:`DoctorReport`.

    Checks are lazy and injectable. Supply replacement check functions through ``checks`` (keyed by check name),
    the individual ``*_check`` arguments, or the ``*_probe`` aliases. The MSA HTTP probe is injected with
    ``msa_probe`` and defaults to a short-timeout HEAD request. The doctor never downloads or builds assets.
    """
    override_map: dict[str, Any] = dict(checks or {})

    def choose(name: str, *values: Any) -> Any:
        for value in values:
            if value is not None:
                return value
        return override_map.get(name)

    torch_candidate = choose("torch", torch_check, torch_probe)
    cuda_candidate = choose("cuda", cuda_check, cuda_probe)
    accelerator_candidate = choose("accelerators", accelerator_check, accelerator_probe, operator_probe)
    model_candidate = choose("model", model_check, model_probe)
    ccd_candidate = choose("ccd", ccd_check, ccd_probe)
    binary_candidate = choose("binaries", binary_check, binary_probe)
    search_candidate = choose("search", search_check)
    database_candidate = choose("databases", database_check, database_probe)
    msa_candidate = choose("msa_service", msa_check)

    model_reference: str | PathLike[str] = "medium" if model is None else model
    entries: list[CheckResult] = []
    plan: list[tuple[str, Any, dict[str, Any]]] = [
        ("torch", torch_candidate if torch_candidate is not None else check_torch, {}),
        ("cuda", cuda_candidate if cuda_candidate is not None else check_cuda, {}),
        (
            "accelerators",
            accelerator_candidate if accelerator_candidate is not None else check_accelerators,
            {},
        ),
        (
            "model",
            model_candidate if model_candidate is not None else check_model,
            {"reference": model_reference, "cache_dir": cache_dir, "model_cache_dir": model_cache_dir},
        ),
        (
            "ccd",
            ccd_candidate if ccd_candidate is not None else check_ccd,
            {"ccd_path": ccd_path, "cache_dir": cache_dir},
        ),
        ("binaries", binary_candidate if binary_candidate is not None else check_binaries, {"binaries": binaries}),
        ("search", search_candidate if search_candidate is not None else check_search_parser, {}),
        (
            "databases",
            database_candidate if database_candidate is not None else check_databases,
            {"search_config": search_config, "database_dir": database_dir},
        ),
        (
            "msa_service",
            msa_candidate if msa_candidate is not None else check_msa_service,
            {
                "search_config": search_config,
                "database_dir": database_dir,
                "probe": msa_probe,
                "timeout": msa_timeout,
            },
        ),
    ]
    for name, candidate, context in plan:
        entries.extend(_evaluate_check(candidate, context, name))
    for extra in extra_checks:
        entries.extend(_evaluate_check(extra, {}, "extra"))
    return DoctorReport(tuple(entries))


def doctor_report(*args: Any, **kwargs: Any) -> DoctorReport:
    r"""Alias of :func:`run_doctor` returning a :class:`DoctorReport` with ``to_dict()``."""
    return run_doctor(*args, **kwargs)


__all__ = (
    "ACCELERATOR_MODULES",
    "Check",
    "CheckResult",
    "DoctorCheck",
    "DoctorReport",
    "FAIL",
    "OK",
    "SEARCH_BINARIES",
    "SKIP",
    "WARN",
    "check_accelerators",
    "check_binaries",
    "check_ccd",
    "check_cuda",
    "check_databases",
    "check_model",
    "check_msa_service",
    "check_search_parser",
    "check_torch",
    "doctor_report",
    "probe_msa_service",
    "run_doctor",
)
