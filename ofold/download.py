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
One-click onboarding downloads for OFold.

All persistent assets live under the unified cache root ``~/.cache/ofold`` with the layout::

    models/      Hugging Face model snapshots (via ``cache_dir``)
    ccd/         chemical component dictionary artifact (``components.safetensors``)
    databases/   RNA and PDB SEQRES search databases
    msa/         cached multiple sequence alignments
    templates/   cached structural templates

The CCD helper uses an existing valid local/cache artifact when present, downloads a prebuilt artifact when
``OFOLD_CCD_DOWNLOAD_URL`` (or an explicit ``url=``) is configured, and otherwise builds the artifact with the
existing OFold CCD builder. Publishing a versioned prebuilt artifact to public hosting is an external release
step and is intentionally not performed by this module; ``OFOLD_CCD_DOWNLOAD_URL`` is the integration point for
such an artifact.
"""

from __future__ import annotations

import gzip
import hashlib
import inspect
import io
import os
import shutil
import tempfile
import warnings
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime, timezone
from os import PathLike, fspath
from pathlib import Path
from typing import Any
from urllib import request as _urllib_request

from . import repository as _repository
from .search import config as _search_config

#: Module-level alias so callers/tests can patch either ``ofold.download.urlopen`` or ``urllib.request.urlopen``.
_ORIGINAL_URLOPEN = _urllib_request.urlopen
urlopen = _ORIGINAL_URLOPEN


def _urllib_open(url: str, *, timeout: float = 60.0) -> Any:
    implementation = urlopen if urlopen is not _ORIGINAL_URLOPEN else _urllib_request.urlopen
    return implementation(url, timeout=timeout)


#: Unified cache subdirectories created by :func:`ensure_cache_layout`.
CACHE_SUBDIRECTORIES = ("models", "ccd", "databases", "msa", "templates")

CCD_ARTIFACT_FILENAME = "components.safetensors"
CCD_PROVENANCE_FILENAME = "components.safetensors.provenance.json"
CCD_DOWNLOAD_URL_ENV = "OFOLD_CCD_DOWNLOAD_URL"

#: Default public locations of the search databases. Override these constants (or pass ``opener=``) in tests.
RNA_DATABASE_SOURCE = _search_config.RNA_DATABASE_SOURCE
RNA_DATABASES = _search_config.RNA_DATABASES
DEFAULT_SEQRES_DATABASE = _search_config.DEFAULT_SEQRES_DATABASE
_DEFAULT_RNA_DATABASE_SOURCE = RNA_DATABASE_SOURCE
_DEFAULT_RNA_DATABASES = RNA_DATABASES
RNA_DATABASE_URLS: dict[str, str] = {
    filename: f"{RNA_DATABASE_SOURCE.rstrip('/')}/{filename}.zst" for _, filename in RNA_DATABASES
}

#: Public PDB SEQRES FASTA archive. The default filename is fixed by ``search.config.DEFAULT_SEQRES_DATABASE``.
DEFAULT_SEQRES_URL = "https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz"
PDB_SEQRES_URL = DEFAULT_SEQRES_URL
SEQRES_DATABASE_URL = DEFAULT_SEQRES_URL


def cache_root() -> Path:
    r"""Return the unified OFold cache root, honoring ``OFOLD_CACHE_DIR`` when set."""
    override = os.environ.get("OFOLD_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return _repository.default_cache_root()


def cache_subdir(name: str, root: str | PathLike[str] | None = None) -> Path:
    r"""Return one of the unified cache subdirectories."""
    if name not in CACHE_SUBDIRECTORIES:
        raise ValueError(f"unknown cache subdirectory {name!r}; expected one of: {', '.join(CACHE_SUBDIRECTORIES)}")
    base = Path(root).expanduser() if root is not None else cache_root()
    return base / name


def models_cache_dir(root: str | PathLike[str] | None = None) -> Path:
    r"""Return the unified model snapshot cache directory."""
    return cache_subdir("models", root)


def ccd_cache_dir(root: str | PathLike[str] | None = None) -> Path:
    r"""Return the unified CCD artifact cache directory."""
    return cache_subdir("ccd", root)


def databases_cache_dir(root: str | PathLike[str] | None = None) -> Path:
    r"""Return the unified search database directory."""
    return cache_subdir("databases", root)


def msa_cache_dir(root: str | PathLike[str] | None = None) -> Path:
    r"""Return the unified MSA cache directory."""
    return cache_subdir("msa", root)


def templates_cache_dir(root: str | PathLike[str] | None = None) -> Path:
    r"""Return the unified template cache directory."""
    return cache_subdir("templates", root)


def ensure_cache_layout(root: str | PathLike[str] | None = None) -> Path:
    r"""Create the unified cache root and its ``models/ccd/databases/msa/templates`` subdirectories."""
    base = Path(root).expanduser() if root is not None else cache_root()
    base.mkdir(parents=True, exist_ok=True)
    for name in CACHE_SUBDIRECTORIES:
        (base / name).mkdir(parents=True, exist_ok=True)
    return base


def download_model(
    name: str | PathLike[str],
    *,
    cache_dir: str | PathLike[str] | None = None,
    downloader: Callable[..., str] | None = None,
) -> Path:
    r"""
    Download a model snapshot (or reuse an existing local path) and return its local directory.

    Args:
        name: Model alias (``medium``/``high``, case-insensitive), a Hugging Face ``namespace/name`` repository id,
            or an existing local repository path.
        cache_dir: Optional local model cache override. Defaults to ``~/.cache/ofold/models``.
        downloader: Optional replacement for ``huggingface_hub.snapshot_download``; called with ``repo_id`` and,
            when supported by its signature, ``cache_dir`` keyword arguments.
    """
    raw = fspath(name)
    local = Path(raw).expanduser()
    if local.exists():
        return local.absolute()
    repo_id = _repository.model_repo_id(raw)
    if repo_id is None:
        raise ValueError(
            f"cannot download model {raw!r}: expected 'medium', 'high', a Hugging Face namespace/name id, "
            "or an existing local repository path"
        )
    target_cache = Path(cache_dir).expanduser() if cache_dir is not None else _repository.default_model_cache_dir()
    target_cache = target_cache.absolute()
    target_cache.mkdir(parents=True, exist_ok=True)
    return _repository.resolve_model_reference(raw, cache_dir=target_cache, downloader=downloader, download=True)


def find_cached_model(
    reference: str | PathLike[str],
    *,
    cache_dir: str | PathLike[str] | None = None,
) -> Path | None:
    r"""Locate an existing local or cached model repository without touching the network."""
    return _repository.find_cached_model(reference, cache_dir=cache_dir)


def download_ccd(
    cache_dir: str | PathLike[str] | None = None,
    *,
    url: str | None = None,
    downloader: Callable[..., Any] | None = None,
    opener: Callable[..., Any] | None = None,
    builder: Callable[..., Any] | None = None,
    content_version: str | None = None,
    source: str | PathLike[str] | None = None,
    force: bool = False,
) -> Path:
    r"""
    Ensure a valid CCD artifact is available locally and return the ``components.safetensors`` path.

    Resolution order:

    1. An existing valid artifact from ``OFOLD_CCD_ARTIFACT``, ``./ccd/components.safetensors`` or the cache.
    2. A prebuilt artifact downloaded from ``url`` or ``OFOLD_CCD_DOWNLOAD_URL`` and validated with
       ``load_library``. Public hosting of a versioned prebuilt artifact is external to OFold and is not performed
       by this function.
    3. A fresh build from ``source``/``OFOLD_CCD_SOURCE`` (the wwPDB CCD by default) using the existing CCD builder,
       published atomically to ``cache_dir/components.safetensors`` (default ``~/.cache/ofold/ccd``).

    Args:
        cache_dir: Optional CCD cache directory override.
        url: Optional prebuilt ``components.safetensors`` URL; defaults to ``OFOLD_CCD_DOWNLOAD_URL``.
        downloader: Optional callable ``(url, destination)`` or ``(url) -> bytes/file-like/path`` for tests.
        opener: Optional URL opener returning bytes or a readable response (alternative to ``downloader``).
        builder: Optional callable ``(source, output, content_version=...)`` replacing the CCD builder.
        content_version: Optional CCD content version for a local build.
        source: Optional local CIF/CIF.GZ path or HTTP(S) URL replacing ``OFOLD_CCD_SOURCE``.
        force: Skip reuse of existing artifacts and download/build again.

    Returns:
        Path to the validated ``components.safetensors`` artifact.
    """
    target_dir = Path(cache_dir).expanduser() if cache_dir is not None else ccd_cache_dir()
    target_dir = target_dir.absolute()
    destination = target_dir / CCD_ARTIFACT_FILENAME

    if not force:
        candidates: list[Path] = []
        env_artifact = os.environ.get("OFOLD_CCD_ARTIFACT", "").strip()
        if env_artifact:
            candidates.append(Path(env_artifact).expanduser())
        candidates.append(Path.cwd() / "ccd" / CCD_ARTIFACT_FILENAME)
        candidates.append(destination)
        seen: set[str] = set()
        for candidate in candidates:
            key = os.fspath(candidate.absolute())
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_file() and _ccd_artifact_valid(candidate):
                return candidate.absolute()

    download_url = (url if url is not None else os.environ.get(CCD_DOWNLOAD_URL_ENV, "")).strip()
    target_dir.mkdir(parents=True, exist_ok=True)
    if download_url:
        if downloader is None and opener is not None:

            def downloader(target_url: str, destination: Path) -> None:
                _download_url_with_opener(target_url, destination, opener)

        return _download_ccd_artifact(target_dir, download_url, downloader=downloader)

    return _build_ccd_artifact(
        target_dir,
        builder=builder,
        content_version=content_version,
        source=source,
    )


def _ccd_artifact_valid(artifact: Path) -> bool:
    try:
        from .chemistry.definitions import load_library

        load_library(artifact)
    except Exception:
        return False
    return True


def _download_ccd_artifact(target_dir: Path, url: str, *, downloader: Callable[..., Any] | None) -> Path:
    destination = target_dir / CCD_ARTIFACT_FILENAME
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".components-",
        suffix=".safetensors",
        dir=target_dir,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        if downloader is None:
            _download_url_to_file(url, temporary)
        else:
            _invoke_ccd_downloader(downloader, url, temporary)
        from .chemistry.definitions import load_library

        try:
            library = load_library(temporary)
        except Exception as error:
            raise ValueError(f"downloaded CCD artifact from {url} is invalid: {error}") from error
        version = library.provenance.content_version if library.provenance is not None else None
        _publish_file(temporary, destination)
        _write_ccd_provenance(target_dir, destination, source=url, content_version=version)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def _download_url_to_file(url: str, destination: Path, *, timeout: float = 60.0) -> None:
    _download_url_with_opener(url, destination, _urllib_open, timeout=timeout)


def _download_url_with_opener(
    url: str,
    destination: Path,
    opener: Callable[..., Any],
    *,
    timeout: float = 60.0,
) -> None:
    with ExitStack() as stack:
        response = _open_response(opener, url, timeout, stack)
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)


def _invoke_ccd_downloader(downloader: Callable[..., Any], url: str, destination: Path) -> None:
    try:
        signature = inspect.signature(downloader)
    except (TypeError, ValueError):
        accepts_destination = True
    else:
        parameters = list(signature.parameters.values())
        positional = [
            parameter
            for parameter in parameters
            if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        accepts_destination = len(positional) >= 2 or any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters
        )
    if accepts_destination:
        result = downloader(url, destination)
    else:
        result = downloader(url)
    if result is None:
        return
    if isinstance(result, (bytes, bytearray, memoryview)):
        destination.write_bytes(bytes(result))
        return
    if isinstance(result, (str, os.PathLike)):
        source = Path(result)
        if source != destination:
            shutil.copyfile(source, destination)
        return
    if hasattr(result, "__enter__"):
        with result as response:
            if isinstance(response, (bytes, bytearray, memoryview)):
                destination.write_bytes(bytes(response))
            elif isinstance(response, (str, os.PathLike)):
                source = Path(response)
                if source != destination:
                    shutil.copyfile(source, destination)
            elif hasattr(response, "read"):
                with destination.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
            elif response is not None:
                raise TypeError(f"unsupported CCD downloader context result: {type(response).__name__}")
        return
    if hasattr(result, "read"):
        with destination.open("wb") as handle:
            shutil.copyfileobj(result, handle, length=1024 * 1024)
        return
    if destination.is_file() and destination.stat().st_size > 0:
        return
    raise TypeError(f"unsupported CCD downloader result: {type(result).__name__}")


def build_artifact(source: str | PathLike[str], output: str | PathLike[str], *, content_version: str) -> Path:
    r"""Build a CCD artifact using the OFold CCD builder (patchable seam for tests and callers)."""
    from .reference.ccd.build import build_artifact as reference_build_artifact

    return reference_build_artifact(source, output, content_version=content_version)


def _default_build_ccd(source: str | PathLike[str], output: Path, content_version: str) -> Path:
    return build_artifact(source, output, content_version=content_version)


def _invoke_ccd_builder(
    builder: Callable[..., Any],
    source: str | PathLike[str],
    output: Path,
    content_version: str,
) -> Any:
    try:
        signature = inspect.signature(builder)
    except (TypeError, ValueError):
        return builder(source, output, content_version=content_version)
    parameters = signature.parameters
    if "content_version" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    ):
        return builder(source, output, content_version=content_version)
    positional = [
        parameter
        for parameter in parameters.values()
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 3 or any(
        parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters.values()
    ):
        return builder(source, output, content_version)
    return builder(source, output)


def _coerce_built_artifact(built: Any, output_dir: Path) -> Path | None:
    if built is None:
        candidate = output_dir / CCD_ARTIFACT_FILENAME
        return candidate if candidate.is_file() else None
    path = Path(built)
    if path.is_dir():
        candidate = path / CCD_ARTIFACT_FILENAME
        return candidate if candidate.is_file() else None
    if path.is_file():
        return path
    candidate = output_dir / CCD_ARTIFACT_FILENAME
    return candidate if candidate.is_file() else None


def _default_ccd_url() -> str:
    from .reference.ccd.build import CCD_URL

    return CCD_URL


def _build_ccd_artifact(
    target_dir: Path,
    *,
    builder: Callable[..., Any] | None,
    content_version: str | None,
    source: str | PathLike[str] | None,
) -> Path:
    destination = target_dir / CCD_ARTIFACT_FILENAME
    staging_root = Path(tempfile.mkdtemp(prefix=".ofold-ccd-download-", dir=target_dir.parent))
    try:
        output_dir = staging_root / "ccd"
        source_ref: str | PathLike[str] = (
            source if source is not None else (os.environ.get("OFOLD_CCD_SOURCE") or _default_ccd_url())
        )
        version = (
            content_version
            or os.environ.get("OFOLD_CCD_CONTENT_VERSION")
            or datetime.now(timezone.utc).strftime("wwpdb-%Y%m%d")
        )
        if builder is None:
            built = _default_build_ccd(source_ref, output_dir, version)
        else:
            built = _invoke_ccd_builder(builder, source_ref, output_dir, version)
        artifact = _coerce_built_artifact(built, output_dir)
        if artifact is None:
            raise RuntimeError("CCD builder did not produce a components.safetensors artifact")
        from .chemistry.definitions import load_library

        try:
            library = load_library(artifact)
        except Exception as error:
            raise ValueError(f"built CCD artifact is invalid: {error}") from error
        _publish_file(artifact, destination)
        built_dir = artifact.parent
        sidecar = built_dir / f"{artifact.name}.provenance.json"
        if sidecar.is_file():
            _publish_file(sidecar, target_dir / CCD_PROVENANCE_FILENAME)
        readme = built_dir / "README.md"
        if readme.is_file():
            _publish_file(readme, target_dir / "README.md")
        if not (target_dir / CCD_PROVENANCE_FILENAME).is_file():
            version_value = library.provenance.content_version if library.provenance is not None else version
            _write_ccd_provenance(target_dir, destination, source=source_ref, content_version=version_value)
        return destination
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def _publish_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _write_ccd_provenance(
    directory: Path,
    artifact: Path,
    *,
    source: str | PathLike[str],
    content_version: str | None,
) -> Path:
    with artifact.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if content_version is None:
        from .chemistry.definitions import load_library

        library = load_library(artifact)
        content_version = library.provenance.content_version if library.provenance is not None else ""
    import json

    record = {
        "artifact": artifact.name,
        "sha256": digest,
        "source": os.fspath(source),
        "content_version": content_version,
    }
    destination = directory / CCD_PROVENANCE_FILENAME
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=directory,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _rna_database_url(filename: str) -> str:
    source = RNA_DATABASE_SOURCE
    configured_source = getattr(_search_config, "RNA_DATABASE_SOURCE", source)
    if source == _DEFAULT_RNA_DATABASE_SOURCE and configured_source != _DEFAULT_RNA_DATABASE_SOURCE:
        source = configured_source
    default = f"{_DEFAULT_RNA_DATABASE_SOURCE.rstrip('/')}/{filename}.zst"
    mapped = RNA_DATABASE_URLS.get(filename)
    if mapped and mapped != default:
        return mapped
    return f"{source.rstrip('/')}/{filename}.zst"


def _seqres_database_url() -> str:
    if PDB_SEQRES_URL != DEFAULT_SEQRES_URL:
        return PDB_SEQRES_URL
    if SEQRES_DATABASE_URL != DEFAULT_SEQRES_URL:
        return SEQRES_DATABASE_URL
    return PDB_SEQRES_URL


def _call_opener(opener: Callable[..., Any], url: str, timeout: float) -> Any:
    try:
        signature = inspect.signature(opener)
    except (TypeError, ValueError):
        return opener(url, timeout=timeout)
    parameters = signature.parameters
    if "timeout" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    ):
        return opener(url, timeout=timeout)
    positional = [
        parameter
        for parameter in parameters.values()
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return opener(url, timeout)
    if any(parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters.values()):
        return opener(url, timeout)
    return opener(url)


def _open_response(
    opener: Callable[..., Any],
    url: str,
    timeout: float,
    stack: ExitStack,
) -> Any:
    result = _call_opener(opener, url, timeout)
    if isinstance(result, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(result))
    if hasattr(result, "__enter__"):
        entered = stack.enter_context(result)
        if isinstance(entered, (bytes, bytearray, memoryview)):
            return io.BytesIO(bytes(entered))
        return entered
    if hasattr(result, "read"):
        if hasattr(result, "close"):
            stack.callback(result.close)
        return result
    raise TypeError(f"unsupported database opener result: {type(result).__name__}")


def _download_compressed(
    opener: Callable[..., Any],
    url: str,
    target: Path,
    *,
    compression: str,
    timeout: float,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".part",
        dir=target.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with ExitStack() as stack:
            response = _open_response(opener, url, timeout, stack)
            with temporary.open("wb") as output:
                if compression == "zst":
                    import zstandard

                    with zstandard.ZstdDecompressor().stream_reader(response) as reader:
                        shutil.copyfileobj(reader, output, length=1024 * 1024)
                elif compression == "gz":
                    with gzip.GzipFile(fileobj=response, mode="rb") as reader:
                        shutil.copyfileobj(reader, output, length=1024 * 1024)
                else:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def download_databases(
    database_dir: str | PathLike[str] | None = None,
    *,
    opener: Callable[..., Any] | None = None,
    downloader: Callable[..., Any] | None = None,
    include_rna: bool = True,
    include_seqres: bool = True,
    strict: bool = False,
    timeout: float = 60.0,
) -> dict[str, Path]:
    r"""
    Best-effort download of the default RNA and PDB SEQRES search databases.

    Existing target files are kept and never overwritten. Compressed streams are decompressed into temporary files
    and atomically renamed. Network failures are reported as warnings and do not stop other databases unless
    ``strict=True``.

    Args:
        database_dir: Target directory; defaults to ``~/.cache/ofold/databases``.
        opener: Optional replacement for ``urllib.request.urlopen``, called with ``url`` (and optionally
            ``timeout``) and returning bytes or a readable response/file-like object.
        downloader: Alias for ``opener``.
        include_rna: Download the three default RNA databases when true.
        include_seqres: Download the PDB SEQRES FASTA when true.
        strict: Raise the first download failure instead of continuing best-effort.
        timeout: Network timeout passed to the default opener.

    Returns:
        Mapping of database label (``nt_rna``, ``rfam``, ``rnacentral``, ``seqres``) to local path for every
        available database.
    """
    target_dir = Path(database_dir).expanduser() if database_dir is not None else databases_cache_dir()
    target_dir = target_dir.absolute()
    target_dir.mkdir(parents=True, exist_ok=True)
    open_func = opener if opener is not None else downloader if downloader is not None else _urllib_open

    tasks: list[tuple[str, str, str, str]] = []
    if include_rna:
        for label, filename in RNA_DATABASES:
            tasks.append((label, filename, _rna_database_url(filename), "zst"))
    if include_seqres:
        tasks.append(("seqres", DEFAULT_SEQRES_DATABASE, _seqres_database_url(), "gz"))

    results: dict[str, Path] = {}
    for label, filename, url, compression in tasks:
        target = target_dir / filename
        if target.is_file():
            results[label] = target
            continue
        try:
            _download_compressed(open_func, url, target, compression=compression, timeout=timeout)
            results[label] = target
        except Exception as error:
            if strict:
                raise
            warnings.warn(
                f"failed to download {label} database from {url}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
    return results


def download_all(
    model: str | PathLike[str] | None = "medium",
    *,
    ccd: bool = True,
    databases: bool = True,
    cache_dir: str | PathLike[str] | None = None,
    model_cache_dir: str | PathLike[str] | None = None,
    ccd_dir: str | PathLike[str] | None = None,
    database_dir: str | PathLike[str] | None = None,
    model_downloader: Callable[..., str] | None = None,
    downloader: Callable[..., str] | None = None,
    ccd_url: str | None = None,
    ccd_downloader: Callable[..., Any] | None = None,
    ccd_opener: Callable[..., Any] | None = None,
    ccd_builder: Callable[..., Any] | None = None,
    ccd_content_version: str | None = None,
    ccd_source: str | PathLike[str] | None = None,
    opener: Callable[..., Any] | None = None,
    database_opener: Callable[..., Any] | None = None,
    database_downloader: Callable[..., Any] | None = None,
    strict: bool = False,
    timeout: float = 60.0,
) -> dict[str, object]:
    r"""
    Download the default onboarding assets in order: model, CCD, then search databases.

    The unified cache layout ``models/ccd/databases/msa/templates`` is created under ``cache_dir`` (default
    ``~/.cache/ofold``). The default model is ``medium``.

    Returns:
        A summary dictionary with ``cache_root``, ``model``, ``ccd`` and ``databases`` entries (paths or ``None``).
    """
    root = Path(cache_dir).expanduser() if cache_dir is not None else cache_root()
    root = root.absolute()
    ensure_cache_layout(root)
    summary: dict[str, object] = {
        "cache_root": root,
        "model": None,
        "ccd": None,
        "databases": {},
    }
    if model is not None and model is not False:
        model_target = Path(model_cache_dir).expanduser() if model_cache_dir is not None else root / "models"
        summary["model"] = download_model(
            model,
            cache_dir=model_target,
            downloader=model_downloader if model_downloader is not None else downloader,
        )
    if ccd:
        ccd_target = Path(ccd_dir).expanduser() if ccd_dir is not None else root / "ccd"
        summary["ccd"] = download_ccd(
            ccd_target,
            url=ccd_url,
            downloader=ccd_downloader,
            opener=ccd_opener,
            builder=ccd_builder,
            content_version=ccd_content_version,
            source=ccd_source,
        )
    if databases:
        database_target = Path(database_dir).expanduser() if database_dir is not None else root / "databases"
        database_open = (
            opener if opener is not None else database_opener if database_opener is not None else database_downloader
        )
        summary["databases"] = download_databases(
            database_target,
            opener=database_open,
            strict=strict,
            timeout=timeout,
        )
    return summary


__all__ = (
    "CACHE_SUBDIRECTORIES",
    "CCD_ARTIFACT_FILENAME",
    "CCD_DOWNLOAD_URL_ENV",
    "CCD_PROVENANCE_FILENAME",
    "DEFAULT_SEQRES_DATABASE",
    "DEFAULT_SEQRES_URL",
    "PDB_SEQRES_URL",
    "RNA_DATABASES",
    "RNA_DATABASE_SOURCE",
    "RNA_DATABASE_URLS",
    "SEQRES_DATABASE_URL",
    "build_artifact",
    "cache_root",
    "cache_subdir",
    "ccd_cache_dir",
    "databases_cache_dir",
    "download_all",
    "download_ccd",
    "download_databases",
    "download_model",
    "ensure_cache_layout",
    "find_cached_model",
    "models_cache_dir",
    "msa_cache_dir",
    "templates_cache_dir",
)
