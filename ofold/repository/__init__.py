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

r"""Resolve, load, and save OFold model repositories."""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Callable, Sequence
from importlib import import_module
from os import PathLike, fspath
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .artifacts import repository_staging, save_model
    from .model import (
        load_model,
        load_model_state_dict,
        load_processor,
        model_values,
    )


def load_json_object(path: Path) -> dict[str, object]:
    r"""
    Load a JSON object.

    Args:
        path: JSON file to read.

    Returns:
        The decoded object.

    Raises:
        TypeError: If the document root is not an object.
    """
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError(f"{path.name} must contain a JSON object")
    return values


#: Model aliases accepted by the CLI, downloader and doctor.
MODEL_ALIASES: dict[str, str] = {
    "medium": "oteam/ofold-medium",
    "high": "oteam/ofold-high",
    "high-constraint": "oteam/ofold-high-constraint",
}

CACHE_DIRECTORY_NAME = "ofold"


def default_cache_root() -> Path:
    r"""Return the unified OFold cache root (``~/.cache/ofold``), honoring ``OFOLD_CACHE_DIR``."""
    override = os.environ.get("OFOLD_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / CACHE_DIRECTORY_NAME


def default_model_cache_dir() -> Path:
    r"""Return the unified OFold model cache directory (``~/.cache/ofold/models``)."""
    return default_cache_root() / "models"


def model_repo_id(reference: str | PathLike[str]) -> str | None:
    r"""
    Return the Hugging Face Hub repository id for a model reference, when one exists.

    Aliases ``medium``, ``high`` and ``high-constraint`` are matched case-insensitively and map to the released
    repositories. An explicit ``namespace/name`` repository id is returned unchanged. Local paths and other
    single-component names return ``None``.
    """
    raw = fspath(reference)
    alias = raw.strip().lower()
    if alias in MODEL_ALIASES:
        return MODEL_ALIASES[alias]
    if _is_huggingface_repository_id(raw):
        return raw
    return None


def resolve_model_reference(
    reference: str | PathLike[str],
    *,
    cache_dir: str | PathLike[str] | None = None,
    downloader: Callable[..., str] | None = None,
    download: bool = True,
    revision: str | None = None,
) -> Path:
    r"""
    Resolve a model name, Hugging Face repository id or local path to a local directory.

    Existing local paths always win, including a relative directory named ``medium`` or ``high``. Otherwise aliases
    and repository ids resolve to a snapshot under ``cache_dir`` (by default ``~/.cache/ofold/models``). With
    ``download=False`` only an existing local path or cached snapshot is returned; no network access occurs.
    """
    raw = fspath(reference)
    path = Path(raw).expanduser()
    if path.exists():
        return path.absolute()
    repo_id = model_repo_id(raw)
    if repo_id is None:
        return path.absolute()
    target_cache = Path(cache_dir).expanduser() if cache_dir is not None else default_model_cache_dir()
    if not download:
        cached = cached_model_path(raw, cache_dir=target_cache)
        if cached is not None:
            return cached.absolute()
        return path.absolute()
    target_cache.mkdir(parents=True, exist_ok=True)
    return _download_snapshot(repo_id, cache_dir=target_cache, downloader=downloader, revision=revision)


def resolve_repository(reference: str | PathLike[str]) -> Path:
    r"""
    Resolve a local model repository path or download a Hugging Face Hub repository snapshot.

    Existing local paths, anchored paths (``/``, ``.``, ``..``, ``~``), and single-component relative paths are
    treated as local repository locations. The aliases ``medium``, ``high`` and ``high-constraint`` (case-insensitive)
    resolve to the released ``oteam/ofold-medium``, ``oteam/ofold-high`` and ``oteam/ofold-high-constraint``
    repositories and are downloaded into the unified ``~/.cache/ofold/models`` cache. A ``namespace/name`` reference
    that does not exist locally is resolved through ``huggingface_hub.snapshot_download`` as before.

    Args:
        reference: Local repository path, model alias (``medium``/``high``/``high-constraint``) or Hugging Face Hub
            model repository id such as ``oteam/ofold-medium``.

    Returns:
        An absolute local repository directory.
    """
    raw = fspath(reference)
    path = Path(raw).expanduser()
    if path.exists():
        return path.absolute()
    alias = raw.strip().lower()
    if alias in MODEL_ALIASES or _is_huggingface_repository_id(raw):
        return resolve_model_reference(raw, cache_dir=default_model_cache_dir())
    return path.absolute()


def cached_model_path(
    reference: str | PathLike[str],
    *,
    cache_dir: str | PathLike[str] | None = None,
    cache_dirs: Sequence[str | PathLike[str]] | None = None,
) -> Path | None:
    r"""
    Find an existing local or cached model repository without accessing the network.

    Checks an existing local path first, then supported cache layouts: Hugging Face
    ``models--namespace--name/snapshots/<revision>``, ``cache_dir/namespace/name`` and ``cache_dir/name``.
    """
    raw = fspath(reference)
    path = Path(raw).expanduser()
    if path.exists():
        return path.absolute()
    repo_id = model_repo_id(raw)
    if repo_id is None:
        return None
    roots: list[Path] = []
    if cache_dirs is not None:
        roots.extend(Path(root).expanduser() for root in cache_dirs)
    if cache_dir is not None:
        roots.append(Path(cache_dir).expanduser())
    if not roots:
        roots.append(default_model_cache_dir())
    # De-duplicate while preserving resolution order.
    unique_roots = list(dict.fromkeys(root.absolute() for root in roots))
    candidates: list[Path] = []
    namespace, name = repo_id.split("/", 1)
    for root in unique_roots:
        repository_folder = root / f"models--{namespace}--{name}"
        snapshots = repository_folder / "snapshots"
        revision = None
        ref_file = repository_folder / "refs" / "main"
        if ref_file.is_file():
            try:
                revision = ref_file.read_text(encoding="utf-8").strip()
            except OSError:
                revision = None
        if revision:
            candidates.append(snapshots / revision)
        if snapshots.is_dir():
            try:
                entries = sorted(snapshots.iterdir(), key=lambda entry: entry.name)
            except OSError:
                entries = []
            candidates.extend(entry for entry in entries if entry.is_dir())
        candidates.extend(
            (
                root / namespace / name,
                root / repo_id,
                root / name,
                root / f"{namespace}--{name}",
            )
        )
        alias = raw.strip().lower()
        if alias in MODEL_ALIASES:
            candidates.append(root / alias)
    existing = [candidate for candidate in candidates if candidate.is_dir()]
    for candidate in existing:
        if (candidate / "model.json").is_file():
            return candidate.absolute()
    return existing[0].absolute() if existing else None


def _download_snapshot(
    repo_id: str,
    *,
    cache_dir: str | PathLike[str] | None,
    downloader: Callable[..., str] | None = None,
    revision: str | None = None,
) -> Path:
    r"""Download a Hugging Face repository snapshot into ``cache_dir`` (or the Hub default when ``None``)."""
    resolved_downloader: Callable[..., Any]
    if downloader is None:
        try:
            from huggingface_hub import snapshot_download
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "resolving a Hugging Face model repository requires `huggingface-hub`; "
                "install it with `pip install huggingface-hub`"
            ) from error
        resolved_downloader = snapshot_download
    else:
        resolved_downloader = downloader
    kwargs: dict[str, Any] = {"repo_id": repo_id}
    if revision is not None:
        kwargs["revision"] = revision
    if cache_dir is not None:
        try:
            parameters = inspect.signature(resolved_downloader).parameters
        except (TypeError, ValueError):
            accepts_cache_dir = True
        else:
            accepts_cache_dir = "cache_dir" in parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
            )
        if accepts_cache_dir:
            kwargs["cache_dir"] = fspath(cache_dir)
    snapshot = resolved_downloader(**kwargs)
    return Path(snapshot).expanduser().absolute()


def _is_huggingface_repository_id(reference: str) -> bool:
    r"""Whether a reference has the ``namespace/name`` shape of a Hugging Face Hub repository id."""
    if not reference or reference.startswith((".", "/", "~", "\\")):
        return False
    if PureWindowsPath(reference).drive:
        return False
    parts = reference.split("/")
    return len(parts) == 2 and all(part and part not in {".", ".."} and "\\" not in part for part in parts)


REPOSITORY_META = "meta.yaml"

_LAZY_EXPORTS = {
    "repository_staging": (".artifacts", "repository_staging"),
    "save_model": (".artifacts", "save_model"),
    "load_model": (".model", "load_model"),
    "load_model_state_dict": (".model", "load_model_state_dict"),
    "load_processor": (".model", "load_processor"),
    "model_values": (".model", "model_values"),
}

__all__ = (
    "MODEL_ALIASES",
    "REPOSITORY_META",
    "cached_model_path",
    "default_cache_root",
    "default_model_cache_dir",
    "find_cached_model",
    "load_json_object",
    "load_model",
    "load_model_state_dict",
    "load_processor",
    "model_repo_id",
    "model_values",
    "repository_staging",
    "resolve_model_reference",
    "resolve_repository",
    "save_model",
)


def find_cached_model(
    reference: str | PathLike[str],
    *,
    cache_dir: str | PathLike[str] | None = None,
    cache_dirs: Sequence[str | PathLike[str]] | None = None,
) -> Path | None:
    r"""Alias of :func:`cached_model_path`."""
    return cached_model_path(reference, cache_dir=cache_dir, cache_dirs=cache_dirs)


def __getattr__(name: str):
    try:
        module_name, attribute = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS.keys())
