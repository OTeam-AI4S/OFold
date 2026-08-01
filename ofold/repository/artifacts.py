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
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Write standard OFold model repositories."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from errno import EEXIST, ENOTEMPTY, EXDEV
from os import PathLike
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import Any

import yaml
from filelock import FileLock

from .._version import __version__
from ..io.writing import publish
from ..model.base import MODEL_ARCHITECTURE, Model, Processor
from . import REPOSITORY_META

REPOSITORY_TEMP_PREFIX = ".ofold-repository-"
_REPOSITORY_LOCK_NAME = f"{REPOSITORY_TEMP_PREFIX}lock"
_MODEL_METADATA = {"model.json", "processor.json"}
_WEIGHT_INDEX = "model.safetensors.index.json"
_WEIGHT_NAME = re.compile(r"model(?:-\d{5}-of-\d{5})?\.safetensors")


def save_model(
    directory: str | PathLike[str],
    *,
    model: Model,
    processor: Processor,
    max_shard_size: int | str = "5GB",
) -> None:
    r"""
    Save an OFold model and processor as a local OFold repository.

    Existing repository files are replaced after the new files have been written and validated.
    Concurrent OFold saves to the same directory publish one at a time on a local filesystem.

    Args:
        directory: Local model repository to create or update.
        model: OFold model whose config and owned repository parameters are saved.
        processor: OFold processor matching ``model``.
        max_shard_size: Target model-weight shard size in bytes or as a size string.
            An individual tensor larger than the target is stored in its own shard.

    Raises:
        ValueError: If Model or Processor configuration contains reserved repository metadata.
        RuntimeError: If safetensors serialization does not preserve the complete
            repository state dictionary.
    """
    from ..model.model import OFoldModel
    from ..model.processor import OFoldProcessor

    if type(model) is not OFoldModel or type(processor) is not OFoldProcessor:
        raise TypeError(
            f"save_model requires (OFoldModel, OFoldProcessor), "
            f"got ({type(model).__name__}, {type(processor).__name__})"
        )
    processor.validate_model_input_layout(model)
    model_values = dict(model.repository_config())
    if "architecture" in model_values:
        raise ValueError("Model config must not contain repository architecture metadata")
    model_values["architecture"] = MODEL_ARCHITECTURE

    processor_values = {} if processor.config is None else dict(processor.config)
    if "architecture" in processor_values:
        raise ValueError("Processor config must not contain repository architecture metadata")
    if "dtype" in processor_values:
        raise ValueError("Processor config must not contain repository dtype metadata")
    processor_values["dtype"] = str(processor.dtype).removeprefix("torch.")

    model_metadata = json.dumps(model_values, indent=2, sort_keys=True, allow_nan=False) + "\n"
    processor_metadata = json.dumps(processor_values, indent=2, sort_keys=True, allow_nan=False) + "\n"

    destination = Path(directory).expanduser()
    with repository_staging(destination) as staging:
        (staging / "model.json").write_text(model_metadata, encoding="utf-8")
        (staging / "processor.json").write_text(processor_metadata, encoding="utf-8")
        _write_repository_meta(staging)
        _save_weights(staging, model, max_shard_size)


def _write_repository_meta(directory: Path) -> None:
    r"""Write repository ``meta.yaml`` metadata."""
    values = {"library": "ofold", "version": __version__, "architecture": MODEL_ARCHITECTURE}
    publish(directory / REPOSITORY_META, yaml.safe_dump(values, sort_keys=False).encode("utf-8"))


@contextmanager
def repository_staging(destination: Path) -> Iterator[Path]:
    r"""Publish a completed repository and restore replaced files if publication fails."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = destination if destination.is_dir() else destination.parent
    temporary = TemporaryDirectory(prefix=REPOSITORY_TEMP_PREFIX, dir=parent, delete=False)
    workspace = Path(temporary.name)
    previous = workspace / "previous"
    preserve_workspace = False
    try:
        staging = workspace / "staged"
        staging.mkdir()
        yield staging

        # Nested saves finish in the private snapshot. Publish its files without their local locks.
        for lock_path in staging.rglob(_REPOSITORY_LOCK_NAME):
            lock_path.unlink()

        if not destination.exists() and not destination.is_symlink():
            try:
                staging.rename(destination)
            except OSError as error:
                if error.errno not in {EEXIST, ENOTEMPTY} or not destination.is_dir():
                    raise
            else:
                return

        with FileLock(destination / _REPOSITORY_LOCK_NAME, fallback_to_soft=False, preserve_lock_file=True):
            rollback = ExitStack()
            try:
                _publish_directory(staging, destination, previous, rollback)
            except BaseException:
                try:
                    rollback.close()
                except BaseException as error:
                    preserve_workspace = True
                    error.add_note(f"Repository recovery files retained at {workspace}")
                    raise
                raise
            else:
                rollback.pop_all()
    finally:
        if not preserve_workspace:
            temporary.cleanup()


def _publish_directory(staging: Path, destination: Path, previous: Path, rollback: ExitStack) -> None:
    if not destination.is_dir():
        destination.mkdir()
        rollback.callback(destination.rmdir)

    entries = {entry.name: entry for entry in staging.iterdir()}
    for name, entry in entries.items():
        if entry.is_dir() and not entry.is_symlink():
            child = destination / name
            if child.is_symlink():
                raise NotADirectoryError(f"repository component directory is a symbolic link: {child}")
            _publish_directory(entry, child, previous / name, rollback)
        else:
            _publish_file(entry, destination / name, previous / name, rollback)

    has_model = _MODEL_METADATA <= entries.keys() and ("model.safetensors" in entries or _WEIGHT_INDEX in entries)
    if has_model:
        for path in destination.iterdir():
            if path.name in entries or not (path.is_file() or path.is_symlink()):
                continue
            if path.name == _WEIGHT_INDEX or _WEIGHT_NAME.fullmatch(path.name):
                _publish_file(None, path, previous / path.name, rollback)


def _publish_file(source: Path | None, target: Path, previous: Path, rollback: ExitStack) -> None:
    if target.is_dir() and not target.is_symlink():
        raise IsADirectoryError(target)
    if target.exists() or target.is_symlink():
        previous.parent.mkdir(parents=True, exist_ok=True)
        _move_file(target, previous)
        rollback.callback(_move_file, previous, target)
    elif source is not None:
        rollback.callback(target.unlink, missing_ok=True)
    if source is not None:
        _move_file(source, target)


def _move_file(source: Path, target: Path) -> None:
    try:
        source.replace(target)
    except OSError as error:
        if error.errno != EXDEV:
            raise
        with TemporaryDirectory(prefix=REPOSITORY_TEMP_PREFIX, dir=target.parent) as temporary:
            staged = Path(temporary) / target.name
            copy2(source, staged, follow_symlinks=False)
            staged.replace(target)
        source.unlink()


def _parse_size(value: int | str) -> int:
    r"""Convert a byte count or size string to an integer number of bytes."""
    if isinstance(value, int) and not isinstance(value, bool):
        if value <= 0:
            raise ValueError("max_shard_size must be positive")
        return value
    if not isinstance(value, str):
        raise TypeError("max_shard_size must be an integer or a size string")
    text = value.strip().upper().replace(" ", "")
    if not text:
        raise ValueError("max_shard_size must be non-empty")
    units = {
        "B": 1,
        "KB": 1000,
        "MB": 1000**2,
        "GB": 1000**3,
        "TB": 1000**4,
        "KIB": 1024,
        "MIB": 1024**2,
        "GIB": 1024**3,
        "TIB": 1024**4,
    }
    for suffix in sorted(units, key=len, reverse=True):
        if text.endswith(suffix):
            number = text[: -len(suffix)]
            try:
                return int(float(number) * units[suffix])
            except ValueError as error:
                raise ValueError(f"invalid max_shard_size: {value!r}") from error
    try:
        return int(text)
    except ValueError as error:
        raise ValueError(f"invalid max_shard_size: {value!r}") from error


def _unique_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    r"""Drop duplicate storage aliases, matching safetensors' one-key-per-storage serialization."""
    unique: dict[str, Any] = {}
    seen: set[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = set()
    for key, tensor in state_dict.items():
        storage = tensor.untyped_storage()
        identity = (
            storage.data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
        )
        if identity in seen:
            continue
        seen.add(identity)
        unique[key] = tensor
    return unique


def _save_weights(directory: Path, model: Model, max_shard_size: int | str) -> None:
    from safetensors.torch import save_file

    state_dict = model.repository_state_dict()
    expected_keys = set(state_dict)
    limit = _parse_size(max_shard_size)
    unique = _unique_state_dict(state_dict)
    sizes = {key: tensor.numel() * tensor.element_size() for key, tensor in unique.items()}
    total = sum(sizes.values())

    single_path = directory / "model.safetensors"
    index_path = directory / "model.safetensors.index.json"
    if not expected_keys:
        save_file({}, single_path, metadata={"format": "pt"})
    elif total <= limit:
        save_file(unique, single_path, metadata={"format": "pt"})
    else:
        shards: list[dict[str, object]] = []
        current: dict[str, object] = {}
        current_size = 0
        for key, tensor in unique.items():
            size = sizes[key]
            if current and current_size + size > limit:
                shards.append(current)
                current, current_size = {}, 0
            current[key] = tensor
            current_size += size
        if current:
            shards.append(current)
        if len(shards) == 1:
            save_file(shards[0], single_path, metadata={"format": "pt"})
        else:
            weight_map: dict[str, str] = {}
            count = len(shards)
            for number, shard in enumerate(shards, 1):
                filename = f"model-{number:05d}-of-{count:05d}.safetensors"
                save_file(shard, directory / filename, metadata={"format": "pt"})
                for key in shard:
                    weight_map[key] = filename
            index = {
                "metadata": {"total_size": total},
                "weight_map": weight_map,
            }
            index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    single = single_path.exists()
    sharded = index_path.exists()
    if single == sharded:
        raise RuntimeError(
            "saving model weights must produce exactly one of model.safetensors or model.safetensors.index.json"
        )

    if single:
        from safetensors import safe_open

        with safe_open(single_path, framework="pt", device="cpu") as weights:
            stored_keys = set(weights.keys())
    else:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        stored_keys = set(index["weight_map"])
    if stored_keys != expected_keys:
        raise RuntimeError("safetensors elided repository state-dict keys; the repository cannot be round-tripped")
