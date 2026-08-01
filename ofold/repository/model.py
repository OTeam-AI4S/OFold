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

r"""Load OFold Model–Processor repositories."""

from __future__ import annotations

from os import PathLike
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import cast

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from ..model.base import MODEL_ARCHITECTURE, Model, Processor, validate_floating_dtype
from . import load_json_object, resolve_repository


def model_values(path: Path) -> dict[str, object]:
    r"""
    Read model metadata and validate its architecture.

    Args:
        path: Local model repository.

    Returns:
        The architecture config values.
    """
    values = load_json_object(path / "model.json")
    architecture = values.pop("architecture", None)
    if not isinstance(architecture, str):
        raise TypeError("model.json architecture must be a string")
    if architecture.lower() != MODEL_ARCHITECTURE:
        raise ValueError(f"unsupported model architecture {architecture!r}; expected {MODEL_ARCHITECTURE!r}")
    return values


def load_model(
    repository: str | PathLike[str],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Model:
    r"""
    Load the model declared by a local directory or Hugging Face Hub model repository.

    Args:
        repository: Local model repository directory or Hugging Face Hub repository id.
        device: Destination device. ``None`` selects CPU.
        dtype: Floating-point dtype override. ``None`` preserves the restored tensor dtypes.

    Returns:
        The OFold model in evaluation mode.
    """
    validate_floating_dtype(dtype)
    destination = torch.device("cpu" if device is None else device)
    path = resolve_repository(repository)
    values = model_values(path)
    return _load_model(path, values, device=destination, dtype=dtype)


def load_model_state_dict(path: str | PathLike[str]) -> dict[str, torch.Tensor]:
    r"""
    Read one complete safetensors state from a file, directory or shard index.

    A directory must contain exactly one of ``model.safetensors`` or its shard index.
    """
    path = Path(path).expanduser()
    if path.is_dir():
        directory = path
        single_path = directory / "model.safetensors"
        index_path = directory / "model.safetensors.index.json"
        if single_path.is_file() and index_path.is_file():
            raise ValueError("model repository must contain exactly one of model.safetensors or its index")
    else:
        directory = path.parent
        single_path = index_path = path

    if single_path.is_file() and not single_path.name.endswith(".safetensors.index.json"):
        state_dict = load_file(single_path, device="cpu")
    else:
        weight_map = load_safetensors_weight_map(index_path)
        state_dict = {}
        for filename in sorted(set(weight_map.values())):
            for key, value in load_file(directory / filename, device="cpu").items():
                if key in state_dict:
                    raise ValueError(f"model weight {key!r} occurs in multiple shards")
                expected_filename = weight_map.get(key)
                if expected_filename is None:
                    raise ValueError(f"model weight {key!r} is absent from the index")
                if expected_filename != filename:
                    raise ValueError(f"model weight {key!r} is stored in a different shard than its index entry")
                state_dict[key] = value
        if set(state_dict) != set(weight_map):
            raise ValueError("model shard keys do not match index weight_map keys")

    return state_dict


def load_processor(
    repository: str | PathLike[str],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Processor:
    r"""
    Load the processor declared by a local directory or Hugging Face Hub model repository.

    Args:
        repository: Local model repository directory or Hugging Face Hub repository id.
        device: Destination device for prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype override. ``None`` uses the dtype in ``processor.json``.

    Returns:
        The OFold processor.
    """
    from ..model.config import OFoldProcessorConfig
    from ..model.processor import OFoldProcessor

    validate_floating_dtype(dtype)
    path = resolve_repository(repository)
    model_values(path)
    values = load_json_object(path / "processor.json")
    if "architecture" in values:
        raise ValueError("processor.json must not repeat the model architecture")
    saved_dtype_name = values.pop("dtype", None)
    if not isinstance(saved_dtype_name, str):
        raise TypeError("processor.json dtype must be a torch dtype name")
    saved_dtype = getattr(torch, saved_dtype_name, None)
    if not isinstance(saved_dtype, torch.dtype) or not saved_dtype.is_floating_point:
        raise ValueError(f"unsupported processor dtype {saved_dtype_name!r}")
    resolved_dtype = saved_dtype if dtype is None else dtype
    return OFoldProcessor(OFoldProcessorConfig(values), device=device, dtype=resolved_dtype)


def load_safetensors_weight_map(path: Path) -> dict[str, str]:
    r"""
    Read weight names and their shard filenames from a safetensors index.

    Args:
        path: Safetensors index file.

    Returns:
        The weight map with shard filenames as recorded in the index.

    Raises:
        TypeError: The index or its weight map is not a JSON object, or a shard filename is not a string.
        ValueError: A shard filename is empty, denotes the repository directory, or escapes the repository.

    Notes:
        Shard filenames are validated lexically. Callers locate or retrieve the shard files.
    """
    raw_weight_map = load_json_object(path).get("weight_map")
    if not isinstance(raw_weight_map, dict):
        raise TypeError("model.safetensors.index.json weight_map must be a JSON object")

    weight_map = cast(dict[str, object], raw_weight_map)
    for filename in weight_map.values():
        if not isinstance(filename, str):
            raise TypeError("model.safetensors.index.json weight_map values must be strings")
        posix = PurePosixPath(filename)
        windows = PureWindowsPath(filename)
        if not Path(filename).parts or posix.anchor or windows.anchor or ".." in posix.parts or ".." in windows.parts:
            raise ValueError(f"model shard path must stay within the repository: {filename!r}")
    return cast(dict[str, str], weight_map)


def _load_model(
    path: Path,
    values: dict[str, object],
    *,
    device: torch.device,
    dtype: torch.dtype | None,
) -> Model:
    from ..model.config import OFoldConfig
    from ..model.model import OFoldModel

    config = OFoldConfig(values)
    with init_empty_weights(include_buffers=False):
        model = OFoldModel(config)
    return _restore_model(
        path,
        model,
        device=device,
        dtype=dtype,
    )


def _restore_model(
    path: Path,
    model: Model,
    *,
    device: torch.device,
    dtype: torch.dtype | None,
) -> Model:
    state_dict = load_model_state_dict(path)

    model.load_repository_state_dict(state_dict)
    del state_dict
    model.to(device=device, dtype=dtype)
    model.eval()
    return model
