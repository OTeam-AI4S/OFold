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

r"""Load and save local OFold model repositories."""

from __future__ import annotations

import json
from importlib import import_module
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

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


def resolve_repository(reference: str | PathLike[str]) -> Path:
    r"""Return an expanded absolute local repository path."""
    return Path(reference).expanduser().absolute()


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
    "REPOSITORY_META",
    "load_json_object",
    "load_model",
    "load_model_state_dict",
    "load_processor",
    "model_values",
    "repository_staging",
    "resolve_repository",
    "save_model",
)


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
