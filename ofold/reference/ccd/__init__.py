# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Build and load versioned Chemical Component Dictionary artifacts."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...chemistry.definitions import load_library
    from .build import build_artifact

__all__ = ["build_artifact", "load_library"]

_EXPORTS = {
    "build_artifact": ".build",
    "load_library": "...chemistry.definitions",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
