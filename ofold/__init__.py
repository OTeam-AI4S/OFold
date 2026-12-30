# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""OFold all-atom biomolecular structure prediction."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._version import __version__ as __version__  # noqa: F401
    from ._version import version
    from .chemistry import PolymerSequence
    from .data import MolecularSystem, Structure
    from .model import Model, Processor
    from .modules.backend import Backend
    from .msa import MSA
    from .pipelines import pipeline
    from .repository import save_model
    from .results import (
        FoldPrediction,
        FoldResult,
        Metric,
        MetricReference,
        PairMetric,
        Score,
        Scored,
        best,
    )
    from .runners import Runner
    from .templates import Template


_EXPORTS = {
    "__version__": ("._version", "__version__"),
    "version": ("._version", "version"),
    "pipeline": (".pipelines", "pipeline"),
    "save_model": (".repository", "save_model"),
    "MSA": (".msa", "MSA"),
    "MolecularSystem": (".data", "MolecularSystem"),
    "PolymerSequence": (".chemistry", "PolymerSequence"),
    "Structure": (".data", "Structure"),
    "Template": (".templates", "Template"),
    "Model": (".model", "Model"),
    "Backend": (".modules.backend", "Backend"),
    "Processor": (".model", "Processor"),
    "FoldPrediction": (".results", "FoldPrediction"),
    "FoldResult": (".results", "FoldResult"),
    "Metric": (".results", "Metric"),
    "MetricReference": (".results", "MetricReference"),
    "PairMetric": (".results", "PairMetric"),
    "Score": (".results", "Score"),
    "Scored": (".results", "Scored"),
    "best": (".results", "best"),
    "Runner": (".runners", "Runner"),
}

__all__ = tuple(_EXPORTS)


def __getattr__(name):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())
