# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""FoldBench v1.0 dataset, target scopes, and evaluation protocol."""

from __future__ import annotations

from .scope import CandidateIdentityError, FoldBenchTarget, GeometryMatch, GeometryScope, TargetGeometryError
from .suite import (
    FOLDBENCH_VERSION,
    INTERFACE_TYPES,
    LIGAND_TYPE,
    MONOMER_TYPES,
    TARGET_TYPES,
    FoldBench,
    FoldBenchEvaluation,
    load_targets,
    score_foldbench,
    summarize_cohort,
)

__all__ = [
    "CandidateIdentityError",
    "FOLDBENCH_VERSION",
    "FoldBench",
    "FoldBenchEvaluation",
    "FoldBenchTarget",
    "GeometryMatch",
    "GeometryScope",
    "INTERFACE_TYPES",
    "LIGAND_TYPE",
    "MONOMER_TYPES",
    "TARGET_TYPES",
    "TargetGeometryError",
    "load_targets",
    "score_foldbench",
    "summarize_cohort",
]
