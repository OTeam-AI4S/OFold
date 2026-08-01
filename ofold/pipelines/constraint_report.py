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

r"""Constraint satisfaction reporting for predicted and reference structures."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..data.molecular import AtomSite
from ..data.structure import Structure
from ..errors import RequestRef, fail
from .constraints import ContactConstraint, resolve_constraint_atoms


@dataclass(frozen=True, slots=True)
class ConstraintEvaluation:
    r"""
    Evaluation of one distance restraint against a structure.

    Attributes:
        index: Zero-based position of the constraint in the input sequence.
        first: First constrained atom.
        second: Second constrained atom.
        min_distance: Lower distance bound in angstroms.
        max_distance: Upper distance bound in angstroms.
        distance: Observed Euclidean distance, or ``None`` when either endpoint has no
            finite coordinate observation.
        violation: Nonnegative distance outside the bounds (0 when satisfied), or ``None``
            when the distance is unavailable.
        satisfied: Whether the distance is available and lies within the inclusive bounds.
    """

    index: int
    first: AtomSite
    second: AtomSite
    min_distance: float
    max_distance: float
    distance: float | None
    violation: float | None
    satisfied: bool

    @property
    def available(self) -> bool:
        r"""Whether both endpoints supplied finite coordinates."""
        return self.distance is not None

    def to_dict(self) -> dict[str, Any]:
        r"""Return a deterministic JSON-compatible dictionary for this evaluation."""
        return {
            "index": self.index,
            "first": _site_dict(self.first),
            "second": _site_dict(self.second),
            "min_distance": self.min_distance,
            "max_distance": self.max_distance,
            "distance": self.distance,
            "violation": self.violation,
            "satisfied": self.satisfied,
        }


@dataclass(frozen=True, slots=True)
class ConstraintSummary:
    r"""Counts over a constraint report; ``total == satisfied + violated + missing``."""

    total: int
    satisfied: int
    violated: int
    missing: int

    def to_dict(self) -> dict[str, int]:
        r"""Return the summary as a JSON-compatible dictionary."""
        return {
            "total": self.total,
            "satisfied": self.satisfied,
            "violated": self.violated,
            "missing": self.missing,
        }

    def __getitem__(self, key: str) -> int:
        r"""Allow mapping-style access (``summary["total"]``) as well as attributes."""
        try:
            return self.to_dict()[key]
        except KeyError:
            raise KeyError(key) from None


@dataclass(frozen=True, slots=True)
class ConstraintReport:
    r"""
    Per-constraint distances and aggregate satisfaction counts.

    ``missing`` counts constraints whose endpoint coordinates are unobserved or nonfinite;
    those evaluations have ``distance is None``, ``violation is None`` and ``satisfied False``.
    They are not also counted as ``violated``.
    """

    constraints: tuple[ConstraintEvaluation, ...]

    @property
    def summary(self) -> ConstraintSummary:
        r"""Aggregate counts over the evaluated constraints."""
        satisfied = sum(item.satisfied for item in self.constraints)
        missing = sum(not item.available for item in self.constraints)
        violated = len(self.constraints) - satisfied - missing
        return ConstraintSummary(len(self.constraints), satisfied, violated, missing)

    @property
    def total(self) -> int:
        r"""Number of evaluated constraints."""
        return len(self.constraints)

    @property
    def satisfied(self) -> int:
        r"""Number of constraints whose distance is available and within bounds."""
        return self.summary.satisfied

    @property
    def violated(self) -> int:
        r"""Number of constraints whose available distance lies outside bounds."""
        return self.summary.violated

    @property
    def missing(self) -> int:
        r"""Number of constraints without available finite endpoint coordinates."""
        return self.summary.missing

    def to_dict(self) -> dict[str, Any]:
        r"""Return a deterministic JSON-compatible dictionary for the report."""
        return {
            "constraints": [item.to_dict() for item in self.constraints],
            "summary": self.summary.to_dict(),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        r"""Serialize the report deterministically with sorted keys and no NaN values."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)


def evaluate_constraints(
    structure: Structure,
    constraints: Sequence[ContactConstraint],
) -> ConstraintReport:
    r"""
    Evaluate distance restraints against one structure's available coordinates.

    Args:
        structure: Structure whose canonical atoms are resolved by
            :func:`ofold.pipelines.constraints.resolve_constraint_atoms`.
        constraints: Internal distance restraints to evaluate.

    Returns:
        A report with one evaluation per constraint in input order and aggregate counts.

    Raises:
        InvalidRequestError: ``value_invalid`` when the structure is not a ``Structure`` or
            a constraint names an unknown instance, component or atom.
    """
    if not isinstance(structure, Structure):
        fail("value_invalid", RequestRef("structure", str(structure)), reason="expected a Structure")
    items = tuple(constraints)
    if not items:
        return ConstraintReport(())
    indices = resolve_constraint_atoms(items, structure.system)
    coordinates = np.asarray(structure.coordinates, dtype=np.float64)
    mask = np.asarray(structure.coordinate_mask, dtype=bool)
    evaluations: list[ConstraintEvaluation] = []
    for column, constraint in enumerate(items):
        first_index = int(indices[0, column])
        second_index = int(indices[1, column])
        distance: float | None = None
        if bool(mask[first_index]) and bool(mask[second_index]):
            first_coordinates = coordinates[first_index]
            second_coordinates = coordinates[second_index]
            if bool(np.isfinite(first_coordinates).all()) and bool(np.isfinite(second_coordinates).all()):
                candidate = float(np.linalg.norm(first_coordinates - second_coordinates))
                if math.isfinite(candidate):
                    distance = candidate
        if distance is None:
            violation: float | None = None
            satisfied = False
        else:
            violation = max(0.0, constraint.min_distance - distance, distance - constraint.max_distance)
            satisfied = violation == 0.0
        evaluations.append(
            ConstraintEvaluation(
                index=column,
                first=constraint.first,
                second=constraint.second,
                min_distance=constraint.min_distance,
                max_distance=constraint.max_distance,
                distance=distance,
                violation=violation,
                satisfied=satisfied,
            )
        )
    return ConstraintReport(tuple(evaluations))


def evaluate_prediction_constraints(
    structures: Structure | Sequence[Structure],
    constraints: Sequence[ContactConstraint],
) -> list[ConstraintReport]:
    r"""
    Evaluate the same constraints across one predicted structure or a sequence of candidates.

    Args:
        structures: One structure or an ordered sequence of candidate structures.
        constraints: Internal distance restraints to evaluate.

    Returns:
        Reports in the same order as the supplied structures.
    """
    if isinstance(structures, Structure):
        items: tuple[Structure, ...] = (structures,)
    elif isinstance(structures, Sequence) and not isinstance(structures, str | bytes | bytearray):
        items = tuple(structures)
        for index, structure in enumerate(items):
            if not isinstance(structure, Structure):
                fail(
                    "value_invalid",
                    RequestRef(f"structures[{index}]", str(structure)),
                    reason="expected a Structure",
                )
    else:
        fail("value_invalid", RequestRef("structures", str(structures)), reason="expected a Structure or sequence")
    return [evaluate_constraints(structure, constraints) for structure in items]


def constraint_report_to_dict(report: ConstraintReport) -> dict[str, Any]:
    r"""Return the JSON-compatible dictionary of a constraint report."""
    if not isinstance(report, ConstraintReport):
        fail("value_invalid", RequestRef("report", str(report)), reason="expected a ConstraintReport")
    return report.to_dict()


def constraint_report_to_json(report: ConstraintReport, *, indent: int | None = 2) -> str:
    r"""Serialize a constraint report to deterministic JSON."""
    if not isinstance(report, ConstraintReport):
        fail("value_invalid", RequestRef("report", str(report)), reason="expected a ConstraintReport")
    return report.to_json(indent=indent)


def _site_dict(site: AtomSite) -> Mapping[str, object]:
    return {
        "instance": site.instance,
        "component": site.component,
        "atom": site.atom,
    }
