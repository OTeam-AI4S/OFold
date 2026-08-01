# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""Per-sample confidence documents and numeric matrix bundles for inference exports."""

from __future__ import annotations

import io
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..data.molecular import AtomSite, ComponentRef
from ..io import publish
from ..results import FoldPrediction, Metric, MetricReference, PairMetric

JsonReference = str | dict[str, str | int]


def serialize_reference(reference: MetricReference) -> JsonReference:
    r"""Represent one metric-axis reference as a JSON string or tagged object."""
    if isinstance(reference, str):
        return reference
    if isinstance(reference, AtomSite):
        return {"instance": reference.instance, "component": int(reference.component), "atom": reference.atom}
    if isinstance(reference, ComponentRef):
        return {"instance": reference.instance, "component": int(reference.component)}
    raise TypeError(f"Unsupported metric reference: {type(reference).__name__}")


def serialize_axis(axis: tuple[MetricReference, ...]) -> list[JsonReference]:
    r"""Represent one metric axis as a JSON array of serialized references."""
    return [serialize_reference(reference) for reference in axis]


def select_matrix_names(
    prediction: FoldPrediction,
    *,
    save_full_confidence: bool = False,
    save_pae: bool = False,
    save_pde: bool = False,
    save_contact_probs: bool = False,
) -> tuple[str, ...]:
    r"""
    Select numeric metric arrays to serialize for one prediction.

    ``save_full_confidence`` selects every one- and two-axis metric. Individual
    pair-matrix switches select only their named pair metrics when present.
    """
    if save_full_confidence:
        names = set(prediction.metrics) | set(prediction.pair_metrics)
    else:
        requested: set[str] = set()
        if save_pae:
            requested.add("pae")
        if save_pde:
            requested.add("pde")
        if save_contact_probs:
            requested.add("contact_probs")
        names = requested & set(prediction.pair_metrics)
    return tuple(sorted(names))


def confidence_document(
    *,
    case_id: str,
    seed: str,
    sample: str,
    prediction: FoldPrediction,
    rank: int | None = None,
    ranking_score: float | None = None,
    matrices_path: str | None = None,
    matrix_names: Iterable[str] | None = None,
    save_full_confidence: bool = False,
) -> dict[str, Any]:
    r"""
    Build the deterministic per-sample confidence JSON document.

    The default document is a compact summary: scalar scores, compact chain-axis
    confidence values, and metric axis/unit metadata without raw token or atom
    value arrays or full pair matrices. Passing ``save_full_confidence=True``
    includes full one-axis metric values. ``matrices_path`` and ``matrix_names``
    describe only the arrays actually written to the sample's ``.npz`` bundle.
    """
    scores: dict[str, Any] = {}
    for name in sorted(prediction.scores):
        score = prediction.scores[name]
        row: dict[str, Any] = {
            "value": score.value,
            "unit": score.unit,
            "preferred": score.preferred,
        }
        if score.scope is not None:
            scope = [serialize_reference(reference) for reference in score.scope]
            row["scope"] = sorted(scope, key=lambda reference: json.dumps(reference, sort_keys=True))
        scores[name] = row

    metrics = {
        name: _metric_document(metric) if save_full_confidence else _metric_metadata(metric)
        for name, metric in sorted(prediction.metrics.items())
    }
    chain_confidence = _chain_confidence(prediction.metrics)
    chain_pair_confidence = _chain_pair_confidence(prediction.pair_metrics)

    payload: dict[str, Any] = {
        "case_id": case_id,
        "seed": seed,
        "sample": sample,
        "scores": scores,
        "metrics": metrics,
        "chain_confidence": chain_confidence,
        "chain_pair_confidence": chain_pair_confidence,
    }
    if rank is not None:
        payload["rank"] = rank
    if ranking_score is not None:
        payload["ranking_score"] = ranking_score

    if matrices_path is not None:
        if matrix_names is None:
            selected_pairs = sorted(prediction.pair_metrics)
        else:
            names = set(matrix_names)
            selected_pairs = sorted(name for name in prediction.pair_metrics if name in names)
        payload["matrices"] = {
            "path": matrices_path,
            "metrics": {
                name: {
                    "row_axis": serialize_axis(prediction.pair_metrics[name].row_axis),
                    "column_axis": serialize_axis(prediction.pair_metrics[name].column_axis),
                    "unit": prediction.pair_metrics[name].unit,
                }
                for name in selected_pairs
            },
        }
    return _jsonable(payload)


def matrix_arrays(
    prediction: FoldPrediction,
    *,
    names: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    r"""
    Collect numeric metrics as C-contiguous NumPy arrays.

    Without ``names`` every one- and two-axis metric is returned. With ``names``
    only the requested metrics present on ``prediction`` are returned.
    """
    selected = None if names is None else set(names)
    arrays: dict[str, np.ndarray] = {}
    for name, metric in prediction.metrics.items():
        if selected is None or name in selected:
            arrays[name] = np.ascontiguousarray(np.asarray(metric.values))
    for name, pair_metric in prediction.pair_metrics.items():
        if selected is None or name in selected:
            arrays[name] = np.ascontiguousarray(np.asarray(pair_metric.values))
    return {name: arrays[name] for name in sorted(arrays)}


def write_matrices(path: Path, prediction: FoldPrediction, *, names: Iterable[str] | None = None) -> None:
    r"""Write selected sample metrics to an ``.npz`` bundle atomically."""
    arrays = matrix_arrays(prediction, names=names)
    if not arrays:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with io.BytesIO() as buffer:
        np.savez(buffer, **arrays)
        publish(path, buffer.getvalue())


def publish_json(path: Path, value: object) -> None:
    r"""Serialize one formatted JSON document as UTF-8 and publish ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    publish(path, payload)


def _metric_metadata(metric: Metric) -> dict[str, Any]:
    return {"axis": serialize_axis(metric.axis), "unit": metric.unit}


def _metric_document(metric: Metric) -> dict[str, Any]:
    return {"axis": serialize_axis(metric.axis), "unit": metric.unit, "values": metric.values}


def _chain_confidence(metrics: Mapping[str, Metric]) -> dict[str, Any]:
    groups: dict[tuple[str, ...], dict[str, Any]] = {}
    for name, metric in sorted(metrics.items()):
        if not metric.axis or not all(isinstance(reference, str) for reference in metric.axis):
            continue
        axis = tuple(reference for reference in metric.axis if isinstance(reference, str))
        groups.setdefault(axis, {})[name] = {"values": metric.values, "unit": metric.unit}
    if not groups:
        return {"axis": [], "metrics": {}}
    axis = sorted(groups)[0]
    return {"axis": list(axis), "metrics": groups[axis]}


def _chain_pair_confidence(pair_metrics: Mapping[str, PairMetric]) -> dict[str, Any]:
    groups: dict[tuple[tuple[str, ...], tuple[str, ...]], dict[str, Any]] = {}
    for name, metric in sorted(pair_metrics.items()):
        if not metric.row_axis or not metric.column_axis:
            continue
        if not all(isinstance(reference, str) for reference in metric.row_axis):
            continue
        if not all(isinstance(reference, str) for reference in metric.column_axis):
            continue
        row_axis = tuple(reference for reference in metric.row_axis if isinstance(reference, str))
        column_axis = tuple(reference for reference in metric.column_axis if isinstance(reference, str))
        groups.setdefault((row_axis, column_axis), {})[name] = {
            "values": metric.values,
            "unit": metric.unit,
        }
    if not groups:
        return {"axis": [], "metrics": {}}
    (row_axis, _), values = sorted(groups.items())[0]
    return {"axis": list(row_axis), "metrics": values}


def _jsonable(value: Any) -> Any:
    r"""Convert NumPy values to JSON primitives, mapping non-finite floats to ``None``."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
