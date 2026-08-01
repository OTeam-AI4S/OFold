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

r"""Fold inference outputs, distributed case sharding, and atomic manifest serialization."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import Sampler

from ..chemistry.definitions import Definitions
from ..data.molecular import AtomSite
from ..data.structure import Structure
from ..errors import UnsupportedError
from ..io import WriteReport, assign_author_identifiers, publish, write_structure
from ..metrics import ofold_ranking_score
from ..results import FoldPrediction, FoldResult, Score
from .confidence import confidence_document
from .confidence import publish_json as publish_confidence_json
from .confidence import select_matrix_names, write_matrices

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float64": torch.float64,
    "fp64": torch.float64,
}


@dataclass(frozen=True, slots=True)
class InferenceFailure:
    r"""Recorded input, execution, or serialization failure during ``allow_incomplete`` inference."""

    case_id: str
    error: str
    seed: int | None = None
    sample: int | None = None

    def to_dict(self) -> dict[str, str | int]:
        r"""Return a JSON-serializable failure dictionary."""
        payload: dict[str, str | int] = {"case_id": self.case_id, "error": self.error}
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.sample is not None:
            payload["sample"] = self.sample
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> InferenceFailure:
        r"""Reconstruct a failure from a persisted progress document."""
        if not isinstance(payload, Mapping):
            raise TypeError("failure state must be an object")
        case_id = payload["case_id"]
        error = payload["error"]
        if not isinstance(case_id, str) or not isinstance(error, str):
            raise TypeError("failure state requires string case_id and error")
        seed = payload.get("seed")
        sample = payload.get("sample")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("failure seed must be an integer")
        if sample is not None and (isinstance(sample, bool) or not isinstance(sample, int)):
            raise TypeError("failure sample must be an integer")
        return cls(case_id=case_id, error=error, seed=seed, sample=sample)


@dataclass(frozen=True, slots=True)
class SavedPrediction:
    r"""Serialized candidate and its unencodable facts as ``(family, item, count)`` entries."""

    case_id: str
    seed: str
    sample: str
    prediction_path: str
    ranking_score: float | None = None
    write_losses: tuple[tuple[str, str, int], ...] = ()
    rank: int | None = None
    confidence_path: str | None = None
    matrices_path: str | None = None
    constraint_path: str | None = None
    interaction_constraint_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        r"""Return a JSON-serializable manifest row."""
        payload: dict[str, object] = {
            "case_id": self.case_id,
            "seed": self.seed,
            "sample": self.sample,
            "prediction_path": self.prediction_path,
        }
        if self.rank is not None:
            payload["rank"] = self.rank
        if self.ranking_score is not None:
            payload["ranking_score"] = self.ranking_score
        if self.confidence_path is not None:
            payload["confidence_path"] = self.confidence_path
        if self.matrices_path is not None:
            payload["matrices_path"] = self.matrices_path
        if self.constraint_path is not None:
            payload["constraint_path"] = self.constraint_path
        if self.interaction_constraint_path is not None:
            payload["interaction_constraint_path"] = self.interaction_constraint_path
        if self.write_losses:
            payload["write_losses"] = [
                {"family": family, "item": item, "count": count} for family, item, count in self.write_losses
            ]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SavedPrediction:
        r"""Reconstruct a saved prediction from a persisted progress document."""
        if not isinstance(payload, Mapping):
            raise TypeError("prediction state must be an object")
        case_id = payload["case_id"]
        seed = payload["seed"]
        sample = payload["sample"]
        prediction_path = payload["prediction_path"]
        if not all(isinstance(value, str) for value in (case_id, seed, sample, prediction_path)):
            raise TypeError("prediction state requires string identity and path fields")
        ranking_score = payload.get("ranking_score")
        if ranking_score is not None and (
            isinstance(ranking_score, bool) or not isinstance(ranking_score, (int, float))
        ):
            raise TypeError("prediction ranking_score must be numeric")
        rank = payload.get("rank")
        if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int)):
            raise TypeError("prediction rank must be an integer")
        confidence_path = payload.get("confidence_path")
        matrices_path = payload.get("matrices_path")
        constraint_path = payload.get("constraint_path")
        interaction_constraint_path = payload.get("interaction_constraint_path")
        if confidence_path is not None and not isinstance(confidence_path, str):
            raise TypeError("prediction confidence_path must be a string")
        if matrices_path is not None and not isinstance(matrices_path, str):
            raise TypeError("prediction matrices_path must be a string")
        if constraint_path is not None and not isinstance(constraint_path, str):
            raise TypeError("prediction constraint_path must be a string")
        if interaction_constraint_path is not None and not isinstance(interaction_constraint_path, str):
            raise TypeError("prediction interaction_constraint_path must be a string")
        raw_losses = payload.get("write_losses", [])
        if not isinstance(raw_losses, list):
            raise TypeError("prediction write_losses must be a list")
        write_losses: list[tuple[str, str, int]] = []
        for item in raw_losses:
            if not isinstance(item, Mapping) or not all(key in item for key in ("family", "item", "count")):
                raise TypeError("prediction write_losses entries require family, item, and count")
            family, name, count = item["family"], item["item"], item["count"]
            if not isinstance(family, str) or not isinstance(name, str):
                raise TypeError("prediction write_losses names must be strings")
            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError("prediction write_losses count must be an integer")
            write_losses.append((family, name, count))
        return cls(
            case_id=case_id,
            seed=seed,
            sample=sample,
            prediction_path=prediction_path,
            ranking_score=None if ranking_score is None else float(ranking_score),
            write_losses=tuple(write_losses),
            rank=rank,
            confidence_path=confidence_path,
            matrices_path=matrices_path,
            constraint_path=constraint_path,
            interaction_constraint_path=interaction_constraint_path,
        )


@dataclass(frozen=True, slots=True)
class InferenceRecord:
    r"""Inference results and optional serialized candidate metadata for one dataset case."""

    index: int
    case_id: str
    structure_path: str
    results: Mapping[int | None, Any]
    predictions: tuple[SavedPrediction, ...] = ()
    failures: tuple[InferenceFailure, ...] = ()


class InferenceShardSampler(Sampler[int]):
    r"""Shard dataset indices round-robin across ranks without duplicate tail padding."""

    def __init__(self, size: int, *, num_replicas: int = 1, rank: int = 0) -> None:
        self._indices = tuple(range(rank, size, num_replicas))

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


def resolve_infer_dtype(dtype: str | None) -> torch.dtype | None:
    r"""Translate a configured floating-point dtype name into a ``torch.dtype``."""
    if dtype is None:
        return None
    resolved = _DTYPES.get(dtype)
    if resolved is None:
        raise ValueError(f"Unsupported inference dtype: {dtype!r}")
    return resolved


def prediction_candidates(
    results: Mapping[int | None, Any],
    *,
    rank_by: str | None = None,
) -> list[tuple[str, str, float | None, Structure]] | None:
    r"""Collect structures in generation order and rank the entire case on one comparable score."""
    candidates = _ranked_candidates(results, rank_by=rank_by)
    if candidates is None:
        return None
    rows, _ = candidates
    return [(seed_label, sample, score, prediction.structure) for seed_label, sample, score, prediction in rows]


def prediction_sort_descending(
    results: Mapping[int | None, Any],
    *,
    rank_by: str | None = None,
) -> bool:
    r"""Return whether the comparable case score sorts candidates from best to worst."""
    candidates = _ranked_candidates(results, rank_by=rank_by)
    if candidates is None:
        return False
    return bool(candidates[1])


def _ranked_candidates(
    results: Mapping[int | None, Any],
    *,
    rank_by: str | None = None,
) -> tuple[list[tuple[str, str, float | None, FoldPrediction]], bool] | None:
    r"""Collect predictions in generation order with their comparable case-wide ranking score."""
    rows: list[tuple[str, str, FoldPrediction]] = []
    for seed, result in results.items():
        label = "default" if seed is None else str(seed)
        if not isinstance(result, FoldResult):
            return None
        rows.extend((label, str(i), item) for i, item in enumerate(result.predictions))

    if not rows:
        return [], True
    scores = [row[2].scores for row in rows]
    if rank_by is not None:
        explicit = _explicit_scores(rows, rank_by)
        explicit_candidates: list[tuple[str, str, float | None, FoldPrediction]] = [
            (seed_label, sample, explicit[i], prediction) for i, (seed_label, sample, prediction) in enumerate(rows)
        ]
        return explicit_candidates, True
    direction: str | None = None
    score_values: list[float] | None = None
    ranked = _common_scores(scores, ("ranking_score",))
    if ranked is not None:
        score_values, direction = ranked
    else:
        if all(len(row[2].structure.system.instance_symbol) == 1 for row in rows):
            score_values = _monomer_scores(scores)
            if score_values is not None:
                direction = "higher"
        if score_values is None:
            fallback = _common_scores(scores, ("confidence_score", "ptm", "plddt", "mean_plddt"))
            if fallback is not None:
                score_values, direction = fallback

    candidates: list[tuple[str, str, float | None, FoldPrediction]] = [
        (seed_label, sample, None if score_values is None else score_values[i], prediction)
        for i, (seed_label, sample, prediction) in enumerate(rows)
    ]
    return candidates, direction == "higher"


def atom_plddt(prediction: FoldPrediction) -> np.ndarray | None:
    r"""
    The per-atom pLDDT of ``prediction`` in its structure's atom order (NaN for an atom it does not score), or None
    without a per-atom ``plddt`` metric; written as each predicted atom's B factor.
    """
    metric = prediction.metrics.get("plddt")
    if metric is None or not metric.axis or not all(isinstance(site, AtomSite) for site in metric.axis):
        return None
    values = np.asarray(metric.values, dtype=np.float64).reshape(len(metric.axis), -1)[:, 0]
    atoms = prediction.structure.system.atom_index(cast(Sequence[AtomSite], metric.axis))
    plddt = np.full(len(prediction.structure.coordinate_evidence), np.nan)
    plddt[atoms[atoms >= 0]] = values[atoms >= 0]
    return plddt


def write_case_predictions(
    results: Mapping[int | None, Any],
    *,
    case_id: str,
    case_index: int,
    output_dir: Path,
    definitions: Definitions | None = None,
    failures: list[InferenceFailure] | None = None,
    save_confidence: bool = True,
    save_full_confidence: bool = False,
    save_pae: bool = False,
    save_pde: bool = False,
    save_contact_probs: bool = False,
    top_k: int | None = None,
    rank_by: str | None = None,
    constraints: Sequence[Any] | None = None,
    interaction_constraints: Any = None,
) -> list[SavedPrediction]:
    r"""
    Export structures and selected confidence and matrix outputs.

    By default each candidate writes its structure and a compact summary
    confidence JSON without matrix files. ``save_full_confidence`` writes full
    one-axis metric arrays in the JSON plus every numeric one- and two-axis
    array in the ``.npz`` bundle. Individual pair-matrix switches write only
    their named pair metrics. ``top_k`` limits exports to the best candidates in
    case-wide rank order; ``rank_by`` ranks by one explicit ``FoldPrediction``
    score using its declared preference direction.
    """
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
        raise ValueError("top_k must be a positive integer")
    if rank_by is not None and (not isinstance(rank_by, str) or not rank_by):
        raise ValueError("rank_by must be a non-empty score name")
    ranked_candidates = _ranked_candidates(results, rank_by=rank_by)
    if not ranked_candidates:
        return []
    candidates, sort_descending = ranked_candidates
    if not candidates:
        return []
    ranked = all(score is not None and isfinite(score) for _, _, score, _ in candidates)
    if ranked and sort_descending:
        candidates = sorted(candidates, key=lambda row: -cast(float, row[2]))
    if top_k is not None:
        candidates = candidates[:top_k]
    saved: list[SavedPrediction] = []
    candidate_dir = output_dir / "structures" / f"{case_index:06d}"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    for seed_label, sample, score, prediction in candidates:
        structure = prediction.structure
        path = candidate_dir / f"{seed_label}-{sample}.cif"
        try:
            report = write_structure(
                assign_author_identifiers(structure),
                path,
                format="mmcif",
                identity="assign",
                definitions=definitions,
                require_definitions=True,
                b_factors=atom_plddt(prediction),
            )
        except UnsupportedError as error:
            if failures is None or error.code not in {
                "write_identifier_unfit",
                "write_identity_unknown",
                "write_definition_missing",
            }:
                raise
            failures.append(
                InferenceFailure(
                    case_id=case_id,
                    seed=None if seed_label == "default" else int(seed_label),
                    sample=int(sample),
                    error=f"{type(error).__name__}: {error}",
                )
            )
            continue

        rank = len(saved) + 1 if ranked else None
        selected_matrices = select_matrix_names(
            prediction,
            save_full_confidence=save_full_confidence,
            save_pae=save_pae,
            save_pde=save_pde,
            save_contact_probs=save_contact_probs,
        )
        matrices_path = candidate_dir / f"{seed_label}-{sample}.matrices.npz"
        matrices_relative: str | None = None
        if selected_matrices:
            write_matrices(matrices_path, prediction, names=selected_matrices)
            matrices_relative = str(matrices_path.relative_to(output_dir))
        else:
            matrices_path.unlink(missing_ok=True)
        confidence_path = candidate_dir / f"{seed_label}-{sample}.confidence.json"
        confidence_relative: str | None = None
        if save_confidence:
            publish_confidence_json(
                confidence_path,
                confidence_document(
                    case_id=case_id,
                    seed=seed_label,
                    sample=sample,
                    prediction=prediction,
                    rank=rank,
                    ranking_score=score,
                    matrices_path=matrices_relative,
                    matrix_names=selected_matrices,
                    save_full_confidence=save_full_confidence,
                ),
            )
            confidence_relative = str(confidence_path.relative_to(output_dir))
        else:
            confidence_path.unlink(missing_ok=True)
        constraint_relative: str | None = None
        if constraints:
            from ..pipelines.constraint_report import evaluate_constraints

            constraint_path = candidate_dir / f"{seed_label}-{sample}.constraints.json"
            publish_confidence_json(constraint_path, evaluate_constraints(structure, constraints).to_dict())
            constraint_relative = str(constraint_path.relative_to(output_dir))
        interaction_relative: str | None = None
        if interaction_constraints is not None:
            from ..model.interactions import evaluate_interaction_constraints, load_interaction_constraints

            parsed_ic = load_interaction_constraints(interaction_constraints)
            if not parsed_ic.is_empty:
                ic_path = candidate_dir / f"{seed_label}-{sample}.interaction_constraints.json"
                publish_confidence_json(ic_path, evaluate_interaction_constraints(structure, parsed_ic).to_dict())
                interaction_relative = str(ic_path.relative_to(output_dir))
        saved.append(
            SavedPrediction(
                case_id=case_id,
                seed=seed_label,
                sample=sample,
                prediction_path=str(path.relative_to(output_dir)),
                ranking_score=score,
                write_losses=_write_losses(report),
                rank=rank,
                confidence_path=confidence_relative,
                matrices_path=matrices_relative,
                constraint_path=constraint_relative,
                interaction_constraint_path=interaction_relative,
            )
        )
    return saved


def publish_json(path: Path, value: object) -> None:
    r"""Serialize one formatted JSON document as UTF-8 and publish ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    publish(path, payload)


def publish_jsonl(path: Path, values: Iterable[object]) -> None:
    r"""Serialize JSON records as newline-delimited UTF-8 and publish ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(value, allow_nan=False) + "\n" for value in values).encode("utf-8")
    publish(path, payload)


def publish_inference_manifests(output_dir: Path, records: Sequence[InferenceRecord]) -> Path:
    r"""Atomically publish ``predictions.jsonl`` and ``inference-failures.jsonl`` in dataset order."""
    predictions_path = output_dir / "predictions.jsonl"
    rows = [prediction.to_dict() for record in records for prediction in record.predictions]
    failures = [failure.to_dict() for record in records for failure in record.failures]
    publish_jsonl(output_dir / "inference-failures.jsonl", failures)
    publish_jsonl(predictions_path, rows)
    return predictions_path


def _write_losses(report: WriteReport) -> tuple[tuple[str, str, int], ...]:
    r"""Count each instance's affected atoms or components, and each individual fact once."""
    counts: Counter[tuple[str, str]] = Counter()
    for record in report.records:
        if record.code == "unencodable":
            detail = record.detail
            counts[str(detail["family"]), str(detail["item"])] += cast(int, detail["count"]) or 1
    return tuple((family, item, count) for (family, item), count in counts.items())


def _explicit_scores(
    rows: Sequence[tuple[str, str, FoldPrediction]],
    name: str,
) -> list[float]:
    r"""Return finite, consistently oriented scores for one explicitly named ranking score."""
    values: list[float] = []
    first: Score | None = None
    for seed_label, sample, prediction in rows:
        score = prediction.scores.get(name)
        if score is None:
            raise ValueError(f"rank_by score {name!r} is missing for candidate {seed_label}-{sample}")
        if score.preferred not in {"higher", "lower"}:
            raise ValueError(f"rank_by score {name!r} must declare preferred='higher' or 'lower'")
        if first is None:
            first = score
        else:
            if score.preferred != first.preferred:
                raise ValueError(f"rank_by score {name!r} must use one consistent preferred direction")
            if score.unit != first.unit:
                raise ValueError(f"rank_by score {name!r} must use one consistent unit")
            if score.scope != first.scope:
                raise ValueError(f"rank_by score {name!r} must use one consistent scope")
        try:
            value = float(score.value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"rank_by score {name!r} must be numeric") from error
        if not isfinite(value):
            raise ValueError(f"rank_by score {name!r} must be finite for candidate {seed_label}-{sample}")
        values.append(-value if score.preferred == "lower" else value)
    return values


def _common_scores(rows: Sequence[Mapping[str, Score]], names: Iterable[str]) -> tuple[list[float], str] | None:
    r"""Orient one finite score column for descending order without mixing units, scopes or directions."""
    for name in names:
        first = rows[0].get(name)
        if first is None or first.preferred is None:
            continue
        values = []
        for row in rows:
            score = row.get(name)
            if (
                score is None
                or score.preferred != first.preferred
                or score.unit != first.unit
                or score.scope != first.scope
                or not isfinite(score.value)
            ):
                break
            values.append(-float(score.value) if score.preferred == "lower" else float(score.value))
        else:
            return values, first.preferred
    return None


def _monomer_scores(rows: Sequence[Mapping[str, Score]]) -> list[float] | None:
    values = []
    for row in rows:
        ptm, clash = row.get("ptm"), row.get("has_clash")
        if ptm is None or clash is None or ptm.preferred != "higher" or clash.preferred != "lower":
            return None
        if any(score.unit is not None or score.scope is not None for score in (ptm, clash)):
            return None
        value = ofold_ranking_score(ptm.value, None, clash.value)
        if not isfinite(value):
            return None
        values.append(value)
    return values
