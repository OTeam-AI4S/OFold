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
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import torch
from torch.utils.data import Sampler

from ..chemistry.definitions import Definitions
from ..data.molecular import AtomSite
from ..data.structure import Structure
from ..errors import OFoldError, UnsupportedError
from ..io import WriteReport, assign_author_identifiers, publish, write_structure
from ..metrics import ofold_ranking_score
from ..results import FoldPrediction, FoldResult, Score
from .confidence import confidence_document, publish_json, select_matrix_names, write_matrices
from .dataset import InferenceCase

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

    @property
    def files(self) -> tuple[str, ...]:
        r"""All files needed to reuse this candidate."""
        return tuple(
            path
            for path in (
                self.prediction_path,
                self.confidence_path,
                self.matrices_path,
                self.constraint_path,
                self.interaction_constraint_path,
            )
            if path is not None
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


class SeedCandidates[T](NamedTuple):
    r"""One seed in generation order, with the scores needed for case-wide ranking."""

    rows: list[tuple[T, Mapping[str, Score]]]
    names: tuple[str, ...] | None = None
    order: tuple[int, ...] | None = None


def prediction_candidates(
    results: Mapping[int | None, Any],
    *,
    rank_by: str | None = None,
) -> list[tuple[str, str, float | None, Structure]] | None:
    r"""Return comparable scores in generation order for online evaluation."""
    ranked = _ranked_candidates(results, rank_by=rank_by)
    if ranked is None:
        return None
    return [(seed, sample, score, prediction.structure) for seed, sample, score, prediction in ranked[0]]


def _ranked_candidates(
    results: Mapping[int | None, Any], *, rank_by: str | None
) -> tuple[list[tuple[str, str, float | None, FoldPrediction]], bool] | None:
    if not all(isinstance(result, FoldResult) for result in results.values()):
        return None
    rows = [
        ("default" if seed is None else str(seed), str(i), prediction)
        for seed, result in results.items()
        for i, prediction in enumerate(result.predictions)
    ]
    scores, descending = _case_scores(
        [(seed, sample, prediction.scores) for seed, sample, prediction in rows],
        monomer=all(len(prediction.structure.system.instance_symbol) == 1 for _, _, prediction in rows),
        rank_by=rank_by,
    )
    return [
        (seed, sample, score, prediction) for (seed, sample, prediction), score in zip(rows, scores, strict=True)
    ], descending


def _case_scores(
    rows: list[tuple[str, str, Mapping[str, Score]]], *, monomer: bool, rank_by: str | None
) -> tuple[Sequence[float | None], bool]:
    if not rows:
        return [], False
    if rank_by is not None:
        return _explicit_scores(rows, rank_by), True
    scores = [metrics for _, _, metrics in rows]
    ranked = _common_scores(scores, ("ranking_score",))
    if ranked is None and monomer:
        values = _monomer_scores(scores)
        if values is not None:
            return values, True
    if ranked is None:
        ranked = _common_scores(scores, ("confidence_score", "ptm", "plddt", "mean_plddt"))
    return (ranked[0], ranked[1] == "higher") if ranked else ([None] * len(rows), False)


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
    if ranked_candidates is None:
        return []
    candidates, sort_descending = ranked_candidates
    if not candidates:
        return []
    ranked = candidates[0][2] is not None
    if ranked and (top_k is not None or sort_descending):
        candidates.sort(key=lambda row: -cast(float, row[2]))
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
            publish_json(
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
            publish_json(constraint_path, evaluate_constraints(structure, constraints).to_dict())
            constraint_relative = str(constraint_path.relative_to(output_dir))
        interaction_relative: str | None = None
        if interaction_constraints is not None:
            from ..model.interactions import evaluate_interaction_constraints, load_interaction_constraints

            parsed_ic = load_interaction_constraints(interaction_constraints)
            if not parsed_ic.is_empty:
                ic_path = candidate_dir / f"{seed_label}-{sample}.interaction_constraints.json"
                publish_json(ic_path, evaluate_interaction_constraints(structure, parsed_ic).to_dict())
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


def infer_case(
    pipeline: Any,
    case: InferenceCase,
    *,
    seeds: Sequence[int | None],
    options: Mapping[str, Any],
    output_dir: Path | None,
    allow_incomplete: bool,
    signature: str | None,
    export: Mapping[str, Any] | None = None,
    infer_context: Callable = nullcontext,
    retain_results: bool = True,
) -> InferenceRecord:
    r"""Execute one CLI or Runner case, restoring only complete, deterministic seeds."""
    from .resume import CaseProgress

    assert case.structure is not None
    inputs = dict(options)
    if case.msa is not None:
        inputs["msa"] = case.msa
    if case.templates is not None:
        inputs["templates"] = case.templates
    if case.constraints:
        inputs["constraints"] = case.constraints + tuple(inputs.get("constraints") or ())
    if case.interaction_constraints and not case.interaction_constraints.is_empty:
        from ..model.interactions import load_interaction_constraints

        extra = inputs.get("interaction_constraints")
        inputs["interaction_constraints"] = (
            case.interaction_constraints + load_interaction_constraints(extra)
            if extra is not None
            else case.interaction_constraints
        )

    export = dict(export or {})
    top_k = export.get("top_k")
    rank_by = export.get("rank_by")
    progress = None
    if output_dir is not None and signature is not None and None not in seeds and inputs.get("generator") is None:
        progress = CaseProgress(output_dir, case, signature, {"options": inputs, "export": export})

    # Defer pruning until all seed scores are comparable. Progress retains every sample's score.
    if progress is not None or len(seeds) > 1:
        export.pop("top_k", None)
    results = {}
    failures: list[InferenceFailure] = []
    proposals: dict[int | None, SeedCandidates[SavedPrediction | None]] = {}
    reused: set[int | None] = set()
    pending = list(seeds)
    while pending:
        for seed in pending:
            if progress is not None and seed is not None and seed not in proposals:
                cached = progress.load(seed)
                if cached is not None:
                    proposals[seed] = cached
                    reused.add(seed)
                    continue
            # A pruned winner must be replaced even if the retry yields no writable candidates.
            proposals.pop(seed, None)
            kwargs = dict(inputs)
            if seed is not None:
                kwargs["seed"] = seed
            try:
                with infer_context():
                    result = pipeline(case.structure, **kwargs)
            except OFoldError as error:
                if not allow_incomplete:
                    raise
                failures.append(InferenceFailure(case.name, f"{type(error).__name__}: {error}", seed))
                continue
            expected = inputs.get("num_samples")
            if expected is not None and isinstance(result, FoldResult) and len(result.predictions) != expected:
                raise ValueError(f"Expected {expected} predictions, got {len(result.predictions)}")
            if retain_results:
                results[seed] = result
            if output_dir is None or not isinstance(result, FoldResult):
                continue
            saved = write_case_predictions(
                {seed: result},
                case_id=case.name,
                case_index=case.index,
                output_dir=output_dir,
                definitions=case.definitions,
                failures=failures if allow_incomplete else None,
                constraints=inputs.get("constraints"),
                interaction_constraints=inputs.get("interaction_constraints"),
                **export,
            )
            if not saved:
                continue
            saved.sort(key=lambda row: int(row.sample))
            proposals[seed] = SeedCandidates([(row, result.predictions[int(row.sample)].scores) for row in saved])
            if progress is not None and seed is not None and len(saved) == len(result.predictions):
                progress.save(seed, proposals[seed])
        if not proposals:
            break
        ordered = _ranked_slots(proposals, seeds, len(case.structure.system.instance_symbol) == 1, rank_by)
        # Revisit a pruned seed only when one of its candidates re-enters the requested top-k.
        pending = list(dict.fromkeys(seed for seed, i, _ in ordered[:top_k] if proposals[seed].rows[i][0] is None))
        reused.difference_update(pending)

    predictions: list[SavedPrediction] = []
    if proposals and output_dir is not None:
        changed = set()
        for index, (seed, i, score) in enumerate(ordered):
            row, metrics = proposals[seed].rows[i]
            if row is None:
                continue
            if top_k is not None and index >= top_k:
                for name in row.files:
                    (output_dir / name).unlink(missing_ok=True)
                updated = None
            else:
                rank = index + 1 if score is not None else None
                updated = replace(row, rank=rank, ranking_score=score)
                predictions.append(updated)
                if row.confidence_path and row != updated:
                    path = output_dir / row.confidence_path
                    document = json.loads(path.read_text())
                    if rank is None:
                        document.pop("rank", None)
                        document.pop("ranking_score", None)
                    else:
                        document.update(rank=rank, ranking_score=score)
                    publish_json(path, document)
            if row != updated:
                proposals[seed].rows[i] = updated, metrics
                changed.add(seed)
        if progress is not None:
            for seed in changed.difference(failure.seed for failure in failures):
                if seed is not None:
                    progress.save(seed, proposals[seed])
    return InferenceRecord(
        case.index, case.name, case.structure_path, {} if reused else results, tuple(predictions), tuple(failures)
    )


def _ranked_slots(
    proposals: Mapping[int | None, SeedCandidates[SavedPrediction | None]],
    seeds: Sequence[int | None],
    monomer: bool,
    rank_by: str | None,
) -> list[tuple[int | None, int, float | None]]:
    slots = [
        (seed, i, metrics) for seed in seeds if seed in proposals for i, (_, metrics) in enumerate(proposals[seed].rows)
    ]
    scores, _ = _case_scores(
        [(str(seed), str(i), metrics) for seed, i, metrics in slots], monomer=monomer, rank_by=rank_by
    )
    ranked = [(seed, i, score) for (seed, i, _), score in zip(slots, scores, strict=True)]
    if ranked and ranked[0][2] is not None:
        ranked.sort(key=lambda row: -cast(float, row[2]))
    return ranked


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
    rows: Sequence[tuple[str, str, Mapping[str, Score]]],
    name: str,
) -> list[float]:
    r"""Return finite, consistently oriented scores for one explicitly named ranking score."""
    values: list[float] = []
    first: Score | None = None
    for seed_label, sample, metrics in rows:
        score = metrics.get(name)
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
