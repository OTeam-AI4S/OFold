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

r"""Automatic, verified resume state for fold inference outputs.

Progress is stored in one versioned JSON document per case under
``progress/cases/<case_index:06d>.json`` so distributed ranks can write their
own shards without contending on a shared file. Every completed seed records
its deterministic signature, saved prediction metadata, failures, and SHA-256
digests of every exported candidate, confidence, and matrix file. On resume a
seed is reused only when its signature matches and all recorded files still
exist with their exact digests; otherwise it is recomputed automatically.

Legacy outputs without progress state are not adopted because their model and
generation signature is unknown; recomputing them is the safe default.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from ..io.writing import publish
from .infer import InferenceFailure, SavedPrediction, publish_json

STATE_VERSION = 1
#: Version of the exported candidate/confidence/matrix layout covered by the signature.
OUTPUT_FORMAT = "ofold-inference-cif-confidence-matrices-v1"
SIGNATURE_VERSION = 1
_HASH_CHUNK = 1024 * 1024
_MAX_HASHED_MODEL_FILE = 8 * 1024 * 1024


def progress_dir(output_dir: Path | str) -> Path:
    r"""Return the root of the per-run progress state directory."""
    return Path(output_dir) / "progress"


def case_state_path(output_dir: Path | str, case_index: int) -> Path:
    r"""Return the deterministic per-case progress document path."""
    return progress_dir(output_dir) / "cases" / f"{int(case_index):06d}.json"


def file_digest(path: Path | str) -> str:
    r"""Return the lowercase SHA-256 hex digest of one file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK):
            hasher.update(chunk)
    return hasher.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"size": int(stat.st_size), "sha256": file_digest(path)}


def _prediction_files(prediction: SavedPrediction) -> list[str]:
    paths = [prediction.prediction_path]
    if prediction.confidence_path is not None:
        paths.append(prediction.confidence_path)
    if prediction.matrices_path is not None:
        paths.append(prediction.matrices_path)
    if prediction.constraint_path is not None:
        paths.append(prediction.constraint_path)
    if prediction.interaction_constraint_path is not None:
        paths.append(prediction.interaction_constraint_path)
    return list(dict.fromkeys(paths))


def snapshot_files(output_dir: Path | str, predictions: Sequence[SavedPrediction]) -> dict[str, dict[str, Any]]:
    r"""Record the integrity metadata of every file referenced by ``predictions``."""
    root = Path(output_dir)
    snapshot: dict[str, dict[str, Any]] = {}
    for prediction in predictions:
        for relative in _prediction_files(prediction):
            if relative in snapshot:
                continue
            snapshot[relative] = _file_record(root / relative)
    return dict(sorted(snapshot.items()))


def verify_files(output_dir: Path | str, snapshot: Any) -> bool:
    r"""Return whether a recorded file snapshot still exists with matching size and digest."""
    if not isinstance(snapshot, Mapping):
        return False
    root = Path(output_dir)
    for relative, metadata in snapshot.items():
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or not isinstance(metadata, Mapping)
        ):
            return False
        path = root / relative
        if not path.is_file():
            return False
        expected_size = metadata.get("size")
        expected_digest = metadata.get("sha256")
        if not isinstance(expected_size, int) or not isinstance(expected_digest, str):
            return False
        try:
            if path.stat().st_size != expected_size or file_digest(path) != expected_digest:
                return False
        except OSError:
            return False
    return True


def _verify_predictions(output_dir: Path | str, predictions: Sequence[SavedPrediction], snapshot: Any) -> bool:
    if not verify_files(output_dir, snapshot):
        return False
    if not isinstance(snapshot, Mapping):
        return False
    recorded = set(snapshot)
    for prediction in predictions:
        for relative in _prediction_files(prediction):
            if relative not in recorded:
                return False
    return True


def _canonical(value: Any, *, _seen: set[int] | None = None, _depth: int = 0) -> Any:
    r"""Convert arbitrary scientific inputs into a deterministic JSON-serializable value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else {"__float__": repr(value)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes_sha256__": hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Enum):
        return {"__enum__": f"{type(value).__module__}.{type(value).__qualname__}", "value": _canonical(value.value)}
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return {
                "__ndarray__": {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "values": _canonical(value.tolist(), _seen=_seen, _depth=_depth + 1),
                }
            }
        contiguous = np.ascontiguousarray(value)
        return {
            "__ndarray__": {
                "dtype": contiguous.dtype.str,
                "shape": list(contiguous.shape),
                "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
            }
        }
    if _depth > 16:
        return {"__type__": f"{type(value).__module__}.{type(value).__qualname__}"}
    if _seen is None:
        _seen = set()
    marker = id(value)
    if marker in _seen:
        return {"__cycle__": f"{type(value).__module__}.{type(value).__qualname__}"}

    if isinstance(value, Mapping):
        _seen.add(marker)
        try:
            return {str(key): _canonical(item, _seen=_seen, _depth=_depth + 1) for key, item in value.items()}
        finally:
            _seen.discard(marker)
    if isinstance(value, (list, tuple)):
        _seen.add(marker)
        try:
            return [_canonical(item, _seen=_seen, _depth=_depth + 1) for item in value]
        finally:
            _seen.discard(marker)
    if isinstance(value, (set, frozenset)):
        items = [_canonical(item, _seen=set(), _depth=_depth + 1) for item in value]
        return {"__set__": sorted(items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))}
    if is_dataclass(value) and not isinstance(value, type):
        _seen.add(marker)
        try:
            return {
                "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": {
                    item.name: _canonical(getattr(value, item.name), _seen=_seen, _depth=_depth + 1)
                    for item in fields(value)
                },
            }
        finally:
            _seen.discard(marker)
    if isinstance(value, SimpleNamespace) or hasattr(value, "__dict__"):
        _seen.add(marker)
        try:
            attributes = getattr(value, "__dict__", {})
            return {
                "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
                "attrs": {
                    str(key): _canonical(item, _seen=_seen, _depth=_depth + 1)
                    for key, item in sorted(attributes.items())
                },
            }
        finally:
            _seen.discard(marker)
    return {"__type__": f"{type(value).__module__}.{type(value).__qualname__}"}


def _signature_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


_IDENTITY_TOKENS = (
    "name",
    "version",
    "fingerprint",
    "commit",
    "revision",
    "checkpoint",
    "repo",
    "source",
    "model",
    "tag",
    "id",
    "architecture",
    "hash",
    "digest",
)


def _is_identity_key(key: str) -> bool:
    lower = key.lower()
    return any(token in lower for token in _IDENTITY_TOKENS)


def _identity_attributes(value: Any, *, exclude: set[str] | None = None) -> dict[str, Any]:
    r"""Collect small identity-bearing attributes from a model, processor, or pipeline."""
    attributes = getattr(value, "__dict__", None)
    if not isinstance(attributes, Mapping):
        return {}
    excluded = exclude or set()
    result: dict[str, Any] = {}
    for key in sorted(attributes):
        if key in excluded or key.startswith("_") or not _is_identity_key(key):
            continue
        item = attributes[key]
        if item is None or isinstance(item, (bool, int, str)):
            result[str(key)] = item
        elif isinstance(item, float):
            result[str(key)] = item if isfinite(item) else repr(item)
        elif isinstance(item, os.PathLike):
            result[str(key)] = os.fspath(item)
        elif (
            isinstance(item, (list, tuple))
            and len(item) <= 32
            and all(entry is None or isinstance(entry, (bool, int, float, str)) for entry in item)
        ):
            result[str(key)] = list(item)
        elif (
            isinstance(item, Mapping)
            and len(item) <= 32
            and all(isinstance(entry, (bool, int, float, str)) for entry in item.values())
        ):
            result[str(key)] = {str(k): v for k, v in item.items()}
    return result


def _config_view(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return _canonical(value)
    dict_method = getattr(value, "dict", None)
    if callable(dict_method):
        with suppress(Exception):
            return _canonical(dict_method())
    return _canonical(value)


def _repository_fingerprint(path: Path) -> dict[str, Any]:
    r"""Hash repository metadata and small weight files so in-place model changes invalidate progress."""
    info: dict[str, Any] = {"source": str(path)}
    if not path.is_dir():
        return info
    metadata_files = ("model.json", "processor.json", "meta.yaml")
    for name in metadata_files:
        candidate = path / name
        if candidate.is_file():
            try:
                info[name] = _file_record(candidate)
            except OSError:
                info[name] = {"missing": True}
    weights: dict[str, Any] = {}
    try:
        entries = sorted(path.iterdir(), key=lambda item: item.name)
    except OSError:
        entries = []
    for entry in entries:
        if not entry.is_file():
            continue
        if not (entry.name.endswith(".safetensors") or entry.name.endswith(".safetensors.index.json")):
            continue
        try:
            stat = entry.stat()
            if stat.st_size <= _MAX_HASHED_MODEL_FILE:
                weights[entry.name] = _file_record(entry)
            else:
                weights[entry.name] = {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
        except OSError:
            weights[entry.name] = {"missing": True}
    if weights:
        info["weights"] = weights
    return info


def model_fingerprint(
    pipeline: Any = None,
    *,
    source: Any = None,
    model: Any = None,
    dtype: Any = None,
    backend: Any = None,
) -> dict[str, Any]:
    r"""Build a deterministic identity record for the model, processor, and repository behind a pipeline."""
    info: dict[str, Any] = {"pipeline_type": f"{type(pipeline).__module__}.{type(pipeline).__qualname__}"}
    raw_source = source
    if raw_source is None and pipeline is not None:
        raw_source = getattr(pipeline, "source", None)
    if raw_source is not None:
        try:
            candidate = Path(os.fspath(raw_source)).expanduser()
        except (TypeError, ValueError):
            info["source"] = str(raw_source)
        else:
            info["repository"] = _repository_fingerprint(candidate)
            if not candidate.is_dir():
                info["source"] = str(raw_source)
    else:
        info["source"] = None

    target = model if model is not None else getattr(pipeline, "model", None)
    if target is not None:
        config = getattr(target, "config", None)
        info["model"] = {
            "type": f"{type(target).__module__}.{type(target).__qualname__}",
            "config": _config_view(config),
            "attributes": _identity_attributes(target, exclude={"config"}),
        }
    processor = getattr(pipeline, "processor", None)
    if processor is not None:
        info["processor"] = {
            "type": f"{type(processor).__module__}.{type(processor).__qualname__}",
            "config": _config_view(getattr(processor, "config", None)),
            "attributes": _identity_attributes(processor, exclude={"config"}),
        }
    if pipeline is not None:
        pipeline_attributes = _identity_attributes(pipeline, exclude={"model", "processor", "source", "_source"})
        if pipeline_attributes:
            info["pipeline_attributes"] = pipeline_attributes
    if dtype is not None:
        info["dtype"] = str(dtype)
    if backend is not None:
        info["backend"] = str(backend)
    return info


def structure_fingerprint(structure: Any = None, path: str | os.PathLike[str] | None = None) -> Any:
    r"""Fingerprint the loaded structure, falling back to a filesystem digest or canonical value."""
    if structure is not None:
        digest = getattr(structure, "digest", None)
        if callable(digest):
            with suppress(Exception):
                return {"digest": str(digest())}
    if path is not None:
        candidate = Path(path).expanduser()
        if candidate.is_file():
            with suppress(OSError):
                return {"file": _file_record(candidate)}
    if structure is not None:
        return {"value": _canonical(structure)}
    return {"path": None if path is None else str(path)}


def case_signature(
    *,
    model: Any,
    options: Mapping[str, Any] | None = None,
    case_id: str,
    case_index: int,
    structure_path: str | os.PathLike[str],
    structure: Any = None,
    msa: Any = None,
    templates: Any = None,
    constraints: Any = None,
    interaction_constraints: Any = None,
) -> str:
    r"""Return the deterministic model/options/case/evidence signature for one case."""
    evidence: dict[str, Any] = {
        "msa": None if msa is None else _canonical(msa),
        "templates": None if templates is None else _canonical(templates),
        "constraints": None if constraints is None else _canonical(constraints),
    }
    if interaction_constraints is not None:
        evidence["interaction_constraints"] = _canonical(interaction_constraints)
    payload = {
        "signature_version": SIGNATURE_VERSION,
        "state_version": STATE_VERSION,
        "output_format": OUTPUT_FORMAT,
        "model": _canonical(model),
        "options": _canonical(dict(options or {})),
        "case": {
            "index": int(case_index),
            "id": str(case_id),
            "structure_path": os.fspath(structure_path),
            "structure": structure_fingerprint(structure, structure_path),
        },
        "evidence": evidence,
    }
    return _signature_hash(payload)


def seed_signature(base_signature: str, seed: int | str | None) -> str:
    r"""Return the deterministic signature for one seed within a case signature."""
    label = "default" if seed is None else str(seed)
    return _signature_hash({"base": base_signature, "seed": label})


@dataclass(frozen=True, slots=True)
class ReusableSeed:
    r"""Verified cached results for one completed seed."""

    predictions: tuple[SavedPrediction, ...]
    failures: tuple[InferenceFailure, ...]
    sort_descending: bool
    failed: bool


def _parse_failures(raw: Any) -> tuple[InferenceFailure, ...]:
    if not isinstance(raw, list):
        raise ValueError("state failures must be a list")
    return tuple(InferenceFailure.from_dict(item) for item in raw)


def _parse_predictions(raw: Any) -> tuple[SavedPrediction, ...]:
    if not isinstance(raw, list):
        raise ValueError("state predictions must be a list")
    return tuple(SavedPrediction.from_dict(item) for item in raw)


class CaseState:
    r"""Versioned, atomically persisted resume state for one inference case."""

    def __init__(
        self,
        output_dir: Path | str,
        case_index: int,
        case_id: str,
        base_signature: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.case_index = int(case_index)
        self.case_id = str(case_id)
        self.base_signature = str(base_signature)
        if data is None:
            data = {
                "version": STATE_VERSION,
                "case_index": self.case_index,
                "case_id": self.case_id,
                "base_signature": self.base_signature,
                "seeds": {},
            }
        self.data = data

    @property
    def path(self) -> Path:
        return case_state_path(self.output_dir, self.case_index)

    @classmethod
    def fresh(cls, output_dir: Path | str, case_index: int, *, case_id: str, base_signature: str) -> CaseState:
        return cls(output_dir, case_index, case_id, base_signature)

    @classmethod
    def load(
        cls,
        output_dir: Path | str,
        case_index: int,
        *,
        case_id: str,
        base_signature: str,
    ) -> CaseState:
        r"""Load matching progress or start fresh when absent, corrupt, old, or signed differently."""
        path = case_state_path(output_dir, case_index)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return cls.fresh(output_dir, case_index, case_id=case_id, base_signature=base_signature)
        if (
            not isinstance(payload, dict)
            or payload.get("version") != STATE_VERSION
            or payload.get("case_index") != int(case_index)
            or payload.get("base_signature") != base_signature
            or not isinstance(payload.get("seeds"), dict)
        ):
            return cls.fresh(output_dir, case_index, case_id=case_id, base_signature=base_signature)
        payload["case_id"] = str(case_id)
        return cls(output_dir, case_index, case_id, base_signature, payload)

    def save(self) -> Path:
        r"""Publish the case state atomically, creating parent directories as needed."""
        self.data["version"] = STATE_VERSION
        self.data["case_index"] = self.case_index
        self.data["case_id"] = self.case_id
        self.data["base_signature"] = self.base_signature
        self.data["seeds"] = {
            str(label): entry for label, entry in sorted(self.data.get("seeds", {}).items(), key=lambda item: item[0])
        }
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(self.data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        publish(path, payload)
        return path

    def _entry(self, seed_label: str) -> dict[str, Any] | None:
        entry = self.data.get("seeds", {}).get(str(seed_label))
        return entry if isinstance(entry, dict) else None

    def record_seed(
        self,
        seed_label: str,
        signature: str,
        predictions: Sequence[SavedPrediction],
        failures: Sequence[InferenceFailure],
        *,
        sort_descending: bool,
        failed: bool = False,
    ) -> None:
        r"""Persist one completed seed incrementally and publish the state atomically."""
        entry = {
            "signature": str(signature),
            "status": "completed",
            "failed": bool(failed),
            "sort_descending": bool(sort_descending),
            "predictions": [item.to_dict() for item in predictions],
            "failures": [item.to_dict() for item in failures],
            "files": snapshot_files(self.output_dir, predictions),
        }
        self.data.setdefault("seeds", {})[str(seed_label)] = entry
        self.save()

    def update_predictions(self, seed_label: str, predictions: Sequence[SavedPrediction]) -> None:
        entry = self._entry(seed_label)
        if entry is None:
            return
        entry["predictions"] = [item.to_dict() for item in predictions]
        entry["files"] = snapshot_files(self.output_dir, predictions)

    def reuse_seed(
        self,
        seed_label: str,
        signature: str,
        *,
        expected_samples: int | None = None,
    ) -> ReusableSeed | None:
        r"""Return verified cached results for a seed, or ``None`` when it must be recomputed."""
        entry = self._entry(seed_label)
        if entry is None or entry.get("status") != "completed" or entry.get("signature") != str(signature):
            return None
        try:
            failed = bool(entry.get("failed"))
            if failed:
                # A failed seed produced no reusable candidates; retry it. If it fails again the
                # refreshed state and final manifest preserve the failure record.
                return None
            predictions = _parse_predictions(entry.get("predictions", []))
            failures = _parse_failures(entry.get("failures", []))
            sort_descending = bool(entry.get("sort_descending"))
            write_failures = [failure for failure in failures if failure.sample is not None]
            if expected_samples is not None and len(predictions) + len(write_failures) != expected_samples:
                return None
            if not _verify_predictions(self.output_dir, predictions, entry.get("files", {})):
                return None
            return ReusableSeed(predictions, failures, sort_descending, False)
        except (KeyError, TypeError, ValueError, OSError):
            return None


def expected_sample_count(options: Mapping[str, Any] | None) -> int | None:
    r"""Read an explicit positive ``num_samples`` generation option when supplied."""
    if not isinstance(options, Mapping):
        return None
    value = options.get("num_samples")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _sync_confidence_rank(output_dir: Path, prediction: SavedPrediction) -> None:
    if prediction.confidence_path is None:
        return
    path = output_dir / prediction.confidence_path
    if not path.is_file():
        return
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(document, dict):
        return
    changed = False
    if prediction.rank is None:
        if "rank" in document:
            document.pop("rank", None)
            changed = True
    elif document.get("rank") != prediction.rank:
        document["rank"] = prediction.rank
        changed = True
    if changed:
        publish_json(path, document)


def _remove_prediction_files(output_dir: Path, prediction: SavedPrediction) -> None:
    r"""Delete the exported files belonging to one candidate that was not retained."""
    for relative in _prediction_files(prediction):
        with suppress(FileNotFoundError):
            (output_dir / relative).unlink()


def _remove_unretained_case_files(output_dir: Path, case_index: int, predictions: Sequence[SavedPrediction]) -> None:
    r"""Delete stale exported artifacts in one case directory that are not in the retained export."""
    candidate_dir = output_dir / "structures" / f"{int(case_index):06d}"
    if not candidate_dir.is_dir():
        return
    retained = {relative for prediction in predictions for relative in _prediction_files(prediction)}
    suffixes = (".cif", ".confidence.json", ".matrices.npz")
    for path in candidate_dir.iterdir():
        if not path.is_file() or not path.name.endswith(suffixes):
            continue
        relative = str(path.relative_to(output_dir))
        if relative not in retained:
            path.unlink(missing_ok=True)


def finalize_case_predictions(
    output_dir: Path | str,
    case_state: CaseState | None,
    seed_order: Sequence[str],
    rows_by_seed: Mapping[str, Sequence[SavedPrediction]],
    sort_descending_by_seed: Mapping[str, bool],
    *,
    top_k: int | None = None,
) -> tuple[SavedPrediction, ...]:
    r"""Merge seed-local rows, apply case-wide ranking deterministically, and refresh progress state."""
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
        raise ValueError("top_k must be a positive integer")
    root = Path(output_dir)
    ordered: list[SavedPrediction] = []
    for label in seed_order:
        ordered.extend(rows_by_seed.get(str(label), ()))
    scores = [row.ranking_score for row in ordered]
    ranked = bool(ordered) and all(
        score is not None and isinstance(score, (int, float)) and isfinite(float(score)) for score in scores
    )
    any_descending = any(
        bool(sort_descending_by_seed.get(str(label), False)) for label in seed_order if rows_by_seed.get(str(label))
    )
    all_descending = all(
        bool(sort_descending_by_seed.get(str(label), False)) for label in seed_order if rows_by_seed.get(str(label))
    )
    if ranked and any_descending and all_descending:
        ordered.sort(key=lambda row: -float(cast(float, row.ranking_score)))
    if ranked:
        ordered = [replace(row, rank=index + 1) for index, row in enumerate(ordered)]
    else:
        ordered = [replace(row, rank=None) for row in ordered]

    if top_k is not None:
        for dropped in ordered[top_k:]:
            _remove_prediction_files(root, dropped)
        ordered = ordered[:top_k]
        if case_state is not None:
            _remove_unretained_case_files(root, case_state.case_index, ordered)

    for row in ordered:
        _sync_confidence_rank(root, row)

    if case_state is not None:
        grouped: dict[str, list[SavedPrediction]] = {str(label): [] for label in seed_order}
        for row in ordered:
            grouped.setdefault(str(row.seed), []).append(row)
        for label in seed_order:
            key = str(label)
            if key in grouped:
                case_state.update_predictions(key, grouped[key])
        case_state.save()
    return tuple(ordered)
