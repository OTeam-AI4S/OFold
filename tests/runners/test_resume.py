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

r"""Automatic resume behavior for Runner inference state and exports."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from ofold.results import FoldPrediction, FoldResult, Score
from ofold.runners.config import InferConfig
from ofold.runners.dataset import InferenceCase
from ofold.runners.resume import repository_signature
from ofold.runners.runner import Runner


class _FakePipeline:
    def __init__(
        self,
        *,
        calls: list[tuple[int | None, int | None]],
        fail_after: int | None = None,
        version: str = "v1",
        source: str | None = None,
    ) -> None:
        self.calls = calls
        self.fail_after = fail_after
        self.version = version
        self.source = source
        self.model = SimpleNamespace(config=SimpleNamespace(template=None))
        self.processor = SimpleNamespace(config=SimpleNamespace(template_distogram=None))

    def __call__(self, structure, **kwargs):
        seed = kwargs.get("seed")
        samples = kwargs.get("num_samples", 1)
        self.calls.append((seed, samples))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise RuntimeError("interrupted")
        predictions = tuple(
            FoldPrediction(
                structure,
                scores={"ranking_score": Score(float(seed or 0) + 0.1 * (samples - index), preferred="higher")},
            )
            for index in range(samples)
        )
        return FoldResult(predictions)


def _runner(infer: InferConfig, *, distributed: bool = False, publishes: bool = True) -> SimpleNamespace:
    config = SimpleNamespace(infer=infer, seed=None, backend="auto")
    return SimpleNamespace(
        config=config,
        _inference_signature=None,
        infer_context=nullcontext,
        _publishes_outputs=publishes,
        distributed=distributed,
    )


def _case(structure, *, index: int = 0, name: str = "case") -> InferenceCase:
    return InferenceCase(index=index, name=name, structure_path=f"{name}.cif", structure=structure)


def _run(runner, pipeline, case, output_dir: Path, *, allow_incomplete: bool = False):
    runner._inference_signature = (
        repository_signature(
            Path(pipeline.source or pipeline.version), pipeline="ofold", backend="auto", dtype=None, precision=None
        )
        if runner.config.infer.resume
        else None
    )
    return Runner._infer_case(
        runner,
        pipeline,
        case,
        output_dir=output_dir,
        allow_incomplete=allow_incomplete,
    )


def test_infer_case_resumes_completed_seed_and_skips_verified_rerun(peptide, tmp_path: Path) -> None:
    case = _case(peptide("ALA", "GLY"))
    infer = InferConfig(seeds=(7, 9), options={"num_samples": 2}, output=str(tmp_path))
    runner = _runner(infer)

    first_calls: list[tuple[int | None, int | None]] = []
    with pytest.raises(RuntimeError, match="interrupted"):
        _run(runner, _FakePipeline(calls=first_calls, fail_after=1), case, tmp_path)
    assert first_calls == [(7, 2), (9, 2)]
    assert (tmp_path / "progress/000000/7.json").is_file()
    assert (tmp_path / "structures" / "000000" / "7-0.cif").is_file()
    assert (tmp_path / "structures" / "000000" / "7-0.confidence.json").is_file()

    second_calls: list[tuple[int | None, int | None]] = []
    record = _run(runner, _FakePipeline(calls=second_calls), case, tmp_path)
    assert second_calls == [(9, 2)]
    assert record.results == {}
    assert len(record.predictions) == 4
    assert sorted((row.seed, row.sample) for row in record.predictions) == [
        ("7", "0"),
        ("7", "1"),
        ("9", "0"),
        ("9", "1"),
    ]
    for row in record.predictions:
        assert (tmp_path / row.prediction_path).is_file()
        assert row.confidence_path is not None and (tmp_path / row.confidence_path).is_file()

    third_calls: list[tuple[int | None, int | None]] = []
    replay = _run(runner, _FakePipeline(calls=third_calls), case, tmp_path)
    assert third_calls == []
    assert replay.results == {}
    assert [row.to_dict() for row in replay.predictions] == [row.to_dict() for row in record.predictions]


@pytest.mark.parametrize("damage", ["prediction", "confidence"])
def test_infer_case_recomputes_seed_with_corrupt_or_missing_file(peptide, tmp_path: Path, damage: str) -> None:
    case = _case(peptide("ALA"))
    infer = InferConfig(seeds=(7, 9), options={"num_samples": 1}, output=str(tmp_path))
    runner = _runner(infer)

    initial_calls: list[tuple[int | None, int | None]] = []
    first = _run(runner, _FakePipeline(calls=initial_calls), case, tmp_path)
    assert initial_calls == [(7, 1), (9, 1)]
    assert len(first.predictions) == 2
    row = next(row for row in first.predictions if row.seed == "7")
    target = row.prediction_path if damage == "prediction" else row.confidence_path
    assert target is not None
    path = tmp_path / target
    if damage == "prediction":
        path.write_text("corrupt", encoding="utf-8")
    else:
        path.unlink()

    resumed_calls: list[tuple[int | None, int | None]] = []
    resumed = _run(runner, _FakePipeline(calls=resumed_calls), case, tmp_path)
    assert resumed_calls == [(7, 1)]
    assert len(resumed.predictions) == 2
    assert path.is_file()
    if damage == "confidence":
        json.loads(path.read_text(encoding="utf-8"))


def test_infer_case_signature_mismatch_recomputes(peptide, tmp_path: Path) -> None:
    case = _case(peptide("ALA"))
    base = InferConfig(seeds=(7,), options={"num_samples": 1}, output=str(tmp_path))
    runner = _runner(base)
    calls: list[tuple[int | None, int | None]] = []
    _run(runner, _FakePipeline(calls=calls), case, tmp_path)
    assert calls == [(7, 1)]

    changed_options = InferConfig(seeds=(7,), options={"num_samples": 2}, output=str(tmp_path))
    calls.clear()
    record = _run(_runner(changed_options), _FakePipeline(calls=calls), case, tmp_path)
    assert calls == [(7, 2)]
    assert len(record.predictions) == 2

    calls.clear()
    _run(_runner(changed_options), _FakePipeline(calls=calls, version="v2"), case, tmp_path)
    assert calls == [(7, 2)]

    calls.clear()
    _run(_runner(changed_options), _FakePipeline(calls=calls, source=str(tmp_path / "model-b")), case, tmp_path)
    assert calls == [(7, 2)]


def test_infer_case_new_seed_runs_only_missing_seed(peptide, tmp_path: Path) -> None:
    case = _case(peptide("ALA"))
    first_calls: list[tuple[int | None, int | None]] = []
    _run(
        _runner(InferConfig(seeds=(7,), options={"num_samples": 1}, output=str(tmp_path))),
        _FakePipeline(calls=first_calls),
        case,
        tmp_path,
    )
    assert first_calls == [(7, 1)]

    second_calls: list[tuple[int | None, int | None]] = []
    record = _run(
        _runner(InferConfig(seeds=(7, 9), options={"num_samples": 1}, output=str(tmp_path))),
        _FakePipeline(calls=second_calls),
        case,
        tmp_path,
    )
    assert second_calls == [(9, 1)]
    assert [(row.seed, row.rank) for row in record.predictions] == [("9", 1), ("7", 2)]


def test_infer_case_resume_disabled_recomputes_all_seeds(peptide, tmp_path: Path) -> None:
    case = _case(peptide("ALA"))
    first_calls: list[tuple[int | None, int | None]] = []
    _run(
        _runner(InferConfig(seeds=(7, 9), options={"num_samples": 1}, output=str(tmp_path))),
        _FakePipeline(calls=first_calls),
        case,
        tmp_path,
    )
    assert first_calls == [(7, 1), (9, 1)]

    replay_calls: list[tuple[int | None, int | None]] = []
    record = _run(
        _runner(InferConfig(seeds=(7, 9), options={"num_samples": 1}, output=str(tmp_path), resume=False)),
        _FakePipeline(calls=replay_calls),
        case,
        tmp_path,
    )
    assert replay_calls == [(7, 1), (9, 1)]
    assert len(record.predictions) == 2


def test_infer_case_evaluation_path_without_output_does_not_read_state(peptide, tmp_path: Path) -> None:
    case = _case(peptide("ALA"))
    infer = InferConfig(seeds=(7,), options={"num_samples": 1}, output=str(tmp_path))
    runner = _runner(infer)
    calls: list[tuple[int | None, int | None]] = []
    result = _run(runner, _FakePipeline(calls=calls), case, tmp_path)
    assert result.predictions

    online_calls: list[tuple[int | None, int | None]] = []
    online = Runner._infer_case(
        runner,
        _FakePipeline(calls=online_calls),
        case,
        output_dir=None,
        allow_incomplete=False,
    )
    assert online_calls == [(7, 1)]
    assert online.predictions == ()
    assert set(online.results) == {7}
