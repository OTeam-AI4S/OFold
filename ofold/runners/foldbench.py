# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Full-cohort checkpoint selection with the FoldBench scorer."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from math import fsum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from danling.utils import RoundDict

from ..benchmarks.foldbench import INTERFACE_TYPES, LIGAND_TYPE, FoldBenchEvaluation, summarize_cohort
from ..chemistry import Molecule, PolymerSequence, Recipe, get_component, polymer_sequence
from ..chemistry.fragments import POLYMER_FAMILIES, cap_link, junction_ports
from ..data.molecular import MonomerType
from ..data.structure import Structure
from ..pipelines.input import resolve_structure_input
from .dataset import InferenceCase, StructureRecord
from .infer import InferenceShardSampler, publish_json

if TYPE_CHECKING:
    from .runner import Runner


@torch.no_grad()
def evaluate_foldbench(runner: Runner, split: str) -> RoundDict:
    r"""Predict from sequences and supplied MSAs, then score every target on its native assembly."""
    data = runner.config.data[split]
    infer = runner.config.infer
    output = Path(runner.workspace.dir) / "foldbench"
    evaluator = FoldBenchEvaluation(
        suite=Path(data.source).with_name("suite.json"),
        output=output,
        prediction_base=output,
        device=str(runner.device),
        samples=infer.options.num_samples,
        seeds=infer.seeds,
        workers=1,
        allow_incomplete=infer.allow_incomplete,
    )
    sequences = {entry["name"]: entry["sequences"] for entry in json.loads(Path(data.sequences).read_text())}
    records = runner.datasets[split].records
    indices = InferenceShardSampler(len(records), num_replicas=runner.world_size, rank=runner.rank)
    pipeline, restorations = runner._resolve_evaluation_pipeline()
    cases = []
    try:
        for index in indices:
            record = records[index]
            case = load_case(record, sequences[record.name], allow_incomplete=infer.allow_incomplete)
            result = runner._infer_case(pipeline, case, output_dir=None, allow_incomplete=infer.allow_incomplete)
            cases.append(evaluator.score_case(result))
    finally:
        for module, training in reversed(restorations):
            module.train(training)

    if runner.distributed:
        shards: list[list[dict]] = [[] for _ in range(runner.world_size)]
        dist.all_gather_object(shards, cases)
        cases = [case for shard in shards for case in shard]
    report = summarize_cases(cases)
    step = runner.train_state.global_step
    if runner.is_main_process:
        publish_json(output / f"step-{step}.json", dict(report, seeds=list(infer.seeds), **infer.options))
    result = RoundDict(
        {
            f"{kind}/{name}": score["value"]
            for kind, task in report["summary"].items()
            for name, score in task["top1"].items()
            if score["value"] is not None
        },
        expected_targets=report["expected_targets"],
        scored_targets=report["scored_targets"],
    )
    if report["composite_lddt"] is not None:
        result["composite_lddt"] = report["composite_lddt"]
    runner.write_result(result, split, step)
    return result


def load_case(record: StructureRecord, sequences: list[dict], *, allow_incomplete: bool) -> InferenceCase:
    r"""Use the zero-based entity IDs of the benchmark MSA pools and omit structural templates."""

    def build(path: str, **kwargs: Any) -> Structure:
        entities: dict[str, Molecule | PolymerSequence] = {}
        instances = {}
        for index, entry in enumerate(sequences):
            ((kind, chain),) = entry.items()
            key = f"E{index}"
            if kind == "ligand":
                entities[key] = Molecule(tuple(chain["ligand"].removeprefix("CCD_").split("_")))
            else:
                entities[key] = _polymer(kind, chain)
            instances.update(dict.fromkeys(chain["id"], key))
        return resolve_structure_input(Recipe(entities, instances))[0]

    return replace(record, templates=None).load_input(structure_loader=build, allow_incomplete=allow_incomplete)


def summarize_cases(cases: list[dict]) -> dict:
    r"""Weight each scored target equally across the nine tasks, including valid zero scores."""
    targets = [row for case in cases for row in case["targets"]]
    summary = summarize_cohort(targets, {case["case_id"]: case["assembly_lddt"] for case in cases})
    scores = []
    for kind, protocols in summary.items():
        metric = "lddt_pli" if kind == LIGAND_TYPE else "interface_lddt" if kind in INTERFACE_TYPES else "lddt"
        scores.append(protocols["top1"][metric])
    count = sum(score["n_scored"] for score in scores)
    total = fsum(score["value"] * score["n_scored"] for score in scores if score["n_scored"])
    return {
        "expected_cases": len(cases),
        "expected_targets": len(targets),
        "scored_targets": count,
        "composite_lddt": total / count if count else None,
        "case_status": dict(Counter(case["status"] for case in cases)),
        "summary": summary,
        "cases": cases,
    }


def _polymer(kind: str, chain: dict) -> PolymerSequence:
    monomers = {"proteinChain": MonomerType.PROTEIN, "rnaSequence": MonomerType.RNA, "dnaSequence": MonomerType.DNA}
    sequence = polymer_sequence(chain["sequence"], monomers[kind])
    if not chain.get("modifications"):
        return sequence
    components = list(sequence.components)
    position, code = ("ptmPosition", "ptmType") if kind == "proteinChain" else ("basePosition", "modificationType")
    for item in chain["modifications"]:
        components[item[position] - 1] = item[code].removeprefix("CCD_")
    family = POLYMER_FAMILIES[sequence.polymer_type]
    assert family is not None
    definitions = {code: get_component(code) for code in set(components)}
    linked = tuple(
        junction_ports(left, right, family) is not None or cap_link(left, right) is not None
        for left, right in pairwise(definitions[code] for code in components)
    )
    return replace(sequence, components=tuple(components), linked=linked)
