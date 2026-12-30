# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Constraint satisfaction export alongside saved predictions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ofold.data.molecular import AtomSite
from ofold.pipelines.constraints import ContactConstraint
from ofold.results import FoldPrediction, FoldResult
from ofold.runners.infer import write_case_predictions


@pytest.mark.usefixtures("local_ccd")
def test_constraint_report_exported_per_candidate(peptide, tmp_path: Path) -> None:
    structure = peptide("ALA", "GLY")
    constraint = ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA"), 0.0, 100.0)
    saved = write_case_predictions(
        {7: FoldResult((FoldPrediction(structure),))},
        case_id="case",
        case_index=0,
        output_dir=tmp_path,
        constraints=(constraint,),
    )
    assert len(saved) == 1
    assert saved[0].constraint_path == "structures/000000/7-0.constraints.json"
    assert saved[0].to_dict()["constraint_path"] == saved[0].constraint_path
    report = json.loads((tmp_path / saved[0].constraint_path).read_text(encoding="utf-8"))
    assert report["summary"] == {"total": 1, "satisfied": 1, "violated": 0, "missing": 0}
    assert report["constraints"][0]["satisfied"] is True
