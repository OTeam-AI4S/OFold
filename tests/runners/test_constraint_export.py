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
