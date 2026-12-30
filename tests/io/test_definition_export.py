# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Strict definition export with supplied definitions and an explicit reread library."""

from __future__ import annotations

import pytest

from ofold.errors import UnsupportedError
from ofold.io import parse_source, read_structure
from ofold.io.cif import read_cif
from ofold.io.write import write_structure
from ofold.results import FoldPrediction, FoldResult
from ofold.runners.infer import write_case_predictions

from .test_write import ALANINE, AROMATIC


def _aromatic_alanine(library):
    text = ALANINE.replace("_struct_asym.id", f"_chem_comp.id ALA\n{AROMATIC}_struct_asym.id")
    return read_structure(parse_source(text, format="mmcif"), library=library)


def test_strict_write_keeps_supplied_definition_with_library(library, tmp_path):
    structure, report = _aromatic_alanine(library)
    path = tmp_path / "x.cif"
    written = write_structure(
        structure, path, definitions=report.definitions, library=library, require_definitions=True
    )
    assert "chem_comp_atom" in read_cif(path).block(0).categories
    assert "component_definition" not in {record.detail["family"] for record in written.records}


def test_strict_write_refuses_definition_library_cannot_supply(library, tmp_path):
    structure, _ = _aromatic_alanine(library)
    path = tmp_path / "x.cif"
    with pytest.raises(UnsupportedError) as caught:
        write_structure(structure, path, definitions=None, library=library, require_definitions=True)
    assert caught.value.code == "write_definition_missing"
    assert not path.exists()


def test_runner_export_keeps_supplied_definition(library, tmp_path):
    structure, report = _aromatic_alanine(library)
    saved = write_case_predictions(
        {None: FoldResult((FoldPrediction(structure),))},
        case_id="case",
        case_index=0,
        output_dir=tmp_path,
        definitions=report.definitions,
    )
    assert len(saved) == 1
    path = tmp_path / saved[0].prediction_path
    assert "chem_comp_atom" in read_cif(path).block(0).categories
