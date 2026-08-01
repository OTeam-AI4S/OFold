# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""FoldBench inputs and checkpoint selection."""

import pytest

from ofold.runners.dataset import StructureRecord
from ofold.runners.foldbench import load_case, summarize_cases


def test_unobserved_input(local_ccd):
    record = StructureRecord(0, "complex", "unused.cif", templates="unused.safetensors")
    chains = [
        {"proteinChain": {"sequence": "AGS", "id": ["A", "B"]}},
        {"ligand": {"ligand": "CCD_ACT", "id": ["L"]}},
    ]
    case = load_case(record, chains, allow_incomplete=False)
    assert not case.structure.coordinate_mask.any()
    system = case.structure.system
    assert system.text("instance", system.instance_symbol).tolist() == ["A", "B", "L"]
    assert system.text("component", system.component_symbol).tolist() == ["ALA", "GLY", "SER"] * 2 + ["ACT"]


def test_target_weighted_lddt():
    rows = [
        ("monomer_protein", {"lddt": 0.0}),
        ("monomer_protein", {"lddt": 0.4}),
        ("monomer_rna", {"lddt": None}),
        ("interface_protein_dna", {"interface_lddt": 0.6}),
        ("interface_protein_ligand", {"lddt_pli": 0.8, "lddt_lp": 0.1}),
    ]
    targets = [
        {
            "case_id": "a",
            "target_type": kind,
            "reference_available": True,
            "top1": scores,
            "best": {},
            "top1_plus_clash": None,
            "best_plus_clash": {},
        }
        for kind, scores in rows
    ]
    report = summarize_cases([{"case_id": "a", "status": "partial", "assembly_lddt": {}, "targets": targets}])
    assert report["scored_targets"] == 4
    assert report["composite_lddt"] == pytest.approx(0.45)
