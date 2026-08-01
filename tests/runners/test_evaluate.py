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

r"""Behavior of ofold.runners.evaluate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ofold.chemistry.construction import Molecule, PolymerSequence, Recipe, RecipeBond, build_system
from ofold.chemistry.smiles import read_smiles
from ofold.data.molecular import AtomSite, BondKind, MolecularSystem
from ofold.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofold.io import save_structure
from ofold.results import FoldPrediction, FoldResult, Score
from ofold.runners.dataset import resolve_records
from ofold.runners.evaluate import (
    evaluate_case_candidates,
    extract_record_candidates,
    index_saved_predictions,
    score_structure_pair,
    summarize_case_evaluations,
)
from ofold.runners.infer import InferenceRecord, write_case_predictions


def shift_structure(structure: Structure, delta: float) -> Structure:
    r"""Perturb coordinates with deterministic Gaussian noise when ``delta > 0``."""
    if delta == 0.0:
        return structure
    noise = np.random.default_rng(42).normal(loc=0.0, scale=delta, size=structure.coordinates.shape)
    shifted, _ = replace_coordinates(
        structure,
        np.arange(len(structure.coordinates)),
        structure.coordinates + noise,
        scope=structure.coordinate_mask,
        evidence=CoordinateEvidence.PREDICTED,
    )
    return shifted


@pytest.fixture
def ligand_complex(library):
    r"""A fixed two-residue pocket around a four-heavy-atom ligand, optionally including a zinc ion."""

    def build(code: str, smiles: str | None = None, *, zinc_shift: float | None = None) -> Structure:
        receptor = PolymerSequence("polypeptide(L)", ("GLY", "GLY"))
        entities: dict = {"P": receptor, "L": Molecule((code,))}
        instances = {"A": "P", "B": "L"}
        components = {} if smiles is None else {code: read_smiles(smiles, component_id=code).component}
        if zinc_shift is not None:
            entities["Z"] = Molecule(("ZN",))
            instances["Z"] = "Z"
        system, _, _ = build_system(Recipe(entities, instances), library, components)
        sites = [AtomSite("A", 0, name) for name in ("N", "CA", "C")] + [AtomSite("A", 1, "CA")]
        ligand_start = system.component_atom_ptr[system.instance_component_ptr[1]]
        ligand_atoms = np.flatnonzero(system.atomic_number[ligand_start:] > 1) + ligand_start
        atoms = np.concatenate((system.atom_index(sites), ligand_atoms))
        coords: list[list[float]] = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [2, 1, 0],
            [0, 0, 2],
            [1, 0, 2],
            [1, 1, 2],
            [2, 1, 2],
        ]
        if zinc_shift is not None:
            coords.append([0, 0, 3 + zinc_shift])
        return replace_coordinates(
            Structure.unobserved(system),
            atoms,
            np.asarray(coords, dtype=np.float64),
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )[0]

    return build


class TestScoreStructurePair:
    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("C[C@H](O)F", "C[C@@H](O)F"),
            ("C[C@H](O)F", "CC(O)F"),
            ("F/C=C/F", r"F/C=C\F"),
            ("CC(=O)[O-]", "CC(=O)O"),
        ],
    )
    def test_incompatible_ligands(self, ligand_complex, first: str, second: str) -> None:
        reference = ligand_complex("ONE", first)
        predicted = ligand_complex("TWO", second)
        scores = score_structure_pair(predicted, reference, ("ligand_rmsd", "lddt_pli"))
        assert all(np.isnan(value) for value in scores.values())

    def test_renamed_ligand_requires_topology(self, ligand_complex) -> None:
        reference = ligand_complex("ONE", "C[C@H](O)F")
        predicted = ligand_complex("TWO", "C[C@H](O)F")
        assert score_structure_pair(predicted, reference, ("lddt_pli",))["lddt_pli"] == pytest.approx(1.0)
        arrays = predicted.system.build()
        arrays.columns["component_topology_complete"][-1] = False
        partial = Structure.from_arrays(MolecularSystem.from_arrays(arrays), predicted.build())
        assert np.isnan(score_structure_pair(partial, reference, ("lddt_pli",))["lddt_pli"])

    def test_complex_and_ligand(self, peptide) -> None:
        base = peptide("ALA", "GLY", "SER", "LYS", copies=2, ligands=("ACT",))
        sys = base.system
        coords = base.coordinates.copy()
        a_start, a_stop = sys.component_atom_ptr[sys.instance_component_ptr[:2]]
        b_start, b_stop = sys.component_atom_ptr[sys.instance_component_ptr[1:3]]
        c_start, c_stop = sys.component_atom_ptr[sys.instance_component_ptr[2:4]]
        coords[b_start:b_stop] = coords[a_start:a_stop] + np.array([0.0, 3.8, 0.0])
        coords[c_start:c_stop] = coords[c_start:c_stop] - coords[c_start] + coords[a_start] + np.array([2.0, 0.0, 2.2])
        reference, _ = replace_coordinates(
            base,
            np.arange(len(coords)),
            coords,
            scope=base.coordinate_mask,
            evidence=CoordinateEvidence.OBSERVED,
        )

        metrics = (
            "lddt",
            "lddt_anchor",
            "lddt_ca",
            "rmsd",
            "rmsd_anchor",
            "rmsd_ca",
            "tm_score",
            "gdt_ts",
            "interchain_lddt",
            "dockq",
            "fnat",
            "clash_count",
            "ligand_rmsd",
            "lddt_pli",
            "lddt_lp",
            "sequence_recovery",
        )
        identical = score_structure_pair(reference, reference, metrics)
        for zero_metric in ("rmsd", "rmsd_anchor", "rmsd_ca", "clash_count", "ligand_rmsd"):
            assert identical[zero_metric] == pytest.approx(0.0, abs=1e-6)
        for unit_metric in set(metrics) - {"rmsd", "rmsd_anchor", "rmsd_ca", "clash_count", "ligand_rmsd"}:
            assert identical[unit_metric] == pytest.approx(1.0)

        degraded = score_structure_pair(shift_structure(reference, 0.6), reference, metrics)
        assert 0.0 < degraded["rmsd"] < 2.0
        assert degraded["lddt"] < 1.0
        assert degraded["ligand_rmsd"] > 0.0

    def test_rmsd_resolves_symmetry(self, library) -> None:
        sequence = PolymerSequence("polydeoxyribonucleotide", ("DA", "DA"))
        system, _, _ = build_system(Recipe({"D": sequence}, {"A": "D"}), library)
        sites = [AtomSite("A", 0, name) for name in ("C3'", "C4'", "C5'")]
        sites.extend((AtomSite("A", 1, "OP1"), AtomSite("A", 1, "OP2")))
        atoms = system.atom_index(sites)
        coords = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [5, 0, 0]], dtype=np.float64)
        scope = np.ones(len(system.atom_symbol), dtype=bool)
        reference, _ = replace_coordinates(
            Structure.unobserved(system), atoms, coords, scope=scope, evidence=CoordinateEvidence.OBSERVED
        )
        coords[[3, 4]] = coords[[4, 3]]
        prediction, _ = replace_coordinates(
            reference, atoms, coords, scope=scope, evidence=CoordinateEvidence.PREDICTED
        )
        assert score_structure_pair(prediction, reference, ("rmsd",))["rmsd"] == pytest.approx(0.0, abs=1e-6)

    def test_clashes_exclude_bonds(self, library) -> None:
        sequence = PolymerSequence("polypeptide(L)", ("CYS",))
        sulfurs = (AtomSite("A", 0, "SG"), AtomSite("B", 0, "SG"))
        bond = RecipeBond(*sulfurs, order=1, kind=BondKind.COVALENT, leaving=(("HG",), ("HG",)))
        system, _, _ = build_system(Recipe({"P": sequence}, {"A": "P", "B": "P"}, (bond,)), library)
        atoms = system.atom_index([*sulfurs, AtomSite("A", 0, "CB"), AtomSite("B", 0, "CB")])
        coords = np.array([[0, 0, 0], [1, 0, 0], [0, 5, 0], [1, 5, 0]], dtype=np.float64)
        structure, _ = replace_coordinates(
            Structure.unobserved(system),
            atoms,
            coords,
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        assert score_structure_pair(structure, structure, ("clash_count",)) == {"clash_count": 1.0}


class TestEvaluate:
    def test_per_ligand_scores(self, ligand_complex) -> None:
        reference = ligand_complex("ACT", zinc_shift=0.0)
        predicted = ligand_complex("SMIL1", "C(=O)([O-])C", zinc_shift=2.0)
        metrics = ("ligand_rmsd", "lddt_pli", "lddt_lp")
        case = evaluate_case_candidates(
            case_index=0,
            case_id="complex",
            reference_path="reference.cif",
            reference=reference,
            candidates=[("0", "0", None, predicted)],
            metrics=metrics,
            device=torch.device("cpu"),
        )
        rows = case.to_dict()["candidates"][0]["ligands"]
        assert [(row["reference"], row["components"]) for row in rows] == [("B", ["ACT"]), ("Z", ["ZN"])]
        assert rows[0]["predicted"] == {"ligand_rmsd": "B", "lddt_pli": "B"}
        assert rows[0]["metrics"] == pytest.approx({"ligand_rmsd": 0.0, "lddt_pli": 1.0, "lddt_lp": 1.0}, abs=1e-6)
        assert rows[1]["metrics"]["ligand_rmsd"] == pytest.approx(2.0)
        for key in metrics:
            assert case.top1[key] == pytest.approx(np.mean([row["metrics"][key] for row in rows]))

    def test_candidate_ranking_and_summary(self, peptide) -> None:
        reference = peptide("ALA", "GLY", "SER", "LYS")
        record = InferenceRecord(
            index=0,
            case_id="case-1",
            structure_path="case-1.safetensors",
            results={
                7: FoldResult(
                    predictions=(
                        FoldPrediction(
                            structure=shift_structure(reference, 0.75),
                            scores={"ranking_score": Score(0.9, preferred="higher")},
                        ),
                        FoldPrediction(
                            structure=reference,
                            scores={"ranking_score": Score(0.7, preferred="higher")},
                        ),
                    )
                )
            },
        )
        candidates = extract_record_candidates(record)
        evaluated = evaluate_case_candidates(
            case_index=0,
            case_id="case-1",
            reference_path="case-1.safetensors",
            reference=reference,
            candidates=candidates,
            metrics=("lddt", "rmsd", "tm_score"),
            device=torch.device("cpu"),
        )
        flat, report = summarize_case_evaluations([evaluated], ("lddt", "rmsd", "tm_score"))
        assert flat["rmsd"] > 0.1
        assert flat["best_rmsd"] == pytest.approx(0.0, abs=1e-6)
        assert report["summary"]["best"]["lddt"]["mean"] == pytest.approx(1.0)
        assert report["summary"]["best"]["tm_score"]["mean"] == pytest.approx(1.0)

    @pytest.mark.parametrize("name", ["ranking_score", "confidence_score"])
    def test_lower_fold_score(self, peptide, tmp_path: Path, name: str) -> None:
        reference = peptide("ALA", "GLY")
        result = FoldResult(
            tuple(FoldPrediction(reference, {name: Score(v, preferred="lower")}) for v in (0.875, 0.125))
        )
        record = InferenceRecord(0, "case", "reference.cif", {7: result})
        online = extract_record_candidates(record)
        saved = write_case_predictions(record.results, case_id="case", case_index=0, output_dir=tmp_path)
        assert [item[2] for item in online] == [item.ranking_score for item in saved] == [-0.875, -0.125]
        assert result.best_by(name) is result.predictions[1]

    @pytest.mark.parametrize(
        "other",
        [
            Score(0.1),
            Score(0.1, preferred="lower"),
            Score(0.1, preferred="higher", unit="percent"),
            Score(0.1, preferred="higher", scope=frozenset({"A"})),
            Score(float("nan"), preferred="higher"),
        ],
        ids=["unspecified", "direction", "unit", "scope", "undefined"],
    )
    def test_common_score_across_seeds(self, peptide, tmp_path: Path, other: Score) -> None:
        structure = peptide("ALA", "GLY")
        record = InferenceRecord(
            0,
            "case",
            "reference.cif",
            {
                seed: FoldResult(
                    (
                        FoldPrediction(
                            structure, {"ranking_score": score, "mean_plddt": Score(plddt, preferred="higher")}
                        ),
                    )
                )
                for seed, score, plddt in ((7, Score(0.9, preferred="higher"), 95.0), (9, other, 70.0))
            },
        )
        online = extract_record_candidates(record)
        saved = write_case_predictions(record.results, case_id="case", case_index=0, output_dir=tmp_path)
        assert [row[2] for row in online] == [p.ranking_score for p in saved] == [95.0, 70.0]

    @pytest.mark.parametrize("count", [1, 2], ids=["single", "multiple"])
    def test_unranked_candidates(self, peptide, count: int) -> None:
        structure = peptide("ALA", "GLY")
        result = FoldResult(
            (
                FoldPrediction(structure),
                FoldPrediction(shift_structure(structure, 0.7), {"ranking_score": Score(0.5, preferred="higher")}),
            )[:count]
        )
        candidates = extract_record_candidates(InferenceRecord(0, "case", "reference.cif", {7: result}))
        assert [row[2] for row in candidates] == [None] * count
        report = evaluate_case_candidates(
            case_index=0,
            case_id="case",
            reference_path="reference.cif",
            reference=structure,
            candidates=candidates,
            metrics=("lddt",),
            device=torch.device("cpu"),
        )
        assert len(report.candidates) == count
        assert report.best["lddt"] == 1.0
        assert report.top1["lddt"] == (1.0 if count == 1 else None)

    def test_saved_predictions_index(self, tmp_path: Path, peptide) -> None:
        case_path = tmp_path / "case.safetensors"
        save_structure(peptide("ALA", "GLY"), case_path)
        cases_json = tmp_path / "cases.json"
        cases_json.write_text(json.dumps([{"name": "case-1", "structure": case_path.name}]), encoding="utf-8")

        records = resolve_records(cases_json)
        manifest_path = tmp_path / "predictions.jsonl"
        manifest_path.write_text(
            json.dumps({"case_id": "unused", "prediction_path": "missing.cif"})
            + "\n"
            + json.dumps({"case_id": "case-1", "seed": "7", "sample": "0", "prediction_path": case_path.name})
            + "\n",
            encoding="utf-8",
        )
        indexed = index_saved_predictions(tmp_path, records)
        assert indexed["case-1"] == [("7", "0", None, case_path.resolve())]

    def test_prediction_directory_ids(self, tmp_path: Path) -> None:
        cases = tmp_path / "cases.json"
        cases.write_text(json.dumps([{"name": name, "structure": "shared.cif"} for name in ("a", "b", "c")]))
        for name in ("a.pdb", "b.safetensors", "shared.cif"):
            (tmp_path / name).touch()
        indexed = index_saved_predictions(tmp_path, resolve_records(cases))
        assert {name: rows[0][3].name for name, rows in indexed.items()} == {"a": "a.pdb", "b": "b.safetensors"}
