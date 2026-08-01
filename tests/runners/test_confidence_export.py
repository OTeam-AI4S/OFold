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

r"""Confidence, matrix, and ranked export behavior of ofold.runners.infer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ofold.data.molecular import AtomSite, ComponentRef
from ofold.data.structure import CoordinateEvidence, replace_coordinates
from ofold.io import save_structure
from ofold.io.cif import read_cif
from ofold.results import FoldPrediction, FoldResult, Metric, PairMetric, Score
from ofold.runners.dataset import InferenceDataset
from ofold.runners.infer import InferenceRecord, publish_inference_manifests, write_case_predictions


def _rich_prediction(peptide, *, scores: dict[str, Score] | None = None) -> FoldPrediction:
    pae = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    pde = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    contact_probs = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.float32)
    chain_pair = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float32)
    return FoldPrediction(
        structure=peptide("ALA", "GLY", copies=2),
        scores=(
            scores
            if scores is not None
            else {
                "ranking_score": Score(0.9, preferred="higher"),
                "plddt": Score(0.8, unit=None, preferred="higher"),
            }
        ),
        metrics={
            "chain_plddt": Metric(np.array([0.9, 0.8], dtype=np.float32), ("A", "B")),
            "chain_ptm": Metric(np.array([0.7, 0.6], dtype=np.float32), ("A", "B")),
            "plddt": Metric(
                np.array([0.9, 0.8], dtype=np.float32),
                (AtomSite("A", 0, "CA"), AtomSite("B", 0, "CA")),
            ),
        },
        pair_metrics={
            "pae": PairMetric(
                pae,
                (ComponentRef("A", 0), ComponentRef("B", 0)),
                (ComponentRef("A", 0), ComponentRef("B", 0)),
                unit="Å",
            ),
            "pde": PairMetric(
                pde,
                (AtomSite("A", 0, "CA"), AtomSite("B", 0, "CA")),
                (AtomSite("A", 0, "CA"), AtomSite("B", 0, "CA")),
                unit="Å",
            ),
            "contact_probs": PairMetric(
                contact_probs,
                (ComponentRef("A", 0), ComponentRef("B", 0)),
                (ComponentRef("A", 0), ComponentRef("B", 0)),
            ),
            "chain_pair_pae": PairMetric(chain_pair, ("A", "B"), ("A", "B"), unit="Å"),
        },
    )


@pytest.mark.usefixtures("local_ccd")
def test_default_confidence_summary_export(peptide, tmp_path: Path) -> None:
    prediction = _rich_prediction(peptide)
    saved = write_case_predictions({7: FoldResult((prediction,))}, case_id="case-1", case_index=3, output_dir=tmp_path)
    assert len(saved) == 1
    candidate = saved[0]
    assert candidate.rank == 1
    assert candidate.confidence_path == "structures/000003/7-0.confidence.json"
    assert candidate.matrices_path is None
    assert candidate.to_dict()["confidence_path"] == candidate.confidence_path
    assert "matrices_path" not in candidate.to_dict()
    assert not list(tmp_path.rglob("*.matrices.npz"))

    document = json.loads((tmp_path / candidate.confidence_path).read_text(encoding="utf-8"))
    assert (document["case_id"], document["seed"], document["sample"]) == ("case-1", "7", "0")
    assert document["rank"] == 1
    assert document["ranking_score"] == pytest.approx(0.9)
    assert document["scores"]["plddt"] == {"value": pytest.approx(0.8), "unit": None, "preferred": "higher"}

    chain = document["chain_confidence"]
    assert chain["axis"] == ["A", "B"]
    np.testing.assert_allclose(chain["metrics"]["chain_plddt"]["values"], [0.9, 0.8])
    assert chain["metrics"]["chain_plddt"]["unit"] is None
    assert chain["metrics"]["chain_ptm"]["values"] == pytest.approx([0.7, 0.6])

    chain_pair_confidence = document["chain_pair_confidence"]
    assert chain_pair_confidence["axis"] == ["A", "B"]
    np.testing.assert_allclose(chain_pair_confidence["metrics"]["chain_pair_pae"]["values"], [[0.0, 0.5], [0.5, 0.0]])
    assert chain_pair_confidence["metrics"]["chain_pair_pae"]["unit"] == "Å"

    assert document["metrics"]["plddt"] == {
        "axis": [
            {"instance": "A", "component": 0, "atom": "CA"},
            {"instance": "B", "component": 0, "atom": "CA"},
        ],
        "unit": None,
    }
    assert "values" not in document["metrics"]["plddt"]
    assert "matrices" not in document

    record = InferenceRecord(3, "case-1", "case.safetensors", {}, predictions=tuple(saved))
    rows = [
        json.loads(line)
        for line in publish_inference_manifests(tmp_path, [record]).read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["rank"] == 1
    assert rows[0]["confidence_path"] == candidate.confidence_path
    assert "matrices_path" not in rows[0]


@pytest.mark.usefixtures("local_ccd")
def test_full_confidence_and_matrix_export(peptide, tmp_path: Path) -> None:
    prediction = _rich_prediction(peptide)
    saved = write_case_predictions(
        {7: FoldResult((prediction,))},
        case_id="case-1",
        case_index=3,
        output_dir=tmp_path,
        save_full_confidence=True,
    )
    assert len(saved) == 1
    candidate = saved[0]
    assert candidate.matrices_path == "structures/000003/7-0.matrices.npz"
    document = json.loads((tmp_path / candidate.confidence_path).read_text(encoding="utf-8"))
    assert document["metrics"]["plddt"]["axis"] == [
        {"instance": "A", "component": 0, "atom": "CA"},
        {"instance": "B", "component": 0, "atom": "CA"},
    ]
    np.testing.assert_allclose(document["metrics"]["plddt"]["values"], [0.9, 0.8])
    np.testing.assert_allclose(document["metrics"]["chain_plddt"]["values"], [0.9, 0.8])

    matrices = document["matrices"]
    assert matrices["path"] == candidate.matrices_path
    assert set(matrices["metrics"]) == {"chain_pair_pae", "contact_probs", "pae", "pde"}
    assert matrices["metrics"]["pae"] == {
        "row_axis": [{"instance": "A", "component": 0}, {"instance": "B", "component": 0}],
        "column_axis": [{"instance": "A", "component": 0}, {"instance": "B", "component": 0}],
        "unit": "Å",
    }
    assert matrices["metrics"]["pde"]["row_axis"][0] == {"instance": "A", "component": 0, "atom": "CA"}

    with np.load(tmp_path / candidate.matrices_path) as arrays:
        assert set(arrays.files) == {
            "chain_pair_pae",
            "chain_plddt",
            "chain_ptm",
            "contact_probs",
            "pae",
            "pde",
            "plddt",
        }
        np.testing.assert_array_equal(arrays["pae"], np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32))
        np.testing.assert_array_equal(arrays["pde"], np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        np.testing.assert_array_equal(arrays["contact_probs"], np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.float32))
        np.testing.assert_array_equal(arrays["chain_pair_pae"], np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float32))
        assert arrays["pae"].flags.c_contiguous


@pytest.mark.usefixtures("local_ccd")
@pytest.mark.parametrize(
    ("flags", "expected_keys"),
    [
        ({"save_pae": True}, {"pae"}),
        ({"save_pde": True}, {"pde"}),
        ({"save_contact_probs": True}, {"contact_probs"}),
        ({"save_pae": True, "save_contact_probs": True}, {"pae", "contact_probs"}),
        (
            {"save_pae": True, "save_pde": True, "save_contact_probs": True},
            {"pae", "pde", "contact_probs"},
        ),
    ],
)
def test_selected_pair_matrix_export(peptide, tmp_path: Path, flags: dict[str, bool], expected_keys: set[str]) -> None:
    prediction = _rich_prediction(peptide)
    saved = write_case_predictions(
        {7: FoldResult((prediction,))},
        case_id="case-1",
        case_index=3,
        output_dir=tmp_path,
        **flags,
    )
    candidate = saved[0]
    assert candidate.matrices_path == "structures/000003/7-0.matrices.npz"
    with np.load(tmp_path / candidate.matrices_path) as arrays:
        assert set(arrays.files) == expected_keys
    document = json.loads((tmp_path / candidate.confidence_path).read_text(encoding="utf-8"))
    assert set(document["matrices"]["metrics"]) == expected_keys
    assert "values" not in document["metrics"]["plddt"]


@pytest.mark.usefixtures("local_ccd")
def test_no_save_confidence_can_still_write_matrices(peptide, tmp_path: Path) -> None:
    prediction = _rich_prediction(peptide)
    saved = write_case_predictions(
        {7: FoldResult((prediction,))},
        case_id="case-1",
        case_index=3,
        output_dir=tmp_path,
        save_confidence=False,
        save_pae=True,
    )
    candidate = saved[0]
    assert candidate.confidence_path is None
    assert candidate.matrices_path == "structures/000003/7-0.matrices.npz"
    assert not list(tmp_path.rglob("*.confidence.json"))
    with np.load(tmp_path / candidate.matrices_path) as arrays:
        assert set(arrays.files) == {"pae"}
    manifest = candidate.to_dict()
    assert "confidence_path" not in manifest
    assert manifest["matrices_path"] == candidate.matrices_path


@pytest.mark.usefixtures("local_ccd")
def test_no_save_confidence_without_matrices_writes_structure_only(peptide, tmp_path: Path) -> None:
    prediction = FoldPrediction(structure=peptide("ALA"))
    saved = write_case_predictions(
        {7: FoldResult((prediction,))},
        case_id="case-1",
        case_index=0,
        output_dir=tmp_path,
        save_confidence=False,
    )
    candidate = saved[0]
    assert candidate.confidence_path is None
    assert candidate.matrices_path is None
    assert (tmp_path / candidate.prediction_path).is_file()
    assert not list(tmp_path.rglob("*.confidence.json"))
    assert not list(tmp_path.rglob("*.matrices.npz"))


@pytest.mark.usefixtures("local_ccd")
def test_ranked_export_sorts_descending(peptide, tmp_path: Path) -> None:
    low = FoldPrediction(structure=peptide("ALA"), scores={"ranking_score": Score(0.2, preferred="higher")})
    high = FoldPrediction(structure=peptide("ALA"), scores={"ranking_score": Score(0.9, preferred="higher")})
    saved = write_case_predictions({7: FoldResult((low, high))}, case_id="case-1", case_index=0, output_dir=tmp_path)
    assert [row.sample for row in saved] == ["1", "0"]
    assert [row.rank for row in saved] == [1, 2]
    assert [row.prediction_path for row in saved] == [
        "structures/000000/7-1.cif",
        "structures/000000/7-0.cif",
    ]
    assert [row.ranking_score for row in saved] == pytest.approx([0.9, 0.2])
    for row in saved:
        assert (tmp_path / row.prediction_path).is_file()
        document = json.loads((tmp_path / row.confidence_path).read_text(encoding="utf-8"))
        assert document["rank"] == row.rank
        assert document["ranking_score"] == pytest.approx(row.ranking_score)

    record = InferenceRecord(0, "case-1", "case.safetensors", {}, predictions=tuple(saved))
    rows = [
        json.loads(line)
        for line in publish_inference_manifests(tmp_path, [record]).read_text(encoding="utf-8").splitlines()
    ]
    assert [(row["sample"], row["rank"]) for row in rows] == [("1", 1), ("0", 2)]


@pytest.mark.usefixtures("local_ccd")
def test_top_k_export_skips_non_top_candidates(peptide, tmp_path: Path) -> None:
    predictions = (
        FoldPrediction(structure=peptide("ALA"), scores={"ranking_score": Score(0.1, preferred="higher")}),
        FoldPrediction(structure=peptide("ALA"), scores={"ranking_score": Score(0.9, preferred="higher")}),
        FoldPrediction(structure=peptide("ALA"), scores={"ranking_score": Score(0.5, preferred="higher")}),
    )
    saved = write_case_predictions(
        {7: FoldResult(predictions)},
        case_id="case-1",
        case_index=0,
        output_dir=tmp_path,
        top_k=2,
    )
    assert [row.sample for row in saved] == ["1", "2"]
    assert [row.rank for row in saved] == [1, 2]
    candidate_dir = tmp_path / "structures" / "000000"
    assert sorted(path.name for path in candidate_dir.iterdir()) == [
        "7-1.cif",
        "7-1.confidence.json",
        "7-2.cif",
        "7-2.confidence.json",
    ]
    record = InferenceRecord(0, "case-1", "case.safetensors", {}, predictions=tuple(saved))
    rows = [
        json.loads(line)
        for line in publish_inference_manifests(tmp_path, [record]).read_text(encoding="utf-8").splitlines()
    ]
    assert [(row["sample"], row["rank"]) for row in rows] == [("1", 1), ("2", 2)]


@pytest.mark.usefixtures("local_ccd")
def test_rank_by_uses_preferred_direction_and_overrides_default(peptide, tmp_path: Path) -> None:
    predictions = (
        FoldPrediction(
            structure=peptide("ALA"),
            scores={
                "ranking_score": Score(0.1, preferred="higher"),
                "rmsd": Score(0.9, preferred="lower"),
                "quality": Score(0.2, preferred="higher"),
            },
        ),
        FoldPrediction(
            structure=peptide("ALA"),
            scores={
                "ranking_score": Score(0.9, preferred="higher"),
                "rmsd": Score(0.1, preferred="lower"),
                "quality": Score(0.8, preferred="higher"),
            },
        ),
    )
    lower_saved = write_case_predictions(
        {7: FoldResult(predictions)},
        case_id="case-1",
        case_index=0,
        output_dir=tmp_path / "lower",
        rank_by="rmsd",
    )
    assert [row.sample for row in lower_saved] == ["1", "0"]
    assert [row.rank for row in lower_saved] == [1, 2]
    assert [row.ranking_score for row in lower_saved] == pytest.approx([-0.1, -0.9])
    confidence = json.loads((tmp_path / "lower" / lower_saved[0].confidence_path).read_text(encoding="utf-8"))
    assert confidence["ranking_score"] == pytest.approx(-0.1)

    higher_saved = write_case_predictions(
        {7: FoldResult(predictions)},
        case_id="case-1",
        case_index=0,
        output_dir=tmp_path / "higher",
        rank_by="quality",
    )
    assert [row.sample for row in higher_saved] == ["1", "0"]
    assert [row.ranking_score for row in higher_saved] == pytest.approx([0.8, 0.2])

    default_saved = write_case_predictions(
        {7: FoldResult(predictions)},
        case_id="case-1",
        case_index=0,
        output_dir=tmp_path / "default",
    )
    assert [row.sample for row in default_saved] == ["1", "0"]
    assert [row.ranking_score for row in default_saved] == pytest.approx([0.9, 0.1])


@pytest.mark.usefixtures("local_ccd")
@pytest.mark.parametrize(
    ("scores", "message"),
    [
        ({}, "missing"),
        ({"bad": Score(float("nan"), preferred="higher")}, "finite"),
        ({"bad": Score(0.5, preferred=None)}, "preferred"),
        ({"bad": Score(0.5, preferred="higher", unit="Å")}, "unit"),
        ({"bad": Score(0.5, preferred="higher", scope=frozenset({"A"}))}, "scope"),
    ],
)
def test_rank_by_rejects_missing_or_incomparable_scores(
    peptide,
    tmp_path: Path,
    scores: dict[str, Score],
    message: str,
) -> None:
    first = FoldPrediction(structure=peptide("ALA"), scores=dict(scores))
    second = FoldPrediction(
        structure=peptide("ALA"),
        scores={"bad": Score(0.9, preferred="higher")} if "bad" in scores else {},
    )
    with pytest.raises(ValueError, match=message):
        write_case_predictions(
            {7: FoldResult((first, second))},
            case_id="case-1",
            case_index=0,
            output_dir=tmp_path,
            rank_by="bad",
        )
    assert not list(tmp_path.rglob("*.cif"))


@pytest.mark.usefixtures("local_ccd")
def test_rank_by_rejects_inconsistent_preferred(peptide, tmp_path: Path) -> None:
    predictions = (
        FoldPrediction(structure=peptide("ALA"), scores={"bad": Score(0.5, preferred="higher")}),
        FoldPrediction(structure=peptide("ALA"), scores={"bad": Score(0.5, preferred="lower")}),
    )
    with pytest.raises(ValueError, match="preferred"):
        write_case_predictions(
            {7: FoldResult(predictions)},
            case_id="case-1",
            case_index=0,
            output_dir=tmp_path,
            rank_by="bad",
        )


@pytest.mark.usefixtures("local_ccd")
def test_invalid_top_k_is_rejected_before_writing(peptide, tmp_path: Path) -> None:
    prediction = FoldPrediction(structure=peptide("ALA"))
    with pytest.raises(ValueError, match="positive integer"):
        write_case_predictions(
            {7: FoldResult((prediction,))},
            case_id="case-1",
            case_index=0,
            output_dir=tmp_path,
            top_k=0,
        )
    assert not list(tmp_path.rglob("*.cif"))


@pytest.mark.usefixtures("local_ccd")
def test_unranked_export_preserves_order_and_omits_rank(peptide, tmp_path: Path) -> None:
    predictions = (FoldPrediction(structure=peptide("ALA")), FoldPrediction(structure=peptide("ALA")))
    saved = write_case_predictions({7: FoldResult(predictions)}, case_id="case-1", case_index=0, output_dir=tmp_path)
    assert [row.sample for row in saved] == ["0", "1"]
    assert all(row.rank is None for row in saved)
    record = InferenceRecord(0, "case-1", "case.safetensors", {}, predictions=tuple(saved))
    rows = [
        json.loads(line)
        for line in publish_inference_manifests(tmp_path, [record]).read_text(encoding="utf-8").splitlines()
    ]
    assert [row["sample"] for row in rows] == ["0", "1"]
    assert all("rank" not in row for row in rows)
    for row in saved:
        document = json.loads((tmp_path / row.confidence_path).read_text(encoding="utf-8"))
        assert "rank" not in document
        assert "ranking_score" not in document
        assert row.matrices_path is None


@pytest.mark.usefixtures("local_ccd")
def test_failed_candidate_writes_no_confidence_or_matrices(tmp_path: Path, manifest) -> None:
    recipe = manifest({"name": "ligand", "entities": [{"id": "L", "smiles": "C[C@H](O)F"}]})
    native = tmp_path / "ligand.safetensors"
    save_structure(InferenceDataset(recipe)[0].structure, native)
    case = InferenceDataset(native)[0]
    prediction = FoldPrediction(
        case.structure,
        pair_metrics={"chain_pair_pae": PairMetric(np.array([[0.0]]), ("A",), ("A",))},
    )
    failures = []
    saved = write_case_predictions(
        {7: FoldResult((prediction,))},
        case_id=case.name,
        case_index=case.index,
        output_dir=tmp_path,
        definitions=case.definitions,
        failures=failures,
        save_full_confidence=True,
    )
    assert not saved
    assert failures
    assert not list(tmp_path.rglob("*.cif"))
    assert not list(tmp_path.rglob("*.confidence.json"))
    assert not list(tmp_path.rglob("*.matrices.npz"))


@pytest.mark.usefixtures("local_ccd")
def test_prediction_writes_plddt_as_b_factor(peptide, tmp_path: Path) -> None:
    observed = peptide("ALA", "MSE")
    n = len(observed.coordinates)
    every = np.ones(n, dtype=bool)
    structure = replace_coordinates(
        observed, np.arange(n), observed.coordinates, scope=every, evidence=CoordinateEvidence.PREDICTED
    )[0]
    system = structure.system
    owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
    names = system.text("atom", system.atom_symbol).tolist()
    sites = tuple(AtomSite(ref.instance, ref.component, name) for ref, name in zip(system.component_refs(owner), names))
    plddt = np.linspace(30.0, 95.0, n, dtype=np.float32)
    prediction = FoldPrediction(
        structure=structure,
        scores={"ranking_score": Score(0.9, preferred="higher")},
        metrics={"plddt": Metric(plddt[::-1], sites[::-1])},  # the axis order is the metric's, not the structure's
    )
    saved = write_case_predictions({7: FoldResult((prediction,))}, case_id="case-1", case_index=0, output_dir=tmp_path)
    atom_site = read_cif(tmp_path / saved[0].prediction_path).block(0).categories["atom_site"]
    assert (atom_site.floats("occupancy")[0] == 1.0).all()
    np.testing.assert_allclose(atom_site.floats("B_iso_or_equiv")[0], plddt, atol=0.005)
