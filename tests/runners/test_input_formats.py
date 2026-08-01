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

r"""Compatibility behavior for external AF3-family JSON and Boltz YAML inputs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ofold.data.molecular import AtomSite
from ofold.errors import InvalidRequestError
from ofold.msa import IndexedMsaLoader
from ofold.pipelines.constraints import ContactConstraint
from ofold.runners import dataset as dataset_module
from ofold.runners.dataset import InferenceDataset, StructureDataset, StructureRecord, resolve_records


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _identity(structure):
    return structure


def _pools(structure, *, msa):
    return msa


class TestProtenixFormats:
    @pytest.mark.usefixtures("local_ccd")
    def test_protenix_array_entities_and_msa(self, tmp_path: Path) -> None:
        directory = tmp_path / "cases"
        msa_dir = directory / "msa" / "1"
        msa_dir.mkdir(parents=True)
        (msa_dir / "pairing.a3m").write_text(">query\nAG\n>UniRef100_P1_9606/\nAA\n", encoding="utf-8")
        (msa_dir / "non_pairing.a3m").write_text(">query\nAG\n>A0\nGA\n", encoding="utf-8")
        payload = [
            {
                "name": "protenix_case",
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": "AG",
                            "count": 2,
                            "id": ["A", "B"],
                            "msa": {"precomputed_msa_dir": "msa/1", "pairing_db": "uniref100"},
                        }
                    },
                    {"dnaSequence": {"sequence": "AT", "count": 1, "id": ["C"]}},
                    {"rna": {"sequence": "AC", "count": 1}},
                    {"ligand": {"ligand": "CCD_ZN", "count": 2, "id": ["Z", "Y"]}},
                    {"ligand": {"ligand": "CCO", "count": 1}},
                ],
            },
            {
                "name": "protenix_without_msa",
                "sequences": [
                    {"proteinChain": {"sequence": "GA", "count": 1, "modifications": []}},
                    {"ion": {"ion": "ZN", "count": 1}},
                ],
                "modelSeeds": [],
                "covalent_bonds": [],
            },
        ]
        path = _write_json(directory / "inputs.json", payload)

        records = resolve_records(path)

        assert [record.name for record in records] == ["protenix_case", "protenix_without_msa"]
        first = records[0]
        assert first.structure_path == str(path)
        assert first.recipe is not None
        assert first.recipe["entities"] == [
            {"id": ["A", "B"], "protein": "AG"},
            {"id": ["C"], "dna": "AT"},
            {"id": "D", "rna": "AC"},
            {"id": ["Z", "Y"], "ccd": "ZN"},
            {"id": "E", "smiles": "CCO"},
        ]
        assert len(first.entity_msa) == 1
        assert first.entity_msa[0].entity_id == "1"
        assert first.entity_msa[0].directory == str(msa_dir)

        case = InferenceDataset(path)[0]
        assert case.name == "protenix_case"
        instances = case.structure.system.text("instance", case.structure.system.instance_symbol).tolist()
        assert instances == ["A", "B", "C", "D", "Z", "Y", "E"]
        assert case.msa is not None
        assert set(case.msa) == {"A", "B"}
        assert case.msa["A"].unpaired_sequences == ("AG", "AA", "GA")
        assert case.msa["A"].paired_sequences == ("AG", "AA")

        second = records[1]
        assert second.recipe is not None
        assert second.recipe["entities"] == [
            {"id": "A", "protein": "GA"},
            {"id": "B", "ccd": "ZN"},
        ]
        assert second.entity_msa == ()

    @pytest.mark.usefixtures("local_ccd")
    def test_protenix_count_generates_unique_ids(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "generated.json",
            {
                "name": "generated",
                "sequences": [
                    {"proteinChain": {"sequence": "AG", "count": 2}},
                    {"ligand": {"ligand": "CCD_ZN", "count": 2}},
                    {"ligand": {"ligand": "CCO", "count": 1, "id": "E"}},
                ],
            },
        )
        record = resolve_records(path)[0]
        assert record.recipe is not None
        assert record.recipe["entities"] == [
            {"id": ["A", "B"], "protein": "AG"},
            {"id": ["C", "D"], "ccd": "ZN"},
            {"id": "E", "smiles": "CCO"},
        ]

    @pytest.mark.usefixtures("local_ccd")
    def test_protenix_paths_in_json_are_relative_to_input(self, tmp_path: Path) -> None:
        directory = tmp_path / "nested"
        directory.mkdir()
        (directory / "pairing.a3m").write_text(">query\nAG\n>hit\nAA\n", encoding="utf-8")
        (directory / "other.a3m").write_text(">query\nAG\n>hit2\nGA\n", encoding="utf-8")
        path = _write_json(
            directory / "case.json",
            {
                "name": "paths",
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": "AG",
                            "count": 1,
                            "pairedMsaPath": "pairing.a3m",
                            "unpairedMsaPath": "other.a3m",
                        }
                    }
                ],
            },
        )
        case = InferenceDataset(path)[0]
        assert case.msa is not None
        assert case.msa["A"].paired_sequences == ("AG", "AA")
        assert case.msa["A"].unpaired_sequences == ("AG", "AA", "GA")

    @pytest.mark.usefixtures("local_ccd")
    def test_precomputed_msa_missing_directory_reports_field(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "missing.json",
            {
                "name": "missing_msa",
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": "AG",
                            "count": 1,
                            "msa": {"precomputed_msa_dir": "absent/msa"},
                        }
                    }
                ],
            },
        )
        records = resolve_records(path)
        assert records[0].entity_msa is not None
        with pytest.raises(FileNotFoundError, match="precomputed_msa_dir"):
            InferenceDataset(path)[0]

    @pytest.mark.usefixtures("local_ccd")
    def test_precomputed_msa_takes_precedence_over_search(self, tmp_path: Path, monkeypatch) -> None:
        msa_dir = tmp_path / "msa"
        msa_dir.mkdir()
        (msa_dir / "pairing.a3m").write_text(">query\nAG\n>hit\nAA\n", encoding="utf-8")
        (msa_dir / "non_pairing.a3m").write_text(">query\nAG\n", encoding="utf-8")
        path = _write_json(
            tmp_path / "search.json",
            {
                "name": "search",
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": "AG",
                            "count": 1,
                            "msa": {"precomputed_msa_dir": "msa"},
                        }
                    }
                ],
            },
        )
        seen: dict[str, Any] = {}

        def fake_search(structure, *, msa=None, templates=None, **kwargs):
            seen["msa"] = msa
            return SimpleNamespace(msa=msa, templates=templates)

        monkeypatch.setattr(dataset_module, "search_missing_evidence", fake_search)
        case = resolve_records(path)[0].load_input(search=True)
        assert case.msa is not None
        assert set(seen["msa"]) == {"A"}
        assert seen["msa"]["A"].unpaired_sequences == ("AG", "AA")


class TestAlphaFold3Formats:
    @pytest.mark.usefixtures("local_ccd")
    def test_af3_entities_inline_msa_and_loading(self, tmp_path: Path) -> None:
        payload = {
            "name": "af3_case",
            "modelSeeds": [],
            "sequences": [
                {
                    "protein": {
                        "id": ["A", "B"],
                        "sequence": "AG",
                        "modifications": [],
                        "unpairedMsa": ">query\nAG\n>hit\nAA\n",
                        "pairedMsa": ">query\nAG\n>paired\nGA\n",
                        "templates": [],
                    }
                },
                {"dna": {"id": "C", "sequence": "AT"}},
                {"rna": {"id": "D", "sequence": "AC"}},
                {"ligand": {"id": "L", "ccdCodes": ["ZN"]}},
                {"ligand": {"id": "M", "smiles": "CCO"}},
            ],
            "bondedAtomPairs": [],
            "userCCD": None,
        }
        path = _write_json(tmp_path / "af3.json", payload)
        record = resolve_records(path)[0]
        assert record.name == "af3_case"
        assert record.recipe is not None
        assert record.recipe["entities"] == [
            {"id": ["A", "B"], "protein": "AG"},
            {"id": "C", "dna": "AT"},
            {"id": "D", "rna": "AC"},
            {"id": "L", "ccd": "ZN"},
            {"id": "M", "smiles": "CCO"},
        ]
        case = InferenceDataset(path)[0]
        instances = case.structure.system.text("instance", case.structure.system.instance_symbol).tolist()
        assert instances == ["A", "B", "C", "D", "L", "M"]
        assert case.msa is not None
        assert set(case.msa) == {"A", "B"}
        assert case.msa["A"].unpaired_sequences == ("AG", "GA", "AA")
        assert case.msa["A"].paired_sequences == ("AG", "GA")

    @pytest.mark.usefixtures("local_ccd")
    def test_af3_paths_and_id_counts(self, tmp_path: Path) -> None:
        (tmp_path / "unpaired.a3m").write_text(">query\nAG\n>hit\nAA\n", encoding="utf-8")
        (tmp_path / "paired.a3m").write_text(">query\nAG\n>hit\nGA\n", encoding="utf-8")
        payload = [
            {
                "name": "af3_paths",
                "modelSeeds": [],
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": "AG",
                            "unpairedMsaPath": "unpaired.a3m",
                            "pairedMsaPath": "paired.a3m",
                        }
                    }
                ],
            },
            {
                "name": "af3_count",
                "modelSeeds": [],
                "sequences": [
                    {"protein": {"id": "A", "sequence": "AG", "count": 2}},
                    {"ligand": {"id": ["B", "C"], "ccd": "ZN"}},
                ],
            },
        ]
        path = _write_json(tmp_path / "af3_paths.json", payload)
        records = resolve_records(path)
        assert records[0].recipe == {"entities": [{"id": "A", "protein": "AG"}]}
        case = InferenceDataset(path)[0]
        assert case.msa is not None
        assert case.msa["A"].paired_sequences == ("AG", "GA")
        assert case.msa["A"].unpaired_sequences == ("AG", "GA", "AA")
        assert records[1].recipe == {
            "entities": [{"id": ["A", "A_2"], "protein": "AG"}, {"id": ["B", "C"], "ccd": "ZN"}]
        }

    @pytest.mark.usefixtures("local_ccd")
    def test_af3_empty_msa_strings_mean_single_sequence(self, tmp_path: Path, monkeypatch) -> None:
        payload = {
            "name": "af3_empty",
            "modelSeeds": [],
            "sequences": [
                {"protein": {"id": "A", "sequence": "AG", "unpairedMsa": "", "pairedMsa": ""}},
                {"protein": {"id": "B", "sequence": "GA", "unpairedMsa": ">query\nGA\n>hit\nGG\n", "pairedMsa": ""}},
                {"rna": {"id": "C", "sequence": "AC", "unpairedMsa": ""}},
            ],
        }
        path = _write_json(tmp_path / "af3_empty.json", payload)
        seen: dict[str, Any] = {}

        def fake_search(structure, *, msa=None, templates=None, **kwargs):
            seen["msa"] = msa
            return SimpleNamespace(msa=msa, templates=templates)

        monkeypatch.setattr(dataset_module, "search_missing_evidence", fake_search)

        case = resolve_records(path)[0].load_input(search=True)

        assert set(seen["msa"]) == {"A", "B", "C"}
        assert case.msa is not None
        assert case.msa["A"].unpaired_sequences == ("AG",)
        assert case.msa["A"].paired_sequences == ("AG",)
        assert case.msa["B"].unpaired_sequences == ("GA", "GG")
        assert case.msa["B"].paired_sequences == ("GA",)
        assert case.msa["C"].unpaired_sequences == ("AC",)

    @pytest.mark.usefixtures("local_ccd")
    def test_explicit_entity_msa_takes_precedence_over_index(self, tmp_path: Path) -> None:
        (tmp_path / "unpaired.a3m").write_text(">query\nAG\n>hit\nAA\n>hit2\nGG\n", encoding="utf-8")
        for name, query in (("first", "AG"), ("second", "GA")):
            entry = tmp_path / "index" / name
            entry.mkdir(parents=True)
            for part in ("pairing", "non_pairing"):
                (entry / f"{part}.a3m").write_text(f">query\n{query}\n>indexed\n{query[::-1]}\n", encoding="utf-8")
        payload = {
            "name": "af3_index",
            "modelSeeds": [],
            "sequences": [
                {"protein": {"id": "A", "sequence": "AG", "unpairedMsaPath": "unpaired.a3m"}},
                {"protein": {"id": "B", "sequence": "GA"}},
            ],
        }
        path = _write_json(tmp_path / "af3_index.json", payload)
        loader = IndexedMsaLoader({"AG": "first", "GA": "second"}, tmp_path / "index")

        case = resolve_records(path)[0].load_input(msa_loader=loader)

        assert case.msa is not None
        assert set(case.msa) == {"A", "B"}
        assert case.msa["A"].unpaired_sequences == ("AG", "AA", "GG")
        assert case.msa["B"].unpaired_sequences == ("GA", "AG")

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("modelSeeds", [1], "modelSeeds"),
            ("bondedAtomPairs", [[["A", 1, "CA"], ["A", 2, "CA"]]], "bondedAtomPairs"),
            ("userCCD", "data_test", "userCCD"),
        ],
    )
    def test_af3_unsupported_top_level_fields(self, tmp_path: Path, field, value, match) -> None:
        path = _write_json(
            tmp_path / "unsupported.json",
            {
                "name": "unsupported",
                "modelSeeds": [],
                "sequences": [{"protein": {"id": "A", "sequence": "AG"}}],
                field: value,
            },
        )
        with pytest.raises(ValueError, match=match):
            resolve_records(path)

    def test_af3_unsupported_entity_fields(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "templates.json",
            {
                "name": "unsupported_entity",
                "modelSeeds": [],
                "sequences": [{"protein": {"id": "A", "sequence": "AG", "templates": [{"mmcif": "data_test"}]}}],
            },
        )
        with pytest.raises(ValueError, match="templates"):
            resolve_records(path)


class TestOtherFormats:
    def test_protenix_unsupported_fields(self, tmp_path: Path) -> None:
        base = {
            "name": "protenix_unsupported",
            "sequences": [{"proteinChain": {"sequence": "AG", "count": 1}}],
        }
        cases = [
            (
                {**base, "covalent_bonds": [{"entity1": 1, "position1": 1, "atom1": "N", "entity2": 1}]},
                "covalent_bonds",
            ),
            (
                {
                    **base,
                    "sequences": [
                        {
                            "proteinChain": {
                                "sequence": "AG",
                                "count": 1,
                                "templatesPath": "templates.hhr",
                            }
                        }
                    ],
                },
                "templatesPath",
            ),
        ]
        for index, (payload, match) in enumerate(cases):
            path = _write_json(tmp_path / f"unsupported_{index}.json", payload)
            with pytest.raises(ValueError, match=match):
                resolve_records(path)

    def test_external_unknown_top_level_field(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "unknown.json",
            {
                "name": "unknown",
                "sequences": [{"protein": {"id": "A", "sequence": "AG"}}],
                "mystery": 1,
            },
        )
        with pytest.raises(ValueError, match="mystery"):
            resolve_records(path)

    def test_native_manifest_keeps_its_behavior(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "native.json",
            {"name": "native", "entities": [{"id": "A", "protein": "AG"}]},
        )
        records = resolve_records(path)
        assert records == [
            StructureRecord(
                index=0,
                name="native",
                structure_path=str(path),
                recipe={"entities": [{"id": "A", "protein": "AG"}]},
            )
        ]
        unknown = tmp_path / "native_unknown.jsonl"
        unknown.write_text(json.dumps({"mystery": 1}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="unknown dataset record key"):
            resolve_records(unknown)

    @pytest.mark.usefixtures("local_ccd")
    def test_boltz_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "boltz.yaml"
        path.write_text(
            """\
version: 1
sequences:
  - protein:
      id: A
      sequence: AG
  - dna:
      id: B
      sequence: AT
  - rna:
      id: C
      sequence: AC
  - ligand:
      id: L
      smiles: CCO
  - ccd:
      id: Z
      ccd: ZN
""",
            encoding="utf-8",
        )
        record = resolve_records(path)[0]
        assert record.name == "boltz"
        assert record.recipe == {
            "entities": [
                {"id": "A", "protein": "AG"},
                {"id": "B", "dna": "AT"},
                {"id": "C", "rna": "AC"},
                {"id": "L", "smiles": "CCO"},
                {"id": "Z", "ccd": "ZN"},
            ]
        }
        case = InferenceDataset(path)[0]
        instances = case.structure.system.text("instance", case.structure.system.instance_symbol).tolist()
        assert instances == ["A", "B", "C", "L", "Z"]

    @pytest.mark.usefixtures("local_ccd")
    def test_boltz_yaml_msa_path_and_empty(self, tmp_path: Path, monkeypatch) -> None:
        (tmp_path / "chain.a3m").write_text(">query\nAG\n>hit\nAA\n", encoding="utf-8")
        path = tmp_path / "boltz_msa.yaml"
        path.write_text(
            """\
version: 1
sequences:
  - protein:
      id: A
      sequence: AG
      msa: chain.a3m
  - protein:
      id: B
      sequence: GA
      msa: empty
""",
            encoding="utf-8",
        )
        seen: dict[str, Any] = {}

        def fake_search(structure, *, msa=None, templates=None, **kwargs):
            seen["msa"] = msa
            return SimpleNamespace(msa=msa, templates=templates)

        monkeypatch.setattr(dataset_module, "search_missing_evidence", fake_search)

        case = resolve_records(path)[0].load_input(search=True)

        assert set(seen["msa"]) == {"A", "B"}
        assert case.msa is not None
        assert case.msa["A"].unpaired_sequences == ("AG", "AA")
        assert case.msa["B"].unpaired_sequences == ("GA",)

    def test_boltz_yaml_constraints_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "boltz_constraint.yaml"
        path.write_text(
            """\
version: 1
sequences:
  - protein:
      id: A
      sequence: AG
constraints:
  - pocket:
      binder: A
      contacts: [[A, 1]]
""",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="constraints"):
            resolve_records(path)

    @pytest.mark.usefixtures("local_ccd")
    def test_structure_dataset_accepts_external_recipe(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "external.json",
            {
                "name": "external",
                "sequences": [{"proteinChain": {"sequence": "AG", "count": 1}}],
                "modelSeeds": [],
            },
        )
        value, index, structure_path = StructureDataset(path, _identity)[0]
        assert index == 0
        assert structure_path == str(path)
        assert value.system.text("entity", value.system.entity_symbol).tolist() == ["1"]

    @pytest.mark.usefixtures("local_ccd")
    def test_external_dataset_pools(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "external_msa.json",
            {
                "name": "external_msa",
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": "AG",
                            "unpairedMsa": ">query\nAG\n>hit\nAA\n",
                        }
                    }
                ],
                "modelSeeds": [],
            },
        )
        pools, _, _ = StructureDataset(path, _pools)[0]
        assert pools["A"].unpaired_sequences == ("AG", "AA")


class TestModifications:
    @pytest.mark.usefixtures("local_ccd")
    def test_protenix_protein_modification_maps_one_based_to_zero_based(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "mod_protein.json",
            {
                "name": "mod_protein",
                "modelSeeds": [],
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": "AG",
                            "count": 1,
                            "id": ["A"],
                            "modifications": [{"ptmPosition": 2, "ptmType": "CCD_MSE"}],
                        }
                    }
                ],
            },
        )
        record = resolve_records(path)[0]
        assert record.recipe == {
            "entities": [
                {
                    "id": ["A"],
                    "protein": "AG",
                    "modifications": [{"position": 1, "ccd": "MSE"}],
                }
            ]
        }
        case = InferenceDataset(path)[0]
        system = case.structure.system
        assert system.text("component", system.component_symbol).tolist() == ["ALA", "MSE"]

    @pytest.mark.usefixtures("local_ccd")
    def test_af3_protein_modification_maps_to_native_recipe(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "mod_af3.json",
            {
                "name": "mod_af3",
                "modelSeeds": [],
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": "AG",
                            "modifications": [{"ptmType": "MSE", "ptmPosition": 1}],
                        }
                    }
                ],
            },
        )
        record = resolve_records(path)[0]
        assert record.recipe == {
            "entities": [
                {
                    "id": "A",
                    "protein": "AG",
                    "modifications": [{"position": 0, "ccd": "MSE"}],
                }
            ]
        }
        case = InferenceDataset(path)[0]
        system = case.structure.system
        assert system.text("component", system.component_symbol).tolist() == ["MSE", "GLY"]

    @pytest.mark.usefixtures("local_ccd")
    def test_protenix_nucleic_modifications(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "mod_nucleic.json",
            {
                "name": "mod_nucleic",
                "modelSeeds": [],
                "sequences": [
                    {
                        "dnaSequence": {
                            "sequence": "AT",
                            "count": 1,
                            "id": ["D"],
                            "modifications": [{"basePosition": 1, "modificationType": "CCD_DC"}],
                        }
                    },
                    {
                        "rnaSequence": {
                            "sequence": "AC",
                            "count": 1,
                            "id": ["R"],
                            "modifications": [{"basePosition": 2, "modificationType": "G"}],
                        }
                    },
                ],
            },
        )
        record = resolve_records(path)[0]
        assert record.recipe == {
            "entities": [
                {
                    "id": ["D"],
                    "dna": "AT",
                    "modifications": [{"position": 0, "ccd": "DC"}],
                },
                {
                    "id": ["R"],
                    "rna": "AC",
                    "modifications": [{"position": 1, "ccd": "G"}],
                },
            ]
        }
        case = InferenceDataset(path)[0]
        system = case.structure.system
        assert system.text("component", system.component_symbol).tolist() == ["DC", "DT", "A", "G"]

    @pytest.mark.usefixtures("local_ccd")
    def test_af3_nucleic_modifications(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "mod_af3_nucleic.json",
            {
                "name": "mod_af3_nucleic",
                "modelSeeds": [],
                "sequences": [
                    {
                        "dna": {
                            "id": "D",
                            "sequence": "AT",
                            "modifications": [{"modificationType": "DC", "basePosition": 1}],
                        }
                    }
                ],
            },
        )
        record = resolve_records(path)[0]
        assert record.recipe == {
            "entities": [
                {
                    "id": "D",
                    "dna": "AT",
                    "modifications": [{"position": 0, "ccd": "DC"}],
                }
            ]
        }
        case = InferenceDataset(path)[0]
        system = case.structure.system
        assert system.text("component", system.component_symbol).tolist() == ["DC", "DT"]

    @pytest.mark.parametrize(
        ("modifications", "match"),
        [
            ([{"ptmPosition": 3, "ptmType": "MSE"}], "out of range"),
            ([{"ptmPosition": 0, "ptmType": "MSE"}], "positive"),
            ([{"ptmPosition": True, "ptmType": "MSE"}], "positive"),
            ([{"ptmPosition": "1", "ptmType": "MSE"}], "positive"),
            (["bad"], "modification object"),
            ([{"position": 1, "ccd": "MSE"}], "invalid modification fields"),
            ([{"ptmPosition": 1}], "invalid modification fields"),
            ([{"ptmPosition": 1, "ptmType": ""}], "modification CCD"),
            (
                [{"ptmPosition": 1, "ptmType": "MSE"}, {"ptmPosition": 1, "ptmType": "MSE"}],
                "duplicate modification position",
            ),
            ("not-a-list", "must be a list"),
        ],
    )
    def test_invalid_protein_modifications(self, tmp_path: Path, modifications, match) -> None:
        path = _write_json(
            tmp_path / "bad_mod.json",
            {
                "name": "bad_mod",
                "modelSeeds": [],
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": "AG",
                            "count": 1,
                            "modifications": modifications,
                        }
                    }
                ],
            },
        )
        with pytest.raises(ValueError, match=match):
            resolve_records(path)

    def test_nucleic_modifications_use_base_position_and_modification_type(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "bad_nucleic_mod.json",
            {
                "name": "bad_nucleic_mod",
                "modelSeeds": [],
                "sequences": [
                    {
                        "rnaSequence": {
                            "sequence": "AC",
                            "count": 1,
                            "modifications": [{"ptmPosition": 1, "ptmType": "G"}],
                        }
                    }
                ],
            },
        )
        with pytest.raises(ValueError, match="basePosition"):
            resolve_records(path)

    def test_ligand_modifications_are_rejected(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "ligand_mod.json",
            {
                "name": "ligand_mod",
                "modelSeeds": [],
                "sequences": [
                    {
                        "ligand": {
                            "ligand": "CCD_ZN",
                            "modifications": [{"ptmPosition": 1, "ptmType": "MSE"}],
                        }
                    }
                ],
            },
        )
        with pytest.raises(ValueError, match="modifications are only supported"):
            resolve_records(path)


class TestExternalConstraints:
    @pytest.mark.usefixtures("local_ccd")
    def test_protenix_contact_constraint_loads_into_inference_case(self, tmp_path: Path) -> None:
        spec = {
            "contact": [
                {
                    "entity1": 1,
                    "copy1": 1,
                    "position1": 1,
                    "atom1": "CA",
                    "entity2": 2,
                    "copy2": 1,
                    "position2": 1,
                    "atom2": "ZN",
                    "min_distance": 2,
                    "max_distance": 6,
                }
            ]
        }
        path = _write_json(
            tmp_path / "contact.json",
            {
                "name": "contact_case",
                "modelSeeds": [],
                "sequences": [
                    {"proteinChain": {"sequence": "AG", "count": 1, "id": ["A"]}},
                    {"ligand": {"ligand": "CCD_ZN", "count": 1, "id": ["L"]}},
                ],
                "constraint": spec,
            },
        )
        record = resolve_records(path)[0]
        assert record.constraint == spec
        case = record.load_input()
        assert case.error is None
        assert case.constraints == (ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("L", 0, "ZN"), 2.0, 6.0, 1.0),)

    @pytest.mark.usefixtures("local_ccd")
    def test_constraints_alias_and_empty_or_missing_specs(self, tmp_path: Path) -> None:
        sequences = [
            {"protein": {"id": "A", "sequence": "AG"}},
            {"ligand": {"id": "L", "ccd": "ZN"}},
        ]
        contact = {
            "contact": [
                {
                    "entity1": 1,
                    "copy1": 1,
                    "position1": 1,
                    "atom1": "CA",
                    "entity2": 2,
                    "copy2": 1,
                    "position2": 1,
                    "atom2": "ZN",
                    "max_distance": 8,
                }
            ]
        }
        path = _write_json(
            tmp_path / "constraints.json",
            [
                {"name": "missing", "modelSeeds": [], "sequences": sequences},
                {"name": "empty", "modelSeeds": [], "sequences": sequences, "constraint": {}},
                {"name": "empty_contacts", "modelSeeds": [], "sequences": sequences, "constraints": {"contact": []}},
                {"name": "alias", "modelSeeds": [], "sequences": sequences, "constraints": contact},
            ],
        )
        records = resolve_records(path)
        missing = records[0].load_input()
        assert missing.constraints is None
        empty = records[1].load_input()
        assert records[1].constraint == {}
        assert empty.constraints == ()
        empty_contacts = records[2].load_input()
        assert empty_contacts.constraints == ()
        alias = records[3].load_input()
        assert alias.constraints == (ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("L", 0, "ZN"), 0.0, 8.0, 1.0),)

    @pytest.mark.usefixtures("local_ccd")
    def test_pocket_constraint_reports_field_and_allow_incomplete(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "pocket.json",
            {
                "name": "pocket_case",
                "modelSeeds": [],
                "sequences": [
                    {"proteinChain": {"sequence": "AG", "count": 1, "id": ["A"]}},
                    {"ligand": {"ligand": "CCD_ZN", "count": 1, "id": ["L"]}},
                ],
                "constraint": {
                    "pocket": {
                        "binder_chain": {"entity": 2, "copy": 1},
                        "contact_residues": [{"entity": 1, "copy": 1, "position": 1}],
                        "max_distance": 8,
                    }
                },
            },
        )
        record = resolve_records(path)[0]
        assert record.constraint is not None
        with pytest.raises(InvalidRequestError) as error:
            record.load_input()
        assert error.value.code == "value_invalid"
        assert "constraint.pocket" in str(error.value)
        incomplete = record.load_input(allow_incomplete=True)
        assert incomplete.structure is not None
        assert incomplete.constraints is None
        assert incomplete.error is not None
        assert "constraint.pocket" in incomplete.error

    @pytest.mark.usefixtures("local_ccd")
    def test_malformed_contact_allows_incomplete_case(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "malformed.json",
            {
                "name": "malformed_case",
                "modelSeeds": [],
                "sequences": [
                    {"protein": {"id": "A", "sequence": "AG"}},
                    {"ligand": {"id": "L", "ccd": "ZN"}},
                ],
                "constraint": {"contact": [{"entity1": 1}]},
            },
        )
        record = resolve_records(path)[0]
        with pytest.raises(InvalidRequestError) as error:
            record.load_input()
        assert error.value.code == "value_invalid"
        incomplete = record.load_input(allow_incomplete=True)
        assert incomplete.error is not None
        assert "missing required contact keys" in incomplete.error

    def test_non_mapping_or_list_constraint_is_rejected_at_resolve(self, tmp_path: Path) -> None:
        path = _write_json(
            tmp_path / "bad_constraint.json",
            {
                "name": "bad_constraint",
                "modelSeeds": [],
                "sequences": [{"protein": {"id": "A", "sequence": "AG"}}],
                "constraint": "not-a-spec",
            },
        )
        with pytest.raises(ValueError, match="constraint"):
            resolve_records(path)

    @pytest.mark.usefixtures("local_ccd")
    def test_native_manifest_inline_and_path_constraints(self, tmp_path: Path) -> None:
        (tmp_path / "constraints.json").write_text(
            json.dumps(
                {
                    "contacts": [
                        {
                            "first": ["A", 0, "CA"],
                            "second": ["L", 0, "ZN"],
                            "max_distance": 5,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        entities = [{"id": "A", "protein": "AG"}, {"id": "L", "ccd": "ZN"}]
        path = _write_json(
            tmp_path / "native_constraints.json",
            [
                {
                    "name": "inline",
                    "entities": entities,
                    "constraints": {
                        "contacts": [
                            {
                                "first": ["A", 0, "CA"],
                                "second": ["L", 0, "ZN"],
                                "max_distance": 6,
                            }
                        ]
                    },
                },
                {"name": "path", "entities": entities, "constraints": "constraints.json"},
            ],
        )
        records = resolve_records(path)
        inline = records[0].load_input()
        assert inline.constraints == (ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("L", 0, "ZN"), 0.0, 6.0, 1.0),)
        path_case = records[1].load_input()
        assert path_case.constraints == (
            ContactConstraint(AtomSite("A", 0, "CA"), AtomSite("L", 0, "ZN"), 0.0, 5.0, 1.0),
        )
