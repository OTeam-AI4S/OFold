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

r"""Behavior of the automatic-search orchestrator and its evidence precedence."""

from __future__ import annotations

from ofold.data.molecular import MonomerType
from ofold.msa import MSA
from ofold.search import _MergedMsaMapping, search_missing_evidence
from ofold.search.common import FastaRecord, build_msa, msa_to_a3m
from ofold.search.config import SearchConfig
from ofold.search.template import TemplateSearchResult


def make_pool(entity_id: str, query: str, hit: str) -> MSA:
    return build_msa(entity_id, query, unpaired=(FastaRecord("homolog", hit),))


class FakeProteinSearcher:
    def __init__(self, *, outputs: dict[str, MSA] | None = None) -> None:
        self.calls: list[dict[str, str]] = []
        self.outputs = outputs

    def search(self, queries: dict[str, str]) -> dict[str, MSA]:
        self.calls.append(dict(queries))
        if self.outputs is not None:
            return {entity: self.outputs[entity] for entity in queries if entity in self.outputs}
        return {
            entity: make_pool(entity, sequence, sequence[:-1] + ("G" if sequence[-1] != "G" else "C"))
            for entity, sequence in queries.items()
        }


class FakeNucleicSearcher:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, str], MonomerType]] = []

    def search(self, queries: dict[str, str], monomer: MonomerType) -> dict[str, MSA]:
        self.calls.append((dict(queries), monomer))
        return {
            entity: make_pool(entity, sequence, sequence[:-1] + ("G" if sequence[-1] != "G" else "C"))
            for entity, sequence in queries.items()
        }


class FakeTemplateSearcher:
    def __init__(self, templates: tuple[object, ...] = ()) -> None:
        self.calls: list[dict[str, object]] = []
        self.templates = templates

    def search(
        self,
        query_sequence: str,
        *,
        entity_id: str,
        monomer: MonomerType = MonomerType.PROTEIN,
        target_instance_id: str | None = None,
        msa_a3m: str | None = None,
    ) -> TemplateSearchResult:
        self.calls.append(
            {
                "query_sequence": query_sequence,
                "entity_id": entity_id,
                "monomer": monomer,
                "target_instance_id": target_instance_id,
                "msa_a3m": msa_a3m,
            }
        )
        return TemplateSearchResult(self.templates, ())  # type: ignore[arg-type]


class ExplodingSearcher:
    def search(self, *args, **kwargs):
        raise AssertionError("unexpected search")


class TestProteinAndNucleicMsaFallback:
    def test_protein_missing_msa_searches_entity_and_maps_all_instances(self, make_polymer) -> None:
        structure = make_polymer("protein", instances=("A", "B"))
        protein = FakeProteinSearcher()
        nucleic = FakeNucleicSearcher()
        evidence = search_missing_evidence(
            structure,
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=protein,
            nucleic_searcher=nucleic,
            include_templates=False,
        )

        assert protein.calls == [{"P": "AGKSPC"}]
        assert nucleic.calls == []
        assert evidence.msa_entities == ("P",)
        assert evidence.template_entities == ()
        assert evidence.templates is None
        assert evidence.msa is not None
        assert set(evidence.msa) == {"A", "B"}
        assert evidence.msa["A"].unpaired_sequences == ("AGKSPC", "AGKSPG")
        assert evidence.msa["A"] is evidence.msa["B"]

    def test_mixed_protein_rna_dna_groups(self, make_complex) -> None:
        structure = make_complex(
            {"P": "protein", "R": "rna", "D": "dna"},
            {"A": "P", "C": "R", "E": "D"},
        )
        protein = FakeProteinSearcher()
        nucleic = FakeNucleicSearcher()
        evidence = search_missing_evidence(
            structure,
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=protein,
            nucleic_searcher=nucleic,
            include_templates=False,
        )

        assert protein.calls == [{"P": "AGKSPC"}]
        assert nucleic.calls == [
            ({"R": "ACGUAC"}, MonomerType.RNA),
            ({"D": "ACGTAC"}, MonomerType.DNA),
        ]
        assert evidence.msa_entities == ("P", "R", "D")
        assert evidence.msa is not None
        assert set(evidence.msa) == {"A", "C", "E"}
        assert evidence.msa["C"].entity_id == "R"
        assert evidence.msa["E"].entity_id == "D"

    def test_min_chain_length_skips_short_entities(self, make_polymer) -> None:
        structure = make_polymer("protein", components=("ALA", "GLY", "LYS", "SER"))
        protein = FakeProteinSearcher()
        evidence = search_missing_evidence(
            structure,
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=protein,
            include_templates=False,
        )

        assert protein.calls == []
        assert evidence.msa is None
        assert evidence.msa_entities == ()

    def test_fully_covered_explicit_mapping_skips_search(self, make_polymer) -> None:
        structure = make_polymer("protein", instances=("A", "B"))
        explicit = make_pool("P", "AGKSPC", "AGKSPD")
        mapping = {"A": explicit, "B": explicit}
        protein = FakeProteinSearcher()
        evidence = search_missing_evidence(
            structure,
            msa=mapping,
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=protein,
            include_templates=False,
        )

        assert protein.calls == []
        assert evidence.msa is mapping
        assert evidence.msa_entities == ()

    def test_partially_covered_mapping_keeps_explicit_pool_and_fills_missing_instance(self, make_polymer) -> None:
        structure = make_polymer("protein", instances=("A", "B"))
        explicit = make_pool("P", "AGKSPC", "AGKSPD")
        mapping = {"A": explicit}
        protein = FakeProteinSearcher()
        evidence = search_missing_evidence(
            structure,
            msa=mapping,
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=protein,
            include_templates=False,
        )

        assert protein.calls == [{"P": "AGKSPC"}]
        assert evidence.msa_entities == ("P",)
        assert evidence.msa is not None
        assert evidence.msa["A"] is explicit
        assert evidence.msa["B"].unpaired_sequences == ("AGKSPC", "AGKSPG")
        assert list(evidence.msa) == ["A", "B"]

    def test_empty_search_result_leaves_existing_evidence(self, make_polymer) -> None:
        structure = make_polymer("protein")
        protein = FakeProteinSearcher(outputs={})
        evidence = search_missing_evidence(
            structure,
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=protein,
            include_templates=False,
        )
        assert protein.calls == [{"P": "AGKSPC"}]
        assert evidence.msa is None
        assert evidence.msa_entities == ()

    def test_disabled_search_short_circuits(self, make_polymer) -> None:
        structure = make_polymer("protein")
        explicit = make_pool("P", "AGKSPC", "AGKSPD")
        evidence = search_missing_evidence(
            structure,
            msa={"A": explicit},
            templates=(),
            config=SearchConfig(cache_dir="/tmp/ofold-test", enabled=False),
            protein_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            nucleic_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            template_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
        )
        assert evidence.msa == {"A": explicit}
        assert evidence.templates == ()
        assert evidence.msa_entities == () and evidence.template_entities == ()

        disabled_msa = search_missing_evidence(
            structure,
            config=SearchConfig(cache_dir="/tmp/ofold-test", msa=False),
            protein_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            include_templates=False,
        )
        assert disabled_msa.msa is None


class TestTemplateFallback:
    def test_template_search_uses_found_msa_and_searches_each_entity(self, make_complex) -> None:
        structure = make_complex(
            {"P": "protein", "R": "rna"},
            {"A": "P", "C": "R"},
        )
        pool = make_pool("P", "AGKSPC", "AGKSPD")
        template = object()
        searcher = FakeTemplateSearcher((template,))
        evidence = search_missing_evidence(
            structure,
            msa={"A": pool},
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            nucleic_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            template_searcher=searcher,  # type: ignore[arg-type]
            include_msa=False,
        )

        assert evidence.templates == (template, template)
        assert evidence.template_entities == ("P", "R")
        assert searcher.calls == [
            {
                "query_sequence": "AGKSPC",
                "entity_id": "P",
                "monomer": MonomerType.PROTEIN,
                "target_instance_id": None,
                "msa_a3m": msa_to_a3m(pool),
            },
            {
                "query_sequence": "ACGUAC",
                "entity_id": "R",
                "monomer": MonomerType.RNA,
                "target_instance_id": None,
                "msa_a3m": None,
            },
        ]

    def test_explicit_templates_take_precedence(self, make_polymer) -> None:
        structure = make_polymer("protein")
        template = object()
        searcher = FakeTemplateSearcher()
        evidence = search_missing_evidence(
            structure,
            templates=(template,),  # type: ignore[arg-type]
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            template_searcher=searcher,  # type: ignore[arg-type]
            include_msa=False,
        )
        assert evidence.templates == (template,)
        assert searcher.calls == []
        assert evidence.template_entities == ()

    def test_include_templates_false_skips_search_but_preserves_explicit(self, make_polymer) -> None:
        structure = make_polymer("protein")
        template = object()
        searcher = FakeTemplateSearcher()
        missing = search_missing_evidence(
            structure,
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            template_searcher=searcher,  # type: ignore[arg-type]
            include_msa=False,
            include_templates=False,
        )
        assert missing.templates is None
        assert searcher.calls == []

        explicit = search_missing_evidence(
            structure,
            templates=(template,),  # type: ignore[arg-type]
            config=SearchConfig(cache_dir="/tmp/ofold-test"),
            protein_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            template_searcher=searcher,  # type: ignore[arg-type]
            include_msa=False,
            include_templates=False,
        )
        assert explicit.templates == (template,)
        assert searcher.calls == []

    def test_disabled_template_search_returns_none(self, make_polymer) -> None:
        structure = make_polymer("protein")
        searcher = FakeTemplateSearcher()
        evidence = search_missing_evidence(
            structure,
            config=SearchConfig(cache_dir="/tmp/ofold-test", templates=False),
            protein_searcher=ExplodingSearcher(),  # type: ignore[arg-type]
            template_searcher=searcher,  # type: ignore[arg-type]
            include_msa=False,
        )
        assert evidence.templates is None
        assert searcher.calls == []

    def test_mapping_config_is_accepted(self, make_polymer) -> None:
        structure = make_polymer("protein")
        protein = FakeProteinSearcher()
        evidence = search_missing_evidence(
            structure,
            config={"cache_dir": "/tmp/ofold-test", "templates": False},
            protein_searcher=protein,  # type: ignore[arg-type]
        )
        assert protein.calls == [{"P": "AGKSPC"}]
        assert evidence.msa_entities == ("P",)
        assert evidence.templates is None


class TestMergedMsaMapping:
    def test_base_wins_and_iteration_is_unique(self) -> None:
        base_pool = make_pool("P", "AGKSPC", "AGKSPD")
        extra_pool = make_pool("P", "AGKSPC", "AGKSPG")
        merged = _MergedMsaMapping({"A": base_pool}, {"A": extra_pool, "B": extra_pool, "C": extra_pool})

        assert len(merged) == 3
        assert list(merged) == ["A", "B", "C"]
        assert merged["A"] is base_pool
        assert merged["B"] is extra_pool
        assert "A" in merged and "D" not in merged
        assert merged.get("D") is None
