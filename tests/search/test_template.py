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

r"""Behavior of template hit parsing, filtering, processing and search."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from ofold.data.molecular import MonomerType
from ofold.errors import ContradictionError, UnsupportedError
from ofold.io import parse_source, read_structure
from ofold.search.common import stockholm_to_a3m
from ofold.search.config import DEFAULT_SEQRES_DATABASE, SearchConfig
from ofold.search.http import HttpResponse
from ofold.search.template import (
    TemplateHit,
    TemplateHitFilter,
    TemplateHitProcessor,
    TemplateSearcher,
    TemplateSkipError,
    _get_indices,
    get_pdb_id_and_chain,
    parse_hit_description,
    parse_hmmsearch_a3m,
)
from tests.search.conftest import FakeAligner, FakeTransport

FIXTURE_TEMPLATE = Path(__file__).resolve().parents[1] / "io" / "fixtures" / "template.cif"


def make_hit(
    name: str = "1abc_A",
    query: str = "AGKSPC",
    hit_sequence: str | None = None,
    *,
    sum_probs: float | None = None,
    aligned_cols: int | None = None,
) -> TemplateHit:
    hit_sequence = hit_sequence if hit_sequence is not None else query
    columns = aligned_cols
    if columns is None:
        columns = sum(1 for symbol in hit_sequence if symbol.isupper() and symbol != "-")
    return TemplateHit(
        index=1,
        name=name,
        aligned_cols=columns,
        sum_probs=sum_probs,
        query=query,
        hit_sequence=hit_sequence,
        indices_query=_get_indices(query, 0),
        indices_hit=_get_indices(hit_sequence, 0),
        metadata=None,
    )


class TestIndicesAndParsing:
    def test_get_indices(self) -> None:
        assert _get_indices("A-CdE", 0) == (0, -1, 1, 3)
        assert _get_indices("", 0) == ()
        assert _get_indices("A--bC", 5) == (5, -1, -1, 7)

    def test_hit_name(self) -> None:
        assert get_pdb_id_and_chain(make_hit("1ABC_A")) == ("1abc", "A")
        with pytest.raises(TemplateSkipError):
            get_pdb_id_and_chain(make_hit("bad"))

    def test_parse_hit_description(self) -> None:
        metadata = parse_hit_description(">1abc_A/10-20 mol:protein length:11  kinase")
        assert (
            metadata.pdb_id,
            metadata.chain,
            metadata.start,
            metadata.end,
            metadata.length,
            metadata.text,
            metadata.molecule,
        ) == (
            "1abc",
            "A",
            10,
            20,
            11,
            "kinase",
            "protein",
        )
        legacy = parse_hit_description("2abc_B protein length:8 legacy protein")
        assert (legacy.pdb_id, legacy.chain, legacy.start, legacy.end, legacy.length, legacy.text, legacy.molecule) == (
            "2abc",
            "B",
            1,
            8,
            8,
            "legacy protein",
            "protein",
        )
        no_range = parse_hit_description("4ffz_X mol:protein length:111  Envelope protein E")
        assert (no_range.start, no_range.end) == (1, 111)
        rna = parse_hit_description("5rna_A mol:rna length:6 transfer RNA")
        assert (rna.molecule, rna.text) == ("rna", "transfer RNA")
        dna = parse_hit_description("6dna_B mol:dna length:4")
        assert (dna.molecule, dna.text, dna.end) == ("dna", "", 4)
        annotated = parse_hit_description(">5b83_A/77-152 [subseq from] mol:protein length:304  tetra ubiquitin")
        assert (
            annotated.pdb_id,
            annotated.chain,
            annotated.start,
            annotated.end,
            annotated.length,
            annotated.text,
            annotated.molecule,
        ) == ("5b83", "A", 77, 152, 304, "tetra ubiquitin", "protein")

    def test_invalid_hit_description(self) -> None:
        with pytest.raises(ContradictionError) as error:
            parse_hit_description("not a description")
        assert error.value.code == "search_output_invalid"

    def test_parse_hmmsearch_a3m_filters_molecule_and_skips_query(self) -> None:
        a3m = (
            ">query\nAGKSPC\n"
            ">1abc_A/2-7 mol:protein length:6 desc\nAG-SPC\n"
            ">2abc_B mol:rna length:6 rna desc\nACGUAC\n"
            ">3abc_C protein length:6 legacy desc\nAGKSPC\n"
            ">4abc_D mol:dna length:6 dna desc\nACGTAC\n"
        )
        hits = parse_hmmsearch_a3m("AGKSPC", a3m)
        assert [hit.name for hit in hits] == ["1abc_A", "3abc_C"]
        first = hits[0]
        assert first.hit_sequence == "AG-SPC"
        assert first.aligned_cols == 5
        assert first.indices_query == (0, 1, 2, 3, 4, 5)
        assert first.indices_hit == (1, 2, -1, 3, 4, 5)
        assert first.metadata is not None and first.metadata.start == 2
        assert first.query_to_hit_mapping == {0: 1, 1: 2, 3: 3, 4: 4, 5: 5}

        rna_hits = parse_hmmsearch_a3m("AGKSPC", a3m, molecules=("rna",))
        assert [hit.name for hit in rna_hits] == ["2abc_B"]
        all_hits = parse_hmmsearch_a3m("AGKSPC", a3m, molecules=("protein", "rna", "dna"))
        assert len(all_hits) == 4

    def test_parse_hmmsearch_skip_first_false(self) -> None:
        a3m = ">1abc_A mol:protein length:6 desc\nAGKSPC\n"
        hits = parse_hmmsearch_a3m("AGKSPC", a3m, skip_first=False)
        assert len(hits) == 1

    def test_real_stockholm_fixtures_preserve_first_hit_and_skip_query(self) -> None:
        fixtures = Path(__file__).resolve().parent / "fixtures"
        hits_only = stockholm_to_a3m(
            (fixtures / "hmmsearch_real_hits.sto").read_text(encoding="utf-8"),
            remove_gaps=False,
            linewidth=60,
        )
        hits = parse_hmmsearch_a3m("ACDEFG", hits_only)
        assert [hit.name for hit in hits] == ["5b83_A", "1pga_A", "2abc_B"]
        assert hits[0].metadata is not None
        assert (
            hits[0].metadata.pdb_id,
            hits[0].metadata.chain,
            hits[0].metadata.start,
            hits[0].metadata.end,
            hits[0].metadata.length,
            hits[0].metadata.text,
        ) == ("5b83", "A", 77, 152, 304, "tetra ubiquitin")

        with_query = stockholm_to_a3m(
            (fixtures / "hmmsearch_real_with_query.sto").read_text(encoding="utf-8"),
            remove_gaps=False,
            linewidth=60,
        )
        hits = parse_hmmsearch_a3m("ACDEFG", with_query)
        assert [hit.name for hit in hits] == ["5b83_A", "1pga_A"]


class TestTemplateHitFilter:
    def filter(self, **kwargs):
        defaults = {
            "min_alignment_ratio": 0.1,
            "min_hit_length": 5,
            "max_subsequence_ratio": 0.95,
            "strict": False,
        }
        defaults.update(kwargs)
        return TemplateHitFilter(**defaults)

    def test_release_date_cutoff_and_strict(self) -> None:
        hit = make_hit("1abc_A")
        cutoff = datetime(2020, 1, 1)
        dates = {"1abc": datetime(2025, 1, 1)}
        result = self.filter(release_dates=dates).prefilter("AGKSPC", hit, cutoff)
        assert not result.valid and result.error is None and "failed prefilter" in result.warning
        strict = self.filter(release_dates=dates, strict=True).prefilter("AGKSPC", hit, cutoff)
        assert not strict.valid and strict.error is not None and strict.warning is None

        nonduplicate = make_hit("1abc_A", hit_sequence="AGKSPD")
        earlier = self.filter(release_dates={"1abc": datetime(2010, 1, 1)}).prefilter("AGKSPC", nonduplicate, cutoff)
        assert earlier.valid

    def test_unknown_date_when_table_configured(self) -> None:
        hit = make_hit("9xyz_A")
        result = self.filter(release_dates={"1abc": datetime(2010, 1, 1)}).prefilter("AGKSPC", hit, None)
        assert not result.valid and result.error == "9xyz date unknown."

    def test_empty_release_table_skips_date_cutoff(self) -> None:
        result = self.filter().prefilter("AGKSPC", make_hit("9xyz_A", hit_sequence="AGKSPD"), datetime(2000, 1, 1))
        assert result.valid

    def test_obsolete_remap_for_date_validation(self) -> None:
        hit = make_hit("1old_A", hit_sequence="AGKSPD")
        dates = {"1new": datetime(2010, 1, 1)}
        result = self.filter(release_dates=dates, obsolete_pdbs={"1old": "1new"}).prefilter("AGKSPC", hit, None)
        assert result.valid
        unknown = self.filter(release_dates=dates, obsolete_pdbs={"1old": "1miss"}).prefilter("AGKSPC", hit, None)
        assert not unknown.valid and unknown.error == "1miss date unknown."

    def test_alignment_ratio_and_length_are_warnings(self) -> None:
        query = "A" * 20
        low_alignment = make_hit("1abc_A", query=query, hit_sequence="A" * 19, aligned_cols=2)
        result = self.filter(strict=True).prefilter(query, low_alignment, None)
        assert not result.valid and result.warning and result.error is None

        short = make_hit("1abc_A", query="ACDEF", hit_sequence="ACDE", aligned_cols=4)
        result = self.filter(min_hit_length=10, strict=True).prefilter("ACDEF", short, None)
        assert not result.valid and result.warning and result.error is None

    def test_duplicate_sequence_and_strict(self) -> None:
        query = "A" * 20
        hit = make_hit("1abc_A", query=query, hit_sequence="A" * 19, aligned_cols=19)
        result = self.filter(max_subsequence_ratio=0.9).prefilter(query, hit, None)
        assert not result.valid and result.warning and "duplicate" in result.warning.lower()
        strict = self.filter(max_subsequence_ratio=0.9, strict=True).prefilter(query, hit, None)
        assert not strict.valid and strict.error and strict.warning is None
        valid = self.filter(max_subsequence_ratio=0.96).prefilter(query, hit, None)
        assert valid.valid

    def test_invalid_hit_name(self) -> None:
        result = self.filter().prefilter("AGKSPC", make_hit("bad"), None)
        assert not result.valid and result.error is not None and result.warning is None


class ProcessorFixture:
    def __init__(self, tmp_path, config, processor, library, encode_mmcif):
        self.tmp_path = tmp_path
        self.config = config
        self.processor = processor
        self.library = library
        self.encode_mmcif = encode_mmcif


@pytest.fixture
def processor_fixture(tmp_path, make_polymer, encode_mmcif, library):
    mmcif_dir = tmp_path / "mmcif"
    mmcif_dir.mkdir()
    structure = make_polymer("protein")
    data = encode_mmcif(structure, release_date="2020-01-02")
    (mmcif_dir / "1abc.cif").write_bytes(data)
    config = SearchConfig(cache_dir=str(tmp_path / "cache"))
    aligner = FakeAligner()
    processor = TemplateHitProcessor(
        config,
        transport=FakeTransport([]),
        aligner=aligner,
        library=library,
        mmcif_dir=mmcif_dir,
    )
    return {
        "dir": mmcif_dir,
        "structure": structure,
        "data": data,
        "config": config,
        "processor": processor,
        "aligner": aligner,
        "library": library,
        "encode_mmcif": encode_mmcif,
    }


class TestTemplateHitProcessor:
    def test_process_protein_template(self, processor_fixture) -> None:
        fixture = processor_fixture
        query = "AGKSPC"
        metadata = parse_hit_description("1abc_A mol:protein length:6 test")
        hit = TemplateHit(
            1,
            "1abc_A",
            6,
            None,
            query,
            query,
            tuple(range(6)),
            tuple(range(6)),
            metadata,
        )
        result = fixture["processor"].process(
            query,
            hit,
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
        )

        assert result.error is None and result.warning is None
        processed = result.processed
        assert processed is not None
        assert processed.chain_id == "A"
        assert set(processed.template.coordinates.chains) == {"A"}
        assert processed.template.alignments[0].target_entity_id == "P"
        assert processed.template.alignments[0].template_instance_id == "A"
        assert processed.template.alignments[0].residue_pairs == tuple((index, index) for index in range(6))
        assert processed.sequence_key == b"AGKSPC"
        assert processed.release_date == "2020-01-02"
        assert processed.hit.aligned_cols == 6
        assert processed.hit.hit_sequence == query
        assert processed.hit.indices_query == tuple(range(6))
        assert processed.hit.indices_hit == tuple(range(6))

    def test_process_rna_and_dna_templates(self, tmp_path, make_polymer, encode_mmcif, library) -> None:
        for kind, code, sequence, molecule, monomer in (
            ("rna", "2rna", "ACGUAC", "rna", MonomerType.RNA),
            ("dna", "3dna", "ACGTAC", "dna", MonomerType.DNA),
        ):
            structure = make_polymer(kind)
            data = encode_mmcif(structure, release_date="2020-01-02")
            mmcif_dir = tmp_path / f"mmcif-{kind}"
            mmcif_dir.mkdir()
            (mmcif_dir / f"{code}.cif").write_bytes(data)
            config = SearchConfig(cache_dir=str(tmp_path / f"cache-{kind}"))
            processor = TemplateHitProcessor(
                config,
                transport=FakeTransport([]),
                aligner=FakeAligner(),
                library=library,
                mmcif_dir=mmcif_dir,
            )
            metadata = parse_hit_description(f"{code}_A mol:{molecule} length:6 desc")
            hit = TemplateHit(1, f"{code}_A", 6, None, sequence, sequence, tuple(range(6)), tuple(range(6)), metadata)
            result = processor.process(
                sequence,
                hit,
                entity_id="X",
                target_instance_id="A",
                monomer=monomer,
            )
            assert result.error is None, result.error
            assert result.processed is not None
            assert result.processed.chain_id == "A"
            assert result.processed.sequence_key == sequence.encode("ascii")
            assert result.processed.template.alignments[0].target_instance_id == "A"

    def test_download_retries_and_caches(self, tmp_path, make_polymer, encode_mmcif, library) -> None:
        structure = make_polymer("protein")
        data = encode_mmcif(structure, release_date="2020-01-02")
        mmcif_dir = tmp_path / "mmcif"
        config = SearchConfig(cache_dir=str(tmp_path / "cache"))
        transport = FakeTransport(
            [
                HttpResponse(500, b"busy"),
                OSError("offline"),
                HttpResponse(200, data),
            ]
        )
        sleeps: list[float] = []
        processor = TemplateHitProcessor(
            config,
            transport=transport,
            aligner=FakeAligner(),
            library=library,
            sleep=sleeps.append,
            mmcif_dir=mmcif_dir,
        )
        query = "AGKSPC"
        metadata = parse_hit_description("2xyz_A mol:protein length:6 desc")
        hit = TemplateHit(1, "2xyz_A", 6, None, query, query, tuple(range(6)), tuple(range(6)), metadata)
        result = processor.process(
            query,
            hit,
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
        )

        assert result.error is None
        assert sleeps == [2.0, 2.0]
        assert (mmcif_dir / "2xyz.cif").read_bytes() == data
        assert all(call["url"].endswith("/2xyz.cif") for call in transport.calls)

        cached = TemplateHitProcessor(
            config,
            transport=FakeTransport([]),
            aligner=FakeAligner(),
            library=library,
            mmcif_dir=mmcif_dir,
        )
        assert (
            cached.process(
                query,
                hit,
                entity_id="P",
                target_instance_id=None,
                monomer=MonomerType.PROTEIN,
            ).error
            is None
        )

    def test_download_failures_are_reported(self, tmp_path, make_polymer, encode_mmcif, library) -> None:
        query = "AGKSPC"
        metadata = parse_hit_description("4abc_A mol:protein length:6 desc")
        hit = TemplateHit(1, "4abc_A", 6, None, query, query, tuple(range(6)), tuple(range(6)), metadata)
        for response, expected in (
            (HttpResponse(404, b"missing"), "HTTP 404"),
            (HttpResponse(200, b""), "Empty CIF"),
        ):
            config = SearchConfig(cache_dir=str(tmp_path / f"cache-{response.status}-{len(response.body)}"))
            processor = TemplateHitProcessor(
                config,
                transport=FakeTransport([response]),
                aligner=FakeAligner(),
                library=library,
                mmcif_dir=tmp_path / "missing",
            )
            result = processor.process(
                query,
                hit,
                entity_id="P",
                target_instance_id=None,
                monomer=MonomerType.PROTEIN,
            )
            assert result.processed is None and expected in (result.error or "")

    def test_obsolete_remap_uses_replacement_entry(self, processor_fixture) -> None:
        fixture = processor_fixture
        (fixture["dir"] / "1new.cif").write_bytes(fixture["data"])
        query = "AGKSPC"
        metadata = parse_hit_description("1old_A mol:protein length:6 desc")
        hit = TemplateHit(1, "1old_A", 6, None, query, query, tuple(range(6)), tuple(range(6)), metadata)
        result = fixture["processor"].process(
            query,
            hit,
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
            obsolete_pdbs={"1old": "1new"},
        )
        assert result.error is None and result.processed is not None

    def test_release_date_check_and_missing_date(self, processor_fixture) -> None:
        fixture = processor_fixture
        query = "AGKSPC"
        hit = make_hit("1abc_A", query, query)
        rejected = fixture["processor"].process(
            query,
            hit,
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
            max_date=datetime(2010, 1, 1),
        )
        assert rejected.processed is None and "date" in (rejected.error or "")

        no_date_dir = fixture["dir"].with_name("nodate")
        no_date_dir.mkdir()
        (no_date_dir / "1abc.cif").write_bytes(fixture["encode_mmcif"](fixture["structure"], release_date=None))
        processor = TemplateHitProcessor(
            fixture["config"],
            transport=FakeTransport([]),
            aligner=FakeAligner(),
            library=fixture["library"],
            mmcif_dir=no_date_dir,
        )
        accepted = processor.process(
            query,
            hit,
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
            max_date=datetime(2010, 1, 1),
        )
        assert accepted.error is None and accepted.processed is not None
        assert accepted.processed.release_date == "9999-12-31"

    def test_chain_selection_author_label_fallback_and_mismatch(self, processor_fixture, library) -> None:
        fixture = processor_fixture
        source = parse_source(FIXTURE_TEMPLATE.read_bytes(), format="mmcif")
        structure, _ = read_structure(source, library=library)
        processor = fixture["processor"]

        author_name, author_chain = processor._select_chain(structure, "q", MonomerType.PROTEIN)
        assert author_name == "Q"
        label_name, label_chain = processor._select_chain(structure, "A", MonomerType.PROTEIN)
        assert label_name == "A"
        fallback_name, fallback_chain = processor._select_chain(structure, "Z", MonomerType.PROTEIN)
        assert fallback_name == "Q"
        assert fallback_chain.token_class.tolist() == author_chain.token_class.tolist()

        generated_name, generated_chain = processor._select_chain(fixture["structure"], "A", MonomerType.PROTEIN)
        assert generated_name == "A"
        assert len(generated_chain.component_ids) == 6

        with pytest.raises(TemplateSkipError):
            processor._select_chain(structure, "A", MonomerType.RNA)
        with pytest.raises(TemplateSkipError):
            processor._select_chain(structure, "A", MonomerType.DNA)

    def test_alignment_failures_are_reported(self, processor_fixture) -> None:
        fixture = processor_fixture
        processor = fixture["processor"]
        query = "AGKSPC"
        hit = make_hit("1abc_A", query, query)

        short = processor.process(
            "ACG",
            hit,
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
        )
        assert short.processed is None and "six residues" in (short.error or "")

        for rows in (
            ["AGKSPC"],
            ["AGKSPC", "AGKSP"],
            ["------", "------"],
            ["AGKSPCX", "AGKSPCX"],
        ):
            aligner = FakeAligner(lambda sequences, rows=rows: rows)
            custom = TemplateHitProcessor(
                fixture["config"],
                transport=FakeTransport([]),
                aligner=aligner,
                library=fixture["library"],
                mmcif_dir=fixture["dir"],
            )
            result = custom.process(
                query,
                hit,
                entity_id="P",
                target_instance_id=None,
                monomer=MonomerType.PROTEIN,
            )
            assert result.processed is None and result.error is not None

        exploding = TemplateHitProcessor(
            fixture["config"],
            transport=FakeTransport([]),
            aligner=FakeAligner(lambda sequences: (_ for _ in ()).throw(RuntimeError("boom"))),
            library=fixture["library"],
            mmcif_dir=fixture["dir"],
        )
        result = exploding.process(
            query,
            hit,
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
        )
        assert result.processed is None and "Query alignment failed" in (result.error or "")

    def test_insufficient_mapped_atoms(self, processor_fixture) -> None:
        fixture = processor_fixture
        # Map query position 0 only onto template residue 1 (GLY, four heavy atoms).
        aligner = FakeAligner(lambda sequences: ["-G----", "AG----"])
        processor = TemplateHitProcessor(
            fixture["config"],
            transport=FakeTransport([]),
            aligner=aligner,
            library=fixture["library"],
            mmcif_dir=fixture["dir"],
        )
        result = processor.process(
            "AGKSPC",
            make_hit("1abc_A", "AGKSPC", "AGKSPC"),
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
        )
        assert result.processed is None
        assert "fewer than five" in (result.error or "")

    def test_invalid_hit_name(self, processor_fixture) -> None:
        result = processor_fixture["processor"].process(
            "AGKSPC",
            make_hit("bad"),
            entity_id="P",
            target_instance_id=None,
            monomer=MonomerType.PROTEIN,
        )
        assert result.processed is None and result.error is not None


class TestTemplateSearcher:
    def make_searcher(
        self,
        tmp_path,
        library,
        *,
        runner,
        config_kwargs=None,
        transport=None,
        aligner=None,
    ):
        template_settings = {
            "min_query_length": 5,
            "min_hit_length": 5,
            "retry_delay": 0.0,
        }
        template_settings.update(config_kwargs or {})
        config = SearchConfig(cache_dir=tmp_path / "cache", database_dir=tmp_path / "db", template=template_settings)
        mmcif_dir = tmp_path / "cache" / "templates" / "mmcif"
        mmcif_dir.mkdir(parents=True, exist_ok=True)
        return (
            TemplateSearcher(
                config,
                transport=FakeTransport([]) if transport is None else transport,
                aligner=FakeAligner() if aligner is None else aligner,
                library=library,
                sleep=lambda _: None,
                hmmsearch_runner=runner,
            ),
            config,
            mmcif_dir,
        )

    def test_offline_template_search(self, tmp_path, make_polymer, encode_mmcif, library) -> None:
        def runner(a3m: str, monomer: MonomerType) -> str:
            return ">query\nAGKSPC\n>1abc_A mol:protein length:6 first\nAGKSPD\n"

        searcher, _, mmcif_dir = self.make_searcher(tmp_path, library, runner=runner)
        (mmcif_dir / "1abc.cif").write_bytes(encode_mmcif(make_polymer("protein")))
        first = searcher.search("AGKSPC", entity_id="P")

        # The explicit default database and a different postfilter can reuse the same HMMER output.
        database = tmp_path / "db" / "subdir" / ".." / DEFAULT_SEQRES_DATABASE
        offline, _, _ = self.make_searcher(
            tmp_path, library, runner=None, config_kwargs={"seqres_database": database, "max_templates": 1}
        )
        second = offline.search("AGKSPC", entity_id="P")
        assert first.hits == second.hits
        assert second.hits[0].name == "1abc_A"
        assert len(second.templates) == 1

    @pytest.mark.parametrize(
        ("template", "query"),
        [
            ({"max_msa_sequences": 301}, {}),
            ({"e_value": 1e-5}, {}),
            ({"hmmsearch_binary": "/opt/hmmsearch"}, {}),
            ({}, {"monomer": MonomerType.RNA}),
            ({}, {"msa_a3m": ">query\nACGACGACGACG\n>hit\nACGACGACGACT\n"}),
        ],
        ids=["depth", "threshold", "executable", "alphabet", "alignment"],
    )
    def test_changed_hmmsearch_inputs(self, tmp_path, template, query) -> None:
        sequence = "ACGACGACGACG"
        config = SearchConfig(cache_dir=tmp_path, database_dir=tmp_path)
        TemplateSearcher(config, hmmsearch_runner=lambda *_: "").search(sequence, entity_id="P")

        changed = SearchConfig(cache_dir=tmp_path, database_dir=tmp_path, template=template)
        with pytest.raises(UnsupportedError) as error:
            TemplateSearcher(changed).search(sequence, entity_id="P", **query)
        assert error.value.code == "search_database_missing"

    def test_changed_seqres_database(self, tmp_path) -> None:
        config = SearchConfig(cache_dir=tmp_path, database_dir=tmp_path / "first")
        TemplateSearcher(config, hmmsearch_runner=lambda *_: "").search("AGKSPCAGKSPC", entity_id="P")

        changed = SearchConfig(cache_dir=tmp_path, database_dir=tmp_path / "second")
        with pytest.raises(UnsupportedError) as error:
            TemplateSearcher(changed).search("AGKSPCAGKSPC", entity_id="P")
        assert error.value.code == "search_database_missing"

    def test_msa_a3m_passed_to_runner_and_short_query_skips(self, tmp_path, library) -> None:
        calls: list[str] = []

        def runner(a3m: str, monomer: MonomerType) -> str:
            calls.append(a3m)
            return ""

        searcher, _, _ = self.make_searcher(tmp_path, library, runner=runner, config_kwargs={"min_query_length": 10})
        assert searcher.search("AGK", entity_id="P").templates == ()
        assert calls == []

        searcher2, _, _ = self.make_searcher(tmp_path / "second", library, runner=runner, config_kwargs={})
        searcher2.search(
            "AGKSPC",
            entity_id="P",
            msa_a3m=">query\nAGKSPC\n>homolog\nAGKSPA\n",
        )
        assert calls == [">query\nAGKSPC\n>homolog\nAGKSPA\n"]

    def test_rna_and_dna_search_filters_molecule_and_short_circuits_empty(
        self, tmp_path, make_polymer, encode_mmcif, library
    ) -> None:
        for kind, code, sequence, molecule, monomer in (
            ("rna", "2rna", "ACGUAC", "rna", MonomerType.RNA),
            ("dna", "3dna", "ACGTAC", "dna", MonomerType.DNA),
        ):
            structure = make_polymer(kind)
            data = encode_mmcif(structure, release_date="2020-01-02")
            base = tmp_path / kind
            base.mkdir()

            mutated = sequence[:-1] + ("G" if sequence[-1] != "G" else "C")

            def runner(
                a3m: str,
                result_monomer: MonomerType,
                code=code,
                sequence=sequence,
                molecule=molecule,
                mutated=mutated,
            ) -> str:
                return (
                    f">query\n{sequence}\n"
                    f">9prot_A mol:protein length:6 wrong\n{'AGKSPD'}\n"
                    f">{code}_A mol:{molecule} length:6 right\n{mutated}\n"
                )

            searcher, _, mmcif_dir = self.make_searcher(base, library, runner=runner)
            (mmcif_dir / f"{code}.cif").write_bytes(data)
            result = searcher.search(sequence, entity_id="X", monomer=monomer)
            assert len(result.templates) == 1, result.errors
            assert result.hits[0].name == f"{code}_A"
            assert result.templates[0].alignments[0].target_entity_id == "X"

    def test_empty_runner_output_returns_empty(self, tmp_path, library) -> None:
        searcher, _, _ = self.make_searcher(tmp_path, library, runner=lambda a3m, monomer: "")
        result = searcher.search("AGKSPC", entity_id="P")
        assert result.templates == () and result.hits == ()

    def test_max_templates_and_sorted_by_probability(
        self, tmp_path, make_polymer, encode_mmcif, library, monkeypatch
    ) -> None:
        structure = make_polymer("protein")
        data = encode_mmcif(structure, release_date="2020-01-02")
        searcher, _, mmcif_dir = self.make_searcher(
            tmp_path,
            library,
            runner=lambda a3m, monomer: "unused",
            config_kwargs={"max_templates": 1},
        )
        (mmcif_dir / "1abc.cif").write_bytes(data)
        (mmcif_dir / "2abc.cif").write_bytes(data)
        low = make_hit("1abc_A", "AGKSPC", "AGKSPA", sum_probs=0.5)
        high = make_hit("2abc_A", "AGKSPC", "AGKSPD", sum_probs=2.0)
        monkeypatch.setattr(
            "ofold.search.template.parse_hmmsearch_a3m",
            lambda *args, **kwargs: [low, high],
        )

        result = searcher.search("AGKSPC", entity_id="P")
        assert len(result.templates) == 1
        assert len(result.hits) == 1
        assert result.hits[0].name == "2abc_A"

    def test_prefilter_dedup_and_sequence_key_dedup(self, tmp_path, make_polymer, encode_mmcif, library) -> None:
        structure = make_polymer("protein")
        data = encode_mmcif(structure, release_date="2020-01-02")

        def runner(a3m: str, monomer: MonomerType) -> str:
            return (
                ">query\nAGKSPC\n"
                ">1abc_A mol:protein length:6 first\nAGKSPD\n"
                ">2abc_A mol:protein length:6 duplicate_seq\nAGKSPD\n"
                ">3abc_A mol:protein length:6 third\nAGKSPE\n"
            )

        aligner = FakeAligner()
        searcher, _, mmcif_dir = self.make_searcher(tmp_path, library, runner=runner, aligner=aligner)
        for code in ("1abc", "2abc", "3abc"):
            (mmcif_dir / f"{code}.cif").write_bytes(data)

        result = searcher.search("AGKSPC", entity_id="P")
        # 2abc is dropped by hit-sequence dedupe; 3abc maps onto the same target sequence
        # and is dropped by processed sequence-key dedupe.
        assert len(result.templates) == 1
        assert [hit.name for hit in result.hits] == ["1abc_A"]
        assert len(aligner.calls) == 2

    def test_release_date_filter_strict_and_tables(self, tmp_path, library) -> None:
        dates_path = tmp_path / "release_dates.json"
        dates_path.write_text(
            json.dumps(
                {
                    "1abc": {"release_date": "2025-01-01"},
                    "2abc": "2010-01-01",
                    "3abc": "not-a-date",
                }
            ),
            encoding="utf-8",
        )

        def runner(a3m: str, monomer: MonomerType) -> str:
            return ">query\nAGKSPC\n" ">1abc_A mol:protein length:6 old\nAGKSPC\n"

        searcher, _, _ = self.make_searcher(
            tmp_path,
            library,
            runner=runner,
            config_kwargs={
                "release_dates_path": str(dates_path),
                "max_template_date": "2020-01-01",
            },
        )
        result = searcher.search("AGKSPC", entity_id="P")
        assert result.templates == ()
        assert result.errors == ()
        assert len(result.warnings) == 1 and "failed prefilter" in result.warnings[0]

        strict_base = tmp_path / "strict"
        strict_base.mkdir()
        strict_searcher, _, _ = self.make_searcher(
            strict_base,
            library,
            runner=runner,
            config_kwargs={
                "release_dates_path": str(dates_path),
                "max_template_date": "2020-01-01",
                "strict": True,
            },
        )
        strict_result = strict_searcher.search("AGKSPC", entity_id="P")
        assert strict_result.templates == ()
        assert strict_result.warnings == ()
        assert len(strict_result.errors) == 1 and "failed prefilter" in strict_result.errors[0]

        tables = strict_searcher._tables()
        assert tables[0]["1abc"] == datetime(2025, 1, 1)
        assert tables[0]["2abc"] == datetime(2010, 1, 1)
        assert "3abc" not in tables[0]

    def test_missing_or_invalid_metadata_tables(self, tmp_path, library) -> None:
        missing_searcher, _, _ = self.make_searcher(
            tmp_path / "missing",
            library,
            runner=lambda a3m, monomer: ">query\nAGKSPC\n",
            config_kwargs={"release_dates_path": str(tmp_path / "missing.json")},
        )
        with pytest.raises(UnsupportedError) as error:
            missing_searcher._tables()
        assert error.value.code == "search_database_missing"

        invalid = tmp_path / "bad.json"
        invalid.write_text("[]", encoding="utf-8")
        invalid_searcher, _, _ = self.make_searcher(
            tmp_path / "invalid",
            library,
            runner=lambda a3m, monomer: ">query\nAGKSPC\n",
            config_kwargs={"obsolete_pdbs_path": str(invalid)},
        )
        with pytest.raises(ContradictionError) as error:
            invalid_searcher._tables()
        assert error.value.code == "search_output_invalid"

    def test_unknown_release_date_is_error(self, tmp_path, library) -> None:
        dates_path = tmp_path / "dates.json"
        dates_path.write_text(json.dumps({"2xyz": "2010-01-01"}), encoding="utf-8")

        def runner(a3m: str, monomer: MonomerType) -> str:
            return ">query\nAGKSPC\n>1abc_A mol:protein length:6 desc\nAGKSPD\n"

        searcher, _, _ = self.make_searcher(
            tmp_path / "search",
            library,
            runner=runner,
            config_kwargs={"release_dates_path": str(dates_path)},
        )
        result = searcher.search("AGKSPC", entity_id="P")
        assert result.templates == ()
        assert result.warnings == ()
        assert result.errors == ("1abc date unknown.",)
