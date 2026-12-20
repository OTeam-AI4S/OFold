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

r"""Behavior of RNA/DNA nhmmer search, merge order, and cache."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ofold.data.molecular import MonomerType
from ofold.errors import InvalidRequestError, UnsupportedError
from ofold.search import common, nucleic
from ofold.search.config import RNA_DATABASES, SearchConfig
from ofold.search.nucleic import HmmerBinaries, Nhmmer, NucleicMsaSearcher


def make_databases(tmp_path: Path) -> dict[str, Path]:
    paths = {}
    for name, filename in RNA_DATABASES:
        path = tmp_path / filename
        path.write_text(">x\nACGU\n", encoding="utf-8")
        paths[name] = path
    return paths


def install_fake_hmmer(monkeypatch, *, sto: str | None = None) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(command, *, tool, input_text=None, cwd=None):
        calls.append(list(command))
        if tool == "nhmmer":
            if sto is not None:
                hits = Path(command[command.index("-A") + 1])
                hits.write_text(sto, encoding="utf-8")
        elif tool == "hmmbuild":
            profile = Path(command[-2])
            profile.write_text("HMMER3/f", encoding="utf-8")
        elif tool == "hmmalign":
            output = Path(command[command.index("-o") + 1])
            source = Path(command[-1])
            rows = source.read_text(encoding="utf-8").strip().splitlines()
            sequences = [(rows[i], rows[i + 1]) for i in range(0, len(rows), 2)]
            width = max((len(sequence) for _, sequence in sequences), default=0)
            output.write_text(
                "".join(f"{header}\n{sequence.ljust(width, '-')}\n" for header, sequence in sequences),
                encoding="utf-8",
            )
        else:
            raise AssertionError(tool)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(common, "run_command", fake_run)
    monkeypatch.setattr(nucleic, "run_command", fake_run)
    return calls


class TestNhmmer:
    def test_query_aligns_hits_and_preserves_descriptions(self, monkeypatch) -> None:
        sto = (
            "# STOCKHOLM 1.0\n"
            "#=GS query_0 DE query\n"
            "query_0 ACGU\n"
            "#=GS hit_1 DE hit desc\n"
            "hit_1 AC-U\n"
            "//\n"
        )
        calls = install_fake_hmmer(monkeypatch, sto=sto)
        result = Nhmmer(
            binary="nhmmer",
            hmmbuild_binary="hmmbuild",
            hmmalign_binary="hmmalign",
            database="rna.fa",
            alphabet="rna",
            cpu=2,
            e_value=1e-5,
            filter_f3=1e-7,
            max_sequences=100,
        ).query("ACGU")

        assert result == ">query\nACGU\n>query_0 query\nACGU\n>hit_1 hit desc\nACU-"
        nhmmer_call, build_call, align_call = calls
        assert nhmmer_call[:4] == ["nhmmer", "-o", "/dev/null", "--noali"]
        assert nhmmer_call[nhmmer_call.index("--cpu") + 1] == "2"
        assert nhmmer_call[nhmmer_call.index("-E") + 1] == "1e-05"
        assert "--rna" in nhmmer_call
        assert nhmmer_call[nhmmer_call.index("--F3") + 1] == "0.02"
        assert nhmmer_call[-1] == "rna.fa"
        assert build_call[0] == "hmmbuild" and "--rna" in build_call
        assert build_call[build_call.index("--informat") + 1] == "afa"
        assert align_call[0] == "hmmalign" and align_call[align_call.index("--outformat") + 1] == "A2M"

    def test_long_rna_uses_configured_f3_and_dna_flag_and_strand(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch, sto=None)
        sequence = "ACGT" * 20
        result = Nhmmer(
            binary="nhmmer",
            hmmbuild_binary="hmmbuild",
            hmmalign_binary="hmmalign",
            database="long.fa",
            alphabet="rna",
            filter_f3=1e-4,
            strand="both",
        ).query(sequence)
        assert result == f">query\n{sequence}"
        nhmmer_call = calls[0]
        assert nhmmer_call[nhmmer_call.index("--F3") + 1] == "0.0001"
        assert "--both" in nhmmer_call
        assert len(calls) == 1

        dna_calls = install_fake_hmmer(monkeypatch, sto=None)
        Nhmmer(
            binary="nhmmer",
            hmmbuild_binary="hmmbuild",
            hmmalign_binary="hmmalign",
            database="dna.fa",
            alphabet="dna",
            filter_f3=1e-4,
        ).query("ACGTAC")
        assert "--dna" in dna_calls[0]
        assert dna_calls[0][dna_calls[0].index("--F3") + 1] == "0.0001"

    def test_empty_hits_file_returns_query_only(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch, sto="")
        result = Nhmmer(
            binary="nhmmer",
            hmmbuild_binary="hmmbuild",
            hmmalign_binary="hmmalign",
            database="db.fa",
            alphabet="rna",
        ).query("ACGUAC")
        assert result == ">query\nACGUAC"
        assert len(calls) == 1

    def test_max_sequences_one_returns_query_only(self, monkeypatch) -> None:
        sto = "# STOCKHOLM 1.0\nq ACGU\n//\n"
        calls = install_fake_hmmer(monkeypatch, sto=sto)
        result = Nhmmer(
            binary="nhmmer",
            hmmbuild_binary="hmmbuild",
            hmmalign_binary="hmmalign",
            database="db.fa",
            alphabet="rna",
            max_sequences=1,
        ).query("ACGU")
        assert result == ">query\nACGU"
        assert len(calls) == 1


class FakeNhmmer:
    outputs: dict[str, str] = {}
    calls: list[dict] = []
    fail_after: int | None = None

    def __init__(
        self, *, binary: str, hmmbuild_binary: str, hmmalign_binary: str, database: str, alphabet: str, **kwargs
    ):
        self.database = database
        self.alphabet = alphabet
        self.kwargs = kwargs
        self.binaries = (binary, hmmbuild_binary, hmmalign_binary)

    def query(self, sequence: str) -> str:
        type(self).calls.append(
            {
                "database": self.database,
                "alphabet": self.alphabet,
                "kwargs": self.kwargs,
                "binaries": self.binaries,
            }
        )
        if type(self).fail_after is not None and len(type(self).calls) > type(self).fail_after:
            raise AssertionError("cache was not reused")
        for key, value in type(self).outputs.items():
            if Path(self.database).name == key:
                return value.replace("{sequence}", sequence)
        return f">query\n{sequence}"


@pytest.fixture
def fake_nhmmer(monkeypatch):
    FakeNhmmer.outputs = {}
    FakeNhmmer.calls = []
    FakeNhmmer.fail_after = None
    monkeypatch.setattr(nucleic, "Nhmmer", FakeNhmmer)
    monkeypatch.setattr(
        NucleicMsaSearcher,
        "_ensure_binaries",
        lambda self: HmmerBinaries("nhmmer", "hmmbuild", "hmmalign"),
    )
    return FakeNhmmer


class TestNucleicMsaSearcher:
    def test_rna_merge_order_dedup_and_msa(self, tmp_path, fake_nhmmer) -> None:
        databases = make_databases(tmp_path)
        query = "ACGUAC"
        fake_nhmmer.outputs = {
            databases["rfam"].name: ">query\n{sequence}\n>rfam_hit desc\nACGUUC\n>shared_upper\nACGUGC\n",
            databases["rnacentral"].name: ">query\n{sequence}\n>shared_lower\nACcGUGC\n>rnacentral_hit\nAC-UAC\n",
            databases["nt_rna"].name: ">query\n{sequence}\n>nt_hit\nACGUCC\n",
        }
        config = SearchConfig(
            cache_dir=str(tmp_path / "cache"),
            database_dir=str(tmp_path),
            nucleic={"cpu": 3, "e_value": 1e-5, "filter_f3": 1e-6, "max_sequences": 50},
        )
        searcher = NucleicMsaSearcher(config)
        result = searcher.search({"R": query}, MonomerType.RNA)

        msa = result["R"]
        assert msa.entity_id == "R"
        assert msa.unpaired_sequences == (
            query,
            "ACGUUC",
            "ACGUGC",
            "AC-UAC",
            "ACGUCC",
        )
        # The duplicate lower-case insertion row was merged away.
        assert len(fake_nhmmer.calls) == 3
        assert [Path(call["database"]).name for call in fake_nhmmer.calls] == [
            databases["rfam"].name,
            databases["rnacentral"].name,
            databases["nt_rna"].name,
        ]
        assert all(call["alphabet"] == "rna" for call in fake_nhmmer.calls)
        assert all(call["kwargs"]["cpu"] == 3 for call in fake_nhmmer.calls)
        assert all(call["kwargs"]["e_value"] == 1e-5 for call in fake_nhmmer.calls)
        assert all(call["kwargs"]["filter_f3"] == 1e-6 for call in fake_nhmmer.calls)
        assert all(call["kwargs"]["max_sequences"] == 50 for call in fake_nhmmer.calls)

    def test_rna_cache_reuse_and_query_mismatch(self, tmp_path, fake_nhmmer) -> None:
        databases = make_databases(tmp_path)
        rfam = databases["rfam"].name
        fake_nhmmer.outputs = {rfam: ">query\n{sequence}\n>hit\nACGUUC\n"}
        config = SearchConfig(cache_dir=str(tmp_path / "cache"), database_dir=str(tmp_path))

        first = NucleicMsaSearcher(config).search({"R": "ACGUAC"}, MonomerType.RNA)
        assert first["R"].unpaired_sequences == ("ACGUAC", "ACGUUC")
        cache_dir = tmp_path / "cache" / "nucleic" / "rna"
        files = list(cache_dir.glob("*.a3m"))
        assert len(files) == 1

        # Second call reuses the cache without invoking nhmmer.
        second = NucleicMsaSearcher(config).search({"R": "ACGUAC"}, MonomerType.RNA)
        assert second["R"].unpaired_sequences == ("ACGUAC", "ACGUUC")
        assert len(fake_nhmmer.calls) == 3

        # A cache whose first row does not match the query is recomputed.
        files[0].write_text(">query\nXXXXXX\n>stale\nXXXXXX\n", encoding="utf-8")
        third = NucleicMsaSearcher(config).search({"R": "ACGUAC"}, MonomerType.RNA)
        assert third["R"].unpaired_sequences == ("ACGUAC", "ACGUUC")
        assert len(fake_nhmmer.calls) == 6

    def test_rna_inserts_query_when_missing(self, tmp_path, fake_nhmmer) -> None:
        databases = make_databases(tmp_path)
        fake_nhmmer.outputs = {path.name: ">hit\nACGUUC\n" for path in databases.values()}
        config = SearchConfig(cache_dir=str(tmp_path / "cache"), database_dir=str(tmp_path))

        result = NucleicMsaSearcher(config).search({"R": "ACGUAC"}, MonomerType.RNA)
        assert result["R"].unpaired_sequences == ("ACGUAC", "ACGUUC")

    def test_dna_databases_in_configured_order(self, tmp_path, fake_nhmmer) -> None:
        first = tmp_path / "first.fa"
        second = tmp_path / "second.fa"
        first.write_text(">x\nACGTAC\n", encoding="utf-8")
        second.write_text(">x\nACGTAC\n", encoding="utf-8")
        fake_nhmmer.outputs = {
            "first.fa": ">query\n{sequence}\n>first_hit\nACGTAC\n",
            "second.fa": ">query\n{sequence}\n>second_hit\nACGTTC\n",
        }
        config = SearchConfig(
            cache_dir=str(tmp_path / "cache"),
            nucleic={"dna_databases": [first, second]},
        )
        result = NucleicMsaSearcher(config).search({"A": "ACGTAC", "B": "ACGTAC", "C": "ACGTTC"}, MonomerType.DNA)

        assert [Path(call["database"]).name for call in fake_nhmmer.calls] == [
            "first.fa",
            "second.fa",
            "first.fa",
            "second.fa",
        ]
        assert all(call["alphabet"] == "dna" for call in fake_nhmmer.calls)
        assert result["A"].unpaired_sequences == ("ACGTAC", "ACGTTC")
        # Both DNA entities sharing a sequence share the same cached search result.
        assert result["B"].unpaired_sequences == result["A"].unpaired_sequences
        assert result["C"].unpaired_sequences == ("ACGTTC", "ACGTAC")

    def test_dna_requires_database(self, tmp_path, fake_nhmmer) -> None:
        config = SearchConfig(cache_dir=str(tmp_path / "cache"))
        with pytest.raises(UnsupportedError) as error:
            NucleicMsaSearcher(config).search({"D": "ACGTAC"}, MonomerType.DNA)
        assert error.value.code == "search_database_missing"

    def test_rna_missing_database(self, tmp_path) -> None:
        config = SearchConfig(cache_dir=str(tmp_path / "cache"), database_dir=str(tmp_path / "empty"))
        with pytest.raises(UnsupportedError) as error:
            NucleicMsaSearcher(config).search({"R": "ACGUAC"}, MonomerType.RNA)
        assert error.value.code == "search_database_missing"

    def test_missing_binary(self, tmp_path) -> None:
        make_databases(tmp_path)
        missing = tmp_path / "no-such-nhmmer"
        config = SearchConfig(
            cache_dir=str(tmp_path / "cache"),
            database_dir=str(tmp_path),
            nucleic={"nhmmer_binary": str(missing)},
        )
        with pytest.raises(UnsupportedError) as error:
            NucleicMsaSearcher(config).search({"R": "ACGUAC"}, MonomerType.RNA)
        assert error.value.code == "search_binary_missing"

    def test_invalid_monomer(self, tmp_path) -> None:
        config = SearchConfig(cache_dir=str(tmp_path / "cache"))
        with pytest.raises(InvalidRequestError) as error:
            NucleicMsaSearcher(config).search({"P": "AGKSPC"}, MonomerType.PROTEIN)
        assert error.value.code == "value_invalid"

    def test_empty_queries_and_max_rows(self, tmp_path, fake_nhmmer) -> None:
        make_databases(tmp_path)
        fake_nhmmer.outputs = {RNA_DATABASES[1][1]: ">query\n{sequence}\n>a\nACGUAC\n>b\nACGUUC\n>c\nACGUGC\n"}
        config = SearchConfig(
            cache_dir=str(tmp_path / "cache"),
            database_dir=str(tmp_path),
            max_rows=2,
        )
        searcher = NucleicMsaSearcher(config)
        assert searcher.search({}, MonomerType.RNA) == {}
        result = searcher.search({"R": "ACGUAC"}, MonomerType.RNA)
        assert len(result["R"].unpaired_sequences) == 2
        assert result["R"].unpaired_sequences == ("ACGUAC", "ACGUUC")

    def test_default_cpu_capped(self, tmp_path, fake_nhmmer, monkeypatch) -> None:
        make_databases(tmp_path)
        monkeypatch.setattr("multiprocessing.cpu_count", lambda: 32)
        config = SearchConfig(cache_dir=str(tmp_path / "cache"), database_dir=str(tmp_path))
        NucleicMsaSearcher(config).search({"R": "ACGUAC"}, MonomerType.RNA)
        assert all(call["kwargs"]["cpu"] == 8 for call in fake_nhmmer.calls)
