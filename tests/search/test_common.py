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

r"""Behavior of shared FASTA/A3M/Stockholm and HMMER helpers."""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from ofold.errors import (
    ContradictionError,
    InvalidRequestError,
    ResourceLimitError,
    UnsupportedError,
)
from ofold.search import common
from ofold.search.common import (
    FastaRecord,
    Hmmalign,
    Hmmbuild,
    Hmmsearch,
    HmmsearchConfig,
    Kalign,
    a3m_to_stockholm,
    align_to_query,
    build_msa,
    convert_a3m_to_stockholm,
    convert_stockholm_to_a3m,
    expand_a3m_rows,
    lazy_fasta_parse,
    msa_to_a3m,
    parse_fasta,
    parse_fasta_dict,
    parse_fasta_lists,
    parse_kalign_a3m,
    project_a3m_row,
    render_fasta,
    run_command,
    run_hmmsearch_with_a3m,
    safe_extract_tar,
    stockholm_to_a3m,
    to_a3m,
)


class TestFasta:
    def test_parse_records(self) -> None:
        records = parse_fasta("# comment\n>first description\nAC-\nGT\n\n>second\nUU\n")

        assert records == [
            FastaRecord("first description", "AC-GT"),
            FastaRecord("second", "UU"),
        ]
        assert parse_fasta_dict(">a\nAC\n>b\nGT\n") == {"a": "AC", "b": "GT"}
        assert parse_fasta_lists(">a desc\nAC\n>b\nGT\n") == (["AC", "GT"], ["a desc", "b"])

    def test_sequence_before_defline_fails(self) -> None:
        with pytest.raises(ContradictionError) as error:
            parse_fasta("ACGT\n>a\nAC\n")
        assert error.value.code == "search_output_invalid"

    def test_render_and_lazy_parse(self) -> None:
        records = [FastaRecord("a", "AC"), FastaRecord("b", "GT")]
        rendered = render_fasta(records)
        assert rendered == ">a\nAC\n>b\nGT\n"
        assert list(lazy_fasta_parse(rendered)) == [("AC", "a"), ("GT", "b")]

    def test_to_a3m(self) -> None:
        assert to_a3m(["AC", "GT"]) == ">sequence 1\nAC\n>sequence 2\nGT\n"
        assert parse_kalign_a3m(to_a3m(["AC", "GT"])) == ["AC", "GT"]


class TestA3M:
    def test_project_lowercase_insertions(self) -> None:
        assert project_a3m_row("AC-GT") == ("AC-GT", [0, 0, 0, 0, 0])
        assert project_a3m_row("AcdC-G") == ("AC-G", [0, 2, 0, 0])
        assert project_a3m_row("A.C") == ("AC", [0, 0])

    def test_project_invalid_symbols(self) -> None:
        with pytest.raises(ContradictionError) as error:
            project_a3m_row("AC*G")
        assert error.value.code == "search_output_invalid"
        with pytest.raises(ContradictionError) as error:
            project_a3m_row("acg", query=True)
        assert error.value.code == "search_output_invalid"

    def test_expand_rows(self) -> None:
        assert expand_a3m_rows(["AcC", "AC"]) == ["ACC", "A-C"]
        with pytest.raises(ContradictionError) as error:
            expand_a3m_rows(["ACC", "A"])
        assert error.value.code == "search_output_invalid"

    def test_build_msa_dedupes_and_projects(self) -> None:
        msa = build_msa(
            "P",
            "ACG",
            paired=[FastaRecord("hit1 desc", "A-G"), FastaRecord("hit2", "A-C")],
            unpaired=[
                FastaRecord("unpaired1", "ACG"),
                FastaRecord("unpaired2", "CCG"),
                FastaRecord("hit1 copy", "A-G"),
            ],
        )

        assert msa.entity_id == "P"
        assert msa.unpaired_sequences[0] == "ACG"
        assert msa.paired_sequences[0] == "ACG"
        assert msa.paired_headers == ("query", "hit1 desc", "hit2")
        # Rows are deduplicated by the projected aligned sequence.
        assert msa.unpaired_sequences == ("ACG", "A-G", "A-C", "CCG")
        assert msa.paired_sequences == ("ACG", "A-G", "A-C")
        assert msa.unpaired_deletion_counts.dtype == np.uint32

        inserted = build_msa("P", "ACG", unpaired=[FastaRecord("insertion", "A-cG")])
        assert inserted.unpaired_sequences == ("ACG", "A-G")
        assert inserted.unpaired_deletion_counts[1].tolist() == [0, 0, 1]

    def test_build_msa_validation(self) -> None:
        assert build_msa("P", "acg").paired_sequences == ("ACG",)
        for query in ("", "A-C", "acg*"):
            with pytest.raises(ContradictionError) as error:
                build_msa("P", query)
            assert error.value.code == "search_output_invalid"
        with pytest.raises(ContradictionError) as error:
            build_msa("P", "ACG", unpaired=[FastaRecord("bad", "AC")])
        assert error.value.code == "search_output_invalid"
        with pytest.raises(InvalidRequestError):
            build_msa("P", "ACG", max_rows=0)

    def test_build_msa_max_rows(self) -> None:
        msa = build_msa(
            "P",
            "ACG",
            paired=[FastaRecord("a", "ACG"), FastaRecord("b", "A-G"), FastaRecord("c", "CCG")],
            unpaired=[FastaRecord("u", "GGG")],
            max_rows=2,
        )
        assert len(msa.paired_sequences) == 2
        assert len(msa.unpaired_sequences) == 2

    def test_msa_to_a3m(self) -> None:
        msa = build_msa(
            "P",
            "ACG",
            paired=[FastaRecord("paired desc", "A-G")],
            unpaired=[FastaRecord("unpaired", "CCG")],
        )
        text = msa_to_a3m(msa)
        records = parse_fasta(text)
        assert [record.header for record in records] == ["query", "paired desc", "sequence_2"]
        assert [record.sequence for record in records] == ["ACG", "A-G", "CCG"]


class TestStockholm:
    def test_a3m_to_stockholm_and_back(self) -> None:
        a3m = ">query first desc\nACdC\n>hit second desc\nA-C\n"
        sto = a3m_to_stockholm(a3m)
        assert sto.startswith("# STOCKHOLM 1.0")
        assert "#=GS query_0 DE first desc" in sto
        assert "#=GS hit_1 DE second desc" in sto
        back = stockholm_to_a3m(sto)
        records = parse_fasta(back)
        assert [record.sequence for record in records] == ["ACDC", "A--C"]
        assert records[0].header == "query_0 first desc"
        assert records[1].header == "hit_1 second desc"

    def test_stockholm_limits_and_gap_removal(self) -> None:
        sto = "# STOCKHOLM 1.0\n#=GS q DE one\nq A-C\nh ACG\n//\n"
        assert stockholm_to_a3m(sto, max_sequences=1) == ">q one\nAC\n"
        no_gaps = stockholm_to_a3m(sto, remove_gaps=False)
        assert parse_fasta(no_gaps)[1].sequence == "ACG"
        # Gap columns are lowercased in hit rows when projecting onto the query.
        assert parse_fasta(stockholm_to_a3m(sto))[1].sequence == "AcG"

    def test_stockholm_gap_lowering(self) -> None:
        sto = "# STOCKHOLM 1.0\nq A-C\nh ACG\n//\n"
        result = parse_fasta(stockholm_to_a3m(sto))
        assert result[0].sequence == "AC"
        assert result[1].sequence == "AcG"

    def test_stockholm_linewidth(self) -> None:
        sto = "# STOCKHOLM 1.0\nq ACGTAC\nh ACGTAC\n//\n"
        text = stockholm_to_a3m(sto, linewidth=2)
        lines = text.splitlines()
        assert lines[0] == ">q "
        assert lines[1:4] == ["AC", "GT", "AC"]

    def test_stockholm_empty_and_malformed(self) -> None:
        assert stockholm_to_a3m("# STOCKHOLM 1.0\n//\n") == ""
        with pytest.raises(ContradictionError) as error:
            stockholm_to_a3m("q AC\nh A\n")
        assert error.value.code == "search_output_invalid"

    def test_align_to_query(self) -> None:
        assert align_to_query("ACG", "A-C") == "AcG"
        assert align_to_query("-C-", "A-C") == "-c-"
        with pytest.raises(ContradictionError):
            align_to_query("AC", "ACG")

    def test_aliases(self) -> None:
        assert convert_a3m_to_stockholm is a3m_to_stockholm
        assert convert_stockholm_to_a3m is stockholm_to_a3m


class TestTarExtraction:
    def test_extract_normal(self, tmp_path) -> None:
        data = tarfile_bytes({"a/file.txt": b"hello"})
        root = safe_extract_tar(data, tmp_path / "out")
        assert (root / "a" / "file.txt").read_bytes() == b"hello"

    def test_rejects_traversal(self, tmp_path) -> None:
        with pytest.raises(ContradictionError) as error:
            safe_extract_tar(tarfile_bytes({"../evil": b"x"}), tmp_path)
        assert error.value.code == "search_output_invalid"

    def test_rejects_links(self, tmp_path) -> None:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            link = tarfile.TarInfo("link")
            link.type = tarfile.SYMTYPE
            link.linkname = "target"
            archive.addfile(link)
        with pytest.raises(ContradictionError) as error:
            safe_extract_tar(buffer.getvalue(), tmp_path)
        assert error.value.code == "search_output_invalid"

    def test_rejects_invalid_archive(self, tmp_path) -> None:
        with pytest.raises(ContradictionError) as error:
            safe_extract_tar(b"not a tar archive", tmp_path)
        assert error.value.code == "search_output_invalid"


def tarfile_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


class TestRunCommand:
    def test_success_and_failure(self) -> None:
        completed = run_command([sys.executable, "-c", "print('ok')"], tool="test")
        assert completed.stdout.strip() == "ok"
        with pytest.raises(ResourceLimitError) as error:
            run_command([sys.executable, "-c", "raise SystemExit(3)"], tool="test")
        assert error.value.code == "search_process_failed"

    def test_missing_binary(self) -> None:
        with pytest.raises(UnsupportedError) as error:
            run_command(["/definitely/not/a/binary"], tool="test")
        assert error.value.code == "search_binary_missing"


class TestKalign:
    def test_align_reads_output(self, monkeypatch) -> None:
        calls: list[list[str]] = []

        def fake_run(command, *, tool, input_text=None, cwd=None):
            calls.append(list(command))
            input_path = Path(command[command.index("-i") + 1])
            output_path = Path(command[command.index("-o") + 1])
            sequences = parse_fasta_lists(input_path.read_text(encoding="utf-8"))[0]
            width = max(map(len, sequences))
            output_path.write_text(to_a3m([seq.ljust(width, "-") for seq in sequences]), encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, "", "")

        monkeypatch.setattr(common, "run_command", fake_run)
        aligned = Kalign(binary_path="kalign").align(["ACDEFG", "ACDEFGH"])

        assert aligned == ["ACDEFG-", "ACDEFGH"]
        assert calls[0][-2:] == ["-format", "fasta"]

    def test_align_short_sequence_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least 6"):
            Kalign(binary_path="kalign").align(["ACDE", "ACDEF"])

    def test_align_missing_output(self, monkeypatch) -> None:
        def fake_run(command, *, tool, input_text=None, cwd=None):
            return subprocess.CompletedProcess(command, 0, "", "")

        monkeypatch.setattr(common, "run_command", fake_run)
        with pytest.raises(ContradictionError) as error:
            Kalign(binary_path="kalign").align(["ACDEFG", "ACDEFG"])
        assert error.value.code == "search_output_invalid"


def install_fake_hmmer(monkeypatch, *, hits_sto: str = "") -> list[list[str]]:
    r"""Patch ``run_command`` so HMMER wrappers write deterministic output files."""
    calls: list[list[str]] = []

    def fake_run(command, *, tool, input_text=None, cwd=None):
        calls.append(list(command))
        if tool == "hmmbuild":
            source = Path(command[-1])
            profile = Path(command[-2])
            profile.write_text("HMMER3/f " + source.read_text(encoding="utf-8"), encoding="utf-8")
        elif tool == "hmmalign":
            output_path = Path(command[command.index("-o") + 1])
            input_path = Path(command[-1])
            records = parse_fasta(input_path.read_text(encoding="utf-8"))
            output_path.write_text(
                "".join(f">{record.header}\n{record.sequence}-\n" for record in records),
                encoding="utf-8",
            )
        elif tool == "hmmsearch":
            sto_path = Path(command[command.index("-A") + 1])
            sto_path.write_text(hits_sto or "//\n", encoding="utf-8")
        else:
            raise AssertionError(f"unexpected tool {tool}")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(common, "run_command", fake_run)
    return calls


class TestHmmbuild:
    def test_build_options_and_input(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch)
        builder = Hmmbuild("hmmbuild", alphabet="rna", singlemx=True)
        profile = builder.build_profile_from_a3m(">q desc\nACdE-F\n")

        assert profile.startswith("HMMER3/f >q desc\nACE-F\n")
        command = calls[0]
        assert "--informat" in command and command[command.index("--informat") + 1] == "afa"
        assert "--rna" in command and "--singlemx" in command

    def test_build_from_sto_hand(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch)
        profile = Hmmbuild("hmmbuild", alphabet="dna").build_profile_from_sto("# STOCKHOLM 1.0\nq ACGT\n//\n", "hand")

        assert profile.startswith("HMMER3/f # STOCKHOLM")
        assert "--hand" in calls[0]
        assert calls[0][calls[0].index("--informat") + 1] == "stockholm"

    def test_empty_a3m_rejected(self, monkeypatch) -> None:
        install_fake_hmmer(monkeypatch)
        with pytest.raises(ContradictionError) as error:
            Hmmbuild("hmmbuild").build_profile_from_a3m("")
        assert error.value.code == "search_output_invalid"


class TestHmmalign:
    def test_align_sequences_to_profile(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch)
        result = Hmmalign("hmmalign").align_sequences_to_profile("PROFILE", ">q\nA-C\n>h\nACG\n")

        assert "--outformat" in calls[0] and calls[0][calls[0].index("--outformat") + 1] == "A2M"
        assert result == ">q\nAC-\n>h\nACG-\n"

    def test_align_with_flags(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch)
        Hmmalign("hmmalign").align(">q\nAC\n", "P", {"--trim": "yes"})
        assert "--trim" in calls[0] and "yes" in calls[0]


class TestHmmsearch:
    def test_flags_and_stockholm_conversion(self, monkeypatch) -> None:
        sto = "# STOCKHOLM 1.0\nq " + "A" * 70 + "\nh " + "A" * 70 + "\n//\n"
        calls = install_fake_hmmer(monkeypatch, hits_sto=sto)
        searcher = Hmmsearch(
            binary_path="hmmsearch",
            hmmbuild_binary_path="hmmbuild",
            database_path="db.fa",
            config=HmmsearchConfig(
                alphabet="rna", e_value=10, inc_e=5, dom_e=4, incdom_e=3, filter_f1=0.2, filter_f2=0.3, filter_f3=0.4
            ),
            cpu=3,
        )
        output = searcher.query_with_hmm("PROFILE")

        command = calls[0]
        assert command[0] == "hmmsearch" and "--noali" in command
        assert command[command.index("--cpu") + 1] == "3"
        for flag, value in (
            ("-E", "10"),
            ("--incE", "5"),
            ("--domE", "4"),
            ("--incdomE", "3"),
            ("--F1", "0.2"),
            ("--F2", "0.3"),
            ("--F3", "0.4"),
        ):
            assert command[command.index(flag) + 1] == value
        assert command[-2:] == ["query.hmm", "db.fa"] or command[-1] == "db.fa"
        lines = output.splitlines()
        assert lines[0] == ">q "
        assert lines[1:3] == ["A" * 60, "A" * 10]

    def test_filter_max(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch)
        searcher = Hmmsearch(
            binary_path="hmmsearch",
            hmmbuild_binary_path="hmmbuild",
            database_path="db.fa",
            config=HmmsearchConfig(filter_max=True),
        )
        assert "--max" in searcher.flags
        searcher.query_with_hmm("PROFILE")
        assert "--max" in calls[0] and "-E" not in calls[0]

    def test_missing_sto(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch)

        def fake_run(command, *, tool, input_text=None, cwd=None):
            calls.append(list(command))
            return subprocess.CompletedProcess(command, 0, "", "")

        monkeypatch.setattr(common, "run_command", fake_run)
        with pytest.raises(ContradictionError) as error:
            Hmmsearch(
                binary_path="hmmsearch",
                hmmbuild_binary_path="hmmbuild",
                database_path="db.fa",
            ).query_with_hmm("PROFILE")
        assert error.value.code == "search_output_invalid"

    def test_run_hmmsearch_with_a3m(self, monkeypatch) -> None:
        calls = install_fake_hmmer(monkeypatch)
        output = run_hmmsearch_with_a3m(
            "db.fa",
            HmmsearchConfig(alphabet="amino"),
            None,
            ">query\nACDE\n>hit\nAC-E\n",
            hmmsearch_binary_path="hmmsearch",
            hmmbuild_binary_path="hmmbuild",
            cpu=2,
        )
        build_call, search_call = calls
        assert build_call[0] == "hmmbuild" and "--amino" in build_call and "--hand" in build_call
        assert build_call[build_call.index("--informat") + 1] == "stockholm"
        assert search_call[0] == "hmmsearch" and search_call[-1] == "db.fa"
        assert output == ""
