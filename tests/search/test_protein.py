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

r"""Behavior of the ColabFold MMseqs2 protein MSA client and cache."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from ofold.errors import ContradictionError, ResourceLimitError
from ofold.search.config import SearchConfig
from ofold.search.http import HttpResponse
from ofold.search.protein import ProteinMsaSearcher, _digest
from tests.search.conftest import FakeTransport, tar_gz

SEQ1 = "AGKSPC"
SEQ2 = "MNPQRT"


def json_response(payload, status: int = 200) -> HttpResponse:
    return HttpResponse(status, json.dumps(payload).encode("utf-8"))


def unpaired_archive(sequence: str = SEQ1) -> bytes:
    env = f">query_0\n{sequence}\n" ">hit_env desc\nA-GSPC\n" ">uniref\tignored\nA-GSPC\n"
    uniref = ">hit_uniref desc\nAG-SPC\n"
    return tar_gz(
        {
            "bfd.mgnify30.metaeuk30.smag30.a3m": env.replace("\n", "\x00\n"),
            "uniref.a3m": uniref,
        }
    )


def paired_archive(seq1: str = SEQ1, seq2: str = SEQ2) -> bytes:
    pair = f">query_0\n{seq1}\n>hit0\torg\nA-GSPC\n\x00" f">query_1\n{seq2}\n>hit1\torg\nMNP-RT\n\x00"
    return tar_gz({"pair.a3m": pair})


def make_config(tmp_path, **kwargs) -> SearchConfig:
    return SearchConfig(
        cache_dir=str(tmp_path / "cache"),
        max_rows=kwargs.pop("max_rows", None),
        protein={"poll_interval": 0.5, "retry_delay": 0.25, "email": "user@example.test", **kwargs},
    )


def test_unpaired_workflow_and_cache(tmp_path) -> None:
    config = make_config(tmp_path)
    responses = [
        json_response({"status": "COMPLETE", "id": "ticket-1"}),
        HttpResponse(200, unpaired_archive()),
    ]
    transport = FakeTransport(responses)
    sleeps: list[float] = []
    searcher = ProteinMsaSearcher(config, transport=transport, sleep=sleeps.append)

    result = searcher.search({"P": SEQ1})

    assert sleeps == []
    assert set(result) == {"P"}
    msa = result["P"]
    assert msa.entity_id == "P"
    assert msa.unpaired_sequences[0] == SEQ1
    rows = msa.unpaired_sequences[1:]
    assert rows == ("A-GSPC", "AG-SPC")
    # Only the query row is in the paired pool for a single sequence.
    assert msa.paired_sequences == (SEQ1,)

    submit, download = transport.calls
    assert (submit["method"], submit["url"]) == ("POST", "https://api.colabfold.com/ticket/msa")
    assert submit["data"] == {"q": f">query_0\n{SEQ1}\n", "mode": "env", "email": "user@example.test"}
    assert submit["auth"] == ("example_user", "example_password")
    assert submit["headers"] == {"User-Agent": "ofold/1.0"}
    assert submit["timeout"] == 6.02
    assert (download["method"], download["url"]) == ("GET", "https://api.colabfold.com/result/download/ticket-1")

    cache = tmp_path / "cache" / "protein"
    assert (cache / "unpaired" / _digest(SEQ1) / "0" / "non_pairing.a3m").is_file()
    assert (cache / "paired" / "single" / _digest(SEQ1) / "0" / "pairing.a3m").read_text() == (f">query\n{SEQ1}\n")

    cached = ProteinMsaSearcher(config, transport=FakeTransport([]), sleep=sleeps.append)
    again = cached.search({"P": SEQ1})
    assert again["P"].unpaired_sequences[1:] == rows


def test_unpaired_only_uniref_and_skips_query_rows(tmp_path) -> None:
    config = make_config(tmp_path)
    archive = tar_gz(
        {
            "uniref.a3m": ">query_0\nAGKSPC\n>hit_a\nA-GSPC\n>hit_b\nAG-SPC\n",
        }
    )
    transport = FakeTransport([json_response({"status": "COMPLETE", "id": "x"}), HttpResponse(200, archive)])
    result = ProteinMsaSearcher(config, transport=transport).search({"P": SEQ1})
    assert result["P"].unpaired_sequences == (SEQ1, "A-GSPC", "AG-SPC")


def completed_searches(*archives: bytes) -> FakeTransport:
    responses = []
    for index, archive in enumerate(archives):
        responses.append(json_response({"status": "COMPLETE", "id": str(index)}))
        responses.append(HttpResponse(200, archive))
    return FakeTransport(responses)


class TestPairedSearch:
    def test_paired_chunks(self, tmp_path) -> None:
        transport = completed_searches(unpaired_archive(SEQ1), unpaired_archive(SEQ2), paired_archive())
        searcher = ProteinMsaSearcher(make_config(tmp_path), transport=transport)
        records = searcher.search_records({"A": SEQ1, "B": SEQ2, "C": SEQ1})
        assert records.sequences == (SEQ1, SEQ2)
        assert len(records.unpaired_paths) == 2 and len(records.paired_paths) == 2
        assert records.unpaired_paths[0] != records.unpaired_paths[1]

        paired0 = records.paired_paths[0].read_text()
        assert f">query\n{SEQ1}\n" in paired0
        assert ">hit0_1/\torg_1\nA-GSPC\n" in paired0
        paired1 = records.paired_paths[1].read_text()
        assert f">query\n{SEQ2}\n" in paired1
        assert ">hit1_1/\torg_1\nMNP-RT\n" in paired1

        pair_calls = [call for call in transport.calls if call["url"].endswith("/ticket/pair")]
        assert len(pair_calls) == 1
        assert pair_calls[0]["data"]["mode"] == "pairgreedy"
        assert pair_calls[0]["data"]["q"] == f">query_0\n{SEQ1}\n>query_1\n{SEQ2}\n"

        merged = searcher.search({"A": SEQ1, "B": SEQ2, "C": SEQ1})
        assert merged["A"].paired_sequences[1] == "A-GSPC"
        assert merged["B"].paired_sequences[1] == "MNP-RT"
        assert set(merged) == {"A", "B", "C"}

    def test_missing_chunk(self, tmp_path) -> None:
        archive = tar_gz({"pair.a3m": f">query_0\n{SEQ1}\n>hit\torg\nA-GSPC\n\x00"})
        transport = completed_searches(unpaired_archive(SEQ1), unpaired_archive(SEQ2), archive)
        client = ProteinMsaSearcher(make_config(tmp_path), transport=transport)
        queries = {"A": SEQ1, "B": SEQ2}
        records = client.search_records(queries)
        assert records.paired_paths[0].read_text() == f">query\n{SEQ1}\n>hit_1/\torg_1\nA-GSPC\n"
        assert records.paired_paths[1].read_text() == f">query\n{SEQ2}\n"

        records.paired_paths[0].unlink()
        records.paired_paths[1].write_text(f">query\n{SEQ2}\n>stale\nMNP-RT\n")
        assert client.search(queries)["B"].paired_sequences == (SEQ2,)

    def test_missing_pair_file(self, tmp_path) -> None:
        transport = completed_searches(unpaired_archive(SEQ1), unpaired_archive(SEQ2), unpaired_archive())
        client = ProteinMsaSearcher(make_config(tmp_path), transport=transport)
        with pytest.raises(ContradictionError) as error:
            client.search_records({"A": SEQ1, "B": SEQ2})
        assert error.value.code == "search_output_invalid"

    @pytest.mark.parametrize("paired", [False, True], ids=["unpaired", "paired"])
    def test_query_mismatch(self, tmp_path, paired) -> None:
        archives = [unpaired_archive(SEQ1), unpaired_archive(SEQ2), paired_archive()]
        if paired:
            archives.insert(2, paired_archive(seq2=SEQ1))
        else:
            archives.insert(0, unpaired_archive(SEQ2))
        client = ProteinMsaSearcher(make_config(tmp_path), transport=completed_searches(*archives))
        queries = {"A": SEQ1, "B": SEQ2}
        with pytest.raises(ContradictionError) as exc:
            client.search(queries)
        assert exc.value.code == "search_output_invalid"
        assert exc.value.detail["reason"] == "query_mismatch"
        assert client.search(queries)["B"].paired_sequences == (SEQ2, "MNP-RT")

    def test_concurrent_search(self, tmp_path) -> None:
        transport = completed_searches(unpaired_archive(SEQ1), unpaired_archive(SEQ2), paired_archive())
        client = ProteinMsaSearcher(make_config(tmp_path), transport=transport)
        queries = {"A": SEQ1, "B": SEQ2}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(client.search, (queries, queries)):
                assert result["A"].paired_sequences == (SEQ1, "A-GSPC")
                assert result["B"].paired_sequences == (SEQ2, "MNP-RT")


def test_ticket_polling_and_ratelimit(tmp_path) -> None:
    config = make_config(tmp_path)
    responses = [
        json_response({"status": "RATELIMIT"}),
        json_response({"status": "RUNNING", "id": "t1"}),
        json_response({"status": "UNKNOWN"}),
        json_response({"status": "PENDING"}),
        json_response({"status": "COMPLETE"}),
        HttpResponse(200, unpaired_archive()),
    ]
    transport = FakeTransport(responses)
    sleeps: list[float] = []
    result = ProteinMsaSearcher(config, transport=transport, sleep=sleeps.append).search({"P": SEQ1})

    assert result["P"].unpaired_sequences[1] == "A-GSPC"
    assert sleeps == [0.5, 0.5, 0.5, 0.5]
    assert [call["url"] for call in transport.calls[:2]] == [
        "https://api.colabfold.com/ticket/msa",
        "https://api.colabfold.com/ticket/msa",
    ]
    assert transport.calls[2]["url"] == "https://api.colabfold.com/ticket/t1"
    assert transport.calls[2]["method"] == "GET"


def test_ticket_polling_limit_fails(tmp_path) -> None:
    config = make_config(tmp_path, max_poll_attempts=2)
    responses = [
        json_response({"status": "RUNNING", "id": "t1"}),
        json_response({"status": "PENDING"}),
        json_response({"status": "PENDING"}),
    ]
    sleeps: list[float] = []
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=FakeTransport(responses), sleep=sleeps.append).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"
    assert error.value.detail["reason"] == "poll_attempts_exhausted"
    assert sleeps == [0.5, 0.5]


def test_submit_ratelimit_limit_fails(tmp_path) -> None:
    config = make_config(tmp_path, max_poll_attempts=2)
    responses = [json_response({"status": "RATELIMIT"}), json_response({"status": "RATELIMIT"})]
    sleeps: list[float] = []
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=FakeTransport(responses), sleep=sleeps.append).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"
    assert error.value.detail["reason"] == "poll_attempts_exhausted"
    assert sleeps == [0.5]


def test_retries_transient_http_and_network_errors(tmp_path) -> None:
    config = make_config(tmp_path, max_retries=2)
    responses = [
        HttpResponse(500, b"busy"),
        OSError("connection reset"),
        json_response({"status": "COMPLETE", "id": "t"}),
        HttpResponse(200, unpaired_archive()),
    ]
    transport = FakeTransport(responses)
    sleeps: list[float] = []
    result = ProteinMsaSearcher(config, transport=transport, sleep=sleeps.append).search({"P": SEQ1})

    assert result["P"].unpaired_sequences[1] == "A-GSPC"
    assert sleeps == [0.25, 0.25]


def test_exhausted_retries_fail(tmp_path) -> None:
    config = make_config(tmp_path, max_retries=1)
    transport = FakeTransport([OSError("a"), OSError("b")])
    sleeps: list[float] = []
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=transport, sleep=sleeps.append).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"
    assert sleeps == [0.25]


@pytest.mark.parametrize("status", ["ERROR", "MAINTENANCE"])
def test_submit_error_status(tmp_path, status) -> None:
    config = make_config(tmp_path)
    transport = FakeTransport([json_response({"status": status})])
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=transport).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"
    assert status in str(error.value)


@pytest.mark.parametrize("status", ["ERROR", "MAINTENANCE", "FAILED"])
def test_poll_error_status(tmp_path, status) -> None:
    config = make_config(tmp_path)
    transport = FakeTransport(
        [
            json_response({"status": "RUNNING", "id": "t"}),
            json_response({"status": status}),
        ]
    )
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=transport).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"


def test_missing_ticket_id(tmp_path) -> None:
    config = make_config(tmp_path)
    transport = FakeTransport([json_response({"status": "COMPLETE"})])
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=transport).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"


@pytest.mark.parametrize("body", [b"not json", b"[]"])
def test_invalid_json_response(tmp_path, body) -> None:
    config = make_config(tmp_path)
    transport = FakeTransport([HttpResponse(200, body)])
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=transport).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"


def test_http_client_error_fails_immediately(tmp_path) -> None:
    config = make_config(tmp_path)
    transport = FakeTransport([HttpResponse(400, b"bad request")])
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=transport).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"


def test_download_http_error(tmp_path) -> None:
    config = make_config(tmp_path)
    transport = FakeTransport(
        [
            json_response({"status": "COMPLETE", "id": "t"}),
            HttpResponse(404, b"missing"),
        ]
    )
    with pytest.raises(ResourceLimitError) as error:
        ProteinMsaSearcher(config, transport=transport).search({"P": SEQ1})
    assert error.value.code == "search_network_failed"


def test_invalid_archive_and_missing_members(tmp_path) -> None:
    config = make_config(tmp_path)
    transport = FakeTransport(
        [
            json_response({"status": "COMPLETE", "id": "t"}),
            HttpResponse(200, tar_gz({"unrelated.txt": "x"})),
        ]
    )
    searcher = ProteinMsaSearcher(config, transport=transport)
    # The archive is extracted, but no env/uniref file remains to build an unpaired alignment.
    with pytest.raises(ContradictionError) as error:
        searcher.search({"P": SEQ1})
    assert error.value.code == "search_output_invalid"

    # A fresh cache key avoids reusing the previous directory.
    config2 = make_config(tmp_path / "second")
    transport2 = FakeTransport(
        [
            json_response({"status": "COMPLETE", "id": "t"}),
            HttpResponse(200, tar_gz({"../escape": "x"})),
        ]
    )
    with pytest.raises(ContradictionError) as error:
        ProteinMsaSearcher(config2, transport=transport2).search({"P": SEQ1})
    assert error.value.code == "search_output_invalid"

    config3 = make_config(tmp_path / "third")
    transport3 = FakeTransport(
        [
            json_response({"status": "COMPLETE", "id": "t"}),
            HttpResponse(200, tar_gz({"unrelated.txt": "x"})),
        ]
    )
    with pytest.raises(ContradictionError) as error:
        ProteinMsaSearcher(config3, transport=transport3).search_records({"A": SEQ1, "B": SEQ2})
    assert error.value.code == "search_output_invalid"


def test_cache_invalid_query_recomputes(tmp_path) -> None:
    config = make_config(tmp_path)
    target = tmp_path / "cache" / "protein" / "unpaired" / _digest(SEQ1) / "0" / "non_pairing.a3m"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(">query\nXXXXXX\n>stale\nAAAAAA\n", encoding="utf-8")

    transport = FakeTransport(
        [
            json_response({"status": "COMPLETE", "id": "t"}),
            HttpResponse(200, unpaired_archive()),
        ]
    )
    result = ProteinMsaSearcher(config, transport=transport).search({"P": SEQ1})
    assert result["P"].unpaired_sequences[1] == "A-GSPC"
    assert len(transport.calls) == 2


def test_empty_queries_short_circuit(tmp_path) -> None:
    searcher = ProteinMsaSearcher(make_config(tmp_path), transport=FakeTransport([]))
    assert searcher.search({}) == {}
    assert searcher.search_records({}).sequences == ()
