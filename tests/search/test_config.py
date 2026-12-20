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

r"""Behavior of automatic-search configuration and database resolution."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from ofold.errors import UnsupportedError
from ofold.search.config import (
    DEFAULT_SEQRES_DATABASE,
    RNA_DATABASES,
    NucleicMsaConfig,
    ProteinMsaConfig,
    SearchConfig,
    TemplateSearchConfig,
    resolve_binary,
)


class TestSearchConfig:
    def test_defaults(self, monkeypatch, tmp_path) -> None:
        monkeypatch.delenv("OFOLD_SEARCH_CACHE", raising=False)
        monkeypatch.delenv("OFOLD_SEARCH_DATABASE", raising=False)
        config = SearchConfig()

        assert config.enabled and config.msa and config.templates
        assert config.min_chain_length == 5
        assert config.max_rows is None
        assert isinstance(config.protein, ProteinMsaConfig)
        assert isinstance(config.nucleic, NucleicMsaConfig)
        assert isinstance(config.template, TemplateSearchConfig)
        assert config.resolved_cache_dir == str(Path.home() / ".cache" / "ofold" / "search")
        assert config.resolved_database_dir == str(Path.home() / ".cache" / "ofold" / "databases")

    def test_nested_configs_are_isolated(self) -> None:
        first = SearchConfig()
        second = SearchConfig()
        first.protein.email = "first@example.test"
        first.nucleic.dna_databases = ("dna.fa",)
        first.template.max_templates = 2

        assert second.protein.email == ""
        assert second.nucleic.dna_databases == ()
        assert second.template.max_templates == 4
        assert SearchConfig().protein.email == ""

    def test_environment_paths(self, monkeypatch, tmp_path) -> None:
        cache = tmp_path / "cache"
        database = tmp_path / "database"
        monkeypatch.setenv("OFOLD_SEARCH_CACHE", str(cache))
        monkeypatch.setenv("OFOLD_SEARCH_DATABASE", str(database))
        config = SearchConfig()

        assert config.resolved_cache_dir == str(cache)
        assert config.resolved_database_dir == str(database)

        explicit = SearchConfig(cache_dir="~/explicit-cache", database_dir="~/explicit-db")
        assert explicit.resolved_cache_dir == str(Path.home() / "explicit-cache")
        assert explicit.resolved_database_dir == str(Path.home() / "explicit-db")

        monkeypatch.delenv("OFOLD_SEARCH_CACHE")
        monkeypatch.delenv("OFOLD_SEARCH_DATABASE")
        root = tmp_path / "ofold-cache"
        monkeypatch.setenv("OFOLD_CACHE_DIR", str(root))
        defaulted = SearchConfig()
        assert defaulted.resolved_cache_dir == str(root / "search")
        assert defaulted.resolved_database_dir == str(root / "databases")

    def test_mapping_and_nested_types(self, tmp_path) -> None:
        config = SearchConfig(
            {
                "cache_dir": tmp_path / "cache",
                "protein": {"host_url": "http://localhost:1234/", "email": "a@b.test"},
                "nucleic": {"dna_databases": ["one.fa", tmp_path / "two.fa"], "cpu": 2},
                "template": {"max_templates": 2, "max_template_date": "2020-01-01"},
            }
        )

        assert isinstance(config.protein, ProteinMsaConfig)
        assert config.protein.host_url == "http://localhost:1234"
        assert config.protein.email == "a@b.test"
        assert config.nucleic.dna_databases == ("one.fa", str(tmp_path / "two.fa"))
        assert config.template.max_templates == 2
        assert config.template.max_template_date == "2020-01-01"

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"min_chain_length": 0}, "min_chain_length"),
            ({"max_rows": 0}, "max_rows"),
        ],
    )
    def test_invalid_core_values(self, kwargs, message) -> None:
        with pytest.raises(ValueError, match=message):
            SearchConfig(**kwargs)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"host_url": ""}, "host_url"),
            ({"timeout": 0}, "timeouts"),
            ({"poll_interval": -1}, "timeouts"),
            ({"max_poll_attempts": 0}, "max_poll_attempts"),
            ({"max_retries": -1}, "max_retries"),
        ],
    )
    def test_invalid_protein_values(self, kwargs, message) -> None:
        with pytest.raises(ValueError, match=message):
            ProteinMsaConfig(**kwargs)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"max_sequences": 0}, "max_sequences"),
            ({"cpu": 0}, "cpu"),
        ],
    )
    def test_invalid_nucleic_values(self, kwargs, message) -> None:
        with pytest.raises(ValueError, match=message):
            NucleicMsaConfig(**kwargs)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"max_templates": 0}, "max_templates"),
            ({"max_templates": 5}, "max_templates"),
            ({"max_msa_sequences": 0}, "limits"),
            ({"max_cpu": 0}, "limits"),
            ({"min_query_length": 0}, "length limits"),
            ({"min_hit_length": 0}, "length limits"),
            ({"min_alignment_ratio": 1.5}, "min_alignment_ratio"),
            ({"max_subsequence_ratio": -0.1}, "max_subsequence_ratio"),
            ({"max_template_date": "2020/01/01"}, "YYYY-MM-DD"),
            ({"timeout": 0}, "timeouts"),
            ({"max_retries": -1}, "timeouts"),
        ],
    )
    def test_invalid_template_values(self, kwargs, message) -> None:
        with pytest.raises(ValueError, match=message):
            TemplateSearchConfig(**kwargs)

    def test_nucleic_paths_fspath(self, tmp_path) -> None:
        config = NucleicMsaConfig(
            ntrna_database=tmp_path / "nt.fa",
            rfam_database=str(tmp_path / "rfam.fa"),
            dna_databases=tmp_path / "dna.fa",
            nhmmer_binary=tmp_path / "nhmmer",
        )

        assert config.ntrna_database == str(tmp_path / "nt.fa")
        assert config.rfam_database == str(tmp_path / "rfam.fa")
        assert config.dna_databases == (str(tmp_path / "dna.fa"),)
        assert config.nhmmer_binary == str(tmp_path / "nhmmer")


class TestDatabaseResolution:
    def test_seqres_default_missing(self, tmp_path) -> None:
        config = SearchConfig(database_dir=str(tmp_path))

        with pytest.raises(UnsupportedError) as error:
            config.seqres_path()
        assert error.value.code == "search_database_missing"
        assert DEFAULT_SEQRES_DATABASE in str(error.value)

    def test_seqres_explicit_or_default(self, tmp_path) -> None:
        database = tmp_path / DEFAULT_SEQRES_DATABASE
        database.write_text(">1abc_A mol:protein length:6\nAGKSPC\n", encoding="utf-8")
        assert SearchConfig(database_dir=str(tmp_path)).seqres_path() == str(database)

        override = tmp_path / "custom.fasta"
        override.write_text("", encoding="utf-8")
        config = SearchConfig(database_dir=str(tmp_path), template={"seqres_database": override})
        assert config.seqres_path() == str(override)

    def test_rna_databases_missing_reports_every_path(self, tmp_path) -> None:
        config = SearchConfig(database_dir=str(tmp_path))

        with pytest.raises(UnsupportedError) as error:
            config.rna_databases()
        assert error.value.code == "search_database_missing"
        message = str(error.value)
        for _, filename in RNA_DATABASES:
            assert filename in message

    def test_rna_databases_resolved(self, tmp_path) -> None:
        paths = []
        for _, filename in RNA_DATABASES:
            path = tmp_path / filename
            path.write_text(">x\nA\n", encoding="utf-8")
            paths.append(str(path))
        override = tmp_path / "override.fa"
        override.write_text("", encoding="utf-8")
        config = SearchConfig(
            database_dir=str(tmp_path),
            nucleic={"rfam_database": override},
        )

        resolved = config.rna_databases()
        assert resolved[0] == str(tmp_path / RNA_DATABASES[0][1])
        assert resolved[1] == str(override)
        assert resolved[2] == str(tmp_path / RNA_DATABASES[2][1])

    def test_dna_databases_requires_configuration(self, tmp_path) -> None:
        config = SearchConfig(database_dir=str(tmp_path))

        with pytest.raises(UnsupportedError) as error:
            config.dna_databases()
        assert error.value.code == "search_database_missing"
        assert "dna" in str(error.value)

    def test_dna_databases_missing_configured_file(self, tmp_path) -> None:
        present = tmp_path / "dna.fa"
        present.write_text(">x\nACGT\n", encoding="utf-8")
        config = SearchConfig(nucleic={"dna_databases": [present, tmp_path / "missing.fa"]})

        with pytest.raises(UnsupportedError) as error:
            config.dna_databases()
        assert error.value.code == "search_database_missing"
        assert "missing.fa" in str(error.value)

        configured = SearchConfig(nucleic={"dna_databases": [present]})
        assert configured.dna_databases() == (str(present),)


class TestResolveBinary:
    def test_explicit_executable(self) -> None:
        assert resolve_binary(sys.executable, "python") == sys.executable

    def test_missing_explicit(self, tmp_path) -> None:
        with pytest.raises(UnsupportedError) as error:
            resolve_binary(tmp_path / "does-not-exist", "nhmmer")
        assert error.value.code == "search_binary_missing"
        assert "nhmmer" in str(error.value)

    def test_path_lookup(self, monkeypatch) -> None:
        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
        assert resolve_binary(None, "kalign") == "/usr/bin/kalign"
        config = SearchConfig()
        assert config.require_binary("nhmmer", "hmmsearch") == "/usr/bin/nhmmer"

    def test_path_missing(self, monkeypatch) -> None:
        monkeypatch.setattr("shutil.which", lambda name: None)
        with pytest.raises(UnsupportedError) as error:
            resolve_binary(None, "kalign")
        assert error.value.code == "search_binary_missing"
