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

r"""Behavior of one-click onboarding downloads and model cache resolution."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path

import pytest
import zstandard

from ofold import download
from ofold.chemistry.definitions import load_library, validate_library
from ofold.repository import model_repo_id, resolve_repository


def _install_ccd_artifact(source: Path, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / "components.safetensors"
    artifact.write_bytes(source.read_bytes())
    library = load_library(artifact)
    sidecar = {
        "artifact": artifact.name,
        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "content_version": library.provenance.content_version,
    }
    (directory / "components.safetensors.provenance.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return artifact


def test_model_alias_mapping_and_cache_resolution(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("OFOLD_CACHE_DIR", raising=False)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    calls: list[dict[str, object]] = []

    def snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)

    assert model_repo_id("medium") == "oteam/ofold-medium"
    assert model_repo_id("HIGH") == "oteam/ofold-high"
    assert model_repo_id("high-constraint") == "oteam/ofold-high-constraint"
    assert model_repo_id("oteam/ofold-high") == "oteam/ofold-high"
    assert model_repo_id("local/path") == "local/path"
    assert model_repo_id("custom-model") is None

    assert resolve_repository("Medium") == snapshot.absolute()
    assert calls == [
        {
            "repo_id": "oteam/ofold-medium",
            "cache_dir": str(home / ".cache" / "ofold" / "models"),
        }
    ]
    assert (home / ".cache" / "ofold" / "models").is_dir()


def test_local_alias_path_wins(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "medium"
    local.mkdir()
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **_: pytest.fail("unexpected Hub lookup"))

    assert resolve_repository("medium") == local.absolute()
    assert download.download_model("medium", cache_dir=tmp_path / "unused") == local.absolute()


def test_download_model_cache_override_and_downloader(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OFOLD_CACHE_DIR", raising=False)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    calls: list[dict[str, object]] = []

    def downloader(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(snapshot)

    cache = tmp_path / "models"
    assert download.download_model("high", cache_dir=cache, downloader=downloader) == snapshot.absolute()
    assert calls == [{"repo_id": "oteam/ofold-high", "cache_dir": str(cache.absolute())}]
    assert download.download_model("high-constraint", cache_dir=cache, downloader=downloader) == snapshot.absolute()
    assert calls[-1] == {"repo_id": "oteam/ofold-high-constraint", "cache_dir": str(cache.absolute())}

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    assert download.download_model("medium", downloader=downloader) == snapshot.absolute()
    assert calls[-1] == {
        "repo_id": "oteam/ofold-medium",
        "cache_dir": str(home / ".cache" / "ofold" / "models"),
    }
    with pytest.raises(ValueError, match="cannot download model"):
        download.download_model("not-a-model")


def test_download_ccd_reuses_valid_local_artifact(ccd_artifact: Path, tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "cache" / "ccd"
    artifact = _install_ccd_artifact(ccd_artifact, directory)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OFOLD_CCD_ARTIFACT", raising=False)
    monkeypatch.delenv("OFOLD_CCD_DOWNLOAD_URL", raising=False)

    assert download.download_ccd(directory) == artifact.absolute()


def test_download_ccd_from_prebuilt_url(ccd_artifact: Path, tmp_path: Path, monkeypatch) -> None:
    payload = ccd_artifact.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OFOLD_CCD_ARTIFACT", raising=False)
    monkeypatch.setenv("OFOLD_CCD_DOWNLOAD_URL", "https://example.test/ccd/components.safetensors")
    seen: list[str] = []

    def downloader(url: str, destination: str | Path) -> None:
        seen.append(url)
        Path(destination).write_bytes(payload)

    directory = tmp_path / "ccd"
    result = download.download_ccd(directory, downloader=downloader)
    assert result == (directory / "components.safetensors").absolute()
    assert seen == ["https://example.test/ccd/components.safetensors"]
    assert load_library(result).definition("ALA") is not None
    assert validate_library(directory) == result


def test_download_ccd_rejects_invalid_prebuilt_url(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OFOLD_CCD_ARTIFACT", raising=False)
    monkeypatch.setenv("OFOLD_CCD_DOWNLOAD_URL", "https://example.test/ccd/components.safetensors")
    directory = tmp_path / "ccd"

    def downloader(url: str, destination: str | Path) -> None:
        Path(destination).write_bytes(b"not a safetensors artifact")

    with pytest.raises(ValueError, match="invalid"):
        download.download_ccd(directory, downloader=downloader)
    assert not (directory / "components.safetensors").exists()
    assert not list(directory.glob(".components-*"))


def test_download_ccd_builds_and_replaces_invalid_cache(ccd_artifact: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OFOLD_CCD_ARTIFACT", raising=False)
    monkeypatch.delenv("OFOLD_CCD_DOWNLOAD_URL", raising=False)
    directory = tmp_path / "ccd"
    directory.mkdir()
    (directory / "components.safetensors").write_bytes(b"stale invalid artifact")
    calls: list[tuple[Path, Path, str]] = []

    def builder(source: str | Path, output: str | Path, *, content_version: str) -> Path:
        output_path = Path(output)
        calls.append((Path(source), output_path, content_version))
        output_path.mkdir(parents=True)
        artifact = output_path / "components.safetensors"
        artifact.write_bytes(ccd_artifact.read_bytes())
        return artifact

    source = tmp_path / "components.cif"
    result = download.download_ccd(directory, builder=builder, source=source, content_version="test-v1")
    assert result == (directory / "components.safetensors").absolute()
    assert len(calls) == 1
    assert calls[0][0] == source
    assert calls[0][1].name == "ccd"
    assert calls[0][2] == "test-v1"
    assert load_library(result).definition("ALA") is not None
    assert validate_library(directory) == result
    sidecar = json.loads((directory / "components.safetensors.provenance.json").read_text(encoding="utf-8"))
    assert sidecar["content_version"] == "subset"
    assert sidecar["sha256"] == hashlib.sha256(result.read_bytes()).hexdigest()


def test_download_databases_decompresses_and_skips_existing(tmp_path: Path) -> None:
    rna_payloads = {filename: f">{label}\nACGU\n".encode() for label, filename in download.RNA_DATABASES}
    compressed: dict[str, bytes] = {
        f"{download.RNA_DATABASE_SOURCE}/{filename}.zst": zstandard.ZstdCompressor().compress(payload)
        for filename, payload in rna_payloads.items()
    }
    seqres_payload = b">1abc_A mol:protein length:6\nAGKSPC\n"
    compressed[download.PDB_SEQRES_URL] = gzip.compress(seqres_payload)
    calls: list[str] = []

    def opener(url: str) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(compressed[url])

    directory = tmp_path / "databases"
    result = download.download_databases(directory, opener=opener)
    assert set(result) == {"nt_rna", "rfam", "rnacentral", "seqres"}
    assert len(calls) == 4
    assert any(url.endswith(".zst") for url in calls)
    assert download.PDB_SEQRES_URL in calls
    for filename, payload in rna_payloads.items():
        assert (directory / filename).read_bytes() == payload
    assert (directory / download.DEFAULT_SEQRES_DATABASE).read_bytes() == seqres_payload

    recalled: list[str] = []

    def unexpected(url: str) -> io.BytesIO:
        recalled.append(url)
        raise AssertionError("existing databases must be skipped")

    skipped = download.download_databases(directory, opener=unexpected)
    assert set(skipped) == set(result)
    assert recalled == []
    assert all(path.is_file() for path in skipped.values())


def test_download_databases_best_effort_continues_after_failure(tmp_path: Path) -> None:
    good_nt = b">nt\nACGU\n"
    good_rfam = b">rfam\nACGU\n"
    good_rnacentral = b">rnacentral\nACGU\n"
    good_seqres = b">1abc_A\nAGK\n"
    filenames = dict(download.RNA_DATABASES)
    payloads = {
        f"{download.RNA_DATABASE_SOURCE}/{filenames['nt_rna']}.zst": zstandard.ZstdCompressor().compress(good_nt),
        f"{download.RNA_DATABASE_SOURCE}/{filenames['rfam']}.zst": zstandard.ZstdCompressor().compress(good_rfam),
        f"{download.RNA_DATABASE_SOURCE}/{filenames['rnacentral']}.zst": zstandard.ZstdCompressor().compress(
            good_rnacentral
        ),
        download.PDB_SEQRES_URL: gzip.compress(good_seqres),
    }

    def opener(url: str) -> io.BytesIO:
        if filenames["rfam"] in url:
            raise OSError("simulated network failure")
        return io.BytesIO(payloads[url])

    directory = tmp_path / "databases"
    with pytest.warns(RuntimeWarning, match="rfam"):
        result = download.download_databases(directory, opener=opener)
    assert set(result) == {"nt_rna", "rnacentral", "seqres"}
    assert not (directory / filenames["rfam"]).exists()
    assert (directory / download.DEFAULT_SEQRES_DATABASE).is_file()


def test_download_all_order_layout_and_summary(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[str, object]] = []
    model_path = tmp_path / "model"
    ccd_path = tmp_path / "ccd-file"
    databases = {"nt_rna": tmp_path / "db" / "nt.fa"}

    def fake_model(name: str, *, cache_dir: Path | None = None, downloader=None) -> Path:
        calls.append(("model", name))
        assert cache_dir == tmp_path / "cache" / "models"
        return model_path

    def fake_ccd(cache_dir: Path | None = None, **kwargs: object) -> Path:
        calls.append(("ccd", cache_dir))
        assert cache_dir == tmp_path / "cache" / "ccd"
        return ccd_path

    def fake_databases(database_dir: Path | None = None, **kwargs: object) -> dict[str, Path]:
        calls.append(("databases", database_dir))
        assert database_dir == tmp_path / "cache" / "databases"
        return databases

    monkeypatch.setattr(download, "download_model", fake_model)
    monkeypatch.setattr(download, "download_ccd", fake_ccd)
    monkeypatch.setattr(download, "download_databases", fake_databases)

    root = tmp_path / "cache"
    summary = download.download_all(cache_dir=root)
    assert [call[0] for call in calls] == ["model", "ccd", "databases"]
    assert calls[0][1] == "medium"
    for name in download.CACHE_SUBDIRECTORIES:
        assert (root / name).is_dir()
    assert summary == {
        "cache_root": root.absolute(),
        "model": model_path,
        "ccd": ccd_path,
        "databases": databases,
    }
    assert download.cache_subdir("msa", root) == root / "msa"
    assert download.cache_subdir("templates", root) == root / "templates"
    with pytest.raises(ValueError, match="unknown cache subdirectory"):
        download.cache_subdir("unknown", root)
