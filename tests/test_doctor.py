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

r"""Behavior of the structured environment and asset doctor."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

from ofold.chemistry.definitions import load_library
from ofold.doctor import (
    CheckResult,
    DoctorReport,
    check_accelerators,
    check_binaries,
    check_ccd,
    check_cuda,
    check_databases,
    check_model,
    check_msa_service,
    check_search_parser,
    check_torch,
    doctor_report,
    probe_msa_service,
    run_doctor,
)
from ofold.search.config import DEFAULT_SEQRES_DATABASE, RNA_DATABASES, SearchConfig


def _make_model(directory: Path, *, version: str = "1.2.3") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").write_text(
        json.dumps({"architecture": "ofold", "pair_size": 16}),
        encoding="utf-8",
    )
    (directory / "processor.json").write_text(json.dumps({"dtype": "float32"}), encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"weights")
    (directory / "meta.yaml").write_text(
        f"library: ofold\nversion: {version}\narchitecture: ofold\n",
        encoding="utf-8",
    )
    return directory


def _make_ccd(source: Path, directory: Path) -> Path:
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


def _make_databases(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for _, filename in RNA_DATABASES:
        (directory / filename).write_text(">x\nACGU\n", encoding="utf-8")
    (directory / DEFAULT_SEQRES_DATABASE).write_text(">1abc_A\nAGK\n", encoding="utf-8")
    return directory


def test_search_parser_and_msa_probe_checks(monkeypatch) -> None:
    assert check_search_parser().status == "ok"
    monkeypatch.setattr(
        "ofold.search.template.parse_hmmsearch_a3m",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("broken parser")),
    )
    failed = check_search_parser()
    assert failed.status == "fail" and failed.required and "broken parser" in failed.detail

    def not_found(request, timeout):
        del request, timeout
        raise HTTPError("http://msa.example.test", 404, "Not Found", {}, BytesIO(b""))

    monkeypatch.setattr("urllib.request.urlopen", not_found)
    probe = probe_msa_service("http://msa.example.test")
    assert probe == {"reachable": True, "status": 404}
    check = check_msa_service(host_url="http://msa.example.test")
    assert check.status == "ok" and check.detail == "http://msa.example.test reachable (HTTP 404)"

    def unavailable(request, timeout):
        del request, timeout
        raise HTTPError("http://msa.example.test", 503, "Service Unavailable", {}, BytesIO(b""))

    monkeypatch.setattr("urllib.request.urlopen", unavailable)
    assert probe_msa_service("http://msa.example.test") == {"reachable": False, "status": 503}
    check = check_msa_service(host_url="http://msa.example.test")
    assert check.status == "warn" and check.detail == "http://msa.example.test unreachable (HTTP 503)"


def test_checks_report_torch_cuda_and_accelerators() -> None:
    class FakeVersion:
        cuda = "12.8"

    class FakeCuda:
        def is_available(self) -> bool:
            return True

        def device_count(self) -> int:
            return 1

        def get_device_name(self, index: int) -> str:
            return "Fake GPU"

        def mem_get_info(self, index: int) -> tuple[int, int]:
            return (8 * 1024**3, 16 * 1024**3)

    class FakeTorch:
        __version__ = "2.9.0"
        version = FakeVersion()
        cuda = FakeCuda()

    torch_result = check_torch(torch_module=FakeTorch)
    assert torch_result.status == "ok" and "2.9.0" in torch_result.detail
    assert "CUDA 12.8" in torch_result.detail

    cuda_result = check_cuda(torch_module=FakeTorch)
    assert cuda_result.status == "ok" and cuda_result.optional
    assert "Fake GPU" in cuda_result.detail
    assert "8.0 GiB free" in cuda_result.detail and "16.0 GiB total" in cuda_result.detail

    accelerators = check_accelerators(importer=lambda name: name == "oops")
    assert accelerators.status == "ok" and accelerators.optional
    assert "available: oops" in accelerators.detail
    assert "unavailable: cueq, apex, deepspeed" in accelerators.detail

    none = check_accelerators(importer=lambda name: False)
    assert none.status == "warn" and none.optional and "no optional accelerator operators" in none.detail


def test_binaries_and_databases_warn_when_missing(tmp_path: Path) -> None:
    binaries = check_binaries(which=lambda name: "/usr/bin/" + name if name != "kalign" else None)
    assert binaries.status == "warn" and binaries.optional
    assert "missing: kalign" in binaries.detail and binaries.hint

    databases = check_databases(search_config=SearchConfig(database_dir=str(tmp_path / "missing")))
    assert databases.status == "warn" and databases.optional
    assert "nt_rna" in databases.detail and DEFAULT_SEQRES_DATABASE in databases.detail
    assert databases.hint


def test_check_model_reports_version_and_detects_incomplete_repositories(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("OFOLD_CACHE_DIR", raising=False)
    snapshot = home / ".cache" / "ofold" / "models" / "models--oteam--ofold-medium" / "snapshots" / "abc123"
    _make_model(snapshot, version="0.9.0")

    result = check_model("medium")
    assert result.status == "ok" and result.required
    assert "version=0.9.0" in result.detail and str(snapshot) in result.detail

    (snapshot / "processor.json").unlink()
    result = check_model("medium")
    assert result.status == "fail" and "processor.json" in result.detail
    assert result.hint and "ofold download --model medium" in result.hint

    local = _make_model(tmp_path / "local", version="1.0")
    (local / "meta.yaml").unlink()
    result = check_model(local)
    assert result.status == "warn" and result.required
    assert "meta.yaml missing" in result.detail

    missing = check_model(tmp_path / "does-not-exist")
    assert missing.status == "fail" and "was not found" in missing.detail


def test_check_ccd_validates_without_building_or_downloading(ccd_artifact: Path, tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "ccd"
    artifact = _make_ccd(ccd_artifact, directory)
    monkeypatch.delenv("OFOLD_CCD_ARTIFACT", raising=False)

    discovered = check_ccd(discover=lambda: artifact)
    assert discovered.status == "ok" and discovered.required
    assert "content_version=subset" in discovered.detail

    bad_directory = tmp_path / "bad"
    bad_directory.mkdir()
    bad = bad_directory / "components.safetensors"
    bad.write_bytes(b"not a safetensors artifact")
    failed = check_ccd(bad)
    assert failed.status == "fail" and failed.required
    assert failed.hint and "ofold download --ccd" in failed.hint

    missing = check_ccd(discover=lambda: None)
    assert missing.status == "fail" and "not found" in missing.detail
    assert missing.hint and "ofold download --ccd" in missing.hint


def test_run_doctor_all_ok_and_json_report_is_deterministic(tmp_path: Path, ccd_artifact: Path, monkeypatch) -> None:
    monkeypatch.delenv("OFOLD_CCD_ARTIFACT", raising=False)
    model_dir = _make_model(tmp_path / "model", version="2.0.0")
    ccd_dir = tmp_path / "ccd"
    _make_ccd(ccd_artifact, ccd_dir)
    database_dir = _make_databases(tmp_path / "databases")
    search_config = SearchConfig(
        database_dir=str(database_dir),
        protein={"host_url": "http://msa.example.test"},
    )
    checks = {
        "torch": lambda: CheckResult("torch", "ok", "PyTorch fake"),
        "cuda": lambda: CheckResult("cuda", "ok", "Fake GPU"),
        "accelerators": lambda: CheckResult("accelerators", "ok", "available: oops"),
    }
    kwargs = {
        "model": model_dir,
        "ccd_path": ccd_dir,
        "search_config": search_config,
        "checks": checks,
        "binary_check": lambda: CheckResult("binaries", "ok", "found: all"),
        "msa_probe": lambda url, timeout: {"reachable": True, "status": 200},
    }
    report = run_doctor(**kwargs)
    assert isinstance(report, DoctorReport)
    assert [entry.name for entry in report] == [
        "torch",
        "cuda",
        "accelerators",
        "model",
        "ccd",
        "binaries",
        "search",
        "databases",
        "msa_service",
    ]
    assert all(entry.status == "ok" for entry in report)
    by_name = {entry.name: entry for entry in report}
    assert "version=2.0.0" in by_name["model"].detail
    assert by_name["msa_service"].detail == "http://msa.example.test reachable (HTTP 200)"
    assert report.success and report.exit_code == 0
    assert report.counts == {"ok": 9, "warn": 0, "fail": 0, "skip": 0}

    first = json.dumps(report.to_dict(), sort_keys=True)
    second = json.dumps(report.to_dict(), sort_keys=True)
    assert first == second
    payload = json.loads(first)
    assert payload["success"] is True and payload["exit_code"] == 0
    assert len(payload["checks"]) == 9
    assert all(check["optional"] is (not check["required"]) for check in payload["checks"])

    alias_report = doctor_report(**kwargs)
    assert alias_report.to_dict() == report.to_dict()
    assert str(report).startswith("[OK] torch")
    assert "Status: OK" in str(report)


def test_run_doctor_required_failures_and_optional_warnings(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("OFOLD_CACHE_DIR", raising=False)
    monkeypatch.delenv("OFOLD_CCD_ARTIFACT", raising=False)
    monkeypatch.chdir(tmp_path)

    report = run_doctor(
        model="medium",
        ccd_path=tmp_path / "missing-ccd" / "components.safetensors",
        checks={
            "torch": lambda: CheckResult("torch", "ok", "PyTorch fake"),
            "cuda": lambda: CheckResult("cuda", "warn", "CUDA unavailable", required=False),
            "accelerators": lambda: CheckResult("accelerators", "warn", "none", required=False),
        },
        binary_check=lambda: CheckResult(
            "binaries",
            "warn",
            "missing: nhmmer",
            required=False,
            hint="install HMMER",
        ),
        database_check=lambda: CheckResult("databases", "warn", "missing: rna", required=False),
        msa_probe=lambda url: False,
    )
    by_name = {entry.name: entry for entry in report}
    assert by_name["model"].status == "fail" and by_name["model"].required
    assert by_name["model"].hint and "ofold download --model medium" in by_name["model"].hint
    assert by_name["ccd"].status == "fail" and by_name["ccd"].required
    assert by_name["ccd"].hint and "ofold download --ccd" in by_name["ccd"].hint
    assert by_name["binaries"].status == "warn" and by_name["binaries"].optional
    assert by_name["databases"].status == "warn" and by_name["databases"].optional
    assert by_name["msa_service"].status == "warn"
    assert "unreachable" in by_name["msa_service"].detail
    assert report.success is False and report.exit_code == 1
    assert "Status: FAILED" in report.format_text()
    assert json.loads(json.dumps(report.to_dict()))["exit_code"] == 1
