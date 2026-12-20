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

r"""Onboarding CLI command: ``ofold download``."""

from __future__ import annotations

from typing import Any

from ofold import cli


def test_download_command_forwards_and_prints_paths(monkeypatch, capsys, tmp_path) -> None:
    import ofold.download as download_module

    calls: list[tuple[str, Any]] = []

    def fake_model(name, *, cache_dir=None, downloader=None):
        calls.append(("model", name))
        return tmp_path / "models" / name

    def fake_ccd(cache_dir=None, **kwargs):
        calls.append(("ccd", cache_dir))
        return tmp_path / "ccd" / "components.safetensors"

    def fake_databases(database_dir=None, **kwargs):
        calls.append(("databases", database_dir))
        return {"seqres": tmp_path / "seqres.fasta"}

    def fake_all(model="medium", **kwargs):
        calls.append(("all", model))
        return {"cache_root": tmp_path, "model": tmp_path / "m", "ccd": tmp_path / "c", "databases": {}}

    monkeypatch.setattr(download_module, "download_model", fake_model)
    monkeypatch.setattr(download_module, "download_ccd", fake_ccd)
    monkeypatch.setattr(download_module, "download_databases", fake_databases)
    monkeypatch.setattr(download_module, "download_all", fake_all)
    assert cli.main(["download", "--model", "medium", "--cache-dir", str(tmp_path)]) == 0
    assert calls[-1] == ("model", "medium")
    assert "models" in capsys.readouterr().out
    assert cli.main(["download", "--ccd", "--cache-dir", str(tmp_path)]) == 0
    assert calls[-1][0] == "ccd"
    assert cli.main(["download", "--databases", "--cache-dir", str(tmp_path)]) == 0
    assert calls[-1][0] == "databases"
    assert cli.main(["download", "--all", "--model", "high", "--cache-dir", str(tmp_path)]) == 0
    assert calls[-1] == ("all", "high")


def test_help_lists_download(capsys) -> None:
    assert cli.main(["--help"]) == 0
    assert "download" in capsys.readouterr().out
