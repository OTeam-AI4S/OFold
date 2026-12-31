# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of ofold.repository model repository resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from ofold.repository import cached_model_path, default_model_cache_dir, resolve_model_reference, resolve_repository


def test_existing_local_path_is_used_directly(tmp_path: Path, monkeypatch) -> None:
    local = tmp_path / "owner" / "ofold-medium"
    local.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **_: pytest.fail("unexpected Hub lookup"))
    assert resolve_repository("owner/ofold-medium") == local.absolute()


def test_huggingface_repository_id_downloads_snapshot(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("OFOLD_CACHE_DIR", raising=False)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    calls: list[dict[str, object]] = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    assert resolve_repository("oteam/ofold-medium") == snapshot.absolute()
    assert calls == [
        {
            "repo_id": "oteam/ofold-medium",
            "cache_dir": str(home / ".cache" / "ofold" / "models"),
        }
    ]


def test_model_alias_resolution_honors_ofold_cache_dir(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "custom-cache"
    snapshot = root / "models" / "models--valhalla-technology--ofold-medium" / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    monkeypatch.setenv("OFOLD_CACHE_DIR", str(root))
    monkeypatch.chdir(tmp_path)
    assert default_model_cache_dir() == root / "models"
    assert cached_model_path("medium") == snapshot.absolute()
    assert resolve_model_reference("medium", download=False) == snapshot.absolute()
