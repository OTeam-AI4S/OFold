# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Onboarding CLI command: ``ofold doctor``."""

from __future__ import annotations

import json
from types import SimpleNamespace

from ofold import cli


def test_doctor_command_text_json_and_exit(monkeypatch, capsys) -> None:
    import ofold.doctor as doctor_module

    report = SimpleNamespace(
        exit_code=1,
        format_text=lambda: "doctor report",
        to_dict=lambda: {"success": False, "exit_code": 1, "checks": []},
    )
    calls = []

    def fake_run(model="medium", **kwargs):
        calls.append((model, kwargs))
        return report

    monkeypatch.setattr(doctor_module, "run_doctor", fake_run)
    assert cli.main(["doctor", "--model", "high"]) == 1
    assert capsys.readouterr().out.strip() == "doctor report"
    assert cli.main(["doctor", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["exit_code"] == 1
    assert calls[0][0] == "high"


def test_help_lists_download_and_doctor(capsys) -> None:
    assert cli.main(["--help"]) == 0
    output = capsys.readouterr().out
    assert "download" in output and "doctor" in output
