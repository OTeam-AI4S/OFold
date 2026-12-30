# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


class TestCcdCli:
    @pytest.mark.parametrize("arguments", [[], ["build"]])
    def test_help_without_dependencies(self, arguments):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "ofold.reference.ccd", *arguments, "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
        )
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout
