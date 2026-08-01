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
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Behavior of the unified ofold command-line interface."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ofold import cli


class TestCli:
    def test_help(self, capsys) -> None:
        assert cli.main(["--help"]) == 0
        output = capsys.readouterr().out
        assert "usage: ofold <command>" in output
        for command in ("pred", "train", "eval", "infer"):
            assert command in output

    def test_unknown_command(self, capsys) -> None:
        assert cli.main(["missing"]) == 2
        assert "unknown command 'missing'" in capsys.readouterr().err

    def test_pred_parser_defaults(self) -> None:
        args = cli._pred_parser().parse_args(["-i", "input.cif", "-m", "./ofold-medium"])
        assert args.input == "input.cif"
        assert args.model == "./ofold-medium"
        assert args.output == "./output"
        assert args.seeds == ["1016"]

    def test_seeds(self) -> None:
        assert cli._parse_seeds(["7, 11", "3"]) == (7, 11, 3)
        with pytest.raises(ValueError, match="integers"):
            cli._parse_seeds(["abc"])
        with pytest.raises(ValueError, match="at least one seed"):
            cli._parse_seeds([])
        with pytest.raises(ValueError, match="distinct nonnegative"):
            cli._parse_seeds(["7", "7"])
        with pytest.raises(ValueError, match="distinct nonnegative"):
            cli._parse_seeds(["-1"])

    def test_module_entry_point(self) -> None:
        root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "-m", "ofold", "--help"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "usage: ofold <command>" in completed.stdout
