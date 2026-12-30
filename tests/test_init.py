# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

import subprocess
import sys
from pathlib import Path

import pytest

import ofold


class TestPackage:
    def test_version(self):
        assert isinstance(ofold.__version__, str)
        assert ofold.__version__
        assert ofold.version == ofold.__version__

    def test_unknown_attribute(self):
        with pytest.raises(AttributeError):
            _ = ofold.missing_attribute

    def test_public_exports(self):
        script = """
import sys

import ofold

public = {"Model", "Structure", "pipeline"}
assert public <= set(dir(ofold))
assert "torch" not in sys.modules

namespace = {}
exec("from ofold import *", namespace)
assert public <= namespace.keys()
assert "import_module" not in namespace
"""
        subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], check=True)
