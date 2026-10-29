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

r"""Build CCD datasets: ``python -m ofold.reference.ccd``."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    builder = commands.add_parser("build", help="Build a local dataset directory")
    builder.add_argument("--source", default=CCD_URL, help="Local .cif[.gz] or HTTP(S) URL (default: wwPDB CCD)")
    builder.add_argument("--content-version", required=True, help="Identity of the source snapshot")
    builder.add_argument("--output", required=True, type=Path, help="New output directory")

    arguments = parser.parse_args(argv)
    build_artifact = import_module(".build", __package__).build_artifact
    path = build_artifact(arguments.source, arguments.output, content_version=arguments.content_version)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
