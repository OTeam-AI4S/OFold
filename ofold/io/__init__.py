# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""
Sources to canonical values and back: mmCIF and PDB reading through one read path (``read_structure``), writing,
native artifacts and CIF syntax. Multiple sequence alignments live in ``ofold.msa``.
"""

from __future__ import annotations

from ..files import publish
from .cif import parse_cif, read_cif
from .native import load_definitions, load_structure, load_structure_with_definitions, save_structure
from .read import read_input, read_structure
from .report import ReadReport
from .source import Source, parse_source, read_source
from .tables import DocumentMetadata
from .write import WriteReport, assign_author_identifiers, write_structure

__all__ = [
    "DocumentMetadata",
    "ReadReport",
    "Source",
    "WriteReport",
    "assign_author_identifiers",
    "load_definitions",
    "load_structure",
    "load_structure_with_definitions",
    "parse_cif",
    "parse_source",
    "publish",
    "read_cif",
    "read_input",
    "read_source",
    "read_structure",
    "save_structure",
    "write_structure",
]
