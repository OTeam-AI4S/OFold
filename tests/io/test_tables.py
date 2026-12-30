# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Model selection in ofold.io.tables."""

import pytest

from ofold.chemistry.definitions import resolve_definitions
from ofold.data.molecular import ReferenceSource
from ofold.errors import ContradictionError, SourceRef
from ofold.io.source import parse_source


class TestModelView:
    @pytest.mark.parametrize(
        ("partner_alt", "expected"), [(".", ReferenceSource.IDEAL), ("B", ReferenceSource.NONE)], ids=["shared", "alt"]
    )
    def test_linked_phosphate(self, linked_phosphate, library, partner_alt, expected):
        source, atoms = linked_phosphate(partner_alt)
        linked = resolve_definitions(["DA"], source.tables(1).definitions, library).by_id["DA"]
        assert linked.reference_source == expected
        assert linked.atom_names == atoms
        ambiguous = resolve_definitions(["DA"], source.tables(2).definitions, library).by_id["DA"]
        assert ambiguous.reference_source == ReferenceSource.NONE
        assert set(ambiguous.atom_names) == set(atoms)

    def test_selected_model(self, mmcif_text):
        # Model 2's zinc names an asym _struct_asym does not declare (1ts6).
        text = mmcif_text.replace("HETATM 6 ZN ZN . ZN B", "HETATM 6 ZN ZN . ZN C")
        source = parse_source(text, format="mmcif")
        assert not source.tables(1).records
        with pytest.raises(ContradictionError, match="asym_undeclared") as error:
            source.tables(2)
        assert error.value.refs == (SourceRef("atom_site", 5, "label_asym_id", source.block, 2),)
