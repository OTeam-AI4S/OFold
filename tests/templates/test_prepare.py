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

r"""Behaviour of ofold.templates.prepare: preparing a native template from two structures."""

from __future__ import annotations

import numpy as np
import pytest

from ofold.data.structure import Structure, StructureArrays
from ofold.errors import InvalidRequestError
from ofold.provenance import Basis, Resolution, state
from ofold.templates import Template, TemplateAlignment, prepare_template


def _structure(
    polymers,
    chains: list[tuple[str, str, tuple[str, ...]]],
    *,
    author: tuple[str, ...] | None = None,
    asym: tuple[str, ...] | None = None,
) -> Structure:
    r"""A polymers-built structure optionally carrying author and label chain names per instance."""
    system = polymers(*chains)
    arrays = Structure.unobserved(system).build()
    columns = arrays.columns
    symbols = dict(arrays.symbols)
    if author is not None:
        names = tuple(dict.fromkeys(author))
        symbols["chain"] = names
        columns["instance_author_chain"] = np.array([names.index(name) for name in author], dtype=np.int32)
        columns["instance_author_chain_state"][:] = state(Resolution.KNOWN, Basis.DECLARED)
    if asym is not None:
        names = tuple(dict.fromkeys(asym))
        symbols["asym"] = names
        columns["instance_source_asym"] = np.array([names.index(name) for name in asym], dtype=np.int32)
    return Structure.from_arrays(system, StructureArrays(symbols, columns))


class _FakeAligner:
    r"""A deterministic aligner returning preset rows, recording the requested sequences."""

    def __init__(self, rows: object) -> None:
        self.rows = rows
        self.calls: list[list[str]] = []

    def align(self, sequences: list[str]) -> list[str]:
        self.calls.append(list(sequences))
        if isinstance(self.rows, Exception):
            raise self.rows
        if callable(self.rows):
            return list(self.rows(sequences))
        return list(self.rows)  # type: ignore[arg-type]


class TestPrepareTemplate:
    def test_identity_with_explicit_chain_entity_and_instance(self, polymers):
        template = _structure(polymers, [("T", "Q", ("MET", "LYS", "GLY"))], author=("X",))
        target = _structure(polymers, [("A", "P", ("MET", "LYS", "GLY"))], author=("Y",))
        result = prepare_template(
            template,
            target,
            template_chain="X",
            target_entity_id="P",
            target_instance_id="A",
        )
        assert isinstance(result, Template)
        assert list(result.coordinates.chains) == ["X"]
        assert result.coordinates.chains["X"].component_ids == ("MET", "LYS", "GLY")
        assert result.alignments == (TemplateAlignment("P", "A", "X", ((0, 0), (1, 1), (2, 2))),)

    def test_unique_template_chain_and_unique_target_entity_fallback(self, polymers):
        template = _structure(
            polymers,
            [("T", "Q", ("MET", "LYS")), ("L", "W", ("HEM",))],
            author=("X", "L"),
        )
        target = _structure(
            polymers,
            [("A", "P", ("MET", "LYS")), ("B", "P", ("MET", "LYS")), ("H", "W", ("HEM",))],
            author=("A", "B", "H"),
        )
        result = prepare_template(template, target)
        assert list(result.coordinates.chains) == ["X"]
        alignment = result.alignments[0]
        assert (alignment.target_entity_id, alignment.target_instance_id, alignment.template_instance_id) == (
            "P",
            None,
            "X",
        )
        assert alignment.residue_pairs == ((0, 0), (1, 1))

    def test_label_namespace_and_entity_broadcast(self, polymers):
        template = _structure(polymers, [("T", "Q", ("MET", "LYS"))], author=("A",), asym=("C",))
        target = _structure(
            polymers,
            [("A", "P", ("MET", "LYS")), ("B", "P", ("MET", "LYS"))],
            author=("A", "B"),
        )
        result = prepare_template(
            template,
            target,
            template_chain="C",
            namespace="label",
            target_entity_id="P",
        )
        assert list(result.coordinates.chains) == ["C"]
        alignment = result.alignments[0]
        assert (alignment.target_entity_id, alignment.target_instance_id, alignment.template_instance_id) == (
            "P",
            None,
            "C",
        )
        fallback = prepare_template(template, target, namespace="label", target_entity_id="P")
        assert list(fallback.coordinates.chains) == ["C"]

    @pytest.mark.parametrize(
        ("components", "length"),
        [(("A", "C", "G", "U"), 4), (("DA", "DC", "DG", "DT"), 4)],
        ids=["rna", "dna"],
    )
    def test_rna_and_dna_identity(self, polymers, components, length):
        template = _structure(polymers, [("T", "Q", components)], author=("X",))
        target = _structure(polymers, [("A", "P", components)], author=("Y",))
        result = prepare_template(
            template,
            target,
            template_chain="X",
            target_entity_id="P",
            target_instance_id="A",
        )
        assert result.alignments[0].residue_pairs == tuple((index, index) for index in range(length))

    def test_fake_aligner_maps_gapped_rows(self, polymers):
        target = _structure(
            polymers,
            [("A", "P", ("ALA", "GLY", "LYS", "SER", "PRO", "CYS"))],
            author=("Y",),
        )
        template = _structure(
            polymers,
            [("T", "Q", ("ALA", "GLY", "SER", "PRO", "CYS"))],
            author=("X",),
        )
        aligner = _FakeAligner(["AGKSPC", "AG-SPC"])
        result = prepare_template(
            template,
            target,
            template_chain="X",
            target_entity_id="P",
            target_instance_id="A",
            aligner=aligner,
        )
        assert aligner.calls == [["AGKSPC", "AGSPC"]]
        assert result.alignments[0].residue_pairs == ((0, 0), (1, 1), (3, 2), (4, 3), (5, 4))

    def test_default_aligner_is_lazily_constructed_kalign(self, polymers, monkeypatch):
        target = _structure(
            polymers,
            [("A", "P", ("ALA", "GLY", "LYS", "SER", "PRO", "CYS"))],
            author=("Y",),
        )
        template = _structure(
            polymers,
            [("T", "Q", ("ALA", "GLY", "SER", "PRO", "CYS"))],
            author=("X",),
        )
        import ofold.search.common as common
        import ofold.search.config as config

        seen: dict[str, object] = {}

        def resolve_binary(explicit: str | None, name: str) -> str:
            seen["resolve"] = (explicit, name)
            return "/fake/kalign"

        class FakeKalign:
            def __init__(self, *, binary_path: str) -> None:
                seen["binary"] = binary_path

            def align(self, sequences: list[str]) -> list[str]:
                seen["sequences"] = list(sequences)
                return ["AGKSPC", "AG-SPC"]

        monkeypatch.setattr(common, "Kalign", FakeKalign)
        monkeypatch.setattr(config, "resolve_binary", resolve_binary)
        result = prepare_template(
            template,
            target,
            template_chain="X",
            target_entity_id="P",
            target_instance_id="A",
            kalign_binary="kalign-custom",
        )
        assert seen["resolve"] == ("kalign-custom", "kalign")
        assert seen["binary"] == "/fake/kalign"
        assert seen["sequences"] == ["AGKSPC", "AGSPC"]
        assert result.alignments[0].residue_pairs == ((0, 0), (1, 1), (3, 2), (4, 3), (5, 4))

    @pytest.mark.parametrize(
        "rows",
        [
            ["AGKSPC"],
            ["AGKSPC", "AGSP"],
            ["------", "------"],
            ["AGKSPCX", "AG-SPCX"],
        ],
        ids=["one-row", "width", "all-gaps", "extra"],
    )
    def test_malformed_aligner_rows_rejected(self, polymers, rows):
        target = _structure(
            polymers,
            [("A", "P", ("ALA", "GLY", "LYS", "SER", "PRO", "CYS"))],
            author=("Y",),
        )
        template = _structure(
            polymers,
            [("T", "Q", ("ALA", "GLY", "SER", "PRO", "CYS"))],
            author=("X",),
        )
        with pytest.raises(InvalidRequestError) as caught:
            prepare_template(
                template,
                target,
                template_chain="X",
                target_entity_id="P",
                target_instance_id="A",
                aligner=_FakeAligner(rows),
            )
        assert caught.value.code == "value_invalid"

    def test_aligner_value_error_wrapped_as_value_invalid(self, polymers):
        target = _structure(
            polymers,
            [("A", "P", ("ALA", "GLY", "LYS", "SER", "PRO", "CYS"))],
            author=("Y",),
        )
        template = _structure(
            polymers,
            [("T", "Q", ("ALA", "GLY", "SER", "PRO", "CYS"))],
            author=("X",),
        )
        with pytest.raises(InvalidRequestError) as caught:
            prepare_template(
                template,
                target,
                template_chain="X",
                target_entity_id="P",
                target_instance_id="A",
                aligner=_FakeAligner(ValueError("short sequences")),
            )
        assert caught.value.code == "value_invalid"

    def test_explicit_residue_pairs_are_normalized(self, polymers):
        target = _structure(
            polymers,
            [("A", "P", ("ALA", "GLY", "LYS", "SER", "PRO", "CYS"))],
            author=("Y",),
        )
        template = _structure(
            polymers,
            [("T", "Q", ("ALA", "GLY", "SER", "PRO", "CYS"))],
            author=("X",),
        )
        result = prepare_template(
            template,
            target,
            template_chain="X",
            target_entity_id="P",
            target_instance_id="A",
            residue_pairs=[
                (np.uint32(0), np.uint32(1)),
                (np.uint32(3), np.uint32(2)),
                (np.uint32(5), np.uint32(4)),
            ],
            aligner=_FakeAligner(RuntimeError("should not be called")),
        )
        assert result.alignments[0].residue_pairs == ((0, 1), (3, 2), (5, 4))

    @pytest.mark.parametrize(
        "pairs",
        [
            (),
            ((0, 0), (3, 1)),
            ((0, 0), (1, 3)),
            ((1, 0), (0, 1)),
            ((0, 1), (1, 1)),
            ((0, 0), (1, -1)),
        ],
        ids=["empty", "target-bounds", "template-bounds", "target-order", "template-order", "negative"],
    )
    def test_explicit_residue_pairs_invalid(self, polymers, invalid, pairs):
        target = _structure(polymers, [("A", "P", ("MET", "LYS", "GLY"))], author=("Y",))
        template = _structure(polymers, [("T", "Q", ("MET", "LYS", "GLY"))], author=("X",))
        invalid(
            prepare_template,
            template,
            target,
            template_chain="X",
            target_entity_id="P",
            target_instance_id="A",
            residue_pairs=pairs,
        )

    def test_invalid_template_chain_rejected(self, polymers, invalid):
        template = _structure(
            polymers,
            [("T", "Q", ("MET", "LYS")), ("U", "Q", ("MET", "LYS"))],
            author=("X", "Y"),
        )
        target = _structure(polymers, [("A", "P", ("MET", "LYS"))], author=("A",))
        invalid(
            prepare_template,
            template,
            target,
            template_chain="Z",
            target_entity_id="P",
            target_instance_id="A",
        )
        invalid(
            prepare_template,
            template,
            target,
            target_entity_id="P",
            target_instance_id="A",
        )
        invalid(
            prepare_template,
            template,
            target,
            template_chain="X",
            namespace="other",
            target_entity_id="P",
            target_instance_id="A",
        )

    def test_invalid_target_selection_rejected(self, polymers, invalid):
        template = _structure(polymers, [("T", "Q", ("MET", "LYS"))], author=("X",))
        target = _structure(
            polymers,
            [("A", "P", ("MET", "LYS")), ("B", "R", ("MET", "LYS")), ("L", "W", ("HEM",))],
            author=("A", "B", "L"),
        )
        for entity_id, instance_id in (
            ("Z", None),
            ("P", "Z"),
            ("P", "B"),
            ("P", "L"),
            (None, "L"),
        ):
            invalid(
                prepare_template,
                template,
                target,
                template_chain="X",
                target_entity_id=entity_id,
                target_instance_id=instance_id,
            )
        multi = _structure(
            polymers,
            [("A", "P", ("MET", "LYS")), ("B", "R", ("MET", "LYS"))],
            author=("A", "B"),
        )
        invalid(prepare_template, template, multi, template_chain="X")

    def test_monomer_mismatch_and_unrepresentable_rejected(self, polymers, invalid):
        protein = _structure(polymers, [("A", "P", ("MET", "LYS"))], author=("A",))
        rna = _structure(polymers, [("T", "Q", ("A", "C"))], author=("X",))
        invalid(
            prepare_template,
            rna,
            protein,
            template_chain="X",
            target_entity_id="P",
            target_instance_id="A",
        )
        unrepresentable = _structure(polymers, [("T", "Q", ("MET", "HEM"))], author=("X",))
        target = _structure(polymers, [("A", "P", ("MET", "LYS"))], author=("A",))
        invalid(
            prepare_template,
            unrepresentable,
            target,
            template_chain="X",
            target_entity_id="P",
            target_instance_id="A",
        )
