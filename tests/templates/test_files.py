# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behaviour of ofold.templates.files: the native template artifact."""

from __future__ import annotations

import numpy as np
import pytest

from ofold.errors import ContradictionError
from ofold.templates import TemplateAlignment, load_templates, save_templates

ARTIFACT_EDITS = {
    "truncated": (None, "header"),
    "not-json": (lambda metadata, _: metadata.update(chains="["), "chains"),
    "chain-facts-missing": (lambda metadata, _: metadata.update(chains='[[{"name": "X"}]]'), "chains"),
    "entry-missing": (lambda metadata, _: metadata.pop("alignments"), "alignments"),
    "tensor-missing": (
        lambda _, arrays: arrays.pop("template.0.chain.0.coordinates"),
        "template.0.chain.0.coordinates",
    ),
}


class TestTemplateArtifact:
    def test_roundtrip(self, tmp_path, template):
        positions = ((np.uint32(0), np.uint32(0)), (np.uint32(2), np.uint32(1)))
        alignments = (TemplateAlignment("1", None, "X", positions), TemplateAlignment("1", "B", "X", ((1, 1),)))
        saved = template(*alignments)
        save_templates((saved, saved), tmp_path / "x.templates.safetensors")
        loaded = load_templates(tmp_path / "x.templates.safetensors")
        assert len(loaded) == 2 and loaded[1].alignments == alignments
        chain, original = loaded[0].coordinates.chains["X"], saved.coordinates.chains["X"]
        assert chain.component_ids == original.component_ids
        assert chain.parent_component_ids == original.parent_component_ids
        assert chain.gather([0, 1], ["CA", "CB"])[0].tolist() == original.gather([0, 1], ["CA", "CB"])[0].tolist()
        assert chain.token_class.tolist() == original.token_class.tolist()

    @pytest.mark.parametrize(("edit", "item"), ARTIFACT_EDITS.values(), ids=ARTIFACT_EDITS)
    def test_corrupt_refused(self, tmp_path, template, edit, item, edit_artifact):
        path = tmp_path / "x.templates.safetensors"
        save_templates((template(TemplateAlignment("1", None, "X", ((0, 0),))),), path)
        edit_artifact(path, edit)
        with pytest.raises(ContradictionError) as caught:
            load_templates(path)
        assert (caught.value.code, caught.value.refs[0].item) == ("native_corrupt", item)
