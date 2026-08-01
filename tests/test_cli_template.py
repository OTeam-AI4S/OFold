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

r"""Template preparation behavior of the unified CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ofold import cli
from ofold.io import save_structure


class TestCliTemplate:
    def test_help_includes_template(self, capsys) -> None:
        assert cli.main(["--help"]) == 0
        output = capsys.readouterr().out
        for command in ("pred", "template", "train", "eval", "infer"):
            assert command in output

    @pytest.mark.parametrize("command", ["template", "templates", "prepare-template"])
    def test_main_dispatches_template_aliases(self, monkeypatch, command) -> None:
        calls: list[list[str]] = []
        monkeypatch.setattr(cli, "template", lambda argv: calls.append(list(argv)) or 0)
        assert cli.main([command, "--target", "target.cif"]) == 0
        assert calls == [["--target", "target.cif"]]

    def test_template_parser_defaults(self) -> None:
        args = cli._template_parser().parse_args(
            ["-t", "template.cif", "--target", "target.cif", "-o", "out.safetensors"]
        )
        assert args.template == "template.cif"
        assert args.chain is None
        assert args.target == "target.cif"
        assert args.output == "out.safetensors"
        assert args.target_entity is None
        assert args.target_instance is None
        assert args.namespace == "author"
        assert args.alignment is None
        assert args.kalign_binary is None
        assert args.assembly is None

    def test_template_parser_options(self) -> None:
        args = cli._template_parser().parse_args(
            [
                "--template",
                "template.cif",
                "--chain",
                "B",
                "--target",
                "target.fa",
                "--output",
                "out.safetensors",
                "--target-entity",
                "P",
                "--target-instance",
                "A",
                "--namespace",
                "label",
                "--alignment",
                "alignment.json",
                "--kalign-binary",
                "/usr/bin/kalign",
                "--assembly",
                "1",
            ]
        )
        assert args.template == "template.cif"
        assert args.chain == "B"
        assert args.target == "target.fa"
        assert args.output == "out.safetensors"
        assert args.target_entity == "P"
        assert args.target_instance == "A"
        assert args.namespace == "label"
        assert args.alignment == "alignment.json"
        assert args.kalign_binary == "/usr/bin/kalign"
        assert args.assembly == "1"

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ([[0, 0], [2, 5]], ((0, 0), (2, 5))),
            ({"pairs": [[1, 3]]}, ((1, 3),)),
        ],
    )
    def test_parse_alignment(self, tmp_path, payload, expected) -> None:
        path = tmp_path / "alignment.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert cli._parse_alignment(str(path)) == expected

    @pytest.mark.parametrize(
        "payload",
        [
            {"other": []},
            [[0]],
            [[0, 1.5]],
            [[False, True]],
            "not-a-list",
        ],
    )
    def test_parse_alignment_rejects_invalid(self, tmp_path, payload) -> None:
        path = tmp_path / "alignment.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="Alignment|alignment"):
            cli._parse_alignment(str(path))

    def test_template_command_collects_and_saves(self, tmp_path: Path, monkeypatch, capsys) -> None:
        import ofold.runners.dataset as dataset_module
        import ofold.templates as templates_module

        template_path = tmp_path / "template.cif"
        target_path = tmp_path / "target.cif"
        output_path = tmp_path / "prepared.safetensors"
        alignment_path = tmp_path / "alignment.json"
        alignment_path.write_text(json.dumps({"pairs": [[0, 0], [1, 2]]}), encoding="utf-8")

        template_structure = object()
        target_structure = object()
        prepared = object()
        structures = {str(template_path): template_structure, str(target_path): target_structure}
        load_calls: list[tuple[str, str | None]] = []
        prepare_calls: list[tuple[Any, Any, dict[str, Any]]] = []
        save_calls: list[tuple[Any, Path]] = []

        def fake_load_structure(path, *, assembly=None):
            load_calls.append((str(path), assembly))
            return structures[str(path)]

        def fake_prepare(template, target, **kwargs):
            prepare_calls.append((template, target, kwargs))
            return prepared

        monkeypatch.setattr(dataset_module, "load_structure", fake_load_structure)
        monkeypatch.setattr(templates_module, "prepare_template", fake_prepare, raising=False)
        monkeypatch.setattr(
            templates_module,
            "save_templates",
            lambda templates, path: save_calls.append((templates, path)),
        )

        status = cli.template(
            [
                "-t",
                str(template_path),
                "--chain",
                "B",
                "--target",
                str(target_path),
                "-o",
                str(output_path),
                "--target-entity",
                "P",
                "--target-instance",
                "A",
                "--namespace",
                "label",
                "--alignment",
                str(alignment_path),
                "--kalign-binary",
                "/usr/bin/kalign",
                "-m",
                "1",
            ]
        )

        assert status == 0
        assert load_calls == [(str(template_path), "1"), (str(target_path), "1")]
        assert prepare_calls == [
            (
                template_structure,
                target_structure,
                {
                    "template_chain": "B",
                    "target_entity_id": "P",
                    "target_instance_id": "A",
                    "namespace": "label",
                    "residue_pairs": ((0, 0), (1, 2)),
                    "kalign_binary": "/usr/bin/kalign",
                },
            )
        ]
        assert save_calls == [((prepared,), output_path)]
        assert capsys.readouterr().out.strip() == str(output_path)

    def test_template_command_loads_native_structures(self, tmp_path: Path, peptide, monkeypatch) -> None:
        import ofold.templates as templates_module

        template_path = tmp_path / "template.safetensors"
        target_path = tmp_path / "target.safetensors"
        save_structure(peptide("ALA", "GLY", "LYS"), template_path)
        save_structure(peptide("ALA", "GLY"), target_path)

        received: dict[str, Any] = {}

        def fake_prepare(template, target, **kwargs):
            received.update(template=template, target=target, kwargs=kwargs)
            return object()

        monkeypatch.setattr(templates_module, "prepare_template", fake_prepare, raising=False)
        monkeypatch.setattr(templates_module, "save_templates", lambda templates, path: None)

        assert (
            cli.template(
                [
                    "-t",
                    str(template_path),
                    "--target",
                    str(target_path),
                    "-o",
                    str(tmp_path / "prepared.safetensors"),
                ]
            )
            == 0
        )
        assert received["template"].digest() == peptide("ALA", "GLY", "LYS").digest()
        assert received["target"].digest() == peptide("ALA", "GLY").digest()
        assert received["kwargs"]["residue_pairs"] is None
        assert received["kwargs"]["namespace"] == "author"

    def test_load_target_structure_resolves_recipe_and_fasta(self, tmp_path: Path, monkeypatch) -> None:
        import ofold.pipelines.input as input_module
        import ofold.runners.dataset as dataset_module

        target = object()
        calls: list[Any] = []

        def fake_resolve(value):
            calls.append(value)
            return target, None

        monkeypatch.setattr(input_module, "resolve_structure_input", fake_resolve)
        monkeypatch.setattr(
            dataset_module,
            "load_structure",
            lambda *args, **kwargs: pytest.fail("runner structure loader should not be used"),
        )

        recipe = {"entities": [{"id": "A", "protein": "AG"}]}
        recipe_path = tmp_path / "target.json"
        recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
        assert cli._load_target_structure(str(recipe_path)) is target
        assert calls[-1] == recipe

        fasta_path = tmp_path / "target.fa"
        fasta_path.write_text(">A\nAG\n", encoding="utf-8")
        assert cli._load_target_structure(str(fasta_path)) is target
        assert calls[-1] == Path(fasta_path)

    def test_load_target_structure_accepts_named_recipe_and_list_manifest(self, tmp_path: Path, monkeypatch) -> None:
        import ofold.pipelines.input as input_module

        target = object()
        calls: list[Any] = []

        def fake_resolve(value):
            calls.append(value)
            return target, None

        monkeypatch.setattr(input_module, "resolve_structure_input", fake_resolve)
        entities = [{"id": "A", "protein": "AG"}]
        named_path = tmp_path / "named.json"
        named_path.write_text(json.dumps({"name": "case", "entities": entities}), encoding="utf-8")
        assert cli._load_target_structure(str(named_path)) is target
        assert calls[-1] == {"entities": entities}

        list_path = tmp_path / "list.json"
        list_path.write_text(json.dumps([{"name": "case", "entities": entities}]), encoding="utf-8")
        assert cli._load_target_structure(str(list_path)) is target
        assert calls[-1] == {"entities": entities}

        multiple_path = tmp_path / "multiple.json"
        multiple_path.write_text(
            json.dumps([{"entities": entities}, {"entities": [{"id": "B", "protein": "GL"}]}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="exactly one case"):
            cli._load_target_structure(str(multiple_path))

    @pytest.mark.parametrize(
        "name",
        ["target.cif", "target.mmcif", "target.pdb", "target.ent", "target.safetensors", "target.cif.gz"],
    )
    def test_load_target_structure_uses_runner_loader(self, tmp_path: Path, monkeypatch, name: str) -> None:
        import ofold.pipelines.input as input_module
        import ofold.runners.dataset as dataset_module

        target = object()
        calls: list[tuple[str, str | None]] = []

        def fake_load(path, *, assembly=None):
            calls.append((str(path), assembly))
            return target

        monkeypatch.setattr(dataset_module, "load_structure", fake_load)
        monkeypatch.setattr(
            input_module,
            "resolve_structure_input",
            lambda *args, **kwargs: pytest.fail("input resolver should not be used"),
        )

        path = tmp_path / name
        assert cli._load_target_structure(str(path), assembly="2") is target
        assert calls == [(str(path), "2")]
