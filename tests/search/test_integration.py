# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""End-to-end wiring of automatic search through records, datasets, CLI and Runner, and nucleic processor features."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from ofold import cli
from ofold.data.molecular import MonomerType
from ofold.data.structure import Structure, StructureArrays
from ofold.data.tokenization import TOKEN_INDEX
from ofold.errors import InvalidRequestError, RequestRef, fail
from ofold.model import OFoldProcessor
from ofold.model.config import OFoldProcessorConfig
from ofold.provenance import Basis, Resolution, state
from ofold.runners.config import RunnerConfig
from ofold.runners.dataset import InferenceCase, StructureRecord
from ofold.runners.runner import Runner
from ofold.search import SearchConfig, TemplateSearchResult
from ofold.search.common import FastaRecord, build_msa
from ofold.templates import Template, TemplateAlignment, chain_coordinates


def make_pool(entity_id: str, query: str, hit: str):
    return build_msa(entity_id, query, unpaired=(FastaRecord("homolog", hit),))


def _annotate_author_chain(structure: Structure, name: str = "T") -> Structure:
    arrays = structure.build()
    columns = arrays.columns
    columns["instance_author_chain"][:] = 0
    columns["instance_author_chain_state"][:] = state(Resolution.KNOWN, Basis.DECLARED)
    symbols = {**arrays.symbols, "chain": (name,)}
    return Structure.from_arrays(structure.system, StructureArrays(symbols, columns))


class RecordingProteinSearcher:
    instances: list[RecordingProteinSearcher] = []

    def __init__(self, config: SearchConfig) -> None:
        self.config = config
        self.calls: list[dict[str, str]] = []
        RecordingProteinSearcher.instances.append(self)

    def search(self, queries: dict[str, str]) -> dict[str, Any]:
        self.calls.append(dict(queries))
        return {
            entity: make_pool(entity, sequence, sequence[:-1] + ("G" if sequence[-1] != "G" else "C"))
            for entity, sequence in queries.items()
        }


class RecordingTemplateSearcher:
    instances: list[RecordingTemplateSearcher] = []

    def __init__(self, config: SearchConfig) -> None:
        self.config = config
        self.calls: list[dict[str, Any]] = []
        RecordingTemplateSearcher.instances.append(self)

    def search(self, query_sequence: str, **kwargs: Any) -> TemplateSearchResult:
        self.calls.append({"query_sequence": query_sequence, **kwargs})
        return TemplateSearchResult((), (), errors=(), warnings=())


@pytest.fixture
def recording_searchers(monkeypatch):
    RecordingProteinSearcher.instances.clear()
    RecordingTemplateSearcher.instances.clear()
    monkeypatch.setattr("ofold.search.ProteinMsaSearcher", RecordingProteinSearcher)
    monkeypatch.setattr("ofold.search.TemplateSearcher", RecordingTemplateSearcher)
    return RecordingProteinSearcher, RecordingTemplateSearcher


@pytest.fixture
def mmcif_structure(tmp_path, make_polymer, encode_mmcif, ccd_artifact, monkeypatch):
    monkeypatch.setenv("OFOLD_CCD_ARTIFACT", str(ccd_artifact))

    def write(kind: str = "protein") -> tuple[Any, Any]:
        structure = make_polymer(kind)
        path = tmp_path / f"{kind}.cif"
        path.write_bytes(encode_mmcif(structure))
        return structure, path

    return write


class TestDatasetSearchWiring:
    def test_record_search_is_opt_in_and_wires_msa_and_templates(
        self, monkeypatch, recording_searchers, mmcif_structure
    ) -> None:
        protein_cls, template_cls = recording_searchers
        _, path = mmcif_structure("protein")
        record = StructureRecord(index=0, name="protein", structure_path=str(path))

        default = record.load_input()
        assert default.error is None
        assert default.msa is None
        assert default.templates is None
        assert protein_cls.instances == [] and template_cls.instances == []

        config = SearchConfig(cache_dir=str(path.parent / "cache"))
        searched = record.load_input(search=config)
        assert searched.error is None
        assert searched.msa is not None
        assert searched.msa["A"].entity_id == "P"
        assert searched.msa["A"].unpaired_sequences == ("AGKSPC", "AGKSPG")
        assert searched.templates == ()
        assert len(protein_cls.instances) == 1
        assert protein_cls.instances[0].calls == [{"P": "AGKSPC"}]
        assert len(template_cls.instances) == 1
        call = template_cls.instances[0].calls[0]
        assert call["query_sequence"] == "AGKSPC"
        assert call["entity_id"] == "P"
        assert call["monomer"] == MonomerType.PROTEIN
        assert call["msa_a3m"] is not None and call["msa_a3m"].startswith(">query")

        without_templates = record.load_input(search=config, search_templates=False)
        assert without_templates.msa is not None
        assert without_templates.templates is None
        assert len(protein_cls.instances) == 2
        assert len(template_cls.instances) == 1

        disabled = record.load_input(search=False)
        assert disabled.msa is None and disabled.templates is None
        assert len(protein_cls.instances) == 2

    def test_explicit_msa_takes_precedence_and_search_failure_is_structured(
        self, monkeypatch, recording_searchers, mmcif_structure, tmp_path
    ) -> None:
        protein_cls, _ = recording_searchers
        _, path = mmcif_structure("protein")
        a3m = tmp_path / "explicit.a3m"
        a3m.write_text(">query\nAGKSPC\n>explicit\nAGKSPD\n", encoding="utf-8")
        record = StructureRecord(
            index=0,
            name="protein",
            structure_path=str(path),
            msa={"path": str(a3m), "entity_id": "P"},
        )
        config = SearchConfig(cache_dir=str(tmp_path / "cache"), templates=False)
        explicit = record.load_input(search=config)
        assert explicit.error is None
        assert explicit.msa is not None
        assert explicit.msa["A"].unpaired_sequences == ("AGKSPC", "AGKSPD")
        assert protein_cls.instances == []

        class FailingProteinSearcher(RecordingProteinSearcher):
            def search(self, queries: dict[str, str]) -> dict[str, Any]:
                fail("search_binary_missing", RequestRef("nhmmer", "missing"))

        monkeypatch.setattr("ofold.search.ProteinMsaSearcher", FailingProteinSearcher)
        with pytest.raises(Exception) as error:
            StructureRecord(index=0, name="protein", structure_path=str(path)).load_input(search=config)
        assert getattr(error.value, "code", None) == "search_binary_missing"

        incomplete = StructureRecord(index=0, name="protein", structure_path=str(path)).load_input(
            search=config, allow_incomplete=True
        )
        assert incomplete.structure is not None
        assert incomplete.error is not None and "search_binary_missing" in incomplete.error
        assert incomplete.msa is None and incomplete.templates is None

    def test_dataset_forwards_search_options(self, monkeypatch, tmp_path, mmcif_structure) -> None:
        from ofold.runners.dataset import InferenceDataset, StructureDataset

        _, path = mmcif_structure("protein")
        seen: list[dict[str, Any]] = []
        original = StructureRecord.load_input

        def spy(self, **kwargs: Any) -> InferenceCase:
            seen.append(kwargs)
            return original(self, **kwargs)

        monkeypatch.setattr(StructureRecord, "load_input", spy)
        config = SearchConfig(cache_dir=str(tmp_path / "cache"), templates=False)
        case = InferenceDataset(path, search=config, search_templates=False)[0]
        assert case.msa is not None and case.templates is None
        assert seen[0]["search"] is config
        assert seen[0]["search_templates"] is False

        # Low-level StructureDataset stays opt-in when search is omitted.
        seen.clear()
        StructureDataset(path, lambda structure, **options: (structure, options), search=None)[0]
        assert seen[0]["search"] is None


class TestRunnerSearchDefaults:
    def test_config_defaults_and_yaml_round_trip(self, tmp_path) -> None:
        config = RunnerConfig({"model": {"architecture": "ofold"}})
        assert config.search.enabled and config.search.msa and config.search.templates

        configured = RunnerConfig(
            {
                "model": {"architecture": "ofold"},
                "search": {
                    "msa": False,
                    "cache_dir": str(tmp_path),
                    "protein": {"email": "user@example.org"},
                    "template": {"max_templates": 2},
                },
            }
        )
        assert not configured.search.msa and configured.search.templates
        assert configured.search.protein.email == "user@example.org"
        assert configured.search.template.max_templates == 2
        assert configured.search.resolved_cache_dir == str(tmp_path)

    @pytest.mark.parametrize(
        ("model_template", "processor_distogram", "expected"),
        [(None, None, False), (object(), None, True), (None, object(), True), (object(), object(), True)],
    )
    def test_supports_templates(self, model_template, processor_distogram, expected) -> None:
        fake = SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(template=model_template)),
            processor=SimpleNamespace(config=SimpleNamespace(template_distogram=processor_distogram)),
        )
        assert Runner._supports_templates(fake) is expected

    def test_supports_templates_with_real_configs(self) -> None:
        fake = SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(template=None)),
            processor=SimpleNamespace(config=OFoldProcessorConfig(template_distogram=None)),
        )
        assert Runner._supports_templates(fake) is False

    def test_build_datasets_enables_search_by_default(self, monkeypatch, tmp_path) -> None:
        import ofold.runners.runner as runner_module

        captured: list[dict[str, Any]] = []

        class FakeInferenceDataset:
            def __init__(self, source: str, **kwargs: Any) -> None:
                captured.append({"source": source, **kwargs})
                self.source = source
                self.kwargs = kwargs

        monkeypatch.setattr(runner_module, "InferenceDataset", FakeInferenceDataset)
        config = RunnerConfig(
            {
                "model": {"architecture": "ofold"},
                "data": {"infer": str(tmp_path / "input.cif")},
                "infer": {"allow_incomplete": True},
            }
        )
        config.boot()

        fake = SimpleNamespace(
            config=config,
            _training=False,
            processor=lambda *args, **kwargs: None,
            cropper=None,
            model=SimpleNamespace(config=SimpleNamespace(template=None)),
        )
        fake.processor.config = SimpleNamespace(template_distogram=None)
        fake._supports_templates = lambda: Runner._supports_templates(fake)
        datasets = Runner.build_datasets(fake)
        assert isinstance(datasets["infer"], FakeInferenceDataset)
        assert captured[0]["source"] == str(tmp_path / "input.cif")
        assert captured[0]["search"] is config.search
        assert config.search.enabled
        assert captured[0]["search_templates"] is False
        assert captured[0]["allow_incomplete"] is True


class TestCliSearchWiring:
    def test_search_config_from_args(self) -> None:
        parser = cli._pred_parser()
        defaults = cli._search_config_from_args(parser.parse_args(["-i", "x.cif", "-m", "model"]))
        assert defaults.enabled and defaults.msa and defaults.templates
        assert defaults.protein.email == ""
        assert defaults.nucleic.dna_databases == ()
        assert defaults.template.max_templates == 4

        configured = cli._search_config_from_args(
            parser.parse_args(
                [
                    "-i",
                    "x.cif",
                    "-m",
                    "model",
                    "--no-search",
                    "--no-msa-search",
                    "--dna-database",
                    "dna-a.fa",
                    "--dna-database",
                    "dna-b.fa",
                    "--seqres-database",
                    "seqres.fa",
                    "--search-cache-dir",
                    "/tmp/cache",
                    "--search-database-dir",
                    "/tmp/db",
                    "--search-email",
                    "user@example.org",
                    "--search-max-templates",
                    "2",
                ]
            )
        )
        assert not configured.enabled
        assert not configured.msa and configured.templates
        assert configured.nucleic.dna_databases == ("dna-a.fa", "dna-b.fa")
        assert configured.template.seqres_database == "seqres.fa"
        assert configured.template.max_templates == 2
        assert configured.protein.email == "user@example.org"
        assert configured.cache_dir == "/tmp/cache"
        assert configured.database_dir == "/tmp/db"

    def test_predict_enables_search_and_template_capability(self, monkeypatch, tmp_path) -> None:
        import ofold.pipelines as pipelines
        import ofold.runners.dataset as dataset_module
        import ofold.runners.infer as infer_module

        calls: list[dict[str, Any]] = []

        class FakeRecord:
            def load_input(self, **kwargs: Any) -> InferenceCase:
                calls.append(kwargs)
                return InferenceCase(index=0, name="case", structure_path="x.cif", error="skipped")

        class FakeFolder:
            def __init__(self, template, distogram) -> None:
                self.model = SimpleNamespace(config=SimpleNamespace(template=template))
                self.processor = SimpleNamespace(config=SimpleNamespace(template_distogram=distogram))

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("no pipeline call expected")

        monkeypatch.setattr(dataset_module, "resolve_records", lambda source: [FakeRecord()])
        monkeypatch.setattr(dataset_module, "build_msa_loader", lambda *args: None)
        monkeypatch.setattr(infer_module, "publish_inference_manifests", lambda output, results: output / "done.jsonl")

        for template, distogram, expected in [
            (None, None, False),
            (object(), None, True),
            (None, object(), True),
        ]:
            calls.clear()
            monkeypatch.setattr(
                pipelines,
                "pipeline",
                lambda *, template=template, distogram=distogram, **kwargs: FakeFolder(template, distogram),
            )
            assert cli.predict(["-i", "x.cif", "-m", "model", "-o", str(tmp_path)]) == 1
            assert calls[0]["search"].enabled is True
            assert calls[0]["search"].msa is True
            assert calls[0]["search"].templates is True
            assert calls[0]["search_templates"] is expected

    def test_predict_preserves_explicit_template_rejection(self, monkeypatch, tmp_path, capsys) -> None:
        import ofold.pipelines as pipelines
        import ofold.runners.dataset as dataset_module

        class FakeRecord:
            def load_input(self, **kwargs: Any) -> InferenceCase:
                return InferenceCase(
                    index=0,
                    name="case",
                    structure_path="x.cif",
                    structure=SimpleNamespace(),
                    templates=(),
                )

        class FakeFolder:
            def __init__(self) -> None:
                self.model = SimpleNamespace(config=SimpleNamespace(template=None))
                self.processor = SimpleNamespace(config=SimpleNamespace(template_distogram=object()))

        monkeypatch.setattr(dataset_module, "resolve_records", lambda source: [FakeRecord()])
        monkeypatch.setattr(dataset_module, "build_msa_loader", lambda *args: None)
        monkeypatch.setattr(pipelines, "pipeline", lambda **kwargs: FakeFolder())
        assert cli.predict(["-i", "x.cif", "-m", "model", "-o", str(tmp_path)]) == 2
        assert "Template evidence requires a model configured with templates" in capsys.readouterr().err


class TestNucleicProcessorEvidence:
    @pytest.mark.parametrize(
        ("kind", "query", "homolog"),
        [
            ("rna", "ACGUAC", "ACGUAG"),
            ("dna", "ACGTAC", "ACGTAG"),
        ],
    )
    def test_msa_features_use_nucleic_chains(self, make_polymer, kind, query, homolog) -> None:
        structure = make_polymer(kind)
        pool = build_msa(
            "P",
            query,
            unpaired=(FastaRecord("homolog", homolog),),
        )
        prepared = OFoldProcessor().prepare_input(structure, msa={"A": pool})
        features = prepared.features
        tokens = features.msa_tokens[0]
        gap = TOKEN_INDEX["-"]
        assert tokens.shape == (2, 6)
        assert (tokens[1] != gap).all()
        assert tokens[1, -1] != tokens[0, -1]
        assert torch.isfinite(features.token_features).all()

    def test_invalid_msa_argument_is_rejected(self, make_polymer) -> None:
        structure = make_polymer("rna")
        pool = build_msa("P", "ACGUAC", unpaired=(FastaRecord("homolog", "ACGUAG"),))
        processor = OFoldProcessor()
        with pytest.raises(InvalidRequestError, match="expected a mapping"):
            processor.prepare_input(structure, msa="pool.a3m")  # type: ignore[arg-type]
        with pytest.raises(InvalidRequestError, match="unknown instance id"):
            processor.prepare_input(structure, msa={"missing": pool})

    @pytest.mark.parametrize("kind", ["protein", "rna", "dna"])
    def test_template_features_use_monomer_backbone_atoms(self, make_polymer, kind) -> None:
        structure = _annotate_author_chain(make_polymer(kind))
        coordinates = chain_coordinates(structure, ["T"])
        template = Template(
            coordinates,
            (TemplateAlignment("P", "A", "T", tuple((index, index) for index in range(6))),),
        )
        prepared = OFoldProcessor().prepare_input(structure, templates=(template,))
        features = prepared.features.template_features
        assert features is not None
        pseudo_beta_mask = features.pseudo_beta_mask[0, 0]
        backbone_mask = features.backbone_frame_mask[0, 0]
        assert pseudo_beta_mask.shape == (6, 6)
        assert bool(pseudo_beta_mask.all())
        assert bool(backbone_mask.all())
        assert features.residue_type_ids[0, 0].tolist() == prepared.context.slots.layout.token_class.tolist()
        assert torch.isfinite(features.unit_vector).all()
        assert torch.isfinite(features.distogram).all()
