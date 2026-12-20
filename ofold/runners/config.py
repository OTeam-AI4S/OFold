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

r"""Configuration values added by the OFold Runner."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import chanfig
import danling as dl
from danling.runners.config import CompileConfig as DanlingCompileConfig
from danling.runners.config import DdpConfig as DanlingDdpConfig

from ..modules.backend.resolve import resolve_config_backend
from ..search import SearchConfig

_INFER_DTYPES = frozenset({"float32", "fp32", "float16", "fp16", "bfloat16", "bf16", "float64", "fp64"})
DEFAULT_EVAL_METRICS: tuple[str, ...] = (
    "lddt",
    "lddt_anchor",
    "rmsd",
    "rmsd_anchor",
    "tm_score",
    "gdt_ts",
    "interchain_lddt",
    "dockq",
    "ligand_rmsd",
    "lddt_pli",
    "lddt_lp",
    "sequence_recovery",
)
SUPPORTED_EVAL_METRICS: frozenset[str] = frozenset(
    {
        *DEFAULT_EVAL_METRICS,
        "lddt_ca",
        "rmsd_ca",
        "fnat",
        "irmsd",
        "lrmsd",
        "clash_count",
    }
)
_EVAL_METRIC_ALIASES: dict[str, str] = {
    "ilddt": "interchain_lddt",
}


class ModelConfig(chanfig.Config):
    r"""Select a fresh OFold model or a repository to fine-tune or infer."""

    architecture: str = ""
    pretrained: str | None = None


class InferConfig(chanfig.Config):
    r"""Configure OFold pipeline inference, execution controls, and output serialization.

    Supply ``seeds`` as a sequence of distinct nonnegative integers in inference order.
    """

    pipeline: str | None = None
    dtype: str | None = None
    seeds: Sequence[int] = ()
    options: chanfig.Config = chanfig.Config()
    output: str | None = None
    allow_incomplete: bool = False
    resume: bool = True

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        if self.pipeline is not None:
            self.pipeline = os.fspath(self.pipeline)
        if self.output is not None:
            self.output = os.fspath(self.output)
        if self.dtype is not None and self.dtype not in _INFER_DTYPES:
            raise ValueError(f"infer.dtype must be one of: {', '.join(sorted(_INFER_DTYPES))}")
        invalid = any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in self.seeds)
        if invalid or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("infer.seeds must contain distinct nonnegative integers")
        self.seeds = tuple(self.seeds)
        if not isinstance(self.options, chanfig.Config):
            self.options = chanfig.Config(self.options)


class EvalConfig(chanfig.Config):
    r"""
    Configure objective and structural/sequence metric evaluation for ``Runner.evaluate`` and ``ofold eval``.

    Examples:
        >>> EvalConfig(metrics="lddt, ilddt, tm_score, lddt").metrics
        ('lddt', 'interchain_lddt', 'tm_score')
    """

    metrics: tuple[str, ...] | str = ()
    objective: bool | None = None
    predictions: str | None = None
    output: str | None = None

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        if self.predictions is not None:
            self.predictions = os.fspath(self.predictions)
        if self.output is not None:
            self.output = os.fspath(self.output)
        raw_metrics = (self.metrics,) if isinstance(self.metrics, str) else self.metrics
        parsed: list[str] = []
        for item in raw_metrics:
            for part in item.split(","):
                token = part.strip().lower()
                if not token:
                    continue
                if token == "all":
                    parsed.extend(DEFAULT_EVAL_METRICS)
                else:
                    canonical = _EVAL_METRIC_ALIASES.get(token, token)
                    if canonical not in SUPPORTED_EVAL_METRICS:
                        raise ValueError(
                            f"eval.metrics got unsupported metric {part!r}; "
                            f"expected 'all' or one of: {', '.join(sorted(SUPPORTED_EVAL_METRICS))}"
                        )
                    parsed.append(canonical)
        self.metrics = tuple(dict.fromkeys(parsed))


def _as_search_config(value: Any) -> SearchConfig:
    r"""Normalize a mapping, config or existing ``SearchConfig`` into a typed search configuration."""
    if isinstance(value, SearchConfig):
        return value
    if isinstance(value, Mapping):
        return SearchConfig(value)
    raise TypeError("search configuration must be a mapping or SearchConfig")


class DdpConfig(DanlingDdpConfig):
    r"""DDP options whose unused-parameter default may follow the objective."""

    find_unused_parameters: bool | None = None  # type: ignore[assignment]


class CompileConfig(DanlingCompileConfig):
    r"""Select whole-model or OFold-defined regional compilation."""

    scope: str = "model"

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        if self.scope not in {"model", "regions"}:
            raise ValueError("compile.scope must be either 'model' or 'regions'")
        if self.scope == "regions":
            if not self.enabled:
                raise ValueError("compile.scope='regions' requires compile.enabled=true")
            if self.fullgraph is not True:
                raise ValueError("compile.scope='regions' requires compile.fullgraph=true")
            if self.dynamic is not True:
                raise ValueError("compile.scope='regions' requires compile.dynamic=true")


class DatasetConfig(chanfig.Config):
    r"""
    Configure one structure-dataset split.

    A split source can be a structure, protein FASTA file, directory, glob, or JSON/JSONL manifest.
    ``assembly`` selects a biological assembly for mmCIF and PDB inputs and targets.
    ``sequences`` supplies sequence-only inputs for the ``foldbench`` evaluation split.
    ``msa_index`` and ``msa_root`` select the indexed MSA
    layout (``pairing.a3m`` / ``non_pairing.a3m`` directories, ``IndexedMsaLoader``).
    """

    source: str | None = None
    sequences: str | None = None
    assembly: str | None = None
    sampling: chanfig.Config | None = None
    msa_index: str | None = None
    msa_root: str | None = None
    processing: chanfig.Config = chanfig.Config()

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        if "structure" in self:
            raise ValueError(
                "data split `structure` options are not supported; apply deterministic structure selection "
                "and CCD completion during offline preparation"
            )
        if self.source is not None:
            self.source = os.fspath(self.source)
        if self.assembly is not None:
            self.assembly = str(self.assembly)
        if self.msa_index is not None:
            self.msa_index = os.fspath(self.msa_index)
        if self.msa_root is not None:
            self.msa_root = os.fspath(self.msa_root)
        if self.sampling is not None and not isinstance(self.sampling, chanfig.Config):
            self.sampling = chanfig.Config(self.sampling)
        if self.sampling is not None and self.sampling.get("index") is not None:
            self.sampling.index = os.fspath(self.sampling.index)
        if "processor" in self:
            raise ValueError("data split processing arguments belong under `processing`, not `processor`")
        if not isinstance(self.processing, chanfig.Config):
            self.processing = chanfig.Config(self.processing)


class DataConfig(chanfig.Config):
    r"""Map split names to [`DatasetConfig`][ofold.runners.DatasetConfig]."""

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        for split, value in tuple(self.items()):
            if isinstance(value, DatasetConfig):
                continue
            if isinstance(value, Mapping):
                self[split] = DatasetConfig(value)
            else:
                self[split] = DatasetConfig(source=os.fspath(value))


class RunnerConfig(dl.RunnerConfig):
    r"""Configure model construction, processing, structure splits, inference, and static ``forward`` arguments."""

    model: ModelConfig = ModelConfig()
    processor: chanfig.Config = chanfig.Config()
    forward: chanfig.Config = chanfig.Config()
    infer_splits: Sequence[str] | str | None = None
    infer: InferConfig = InferConfig()
    eval: EvalConfig = EvalConfig()
    search: SearchConfig = SearchConfig()
    data: DataConfig = DataConfig()
    crop: chanfig.Config | None = None
    objective: chanfig.Config = chanfig.Config()
    model_output: str | None = None
    sample_interactions: bool = False
    ddp: DdpConfig = DdpConfig()
    compile: CompileConfig = CompileConfig()
    gradient_checkpointing: bool = False
    backend: str = "auto"

    def __post_init__(self, *args: Any, **kwargs: Any) -> None:
        super().__post_init__(*args, **kwargs)
        self.data = DataConfig(self.data)
        self.infer = InferConfig(self.infer)
        self.eval = EvalConfig(self.eval)
        self.search = _as_search_config(self.search)
        self.compile = CompileConfig(self.compile)
        resolve_config_backend(self.backend)

    def post(self) -> None:
        r"""Finalize inherited settings and require one model, pipeline, or saved-prediction source."""
        self.data = DataConfig(self.data)
        self.infer = InferConfig(self.infer)
        self.eval = EvalConfig(self.eval)
        self.search = _as_search_config(self.search)
        self.compile = CompileConfig(self.compile)
        super().post()
        resolve_config_backend(self.backend)
        if (
            not self.model.get("pretrained")
            and not self.model.get("architecture")
            and not self.infer.get("pipeline")
            and not self.eval.get("predictions")
        ):
            raise ValueError(
                "select a model, pipeline, or saved predictions with "
                "`model.pretrained`, `model.architecture`, `infer.pipeline`, or `eval.predictions`"
            )
