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

r"""Unified training, evaluation, and pipeline inference Runner."""

from __future__ import annotations

import copy
import re
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from math import isfinite
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import danling as dl
import numpy as np
import torch
import torch.distributed as dist
from chanfig import Config
from danling.data import StepProxyLoader
from danling.optim import OPTIMIZERS
from danling.utils import RoundDict
from torch import Tensor, nn
from torch.utils.data import DistributedSampler

from .._version import __version__
from ..data.crop import Cropper, build_cropper
from ..data.structure import Structure
from ..errors import OFoldError
from ..model.base import MODEL_ARCHITECTURE, Model, Processor
from ..model.objective import OFoldLoss
from ..model.pipeline import OFoldPipeline
from ..model.training import after_optimizer_step, interaction_terms, pretraining_batch
from ..modules.backend import Backend
from ..modules.moe import clear_moe_pending_counts
from ..optim import MuonAdamW
from ..pipelines.loading import load_pipeline
from ..repository import (
    load_model,
    load_processor,
    model_values,
    resolve_repository,
)
from .config import DEFAULT_EVAL_METRICS, RunnerConfig
from .dataset import (
    InferenceCase,
    InferenceDataset,
    SampledStructureDataset,
    StructureDataset,
    build_msa_loader,
    collate_with_context,
    load_structure,
    resolve_records,
)
from .environment import inference_backend, runtime_info
from .evaluate import (
    CaseEvaluation,
    evaluate_case_candidates,
    extract_record_candidates,
    index_saved_predictions,
    summarize_case_evaluations,
)
from .infer import (
    InferenceFailure,
    InferenceRecord,
    InferenceShardSampler,
    infer_case,
    publish_inference_manifests,
    publish_json,
    resolve_infer_dtype,
)
from .resume import repository_signature
from .sampling import WeightedEpochSampler, read_sampling_index

OPTIMIZERS.register(MuonAdamW, "ofold_muon_adamw")


class Runner(dl.Runner):
    r"""
    Train, evaluate, and run pipeline inference from a single configuration.

    Training and evaluation splits use ``processor.prepare`` and the built-in scientific
    objective. Inference splits (``data.infer`` or ``infer_splits``) execute the OFold
    pipeline, sharing DanLing's
    device placement, distributed sharding, precision autocast, and compilation lifecycle.

    Args:
        config: Runner, model, processor, inference, and dataset configuration.
        cropper: Optional structural-token crop policy applied only to training splits.
    """

    config: RunnerConfig
    model: nn.Module
    ema: nn.Module | None
    processor: Processor
    pipeline: OFoldPipeline | None
    cropper: Cropper | None

    def __new__(
        cls,
        config: RunnerConfig | Mapping[str, Any],
        *,
        cropper: Cropper | None = None,
    ) -> Any:
        r"""Forward only the config through DanLing's stack-selecting constructor."""
        del cropper
        return super().__new__(cls, config)

    def __init__(
        self,
        config: RunnerConfig | Mapping[str, Any],
        *,
        cropper: Cropper | None = None,
    ) -> None:
        if not isinstance(config, RunnerConfig):
            config = RunnerConfig(config)
        config.boot()

        train_splits, eval_splits, infer_splits = configured_split_roles(config)
        training_enabled = config.get("training") is not False
        active_train_splits = train_splits if training_enabled else set()

        predictions_source = config.eval.predictions
        if predictions_source and config.eval.objective is True:
            raise ValueError("eval.objective cannot be enabled when scoring offline eval.predictions")
        if config.eval.objective is False and eval_splits and not config.eval.metrics and not predictions_source:
            raise ValueError("enable eval.objective or specify eval.metrics for evaluation splits")

        if not active_train_splits and not config.checkpoint and not config.resume and not config.pretrained:
            config.ckpt.enabled = False
            config.ckpt.backend = "file"

        self.pipeline = None
        self._has_model = False
        self._repository: Path | None = None
        self._inference_signature: str | None = None
        self._eval_reports: dict[str, Any] = {}
        self._in_top_level_evaluate = False
        self._training = False
        self._inside_optimizer_step = False
        self._infer_dtype = resolve_infer_dtype(config.infer.dtype)
        self.cropper = cropper if cropper is not None else build_cropper(config.crop)
        if predictions_source and not active_train_splits and not infer_splits:
            super().__init__(config)
            self.model = nn.Identity()
            self.collate_fn = _identity_collate
            return

        repository = _resolve_model_source(config)
        self._has_model = True
        self._repository = repository
        training_model = bool(active_train_splits or (training_enabled and config.get("optim")))
        objective = config.eval.objective
        if objective is None:
            objective = not config.eval.metrics
        if training_model or (eval_splits and not predictions_source and objective):
            self._training = True
            if config.ddp.get("find_unused_parameters") is None:
                config.ddp.find_unused_parameters = True

        super().__init__(config)
        online_metrics = bool(eval_splits and config.eval.metrics and not predictions_source)
        needs_pipeline = bool(infer_splits or online_metrics)
        # Computing loss during evaluation must not change the requested inference precision.
        dtype = None if training_model else self._infer_dtype
        if repository is not None and needs_pipeline:
            pipeline = cast(
                OFoldPipeline,
                load_pipeline(
                    repository,
                    dtype=dtype,
                    backend=cast(Backend, config.backend),
                ),
            )
            self.pipeline = pipeline
            self.model = pipeline.model
            self.processor = copy.copy(pipeline.processor) if self._training else pipeline.processor
        else:
            self.model, self.processor = self._build(repository)
            self.processor.validate_model_input_layout(cast(Model, self.model))
            cast(Model, self.model).set_backend(cast(Backend, config.backend))
            if needs_pipeline:
                if dtype is not None:
                    self.model.to(dtype=dtype)
                    self.processor.to(dtype=dtype)
                self.pipeline = self._build_model_pipeline()

        if self._training:
            if config.gradient_checkpointing:
                cast(Model, self.model).gradient_checkpointing_enable()
            loss_options = {"alpha_bond": 1.0, **dict(config.objective)}
            self.pretraining_objective = OFoldLoss(
                sigma_data=float(cast(Model, self.model).config.denoiser.sigma_data),
                backend=cast(Model, self.model).backend,
                **loss_options,
            )
            self.criterion = self._pretraining_criterion
            forward = {"compute_auxiliary_heads": True, "confidence_rollout_steps": 20}
            forward.update(config.forward)
            self.collate_fn = partial(_runner_collate, collate_fn=pretraining_batch, forward=forward)
        else:
            self.collate_fn = _identity_collate
        self.model.train(bool(active_train_splits))

        self._configure_inference_dataloaders(infer_splits)
        self.datasets.update(self.build_datasets())

    @property
    def infer_splits(self) -> list[str]:
        r"""Configured or default inference split names."""
        configured = self.config.get("infer_splits")
        if configured is not None:
            return self._sorted_unique(configured)
        splits = self.datasets if self.datasets else self.config.data
        train_splits = set(self.train_splits)
        return [split for split in splits if split == "infer" and split not in train_splits]

    @property
    def evaluate_splits(self) -> list[str]:
        r"""Configured or inferred evaluation split names, excluding training and inference splits."""
        configured = self.config.get("evaluate_splits")
        if configured is not None:
            return self._sorted_unique(configured)
        train_splits, _eval_splits, infer_splits = configured_split_roles(self.config)
        splits = set(self.datasets) | set(self.config.data)
        if not splits:
            return []
        excluded = set(self.train_splits) | set(self.infer_splits) | train_splits | infer_splits
        return sorted(split for split in splits if split not in excluded)

    @property
    def _publishes_outputs(self) -> bool:
        # Every FT replica covers the full evaluation set in its own process group.
        return self.fault_tolerance is None or self.fault_tolerance.replica_id == 0

    def auto_restore(self) -> None:
        r"""Offline scoring only reads saved predictions; there are no model weights to restore."""
        if self._has_model or self.pipeline is not None:
            super().auto_restore()

    def materialize_model(self) -> None:
        r"""Materialize the root model, pipeline processors, or OFold-owned compile regions."""
        if not self._training:
            if self.pipeline is not None:
                self.pipeline.to(device=self.device, dtype=self._infer_dtype)
                if self.compiler.enabled:
                    model = self.pipeline.model
                    if self.config.compile.scope == "regions":
                        self._compile_owned_regions(model)
                    else:
                        self.compile_model(model)
            elif self.model is not None:
                self.model = self.materialize_model_values(self.model)
            if self.ema is not None:
                self.ema = self.ema.to(self.device)
            return

        if self.config.compile.scope == "model" or not self.compiler.enabled:
            super().materialize_model()
        else:
            if self.config.stack != "ddp":
                raise NotImplementedError("regional compilation currently requires the ddp runner stack")

            # Regional compilation skips only the root model compile. The caller's
            # DDP policy must still cover DDP construction; PyTorch selects its
            # reducer there, before the regional callables compile lazily.
            with self.compiler.ddp_optimizer():
                compile_enabled = self.compiler.config.enabled
                self.compiler.config.enabled = False
                try:
                    super().materialize_model()
                finally:
                    self.compiler.config.enabled = compile_enabled

            self._compile_owned_regions(cast(Model, self.unwrap(self.model)))

        if self.pipeline is not None:
            self.pipeline.processor.to(device=self.device, dtype=self._infer_dtype)

    def compile_model(self, model: nn.Module) -> nn.Module:
        r"""Compile models shared with the pipeline in place."""
        if (
            self.compiler.enabled
            and not self.config.compile.regions
            and self.pipeline is not None
            and self.pipeline.model is model
        ):
            self.compiler.compile_modules((model,))
            return model
        return super().compile_model(model)

    def update_ema(self) -> None:
        r"""Finalize expert routing before copying or averaging model state."""
        if self._training and self._inside_optimizer_step:
            after_optimizer_step(self.unwrap(self.model), True)
        super().update_ema()

    def optimizer_step(self) -> bool:
        self._inside_optimizer_step = True
        try:
            success = super().optimizer_step()
        finally:
            self._inside_optimizer_step = False
        if self._training and not success:
            after_optimizer_step(self.unwrap(self.model), False)
        return success

    def _pretraining_criterion(self, output: Any, target: Mapping[str, Any]) -> Tensor:
        r"""Record each term and its eligible structures under the shared denominator."""
        result = self.pretraining_objective.terms(output, target["input"], target["target"])
        plans = target["alignment_plans"]
        self.meters["alignment_limited_structures"].update_total(
            sum(bool(plan.limitations) for plan in plans), n=len(plans)
        )
        self.meters["alignment_limitation_count"].update_total(
            sum(len(plan.limitations) for plan in plans), n=len(plans)
        )
        interactions = target.get("interactions")
        if interactions is not None:
            interaction_config = cast(Model, self.unwrap(self.model)).config.interactions
            if interaction_config is None or not interaction_config.enabled:
                raise ValueError("interaction supervision requires an interaction-enabled model")
            conditional = interaction_terms(output, target["input"], interactions, interaction_config)
            result.terms.update(conditional)
            result.loss = (
                result.loss
                + interaction_config.site_loss_weight * conditional["site"].mean
                + interaction_config.contact_loss_weight * conditional["contact"].mean
            )
        for name, term in result.terms.items():
            count = term.values.numel()
            self.meters[f"loss_{name}"].update_total(term.values.detach().sum(), n=count)
            self.meters[f"coverage_{name}"].update_total(term.valid.detach().sum(), n=count)
        return result.loss

    def train_step(self, data: Any) -> tuple[Any, Tensor | None]:
        if not self._training:
            raise ValueError("this Runner was initialized for inference only and has no training objective")
        options = data["input"]
        if (
            options.get("sample_recycles")
            and self.config.seed is not None
            and options.get("msa_indices") is None
            and options.get("generator") is None
        ):
            # Give every rank the same trunk depth, independent of local MSA and crop draws.
            rng = np.random.default_rng([self.config.seed, self.train_state.global_step])
            maximum = options.get("num_recycles")
            if maximum is None:
                maximum = self.unwrap(self.model).config.num_recycles
            depth = int(rng.integers(1, maximum + 1))
            data = {**data, "input": {**options, "num_recycles": depth, "sample_recycles": False}}
        return super().train_step(data)

    def evaluate_step(self, data: Any) -> tuple[Any, Tensor | None]:
        if not self._training:
            raise ValueError("this Runner was initialized without a training/evaluation objective")
        return super().evaluate_step(data)

    def evaluate_epoch(self, split: str = "val") -> RoundDict:
        r"""Evaluate one full split across configured objective loss and/or ``eval.metrics``."""
        if split == "foldbench" and self.config.data[split].sequences:
            from .foldbench import evaluate_foldbench

            return evaluate_foldbench(self, split)
        metrics = self._configured_eval_metrics()
        run_objective = self._should_evaluate_objective()
        result_index = int(getattr(self, "_evaluation_result_index", self.train_state.epoch))
        result = super().evaluate_epoch(split) if run_objective else RoundDict()
        return self._merge_split_evaluation(
            split,
            result,
            run_objective=run_objective,
            metrics=metrics,
            result_index=result_index,
            max_cases=None,
        )

    def evaluate_steps(self, split: str = "val", steps: int | None = None) -> RoundDict:
        r"""Evaluate a step-bounded prefix of ``split`` across objective loss and/or ``eval.metrics``."""
        resolved_steps = self._resolve_evaluation_steps(split, steps)
        metrics = self._configured_eval_metrics()
        run_objective = self._should_evaluate_objective()
        result = super().evaluate_steps(split, steps=resolved_steps) if run_objective else RoundDict()
        if resolved_steps == 0:
            return result
        max_cases = self._resolve_eval_case_budget(split, resolved_steps)
        return self._merge_split_evaluation(
            split,
            result,
            run_objective=run_objective,
            metrics=metrics,
            result_index=int(self.train_state.global_step),
            max_cases=max_cases,
        )

    def evaluate(  # type: ignore[override]
        self,
        splits: Sequence[str] | str | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        r"""
        Evaluate configured objective loss and/or ``ofold.metrics`` structure & sequence scores.

        Delegates per-split work to [`evaluate_epoch`][], which also runs automatically during
        training periodic/epoch evaluations (preferring ``self.ema`` over ``self.model`` when EMA
        is attached), and writes an optional JSON report to ``eval.output``.
        """
        target_splits = self._sorted_unique(splits) if splits is not None else list(self.evaluate_splits)
        metrics = self._configured_eval_metrics()
        for split in target_splits:
            self._eval_reports.pop(split, None)

        previous = self._in_top_level_evaluate
        self._in_top_level_evaluate = True
        try:
            if splits is not None:
                result = super().evaluate(target_splits, *args, **kwargs)
            else:
                result = super().evaluate(*args, **kwargs)
        finally:
            self._in_top_level_evaluate = previous

        if self.config.eval.output and self.is_main_process and self._publishes_outputs:
            if metrics:
                report_splits = {
                    split: self._eval_reports[split] for split in target_splits if split in self._eval_reports
                }
                self._write_eval_output(self.config.eval.output, report_splits)
            else:
                self._write_eval_output(self.config.eval.output, plain_dict(result))
        return result

    def infer_step(self, data: Any) -> list[InferenceRecord]:  # type: ignore[override]
        r"""Execute the bound OFold pipeline on one batch of ``InferenceCase`` items."""
        pipeline = self._require_pipeline()
        cases = list(data) if isinstance(data, Sequence) and not isinstance(data, (str, bytes)) else [data]
        output_dir = self._inference_output_dir(self.split)
        allow_incomplete = bool(self.config.infer.allow_incomplete)

        records: list[InferenceRecord] = []
        with torch.no_grad():
            for case in cases:
                if not isinstance(case, InferenceCase):
                    raise TypeError(f"Expected an InferenceCase on inference split, got {type(case).__name__}")
                records.append(
                    self._infer_case(
                        pipeline,
                        case,
                        output_dir=output_dir,
                        allow_incomplete=allow_incomplete,
                    )
                )
        return records

    def infer(  # type: ignore[override]
        self,
        split: str = "infer",
        *,
        steps: int | None = None,
        stream: bool | None = None,
        manifest: Mapping[str, Any] | None = None,
    ) -> list[InferenceRecord] | Iterator[list[InferenceRecord]]:
        r"""
        Run OFold pipeline inference on ``split`` and publish optional output manifests.

        With ``infer.output``, ``manifest.json`` records this invocation's inference environment and optional
        run metadata from ``manifest``. Candidate structures are written under
        ``structures/`` during ``infer_step`` and ``predictions.jsonl`` /
        ``inference-failures.jsonl`` are published atomically once all batches complete.
        Multiple configured splits use separate ``split-<name>/`` output directories.
        For distributed streaming, exhaust the iterator on every rank to publish the manifests.
        """
        pipeline = self._require_pipeline()
        output_dir = self._inference_output_dir(split) if self._publishes_outputs else None
        self._inference_signature = None
        if (
            output_dir is not None
            and self.config.infer.resume
            and pipeline.source is not None
            and not self._training
            and not self.config.checkpoint
            and not self.config.resume
        ):
            self._inference_signature = repository_signature(
                pipeline.source,
                pipeline="ofold",
                backend=self.config.backend,
                precision=self.precision,
                dtype=self.config.infer.dtype,
            )
        if output_dir is not None and (not self.distributed or self.is_main_process):
            publish_json(
                output_dir / "manifest.json",
                {**(manifest or {}), "ofold_version": __version__, "inference_backend": self._inference_backend()},
            )
        raw = super().infer(split=split, steps=steps, stream=stream)
        if isinstance(raw, list):
            records = cast(list[InferenceRecord], raw)
            if output_dir is not None and (not self.distributed or self.is_main_process):
                publish_inference_manifests(output_dir, records)
            return records

        iterator = cast(Iterator[list[InferenceRecord]], raw)
        if output_dir is None:
            return iterator
        return self._stream_and_publish(iterator, output_dir)

    def build_evaluation_dataloader(self, split: str) -> Any:
        source = dict(self.dataloaders.items())[split]
        dataset = getattr(source, "dataset", None)
        if not isinstance(dataset, StructureDataset):
            return super().build_evaluation_dataloader(split)

        eval_dataset = copy.copy(dataset)
        eval_dataset._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        sampler: Any = self.build_datasampler(eval_dataset, split=split, shuffle=False)
        seed = torch.initial_seed() if self.config.seed is None else int(self.config.seed) + int(self.rank)
        orig_gen = getattr(source, "generator", None)
        gen = torch.Generator().manual_seed(orig_gen.initial_seed() if orig_gen is not None else seed)
        kwargs: dict[str, Any] = {
            name: getattr(source, name)
            for name in (
                "num_workers",
                "collate_fn",
                "pin_memory",
                "timeout",
                "worker_init_fn",
                "multiprocessing_context",
                "prefetch_factor",
                "persistent_workers",
                "pin_memory_device",
                "in_order",
                "snapshot_every_n_steps",
            )
            if hasattr(source, name)
        }
        kwargs["generator"] = gen
        kwargs.update(
            sampler=sampler,
            batch_size=source.batch_size,
            drop_last=source.drop_last,
        )
        loader_cls = cast(Callable[..., Any], type(source))
        return loader_cls(eval_dataset, **kwargs)

    def build_datasampler(self, dataset: Any, *, split: str, shuffle: bool) -> Any:
        if isinstance(dataset, InferenceDataset):
            if self.distributed:
                return InferenceShardSampler(len(dataset), num_replicas=self.world_size, rank=self.rank)
            return super().build_datasampler(dataset, split=split, shuffle=False)

        if self.distributed and split in self.evaluate_splits and split not in self.train_splits:
            # Validation and its collectives cover one replica, including under TorchFT.
            degree, rank = self._evaluation_data_parallel_info()
            return DistributedSampler(dataset, num_replicas=degree, rank=rank, shuffle=shuffle)
        sampler = super().build_datasampler(dataset, split=split, shuffle=shuffle)
        if not isinstance(dataset, SampledStructureDataset):
            return sampler
        if isinstance(sampler, DistributedSampler):
            num_replicas = sampler.num_replicas
            rank = sampler.rank
        else:
            num_replicas = 1
            rank = 0
        return WeightedEpochSampler(
            dataset.weights,
            dataset.num_epoch_samples,
            replacement=dataset.replacement,
            num_replicas=num_replicas,
            rank=rank,
            seed=dataset.sampling_seed,
        )

    def build_datasets(self) -> dict[str, Any]:
        train_splits, _, infer_splits = configured_split_roles(self.config)
        training_enabled = self.config.get("training") is not False
        datasets: dict[str, Any] = {}

        for split, split_config in self.config.data.items():
            if split in train_splits and not training_enabled:
                continue
            source = split_config.source
            if source is None:
                raise ValueError(f"data.{split}.source is required")
            dataset_options = {
                "assembly": split_config.assembly,
                "msa_index": split_config.msa_index,
                "msa_root": split_config.msa_root,
                "search": self.config.search,
                "search_templates": self._supports_templates(),
            }
            if split in infer_splits:
                if split_config.sampling is not None:
                    raise ValueError("weighted sampling is only available for training splits")
                datasets[split] = InferenceDataset(
                    source,
                    include_msa=True,
                    allow_incomplete=bool(self.config.infer.allow_incomplete),
                    **dataset_options,
                )
                continue

            if not self._training:
                continue
            sampling = split_config.sampling
            processor_kwargs = dict(split_config.processing)
            is_train_split = split in train_splits
            interaction_config = cast(Model, self.unwrap(self.model)).config.interactions
            enabled = interaction_config is not None and interaction_config.enabled
            if self.config.sample_interactions and not enabled:
                raise ValueError("sample_interactions requires model interactions.enabled")
            processor = partial(
                _prepare,
                self.processor,
                alignment=True,
                interaction_config=interaction_config if enabled else None,
                sample_interactions=bool(self.config.sample_interactions and is_train_split),
            )
            if self.cropper is not None and is_train_split:
                processor_kwargs = {**processor_kwargs, "cropper": self.cropper}
            if sampling is None:
                datasets[split] = StructureDataset(
                    source,
                    processor,
                    processor_kwargs=processor_kwargs,
                    seed=None if self.config.seed is None else int(self.config.seed),
                    **dataset_options,
                )
                continue
            if not is_train_split:
                raise ValueError("weighted sampling is only available for training splits")
            if not isinstance(sampling, Mapping):
                raise ValueError("data split sampling must be a mapping")
            dataloader = self.config.get("dataloader", {})
            split_dataloader = dataloader.get(split, {})
            if any(dataloader.get(key) is not None for key in ("sampler", "batch_sampler")) or (
                isinstance(split_dataloader, Mapping)
                and any(split_dataloader.get(key) is not None for key in ("sampler", "batch_sampler"))
            ):
                raise ValueError("weighted sampling cannot be combined with a custom sampler or batch_sampler")
            entries = read_sampling_index(sampling["index"])
            datasets[split] = SampledStructureDataset(
                source,
                processor,
                entries,
                num_epoch_samples=sampling.get("num_epoch_samples"),
                replacement=sampling.get("replacement", True),
                sampling_seed=1016 if self.config.seed is None else int(self.config.seed),
                processor_kwargs=processor_kwargs,
                seed=None if self.config.seed is None else int(self.config.seed),
                **dataset_options,
            )
        return datasets

    def _supports_templates(self) -> bool:
        r"""Whether the model or processor can consume template evidence."""
        model_template = getattr(getattr(self.model, "config", None), "template", None)
        processor_distogram = getattr(getattr(self.processor, "config", None), "template_distogram", None)
        return model_template is not None or processor_distogram is not None

    def _discard_pending_optimizer_step(self, remainder: int | None = None) -> None:
        super()._discard_pending_optimizer_step(remainder)
        if self.model is not None:
            clear_moe_pending_counts(self.unwrap(self.model))

    def _configure_inference_dataloaders(self, infer_splits: set[str]) -> None:
        for split in sorted(infer_splits):
            existing = self.config.dataloader.get(split)
            split_cfg = dict(existing) if isinstance(existing, Mapping) else {}
            split_cfg.setdefault("batch_size", 1)
            split_cfg.setdefault("shuffle", False)
            split_cfg.setdefault("drop_last", False)
            self.config.dataloader[split] = split_cfg

    def _build_model_pipeline(self) -> OFoldPipeline:
        target_model = cast(Model, self.unwrap(self.model))
        pipeline_processor = copy.copy(self.processor).to(device=self.device, dtype=self._infer_dtype)
        return OFoldPipeline(
            model=cast(Any, target_model),
            processor=cast(Any, pipeline_processor),
            source=self._repository,
        )

    def _require_pipeline(self) -> OFoldPipeline:
        if self.pipeline is None:
            self.pipeline = self._build_model_pipeline()
        self.pipeline.processor.to(device=self.device, dtype=self._infer_dtype)
        return self.pipeline

    def _configured_eval_metrics(self) -> tuple[str, ...]:
        metrics = tuple(self.config.eval.metrics)
        if not metrics and self.config.eval.predictions:
            metrics = DEFAULT_EVAL_METRICS
        return metrics

    def _should_evaluate_objective(self) -> bool:
        return self._training and self.config.eval.objective is not False and not self.config.eval.predictions

    def _resolve_evaluation_steps(self, split: str, steps: int | None) -> int:
        if steps is None:
            total_steps = self.steps
            if total_steps is None:
                raise ValueError("cannot infer evaluation steps: step budget is unavailable; pass `steps`")
            resolved = max(total_steps // 20, 1)
            if split in self.dataloaders:
                loader_len = self._loader_length(self.dataloaders[split])
                if loader_len is not None and loader_len > 0:
                    resolved = min(resolved, loader_len)
        else:
            resolved = steps
        if resolved < 0:
            raise ValueError(f"invalid steps: expected a non-negative value, got {resolved}")
        return resolved

    def _resolve_eval_case_budget(self, split: str, steps: int) -> int:
        batch_size = 1
        if split in self.dataloaders:
            loader_bs = getattr(self.dataloaders[split], "batch_size", None)
            if isinstance(loader_bs, int) and loader_bs > 0:
                batch_size = loader_bs
        else:
            split_dl = self.config.dataloader.get(split)
            cfg_bs = (split_dl.get("batch_size") if isinstance(split_dl, Mapping) else None) or (
                self.config.dataloader.get("batch_size")
            )
            if isinstance(cfg_bs, int) and cfg_bs > 0:
                batch_size = cfg_bs
        return steps * batch_size * self.world_size

    def _active_eval_model(self) -> nn.Module:
        target = self.ema if self.ema is not None else self.model
        unwrapped = self.unwrap(target)
        inner = getattr(unwrapped, "module", None)
        if not isinstance(unwrapped, Model) and isinstance(inner, nn.Module):
            unwrapped = self.unwrap(inner)
        return unwrapped

    def _resolve_evaluation_pipeline(self) -> tuple[OFoldPipeline, list[tuple[nn.Module, bool]]]:
        pipeline = self._require_pipeline()
        restorations: list[tuple[nn.Module, bool]] = []
        seen: set[int] = set()
        for candidate in (self.ema, self.model):
            if isinstance(candidate, nn.Module) and id(candidate) not in seen:
                seen.add(id(candidate))
                restorations.append((candidate, candidate.training))
                candidate.eval()

        active_model = self._active_eval_model()
        if id(active_model) not in seen:
            seen.add(id(active_model))
            restorations.append((active_model, active_model.training))
            active_model.eval()

        if self.ema is not None and pipeline.model is not active_model:
            # Preserve the selected model and processor options while evaluating the shadow weights.
            pipeline = copy.copy(pipeline)
            pipeline.model = active_model
        return pipeline, restorations

    def _inference_backend(self) -> dict[str, object]:
        r"""Describe this runner's model execution settings."""
        return inference_backend(
            self.device, dtype=self._infer_dtype, precision=self.precision, backend=self.config.backend
        )

    def _write_eval_output(self, output: str, splits: Mapping[str, Any]) -> None:
        r"""Keep the scoring environment separate from any online inference."""
        destination = Path(output).expanduser().resolve()
        if destination.suffix.lower() != ".json":
            destination /= "evaluation.json"
        report: dict[str, Any] = {"ofold_version": __version__, "device": str(self.device), "splits": splits}
        if self._configured_eval_metrics():
            report["score_backend"] = runtime_info((self.device,))
            if not self.config.eval.predictions:
                report["inference_backend"] = self._inference_backend()
        else:
            report["score_backend"] = self._inference_backend()
        publish_json(destination, report)

    def _merge_split_evaluation(
        self,
        split: str,
        result: RoundDict,
        *,
        run_objective: bool,
        metrics: Sequence[str],
        result_index: int,
        max_cases: int | None,
    ) -> RoundDict:
        if not metrics:
            return result
        flat_metrics, split_report = self._evaluate_split_metrics(split, metrics, max_cases=max_cases)
        if run_objective:
            objective_scalars = {
                str(key): float(value) for key, value in plain_dict(result).items() if isinstance(value, (int, float))
            }
            if objective_scalars:
                split_report["summary"]["objective"] = objective_scalars
        result.update(flat_metrics)
        if flat_metrics:
            self.write_result(RoundDict(flat_metrics), split, result_index)
        self._eval_reports[split] = split_report
        if (
            not self._in_top_level_evaluate
            and self.config.eval.output
            and self.is_main_process
            and self._publishes_outputs
        ):
            self._write_eval_output(self.config.eval.output, self._eval_reports)
        return result

    def _evaluate_split_metrics(
        self,
        split: str,
        metrics: Sequence[str],
        *,
        max_cases: int | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        if split not in self.config.data or self.config.data[split].source is None:
            raise ValueError(f"data.{split}.source is required for evaluation")
        split_config = self.config.data[split]
        dataset = self.datasets.get(split)
        records = dataset.records if dataset is not None else resolve_records(split_config.source)
        if max_cases is not None:
            records = records[: max(0, max_cases)]
        allow_incomplete = bool(self.config.infer.allow_incomplete)
        predictions_source = self.config.eval.predictions
        saved_index = (
            index_saved_predictions(predictions_source, records, allow_incomplete=allow_incomplete)
            if predictions_source
            else None
        )

        pipeline: OFoldPipeline | None = None
        msa_loader = None
        restorations: list[tuple[nn.Module, bool]] = []
        if saved_index is None:
            pipeline, restorations = self._resolve_evaluation_pipeline()
            msa_loader = (
                dataset.msa_loader
                if dataset is not None
                else build_msa_loader(split_config.msa_index, split_config.msa_root)
            )

        indices = InferenceShardSampler(len(records), num_replicas=self.world_size, rank=self.rank)

        local_evaluations: list[CaseEvaluation] = []
        try:
            with torch.no_grad():
                for case_idx in indices:
                    record = records[case_idx]
                    input_error = None
                    suppress_top1 = False
                    if saved_index is not None:
                        reference = record.load_reference(assembly=split_config.assembly)
                        saved_rows = saved_index.get(record.name, [])
                        if not saved_rows and not allow_incomplete:
                            raise ValueError(f"Missing saved predictions for evaluation case {record.name!r}")
                        all_ranked = bool(saved_rows) and all(
                            score is not None and isfinite(score) for _, _, score, _ in saved_rows
                        )
                        top1_index = (
                            max(range(len(saved_rows)), key=lambda idx: float(saved_rows[idx][2] or 0.0))
                            if all_ranked
                            else (0 if len(saved_rows) == 1 else None)
                        )
                        candidates = []
                        load_errors: list[str] = []
                        for row_idx, (seed_lbl, sample_lbl, rank_score, pred_path) in enumerate(saved_rows):
                            try:
                                structure = load_structure(str(pred_path))
                            except (OSError, OFoldError) as exc:
                                if not allow_incomplete:
                                    raise
                                load_errors.append(f"{type(exc).__name__}: {exc}")
                                if row_idx == top1_index or top1_index is None:
                                    suppress_top1 = True
                                continue
                            candidates.append((seed_lbl, sample_lbl, rank_score, structure))
                        if load_errors:
                            input_error = "; ".join(load_errors)
                    else:
                        assert pipeline is not None
                        case = record.load_input(
                            assembly=split_config.assembly,
                            msa_loader=msa_loader,
                            allow_incomplete=allow_incomplete,
                            search=self.config.search,
                            search_templates=self._supports_templates(),
                        )
                        input_error = case.error
                        if input_error is not None and case.structure is None and record.target_path is None:
                            # The failed input is also the implicit reference. Keep the case without reopening it.
                            local_evaluations.append(
                                CaseEvaluation(
                                    index=record.index,
                                    case_id=record.name,
                                    reference_path=record.reference_path,
                                    top1=dict.fromkeys(metrics),
                                    best=dict.fromkeys(metrics),
                                    error=input_error,
                                )
                            )
                            continue
                        reference = record.load_reference(assembly=split_config.assembly, structure=case.structure)
                        prediction = self._infer_case(
                            pipeline,
                            case,
                            output_dir=None,
                            allow_incomplete=allow_incomplete,
                        )
                        candidates = extract_record_candidates(prediction)
                    evaluation = evaluate_case_candidates(
                        case_index=record.index,
                        case_id=record.name,
                        reference_path=record.reference_path,
                        reference=reference,
                        candidates=candidates,
                        metrics=metrics,
                        device=self.device,
                    )
                    if suppress_top1:
                        evaluation = replace(evaluation, top1=dict.fromkeys(metrics, None))
                    if input_error is not None:
                        evaluation = replace(evaluation, error=input_error)
                    local_evaluations.append(evaluation)
        finally:
            for module, was_training in reversed(restorations):
                module.train(was_training)

        if self.distributed and dist.is_available() and dist.is_initialized():
            gathered: list[list[CaseEvaluation] | None] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local_evaluations)
            all_evaluations = [item for group in gathered if group is not None for item in group]
        else:
            all_evaluations = local_evaluations
        return summarize_case_evaluations(all_evaluations, metrics)

    def _infer_case(
        self,
        pipeline: OFoldPipeline,
        case: InferenceCase,
        *,
        output_dir: Path | None,
        allow_incomplete: bool,
    ) -> InferenceRecord:
        if case.error is not None:
            return InferenceRecord(
                index=case.index,
                case_id=case.name,
                structure_path=case.structure_path,
                results={},
                failures=(InferenceFailure(case_id=case.name, error=case.error),),
            )
        assert case.structure is not None

        if case.templates is not None and pipeline.model.config.template is None:
            message = "Template evidence requires a model configured with templates"
            if not allow_incomplete:
                raise ValueError(message)
            return InferenceRecord(
                index=case.index,
                case_id=case.name,
                structure_path=case.structure_path,
                results={},
                failures=(InferenceFailure(case_id=case.name, error=f"ValueError: {message}"),),
            )

        options = dict(self.config.infer.options)
        seeds = self.config.infer.seeds
        if seeds:
            seed_plan: Sequence[int | None] = seeds
        elif "seed" in options:
            seed_plan = (int(options.pop("seed")),)
        elif "generator" not in options and self.config.seed is not None:
            seed_plan = (int(self.config.seed),)
        else:
            seed_plan = (None,)

        return infer_case(
            pipeline,
            case,
            seeds=seed_plan,
            options=options,
            output_dir=output_dir if self._publishes_outputs else None,
            allow_incomplete=allow_incomplete,
            signature=self._inference_signature,
            infer_context=self.infer_context,
            retain_results=not (self.distributed and output_dir is not None),
        )

    def _compile_owned_regions(self, model: Model) -> None:
        r"""Compile the region groups declared by one native model."""
        groups = model.compilation_region_groups()
        if not groups:
            raise ValueError(f"{type(model).__name__} does not define compilation regions")
        for group in groups:
            self.compiler.compile_modules(group)

    def _inference_output_dir(self, split: str) -> Path | None:
        r"""Resolve the output directory for one configured inference split."""
        if not self.config.infer.output:
            return None
        output_dir = Path(self.config.infer.output).expanduser().resolve()
        if len(self.infer_splits) > 1:
            output_dir /= f"split-{quote(split, safe='')}"
        return output_dir

    def _stream_and_publish(
        self,
        iterator: Iterator[list[InferenceRecord]],
        output_dir: Path,
    ) -> Iterator[list[InferenceRecord]]:
        r"""Yield each batch while collecting only its manifest metadata."""
        collected: list[InferenceRecord] = []
        for batch in iterator:
            collected.extend(replace(item, results={}) for item in batch)
            yield batch
        if not self.distributed:
            publish_inference_manifests(output_dir, collected)
            return

        gathered: list[list[InferenceRecord] | None] | None = (
            [None] * dist.get_world_size() if self.is_main_process else None
        )
        dist.gather_object(collected, gathered, dst=0)
        if gathered is not None:
            records = [item for group in gathered if group is not None for item in group]
            publish_inference_manifests(output_dir, sorted(records, key=lambda record: record.index))

    def _build(self, repository: Path | None) -> tuple[Model, Processor]:
        if repository is not None:
            loaded_processor = load_processor(repository)
            model = load_model(repository)
            return model, loaded_processor

        from ..model.config import OFoldConfig, OFoldProcessorConfig
        from ..model.model import OFoldModel
        from ..model.processor import OFoldProcessor

        values = {key: value for key, value in self.config.model.items() if key not in {"architecture", "pretrained"}}
        model = OFoldModel(OFoldConfig(values))
        processor = OFoldProcessor.from_model(model)
        processor_values = dict(self.config.processor)
        if not processor_values:
            return model, processor

        defaults = cast(Config, processor.config)
        merged = Config(defaults.dict()).merge(processor_values)
        return model, OFoldProcessor(
            OFoldProcessorConfig(merged.dict()), device=processor.device, dtype=processor.dtype
        )

    def _set_loader_epoch(self, loader: Any, epoch: int) -> None:
        sampler = getattr(loader, "sampler", None)
        if isinstance(sampler, WeightedEpochSampler):
            epoch = max(epoch, sampler.epoch)
        super()._set_loader_epoch(loader, epoch)
        if isinstance(loader, StepProxyLoader):
            return
        loader.dataset.set_epoch(epoch)


def _identity_collate(batch: list[Any]) -> list[Any]:
    return batch


def _runner_collate(
    batch: list[Any],
    *,
    collate_fn: Callable[[list[Any]], dict[str, Any]],
    forward: Mapping[str, Any],
) -> Any:
    if batch and isinstance(batch[0], InferenceCase):
        return batch
    return collate_with_context(batch, collate_fn=collate_fn, forward=forward)


def configured_split_roles(config: RunnerConfig) -> tuple[set[str], set[str], set[str]]:
    all_splits = set(config.data.keys())
    train_splits = (
        set(Runner._sorted_unique(config.train_splits)) if config.train_splits is not None else ({"train"} & all_splits)
    )
    infer_splits = (
        set(Runner._sorted_unique(config.infer_splits))
        if config.infer_splits is not None
        else ({"infer"} & (all_splits - train_splits))
    )
    eval_splits = (
        set(Runner._sorted_unique(config.evaluate_splits))
        if config.evaluate_splits is not None
        else (all_splits - train_splits - infer_splits)
    )
    return train_splits, eval_splits, infer_splits


def _resolve_model_source(config: RunnerConfig) -> Path | None:
    r"""Select one model repository and validate any declared architecture."""
    model, infer = config.model, config.infer
    source = model.pretrained or infer.pipeline
    if not source:
        architecture = model.architecture.lower()
        if architecture != MODEL_ARCHITECTURE:
            raise ValueError(f"unsupported model architecture {model.architecture!r}; expected {MODEL_ARCHITECTURE!r}")
        return None
    if model.pretrained and infer.pipeline:
        first = Path(model.pretrained).expanduser().absolute()
        second = Path(infer.pipeline).expanduser().absolute()
        if first != second:
            raise ValueError("model.pretrained and infer.pipeline must refer to the same repository")
    if config.processor:
        raise ValueError("a repository loads its published Processor config; drop the processor overrides")
    overrides = sorted(key for key in model if key not in {"architecture", "pretrained"})
    if overrides:
        raise ValueError(f"a repository loads its published Model config; drop the model override(s) {overrides}")

    repository = resolve_repository(source)
    model_values(repository)
    if model.architecture and model.architecture.lower() != MODEL_ARCHITECTURE:
        raise ValueError(
            f"model.architecture {model.architecture!r} does not match repository architecture {MODEL_ARCHITECTURE!r}"
        )
    return repository


def plain_dict(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): plain_dict(v) for k, v in value.items()}
    if isinstance(value, Tensor):
        value = float(value.detach().cpu().item()) if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [plain_dict(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


_warned_alignment_limitations: set[str] = set()


def _prepare(
    processor: Any,
    structure: Structure,
    *,
    target: Structure | None = None,
    alignment: bool = False,
    interaction_config: Any = None,
    sample_interactions: bool = False,
    **options: Any,
) -> tuple[Any, ...]:
    r"""Prepare one example, using the source structure as truth when no explicit target is supplied."""
    target = structure if target is None else target
    if alignment:
        if interaction_config is not None:
            options["interaction_config"] = interaction_config
        prepared = processor.prepare_input(structure, **options)
        truth, plan = processor.prepare_alignment(target, prepared=prepared)
        for limitation in plan.limitations:
            category = re.sub(r"\d+", "#", limitation)
            if category not in _warned_alignment_limitations:
                _warned_alignment_limitations.add(category)
                warnings.warn(f"training alignment is limited: {limitation}", RuntimeWarning, stacklevel=2)
        if interaction_config is None:
            return prepared.features, truth, plan

        from ..model.interactions import (
            ResolvedInteractions,
            resolve_interaction_constraints,
            sample_training_interactions,
        )
        from ..model.layout import OFOLD_LAYOUT, token_layout

        slots = prepared.context.slots
        system = prepared.context.structure.system
        explicit = options.get("interaction_constraints")
        if explicit is not None:
            resolved = resolve_interaction_constraints(
                explicit,
                system,
                slots.layout,
                config=interaction_config,
                device=processor.device,
                dtype=processor.dtype,
            )
        elif sample_interactions:
            if target is not structure:
                raise ValueError("sampling interactions with an independent target is not supported")
            resolved = sample_training_interactions(
                prepared.context.structure,
                slots.layout,
                full_layout=token_layout(system, OFOLD_LAYOUT),
                config=interaction_config,
                generator=options.get("generator"),
                device=processor.device,
                dtype=processor.dtype,
            )
            prepared.features.interaction_pair = resolved.pair.unsqueeze(0)
        else:
            resolved = ResolvedInteractions(pair=prepared.features.interaction_pair.squeeze(0))
        if resolved.sites or resolved.contacts:
            if target is not structure:
                raise ValueError("interaction supervision with an independent target is not supported")
            atom_sets = [atoms for site in resolved.sites for atoms in (site.source_atoms, site.partner_atoms)] + [
                atoms for contact in resolved.contacts for atoms in (contact.atoms_i, contact.atoms_j)
            ]
            ambiguous = any(
                {int(mapping[atom]) for atom in atoms} != set(atoms)
                for group in plan.chain_swaps
                for mapping in group
                for atoms in atom_sets
            )
            for group in plan.atoms:
                first, last = int(group.atoms[0]), int(group.atoms[-1])
                for row in group.permutations:
                    if any(
                        {int(row[atom - first]) if first <= atom <= last else int(atom) for atom in atoms} != set(atoms)
                        for atoms in atom_sets
                    ):
                        ambiguous = True
            if ambiguous:
                raise ValueError("interaction supervision with ambiguous chain or atom alignment is not supported")
        return prepared.features, truth, plan, (resolved, slots)
    prepared, truth = processor.prepare(structure, target=target, **options)
    return prepared.features, truth
