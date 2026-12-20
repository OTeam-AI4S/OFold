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

r"""The OFold structure prediction pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from os import PathLike
from pathlib import Path
from typing import Any, NamedTuple, Self, cast

import numpy as np
import torch
from numpy.typing import NDArray

from ..chemistry.definitions import ChemicalComponent, ComponentLibrary
from ..data.molecular import AtomSite, ComponentRef
from ..data.structure import Structure
from ..data.validation import pointer_to_index
from ..errors import RequestRef, fail
from ..modules.backend import Backend
from ..msa import MSA, MsaCollection
from ..pipelines.constraints import ContactConstraint
from ..pipelines.generator import resolve_generator, resolve_generators
from ..pipelines.input import StructureInput, resolve_structure_input
from ..pipelines.token_bonds import TokenBond
from ..repository import (
    load_model,
    load_processor,
    repository_staging,
    resolve_repository,
    save_model,
)
from ..results import FoldPrediction, FoldResult, Metric, PairMetric, Score, floating_numpy
from ..templates import Template
from .base import validate_floating_dtype
from .interactions import InteractionConstraints, load_interaction_constraints
from .model import (
    OFoldDistanceRestraintTerm,
    OFoldInput,
    OFoldModel,
    OFoldSamplingOutput,
    OFoldTfgGuidance,
    ofold_confidence_summary,
)
from .preparation import PreparedInput, decode_coordinates
from .processor import (
    OFoldProcessor,
    atom_tokens,
)

_ATOM_METRICS = ("plddt", "resolved_probability")
_CHAIN_METRICS = ("chain_plddt", "chain_ptm", "chain_mean_partner_iptm", "chain_gpde")
_TOKEN_PAIRS = ("pae", "pde")
_CHAIN_PAIRS = ("chain_pair_complex_iptm", "chain_pair_mean_partner_iptm", "chain_pair_gpde", "chain_pair_plddt")
_ANGSTROM = frozenset(("chain_gpde", "pae", "pde", "chain_pair_gpde"))
_PER_SAMPLE = (*_ATOM_METRICS, *_CHAIN_METRICS, *_TOKEN_PAIRS, *_CHAIN_PAIRS)


class OFoldPipeline:
    r"""
    Structure prediction pipeline for OFold.

    Notes:
        Preparation retains ``OFoldPipelineInput`` and its training-free guidance policy. Set ``tfg_guidance`` during
        preparation; forward execution uses that saved policy, and postprocessing decodes the prepared input.
        Preparation uses a NumPy generator for reference-position augmentation; sampling uses a PyTorch generator.

        The model accepts MSA evidence for protein, RNA and DNA chains and aligned protein/RNA/DNA templates.

        Per-call ``num_recycles``, ``num_sampling_steps``, ``num_loop_passes``, ``churn_rate``, and ``step_scale``
        override the saved checkpoint configuration; ``None`` preserves it. Ranking is
        ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash`` with a zero ipTM contribution for a single chain.
    """

    def __init__(
        self,
        *,
        model: OFoldModel,
        processor: OFoldProcessor,
        source: Path | None = None,
    ) -> None:
        if not isinstance(model, OFoldModel) or not isinstance(processor, OFoldProcessor):
            raise TypeError(
                f"{type(self).__name__} requires OFoldModel and OFoldProcessor; "
                f"got ({type(model).__name__}, {type(processor).__name__})"
            )
        processor.validate_model_input_layout(model)
        self.model = model
        self.processor = processor
        self._source = source
        self.model.eval()

    @property
    def source(self) -> Path | None:
        r"""Return the local repository path that supplied this pipeline, or ``None`` for an in-memory pair."""
        return self._source

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: Backend | None = None,
    ) -> Self:
        r"""
        Load the OFold Model and Processor from one repository snapshot.

        Args:
            pretrained_model_name_or_path: Local model repository directory or Hugging Face Hub repository id.
            device: Device to load onto. Defaults to CPU.
            dtype: Floating-point dtype override. ``None`` preserves the restored model dtypes and
                the saved processor output dtype.
            backend: Optional model operator backend.

        Returns:
            A pipeline bound to the loaded Model and Processor.
        """
        resolved = resolve_repository(pretrained_model_name_or_path)
        processor = load_processor(resolved, device=device, dtype=dtype)
        model = load_model(resolved, device=device, dtype=dtype)
        if backend is not None:
            model.set_backend(backend)
        return cls(
            model=cast(OFoldModel, model),
            processor=cast(OFoldProcessor, processor),
            source=resolved,
        )

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Move the bound Model and Processor to one device and dtype.

        Args:
            device: Destination device. ``None`` preserves the current device.
            dtype: Destination floating-point dtype. ``None`` preserves the current dtype.

        Returns:
            This pipeline after in-place placement.
        """
        validate_floating_dtype(dtype)
        self.model.to(device=device, dtype=dtype)
        self.processor.to(device=device, dtype=dtype)
        return self

    def set_backend(self, backend: Backend) -> Self:
        r"""Select the operator backend used by the bound Model."""
        self.model.set_backend(backend)
        return self

    def save(
        self,
        directory: str | PathLike[str],
        *,
        max_shard_size: int | str = "5GB",
    ) -> None:
        r"""
        Save the Model and Processor locally.

        Args:
            directory: Local repository directory.
            max_shard_size: Target model-weight shard size in bytes or as a size string.
                An individual tensor larger than the target is stored in its own shard.
        """
        destination = Path(directory).expanduser()
        with repository_staging(destination) as staging:
            save_model(
                staging,
                model=self.model,
                processor=self.processor,
                max_shard_size=max_shard_size,
            )

    def __call__(self, *args, **kwargs) -> FoldResult:
        return self.fold(*args, **kwargs)

    def prepare(
        self,
        structure: StructureInput,
        *,
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        tfg_guidance: OFoldTfgGuidance | None = None,
        constraints: Sequence[ContactConstraint] = (),
        token_bonds: Sequence[TokenBond | Mapping[str, Any]] = (),
        interaction_constraints: InteractionConstraints | Mapping[str, Any] | str | PathLike[str] | None = None,
        generator: np.random.Generator | None = None,
    ) -> OFoldPipelineInput:
        r"""
        Prepare one structure for OFold.

        Args:
            structure: Structure, protein text or FASTA path, typed polymers, ``Recipe`` or inline recipe
                (see ``resolve_structure_input``).
            library: Component library for building a target. Defaults to the configured CCD.
            components: Additional component definitions for building a target.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein, RNA or DNA chains.
            tfg_guidance: Optional training-free guidance for sampling.
            constraints: Optional explicit user distance restraints. Nonempty constraints enable a
                distance-restraint-only TFG policy when no guidance is supplied.
            token_bonds: Optional covalent token or atom bonds attached or activated on the input structure
                (see ``resolve_structure_input`` and ``apply_token_bonds``).
            interaction_constraints: Optional ``SITE`` and ``CONTACT`` trunk interaction conditioning
                obligations (for models configured with ``interactions``).
            generator: Optional NumPy generator for reference-position augmentation.

        Returns:
            The prepared model input and its target correspondence, together with the sampling guidance.

        Raises:
            InvalidRequestError: ``value_invalid`` for malformed recipes, inputs, or ``token_bonds``.
            InsufficientInformationError: ``component_not_in_library`` when a referenced component lacks a definition.
            ContradictionError: ``read_conflicts`` when definitions or bond declarations conflict, or when the
                prepared structure fails ``OFOLD_GATING``.

        Notes:
            Represented atoms require known elements and formal charges. MSA profiles and deletion means use unique
            unpaired rows. B, Z and U read as D, E and C for protein MSAs, and J and O read as X. Short chains use
            their query only, and otherwise all-gap non-protein rows contain the query. Protein, RNA and DNA
            chains all use their matching sequence alphabet for MSA profiles.

            Token bonds include covalent edges other than neighboring chain junctions, plus explicit recipe and
            ``token_bonds`` edges.

        Examples:
            ```python
            prepared = pipeline.prepare(
                {
                    "entities": [{"id": "A", "protein": "AGSK"}],
                    "token_bonds": [{"first": ["A", 0], "second": ["A", 3]}],
                },
                library=library,
            )
            ```
        """
        effective_guidance = _constraints_guidance(tfg_guidance, constraints)
        parsed_interactions = (
            None if interaction_constraints is None else load_interaction_constraints(interaction_constraints)
        )
        interaction_cfg = self.model.config.interactions
        if (
            parsed_interactions is not None
            and not parsed_interactions.is_empty
            and (interaction_cfg is None or not interaction_cfg.enabled)
        ):
            fail(
                "value_invalid",
                RequestRef("interaction_constraints", "provided"),
                reason="model is not configured with trunk interaction conditioning",
            )
        if isinstance(structure, Structure):
            prepared = self.processor.prepare_input(
                structure,
                msa=msa,
                templates=templates,
                tfg_guidance=effective_guidance,
                constraints=constraints,
                token_bonds=token_bonds,
                library=library,
                components=components,
                interaction_constraints=parsed_interactions,
                interaction_config=interaction_cfg,
                generator=generator,
            )
        else:
            target, _ = resolve_structure_input(
                structure,
                library=library,
                components=components,
                token_bonds=token_bonds,
            )
            prepared = self.processor.prepare_input(
                target,
                msa=msa,
                templates=templates,
                tfg_guidance=effective_guidance,
                constraints=constraints,
                interaction_constraints=parsed_interactions,
                interaction_config=interaction_cfg,
                generator=generator,
            )
        return OFoldPipelineInput(prepared, effective_guidance)

    def forward(
        self,
        prepared: OFoldPipelineInput,
        *,
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        num_loop_passes: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> OFoldSamplingOutput:
        r"""
        Return raw model outputs for the prepared input.

        Notes:
            Sampling uses the guidance retained during preparation.
        """
        torch_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        return self.model.sample(
            prepared.prepared.features,
            num_samples=5 if num_samples is None else num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            num_loop_passes=num_loop_passes,
            churn_rate=churn_rate,
            step_scale=step_scale,
            tfg_guidance=prepared.tfg_guidance,
            generator=torch_generator,
        )

    def postprocess(self, prepared: OFoldPipelineInput, output: OFoldSamplingOutput) -> FoldResult:
        r"""
        Decode structures and confidence from raw model outputs.

        Notes:
            Prepared atom correspondences place coordinates on the target in a new frame. Confidence values use the
            prepared atom, token and chain axes. Ranking is ``0.8 * ipTM + 0.2 * pTM - 100 * has_clash``.
            The ipTM term contributes zero for a single chain.
        """
        prepared_input = prepared.prepared
        model_input = prepared_input.features
        atom_valid = model_input.atom_mask[0].detach().cpu().numpy().astype(bool)
        token_valid = model_input.token_mask[0].detach().cpu().numpy().astype(bool)
        samples = output.coordinates[0].detach().cpu().double().numpy()
        decoded = [decode_coordinates(prepared_input, sample, valid=atom_valid)[0] for sample in samples]
        confidence = ofold_confidence_summary(output, model_input, backend=self.model.backend)
        atom_axis, token_axis, chain_axis = _axes(prepared_input, atom_valid, token_valid)
        contact = floating_numpy(confidence["contact_probability"])
        predictions = []
        for index, structure in enumerate(decoded):
            value = {name: floating_numpy(confidence[name][index]) for name in _PER_SAMPLE}
            scores = {
                "mean_plddt": Score(float(confidence["plddt"][index].mean()), preferred="higher"),
                "gpde": Score(float(confidence["gpde"][index]), unit="angstrom", preferred="lower"),
                "ptm": Score(float(confidence["ptm"][index]), preferred="higher"),
                "iptm": Score(float(confidence["iptm"][index]), preferred="higher"),
                "has_clash": Score(float(confidence["has_clash"][index]), preferred="lower"),
                "ranking_score": Score(float(confidence["ranking_score"][index]), preferred="higher"),
            }
            metrics = {name: Metric(values=value[name], axis=atom_axis) for name in _ATOM_METRICS}
            metrics |= {
                name: Metric(values=value[name], axis=chain_axis, unit="angstrom" if name in _ANGSTROM else None)
                for name in _CHAIN_METRICS
            }
            pair_metrics = {
                name: PairMetric(values=value[name], row_axis=token_axis, column_axis=token_axis, unit="angstrom")
                for name in _TOKEN_PAIRS
            }
            pair_metrics["contact_probs"] = PairMetric(values=contact, row_axis=token_axis, column_axis=token_axis)
            pair_metrics |= {
                name: PairMetric(
                    values=value[name],
                    row_axis=chain_axis,
                    column_axis=chain_axis,
                    unit="angstrom" if name in _ANGSTROM else None,
                )
                for name in _CHAIN_PAIRS
            }
            predictions.append(FoldPrediction(structure, scores, metrics, pair_metrics))
        return FoldResult(predictions=tuple(predictions))

    def fold(
        self,
        structure: StructureInput,
        *,
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        num_samples: int | None = 5,
        num_recycles: int | None = None,
        num_sampling_steps: int | None = None,
        sample_chunk_size: int | None = None,
        num_loop_passes: int | None = None,
        churn_rate: float | None = None,
        step_scale: float | None = None,
        tfg_guidance: OFoldTfgGuidance | None = None,
        constraints: Sequence[ContactConstraint] = (),
        token_bonds: Sequence[TokenBond | Mapping[str, Any]] = (),
        interaction_constraints: InteractionConstraints | Mapping[str, Any] | str | PathLike[str] | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Predict structures for the target with OFold.

        Args:
            structure: Structure, protein text or FASTA path, typed polymers, ``Recipe`` or inline recipe
                (see ``resolve_structure_input``).
            library: Component library for building a target. Defaults to the configured CCD.
            components: Additional component definitions for building a target.
            msa: Optional MSA pools by instance or an exact plan.
            templates: Template evidence aligned to the target's protein, RNA or DNA chains.
            num_samples: Number of coordinate samples. ``None`` uses five.
            num_recycles: Number of trunk passes, including the initial pass. ``None`` uses the configured value.
            num_sampling_steps: Number of diffusion steps. ``None`` uses the configured value.
            num_loop_passes: Number of high-noise token-refiner passes. ``None`` uses the configured value.
            churn_rate: Per-call extra-noise fraction. ``None`` uses the configured value.
            step_scale: Per-call solver-step multiplier. ``None`` uses the configured value.
            tfg_guidance: Training-free chemical guidance. ``None`` disables it. ``OFoldTfgGuidance()`` uses the
                released enabled defaults.
            constraints: Optional explicit user distance restraints. Nonempty constraints enable a
                distance-restraint-only TFG policy when no guidance is supplied.
            token_bonds: Optional covalent token or atom bonds attached or activated on the input structure
                (see ``resolve_structure_input`` and ``apply_token_bonds``).
            interaction_constraints: Optional ``SITE`` and ``CONTACT`` trunk interaction conditioning
                obligations (for models configured with ``interactions``).
            seed: Optional seed for preparation and coordinate sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and coordinate sampling. Mutually exclusive with ``seed``.

        Returns:
            Predictions in sampling order, decoded onto the target in a new coordinate frame. Unpredicted atoms have
                unavailable coordinates. Coordinates, PAE, and PDE are in angstroms. pLDDT is on the ``0--100`` scale.
                gPDE is in angstroms.

        Raises:
            InvalidRequestError: ``value_invalid`` for malformed recipes, inputs, or ``token_bonds``, or mutually
                exclusive ``seed``/``generator`` arguments.
            InsufficientInformationError: ``component_not_in_library`` when a referenced component lacks a definition.
            ContradictionError: ``read_conflicts`` when definitions or bond declarations conflict, or when the
                prepared structure fails ``OFOLD_GATING``.

        Examples:
            ```python
            result = pipeline.fold(
                {"entities": [{"id": "A", "protein": "AGSK"}]},
                token_bonds=[{"first": ["A", 0], "second": ["A", 3]}],
                library=library,
                seed=0,
            )
            ```
        """
        torch_generator, numpy_generator = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=self.processor.config.augment_reference_positions,
        )
        prepared = self.prepare(
            structure,
            library=library,
            components=components,
            msa=msa,
            templates=templates,
            tfg_guidance=tfg_guidance,
            constraints=constraints,
            token_bonds=token_bonds,
            interaction_constraints=interaction_constraints,
            generator=numpy_generator,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_sampling_steps=num_sampling_steps,
            sample_chunk_size=sample_chunk_size,
            num_loop_passes=num_loop_passes,
            churn_rate=churn_rate,
            step_scale=step_scale,
            generator=torch_generator,
        )
        return self.postprocess(prepared, output)


def _constraints_guidance(
    tfg_guidance: OFoldTfgGuidance | None, constraints: Sequence[ContactConstraint]
) -> OFoldTfgGuidance | None:
    r"""Return the guidance policy with distance restraints enabled when constraints are supplied."""
    if not constraints:
        return tfg_guidance
    if tfg_guidance is None:
        return OFoldTfgGuidance(
            vina_steric=None,
            experimental_torsion=None,
            interchain_bond=None,
            pairwise_distance=None,
            chiral_atom=None,
            stereobond=None,
            planar_improper=None,
            linear_bond=None,
            distance_restraints=OFoldDistanceRestraintTerm(),
        )
    if tfg_guidance.distance_restraints is None:
        return replace(tfg_guidance, distance_restraints=OFoldDistanceRestraintTerm())
    return tfg_guidance


def _axes(
    prepared: PreparedInput[OFoldInput], atom_valid: NDArray[np.bool_], token_valid: NDArray[np.bool_]
) -> tuple[tuple[AtomSite, ...], tuple[ComponentRef | AtomSite, ...], tuple[str, ...]]:
    r"""
    The axes of the confidence values: the valid slot atoms, the valid tokens (a residue token is its component, an
    atom token its atom) and the chains (the instances of the valid tokens, in system order).
    """
    system = prepared.context.structure.system
    layout = prepared.context.slots.layout
    owner = pointer_to_index(system.component_atom_ptr)

    def sites(atoms: NDArray[np.int64]) -> list[AtomSite]:
        names = system.text("atom", system.atom_symbol[atoms]).tolist()
        return [AtomSite(r.instance, r.component, n) for r, n in zip(system.component_refs(owner[atoms]), names)]

    atomic = atom_tokens(layout)
    centres = sites(layout.token_centre_atom)
    refs = system.component_refs(layout.token_component)
    tokens = [centre if atom else ref for centre, ref, atom in zip(centres, refs, atomic.tolist())]
    instance = pointer_to_index(system.instance_component_ptr)[layout.token_component[token_valid]]
    chains = system.text("instance", system.instance_symbol[np.unique(instance)]).tolist()
    return (
        tuple(sites(prepared.context.slots.atom[atom_valid])),
        tuple(t for t, valid in zip(tokens, token_valid.tolist()) if valid),
        tuple(chains),
    )


class OFoldPipelineInput(NamedTuple):
    r"""One prepared task and the training-free guidance retained for sampling."""

    prepared: PreparedInput[OFoldInput]
    tfg_guidance: OFoldTfgGuidance | None
