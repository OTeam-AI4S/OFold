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

r"""Input preparation for OFold."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ..chemistry.definitions import ChemicalComponent, ComponentLibrary
from ..chemistry.rdkit import ConstraintFeatures, constraint_features
from ..data.crop import Cropper, crop_token_layout
from ..data.molecular import ELEMENTS, BondKind, BondOrigin, EntityType, MolecularSystem, MonomerType
from ..data.structure import Structure
from ..data.tokenization import (
    CLASS_MONOMER,
    TOKEN_INDEX,
    TOKENS,
    Encoding,
    TokenLayout,
    encode_sequence,
    polymer_monomer_type,
    token_classes,
)
from ..data.validation import pointer_to_index
from ..errors import InsufficientInformationError, RequestRef, UnsupportedError, fail
from ..modules.functional import coordinate_distogram
from ..modules.geometry import uniform_random_rotation
from ..msa import MSA, MsaCollection, msa_rows, pair_msas, unique_rows
from ..msa.alignment import instance_monomer
from ..pipelines.constraints import ContactConstraint, resolve_constraint_atoms
from ..pipelines.token_bonds import TokenBond, apply_token_bonds, parse_token_bonds, token_bond_atom_pairs
from ..provenance import Records, known
from ..templates import Template, resolve_template, template_alignment_frames, template_atoms
from .base import Model, Processor
from .config import (
    OFoldAtomFeaturesConfig,
    OFoldInteractionConfig,
    OFoldProcessorConfig,
    OFoldTemplateConfig,
    OFoldTemplateDistogramConfig,
)
from .interactions import (
    InteractionConstraints,
    empty_interaction_pair,
    load_interaction_constraints,
    resolve_interaction_constraints,
)
from .layout import (
    OFOLD_LAYOUT,
    atom_token_index,
    model_tokens,
    slot_map,
    token_frames,
    token_layout,
    token_representatives,
)
from .model import (
    OFoldInput,
    OFoldModel,
    OFoldStructureTarget,
    OFoldTemplateFeatures,
    OFoldTfgFeatures,
    OFoldTfgGuidance,
)
from .preparation import (
    GatingPolicy,
    PreparationContext,
    PreparationRecord,
    PreparedInput,
    SlotMap,
    component_records,
    gate,
    missing_reference,
    reference_conformer_features,
)
from .processing import preparation_generator, project_model_coordinates, project_model_features
from .targets import StructureTarget, SymmetryPolicy, TruthState, prepare_target

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA
OFOLD_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
OFOLD_SYMMETRY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)
_GAP = TOKEN_INDEX["-"]
# OFold pools ambiguous or uncommon protein letters into these MSA classes.
_MSA_TOKEN_ALIASES = np.arange(len(TOKENS), dtype=np.uint8)
_MSA_TOKEN_ALIASES[[TOKEN_INDEX[letter] for letter in "BZUJO"]] = [TOKEN_INDEX[letter] for letter in "DECXX"]
_MSA_LETTER_CLASSES = {
    monomer: _MSA_TOKEN_ALIASES[encode_sequence("".join(map(chr, range(128))), monomer)]
    for monomer in (_PROTEIN, _RNA, _DNA)
}
_METALS = frozenset({3, 4, *range(11, 14), *range(19, 32), *range(37, 52), *range(55, 85), *range(87, 119)})
# Van der Waals radii by atomic number (RDKit's periodic table, as upstream).
_VDW_RADII = np.array(
    (0.0, 1.2, 1.4, 2.2, 1.9, 1.8, 1.7, 1.6, 1.55, 1.5, 1.54, 2.4, 2.2, 2.1, 2.1, 1.95, 1.8, 1.8, 1.88, 2.8, 2.4)
    + (2.3, 2.15, 2.05, 2.05, 2.05, 2.05, 2.0, 2.0, 2.0, 2.1, 2.1, 2.1, 2.05, 1.9, 1.9, 2.02, 2.9, 2.55, 2.4, 2.3)
    + (2.15, 2.1, 2.05, 2.05, 2.0, 2.05, 2.1, 2.2, 2.2, 2.25, 2.2, 2.1, 2.1, 2.16, 3.0, 2.7, 2.5, 2.48, 2.47)
    + (2.45, 2.43, 2.42, 2.4, 2.38, 2.37, 2.35, 2.33, 2.32, 2.3, 2.28, 2.27, 2.25, 2.2, 2.1, 2.05, 2.0, 2.0, 2.05)
    + (2.1, 2.05, 2.2, 2.3, 2.3, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.4, 2.0, 2.3)
    + (2.0,) * 26
)


class OFoldProcessor(Processor):
    r"""
    Prepare structures for OFold.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.
    """

    config_class = OFoldProcessorConfig
    config: OFoldProcessorConfig

    def __init__(
        self,
        config: OFoldProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        seed: int | None = None,
    ) -> None:
        if config is None:
            config = self.config_class()
        elif seed is not None:
            config = config.copy()
        if seed is not None:
            config.seed = seed
        self.config = config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: OFoldModel,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        template = model.config.template
        distogram = None if template is None else OFoldTemplateDistogramConfig(num_bins=template.num_distogram_bins)
        interactions = bool(model.config.interactions is not None and model.config.interactions.enabled)
        config = cls.config_class(
            template_distogram=distogram,
            atom_features=model.config.atom_features.dict(),
            interactions=interactions,
        )
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast(OFoldModel, model).config
        template = config.template
        distogram = self.config.template_distogram
        expected = None if template is None else template.num_distogram_bins
        actual = None if distogram is None else distogram.num_bins
        if actual != expected:
            fail("value_invalid", RequestRef("template_distogram.num_bins", str(actual)), model=expected)
        if self.config.atom_features != config.atom_features:
            fail(
                "value_invalid",
                RequestRef("atom_features", str(self.config.atom_features.dict())),
                model_atom_features=config.atom_features.dict(),
            )
        uses_interactions = bool(config.interactions is not None and config.interactions.enabled)
        if bool(self.config.interactions) != uses_interactions:
            fail("value_invalid", RequestRef("interactions", str(self.config.interactions)), model=uses_interactions)

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        tfg_guidance: bool | OFoldTfgGuidance | None = False,
        constraints: Sequence[ContactConstraint] = (),
        token_bonds: Sequence[TokenBond | Mapping[str, Any]] = (),
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
        interaction_constraints: InteractionConstraints | Mapping[str, Any] | str | PathLike[str] | None = None,
        interaction_config: OFoldInteractionConfig | None = None,
        cropper: Cropper | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[OFoldInput]:
        r"""
        Prepare model features from one structure.

        Args:
            structure: Structure to fold.
            msa: MSA pools by instance, an exact plan, or ``None``. Unknown instance IDs are ignored.
                Use pools for protein, RNA and DNA chains with at least ``config.min_evidence_chain_length``
                residues. Cropping with MSA evidence requires pools.
            templates: Templates aligned to the structure. The first ``config.max_templates`` aligned templates
                are used for each protein, RNA or DNA chain with more than four residues.
            tfg_guidance: Whether to prepare geometry for training-free guidance.
            constraints: Explicit user distance restraints. Nonempty constraints prepare TFG geometry even when
                ``tfg_guidance`` is false.
            token_bonds: Optional covalent token or atom bonds attached or activated on ``structure`` before feature
                preparation (see ``apply_token_bonds``).
            library: Optional component library used when ``token_bonds`` requires rebuilding ``structure``.
            components: Optional caller-supplied component definitions used when ``token_bonds`` requires rebuilding.
            interaction_constraints: Optional ``SITE``/``CONTACT`` trunk conditioning obligations.
            interaction_config: Optional model interaction configuration for strict feature validation.
            cropper: Optional training crop. Requires ``generator``.
            generator: Random generator for cropping and reference-position augmentation.

        Returns:
            Model features and their correspondence to the input structure.

        Raises:
            InvalidRequestError: ``value_invalid`` when ``templates`` is supplied without ``template_distogram``,
                when ``cropper`` is supplied without ``generator`` (``request_invalid_generator``), or when
                ``token_bonds`` is malformed or cannot be resolved on ``structure``.
            InsufficientInformationError: ``component_not_in_library`` when rebuilding for ``token_bonds`` requires
                an unknown component definition.
            ContradictionError: ``read_conflicts`` when rebuilding for ``token_bonds`` encounters conflicting
                definitions or bond declarations, or when ``structure`` fails ``OFOLD_GATING``.

        Examples:
            ```python
            prepared = OFoldProcessor().prepare_input(
                structure,
                token_bonds=[{"first": ["A", 0], "second": ["A", 3]}],
                library=library,
            )
            ```
        """
        if templates and self.config.template_distogram is None:
            fail("value_invalid", RequestRef("templates", "provided"), invariant="template_distogram_configured")
        if interaction_constraints is not None and not self.config.interactions:
            parsed_interactions = load_interaction_constraints(interaction_constraints)
            if not parsed_interactions.is_empty:
                fail(
                    "value_invalid",
                    RequestRef("interaction_constraints", "provided"),
                    invariant="interactions_configured",
                )
        return self._prepare(
            structure,
            msa=msa,
            templates=templates,
            tfg_guidance=tfg_guidance,
            constraints=constraints,
            token_bonds=token_bonds,
            library=library,
            components=components,
            interaction_constraints=interaction_constraints,
            interaction_config=interaction_config,
            cropper=cropper,
            generator=generator,
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[OFoldInput],
    ) -> OFoldStructureTarget:
        r"""
        Align coordinate truth to an existing prepared input.

        Args:
            target: Independent truth in the task's Cartesian frame.
            prepared: Input features and correspondence returned by ``prepare_input``.

        Returns:
            The coordinate target with measured coordinates in ``float64`` precision.
                This step uses the existing input correspondence.
        """
        self._validate_prepared(prepared)
        truth = prepare_target(
            prepared,
            target,
            symmetry=OFOLD_SYMMETRY,
        )
        return self._target_tensors(prepared, truth)

    def prepare_alignment(self, target: Structure, *, prepared: PreparedInput[OFoldInput]):
        r"""Prepare full-axis truth and a chemically checked training alignment plan.

        Independent truth must have a complete, chemically equivalent atom mapping.
        Unaddressed atoms retain their observations to allow matching cropped copies.
        """
        from .alignment_plan import build_alignment_plan

        self._validate_prepared(prepared)
        truth = prepare_target(prepared, target, symmetry=OFOLD_SYMMETRY, retain_unaddressed=True)
        return self._target_tensors(prepared, truth), build_alignment_plan(prepared, target)

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed

    def _prepare(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None,
        tfg_guidance: bool | OFoldTfgGuidance | None,
        constraints: Sequence[ContactConstraint],
        interaction_constraints: InteractionConstraints | Mapping[str, Any] | str | PathLike[str] | None = None,
        interaction_config: OFoldInteractionConfig | None = None,
        token_bonds: Sequence[TokenBond | Mapping[str, Any]] = (),
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
        cropper: Cropper | None,
        templates: Sequence[Template] = (),
        generator: np.random.Generator | None,
    ) -> PreparedInput[OFoldInput]:
        if cropper is not None and generator is None:
            fail("request_invalid_generator", RequestRef("generator", "None"))
        parsed_bonds = parse_token_bonds(token_bonds)
        if parsed_bonds:
            structure, _ = apply_token_bonds(structure, parsed_bonds, library=library, components=components)
        system = structure.system
        layout = token_layout(system, OFOLD_LAYOUT)
        extra_bond_pairs = token_bond_atom_pairs(system, parsed_bonds, layout=layout) if parsed_bonds else None
        if cropper is not None:
            layout = crop_token_layout(structure, layout, cropper, generator=generator)
        slots = slot_map(system, layout)
        accepted = gate(structure, slots, OFOLD_GATING)
        references, charges, sources, embedded = reference_conformer_features(
            structure, slots, embed=missing_reference(system), seed=self.seed
        )
        tokens, losses = model_tokens(system, layout)
        plan = _msa_plan(
            msa,
            system,
            layout,
            cropped=cropper is not None,
            max_msa_depth=self.config.max_msa_depth,
            min_evidence_chain_length=self.config.min_evidence_chain_length,
        )
        torch_generator = preparation_generator(generator) if self.config.augment_reference_positions else None
        features = _features(
            system,
            slots,
            tokens,
            references,
            charges,
            plan,
            augment=self.config.augment_reference_positions,
            generator=torch_generator,
            device=self.device,
            dtype=self.dtype,
            atom_features_config=self.config.atom_features,
            min_evidence_chain_length=self.config.min_evidence_chain_length,
            extra_bond_pairs=extra_bond_pairs,
        )
        placed = _placed(features, device=self.device, dtype=self.dtype)
        modality = _atom_modality(system, slots)
        placed["atom_modality"] = torch.from_numpy(modality).to(self.device).unsqueeze(0)
        names = system.text("atom", system.atom_symbol[slots.atom])
        center = ((modality == 1) & (names == "CA")) | (np.isin(modality, (2, 3)) & (names == "C1'"))
        placed["plddt_center_mask"] = torch.from_numpy(center).to(self.device).unsqueeze(0)
        slot_for_atom = np.full(len(system.atom_symbol), -1, dtype=np.int64)
        bound_slots = np.flatnonzero(slots.atom >= 0)
        slot_for_atom[slots.atom[bound_slots]] = bound_slots
        canonical_centers = layout.token_centre_atom
        pae_centers = np.full(len(canonical_centers), -1, dtype=np.int64)
        has_center = canonical_centers >= 0
        pae_centers[has_center] = slot_for_atom[canonical_centers[has_center]]
        placed["pae_center_atom_index"] = torch.from_numpy(pae_centers).to(self.device).unsqueeze(0)
        distogram = self.config.template_distogram
        placed["template_features"] = (
            None
            if distogram is None
            else _template_features(
                templates,
                system,
                layout,
                self.device,
                self.dtype,
                max_templates=self.config.max_templates,
                min_evidence_chain_length=self.config.min_evidence_chain_length,
                distogram_config=distogram,
            )
        )
        placed["tfg_features"] = (
            _tfg_features(system, slots, self.device, self.dtype, constraints=constraints)
            if bool(tfg_guidance) or constraints
            else None
        )
        if interaction_constraints is not None:
            parsed_interactions = load_interaction_constraints(interaction_constraints)
            resolved_interactions = resolve_interaction_constraints(
                parsed_interactions,
                system,
                layout,
                config=interaction_config,
                device=self.device,
                dtype=self.dtype,
            )
            if parsed_interactions.is_empty and not self.config.interactions:
                placed["interaction_pair"] = None
            else:
                placed["interaction_pair"] = project_model_features(
                    resolved_interactions.pair,
                    torch.ones_like(resolved_interactions.pair, dtype=torch.bool),
                    dtype=self.dtype,
                    feature="OFold prepared interaction_pair",
                ).unsqueeze(0)
        elif self.config.interactions:
            placed["interaction_pair"] = empty_interaction_pair(
                len(layout.token_component), device=self.device, dtype=self.dtype
            ).unsqueeze(0)
        else:
            placed["interaction_pair"] = None
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom]] = sources
        return PreparedInput(
            OFoldInput(**placed, batch_size=[]),  # type: ignore[call-arg]
            PreparationContext(
                structure,
                slots,
                PreparationRecord(
                    Records.concat((component_records("encoding_loss", losses.component), accepted, embedded)),
                    conformers,
                ),
                spec=self.preparation_spec,
            ),
        )

    def _target_tensors(self, prepared: PreparedInput[OFoldInput], target: StructureTarget) -> OFoldStructureTarget:
        r"""The model's tensor target: canonical truth on the full atom axis and the stated resolution."""
        observed = torch.from_numpy(target.truth == TruthState.OBSERVED)
        stated = target.resolution is not None
        system = prepared.context.structure.system
        slots = prepared.context.slots.atom
        inverse = np.full(len(system.atom_symbol), -1, dtype=np.int64)
        valid_slots = np.flatnonzero(slots >= 0)
        if len(np.unique(slots[valid_slots])) != len(valid_slots):
            raise ValueError("OFold atom slots must map uniquely to canonical atoms")
        inverse[slots[valid_slots]] = valid_slots
        edges = system.edge_index.astype(np.int64)
        selected = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
        selected &= (inverse[edges] >= 0).all(axis=0)
        pairs = inverse[edges[:, selected]].T
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        bond_index = torch.from_numpy(pairs.T.copy()).to(self.device).unsqueeze(0)
        # Bond eligibility is static; the objective intersects this mask with
        # the observations after the training correspondence has been chosen.
        bond_mask = torch.ones((1, len(pairs)), dtype=torch.bool, device=self.device)
        return OFoldStructureTarget(  # type: ignore[call-arg]
            coordinates=project_model_coordinates(
                torch.from_numpy(target.coordinates.copy()), observed, feature="OFold targets"
            )
            .to(self.device)
            .unsqueeze(0),
            coordinate_mask=observed.to(self.device).unsqueeze(0),
            resolution=torch.tensor([target.resolution if stated else -1.0], dtype=self.dtype, device=self.device),
            resolution_mask=torch.tensor([stated], device=self.device),
            truth_state=torch.from_numpy(target.truth.copy()).to(self.device).unsqueeze(0),
            coordinate_evidence=torch.from_numpy(target.coordinate_evidence.copy()).to(self.device).unsqueeze(0),
            resolved_label_mask=torch.from_numpy(target.resolved_label_mask.copy()).to(self.device).unsqueeze(0),
            bond_atom_index=bond_index,
            bond_mask=bond_mask,
            batch_size=[1],
        )


def atom_tokens(layout: TokenLayout) -> NDArray[np.bool_]:
    r"""Per token, whether it is one atom of a per-atom tokenized component."""
    return ~layout.token_is_residue


def _atom_names(system: MolecularSystem, atoms: NDArray[np.int64]) -> list[str]:
    r"""Atom names in four characters; a longer or non-printable name becomes its element and a per-instance count."""
    names = system.text("atom", system.atom_symbol[atoms]).tolist()
    instance = pointer_to_index(system.instance_component_ptr)[
        pointer_to_index(system.component_atom_ptr)[atoms]
    ].tolist()
    elements = system.atomic_number[atoms].tolist()
    counts: dict[tuple[int, str], int] = {}
    encoded = []
    for name, owner, number in zip(names, instance, elements):
        if len(name) > 4 or any(not 32 <= ord(character) < 96 for character in name):
            element = ELEMENTS[number].upper()
            counts[owner, element] = counts.get((owner, element), 0) + 1
            name = f"{element}{counts[owner, element]}"
        encoded.append(name)
    return encoded


def _msa_chains(system: MolecularSystem, min_evidence_chain_length: int) -> NDArray[np.bool_]:
    r"""Per instance, whether its MSA is read for protein, RNA and DNA chains."""
    return np.isin(instance_monomer(system), (_PROTEIN, _RNA, _DNA)) & (
        np.diff(system.instance_component_ptr) >= min_evidence_chain_length
    )


def _msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    cropped: bool,
    max_msa_depth: int,
    min_evidence_chain_length: int,
) -> MsaCollection | None:
    r"""Pair eligible pools or use an explicit plan unchanged."""
    if msa is None:
        return None
    if not isinstance(msa, MsaCollection):
        if not isinstance(msa, Mapping):
            fail(
                "value_invalid",
                RequestRef("msa", type(msa).__name__),
                reason="expected a mapping of instance id to MSA or an MsaCollection",
            )
        names = system.symbols()["instance"]
        instances = np.unique(pointer_to_index(system.instance_component_ptr)[layout.token_component])
        read = {
            names[int(system.instance_symbol[i])]
            for i in instances[_msa_chains(system, min_evidence_chain_length)[instances]]
        }
        pools = {name: msa[name] for name in msa if name in read}
        return pair_msas(pools, system, layout, max_rows=max_msa_depth)
    if cropped:
        fail("msa_plan_with_crop", RequestRef("msa", "MsaCollection"))
    if msa.row_pairing.shape[0] > max_msa_depth:
        fail("msa_plan_too_deep", RequestRef("msa", str(msa.row_pairing.shape[0])), limit=max_msa_depth)
    return msa


def _msa_features(
    plan: MsaCollection | None, system: MolecularSystem, layout: TokenLayout, min_evidence_chain_length: int
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Build MSA tokens, deletion counts, profiles, and deletion means on the token axis.

    Profiles and deletion means use unique unpaired rows, including the query. Protein-letter aliases are applied
    after identifying unique rows.
    """
    pointer = system.instance_component_ptr
    token_instance = pointer_to_index(pointer)[layout.token_component]
    position = layout.token_component - pointer[token_instance]
    monomer = instance_monomer(system)
    used = _msa_chains(system, min_evidence_chain_length)
    num_tokens = len(token_instance)
    if plan is None:
        token, deletions = layout.token_class[None], np.zeros((1, num_tokens), dtype=np.int64)
    else:
        rows = msa_rows(plan, system, layout)
        token, deletions = rows.token, rows.deletions.astype(np.int64)
    token = _MSA_TOKEN_ALIASES[token].astype(np.int64)
    token[1:, ~used[token_instance]] = _GAP
    deletions[:, ~used[token_instance]] = 0
    profile = np.eye(len(TOKENS))[_MSA_TOKEN_ALIASES[layout.token_class]]
    deletion_mean = np.zeros(num_tokens)
    entity = system.text("entity", system.entity_symbol)[system.instance_entity]
    target_instance_ids = None if plan is None else plan.target_instance_ids
    for column, pool in enumerate(() if plan is None else plan.msas):
        if target_instance_ids is None:
            instances = np.flatnonzero(entity == pool.entity_id)
        else:
            instances = system.instance_index([target_instance_ids[column]])
        unique = unique_rows(np.array(pool.unpaired_sequences, dtype="S"))
        letters = np.frombuffer("".join(pool.unpaired_sequences[r] for r in unique).encode(), dtype=np.uint8)
        letters = letters.reshape(len(unique), -1)
        for instance in instances[used[instances]].tolist():
            classes = _MSA_LETTER_CLASSES[MonomerType(int(monomer[instance]))][letters]
            width = classes.shape[1]
            counts = np.bincount((np.arange(width) * len(TOKENS) + classes).ravel(), minlength=width * len(TOKENS))
            covered = np.flatnonzero(token_instance == instance)
            profile[covered] = (counts.reshape(width, len(TOKENS)) / len(unique))[position[covered]]
            deletion_mean[covered] = pool.unpaired_deletion_counts[unique].mean(axis=0)[position[covered]]
    for instance in np.unique(token_instance[monomer[token_instance] != _PROTEIN]).tolist():
        columns = np.flatnonzero(token_instance == instance)
        gapped = (token[:, columns] == _GAP).all(axis=1)
        token[np.ix_(gapped, columns)] = token[0, columns]
    return token, deletions, profile, deletion_mean


def _token_bonds(
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    dtype: torch.dtype = torch.float32,
    extra_pairs: NDArray[np.int64] | None = None,
) -> Tensor:
    r"""
    ``[N, N]``: 1 between two tokens a KNOWN covalent edge joins, except an edge between two polymer components that
    are neighbours in one chain (unless originated from ``BondOrigin.RECIPE`` for a non-forward-backbone link, or
    listed in ``extra_pairs``) or inside one standard polymer residue (upstream inference keeps every other
    polymer–polymer bond, e.g. a disulfide, with polymer–ligand, ligand–ligand and the internal bonds of a
    non-standard residue tokenized per atom).
    """
    s = system.arrays()
    first, second = s["edge_index"].astype(np.int64)
    component = pointer_to_index(s["component_atom_ptr"])
    instance = pointer_to_index(s["instance_component_ptr"])
    entity = s["instance_entity"][instance][component]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    a_component, b_component = component[first], component[second]
    adj_same_inst = (instance[a_component] == instance[b_component]) & (np.abs(a_component - b_component) == 1)
    is_recipe = s["bond_origin"] == BondOrigin.RECIPE
    forward_backbone = np.zeros(len(first), dtype=bool)
    adj_recipe = np.flatnonzero(adj_same_inst & is_recipe)
    if len(adj_recipe):
        atom_names = system.text("atom", s["atom_symbol"])
        symbols = system.symbols()
        pt_names = symbols.get("polymer_type", ())
        pt_code = s["entity_polymer_type"]
        pt_known = known(s["entity_polymer_type_state"])
        for edge in adj_recipe.tolist():
            ent_idx = int(entity[first[edge]])
            code = int(pt_code[ent_idx])
            ptype = str(pt_names[code]) if bool(pt_known[ent_idx]) and 0 <= code < len(pt_names) else None
            monomer = polymer_monomer_type(ptype)
            if a_component[edge] < b_component[edge]:
                left_atom, right_atom = str(atom_names[first[edge]]), str(atom_names[second[edge]])
            else:
                left_atom, right_atom = str(atom_names[second[edge]]), str(atom_names[first[edge]])
            if (monomer == MonomerType.PROTEIN and left_atom in ("C", "CG", "CD") and right_atom == "N") or (
                monomer in (MonomerType.DNA, MonomerType.RNA) and left_atom == "O3'" and right_atom == "P"
            ):
                forward_backbone[edge] = True
    explicit = is_recipe & ~(adj_same_inst & forward_backbone)
    if extra_pairs is not None and len(extra_pairs):
        n_atoms = max(len(s["atom_symbol"]), 1)
        edge_keys = np.minimum(first, second) * n_atoms + np.maximum(first, second)
        extra_keys = np.minimum(extra_pairs[:, 0], extra_pairs[:, 1]) * n_atoms + np.maximum(
            extra_pairs[:, 0], extra_pairs[:, 1]
        )
        explicit = explicit | np.isin(edge_keys, extra_keys)
    adjacent = adj_same_inst & ~explicit
    standard = token_classes(system).encoding[a_component] == Encoding.EXACT
    internal = (a_component == b_component) & standard
    junction = polymer[first] & polymer[second] & (adjacent | internal)
    covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
    a, b = layout.atom_token[first], layout.atom_token[second]
    linked = covalent & ~junction & (a >= 0) & (b >= 0) & (a != b)
    bonds = torch.zeros(len(layout.token_component), len(layout.token_component), dtype=dtype)
    bonds[torch.from_numpy(a[linked]), torch.from_numpy(b[linked])] = 1
    bonds[torch.from_numpy(b[linked]), torch.from_numpy(a[linked])] = 1
    return bonds


def _reference_positions(
    references: NDArray[np.float64], space: NDArray[np.int64], *, augment: bool, generator: torch.Generator | None
) -> Tensor:
    r"""
    Each reference space centred on its atoms, then (with ``augment``) translated by U(-1, 1)³ and rotated by a
    uniform rotation, as upstream's ``random_transform``.
    """
    spaces, group = np.unique(space, return_inverse=True)
    centres = np.zeros((len(spaces), 3))
    np.add.at(centres, group, references)
    positions = torch.from_numpy(references - (centres / np.bincount(group)[:, None])[group])
    if augment and len(spaces):
        translation = torch.empty(len(spaces), 3, dtype=positions.dtype).uniform_(-1.0, 1.0, generator=generator)
        rotation = uniform_random_rotation(len(spaces), dtype=positions.dtype, generator=generator)
        index = torch.from_numpy(group)
        positions = torch.einsum("aj,akj->ak", positions + translation[index], rotation[index])
    return positions


def _frames(
    system: MolecularSystem, slots: SlotMap, positions: Tensor, space: NDArray[np.int64]
) -> tuple[Tensor, Tensor]:
    r"""
    Per token, its three frame slots and whether the frame is usable. A residue token uses its named frame atoms
    (all present, sine ≥ 1e-8); an atom token its two nearest atoms of the same reference space around itself, as
    upstream (sine of the angle at least that of a 25° deviation).
    """
    layout = slots.layout
    slot_of = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    slot_of[slots.atom] = np.arange(len(slots.atom))
    frames = slot_of[token_frames(system, layout, OFOLD_LAYOUT)]
    named = (frames[:, 0] != frames[:, 1]) & (frames[:, 1] != frames[:, 2]) & (frames[:, 0] != frames[:, 2])
    atomic = atom_tokens(layout)
    frames[~atomic & ~named] = -1
    coordinates = positions.numpy()
    for token in np.flatnonzero(atomic).tolist():
        centre = slot_of[layout.token_centre_atom[token]]
        neighbours = np.flatnonzero(space == space[centre])
        neighbours = neighbours[neighbours != centre]
        if len(neighbours) < 2:
            frames[token] = -1
            continue
        distance = ((coordinates[neighbours] - coordinates[centre]) ** 2).sum(axis=-1)
        nearest = neighbours[np.argsort(distance, kind="stable")[:2]]
        frames[token] = (nearest[0], centre, nearest[1])
    selected = torch.from_numpy(np.maximum(frames, 0))
    first = positions[selected[:, 0]] - positions[selected[:, 1]]
    second = positions[selected[:, 2]] - positions[selected[:, 1]]
    length = torch.linalg.vector_norm(first, dim=-1) * torch.linalg.vector_norm(second, dim=-1)
    sine = torch.from_numpy(np.where(atomic, (1 - (1 - 0.0937) ** 2) ** 0.5, 1e-8))
    usable = (length > 1e-16) & (torch.linalg.vector_norm(torch.linalg.cross(first, second), dim=-1) >= sine * length)
    return torch.from_numpy(frames), usable & torch.from_numpy((frames >= 0).all(axis=1))


def _atom_modality(system: MolecularSystem, slots: SlotMap) -> NDArray[np.int64]:
    r"""Resolve molecule type from native entity and component evidence, not token encoding."""
    atom_component = pointer_to_index(system.component_atom_ptr)
    component_instance = pointer_to_index(system.instance_component_ptr)
    component_entity = system.instance_entity[component_instance]
    types = np.zeros(len(system.component_symbol), dtype=np.int64)
    known_entity = known(system.entity_type_state[component_entity])
    polymer = known_entity & (system.entity_type[component_entity] == EntityType.POLYMER)
    types[known_entity & ~polymer] = 4
    names = system.symbols().get("polymer_type", ())
    for component in np.flatnonzero(polymer):
        entity = component_entity[component]
        monomer = MonomerType.NONE
        if known(system.component_monomer_type_state[component]):
            monomer = MonomerType(system.component_monomer_type[component])
        if monomer == MonomerType.NONE and known(system.entity_polymer_type_state[entity]):
            code = int(system.entity_polymer_type[entity])
            if 0 <= code < len(names):
                monomer = polymer_monomer_type(str(names[code]))
        types[component] = {MonomerType.PROTEIN: 1, MonomerType.DNA: 2, MonomerType.RNA: 3}.get(monomer, 0)
    return types[atom_component[slots.atom]]


def _features(
    system: MolecularSystem,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    plan: MsaCollection | None,
    *,
    augment: bool,
    device: torch.device,
    dtype: torch.dtype,
    atom_features_config: OFoldAtomFeaturesConfig,
    min_evidence_chain_length: int,
    generator: torch.Generator | None,
    extra_bond_pairs: NDArray[np.int64] | None = None,
) -> dict[str, Tensor]:
    r"""Build the model tensors for one prepared structure."""
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    num_atoms, num_tokens = len(atom), len(layout.token_component)
    atom_component = pointer_to_index(s["component_atom_ptr"])
    component_instance = pointer_to_index(s["instance_component_ptr"])
    token_instance = component_instance[layout.token_component]
    entity = s["instance_entity"]
    copy = system.instance_entity_ordinal
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    slot_of = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of[atom] = np.arange(num_atoms)

    space = atom_component[atom]
    positions = _reference_positions(references, space, augment=augment, generator=generator)
    frame_atom_index, frame_mask = _frames(system, slots, positions, space)
    names = _atom_names(system, atom)
    characters = torch.tensor(
        [[min(63, max(0, ord(c) - 32)) for c in name.ljust(4)[:4]] for name in names], dtype=torch.long
    ).reshape(num_atoms, 4)
    atomic_number = torch.from_numpy(s["atomic_number"][atom].astype(np.int64))
    reference_mask = torch.ones(num_atoms, dtype=torch.bool)
    element_vocab_size = atom_features_config.element_vocab_size
    atom_name_vocab_size = atom_features_config.atom_name_vocab_size
    name_features = F.one_hot(characters, atom_name_vocab_size)
    atom_features = torch.cat(
        (
            reference_mask[:, None].to(dtype=dtype),
            F.one_hot(atomic_number - 1, element_vocab_size).to(dtype=dtype),
            name_features.reshape(num_atoms, 4 * atom_name_vocab_size).to(dtype=dtype),
        ),
        dim=-1,
    )
    msa_tokens, deletions, profile, deletion_mean = _msa_features(plan, system, layout, min_evidence_chain_length)
    token_features = torch.cat(
        (
            F.one_hot(torch.from_numpy(tokens), len(TOKENS)).to(dtype=dtype),
            torch.from_numpy(profile).to(dtype=dtype),
            torch.from_numpy(deletion_mean)[:, None].to(dtype=dtype),
        ),
        dim=-1,
    )
    return {
        "token_mask": torch.ones(num_tokens, dtype=torch.bool),
        "residue_index": torch.from_numpy(layout.token_component - s["instance_component_ptr"][token_instance]),
        "chain_index": torch.from_numpy(token_instance),
        "entity_index": torch.from_numpy(entity[token_instance].astype(np.int64)),
        "symmetry_index": torch.from_numpy(copy[token_instance]),
        "token_index": torch.arange(num_tokens),
        "atom_features": atom_features,
        "atom_to_token": torch.from_numpy(slots.token),
        "atom_mask": torch.ones(num_atoms, dtype=torch.bool),
        "reference_positions": project_model_coordinates(
            positions, reference_mask, dtype=dtype, feature="OFold prepared references"
        ),
        "reference_space_id": torch.from_numpy(space),
        "atom_token_index": torch.from_numpy(atom_token_index(system, slots, OFOLD_LAYOUT)),
        "token_representative_atom_index": torch.from_numpy(
            slot_of[token_representatives(system, layout, OFOLD_LAYOUT)]
        ),
        "frame_atom_index": frame_atom_index,
        "frame_mask": frame_mask,
        "token_features": token_features,
        "reference_mask": reference_mask,
        "reference_charges": torch.from_numpy(charges).to(dtype=dtype)[:, None],
        "token_bonds": _token_bonds(system, layout, dtype=dtype, extra_pairs=extra_bond_pairs),
        "msa_tokens": torch.from_numpy(msa_tokens),
        "msa_deletion_counts": torch.from_numpy(deletions),
        "atom_is_polymer": torch.from_numpy(polymer[component_instance[space]]),
        "atom_index": torch.from_numpy(atom.copy()),
    }


def _placed(features: dict[str, Tensor], *, device: torch.device, dtype: torch.dtype) -> dict[str, Tensor | None]:
    r"""Every tensor on ``device`` with a leading batch axis; floating features projected to ``dtype``."""
    placed: dict[str, Tensor | None] = {}
    for name, value in features.items():
        if value.is_floating_point() and name != "reference_positions":
            value = project_model_features(
                value, torch.ones_like(value, dtype=torch.bool), dtype=dtype, feature=f"OFold prepared {name}"
            )
        placed[name] = value.to(device=device).unsqueeze(0)
    return placed


def _template_features(
    templates: Sequence[Template],
    system: MolecularSystem,
    layout: TokenLayout,
    device: torch.device,
    dtype: torch.dtype,
    *,
    max_templates: int,
    min_evidence_chain_length: int,
    distogram_config: OFoldTemplateDistogramConfig,
) -> OFoldTemplateFeatures:
    r"""
    Per protein, RNA and DNA chain of more than four residues, fill up to ``max_templates`` of the four template
    slots. Unaligned tokens in a filled slot read gap. Empty features use gap in slot 0 and ``A`` in the remaining
    slots. Pair masks keep token pairs placed in one frame of one template.

    Protein residues gather ``N, CA, C, CB``; nucleic residues gather ``C4', C1', C3', C1'`` into the same four-slot
    layout so the shared geometry reads ``C1'`` as the frame origin and pseudo-beta with ``C1' -> C3'`` and
    ``C1' -> C4'`` spanning the backbone frame.
    """
    num_template_slots = OFoldTemplateConfig.num_template_slots
    if not 0 <= max_templates <= num_template_slots:
        fail("value_invalid", RequestRef("max_templates", str(max_templates)), bounds=(0, num_template_slots))
    pointer = system.instance_component_ptr
    token_instance = pointer_to_index(pointer)[layout.token_component]
    position = layout.token_component - pointer[token_instance]
    chosen: dict[int, list] = {}
    for index, template in enumerate(templates):
        resolved = resolve_template(template, system, monomer_types=(_PROTEIN, _RNA, _DNA))
        placed: dict[int, list] = {}
        for alignment, frame in zip(resolved, template_alignment_frames(resolved)):
            chain = template.coordinates.chains[alignment.template_instance_id]
            placed.setdefault(alignment.target_instance_index, []).append((chain, alignment.residue_pairs, frame))
        for instance, alignments in placed.items():
            slots = chosen.setdefault(instance, [])
            if pointer[instance + 1] - pointer[instance] >= min_evidence_chain_length and len(slots) < max_templates:
                slots.append((index, alignments))
    num_tokens = len(token_instance)
    positions = np.zeros((num_template_slots, num_tokens, 4, 3))
    present = np.zeros((num_template_slots, num_tokens, 4), dtype=bool)
    residue = np.full((num_template_slots, num_tokens), TOKEN_INDEX["A"], dtype=np.int64)
    residue[0] = _GAP
    frame_of = np.full((num_template_slots, num_tokens), -1, dtype=np.int64)
    packed: dict[tuple[int, int], int] = {}
    for instance, slots in chosen.items():
        tokens = np.flatnonzero(token_instance == instance)
        for slot, (index, alignments) in enumerate(slots):
            residue[slot, tokens] = _GAP
            for chain, pairs, frame in alignments:
                packed_frame = packed.setdefault((index, frame), len(packed))
                for target, source in pairs:
                    hit = tokens[position[tokens] == target]
                    monomer = MonomerType(int(CLASS_MONOMER[int(chain.token_class[source])]))
                    atom_names = ("C4'", "C1'", "C3'", "C1'") if monomer in (_RNA, _DNA) else ("N", "CA", "C", "CB")
                    positions[slot, hit], present[slot, hit] = template_atoms(chain, source, atom_names)
                    residue[slot, hit] = chain.token_class[source]
                    frame_of[slot, hit] = packed_frame
    work_dtype = torch.promote_types(dtype, torch.float32)
    pseudo_beta, pseudo_beta_mask, unit_vector, backbone_mask = _template_geometry(
        torch.from_numpy(positions).to(dtype=work_dtype),
        torch.from_numpy(present).to(dtype=work_dtype),
        torch.from_numpy(residue),
    )
    frame = torch.from_numpy(frame_of)
    same = ((frame[:, :, None] == frame[:, None, :]) & (frame[:, :, None] >= 0)).to(dtype=work_dtype)
    pseudo_beta_2d = pseudo_beta_mask[:, :, None] * pseudo_beta_mask[:, None, :] * same
    backbone_2d = backbone_mask[:, :, None] * backbone_mask[:, None, :] * same
    distogram = coordinate_distogram(
        pseudo_beta,
        min_distance=distogram_config.min_distance,
        max_distance=distogram_config.max_distance,
        num_bins=distogram_config.num_bins,
    )
    return OFoldTemplateFeatures(  # type: ignore[call-arg]
        distogram=(distogram * pseudo_beta_2d[..., None]).to(device=device, dtype=dtype).unsqueeze(0),
        pseudo_beta_mask=pseudo_beta_2d.to(device=device, dtype=dtype).unsqueeze(0),
        residue_type_ids=torch.from_numpy(residue).to(device).unsqueeze(0),
        unit_vector=(unit_vector * backbone_2d[..., None]).to(device=device, dtype=dtype).unsqueeze(0),
        backbone_frame_mask=backbone_2d.to(device=device, dtype=dtype).unsqueeze(0),
        batch_size=[1],
    )


def _template_geometry(positions: Tensor, mask: Tensor, residue: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""
    Upstream's template geometry from four backbone slots.

    For protein slots ``(N, CA, C, CB)`` the pseudo-β (CA for glycine) is ``CB``; for nucleic slots laid out as
    ``(C4', C1', C3', C1')`` it is ``C1'``. The unit vector of every frame origin in each residue's backbone frame is
    computed from ``e1 = (C - CA)/(|C - CA| + ε)`` and ``e2`` the normalised ``N - CA`` component orthogonal to it
    (``ε = 1e-6`` also in the vector norm), with the frame mask by atom presence.
    """
    nitrogen, alpha, carbon, beta = positions.unbind(dim=-2)
    nitrogen_mask, alpha_mask, carbon_mask, beta_mask = mask.unbind(dim=-1)
    glycine = residue == TOKEN_INDEX["G"]
    pseudo_beta = torch.where(glycine[..., None], alpha, beta)
    pseudo_beta_mask = torch.where(glycine, alpha_mask, beta_mask)
    first, second = carbon - alpha, nitrogen - alpha
    e1 = first / (torch.linalg.vector_norm(first, dim=-1, keepdim=True) + 1e-6)
    e2 = second - (second * e1).sum(dim=-1, keepdim=True) * e1
    e2 = e2 / (torch.linalg.vector_norm(e2, dim=-1, keepdim=True) + 1e-6)
    rotation = torch.stack((e1, e2, torch.linalg.cross(e1, e2)), dim=-1)
    local = torch.einsum("...ilk,...ijl->...ijk", rotation, alpha[..., None, :, :] - alpha[..., :, None, :])
    unit_vector = local / (torch.linalg.vector_norm(local, dim=-1, keepdim=True) + 1e-6)
    return pseudo_beta, pseudo_beta_mask, unit_vector, nitrogen_mask * alpha_mask * carbon_mask


def _tfg_scopes(system: MolecularSystem, slots: SlotMap) -> list[NDArray[np.int64]]:
    r"""
    The components training-free guidance takes geometry for: each component holding a slot that is not a standard
    polymer residue, holds no metal atom (upstream's two exclusions) and projects to RDKit on its own — every claim
    True, connections complete, no edge or external connection leaving it.
    """
    s = system.arrays()
    count = len(s["component_symbol"])
    atom_component = pointer_to_index(s["component_atom_ptr"])
    component_instance = pointer_to_index(s["instance_component_ptr"])
    entity = s["instance_entity"][component_instance]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    standard = polymer & (token_classes(system).encoding == Encoding.EXACT)
    metal = np.zeros(count, dtype=bool)
    metal[atom_component[np.isin(s["atomic_number"], list(_METALS))]] = True
    complete = s["component_topology_complete"] & s["component_heavy_atoms_complete"]
    complete &= system.component_hydrogens_complete & s["instance_connections_complete"][component_instance]
    first, second = s["edge_index"].astype(np.int64)
    crossing = atom_component[first] != atom_component[second]
    leaving = np.zeros(count, dtype=bool)
    leaving[atom_component[first[crossing]]] = leaving[atom_component[second[crossing]]] = True
    leaving[atom_component[s["external_atom"].astype(np.int64)]] = True
    used = np.zeros(count, dtype=bool)
    used[atom_component[slots.atom]] = True
    chosen = np.flatnonzero(used & complete & ~standard & ~metal & ~leaving)
    return [np.flatnonzero(atom_component == c) for c in chosen.tolist()]


def _tfg_features(
    system: MolecularSystem,
    slots: SlotMap,
    device: torch.device,
    dtype: torch.dtype,
    *,
    constraints: Sequence[ContactConstraint] = (),
) -> OFoldTfgFeatures:
    r"""
    The static guidance geometry on the slot axis: per-component constraint features (rows naming an atom without a
    slot dropped), KNOWN covalent edges between chains, atom chains, van der Waals radii, and explicit user distance
    restraints mapped onto model slots.
    """
    s = system.arrays()
    slot_of = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of[slots.atom] = np.arange(len(slots.atom))
    parts: list[ConstraintFeatures] = []
    for atoms in _tfg_scopes(system, slots):
        try:
            parts.append(constraint_features(system, atoms, default_bounds=True))
        except (InsufficientInformationError, UnsupportedError):
            continue

    def joined(name: str, width: int) -> NDArray:
        values = [getattr(part, name) for part in parts]
        return np.concatenate(values) if values else np.zeros((0, width) if width else 0)

    def rows(index: NDArray, *values: NDArray) -> list[Tensor]:
        mapped = slot_of[index.astype(np.int64)]
        keep = (mapped >= 0).all(axis=1)
        return [torch.from_numpy(mapped[keep].T.copy()).to(device)] + [
            torch.from_numpy(value[keep]).to(device=device, dtype=dtype if value.dtype.kind == "f" else None)
            for value in values
        ]

    pairs, lower, upper, bond, angle = rows(
        joined("pairs", 2),
        joined("lower", 0),
        joined("upper", 0),
        joined("bond_pair", 0).astype(bool),
        joined("angle_pair", 0).astype(bool),
    )
    torsions, force_constant, sign = rows(
        joined("torsions", 4), joined("torsion_force_constant", 6), joined("torsion_sign", 6).astype(np.float64)
    )
    chiral, chiral_orientation = rows(joined("chiral", 4), np.where(joined("chiral_positive", 0), 1.0, -1.0))
    stereo, stereo_orientation = rows(joined("stereobond", 4), joined("stereo_trans", 0).astype(np.float64))
    (linear,) = rows(joined("linear", 3))
    (planar,) = rows(joined("planar_improper", 4))
    component_instance = pointer_to_index(s["instance_component_ptr"])
    atom_instance = component_instance[pointer_to_index(s["component_atom_ptr"])]
    first, second = s["edge_index"].astype(np.int64)
    covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
    interchain = covalent & (atom_instance[first] != atom_instance[second])
    (interchain_bonds,) = rows(np.stack((first[interchain], second[interchain]), axis=1))
    if constraints:
        canonical = resolve_constraint_atoms(constraints, system)
        mapped = slot_of[canonical]
        if bool((mapped < 0).any()):
            row, column = (int(value) for value in np.argwhere(mapped < 0)[0])
            constraint = constraints[column]
            site = constraint.first if row == 0 else constraint.second
            fail(
                "value_invalid",
                RequestRef(
                    f"constraints[{column}].{'first' if row == 0 else 'second'}",
                    f"{site.instance}:{site.component}:{site.atom}",
                ),
                reason="constrained atom has no model slot",
            )
        restraint_index = torch.from_numpy(mapped.copy()).to(device)
        restraint_lower_bound = torch.tensor(
            [constraint.min_distance for constraint in constraints], device=device, dtype=dtype
        )
        restraint_upper_bound = torch.tensor(
            [constraint.max_distance for constraint in constraints], device=device, dtype=dtype
        )
        restraint_weight = torch.tensor([constraint.weight for constraint in constraints], device=device, dtype=dtype)
    else:
        restraint_index = torch.empty((2, 0), dtype=torch.long, device=device)
        restraint_lower_bound = torch.empty((0,), device=device, dtype=dtype)
        restraint_upper_bound = torch.empty((0,), device=device, dtype=dtype)
        restraint_weight = torch.empty((0,), device=device, dtype=dtype)
    return OFoldTfgFeatures(  # type: ignore[call-arg]
        atom_chain=torch.from_numpy(atom_instance[slots.atom]).to(device),
        atom_vdw_radius=torch.from_numpy(_VDW_RADII[s["atomic_number"][slots.atom]]).to(device=device, dtype=dtype),
        interchain_bond_index=interchain_bonds,
        pairwise_distance_index=pairs,
        pairwise_distance_lower_bound=lower,
        pairwise_distance_upper_bound=upper,
        pairwise_distance_is_bond=bond,
        pairwise_distance_is_angle=angle,
        experimental_torsion_index=torsions,
        experimental_torsion_force_constant=force_constant,
        experimental_torsion_sign=sign,
        linear_bond_index=linear,
        chiral_index=chiral,
        chiral_orientation=chiral_orientation,
        stereobond_index=stereo,
        stereobond_orientation=stereo_orientation,
        planar_improper_index=planar,
        restraint_index=restraint_index,
        restraint_lower_bound=restraint_lower_bound,
        restraint_upper_bound=restraint_upper_bound,
        restraint_weight=restraint_weight,
        batch_size=[],
    )
