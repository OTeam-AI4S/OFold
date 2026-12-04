# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Structure-weighted pretraining objective for OFold."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ..data.structure import CoordinateEvidence
from ..modules.diffusion.auxiliary_loss import (
    distogram_loss,
    pae_confidence_loss,
    pde_confidence_loss,
    plddt_confidence_loss,
    resolved_confidence_loss,
)
from ..modules.diffusion.edm import edm_loss_weight
from ..modules.diffusion.loss import bond_loss, smooth_lddt_loss_with_counts
from ..modules.diffusion.weighted_loss import weighted_edm_mse_loss
from .processing import gather_model_coordinates
from .targets import TruthState

if TYPE_CHECKING:
    from .model import OFoldInput, OFoldOutput, OFoldStructureTarget


@dataclass
class LossTerm:
    r"""One value and validity flag per structure; invalid scopes contribute zero."""

    values: Tensor
    valid: Tensor

    @property
    def count(self) -> Tensor:
        return self.valid.sum()

    @property
    def mean(self) -> Tensor:
        r"""Mean over all structures, including zero for missing supervision."""
        return self.values.mean()


@dataclass
class LossResult:
    r"""Weighted loss and its unweighted terms for logging."""

    loss: Tensor
    terms: dict[str, LossTerm]


def _item(value: Tensor, index: int) -> Tensor:
    if isinstance(value, NestedTensor):
        return value[index].unsqueeze(0)
    return value[index : index + 1]


def _checked(value: Tensor, count: Tensor, name: str) -> tuple[Tensor, Tensor]:
    valid = count > 0
    if bool((valid & ~torch.isfinite(value)).any()):
        raise FloatingPointError(f"nonfinite {name} loss in an active supervision scope")
    clean = torch.where(valid, value, torch.zeros_like(value))
    # Sample axis is a Monte Carlo axis within each structure. Empty samples contribute zero.
    return clean.mean(), valid.any()


def _entity_masks(input: OFoldInput, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    token_mask = _item(input.token_mask, index).bool()
    atom_mask = _item(input.atom_mask, index).bool()
    atom_to_token = _item(input.atom_to_token, index).long()
    modality = getattr(input, "atom_modality", None)
    if modality is None:
        raise ValueError("joint loss requires atom_modality from molecular instance metadata")
    modality = _item(modality, index)
    if bool((atom_mask & ((modality < 1) | (modality > 4))).any()):
        raise ValueError("joint loss requires a known molecular modality for each active atom")
    dna = (modality == 2) & atom_mask
    rna = (modality == 3) & atom_mask
    ligand = (modality == 4) & atom_mask
    polymer = atom_mask & ((modality == 1) | dna | rna)
    if token_mask.shape[-1] == 0:
        return dna, rna, ligand, token_mask, token_mask
    valid = atom_mask & (atom_to_token >= 0) & (atom_to_token < token_mask.shape[-1])
    if bool((atom_mask & ~valid).any()):
        raise ValueError("active atom has invalid token index")
    safe = atom_to_token.clamp(0, token_mask.shape[-1] - 1)
    polymer_tokens = torch.zeros_like(token_mask, dtype=torch.long)
    polymer_tokens.scatter_add_(-1, safe, (polymer & valid).long())
    nucleotide_tokens = torch.zeros_like(token_mask, dtype=torch.long)
    nucleotide_tokens.scatter_add_(-1, safe, ((dna | rna) & valid).long())
    return dna, rna, ligand, polymer_tokens.bool() & token_mask, nucleotide_tokens.bool() & token_mask


class OFoldLoss(nn.Module):
    r"""Joint pretraining loss with a shared structure denominator.

    Each term is averaged over its samples within a structure, with an absent
    supervision scope contributing zero. The result averages those structure
    values, so gradient accumulation uses the number of structures as its
    denominator. ``terms`` additionally exposes validity flags and counts.
    """

    def __init__(
        self,
        *,
        sigma_data: float = 16.0,
        backend: str = "auto",
        alpha_diffusion: float = 4.0,
        weight_smooth_lddt: float = 1.0,
        alpha_bond: float = 0.0,
        alpha_distogram: float = 0.03,
        alpha_confidence: float = 1e-4,
        alpha_pae: float = 1.0,
        dna_weight: float = 5.0,
        rna_weight: float = 5.0,
        ligand_weight: float = 10.0,
        min_resolution: float = 0.1,
        max_resolution: float = 4.0,
        include_unknown_resolution: bool = False,
    ) -> None:
        super().__init__()
        self.sigma_data, self.backend = sigma_data, backend
        self.alpha_diffusion, self.weight_smooth_lddt = alpha_diffusion, weight_smooth_lddt
        self.alpha_bond, self.alpha_distogram = alpha_bond, alpha_distogram
        self.alpha_confidence, self.alpha_pae = alpha_confidence, alpha_pae
        self.dna_weight, self.rna_weight, self.ligand_weight = dna_weight, rna_weight, ligand_weight
        self.min_resolution, self.max_resolution = min_resolution, max_resolution
        self.include_unknown_resolution = include_unknown_resolution
        if not all(isfinite(value) for value in (sigma_data, min_resolution, max_resolution)) or (
            sigma_data <= 0 or min_resolution < 0 or min_resolution > max_resolution
        ):
            raise ValueError("invalid sigma_data or resolution range")
        if any(
            not isfinite(value) or value < 0
            for value in (
                alpha_diffusion,
                weight_smooth_lddt,
                alpha_bond,
                alpha_distogram,
                alpha_confidence,
                alpha_pae,
                dna_weight,
                rna_weight,
                ligand_weight,
            )
        ):
            raise ValueError("loss weights must be nonnegative")

    def forward(self, output: OFoldOutput, input: OFoldInput, target: OFoldStructureTarget) -> Tensor:
        return self.terms(output, input, target).loss

    def terms(self, output: OFoldOutput, input: OFoldInput, target: OFoldStructureTarget) -> LossResult:
        r"""Compute the loss and per-structure statistics from one model forward."""
        matched_target = getattr(output, "matched_target", None)
        if matched_target is not None:
            target = matched_target
        names = ("diffusion", "smooth_lddt", "bond", "distogram", "plddt", "pde", "resolved", "pae")
        values: dict[str, list[Tensor]] = {name: [] for name in names}
        flags: dict[str, list[Tensor]] = {name: [] for name in names}
        batch_size = output.coordinates.shape[0]
        if batch_size < 1:
            raise ValueError("loss requires at least one structure")
        for i in range(batch_size):
            pred = _item(output.coordinates, i)
            truth = _item(output.augmented_target_coordinates, i)
            sigma = _item(output.noise_level, i)
            atom_mask = _item(input.atom_mask, i).bool()
            token_mask = _item(input.token_mask, i).bool()
            atom_index = _item(input.atom_index, i)
            original, resolved = gather_model_coordinates(
                _item(target.coordinates, i), _item(target.coordinate_mask, i), atom_index, atom_mask
            )
            if not bool(resolved.any()):
                raise ValueError("every structure requires at least one resolved atom")
            if not bool(torch.isfinite(sigma).all()) or bool((sigma <= 0).any()):
                raise FloatingPointError("noise levels must be finite and positive")
            if not bool(torch.isfinite(pred.masked_select(resolved[:, None, :, None])).all()):
                raise FloatingPointError("nonfinite predicted coordinates in an active supervision scope")
            if not bool(torch.isfinite(truth.masked_select(resolved[:, None, :, None])).all()):
                raise FloatingPointError("nonfinite target coordinates in an active supervision scope")
            dna, rna, ligand, _, _ = _entity_masks(input, i)
            weights = 1 + self.dna_weight * dna + self.rna_weight * rna + self.ligand_weight * ligand
            zero = pred[..., :0, :].sum()
            absent = torch.zeros((), dtype=torch.bool, device=pred.device)

            def add(name: str, result: tuple[Tensor, Tensor] | None) -> None:
                value, valid = (zero, absent) if result is None else _checked(*result, name)
                values[name].append(value)
                flags[name].append(valid)

            coordinate = weighted_edm_mse_loss(
                pred, truth, sigma, resolved, atom_weight=weights, sigma_data=self.sigma_data, backend=self.backend
            )
            add("diffusion", (coordinate, torch.ones_like(coordinate, dtype=torch.long)))
            if self.weight_smooth_lddt:
                add("smooth_lddt", smooth_lddt_loss_with_counts(pred, truth, resolved, dna | rna, backend=self.backend))
            else:
                add("smooth_lddt", None)
            if self.alpha_bond:
                bond_index = getattr(target, "bond_atom_index", None)
                bond_mask = getattr(target, "bond_mask", None)
                if bond_index is None or bond_mask is None:
                    raise ValueError("bond loss requires model-axis bond_atom_index and bond_mask")
                bonds, mask = _item(bond_index, i).transpose(-1, -2), _item(bond_mask, i).bool()
                if bonds.shape != (*mask.shape, 2):
                    raise ValueError("bond_atom_index must have shape (B, 2, E)")
                in_bounds = (bonds >= 0) & (bonds < resolved.shape[-1])
                if bool((mask[..., None] & ~in_bounds).any()):
                    raise ValueError("active bond endpoint outside the model atom axis")
                safe = bonds.clamp(0, resolved.shape[-1] - 1)
                observed = resolved.gather(1, safe.flatten(1)).reshape_as(safe).all(-1)
                mask = mask & observed
                value = bond_loss(pred, truth, bonds, mask) * edm_loss_weight(sigma, self.sigma_data)
                add("bond", (value, mask.sum().expand_as(value)))
            else:
                add("bond", None)
            rep = _item(input.token_representative_atom_index, i)
            if self.alpha_distogram:
                add(
                    "distogram",
                    distogram_loss(
                        _item(output.distogram_logits, i), truth[:, 0], resolved, rep, token_mask, backend=self.backend
                    ),
                )
            else:
                add("distogram", None)
            resolution = _item(target.resolution, i)
            known = _item(target.resolution_mask, i).bool()
            if bool((known & (~torch.isfinite(resolution) | (resolution <= 0))).any()):
                raise ValueError("known resolution must be finite and positive")
            eligible = (
                (known & (resolution >= self.min_resolution) & (resolution <= self.max_resolution))
                | (~known & self.include_unknown_resolution)
            ).all()
            if self.alpha_confidence and bool(eligible):
                evidence = getattr(target, "coordinate_evidence", None)
                state = getattr(target, "truth_state", None)
                label_mask = getattr(target, "resolved_label_mask", None)
                if evidence is None or state is None or label_mask is None:
                    raise ValueError(
                        "confidence supervision requires coordinate_evidence, truth_state and resolved_label_mask"
                    )
                canonical_evidence = _item(evidence, i)
                canonical_state = _item(state, i)
                canonical_label_mask = _item(label_mask, i)
                valid_index = (atom_index >= 0) & (atom_index < canonical_evidence.shape[-1]) & atom_mask
                safe_index = atom_index.clamp(0, max(canonical_evidence.shape[-1] - 1, 0)).long()
                if canonical_evidence.shape[-1] == 0:
                    experimental = torch.zeros_like(atom_mask)
                    observed_state = torch.zeros_like(atom_mask)
                    resolved_scope = torch.zeros_like(atom_mask)
                else:
                    experimental = (
                        canonical_evidence.gather(1, safe_index) == int(CoordinateEvidence.OBSERVED)
                    ) & valid_index
                    slot_state = canonical_state.gather(1, safe_index)
                    observed_state = slot_state == int(TruthState.OBSERVED)
                    resolved_scope = canonical_label_mask.gather(1, safe_index).bool() & valid_index
                confidence_resolved = resolved & experimental & observed_state
                confidence = getattr(output, "confidence_coordinates", None)
                confidence = pred if confidence is None else _item(confidence, i)
                confidence_truth = (
                    truth if getattr(output, "confidence_coordinates", None) is None else original[:, None]
                )
                if not bool(torch.isfinite(confidence.masked_select(confidence_resolved[:, None, :, None])).all()):
                    raise FloatingPointError("nonfinite confidence coordinates in an active supervision scope")
                centers = getattr(input, "plddt_center_mask", None)
                if centers is None:
                    raise ValueError("confidence supervision requires plddt_center_mask")
                plddt = _item(output.plddt_logits, i)
                pde = _item(output.pde_logits, i)
                rlogits = _item(output.resolved_logits, i)
                add(
                    "plddt",
                    plddt_confidence_loss(
                        plddt,
                        confidence,
                        confidence_truth,
                        confidence_resolved,
                        atom_mask,
                        _item(centers, i),
                        dna | rna,
                        backend=self.backend,
                    ),
                )
                add(
                    "pde",
                    pde_confidence_loss(
                        pde,
                        confidence,
                        confidence_truth,
                        confidence_resolved,
                        atom_mask,
                        rep,
                        token_mask,
                        backend=self.backend,
                    ),
                )
                add(
                    "resolved",
                    resolved_confidence_loss(rlogits, confidence_resolved, resolved_scope, backend=self.backend),
                )
                if self.alpha_pae:
                    pae_centers = getattr(input, "pae_center_atom_index", None)
                    if pae_centers is None:
                        raise ValueError("PAE supervision requires pae_center_atom_index")
                    add(
                        "pae",
                        pae_confidence_loss(
                            _item(output.pae_logits, i),
                            confidence,
                            confidence_truth,
                            confidence_resolved,
                            atom_mask,
                            _item(input.frame_atom_index, i),
                            _item(input.frame_mask, i),
                            _item(pae_centers, i),
                            token_mask,
                            backend=self.backend,
                        ),
                    )
                else:
                    add("pae", None)
            else:
                for name in ("plddt", "pde", "resolved", "pae"):
                    add(name, None)
        terms = {name: LossTerm(torch.stack(values[name]), torch.stack(flags[name])) for name in names}
        total = self.alpha_diffusion * (
            terms["diffusion"].mean
            + self.weight_smooth_lddt * terms["smooth_lddt"].mean
            + self.alpha_bond * terms["bond"].mean
        )
        total = total + self.alpha_distogram * terms["distogram"].mean
        total = total + self.alpha_confidence * (
            terms["plddt"].mean + terms["pde"].mean + terms["resolved"].mean + self.alpha_pae * terms["pae"].mean
        )
        return LossResult(total, terms)
