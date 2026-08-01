# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Entity-weighted coordinate objective for diffusion training."""

import torch
from torch import Tensor

from ..geometry import weighted_rigid_align
from .edm import edm_loss_weight


def weighted_edm_mse_loss(
    predicted_coordinates: Tensor,
    augmented_target_coordinates: Tensor,
    noise_level: Tensor,
    resolved_mask: Tensor,
    *,
    atom_weight: Tensor | None = None,
    alignment_weight: Tensor | None = None,
    sigma_data: float = 16.0,
    rotational_alignment: bool = True,
    normalize_by_weight: bool = False,
    backend: str = "auto",
) -> Tensor:
    r"""Return one weighted coordinate error per structure and diffusion sample.

    The target is aligned to each prediction using weighted rigid alignment. With
    ``normalize_by_weight=False``, divide the squared xyz error by three times
    the number of resolved atoms with positive weight. Otherwise divide by
    three times their total weight. Empty scopes return NaN.
    """
    dtype = torch.promote_types(predicted_coordinates.dtype, augmented_target_coordinates.dtype)
    dtype = torch.promote_types(dtype, noise_level.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    pred = predicted_coordinates.to(dtype)
    truth = augmented_target_coordinates.detach().to(dtype).expand_as(pred)
    mask = resolved_mask.bool()
    if mask.ndim == pred.ndim - 2:
        mask = mask.unsqueeze(-2)
    mask = mask.expand(pred.shape[:-1])

    def expand_weight(value: Tensor | None) -> Tensor:
        if value is None:
            return mask.to(dtype)
        value = value.to(dtype=dtype, device=pred.device)
        if value.ndim == pred.ndim - 2:
            value = value.unsqueeze(-2)
        return torch.where(mask, value.expand_as(mask), 0.0)

    weights = expand_weight(atom_weight)
    align_weights = weights if alignment_weight is None else expand_weight(alignment_weight)
    active = mask & (weights > 0)
    count = active.sum(dim=-1)
    pred = torch.where(mask.unsqueeze(-1), pred, 0.0)
    truth = torch.where(mask.unsqueeze(-1), truth, 0.0)
    if pred.shape[-2] == 0:
        return pred.sum(dim=(-1, -2)) + float("nan")
    # A dummy alignment point keeps empty scopes well-defined through Kabsch.
    has_alignment = align_weights.sum(dim=-1, keepdim=True) > 0
    fallback = torch.zeros_like(align_weights)
    fallback[..., 0] = 1.0
    align_weights = torch.where(has_alignment, align_weights, fallback)
    with torch.autocast(device_type=pred.device.type, enabled=False):
        if rotational_alignment:
            aligned = weighted_rigid_align(source=truth, target=pred, weight=align_weights, backend=backend)
        else:
            total = align_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            delta = ((pred - truth) * align_weights.unsqueeze(-1)).sum(dim=-2, keepdim=True) / total.unsqueeze(-1)
            aligned = (truth + delta).detach()
        squared = (pred - aligned).square().sum(dim=-1)
        numerator = torch.where(active, squared * weights, 0.0).sum(dim=-1)
        denominator = weights.where(active, 0.0).sum(dim=-1) if normalize_by_weight else count.to(dtype)
        mean = numerator / (3.0 * denominator.clamp_min(1e-8))
        sigma = torch.where(count > 0, noise_level.to(dtype), 1.0)
        result = mean * edm_loss_weight(sigma, sigma_data)
    return torch.where(count > 0, result, result.new_full((), float("nan")))
