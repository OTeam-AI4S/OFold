# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

"""Categorical structural supervision for the distogram and confidence heads."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _mean_ce(logits: Tensor, labels: Tensor, mask: Tensor, dims: tuple[int, ...]) -> tuple[Tensor, Tensor]:
    # Mask before the softmax, so invalid positions do not contaminate the result.
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32)).masked_fill(~mask.unsqueeze(-1), 0)
    loss = F.cross_entropy(logits.movedim(-1, 1), labels.long(), reduction="none")
    count = mask.sum(dim=dims)
    total = loss.masked_fill(~mask, 0).sum(dim=dims)
    return total / count.clamp_min(1), count


def _stack(items: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    return torch.stack([item[0] for item in items]), torch.stack([item[1] for item in items])


def _points(coords: Tensor, resolved: Tensor, index: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Gather atom coordinates, keeping missing and padded indices invalid."""
    n = coords.shape[-2]
    present = (index >= 0) & (index < n) & valid.bool()
    if not n:
        return coords.new_zeros((*index.shape, 3)), torch.zeros_like(present)
    safe = index.clamp(0, n - 1).long()
    present = present & resolved[safe].bool()
    return coords[safe].masked_fill(~present.unsqueeze(-1), 0), present


def distogram_loss(
    logits: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    representative_atom_index: Tensor,
    token_mask: Tensor,
    *,
    min_distance: float = 2.3125,
    max_distance: float = 21.6875,
    exclude_diagonal: bool = True,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    """Return a per-structure cross-entropy over observed representative atom pairs."""
    del backend
    results = []
    for b in range(logits.shape[0]):
        with torch.no_grad():
            points, valid = _points(
                target_coordinates[b].float(), resolved_mask[b], representative_atom_index[b], token_mask[b]
            )
            distances = torch.cdist(points, points)
            edges = torch.linspace(min_distance, max_distance, logits.shape[-1] - 1, device=distances.device)
            labels = (distances.unsqueeze(-1) > edges).sum(-1)
            mask = valid[:, None] & valid[None, :]
            if exclude_diagonal:
                mask = mask & ~torch.eye(len(valid), dtype=torch.bool, device=valid.device)
        value, valid = _mean_ce(logits[b].unsqueeze(0), labels.unsqueeze(0), mask.unsqueeze(0), (-2, -1))
        results.append((value[0], valid[0]))
    return _stack(results)


def resolved_confidence_loss(
    logits: Tensor, resolved_mask: Tensor, spatial_mask: Tensor, *, backend: str = "auto"
) -> tuple[Tensor, Tensor]:
    """Return per-sample resolved/unresolved atom classification loss."""
    del backend
    mask = spatial_mask.bool().unsqueeze(1).expand(logits.shape[:-1])
    labels = resolved_mask.long().unsqueeze(1).expand_as(mask)
    value, valid = _mean_ce(logits.flatten(0, 1), labels.flatten(0, 1), mask.flatten(0, 1), (-1,))
    return value.reshape(logits.shape[:2]), valid.reshape(logits.shape[:2])


def plddt_confidence_loss(
    logits: Tensor,
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    atom_mask: Tensor,
    center_mask: Tensor,
    atom_is_nucleotide: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    """Per-atom pLDDT CE using physical CA/C1' centers, counted once per atom.

    Four strict error thresholds 0.5, 1, 2 and 4 Å yield score in [0, 1].
    Bin k contains [k/K, (k+1)/K), with score 1 clamped to K-1.
    Each center's molecule type determines the 15/30 Å strict radius.
    """
    del backend
    result = []
    for b in range(logits.shape[0]):
        values = []
        for s in range(logits.shape[1]):
            with torch.no_grad():
                obs = resolved_mask[b].bool() & atom_mask[b].bool()
                pred = predicted_coordinates[b, s].float()
                truth = target_coordinates[b, min(s, target_coordinates.shape[1] - 1)].float()
                if not torch.isfinite(pred[obs]).all() or not torch.isfinite(truth[obs]).all():
                    raise ValueError("observed coordinates must be finite")
                pred = pred.masked_fill(~obs[:, None], 0)
                truth = truth.masked_fill(~obs[:, None], 0)
                centers = center_mask[b].bool() & obs
                pred_dist = torch.cdist(pred, pred)
                true_dist = torch.cdist(truth, truth)
                cutoff = torch.where(atom_is_nucleotide[b].bool(), nucleic_acid_cutoff, other_cutoff)
                distinct = ~torch.eye(len(obs), dtype=torch.bool, device=obs.device)
                pairs = obs[:, None] & centers[None, :] & distinct & (true_dist < cutoff[None, :])
                error = (pred_dist - true_dist).abs()
                scores = sum((error < threshold).float() for threshold in (0.5, 1.0, 2.0, 4.0)) / 4
                count = pairs.sum(-1)
                score = (scores * pairs).sum(-1) / count.clamp_min(1)
                labels = (score * logits.shape[-1]).long().clamp(max=logits.shape[-1] - 1)
                mask = obs & (count > 0)
            value, valid = _mean_ce(logits[b, s].unsqueeze(0), labels.unsqueeze(0), mask.unsqueeze(0), (-1,))
            values.append((value[0], valid[0]))
        result.append(_stack(values))
    return _stack(result)


def pde_confidence_loss(
    logits: Tensor,
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    atom_mask: Tensor,
    representative_atom_index: Tensor,
    token_mask: Tensor,
    *,
    max_distance: float = 32.0,
    exclude_diagonal: bool = False,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    """Return per-sample PDE CE. Bin k spans [k*D/K, (k+1)*D/K), with overflow in K-1."""
    del backend
    result = []
    for b in range(logits.shape[0]):
        values = []
        for s in range(logits.shape[1]):
            with torch.no_grad():
                obs = resolved_mask[b].bool() & atom_mask[b].bool()
                rep = representative_atom_index[b]
                pred, valid = _points(predicted_coordinates[b, s].float(), obs, rep, token_mask[b])
                truth, _ = _points(
                    target_coordinates[b, min(s, target_coordinates.shape[1] - 1)].float(), obs, rep, token_mask[b]
                )
                error = (torch.cdist(pred, pred) - torch.cdist(truth, truth)).abs()
                labels = (error * (logits.shape[-1] / max_distance)).long().clamp(max=logits.shape[-1] - 1)
                mask = valid[:, None] & valid[None, :]
                if exclude_diagonal:
                    mask = mask & ~torch.eye(len(valid), dtype=torch.bool, device=valid.device)
            value, valid = _mean_ce(logits[b, s].unsqueeze(0), labels.unsqueeze(0), mask.unsqueeze(0), (-2, -1))
            values.append((value[0], valid[0]))
        result.append(_stack(values))
    return _stack(result)


def _frame_positions(points: Tensor, centers: Tensor, eps: float) -> Tensor:
    a, b, c = points.unbind(dim=-2)
    # The frame axes are the angle bisectors of the two unit bond vectors.
    u = (a - b) / ((a - b).square().sum(-1, keepdim=True) + eps).sqrt()
    v = (c - b) / ((c - b).square().sum(-1, keepdim=True) + eps).sqrt()
    first = (u + v) / ((u + v).square().sum(-1, keepdim=True) + eps).sqrt()
    second = (v - u) / ((v - u).square().sum(-1, keepdim=True) + eps).sqrt()
    third = torch.linalg.cross(first, second, dim=-1)
    displacement = centers.unsqueeze(0) - b.unsqueeze(1)
    return torch.stack([(axis.unsqueeze(1) * displacement).sum(-1) for axis in (first, second, third)], dim=-1)


def pae_confidence_loss(
    logits: Tensor,
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    atom_mask: Tensor,
    frame_atom_index: Tensor,
    frame_mask: Tensor,
    center_atom_index: Tensor,
    token_mask: Tensor,
    *,
    max_distance: float = 32.0,
    eps: float = 1e-8,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    """Return per-sample aligned-frame-error classification loss."""
    del backend
    result = []
    for b in range(logits.shape[0]):
        values = []
        for s in range(logits.shape[1]):
            with torch.no_grad():
                obs = resolved_mask[b].bool() & atom_mask[b].bool()
                idx = frame_atom_index[b]
                valid_atoms = token_mask[b].bool().unsqueeze(-1).expand_as(idx)
                pred, seen = _points(predicted_coordinates[b, s].float(), obs, idx, valid_atoms)
                truth, _ = _points(
                    target_coordinates[b, min(s, target_coordinates.shape[1] - 1)].float(), obs, idx, valid_atoms
                )
                pred_centers, center_seen = _points(
                    predicted_coordinates[b, s].float(), obs, center_atom_index[b], token_mask[b]
                )
                truth_centers, _ = _points(
                    target_coordinates[b, min(s, target_coordinates.shape[1] - 1)].float(),
                    obs,
                    center_atom_index[b],
                    token_mask[b],
                )
                if not torch.isfinite(pred[seen]).all() or not torch.isfinite(truth[seen]).all():
                    raise ValueError("observed frame coordinates must be finite")
                if (
                    not torch.isfinite(pred_centers[center_seen]).all()
                    or not torch.isfinite(truth_centers[center_seen]).all()
                ):
                    raise ValueError("observed center coordinates must be finite")

                def nondegenerate(points):
                    a, origin, c = points.unbind(-2)
                    u, v = a - origin, c - origin
                    un, vn = u.norm(dim=-1), v.norm(dim=-1)
                    u = u / un.clamp_min(1e-6).unsqueeze(-1)
                    v = v / vn.clamp_min(1e-6).unsqueeze(-1)
                    return (un > 1e-6) & (vn > 1e-6) & ((u + v).norm(dim=-1) > 1e-6) & ((u - v).norm(dim=-1) > 1e-6)

                valid = (
                    seen.all(-1)
                    & frame_mask[b].bool()
                    & token_mask[b].bool()
                    & nondegenerate(pred)
                    & nondegenerate(truth)
                )
                error = (
                    (_frame_positions(pred, pred_centers, eps) - _frame_positions(truth, truth_centers, eps))
                    .square()
                    .sum(-1)
                    .add(eps)
                    .sqrt()
                )
                labels = (error * (logits.shape[-1] / max_distance)).long().clamp(max=logits.shape[-1] - 1)
                mask = valid[:, None] & center_seen[None, :]
            value, valid = _mean_ce(logits[b, s].unsqueeze(0), labels.unsqueeze(0), mask.unsqueeze(0), (-2, -1))
            values.append((value[0], valid[0]))
        result.append(_stack(values))
    return _stack(result)
