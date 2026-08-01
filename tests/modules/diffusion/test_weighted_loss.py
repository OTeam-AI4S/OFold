# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Behavior of weighted diffusion coordinate loss."""

import torch

from ofold.modules.diffusion.weighted_loss import weighted_edm_mse_loss


def test_weighted_coordinate_error():
    truth = torch.tensor([[[[0.0, 0, 0], [2.0, 0, 0]]]])
    pred = torch.tensor([[[[0.0, 0, 0], [4.0, 0, 0]]]], requires_grad=True)
    mask = torch.tensor([[True, True]])
    weight = torch.tensor([[1.0, 3.0]])
    loss = weighted_edm_mse_loss(
        pred, truth, torch.ones(1, 1), mask, atom_weight=weight, sigma_data=1, rotational_alignment=False
    )
    # Weighted centroids align by 1.5 A; residual squares are 2.25 and 0.25.
    torch.testing.assert_close(loss, torch.tensor([[1.0]]))
    loss.sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    weighted_mean = weighted_edm_mse_loss(
        pred,
        truth,
        torch.ones(1, 1),
        mask,
        atom_weight=weight,
        sigma_data=1,
        rotational_alignment=False,
        normalize_by_weight=True,
    )
    torch.testing.assert_close(weighted_mean, torch.tensor([[0.5]]))


def test_rigid_alignment_and_masked_atoms():
    truth = torch.tensor([[[[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [float("nan"), 0, 0]]]])
    pred = torch.tensor([[[[3.0, 4, 0], [3, 5, 0], [2, 4, 0], [float("nan"), 0, 0]]]], requires_grad=True)
    loss = weighted_edm_mse_loss(
        pred, truth, torch.ones(1, 1), torch.tensor([[True, True, True, False]]), backend="eager"
    )
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-10, rtol=0)
    loss.sum().backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad[0, 0, 3], torch.zeros(3))


def test_empty_scope_is_undefined():
    pred = torch.zeros(1, 1, 2, 3, requires_grad=True)
    result = weighted_edm_mse_loss(
        pred, pred.detach(), torch.ones(1, 1), torch.zeros(1, 2, dtype=torch.bool), backend="eager"
    )
    assert torch.isnan(result).all()
