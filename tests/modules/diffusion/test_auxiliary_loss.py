# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

"""Behavior of structural categorical training losses."""

import math

import torch

from ofold.modules.diffusion.auxiliary_loss import (
    distogram_loss,
    pae_confidence_loss,
    pde_confidence_loss,
    plddt_confidence_loss,
    resolved_confidence_loss,
)


def test_distogram_mask_and_gradient():
    logits = torch.zeros(1, 3, 3, 4, requires_grad=True)
    coords = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    mask = torch.tensor([[True, True, False]])
    value, count = distogram_loss(logits, coords, mask, torch.tensor([[0, 1, -1]]), mask)
    torch.testing.assert_close(value, torch.tensor([math.log(4)]))
    assert count.tolist() == [2]
    value.sum().backward()
    assert torch.count_nonzero(logits.grad[:, 2]) == 0
    assert torch.count_nonzero(logits.grad[:, :, 2]) == 0


def test_resolved_empty_scope_and_nonfinite():
    logits = torch.zeros(2, 1, 2, 2, requires_grad=True)
    with torch.no_grad():
        logits[0, 0, 0, 0] = float("nan")
    observed = torch.tensor([[True, False], [True, False]])
    active = torch.tensor([[True, False], [False, False]])
    value, count = resolved_confidence_loss(logits, observed, active)
    assert torch.isnan(value[0, 0])
    assert value[1, 0] == 0 and count.tolist() == [[1], [0]]


def test_confidence_geometry_and_rigid_invariance():
    coords = torch.tensor(
        [[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 1.0, 0.0]]]]
    )
    pred = coords + torch.tensor([4.0, -2.0, 3.0])
    atoms = torch.ones(1, 6, dtype=torch.bool)
    tokens = torch.ones(1, 2, dtype=torch.bool)
    representatives = torch.tensor([[1, 4]])
    frames = torch.tensor([[[0, 1, 2], [3, 4, 5]]])
    plddt_logits = torch.zeros(1, 1, 6, 5, requires_grad=True)
    pair_logits = torch.zeros(1, 1, 2, 2, 5, requires_grad=True)
    pl, pc = plddt_confidence_loss(
        plddt_logits,
        pred,
        coords,
        atoms,
        atoms,
        torch.tensor([[False, True, False, False, True, False]]),
        torch.zeros_like(atoms),
    )
    pd, dc = pde_confidence_loss(pair_logits, pred, coords, atoms, atoms, representatives, tokens)
    pa, ac = pae_confidence_loss(pair_logits, pred, coords, atoms, atoms, frames, tokens, representatives, tokens)
    for value in (pl, pd, pa):
        torch.testing.assert_close(value, torch.tensor([[math.log(5)]]))
    assert pc.item() == 6 and dc.item() == 4 and ac.item() == 4
    (pl + pd + pa).sum().backward()
    assert plddt_logits.grad is not None and pair_logits.grad is not None


def test_confidence_labels_for_identical_structures():
    coords = torch.tensor(
        [[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 1.0, 0.0]]]]
    )
    atom_mask = torch.ones(1, 6, dtype=torch.bool)
    token_mask = torch.ones(1, 2, dtype=torch.bool)
    representatives = torch.tensor([[1, 4]])
    frames = torch.tensor([[[0, 1, 2], [3, 4, 5]]])
    plogits = torch.zeros(1, 1, 6, 5)
    plogits[..., -1] = 10
    pair_logits = torch.zeros(1, 1, 2, 2, 5)
    pair_logits[..., 0] = 10
    losses = [
        plddt_confidence_loss(
            plogits,
            coords,
            coords,
            atom_mask,
            atom_mask,
            torch.tensor([[False, True, False, False, True, False]]),
            torch.zeros_like(atom_mask),
        )[0],
        pde_confidence_loss(pair_logits, coords, coords, atom_mask, atom_mask, representatives, token_mask)[0],
        pae_confidence_loss(
            pair_logits, coords, coords, atom_mask, atom_mask, frames, token_mask, representatives, token_mask
        )[0],
    ]
    for loss in losses:
        assert loss.item() < 0.001


def test_pae_independent_centers_and_degenerate_frames():
    # Token 0 has a frame and token 1 is an ion with only a center.
    truth = torch.tensor([[[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]]]])
    atoms = torch.ones(1, 4, dtype=torch.bool)
    tokens = torch.ones(1, 2, dtype=torch.bool)
    frames = torch.tensor([[[0, 1, 2], [-1, -1, -1]]])
    centers = torch.tensor([[0, 3]])  # nucleic C1' is not the middle frame atom
    mask = torch.tensor([[True, False]])
    logits = torch.zeros(1, 1, 2, 2, 4)
    _, count = pae_confidence_loss(logits, truth, truth, atoms, atoms, frames, mask, centers, tokens)
    assert count.item() == 2
    degenerate = truth.clone()
    degenerate[0, 0, 2] = torch.tensor([0.0, -1.0, 0.0])
    for pred, reference in ((degenerate, truth), (truth, degenerate)):
        _, count = pae_confidence_loss(logits, pred, reference, atoms, atoms, frames, mask, centers, tokens)
        assert count.item() == 0
    # Moving only the center within a token must affect supervision even if its frame stays fixed.
    pred = truth.clone()
    pred[0, 0, 0] += torch.tensor([0.0, 3.0, 0.0])
    shifted_center = centers.clone()
    shifted_center[0, 0] = 1
    biased = torch.zeros_like(logits)
    biased[..., 0] = 10
    first = pae_confidence_loss(biased, pred, truth, atoms, atoms, frames, mask, centers, tokens, max_distance=4.0)[0]
    second = pae_confidence_loss(
        biased, pred, truth, atoms, atoms, frames, mask, shifted_center, tokens, max_distance=4.0
    )[0]
    assert not torch.equal(first, second)


def test_plddt_physical_center_and_bin_boundary():
    truth = torch.tensor([[[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]]])
    pred = truth.clone()
    pred[0, 0, 1, 0] += 0.5
    atoms = torch.ones(1, 3, dtype=torch.bool)
    center = torch.tensor([[True, False, False]])
    nucleotide = torch.tensor([[False, False, False]])
    logits = torch.zeros(1, 1, 3, 4)
    logits[..., 3] = 10
    value, count = plddt_confidence_loss(logits, pred, truth, atoms, atoms, center, nucleotide)
    assert count.item() == 1 and value.item() < 0.001
    nucleotide[0, 0] = True
    _, count = plddt_confidence_loss(logits, pred, truth, atoms, atoms, center, nucleotide)
    assert count.item() == 2


def test_pde_bin_boundary():
    truth = torch.tensor([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]])
    pred = truth.clone()
    pred[0, 0, 1, 0] += 8
    atoms = torch.ones(1, 2, dtype=torch.bool)
    refs = torch.tensor([[0, 1]])
    logits = torch.zeros(1, 1, 2, 2, 4)
    logits[..., 1] = 10
    value, count = pde_confidence_loss(logits, pred, truth, atoms, atoms, refs, atoms, exclude_diagonal=True)
    assert count.item() == 2 and value.item() < 0.001
