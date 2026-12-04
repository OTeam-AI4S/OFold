# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

"""Behavior of the joint structure training objective."""

from types import SimpleNamespace

import pytest
import torch

from ofold.data.structure import CoordinateEvidence
from ofold.data.tokenization import TOKEN_INDEX, TOKENS
from ofold.model.objective import OFoldLoss
from ofold.model.targets import TruthState


def case(batch=2):
    xyz = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 2.0, 2.0]])
    xyz = xyz.expand(batch, -1, -1).clone()
    pred = (xyz[:, None] + torch.tensor([0.0, 0.0, 0.2, -0.1])[None, None, :, None]).requires_grad_()
    features = torch.zeros(batch, 4, len(TOKENS) * 2 + 1)
    features[..., TOKEN_INDEX["A"]] = 1
    inp = SimpleNamespace(
        atom_mask=torch.ones(batch, 4, dtype=torch.bool),
        token_mask=torch.ones(batch, 4, dtype=torch.bool),
        atom_index=torch.arange(4).expand(batch, -1),
        atom_to_token=torch.arange(4).expand(batch, -1),
        atom_is_polymer=torch.ones(batch, 4, dtype=torch.bool),
        atom_modality=torch.ones(batch, 4, dtype=torch.long),
        plddt_center_mask=torch.ones(batch, 4, dtype=torch.bool),
        pae_center_atom_index=torch.arange(4).expand(batch, -1),
        token_features=features,
        token_representative_atom_index=torch.arange(4).expand(batch, -1),
        frame_atom_index=torch.tensor([[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]]).expand(batch, -1, -1),
        frame_mask=torch.ones(batch, 4, dtype=torch.bool),
    )
    target = SimpleNamespace(
        coordinates=xyz,
        coordinate_mask=torch.ones(batch, 4, dtype=torch.bool),
        resolution=torch.tensor([2.0] * batch),
        resolution_mask=torch.ones(batch, dtype=torch.bool),
        coordinate_evidence=torch.full((batch, 4), int(CoordinateEvidence.OBSERVED)),
        truth_state=torch.full((batch, 4), int(TruthState.OBSERVED)),
        resolved_label_mask=torch.ones(batch, 4, dtype=torch.bool),
        bond_atom_index=torch.tensor([[0, 1, 2], [1, 2, 3]]).expand(batch, -1, -1),
        bond_mask=torch.ones(batch, 3, dtype=torch.bool),
    )
    output = SimpleNamespace(
        coordinates=pred,
        augmented_target_coordinates=xyz[:, None],
        noise_level=torch.ones(batch, 1),
        distogram_logits=torch.zeros(batch, 4, 4, 8, requires_grad=True),
        plddt_logits=torch.zeros(batch, 1, 4, 8, requires_grad=True),
        pde_logits=torch.zeros(batch, 1, 4, 4, 8, requires_grad=True),
        pae_logits=torch.zeros(batch, 1, 4, 4, 8, requires_grad=True),
        resolved_logits=torch.zeros(batch, 1, 4, 2, requires_grad=True),
    )
    return output, inp, target


def test_joint_loss_counts_and_gradients():
    output, inp, target = case()
    target.resolution_mask[1] = False
    objective = OFoldLoss(alpha_bond=1.0, alpha_pae=1.0)
    result = objective.terms(output, inp, target)
    assert result.terms["diffusion"].count == 2
    assert result.terms["bond"].count == 2
    for name in ("plddt", "pde", "pae", "resolved"):
        assert result.terms[name].count == 1
        assert result.terms[name].values[1] == 0
    result.loss.backward()
    for name in ("coordinates", "distogram_logits", "plddt_logits", "pde_logits", "pae_logits", "resolved_logits"):
        assert torch.isfinite(getattr(output, name).grad).all()
        assert getattr(output, name).grad.abs().sum() > 0


def test_missing_bonds_fail_and_empty_bonds_are_unscored():
    output, inp, target = case(batch=1)
    target.bond_atom_index = None
    with pytest.raises(ValueError, match="bond loss requires"):
        OFoldLoss(alpha_bond=1.0, alpha_confidence=0.0)(output, inp, target)
    target.bond_atom_index = torch.empty(1, 2, 0, dtype=torch.long)
    target.bond_mask = torch.empty(1, 0, dtype=torch.bool)
    result = OFoldLoss(alpha_bond=1.0, alpha_confidence=0.0).terms(output, inp, target)
    assert result.terms["bond"].count == 0
    assert torch.isfinite(result.loss)


def test_predicted_evidence_does_not_supervise_confidence():
    output, inp, target = case(batch=1)
    target.coordinate_evidence.fill_(int(CoordinateEvidence.PREDICTED))
    target.resolved_label_mask.fill_(False)
    result = OFoldLoss().terms(output, inp, target)
    assert result.terms["diffusion"].count == 1
    assert all(result.terms[name].count == 0 for name in ("plddt", "pde", "pae", "resolved"))


def test_resolved_only_uses_explicitly_known_labels():
    output, inp, target = case(batch=1)
    target.truth_state[0, 1:] = int(TruthState.UNOBSERVED)
    target.coordinate_evidence[0, 1:] = int(CoordinateEvidence.NONE)
    target.coordinate_mask[0, 1:] = False
    target.resolved_label_mask[0] = torch.tensor([True, True, False, False])
    output.resolved_logits = torch.tensor([[[[0.0, 2.0], [0.0, 2.0], [0.0, 10.0], [0.0, 10.0]]]], requires_grad=True)
    result = OFoldLoss().terms(output, inp, target)
    expected = (torch.nn.functional.softplus(torch.tensor(-2.0)) + torch.nn.functional.softplus(torch.tensor(2.0))) / 2
    torch.testing.assert_close(result.terms["resolved"].values[0], expected)
    result.loss.backward()
    assert output.resolved_logits.grad[0, 0, :2].abs().sum() > 0
    assert output.resolved_logits.grad[0, 0, 2:].abs().sum() == 0


def test_unknown_resolution_requires_explicit_opt_in():
    output, inp, target = case(batch=1)
    target.resolution_mask.fill_(False)
    assert OFoldLoss().terms(output, inp, target).terms["resolved"].count == 0
    assert OFoldLoss(include_unknown_resolution=True).terms(output, inp, target).terms["resolved"].count == 1


def test_nonfinite_active_predictions_fail():
    output, inp, target = case(batch=1)
    with torch.no_grad():
        output.coordinates[0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="nonfinite predicted coordinates"):
        OFoldLoss()(output, inp, target)


def test_batch_loss_equals_average_of_structure_losses():
    output, inp, target = case(batch=2)
    target.resolution_mask[1] = False
    objective = OFoldLoss(alpha_bond=1.0, alpha_pae=1.0)
    combined = objective(output, inp, target)

    def select(item, index):
        return SimpleNamespace(**{name: value[index : index + 1] for name, value in vars(item).items()})

    separately = torch.stack([objective(select(output, i), select(inp, i), select(target, i)) for i in range(2)]).mean()
    torch.testing.assert_close(combined, separately)


@pytest.mark.parametrize(
    "field",
    [
        "sigma_data",
        "min_resolution",
        "max_resolution",
        "alpha_diffusion",
        "weight_smooth_lddt",
        "alpha_bond",
        "alpha_distogram",
        "alpha_confidence",
        "alpha_pae",
        "dna_weight",
        "rna_weight",
        "ligand_weight",
    ],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_rejects_nonfinite_configuration(field, bad):
    with pytest.raises(ValueError):
        OFoldLoss(**{field: bad})


def test_nonfinite_active_logits_fail():
    output, inp, target = case(batch=1)
    with torch.no_grad():
        output.distogram_logits[0, 0, 1, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="nonfinite distogram"):
        OFoldLoss()(output, inp, target)


def test_atomized_nucleotide_uses_instance_modality():
    output, inp, target = case(batch=1)
    inp.token_features[0, 0] = 0
    inp.token_features[0, 0, TOKEN_INDEX["OTHER"]] = 1
    protein_loss = OFoldLoss(alpha_confidence=0.0).terms(output, inp, target).terms["diffusion"].values
    inp.atom_modality[0, 0] = 3
    rna_loss = OFoldLoss(alpha_confidence=0.0).terms(output, inp, target).terms["diffusion"].values
    assert not torch.allclose(protein_loss, rna_loss)
    inp.atom_modality[0, 0] = 0
    with pytest.raises(ValueError, match="known molecular modality"):
        OFoldLoss(alpha_confidence=0.0)(output, inp, target)


def test_empty_geometry_scopes_have_finite_gradient():
    output, inp, target = case(batch=1)
    target.coordinate_mask[0, 1:] = False
    target.truth_state[0, 1:] = int(TruthState.UNOBSERVED)
    target.coordinate_evidence[0, 1:] = int(CoordinateEvidence.NONE)
    result = OFoldLoss(alpha_bond=1.0).terms(output, inp, target)
    for name in ("smooth_lddt", "bond", "distogram", "plddt", "pae"):
        assert result.terms[name].count == 0
    result.loss.backward()
    assert torch.isfinite(output.coordinates.grad).all()
