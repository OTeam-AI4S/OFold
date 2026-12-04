# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from danling.tensors import NestedTensor

from ofold.model.alignment import AlignmentPlan, align_target
from ofold.model.alignment_plan import AtomSymmetry


class Target(SimpleNamespace):
    def clone(self, *, recurse):
        assert not recurse
        return copy(self)


def _nested(rows):
    return NestedTensor(rows, ragged_dims=(0,), batch_first=True)


def _symmetry(*maps):
    """Build component-local symmetry candidates from the test's full-axis maps."""
    stack = np.stack(maps)
    identity = np.arange(stack.shape[1], dtype=np.int64)
    changed = np.flatnonzero((stack != identity).any(axis=0))
    atoms = np.arange(changed[0], changed[-1] + 1) if len(changed) else identity
    return AtomSymmetry(atoms, stack[:, atoms])


def _example():
    coordinates = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    identity = np.arange(5, dtype=np.int64)
    swap = identity.copy()
    swap[[3, 4]] = swap[[4, 3]]
    return coordinates, AlignmentPlan(atoms=(_symmetry(identity, swap),))


def test_alignment_reorders_truth_and_evidence():
    coordinates, plan = _example()
    prediction = coordinates[[0, 1, 2, 4, 3]][None, None]
    target = Target(
        coordinates=coordinates[None],
        coordinate_mask=torch.ones(1, 5, dtype=torch.bool),
        truth_state=torch.tensor([[0, 0, 0, 3, 4]]),
        coordinate_evidence=torch.tensor([[1, 1, 1, 2, 3]]),
        resolved_label_mask=torch.tensor([[True, True, True, False, True]]),
        bond_atom_index=torch.tensor([[[0, 3], [1, 4]]]),
        bond_mask=torch.tensor([[True, False]]),
    )
    input = SimpleNamespace(atom_index=torch.arange(5)[None], atom_mask=torch.ones(1, 5, dtype=torch.bool))
    aligned = align_target(prediction, target, input, [plan])
    torch.testing.assert_close(aligned.coordinates[0], prediction[0, 0])
    assert aligned.coordinate_evidence[0].tolist() == [1, 1, 1, 3, 2]
    assert aligned.resolved_label_mask[0].tolist() == [True, True, True, True, False]
    assert aligned.bond_mask.tolist() == [[True, False]]
    assert target.coordinate_evidence[0].tolist() == [1, 1, 1, 2, 3]


def test_chain_then_source_atom_symmetry():
    first, _ = _example()
    other = torch.tensor([[0.0, 0.0, 0.0], [7.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 9.0], [10.0, 11.0, 0.0]])
    coordinates = torch.cat((first, other))
    identity = np.arange(10, dtype=np.int64)
    chain = np.r_[np.arange(5, 10), np.arange(5)]
    source_swap = identity.copy()
    source_swap[[3, 4]] = source_swap[[4, 3]]
    plan = AlignmentPlan(
        atoms=(_symmetry(identity, source_swap),),
        chain_swaps=((identity, chain),),
        chain_components=((np.arange(5), np.arange(5, 10)),),
    )
    target = Target(
        coordinates=coordinates[None],
        coordinate_mask=torch.ones(1, 10, dtype=torch.bool),
        truth_state=torch.arange(10)[None],
        coordinate_evidence=None,
        resolved_label_mask=None,
        bond_atom_index=None,
        bond_mask=None,
    )
    features = SimpleNamespace(atom_index=torch.arange(5, 10)[None], atom_mask=torch.ones(1, 5, dtype=torch.bool))
    prediction = first[[0, 1, 2, 4, 3]][None, None]
    aligned = align_target(prediction, target, features, [plan])
    torch.testing.assert_close(aligned.coordinates[0, 5:10], prediction[0, 0])
    assert aligned.truth_state[0, 5:10].tolist() == [0, 1, 2, 4, 3]


def test_alignment_rejects_underdetermined_correspondence():
    coordinates, plan = _example()
    observed = torch.tensor([[True, True, False, False, False]])
    target = Target(
        coordinates=coordinates[None],
        coordinate_mask=observed,
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
        bond_atom_index=None,
        bond_mask=None,
    )
    input = SimpleNamespace(atom_index=torch.arange(5)[None], atom_mask=torch.ones(1, 5, dtype=torch.bool))
    with pytest.raises(ValueError, match="three commonly observed"):
        align_target(coordinates[None, None], target, input, [plan])


def test_independent_ragged_batch_alignment():
    first, plan = _example()
    second = torch.cat((first, torch.tensor([[3.0, 0.0, 1.0]])))
    identity = np.arange(6, dtype=np.int64)
    target = Target(
        coordinates=_nested([first, second]),
        coordinate_mask=_nested([torch.ones(5, dtype=torch.bool), torch.ones(6, dtype=torch.bool)]),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
        bond_atom_index=None,
        bond_mask=None,
    )
    input = SimpleNamespace(
        atom_index=_nested([torch.arange(5), torch.arange(6)]),
        atom_mask=_nested([torch.ones(5, dtype=torch.bool), torch.ones(6, dtype=torch.bool)]),
    )
    predicted = NestedTensor([first[[0, 1, 2, 4, 3]][None], second[None]], ragged_dims=(1,), batch_first=True)
    aligned = align_target(predicted, target, input, [plan, AlignmentPlan(atoms=(_symmetry(identity),))])
    torch.testing.assert_close(aligned.coordinates.unbind(0)[0], predicted.unbind(0)[0][0])
    torch.testing.assert_close(aligned.coordinates.unbind(0)[1], second)


def test_alignment_rejects_invalid_unselected_candidate():
    coordinates, _ = _example()
    identity = np.arange(len(coordinates), dtype=np.int64)
    invalid = identity.copy()
    invalid[-1] = invalid[-2]
    target = Target(
        coordinates=coordinates[None],
        coordinate_mask=torch.ones(1, len(coordinates), dtype=torch.bool),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
        bond_atom_index=None,
        bond_mask=None,
    )
    features = SimpleNamespace(
        atom_index=torch.arange(len(coordinates))[None], atom_mask=torch.ones(1, len(coordinates), dtype=torch.bool)
    )
    with pytest.raises(ValueError, match="component-local permutations"):
        align_target(
            coordinates[None, None],
            target,
            features,
            [AlignmentPlan(atoms=(AtomSymmetry(identity, np.stack((identity, invalid))),))],
        )


def test_alignment_tie_selects_first_candidate():
    coordinates, plan = _example()
    coordinates[-1] = coordinates[-2]
    target = Target(
        coordinates=coordinates[None],
        coordinate_mask=torch.ones(1, len(coordinates), dtype=torch.bool),
        truth_state=torch.arange(len(coordinates))[None],
        coordinate_evidence=None,
        resolved_label_mask=None,
        bond_atom_index=None,
        bond_mask=None,
    )
    features = SimpleNamespace(
        atom_index=torch.arange(len(coordinates))[None], atom_mask=torch.ones(1, len(coordinates), dtype=torch.bool)
    )
    result = align_target(coordinates[None, None], target, features, [plan])
    torch.testing.assert_close(result.truth_state, target.truth_state)


def test_chain_alignment_rejects_nonfinite_observed_truth():
    first, _ = _example()
    coordinates = torch.cat((first, first + torch.tensor([8.0, 0.0, 0.0])))
    identity = np.arange(10, dtype=np.int64)
    swap = np.r_[np.arange(5, 10), np.arange(5)]
    plan = AlignmentPlan(
        atoms=(), chain_swaps=((identity, swap),), chain_components=((np.arange(5), np.arange(5, 10)),)
    )
    target = Target(
        coordinates=coordinates[None].clone(),
        coordinate_mask=torch.ones(1, 10, dtype=torch.bool),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
    )
    target.coordinates[0, 0, 0] = float("nan")
    features = SimpleNamespace(atom_index=torch.arange(10)[None], atom_mask=torch.ones(1, 10, dtype=torch.bool))
    with pytest.raises(ValueError, match="finite observed coordinates"):
        align_target(coordinates[None, None], target, features, [plan])


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("overlap", "disjoint"),
        ("out_of_bounds", "valid contiguous"),
        ("interleaved", "valid contiguous"),
        ("disconnected", "connected"),
        ("partial_swap", "complete copies"),
        ("mutated_swap", "full-axis permutations"),
    ],
)
def test_invalid_chain_assignments_are_rejected(kind, message):
    """A malformed or mutated plan must not generate an unvalidated chain assignment."""
    first, _ = _example()
    coordinates = torch.cat((first, first + torch.tensor([8.0, 0.0, 0.0])))
    identity = np.arange(10, dtype=np.int64)
    swap = np.r_[np.arange(5, 10), np.arange(5)]
    copies = (np.arange(5), np.arange(5, 10))
    swaps = ((identity, swap),)
    if kind == "overlap":
        copies = (np.arange(5), np.arange(5))
    elif kind == "out_of_bounds":
        copies = (np.arange(5), np.arange(6, 11))
    elif kind == "interleaved":
        copies = (np.arange(0, 10, 2), np.arange(1, 10, 2))
    elif kind == "disconnected":
        swaps = ()
    elif kind == "partial_swap":
        swap = identity.copy()
        swap[0], swap[5] = swap[5], swap[0]
        swaps = ((identity, swap),)
    plan = AlignmentPlan(atoms=(), chain_swaps=swaps, chain_components=(copies,))
    if kind == "mutated_swap":
        swap[0] = swap[1]
    target = Target(
        coordinates=coordinates[None],
        coordinate_mask=torch.ones(1, 10, dtype=torch.bool),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
    )
    features = SimpleNamespace(atom_index=torch.arange(10)[None], atom_mask=torch.ones(1, 10, dtype=torch.bool))
    with pytest.raises(ValueError, match=message):
        align_target(coordinates[None, None], target, features, [plan])


def test_chain_assignment_without_common_observed_atoms():
    """Unidentifiable chain rows retain the deterministic tied assignment."""
    fixed = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    first = torch.tensor([[5.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0]])
    second = torch.tensor([[-4.0, 0.0, 0.0], [-4.0, 1.0, 0.0], [-4.0, 0.0, 1.0]])
    coordinates = torch.cat((fixed, first, second))
    identity = np.arange(10, dtype=np.int64)
    swap = np.r_[np.arange(4), np.arange(7, 10), np.arange(4, 7)]
    plan = AlignmentPlan(
        atoms=(),
        chain_swaps=((identity, swap),),
        chain_components=((np.arange(4, 7), np.arange(7, 10)),),
    )
    target = Target(
        coordinates=coordinates[None],
        coordinate_mask=torch.tensor([[True, True, True, True, True, False, False, False, True, True]]),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
    )
    features = SimpleNamespace(atom_index=torch.arange(10)[None], atom_mask=torch.ones(1, 10, dtype=torch.bool))
    # Both movable-chain rows have an empty common mask, so the available
    # coordinates cannot distinguish their source copies under this scoring rule.
    result = align_target(coordinates[swap][None, None], target, features, [plan])
    torch.testing.assert_close(result.coordinates, target.coordinates)
    torch.testing.assert_close(result.coordinate_mask, target.coordinate_mask)


@pytest.mark.parametrize("location", ["atoms", "permutations", "chain_swap", "chain_component"])
@pytest.mark.parametrize("kind", ["fractional", "overflow"])
def test_alignment_rejects_nonintegral_or_overflowed_plan_indices(location, kind):
    """Invalid index dtypes or ranges must not silently select different atoms."""
    first, _ = _example()
    coordinates = torch.cat((first, first + torch.tensor([8.0, 0.0, 0.0])))
    identity = np.arange(10, dtype=np.int64)
    swap = np.r_[np.arange(5, 10), np.arange(5)]
    atoms = np.array([0, 1], dtype=np.int64)
    permutations = np.array([[0, 1], [1, 0]], dtype=np.int64)
    copies = (np.arange(5), np.arange(5, 10))
    if location == "atoms":
        atoms = atoms.astype(np.float64) + 0.1 if kind == "fractional" else np.array([0, 2**63], dtype=np.uint64)
    elif location == "permutations":
        permutations = (
            permutations.astype(np.float64) + 0.1 if kind == "fractional" else np.array([[0, 2**63]], dtype=np.uint64)
        )
    elif location == "chain_swap":
        swap = swap.astype(np.float64) + 0.1 if kind == "fractional" else np.array([2**63] * 10, dtype=np.uint64)
    else:
        copies = (
            (copies[0].astype(np.float64) + 0.1, copies[1])
            if kind == "fractional"
            else (np.array([2**63] * 5, dtype=np.uint64), copies[1])
        )
    plan = AlignmentPlan(
        atoms=(AtomSymmetry(atoms, permutations),),
        chain_swaps=((identity, swap),),
        chain_components=(copies,),
    )
    target = Target(
        coordinates=coordinates[None],
        coordinate_mask=torch.ones(1, 10, dtype=torch.bool),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
    )
    features = SimpleNamespace(atom_index=torch.arange(10)[None], atom_mask=torch.ones(1, 10, dtype=torch.bool))
    message = "integer dtype" if kind == "fractional" else "int64 range"
    with pytest.raises(ValueError, match=message):
        align_target(coordinates[None, None], target, features, [plan])
