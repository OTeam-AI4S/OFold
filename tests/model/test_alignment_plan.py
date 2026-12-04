# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

"""Chemical identity requirements for independent alignment truth."""

from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ofold.data.molecular import MolecularSystem
from ofold.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofold.io import read_structure
from ofold.model.alignment import align_target
from ofold.model.alignment_plan import build_alignment_plan
from ofold.model.layout import LayoutTable, slot_map, token_layout
from ofold.model.preparation import PreparationContext, PreparationRecord, PreparedInput
from ofold.model.processor import OFoldProcessor
from ofold.pipelines.input import resolve_structure_input
from ofold.provenance import Records


def prepared(structure):
    layout = token_layout(
        structure.system, LayoutTable(centre_atom={}, frame_atoms={}, representative={}, representative_default={})
    )
    return PreparedInput(
        None,
        PreparationContext(
            structure,
            slot_map(structure.system, layout),
            PreparationRecord(Records.empty(), np.zeros(len(structure.system.component_symbol), dtype=np.uint8)),
        ),
    )


def test_independent_structure_rejects_changed_element(peptide):
    structure = peptide("ALA")
    arrays = structure.system.build()
    arrays.columns["atomic_number"][0] = 8 if arrays.columns["atomic_number"][0] != 8 else 6
    altered_system = MolecularSystem.from_arrays(arrays)
    altered_truth = Structure.from_arrays(altered_system, structure.build())
    with pytest.raises(ValueError, match="differs in atomic_number"):
        build_alignment_plan(prepared(structure), altered_truth)


def test_unrelated_truth_is_rejected(peptide):
    structure = peptide("ALA")
    truth = peptide("GLY")
    with pytest.raises(ValueError, match="complete atom bijection"):
        build_alignment_plan(prepared(structure), truth)


def test_independent_identical_molecular_graph(peptide, library):
    structure = peptide("ALA")
    independent_system = MolecularSystem.from_arrays(structure.system.build())
    truth = Structure.from_arrays(independent_system, structure.build())
    processor = OFoldProcessor()
    task = processor.prepare_input(structure, library=library)
    target, plan = processor.prepare_alignment(truth, prepared=task)
    slots = task.features.atom_index[0].long()
    prediction = target.coordinates[:, slots].unsqueeze(1)
    matched = align_target(prediction, target, task.features, [plan])
    torch.testing.assert_close(matched.coordinates[:, slots], prediction[:, 0])


def test_pdb_training_alignment(library):
    path = Path(__file__).resolve().parents[2] / "examples/data/tripeptide.pdb"
    structure, _ = read_structure(path, library=library)
    processor = OFoldProcessor()
    task = processor.prepare_input(structure, library=library)
    truth, plan = processor.prepare_alignment(structure, prepared=task)
    assert truth.coordinate_mask.any()
    assert truth.bond_atom_index.shape[-1] > 0
    assert truth.bond_mask.any()
    slots = task.features.atom_index[0].long()
    prediction = truth.coordinates[:, slots].unsqueeze(1)
    matched = align_target(prediction, truth, task.features, [plan])
    torch.testing.assert_close(matched.coordinates[:, slots], prediction[:, 0])


def test_six_chain_alignment_selects_exchange(peptide):
    structure = peptide("ALA", copies=6)
    plan = build_alignment_plan(prepared(structure), structure)
    size = len(structure.system.atom_symbol)
    coordinates = torch.randn(size, 3, generator=torch.Generator().manual_seed(9))
    ptr = structure.system.component_atom_ptr[structure.system.instance_component_ptr]
    swapped = torch.arange(size)
    swapped[ptr[0] : ptr[1]] = torch.arange(ptr[1], ptr[2])
    swapped[ptr[1] : ptr[2]] = torch.arange(ptr[0], ptr[1])

    class Target(SimpleNamespace):
        def clone(self, *, recurse):
            return copy(self)

    truth = Target(
        coordinates=coordinates[None],
        coordinate_mask=torch.ones(1, size, dtype=torch.bool),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
        bond_atom_index=None,
        bond_mask=None,
    )
    features = SimpleNamespace(atom_index=torch.arange(size)[None], atom_mask=torch.ones(1, size, dtype=torch.bool))
    aligned = align_target(coordinates[swapped][None, None], truth, features, [plan])
    torch.testing.assert_close(aligned.coordinates[0], coordinates[swapped])


def test_unobserved_hydrogens_do_not_block_symmetric_heavy_atoms(library):
    structure, _ = resolve_structure_input({"entities": [{"id": "L", "smiles": "c1ccccc1"}]}, library=library)
    system = structure.system
    reference, _ = system.reference_coordinates()
    heavy = system.atomic_number != 1
    structure, _ = replace_coordinates(
        structure, np.flatnonzero(heavy), reference[heavy], scope=heavy, evidence=CoordinateEvidence.OBSERVED
    )
    plan = build_alignment_plan(prepared(structure), structure)
    assert any(
        np.any(group.permutations[1:, heavy[group.atoms]] != group.atoms[heavy[group.atoms]]) for group in plan.atoms
    )


def test_fixed_stereocentre_validates_moving_neighbors(peptide):
    from ofold.chemistry.rdkit import _Graph
    from ofold.model.alignment_plan import _preserves_stereo

    system = peptide("ALA").system
    graph = _Graph(system, np.zeros(len(system.atom_symbol), dtype=bool))
    row = 0
    center = int(system.stereocentre_atom[row])
    neighbors = [int(x) for x in system.stereocentre_neighbors[row] if x >= 0]
    assert len(neighbors) >= 2
    identity = np.arange(len(system.atom_symbol))
    swap = identity.copy()
    swap[neighbors[0]], swap[neighbors[1]] = swap[neighbors[1]], swap[neighbors[0]]
    assert swap[center] == center
    assert _preserves_stereo(graph, identity)
    assert not _preserves_stereo(graph, swap)


@pytest.mark.parametrize(
    ("smiles", "expected_swap"),
    [("CC(=O)[O-]", True), ("[O-]C=O", True), ("CC(=O)O", False), ("CC(=[18O])[O-]", False)],
)
def test_carboxylate_symmetry_requires_deprotonation(library, smiles, expected_swap):
    from ofold.chemistry.construction import Molecule, Recipe, build_system
    from ofold.chemistry.smiles import read_smiles
    from ofold.data.structure import CoordinateEvidence, replace_coordinates

    component = read_smiles(smiles, component_id="LIG").component
    system, _, _ = build_system(Recipe({"L": Molecule(("LIG",))}, {"L": "L"}), library, {"LIG": component})
    heavy = np.flatnonzero(system.atomic_number != 1)
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        heavy,
        np.stack((heavy, heavy**2, heavy**3), axis=1).astype(float),
        scope=np.ones(len(system.atom_symbol), dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    plan = build_alignment_plan(prepared(structure), structure)
    oxygen = np.flatnonzero(system.atomic_number == 8)
    assert len(oxygen) == 2
    swapped = any(
        row[np.searchsorted(group.atoms, oxygen[0])] == oxygen[1]
        and row[np.searchsorted(group.atoms, oxygen[1])] == oxygen[0]
        for group in plan.atoms
        if np.isin(oxygen, group.atoms).all()
        for row in group.permutations
    )
    assert swapped == expected_swap


def test_sparse_stereo_matches_full_validation(peptide, library):
    """Sparse checks preserve the full graph result, including fixed centres and references."""
    from ofold.chemistry.rdkit import _Graph
    from ofold.model.alignment_plan import _preserves_stereo

    structures = [peptide("ALA", "GLY", copies=2)]
    for smiles in ("F/C=C/F", "N[C@@H](C)C(=O)O"):
        structure, _ = resolve_structure_input({"entities": [{"id": "L", "smiles": smiles}]}, library=library)
        structures.append(structure)
    rng = np.random.default_rng(23)
    for structure in structures:
        system = structure.system
        graph = _Graph(system, np.zeros(len(system.atom_symbol), dtype=bool))
        size = len(system.atom_symbol)
        candidates = [np.arange(size)]
        for _ in range(80):
            mapping = np.arange(size)
            a, b = rng.choice(size, 2, replace=False)
            mapping[a], mapping[b] = mapping[b], mapping[a]
            candidates.append(mapping)
        for mapping in candidates:
            full = graph.stereo_kept({i: int(value) for i, value in enumerate(mapping)}, set())
            assert _preserves_stereo(graph, mapping) == full


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_three_equivalent_chains_follow_cycle(library, independent, partial):
    """A valid three-cycle is found from the public processor's prepared target."""
    from ofold.chemistry.construction import PolymerSequence, Recipe, build_system

    recipe = Recipe(
        {"P": PolymerSequence("polypeptide(L)", ("ALA",)), "Q": PolymerSequence("polypeptide(L)", ("GLY",))},
        {"A": "P", "B": "P", "C": "P", "D": "Q"},
    )
    system, _, _ = build_system(recipe, library)
    reference, _ = system.reference_coordinates()
    ptr = system.component_atom_ptr[system.instance_component_ptr]
    coordinates = reference.copy()
    for index, shift in enumerate(((0, 0, 0), (11, 0, 0), (0, 13, 0), (0, 0, 17))):
        coordinates[ptr[index] : ptr[index + 1]] += np.asarray(shift)
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        np.arange(len(coordinates)),
        coordinates,
        scope=np.ones(len(coordinates), dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    processor = OFoldProcessor()
    options = {}
    if partial:
        from ofold.data.validation import pointer_to_index

        component_instance = pointer_to_index(system.instance_component_ptr)

        def crop(_structure, layout, *, required, generator):
            return np.isin(component_instance[layout.token_component], (1, 3))

        options = {"cropper": crop, "generator": np.random.default_rng(7)}
    task = processor.prepare_input(structure, library=library, **options)
    truth = (
        Structure.from_arrays(MolecularSystem.from_arrays(system.build()), structure.build())
        if independent
        else structure
    )
    target, plan = processor.prepare_alignment(truth, prepared=task)
    permutation = np.arange(len(coordinates))
    for destination, source in enumerate((1, 2, 0)):
        permutation[ptr[destination] : ptr[destination + 1]] = np.arange(ptr[source], ptr[source + 1])
    slots = task.features.atom_index[0].long()
    prediction = target.coordinates[0, torch.as_tensor(permutation)[slots]][None, None]
    matched = align_target(prediction, target, task.features, [plan])
    torch.testing.assert_close(matched.coordinates[0, slots], prediction[0, 0])


def test_three_cycle_without_distinct_anchor(library):
    """Equivalent copies can establish the reference frame themselves."""
    from ofold.chemistry.construction import PolymerSequence, Recipe, build_system

    recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA",))}, {"A": "P", "B": "P", "C": "P"})
    system, _, _ = build_system(recipe, library)
    count = len(system.atom_symbol)
    coordinates = np.random.default_rng(7).normal(size=(count, 3)) * 5
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        np.arange(count),
        coordinates,
        scope=np.ones(count, dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    processor = OFoldProcessor()
    task = processor.prepare_input(structure, library=library)
    target, plan = processor.prepare_alignment(structure, prepared=task)
    ptr = system.component_atom_ptr[system.instance_component_ptr]
    permutation = np.arange(count)
    for destination, source in enumerate((1, 2, 0)):
        permutation[ptr[destination] : ptr[destination + 1]] = np.arange(ptr[source], ptr[source + 1])
    slots = task.features.atom_index[0].long()
    prediction = target.coordinates[0, torch.as_tensor(permutation)[slots]][None, None]
    matched = align_target(prediction, target, task.features, [plan])
    torch.testing.assert_close(matched.coordinates[0, slots], prediction[0, 0])


def test_fixed_chain_anchors_sparse_copies(library):
    """A fixed chain resolves the frame when no exchangeable chain can."""
    from ofold.chemistry.construction import PolymerSequence, Recipe, build_system

    recipe = Recipe(
        {"P": PolymerSequence("polypeptide(L)", ("ALA",)), "Q": PolymerSequence("polypeptide(L)", ("GLY",))},
        {"A": "P", "B": "P", "D": "Q"},
    )
    system, _, _ = build_system(recipe, library)
    count = len(system.atom_symbol)
    ptr = system.component_atom_ptr[system.instance_component_ptr]
    observed = np.zeros(count, dtype=bool)
    for index in (0, 1):
        observed[ptr[index] : ptr[index] + 2] = True
    observed[ptr[2] : ptr[3]] = True
    coordinates = np.random.default_rng(2).normal(size=(count, 3)) * 5
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        np.flatnonzero(observed),
        coordinates[observed],
        scope=observed,
        evidence=CoordinateEvidence.OBSERVED,
    )
    processor = OFoldProcessor()
    task = processor.prepare_input(structure, library=library)
    target, plan = processor.prepare_alignment(structure, prepared=task)
    permutation = np.arange(count)
    permutation[ptr[0] : ptr[1]] = np.arange(ptr[1], ptr[2])
    permutation[ptr[1] : ptr[2]] = np.arange(ptr[0], ptr[1])
    slots = task.features.atom_index[0].long()
    source = torch.as_tensor(permutation)[slots]
    prediction = target.coordinates[0, source][None, None]
    matched = align_target(prediction, target, task.features, [plan])
    active = target.coordinate_mask[0, source]
    torch.testing.assert_close(matched.coordinates[0, slots][active], prediction[0, 0][active])


def test_matching_preserves_cross_chain_bonds(library):
    """Matching must not select a chain swap that breaks known covalent bonds."""
    from ofold.chemistry.construction import PolymerSequence, Recipe, RecipeBond, build_system
    from ofold.data.molecular import AtomSite, BondKind

    bonds = tuple(
        RecipeBond(AtomSite(a, 0, "CB"), AtomSite(b, 0, "SG"), 1, BondKind.COVALENT, leaving=(("HB3",), ("HG",)))
        for a, b in (("A", "C"), ("B", "D"))
    )
    recipe = Recipe(
        {"P": PolymerSequence("polypeptide(L)", ("ALA",)), "Q": PolymerSequence("polypeptide(L)", ("CYS",))},
        {"A": "P", "B": "P", "C": "Q", "D": "Q"},
        bonds,
    )
    system, _, _ = build_system(recipe, library)
    count = len(system.atom_symbol)
    coordinates = np.random.default_rng(3).normal(size=(count, 3))
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        np.arange(count),
        coordinates,
        scope=np.ones(count, dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    processor = OFoldProcessor()
    task = processor.prepare_input(structure, library=library)
    target, plan = processor.prepare_alignment(structure, prepared=task)
    ptr = system.component_atom_ptr[system.instance_component_ptr]
    invalid = np.arange(count)
    invalid[ptr[0] : ptr[1]] = np.arange(ptr[1], ptr[2])
    invalid[ptr[1] : ptr[2]] = np.arange(ptr[0], ptr[1])
    slots = task.features.atom_index[0].long()
    prediction = target.coordinates[0, torch.as_tensor(invalid)[slots]][None, None]
    matched = align_target(prediction, target, task.features, [plan])
    distances = torch.cdist(matched.coordinates[0].double(), target.coordinates[0].double())
    mapping = distances.argmin(dim=-1).cpu().numpy()
    assert float(distances.min(dim=-1).values.max()) < 1e-6
    first, second = system.edge_index
    edges = {tuple(sorted((int(a), int(b)))) for a, b in zip(first, second, strict=True)}
    assert {tuple(sorted((int(mapping[a]), int(mapping[b])))) for a, b in zip(first, second, strict=True)} == edges


def test_equivalent_chains_reject_collinear_rollout(peptide):
    """A chain assignment needs enough non-collinear geometry to fix a frame."""
    structure = peptide("ALA", copies=2)
    plan = build_alignment_plan(prepared(structure), structure)
    count = len(structure.system.atom_symbol)

    class Target(SimpleNamespace):
        def clone(self, *, recurse):
            return copy(self)

    target = Target(
        coordinates=torch.randn(1, count, 3, generator=torch.Generator().manual_seed(31)),
        coordinate_mask=torch.ones(1, count, dtype=torch.bool),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
        bond_atom_index=None,
        bond_mask=None,
    )
    features = SimpleNamespace(atom_index=torch.arange(count)[None], atom_mask=torch.ones(1, count, dtype=torch.bool))
    with pytest.raises(ValueError, match="non-collinear"):
        align_target(torch.zeros(1, 1, count, 3), target, features, [plan])


def test_ragged_batch_matches_equivalent_chains(peptide):
    """Distinct structures in one batch receive independent chain assignments."""
    from danling.tensors import NestedTensor

    structures = (peptide("ALA", copies=2), peptide("ALA", "GLY", copies=3))
    plans = [build_alignment_plan(prepared(structure), structure) for structure in structures]
    coordinates = []
    predictions = []
    indices = []
    masks = []
    for index, structure in enumerate(structures):
        system = structure.system
        count = len(system.atom_symbol)
        truth = torch.randn(count, 3, generator=torch.Generator().manual_seed(81 + index))
        ptr = system.component_atom_ptr[system.instance_component_ptr]
        swap = torch.arange(count)
        swap[ptr[0] : ptr[1]] = torch.arange(ptr[1], ptr[2])
        swap[ptr[1] : ptr[2]] = torch.arange(ptr[0], ptr[1])
        coordinates.append(truth)
        predictions.append(truth[swap][None])
        indices.append(torch.arange(count))
        masks.append(torch.ones(count, dtype=torch.bool))

    class Target(SimpleNamespace):
        def clone(self, *, recurse):
            return copy(self)

    def nested(rows):
        return NestedTensor(rows, ragged_dims=(0,), batch_first=True)

    target = Target(
        coordinates=nested(coordinates),
        coordinate_mask=nested(masks),
        truth_state=None,
        coordinate_evidence=None,
        resolved_label_mask=None,
        bond_atom_index=None,
        bond_mask=None,
    )
    features = SimpleNamespace(atom_index=nested(indices), atom_mask=nested(masks))
    predicted = NestedTensor(predictions, ragged_dims=(1,), batch_first=True)
    matched = align_target(predicted, target, features, plans)
    for actual, expected in zip(matched.coordinates.unbind(0), predictions, strict=True):
        torch.testing.assert_close(actual, expected[0])


@pytest.mark.parametrize("missing_copy", [None, "source", "destination"])
def test_symmetry_of_uncropped_source_chain(library, missing_copy):
    """A source outside the crop retains its own valid atom correspondence."""
    from ofold.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
    from ofold.chemistry.smiles import read_smiles
    from ofold.data.validation import pointer_to_index

    component = read_smiles("c1ccccc1", component_id="QZZQ").component
    recipe = Recipe(
        {"ring": Molecule(("QZZQ",)), "anchor": PolymerSequence("polypeptide(L)", ("ALA",))},
        {"A": "ring", "B": "ring", "D": "anchor"},
    )
    system, _, _ = build_system(recipe, library, {"QZZQ": component})
    ptr = system.component_atom_ptr[system.instance_component_ptr]
    n = len(system.atom_symbol)
    assert ptr[1] - ptr[0] == ptr[2] - ptr[1] == 12
    coordinates = system.reference_coordinates()[0].copy()
    for i, shift in enumerate(((0, 0, 0), (15, 1, 3), (1, 20, 4))):
        coordinates[ptr[i] : ptr[i + 1]] += np.asarray(shift)
    observed = np.ones(n, dtype=bool)
    if missing_copy is not None:
        observed[ptr[0] if missing_copy == "source" else ptr[1]] = False
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        np.flatnonzero(observed),
        coordinates[observed],
        scope=np.ones(n, dtype=bool),
        evidence=CoordinateEvidence.OBSERVED,
    )
    component_instance = pointer_to_index(system.instance_component_ptr)

    def crop(_structure, layout, *, required, generator):
        return np.isin(component_instance[layout.token_component], (1, 2))

    processor = OFoldProcessor()
    task = processor.prepare_input(structure, library=library, cropper=crop, generator=np.random.default_rng(7))
    target, plan = processor.prepare_alignment(structure, prepared=task)
    # Ring reflection fixes atom zero and preserves the carbon cycle and the six C-H bonds.
    source_reflection = np.arange(n)
    source_reflection[:12] = np.array([0, 5, 4, 3, 2, 1, 6, 11, 10, 9, 8, 7])
    chain_swap = np.arange(n)
    chain_swap[ptr[0] : ptr[1]] = np.arange(ptr[1], ptr[2])
    chain_swap[ptr[1] : ptr[2]] = np.arange(ptr[0], ptr[1])
    expected = source_reflection[chain_swap]
    slots = task.features.atom_index[0].long()
    source = torch.from_numpy(expected)[slots]
    prediction = target.coordinates[0, source][None, None]
    matched = align_target(prediction, target, task.features, [plan])
    torch.testing.assert_close(matched.coordinates[0, slots], prediction[0, 0])
    for name in ("coordinate_mask", "truth_state", "coordinate_evidence", "resolved_label_mask"):
        torch.testing.assert_close(getattr(matched, name)[0, slots], getattr(target, name)[0, source])
