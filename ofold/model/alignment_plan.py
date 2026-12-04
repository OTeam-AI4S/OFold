# OFold
# Copyright (C) 2026-Present Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Conservative, chemically validated candidate maps for training alignment."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from ..chemistry.rdkit import _Graph, _grouped, symmetry_candidates
from ..data.molecular import AtomFate, BondKind
from ..data.stereo import permutation_parity
from ..data.structure import Structure
from ..provenance import known
from .preparation import PreparedInput
from .targets import match_atoms


@dataclass(frozen=True)
class AtomSymmetry:
    r"""Component-local candidate maps in canonical atom indices, identity first."""

    atoms: NDArray[np.int64]
    permutations: NDArray[np.int64]


@dataclass(frozen=True)
class AlignmentPlan:
    r"""Chemically verified local symmetries and swap-generated chain groups.

    ``atoms`` stores component-local source maps. ``chain_swaps`` stores full-axis
    maps with identity first. ``chain_components`` records copies connected by
    verified swaps. Plans remain paired with their prepared input and truth.
    """

    atoms: tuple[AtomSymmetry, ...]
    chain_swaps: tuple[tuple[NDArray[np.int64], ...], ...] = ()
    limitations: tuple[str, ...] = ()
    chain_components: tuple[tuple[NDArray[np.int64], ...], ...] = ()


def build_alignment_plan(prepared: PreparedInput, target: Structure, *, max_candidates: int = 256) -> AlignmentPlan:
    r"""Construct chemistry-preserving chain and local atom candidates.

    Independent truth requires an exact bijective identity mapping whose atom,
    bond and stereochemical graph agrees with the prepared input. Chain
    copies with incomplete connectivity are refused; candidate swaps must
    preserve every inter-instance bond and all other graph properties.
    Incomplete components and swaps depending on uncertain chemistry are
    excluded and reported in ``limitations``. Every chain group uses the same
    swap-generated assignment rule; coupled permutations and cycles outside
    that subgroup may be omitted. ``max_candidates`` bounds local atom
    symmetry enumeration.
    """
    system = prepared.context.structure.system
    target_rows = _target_mapping(system, target)
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    count = len(system.atom_symbol)
    identity = np.arange(count, dtype=np.int64)
    component_ptr = system.instance_component_ptr
    atom_ptr = system.component_atom_ptr[component_ptr]
    n_instances = len(system.instance_entity)
    owner = np.repeat(np.arange(n_instances), np.diff(atom_ptr))
    first, second = system.edge_index
    atom_names = system.text("atom", system.atom_symbol)
    component_names = system.text("component", system.component_symbol)
    instance_names = system.text("instance", system.instance_symbol)
    groups: dict[tuple, list[int]] = {}
    for index in range(n_instances):
        a, b = atom_ptr[index : index + 2]
        c, d = component_ptr[index : index + 2]
        key = (
            int(system.instance_entity[index]),
            tuple(component_names[c:d]),
            tuple(np.diff(system.component_atom_ptr[c : d + 1])),
            tuple(atom_names[a:b]),
        )
        groups.setdefault(key, []).append(index)

    chain_swaps: list[tuple[NDArray[np.int64], ...]] = []
    limitations = []
    chain_components = []
    graph = _Graph(system, np.zeros(count, dtype=bool))
    uncertain_atoms = np.zeros(count, dtype=bool)
    for name in ("atomic_number_state", "formal_charge_state", "implicit_hydrogens_state", "atom_aromatic_state"):
        uncertain_atoms |= ~known(getattr(system, name))
    for index in np.flatnonzero(~known(system.stereocentre_state) | _grouped(system)):
        uncertain_atoms[system.stereocentre_atom[index]] = True
        neighbors = system.stereocentre_neighbors[index]
        uncertain_atoms[neighbors[neighbors >= 0]] = True
    for index in np.flatnonzero(~known(system.stereobond_state)):
        edge = system.stereobond_edge[index]
        uncertain_atoms[[first[edge], second[edge]]] = True
        references = system.stereobond_reference[index]
        uncertain_atoms[references[references >= 0]] = True
    uncertain_edges = ~known(system.bond_kind_state) | ~known(system.bond_aromatic_state)
    uncertain_edges |= (system.bond_kind == BondKind.COVALENT) & ~known(system.bond_order_state)
    for copies in groups.values():
        if len(copies) < 2:
            continue
        group_label = ",".join(instance_names[copies].tolist())
        group_atoms = np.isin(owner, copies)
        cross = (owner[first] != owner[second]) & (group_atoms[first] | group_atoms[second])
        if cross.any():
            limitations.append(
                f"chain group {group_label}: {int(cross.sum())} cross-instance bonds; "
                "coupled permutations across groups are not searched"
            )
        if not system.instance_connections_complete[copies].all():
            raise ValueError("chain alignment requires complete instance connections")
        if np.isin(owner[system.external_atom], copies).any():
            raise ValueError("chain alignment does not support external bonds")

        def swaps(instances):
            yield tuple(instances)
            for first_copy, second_copy in combinations(range(len(instances)), 2):
                order = instances.copy()
                order[first_copy], order[second_copy] = order[second_copy], order[first_copy]
                yield tuple(order)

        candidates = []
        uncertain_count = 0
        graph_rejected = 0
        for order in swaps(copies):
            mapping = identity.copy()
            for destination, source in zip(copies, order, strict=True):
                mapping[atom_ptr[destination] : atom_ptr[destination + 1]] = np.arange(
                    atom_ptr[source], atom_ptr[source + 1]
                )
            changed = mapping != identity
            incident = changed[first] | changed[second]
            affected = changed.copy()
            affected[first[incident]] = True
            affected[second[incident]] = True
            if (affected & uncertain_atoms).any() or (incident & uncertain_edges).any():
                uncertain_count += 1
                continue
            # Exact corresponding atom properties and complete graph labels are
            # required: entity identifiers alone do not prove equal chemistry.
            for name in (
                "atomic_number",
                "atomic_number_state",
                "isotope",
                "formal_charge",
                "formal_charge_state",
                "implicit_hydrogens",
                "implicit_hydrogens_state",
                "atom_aromatic",
                "atom_aromatic_state",
                "atom_fate",
                "atom_endpoint_state",
            ):
                column = getattr(system, name)
                if not np.array_equal(column[changed], column[mapping[changed]]):
                    break
            else:
                column = None
            if column is not None:
                graph_rejected += 1
                continue
            legal = True
            for edge in np.flatnonzero(incident):
                x, y = first[edge], second[edge]
                other = graph.edge.get((int(mapping[x]), int(mapping[y])))
                if other is None:
                    legal = False
                    break
                for name in (
                    "bond_kind",
                    "bond_kind_state",
                    "bond_order",
                    "bond_order_state",
                    "bond_aromatic",
                    "bond_aromatic_state",
                ):
                    column = getattr(system, name)
                    if column[edge] != column[other]:
                        legal = False
                        break
                if not legal:
                    break
                if system.bond_direction_state[edge] != system.bond_direction_state[other]:
                    legal = False
                    break
                same_direction = int(mapping[x]) == int(first[other])
                direction = int(system.bond_direction[edge]) * (1 if same_direction else -1)
                if direction != int(system.bond_direction[other]):
                    legal = False
                    break
            if not legal:
                graph_rejected += 1
                continue
            if _preserves_stereo(graph, mapping):
                candidates.append(mapping)
            else:
                graph_rejected += 1
        if uncertain_count:
            limitations.append(
                f"chain group {group_label}: {uncertain_count} candidates excluded "
                "due to uncertain atom or stereochemical evidence"
            )
        if graph_rejected:
            limitations.append(
                f"chain group {group_label}: {graph_rejected} candidates excluded by molecular graph or stereochemistry"
            )
        if not candidates or not np.array_equal(candidates[0], identity):
            raise ValueError("identity chain alignment failed chemical validation")
        chain_swaps.extend((candidates[0], candidate) for candidate in candidates[1:])
        # Each accepted swap is a complete-system graph automorphism. The swaps in
        # every connected component generate all permutations of those copies, so
        # a one-to-one assignment within the component remains chemically valid.
        parent = {copy: copy for copy in copies}

        def root(copy):
            while parent[copy] != copy:
                copy = parent[copy]
            return copy

        for candidate in candidates[1:]:
            moved = [copy for copy in copies if candidate[atom_ptr[copy]] != atom_ptr[copy]]
            if len(moved) != 2:
                raise ValueError("chain candidate must be an exchange of two copies")
            parent[root(moved[0])] = root(moved[1])
        connected: dict[int, list[int]] = {}
        for copy in copies:
            connected.setdefault(root(copy), []).append(copy)
        for component in connected.values():
            if len(component) > 1:
                chain_components.append(tuple(np.arange(atom_ptr[c], atom_ptr[c + 1]) for c in component))
        if len(connected) > 1:
            limitations.append(
                f"chain group {group_label}: only swap-generated components searched; other legal cycles may be omitted"
            )
    # The chain assignment can replace cropped atoms with corresponding atoms
    # from any copy in the same verified component.  Generate local symmetry
    # separately for every reachable source, using that source's own evidence.
    slots = np.asarray(prepared.context.slots.atom, dtype=np.int64)
    slots = slots[slots >= 0]
    reachable_parts = [slots]
    for chain_group in chain_components:
        local = [slots[(slots >= copy[0]) & (slots <= copy[-1])] - copy[0] for copy in chain_group]
        offsets = np.unique(np.concatenate(local))
        if offsets.size:
            reachable_parts.extend(copy[offsets] for copy in chain_group)
    reachable = np.unique(np.concatenate(reachable_parts))
    source_components = np.searchsorted(system.component_atom_ptr[1:], reachable, side="right")
    selected = np.union1d(prepared.context.slots.layout.token_component, source_components)
    complete = (
        system.component_topology_complete & system.component_heavy_atoms_complete & system.component_hydrogens_complete
    )
    incomplete = selected[~complete[selected]]
    if len(incomplete):
        limitations.append(
            f"atom symmetry not enumerated for {len(incomplete)} incomplete components; "
            f"canonical component indices: {','.join(map(str, incomplete.tolist()))}"
        )
    observed = target.coordinate_mask[target_rows] & (system.atom_fate != AtomFate.UNDETERMINED)
    observed &= ~(known(target.occupancy_state[target_rows]) & (target.occupancy[target_rows] <= 0))
    ambiguous_acids = []
    for component in selected:
        if component_names[component] not in ("ASP", "GLU"):
            continue
        start, stop = system.component_atom_ptr[component : component + 2]
        names = atom_names[start:stop]
        terminal = np.flatnonzero(np.isin(names, ("OD1", "OD2", "OE1", "OE2"))) + start
        if len(terminal) != 2:
            continue
        charge_known = known(system.formal_charge_state[terminal]).all()
        hydrogen_known = known(system.implicit_hydrogens_state[terminal]).all()
        hydrogens = [atom for oxygen in terminal for atom in graph.neighbors[oxygen] if system.atomic_number[atom] == 1]
        neutral_unobserved = (
            charge_known
            and (system.formal_charge[terminal] == 0).all()
            and bool(hydrogens)
            and not observed[hydrogens].any()
        )
        if not charge_known or not hydrogen_known or neutral_unobserved:
            ambiguous_acids.append(int(component))
    if ambiguous_acids:
        limitations.append(
            f"ASP/GLU resonance not inferred for {len(ambiguous_acids)} components "
            "with unknown charge/hydrogens or neutral reference with unobserved "
            f"acid proton; canonical component indices: {','.join(map(str, ambiguous_acids))}"
        )
    symmetry, _ = symmetry_candidates(
        system, selected, resonance=True, pinned=(~observed) & (system.atomic_number != 1), max_mappings=max_candidates
    )
    atom_groups = []
    for group in range(len(symmetry.component)):
        start, end = symmetry.atoms_ptr[group : group + 2]
        left, right = symmetry.permutation_ptr[group : group + 2]
        atoms = symmetry.atoms[start:end]
        rows = symmetry.permutation[left:right].reshape(-1, len(atoms))
        # Retain alternatives distinguishable on any reachable source slot.
        # Each candidate stores only this component, not the full system axis.
        visible = np.isin(atoms, reachable)
        maps = []
        seen = set()
        for row in rows:
            key = row[visible].tobytes()
            if key not in seen:
                seen.add(key)
                maps.append(row.copy())
        if len(maps) > 1:
            atom_groups.append(AtomSymmetry(atoms.copy(), np.stack(maps)))
    return AlignmentPlan(tuple(atom_groups), tuple(chain_swaps), tuple(limitations), tuple(chain_components))


def _target_mapping(system, target: Structure) -> NDArray[np.int64]:
    """Prove identity correspondence is a bijective chemical graph isomorphism."""
    other = target.system
    rows = match_atoms(system, np.arange(len(system.atom_symbol), dtype=np.int64), target)
    if other is system:
        return rows
    if len(rows) != len(other.atom_symbol) or (rows < 0).any() or len(np.unique(rows)) != len(rows):
        raise ValueError("independent alignment target requires a complete atom bijection")
    for name in (
        "atomic_number",
        "isotope",
        "formal_charge",
        "implicit_hydrogens",
        "atom_aromatic",
        "atom_fate",
        "atom_endpoint_state",
    ):
        if not np.array_equal(getattr(system, name), getattr(other, name)[rows]):
            raise ValueError(f"independent alignment target differs in {name}")
    for name in ("atomic_number_state", "formal_charge_state", "implicit_hydrogens_state", "atom_aromatic_state"):
        if not known(getattr(system, name)).all() or not known(getattr(other, name)).all():
            raise ValueError(f"independent alignment target has uncertain {name}")
    first, second = system.edge_index
    other_first, other_second = other.edge_index
    if len(first) != len(other_first):
        raise ValueError("independent alignment target differs in bond count")
    edges = {tuple(sorted((int(a), int(b)))): i for i, (a, b) in enumerate(zip(other_first, other_second, strict=True))}
    edge_rows = []
    for a, b in zip(first, second, strict=True):
        i = edges.get(tuple(sorted((int(rows[a]), int(rows[b])))))
        if i is None:
            raise ValueError("independent alignment target differs in bond graph")
        edge_rows.append(i)
    edge_rows = np.asarray(edge_rows, dtype=np.int64)
    for name in ("bond_kind", "bond_order", "bond_aromatic"):
        if not np.array_equal(getattr(system, name), getattr(other, name)[edge_rows]):
            raise ValueError(f"independent alignment target differs in {name}")
    for name in ("bond_kind_state", "bond_order_state", "bond_aromatic_state"):
        if not known(getattr(system, name)).all() or not known(getattr(other, name)).all():
            raise ValueError(f"independent alignment target has uncertain {name}")
    # Directed bond interpretation and stereo groups need additional origin-aware
    # mapping. Do not infer equivalence when either is present.
    if (
        (system.bond_direction != 0).any()
        or (other.bond_direction != 0).any()
        or len(system.external_atom)
        or len(other.external_atom)
        or len(system.stereogroup_member)
        or len(other.stereogroup_member)
    ):
        raise ValueError("independent alignment target has unsupported directed, external or grouped stereo evidence")
    if not known(system.stereocentre_state).all() or not known(other.stereocentre_state).all():
        raise ValueError("independent alignment target has uncertain stereocentres")
    if len(system.stereocentre_atom) != len(other.stereocentre_atom):
        raise ValueError("independent alignment target differs in stereocentres")
    centres = {int(atom): i for i, atom in enumerate(other.stereocentre_atom)}
    for i, centre in enumerate(system.stereocentre_atom):
        j = centres.get(int(rows[centre]))
        if j is None:
            raise ValueError("independent alignment target differs in stereocentres")
        mapped = [int(rows[a]) if a >= 0 else -1 for a in system.stereocentre_neighbors[i]]
        reference = other.stereocentre_neighbors[j].tolist()
        if sorted(mapped) != sorted(reference):
            raise ValueError("independent alignment target differs in stereocentre neighbors")
        parity = permutation_parity(np.array([mapped.index(a) for a in reference]))
        value = int(system.stereocentre_parity[i])
        if (3 - value if parity else value) != other.stereocentre_parity[j]:
            raise ValueError("independent alignment target differs in stereochemistry")
    if len(system.stereobond_edge) or len(other.stereobond_edge):
        raise ValueError("independent alignment target with stereobonds is not yet supported")
    return rows


def _preserves_stereo(graph: _Graph, mapping: NDArray[np.int64]) -> bool:
    """Validate every stereo row affected by a permutation, including fixed centres."""
    changed = mapping != np.arange(len(mapping))
    image = {int(i): int(mapping[i]) for i in np.flatnonzero(changed)}
    system = graph.system

    def moved(rows: NDArray[np.int64]) -> NDArray[np.bool_]:
        valid = rows >= 0
        return valid & changed[np.maximum(rows, 0)]

    centres = system.stereocentre_atom.astype(np.int64)
    neighbours = system.stereocentre_neighbors.astype(np.int64)
    affected_centres = changed[centres] | moved(neighbours).any(axis=-1)
    for centre in centres[affected_centres]:
        image[int(centre)] = int(mapping[centre])

    first, second = system.edge_index.astype(np.int64)
    stereo_edges = system.stereobond_edge.astype(np.int64)
    references = system.stereobond_reference.astype(np.int64)
    affected_bonds = changed[first[stereo_edges]] | changed[second[stereo_edges]] | moved(references).any(axis=-1)
    for atom in first[stereo_edges[affected_bonds]]:
        image[int(atom)] = int(mapping[atom])
    return graph.stereo_kept(image, set())
