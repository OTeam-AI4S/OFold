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

r"""
OFold token layout over a ``MolecularSystem``.

The layout states the centre, frame and representative atom names of each polymer type; these functions evaluate it
in one pass. The model input token is the canonical class (72 classes, specials included); the layout never re-derives
a token, a centre, a frame or a slot.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..data.molecular import EntityType, MolecularSystem, MonomerType
from ..data.tokenization import CLASS_MONOMER, TOKEN_INDEX, Encoding, TokenLayout, token_classes, tokenize
from ..data.validation import pointer_to_index
from ..provenance import Basis, Resolution, known, state
from .preparation import SlotMap


@dataclass(frozen=True)
class LayoutTable:
    r"""
    OFold's token layout as data: centre, frame and representative atom names by polymer type, and the
    representative atom by canonical token class.
    """

    centre_atom: Mapping[MonomerType, str]
    frame_atoms: Mapping[MonomerType, tuple[str, str, str]]
    representative: Mapping[int, str]
    representative_default: Mapping[MonomerType, str]


_NUCLEIC_FRAME = ("C1'", "C3'", "C4'")

OFOLD_LAYOUT = LayoutTable(
    centre_atom={MonomerType.PROTEIN: "CA", MonomerType.DNA: "C1'", MonomerType.RNA: "C1'"},
    frame_atoms={
        MonomerType.PROTEIN: ("N", "CA", "C"),
        MonomerType.DNA: _NUCLEIC_FRAME,
        MonomerType.RNA: _NUCLEIC_FRAME,
    },
    representative={
        TOKEN_INDEX[token]: name
        for token, name in (
            ("G", "CA"),
            *((f"{kind}_{base}", "C4") for kind in ("RNA", "DNA") for base in "AG"),
            *((f"RNA_{base}", "C2") for base in "CU"),
            *((f"DNA_{base}", "C2") for base in "CT"),
        )
    },
    representative_default={MonomerType.PROTEIN: "CB", MonomerType.DNA: "C1'", MonomerType.RNA: "C1'"},
)


@dataclass(frozen=True)
class EncodingLoss:
    r"""The positions (components) whose canonical class does not encode their identity exactly."""

    component: NDArray[np.int64]
    canonical: NDArray[np.uint8]
    encoding: NDArray[np.uint8]


def token_layout(system: MolecularSystem, table: LayoutTable) -> TokenLayout:
    r"""
    OFold's token axis over the heavy atoms it addresses.

    A polymer component the table tokenizes per residue is one token centred on its ``centre_atom`` (per atom when
    that atom is not addressed). Every other addressed atom is its own token. Hydrogens, waters, non-polymer
    components with an unknown reference element and components with no addressed atom have no token.
    """
    s = system.arrays()
    count = len(s["component_symbol"])
    atom_component = pointer_to_index(s["component_atom_ptr"])
    classes = token_classes(system)
    monomer = CLASS_MONOMER[classes.token]
    names = system.text("atom", s["atom_symbol"])
    visible = s["atomic_number"] != 1
    entity = s["instance_entity"][pointer_to_index(s["instance_component_ptr"])]
    kind = s["entity_type"][entity]
    excluded = kind == EntityType.WATER
    unknown = s["atomic_number_state"] == state(Resolution.UNKNOWN, Basis.REFERENCE)
    affected = atom_component[unknown]
    excluded[affected] |= kind[affected] == EntityType.NONPOLYMER
    visible &= ~(known(s["entity_type_state"][entity]) & excluded)[atom_component]
    per_atom = classes.encoding != Encoding.EXACT
    wanted = np.array([table.centre_atom.get(MonomerType(kind), "") for kind in monomer.tolist()] + [""])
    hit = visible & (names == wanted[np.where(monomer[atom_component] > 0, atom_component, count)])
    centre = np.full(count, -1, dtype=np.int64)
    first = np.flatnonzero(hit)[::-1]
    centre[atom_component[first]] = first
    residue = (monomer > 0) & ~per_atom & (centre >= 0)
    return tokenize(system, residue_token=residue, centre_atom=centre, atom_mask=visible)


def slot_map(system: MolecularSystem, layout: TokenLayout) -> SlotMap:
    r"""
    The slot axis the model tensors are indexed by.

    Every token gets its atoms in canonical order; target atoms with no slot are ``unaddressed``.
    """
    owner = pointer_to_index(layout.token_atom_ptr)
    atom, token = layout.token_atoms.copy(), owner
    addressed = np.zeros(len(system.atom_symbol), dtype=bool)
    addressed[atom[atom >= 0]] = True
    return SlotMap(atom=atom, token=token, layout=layout, unaddressed=np.flatnonzero(~addressed).astype(np.int64))


def model_tokens(system: MolecularSystem, layout: TokenLayout) -> tuple[NDArray[np.int64], EncodingLoss]:
    r"""The model input token of every token (its canonical class) and the positions with encoding loss."""
    classes = token_classes(system)
    components = np.unique(layout.token_component)
    lossy = components[classes.encoding[components] != Encoding.EXACT]
    return layout.token_class.astype(np.int64), EncodingLoss(lossy, classes.token[lossy], classes.encoding[lossy])


def token_representatives(system: MolecularSystem, layout: TokenLayout, table: LayoutTable) -> NDArray[np.int64]:
    r"""Per token, its representative (distogram) atom by the table's class and monomer rules, else its centre."""
    monomer = CLASS_MONOMER[layout.token_class]
    wanted = [
        table.representative.get(int(k), table.representative_default.get(MonomerType(m), ""))
        for k, m in zip(layout.token_class.tolist(), monomer.tolist())
    ]
    return _named(system, layout, np.array(wanted + [""])[: len(wanted)])


def token_frames(system: MolecularSystem, layout: TokenLayout, table: LayoutTable) -> NDArray[np.int64]:
    r"""Per token, its three frame atoms by the table's monomer rule (``[tokens, 3]``), each else its centre."""
    monomer = CLASS_MONOMER[layout.token_class].tolist()
    triples = [table.frame_atoms.get(MonomerType(m), ("", "", "")) for m in monomer]
    columns = [_named(system, layout, np.array([t[k] for t in triples] + [""])[: len(triples)]) for k in range(3)]
    return np.stack(columns, axis=1) if columns[0].size else np.zeros((0, 3), dtype=np.int64)


#: Fixed 24-slot CCD heavy-atom order for standard L-amino acids, RNA nucleotides, and DNA nucleotides.
#: Confidence-head per-atom readouts (``plddt_weight``, ``resolved_weight``) index this table; absent terminal
#: or missing atoms leave empty slots (notably ``OP3`` at slot 0 of non-5'-terminal RNA and DNA residues).
DENSE_ATOM_SLOTS: dict[str, dict[str, int]] = {
    name: {atom_name: slot for slot, atom_name in enumerate(atoms)}
    for name, atoms in {
        "ALA": ("N", "CA", "C", "O", "CB", "OXT"),
        "ARG": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", "OXT"),
        "ASN": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", "OXT"),
        "ASP": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2", "OXT"),
        "CYS": ("N", "CA", "C", "O", "CB", "SG", "OXT"),
        "GLN": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2", "OXT"),
        "GLU": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", "OXT"),
        "GLY": ("N", "CA", "C", "O", "OXT"),
        "HIS": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2", "OXT"),
        "ILE": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1", "OXT"),
        "LEU": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "OXT"),
        "LYS": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", "OXT"),
        "MET": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE", "OXT"),
        "PHE": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OXT"),
        "PRO": ("N", "CA", "C", "O", "CB", "CG", "CD", "OXT"),
        "SER": ("N", "CA", "C", "O", "CB", "OG", "OXT"),
        "THR": ("N", "CA", "C", "O", "CB", "OG1", "CG2", "OXT"),
        "TRP": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2", "OXT"),
        "TYR": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", "OXT"),
        "VAL": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "OXT"),
        "A": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "O2'",
            "C1'",
            "N9",
            "C8",
            "N7",
            "C5",
            "C6",
            "N6",
            "N1",
            "C2",
            "N3",
            "C4",
        ),
        "C": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "O2'",
            "C1'",
            "N1",
            "C2",
            "O2",
            "N3",
            "C4",
            "N4",
            "C5",
            "C6",
        ),
        "G": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "O2'",
            "C1'",
            "N9",
            "C8",
            "N7",
            "C5",
            "C6",
            "O6",
            "N1",
            "C2",
            "N2",
            "N3",
            "C4",
        ),
        "U": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "O2'",
            "C1'",
            "N1",
            "C2",
            "O2",
            "N3",
            "C4",
            "O4",
            "C5",
            "C6",
        ),
        "DA": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "C1'",
            "N9",
            "C8",
            "N7",
            "C5",
            "C6",
            "N6",
            "N1",
            "C2",
            "N3",
            "C4",
        ),
        "DC": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "C1'",
            "N1",
            "C2",
            "O2",
            "N3",
            "C4",
            "N4",
            "C5",
            "C6",
        ),
        "DG": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "C1'",
            "N9",
            "C8",
            "N7",
            "C5",
            "C6",
            "O6",
            "N1",
            "C2",
            "N2",
            "N3",
            "C4",
        ),
        "DT": (
            "OP3",
            "P",
            "OP1",
            "OP2",
            "O5'",
            "C5'",
            "C4'",
            "O4'",
            "C3'",
            "O3'",
            "C2'",
            "C1'",
            "N1",
            "C2",
            "O2",
            "N3",
            "C4",
            "O4",
            "C5",
            "C7",
            "C6",
        ),
    }.items()
}

_DENSE_ATOM_SLOTS_WITH_UNKNOWN: dict[str, dict[str, int]] = {
    **DENSE_ATOM_SLOTS,
    **{
        name: {atom_name: slot for slot, atom_name in enumerate(atoms)}
        for name, atoms in {
            "UNK": ("N", "CA", "C", "O", "CB", "CG", "OXT"),
            "N": ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"),
            "DN": ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"),
        }.items()
    },
}


def atom_token_index(
    system: MolecularSystem,
    slots: SlotMap,
    table: LayoutTable,
    *,
    component_mask: NDArray[np.bool_] | None = None,
    include_unknown: bool = True,
) -> NDArray[np.int64]:
    r"""
    Per-slot dense atom index within its token.

    Standard polymer residue tokens map each heavy atom to its fixed 24-slot CCD heavy-atom index so absent
    terminal or missing atoms (notably ``OP3`` at slot 0 of non-5'-terminal RNA and DNA nucleotides) stay
    aligned with the released confidence-head weight tables. Single-atom tokens occupy slot 0.
    """
    layout = slots.layout
    num_atoms = len(slots.atom)
    offsets = (np.arange(num_atoms, dtype=np.int64) - layout.token_atom_ptr[slots.token]).astype(np.int64)
    if num_atoms == 0:
        return offsets
    s = system.arrays()
    atom_names = system.text("atom", s["atom_symbol"])
    component_names = system.text("component", s["component_symbol"]).tolist()
    classes = token_classes(system)
    monomer = CLASS_MONOMER[classes.token]
    component_counts = np.bincount(layout.token_component, minlength=len(component_names))
    standard_component = (monomer > 0) & (classes.encoding == Encoding.EXACT) & (component_counts == 1)
    if component_mask is not None:
        standard_component &= np.asarray(component_mask, dtype=bool)
    slot_tables = _DENSE_ATOM_SLOTS_WITH_UNKNOWN if include_unknown else DENSE_ATOM_SLOTS
    token_tables: list[dict[str, int] | None] = [None] * len(layout.token_component)
    for token_idx, comp in enumerate(layout.token_component.tolist()):
        if not standard_component[comp]:
            continue
        wanted_centre = table.centre_atom.get(MonomerType(int(monomer[comp])), "")
        if wanted_centre and str(atom_names[layout.token_centre_atom[token_idx]]) != wanted_centre:
            continue
        token_tables[token_idx] = slot_tables.get(component_names[comp])
    for pos in range(num_atoms):
        atom_table = token_tables[int(slots.token[pos])]
        if atom_table is None:
            continue
        atom_idx = int(slots.atom[pos])
        if atom_idx < 0:
            continue
        mapped = atom_table.get(str(atom_names[atom_idx]))
        if mapped is not None:
            offsets[pos] = mapped
    return offsets


def _named(system: MolecularSystem, layout: TokenLayout, wanted: NDArray[np.str_]) -> NDArray[np.int64]:
    r"""Per token, its atom named ``wanted[token]``, else its centre atom."""
    owner = pointer_to_index(layout.token_atom_ptr)
    names = system.text("atom", system.atom_symbol)[layout.token_atoms]
    hit = names == wanted[owner]
    found = layout.token_centre_atom.copy()
    first = np.flatnonzero(hit)[::-1]
    found[owner[first]] = layout.token_atoms[first]
    return found
