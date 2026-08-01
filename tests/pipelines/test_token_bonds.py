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

r"""Behaviour of ofold.pipelines.token_bonds: parsing, resolution, and structure patching."""

from __future__ import annotations

import numpy as np
import pytest

from ofold.chemistry.construction import Molecule, PolymerSequence, Recipe, RecipeBond, build_system
from ofold.chemistry.definitions import ChemicalComponent, define_component
from ofold.chemistry.smiles import read_smiles
from ofold.data.molecular import (
    AtomSite,
    BondKind,
    BondOrigin,
    ComponentRef,
    DefinitionScope,
    EntityType,
    MolecularSystem,
)
from ofold.data.structure import CoordinateEvidence, Structure
from ofold.errors import InsufficientInformationError
from ofold.pipelines.token_bonds import (
    TokenBond,
    apply_token_bonds,
    parse_token_bonds,
    resolve_token_bonds,
    token_bond_atom_pairs,
)
from ofold.provenance import Basis, Resolution, state
from tests.chemistry.builders import make_items


def _ccs_component() -> ChemicalComponent:
    r"""Synthetic ``CCS`` L-peptide residue with a carboxymethyl sidechain (``CE=OZ1``, ``CE-OZ2-HZ2``)."""
    atom_ids = (
        "N",
        "CA",
        "C",
        "O",
        "OXT",
        "CB",
        "SG",
        "CD",
        "CE",
        "OZ1",
        "OZ2",
        "H",
        "H2",
        "HA",
        "HXT",
        "HB2",
        "HB3",
        "HD2",
        "HD3",
        "HZ2",
    )
    elements = (
        "N",
        "C",
        "C",
        "O",
        "O",
        "C",
        "S",
        "C",
        "C",
        "O",
        "O",
        "H",
        "H",
        "H",
        "H",
        "H",
        "H",
        "H",
        "H",
        "H",
    )
    leaving = tuple("Y" if name in {"H2", "OXT", "HXT"} else "N" for name in atom_ids)
    coords = tuple((float(i) * 0.8, float((i % 3) - 1) * 0.7, float((i % 5) - 2) * 0.4) for i in range(len(atom_ids)))
    bonds = (
        ("N", "CA", "SING"),
        ("CA", "C", "SING"),
        ("C", "O", "DOUB"),
        ("C", "OXT", "SING"),
        ("CA", "CB", "SING"),
        ("CB", "SG", "SING"),
        ("SG", "CD", "SING"),
        ("CD", "CE", "SING"),
        ("CE", "OZ1", "DOUB"),
        ("CE", "OZ2", "SING"),
        ("N", "H", "SING"),
        ("N", "H2", "SING"),
        ("CA", "HA", "SING"),
        ("OXT", "HXT", "SING"),
        ("CB", "HB2", "SING"),
        ("CB", "HB3", "SING"),
        ("CD", "HD2", "SING"),
        ("CD", "HD3", "SING"),
        ("OZ2", "HZ2", "SING"),
    )
    return define_component(
        make_items(
            {"id": "CCS", "type": "L-PEPTIDE LINKING"},
            atoms={
                "atom_id": atom_ids,
                "type_symbol": elements,
                "charge": (0,) * len(atom_ids),
                "pdbx_aromatic_flag": ("N",) * len(atom_ids),
                "pdbx_leaving_atom_flag": leaving,
                "pdbx_stereo_config": ("N",) * len(atom_ids),
                "pdbx_model_Cartn_x_ideal": tuple(c[0] for c in coords),
                "pdbx_model_Cartn_y_ideal": tuple(c[1] for c in coords),
                "pdbx_model_Cartn_z_ideal": tuple(c[2] for c in coords),
            },
            bonds={
                "atom_id_1": tuple(b[0] for b in bonds),
                "atom_id_2": tuple(b[1] for b in bonds),
                "value_order": tuple(b[2] for b in bonds),
                "pdbx_aromatic_flag": ("N",) * len(bonds),
                "pdbx_stereo_config": ("N",) * len(bonds),
            },
        ),
        scope=DefinitionScope.ARCHIVE,
    )


def _atom_names(system: MolecularSystem, component: int) -> set[str]:
    start, stop = system.component_atom_ptr[component : component + 2]
    return set(system.text("atom", system.atom_symbol[start:stop]).tolist())


def _add_connection_edge(system: MolecularSystem, u: int, v: int, *, order: int = 1) -> tuple[Structure, int]:
    arrays = system.build()
    cols = arrays.columns
    assert len(cols["stereobond_edge"]) == 0
    a, b = (u, v) if u <= v else (v, u)
    old_e = cols["edge_index"].shape[1]
    edge_index = np.concatenate([cols["edge_index"], np.array([[a], [b]], dtype=np.int32)], axis=1)
    cols["bond_order"] = np.append(cols["bond_order"], np.uint8(order))
    cols["bond_order_state"] = np.append(cols["bond_order_state"], np.uint8(state(Resolution.KNOWN, Basis.DECLARED)))
    cols["bond_aromatic"] = np.append(cols["bond_aromatic"], np.bool_(False))
    cols["bond_aromatic_state"] = np.append(
        cols["bond_aromatic_state"], np.uint8(state(Resolution.UNKNOWN, Basis.NONE))
    )
    cols["bond_kind"] = np.append(cols["bond_kind"], np.uint8(BondKind.COVALENT))
    cols["bond_kind_state"] = np.append(cols["bond_kind_state"], np.uint8(state(Resolution.KNOWN, Basis.DEFINED)))
    cols["bond_direction"] = np.append(cols["bond_direction"], np.int8(0))
    cols["bond_direction_state"] = np.append(
        cols["bond_direction_state"], np.uint8(state(Resolution.UNKNOWN, Basis.NONE))
    )
    cols["bond_origin"] = np.append(cols["bond_origin"], np.uint8(BondOrigin.CONNECTION))
    cols["bond_connection_type"] = np.append(cols["bond_connection_type"], np.int32(-1))
    old_ptr = cols["bond_declared_leaving_ptr"]
    counts = np.append(np.diff(old_ptr), 0)
    perm = np.lexsort((edge_index[1], edge_index[0]))
    cols["edge_index"] = edge_index[:, perm]
    for col in (
        "bond_order",
        "bond_order_state",
        "bond_aromatic",
        "bond_aromatic_state",
        "bond_kind",
        "bond_kind_state",
        "bond_direction",
        "bond_direction_state",
        "bond_origin",
        "bond_connection_type",
    ):
        cols[col] = cols[col][perm]
    old_leaving = cols["bond_declared_leaving"]
    old_sides = cols["bond_declared_leaving_side"]
    cols["bond_declared_leaving_ptr"] = np.concatenate(([0], np.cumsum(counts[perm]))).astype(np.int64)
    cols["bond_declared_leaving"] = np.concatenate(
        [
            old_leaving[int(old_ptr[r]) : int(old_ptr[r + 1])] if r < old_e else np.zeros(0, dtype=np.int32)
            for r in perm.tolist()
        ]
    ).astype(np.int32)
    cols["bond_declared_leaving_side"] = np.concatenate(
        [
            old_sides[int(old_ptr[r]) : int(old_ptr[r + 1])] if r < old_e else np.zeros(0, dtype=np.uint8)
            for r in perm.tolist()
        ]
    ).astype(np.uint8)
    inserted = int(np.flatnonzero(perm == old_e)[0])
    return Structure.unobserved(MolecularSystem.from_arrays(arrays)), inserted


class TestParseTokenBonds:
    def test_valid_formats_and_defaults(self):
        existing = TokenBond(ComponentRef("A", 0), AtomSite("A", 2, "C"), order=2, leaving=(("H2",), ("OXT",)))
        entries = [
            existing,
            {"first": ["A", 0], "second": ["A", 3]},
            {"first": ("A", 0), "second": ("A", 1, "CE"), "order": None, "leaving": None},
            {
                "first": {"instance": "A", "component": 0},
                "second": {"instance": "A", "component": 1, "atom": "C"},
                "order": 3,
                "leaving": [["H2"], ["OXT", "HXT"]],
            },
            {
                "first": ComponentRef("A", 0),
                "second": AtomSite("A", 1, "SG"),
                "order": 4,
            },
        ]
        parsed = parse_token_bonds(entries)
        assert parsed[0] == existing
        assert parsed[1] == TokenBond(ComponentRef("A", 0), ComponentRef("A", 3), order=1, leaving=((), ()))
        assert parsed[2] == TokenBond(ComponentRef("A", 0), AtomSite("A", 1, "CE"), order=1, leaving=((), ()))
        assert parsed[3] == TokenBond(
            ComponentRef("A", 0),
            AtomSite("A", 1, "C"),
            order=3,
            leaving=(("H2",), ("OXT", "HXT")),
        )
        assert parsed[4].order == 4

    @pytest.mark.parametrize("order", [1, 2, 3, 4])
    def test_valid_orders(self, order):
        assert parse_token_bonds([{"first": ["A", 0], "second": ["A", 1], "order": order}])[0].order == order

    @pytest.mark.parametrize(
        "entries",
        [
            pytest.param("not-a-sequence", id="str"),
            pytest.param(b"bytes", id="bytes"),
            pytest.param({"first": ["A", 0], "second": ["A", 1]}, id="bare-mapping"),
            pytest.param([{"first": ["A", True], "second": ["A", 1]}], id="bool-component"),
            pytest.param([{"first": ["A", -1], "second": ["A", 1]}], id="negative-component"),
            pytest.param([{"first": ["", 0], "second": ["A", 1]}], id="empty-instance"),
            pytest.param([{"first": ["A B", 0], "second": ["A", 1]}], id="whitespace-instance"),
            pytest.param([{"first": ["A", 0, ""], "second": ["A", 1]}], id="empty-atom"),
            pytest.param([{"first": ["A", 0, "  "], "second": ["A", 1]}], id="blank-atom"),
            pytest.param([{"first": ["A", 0], "second": ["A", 1], "order": True}], id="bool-order"),
            pytest.param([{"first": ["A", 0], "second": ["A", 1], "order": 0}], id="order-zero"),
            pytest.param([{"first": ["A", 0], "second": ["A", 1], "order": 5}], id="order-five"),
            pytest.param([{"first": ["A", 0], "second": ["A", 1], "leaving": [["H2"]]}], id="leaving-one-side"),
            pytest.param([{"first": ["A", 0], "second": ["A", 1], "leaving": ["H2", "OXT"]}], id="leaving-str-side"),
            pytest.param([{"first": ["A", 0], "second": ["A", 1], "leaving": [[""], []]}], id="leaving-empty-atom"),
            pytest.param([{"first": ["A", 0], "second": ["A", 1], "extra": 1}], id="extra-bond-key"),
            pytest.param([{"first": {"instance": "A", "component": 0, "extra": 1}, "second": ["A", 1]}], id="extra-ep"),
            pytest.param([{"first": ["A", 0]}], id="missing-second"),
            pytest.param([{"first": ["A"], "second": ["A", 1]}], id="short-endpoint"),
            pytest.param([{"first": ["A", 0, "N", "X"], "second": ["A", 1]}], id="long-endpoint"),
        ],
    )
    def test_invalid_entries(self, invalid, entries):
        invalid(parse_token_bonds, entries)


class TestResolveTokenBonds:
    def _defs(self, archive, *ids: str, extra: dict[str, ChemicalComponent] | None = None):
        defs = {cid: archive(cid) for cid in ids}
        if extra:
            defs.update(extra)
        return defs

    @pytest.mark.parametrize("length", [2, 4], ids=["L2", "L4"])
    def test_mode1_standard_backbone(self, archive, length):
        comps = ("ALA", "GLY", "SER", "LYS")[:length]
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", comps)}, {"A": "P"})
        resolved = resolve_token_bonds(
            [{"first": ["A", 0], "second": ["A", length - 1]}],
            recipe,
            self._defs(archive, *comps),
        )
        assert len(resolved) == 1
        bond = resolved[0]
        assert bond.first == AtomSite("A", 0, "N")
        assert bond.second == AtomSite("A", length - 1, "C")
        assert bond.order == 1
        assert bond.kind == BondKind.COVALENT
        assert bond.retention_basis == (True, True)

    def test_mode2_nonstandard_atoms(self, archive):
        ccs = _ccs_component()
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("MSE", "CCS"))}, {"A": "P"})
        defs = self._defs(archive, "MSE", extra={"CCS": ccs})
        resolved = resolve_token_bonds(
            [
                {"first": ["A", 0, "N"], "second": ["A", 1, "CE"]},
                {"first": ["A", 0, "N"], "second": ["A", 1, "C"], "leaving": [["H2"], ["OXT"]]},
            ],
            recipe,
            defs,
        )
        assert (resolved[0].first, resolved[0].second, resolved[0].leaving) == (
            AtomSite("A", 0, "N"),
            AtomSite("A", 1, "CE"),
            ((), ()),
        )
        assert resolved[0].retention_basis == (True, True)
        assert resolved[1].leaving == (("H2",), ("OXT",))

    @pytest.mark.parametrize(
        ("comps", "first", "second", "exp_first", "exp_second"),
        [
            pytest.param(
                ("ALA", "MSE"), ["A", 0], ["A", 1, "C"], AtomSite("A", 0, "N"), AtomSite("A", 1, "C"), id="std-nstd-bb"
            ),
            pytest.param(
                ("MSE", "ALA"), ["A", 0, "N"], ["A", 1], AtomSite("A", 0, "N"), AtomSite("A", 1, "C"), id="nstd-std-bb"
            ),
            pytest.param(
                ("ALA", "CCS"), ["A", 0], ["A", 1, "CE"], AtomSite("A", 0, "N"), AtomSite("A", 1, "CE"), id="std-ccs-ce"
            ),
            pytest.param(
                ("CCS", "ALA"), ["A", 0, "CE"], ["A", 1], AtomSite("A", 0, "CE"), AtomSite("A", 1, "C"), id="ccs-ce-std"
            ),
        ],
    )
    def test_mode3_mixed_endpoints(self, archive, comps, first, second, exp_first, exp_second):
        ccs = _ccs_component()
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", comps)}, {"A": "P"})
        defs = self._defs(archive, "ALA", "MSE", extra={"CCS": ccs})
        (bond,) = resolve_token_bonds([{"first": first, "second": second}], recipe, defs)
        assert (bond.first, bond.second, bond.retention_basis) == (exp_first, exp_second, (True, True))

    def test_standard_explicit_atom_level(self, archive):
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "CYS", "LYS", "GLY"))}, {"A": "P"})
        ccs = _ccs_component()
        recipe_ccs = Recipe({"P": PolymerSequence("polypeptide(L)", ("LYS", "CCS"))}, {"A": "P"})
        defs = self._defs(archive, "ALA", "CYS", "LYS", "GLY", extra={"CCS": ccs})
        (r1,) = resolve_token_bonds([{"first": ["A", 0, "N"], "second": ["A", 3, "C"]}], recipe, defs)
        assert (r1.first, r1.second) == (AtomSite("A", 0, "N"), AtomSite("A", 3, "C"))
        (r2,) = resolve_token_bonds([{"first": ["A", 0, "NZ"], "second": ["A", 1, "CE"]}], recipe_ccs, defs)
        assert (r2.first, r2.second) == (AtomSite("A", 0, "NZ"), AtomSite("A", 1, "CE"))

        disulfide_recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "CYS", "GLY", "CYS"))}, {"A": "P"})
        (r3,) = resolve_token_bonds([{"first": ["A", 1, "SG"], "second": ["A", 3, "SG"]}], disulfide_recipe, defs)
        assert (r3.first, r3.second) == (AtomSite("A", 1, "SG"), AtomSite("A", 3, "SG"))

    @pytest.mark.parametrize(
        ("entities", "instances", "bond"),
        [
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("MSE", "ALA"))},
                {"A": "P"},
                {"first": ["A", 0], "second": ["A", 1]},
                id="token-mse",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("CCS", "ALA"))},
                {"A": "P"},
                {"first": ["A", 0], "second": ["A", 1]},
                id="token-ccs",
            ),
            pytest.param(
                {"L": Molecule(("ZN",))}, {"Z": "L"}, {"first": ["Z", 0], "second": ["Z", 0, "ZN"]}, id="token-zn"
            ),
            pytest.param(
                {"L": Molecule(("SMI",))}, {"L": "L"}, {"first": ["L", 0], "second": ["L", 0, "C1"]}, id="token-smiles"
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY", "SER"))},
                {"A": "P"},
                {"first": ["A", 1], "second": ["A", 2]},
                id="internal-std-token",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA",))},
                {"A": "P"},
                {"first": ["A", 0], "second": ["A", 0, "C"]},
                id="length1-both-open",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))},
                {"A": "P"},
                {"first": ["A", 0, "HA"], "second": ["A", 1, "C"]},
                id="hydrogen-atom",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))},
                {"A": "P"},
                {"first": ["NOPE", 0], "second": ["A", 1]},
                id="unknown-instance",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))},
                {"A": "P"},
                {"first": ["A", 9], "second": ["A", 1]},
                id="component-oob",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))},
                {"A": "P"},
                {"first": ["A", 0, "NOPE"], "second": ["A", 1]},
                id="unknown-atom",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))},
                {"A": "P"},
                {"first": ["A", 0, "N"], "second": ["A", 0, "N"]},
                id="identical-atom",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))},
                {"A": "P"},
                {"first": ["A", 0, "N"], "second": ["A", 0, "C"]},
                id="same-std-token",
            ),
            pytest.param(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))},
                {"A": "P"},
                {"first": ["A", 0, "C"], "second": ["A", 1, "N"]},
                id="duplicate-linear-junction",
            ),
        ],
    )
    def test_validation_errors(self, archive, invalid, entities, instances, bond):
        ccs = _ccs_component()
        smi = read_smiles("CC", component_id="SMI").component
        defs = self._defs(archive, "ALA", "GLY", "SER", "MSE", "ZN", extra={"CCS": ccs, "SMI": smi})
        invalid(resolve_token_bonds, [bond], Recipe(entities, instances), defs)


class TestApplyTokenBonds:
    def test_unobserved_and_observed_structures(self, library, peptide):
        system, _, _ = build_system(
            Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))}, {"A": "P"}), library
        )
        unobs = Structure.unobserved(system)
        cyclized, defs = apply_token_bonds(unobs, [{"first": ["A", 0], "second": ["A", 1]}], library=library)
        assert defs is not None
        assert cyclized.system.instance_cyclic_period.tolist() == [2]
        assert not (cyclized.coordinate_mask).any()
        assert "H2" not in _atom_names(cyclized.system, 0)
        assert not {"OXT", "HXT"} & _atom_names(cyclized.system, 1)

        obs = peptide("ALA", "GLY", "SER", "LYS")
        obs_cyclized, _ = apply_token_bonds(obs, [{"first": ["A", 0], "second": ["A", 3]}], library=library)
        assert obs_cyclized.system.instance_cyclic_period.tolist() == [4]
        assert "H2" not in _atom_names(obs_cyclized.system, 0)
        assert not {"OXT", "HXT"} & _atom_names(obs_cyclized.system, 3)
        old_ca = obs.system.atom_index([AtomSite("A", 1, "CA")])[0]
        new_ca = obs_cyclized.system.atom_index([AtomSite("A", 1, "CA")])[0]
        np.testing.assert_array_equal(obs_cyclized.coordinates[new_ca], obs.coordinates[old_ca])
        assert obs_cyclized.coordinate_evidence[new_ca] == CoordinateEvidence.OBSERVED

    def test_sequential_additions_preserve_ccs_bond(self, archive, library):
        ccs = _ccs_component()
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "CYS", "CCS"))}, {"A": "P"})
        system, _, _ = build_system(recipe, library, {"CCS": ccs})
        s0 = Structure.unobserved(system)
        s1, _ = apply_token_bonds(
            s0,
            [{"first": ["A", 0], "second": ["A", 2, "CE"]}],
            library=library,
            components={"CCS": ccs},
        )
        assert "H2" not in _atom_names(s1.system, 0)
        assert not {"OZ2", "HZ2"} & _atom_names(s1.system, 2)
        s2, _ = apply_token_bonds(
            s1,
            [{"first": ["A", 1, "SG"], "second": ["A", 2, "C"]}],
            library=library,
            components={"CCS": ccs},
        )
        assert (s2.system.bond_origin == BondOrigin.RECIPE).sum() == 2
        assert "H2" not in _atom_names(s2.system, 0)
        assert not {"OZ2", "HZ2"} & _atom_names(s2.system, 2)

    def test_idempotent_fast_path_preserves_connection_without_library(self, library):
        system, _, _ = build_system(
            Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))}, {"A": "P"}), library
        )
        n_atom = int(system.atom_index([AtomSite("A", 0, "N")])[0])
        c_atom = int(system.atom_index([AtomSite("A", 1, "C")])[0])
        patched, inserted = _add_connection_edge(system, n_atom, c_atom, order=1)
        out, defs = apply_token_bonds(patched, [{"first": ["A", 0], "second": ["A", 1]}])
        assert out is patched
        assert defs is None
        pair = token_bond_atom_pairs(out.system, [{"first": ["A", 0], "second": ["A", 1]}])
        assert pair.tolist() == [[n_atom, c_atom]]
        assert out.system.bond_origin[inserted] == BondOrigin.CONNECTION

    def test_preserves_water_entity_type(self, library, peptide):
        base = peptide("ALA", "GLY", ligands=("HOH",))
        arrays = base.system.build()
        arrays.columns["entity_type"][1] = int(EntityType.WATER)
        with_water = Structure.from_arrays(MolecularSystem.from_arrays(arrays), base.build())
        cyclized, _ = apply_token_bonds(with_water, [{"first": ["A", 0], "second": ["A", 1]}], library=library)
        assert int(cyclized.system.entity_type[1]) == int(EntityType.WATER)

    def test_rejects_multi_system_and_external_connections(self, library, invalid):
        system, _, _ = build_system(
            Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))}, {"A": "P"}), library
        )
        arrays = system.build()
        batch_cols = system.build().columns
        s_cols = Structure.unobserved(system).build().columns
        n_e, n_i = len(batch_cols["entity_symbol"]), len(batch_cols["instance_symbol"])
        batch_cols["system_entity_ptr"] = np.array([0, n_e, n_e], dtype=np.int64)
        batch_cols["system_instance_ptr"] = np.array([0, n_i, n_i], dtype=np.int64)
        for name in (
            "source_sha256",
            "system_model_number",
            "system_model_number_state",
            "cell",
            "cell_state",
            "cell_quantum",
            "frame",
            "frame_state",
            "frame_quantum",
            "space_group",
            "space_group_state",
            "operation_numbering",
        ):
            s_cols[name] = np.concatenate([s_cols[name], s_cols[name]], axis=0)
        for name in ("system_method_ptr", "system_resolution_ptr", "operation_ptr"):
            s_cols[name] = np.array([0, 0, 0], dtype=np.int64)
        batched = Structure.from_arrays(
            MolecularSystem.from_arrays(type(arrays)(arrays.symbols, batch_cols)),
            type(Structure.unobserved(system).build())(Structure.unobserved(system).symbols(), s_cols),
        )
        invalid(apply_token_bonds, batched, [{"first": ["A", 0], "second": ["A", 1]}], library=library)

        ext_arrays = system.build()
        ext_symbols = dict(ext_arrays.symbols)
        ext_symbols["instance"] = (*ext_symbols["instance"], "SYM_A")
        n_atom = int(system.atom_index([AtomSite("A", 0, "N")])[0])
        unknown = state(Resolution.UNKNOWN, Basis.NONE)
        known_def = state(Resolution.KNOWN, Basis.DEFINED)
        ext_arrays.columns["external_atom"] = np.array([n_atom], dtype=np.int32)
        ext_arrays.columns["external_partner_instance"] = np.array([1], dtype=np.int32)
        ext_arrays.columns["external_partner_component"] = np.array([1], dtype=np.int32)
        ext_arrays.columns["external_partner_atom"] = np.array([int(system.atom_symbol[n_atom])], dtype=np.int32)
        ext_arrays.columns["external_transform"] = np.array([0], dtype=np.int32)
        ext_arrays.columns["external_order"] = np.array([1], dtype=np.uint8)
        ext_arrays.columns["external_order_state"] = np.array([known_def], dtype=np.uint8)
        ext_arrays.columns["external_aromatic"] = np.array([False], dtype=np.bool_)
        ext_arrays.columns["external_aromatic_state"] = np.array([unknown], dtype=np.uint8)
        ext_arrays.columns["external_kind"] = np.array([BondKind.COVALENT], dtype=np.uint8)
        ext_arrays.columns["external_kind_state"] = np.array([known_def], dtype=np.uint8)
        ext_arrays.columns["external_direction"] = np.array([0], dtype=np.int8)
        ext_arrays.columns["external_direction_state"] = np.array([unknown], dtype=np.uint8)
        ext_arrays.columns["external_origin"] = np.array([BondOrigin.CONNECTION], dtype=np.uint8)
        ext_arrays.columns["external_connection_type"] = np.array([-1], dtype=np.int32)
        ext_arrays.columns["external_declared_leaving_ptr"] = np.array([0, 0], dtype=np.int64)
        ext_struct = Structure.unobserved(
            MolecularSystem.from_arrays(type(ext_arrays)(ext_symbols, ext_arrays.columns))
        )
        invalid(apply_token_bonds, ext_struct, [{"first": ["A", 0], "second": ["A", 1]}], library=library)

    def test_missing_custom_component_raises(self, library):
        ccs = _ccs_component()
        system, _, _ = build_system(
            Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "CCS"))}, {"A": "P"}),
            library,
            {"CCS": ccs},
        )
        structure = Structure.unobserved(system)
        with pytest.raises(InsufficientInformationError) as caught:
            apply_token_bonds(structure, [{"first": ["A", 0], "second": ["A", 1, "CE"]}], library=library)
        assert caught.value.code == "component_not_in_library"

    @pytest.mark.parametrize(
        ("kind", "order", "req_order"),
        [
            pytest.param(BondKind.COVALENT, 1, 2, id="order-conflict"),
            pytest.param(BondKind.COORDINATION, 0, 1, id="non-covalent-conflict"),
        ],
    )
    def test_existing_bond_order_or_kind_conflict(self, library, invalid, kind, order, req_order):
        closure = RecipeBond(
            AtomSite("A", 0, "N"),
            AtomSite("A", 1, "C"),
            1,
            BondKind.COVALENT,
            leaving=(("H2",), ("OXT", "HXT")),
        )
        system, _, _ = build_system(
            Recipe({"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY"))}, {"A": "P"}, (closure,)),
            library,
        )
        arrays = system.build()
        edge = int(np.flatnonzero(arrays.columns["bond_origin"] == BondOrigin.RECIPE)[0])
        arrays.columns["bond_origin"][edge] = np.uint8(BondOrigin.CONNECTION)
        arrays.columns["bond_kind"][edge] = np.uint8(kind)
        arrays.columns["bond_order"][edge] = np.uint8(order)
        if kind == BondKind.COORDINATION:
            arrays.columns["bond_order_state"][edge] = np.uint8(state(Resolution.INAPPLICABLE, Basis.DEFINED))
        patched = Structure.unobserved(MolecularSystem.from_arrays(arrays))
        invalid(
            apply_token_bonds,
            patched,
            [{"first": ["A", 0], "second": ["A", 1], "order": req_order}],
            library=library,
        )


class TestTokenBondAtomPairs:
    @pytest.mark.parametrize(
        ("comps", "bond"),
        [
            pytest.param(("ALA",), {"first": ["A", 0], "second": ["A", 0, "C"]}, id="open-sides-2-length1"),
            pytest.param(("ALA", "GLY", "SER"), {"first": ["A", 1], "second": ["A", 2]}, id="open-sides-0-internal"),
        ],
    )
    def test_token_bond_atom_pairs_invalid_open_sides(self, library, invalid, comps, bond):
        system, _, _ = build_system(Recipe({"P": PolymerSequence("polypeptide(L)", comps)}, {"A": "P"}), library)
        invalid(token_bond_atom_pairs, system, [bond])
