# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""Bundled example recipes build from the local CCD subset and match their manifest records."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from ofold.chemistry.definitions import load_library
from ofold.data.molecular import AtomSite, BondOrigin, ComponentRef, MonomerType
from ofold.model.interactions import load_interaction_constraints, resolve_interaction_constraints
from ofold.model.processor import OFoldProcessor
from ofold.msa import load_msa_collection
from ofold.pipelines.constraints import load_constraints, resolve_constraint_atoms
from ofold.pipelines.input import resolve_structure_input
from ofold.runners.dataset import resolve_records
from ofold.templates import load_templates

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TARGET_BUNDLES = (
    ("macrocycle_molecule_glue", "1fap"),
    ("macrocycle_PROTAC", "8ymb"),
    ("SOMAmer", "4ni7"),
    ("protein_dna_drug", "3qx3"),
    ("bicyclic_peptide", "4os5"),
    ("stapled_peptide", "6y4q"),
    ("covalent_inhibitors", "6oim"),
    ("head_to_side_cyclic_peptide", "5o45"),
)
RECIPE_FILES = (
    "protein.json",
    "rna.json",
    "dna.json",
    "small_molecule.json",
    "complex.json",
    "modified_protein.json",
)
AMINO_ACIDS = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}
DNA = {"A": "DA", "C": "DC", "G": "DG", "T": "DT"}


def load_recipe(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def build(name: str, library):
    return resolve_structure_input(load_recipe(name), library=library)


def instance_names(structure) -> list[str]:
    system = structure.system
    return system.text("instance", system.instance_symbol).tolist()


def component_names(structure) -> list[str]:
    system = structure.system
    return system.text("component", system.component_symbol).tolist()


@pytest.mark.parametrize("name", RECIPE_FILES)
def test_recipe_json_and_manifest_resolution(name: str) -> None:
    recipe = load_recipe(name)
    assert set(recipe) <= {"entities", "bonds"}
    assert isinstance(recipe["entities"], list) and recipe["entities"]

    records = resolve_records(EXAMPLES / name)

    assert len(records) == 1
    assert records[0].name == (EXAMPLES / name).stem
    assert records[0].recipe == recipe


@pytest.mark.parametrize("name", RECIPE_FILES)
def test_recipe_builds_from_local_ccd_subset(name: str, library) -> None:
    structure, definitions = build(name, library)

    names = component_names(structure)
    assert names
    assert set(names) <= set(definitions.by_id)


def test_recipe_manifest_load_input_uses_local_ccd(monkeypatch, ccd_artifact) -> None:
    monkeypatch.setenv("OFOLD_CCD_ARTIFACT", str(ccd_artifact))

    for name in RECIPE_FILES:
        case = resolve_records(EXAMPLES / name)[0].load_input(include_msa=False)
        assert case.error is None
        assert case.structure is not None


def test_protein_example(library) -> None:
    recipe = load_recipe("protein.json")
    structure, definitions = build("protein.json", library)
    system = structure.system

    assert instance_names(structure) == ["A", "B"]
    expected = [AMINO_ACIDS[letter] for entity in recipe["entities"] for letter in entity["protein"]]
    assert component_names(structure) == expected
    assert system.component_monomer_type.tolist() == [MonomerType.PROTEIN] * len(expected)
    assert set(expected) <= set(definitions.by_id)


def test_rna_example(library) -> None:
    recipe = load_recipe("rna.json")
    structure, definitions = build("rna.json", library)
    system = structure.system

    assert instance_names(structure) == ["R"]
    expected = list(recipe["entities"][0]["rna"])
    assert component_names(structure) == expected
    assert set(expected) <= {"A", "C", "G", "U"}
    assert system.component_monomer_type.tolist() == [MonomerType.RNA] * len(expected)
    assert set(expected) <= set(definitions.by_id)


def test_dna_example(library) -> None:
    recipe = load_recipe("dna.json")
    structure, definitions = build("dna.json", library)
    system = structure.system

    top, bottom = (entity["dna"] for entity in recipe["entities"])
    complement = str.maketrans("ACGT", "TGCA")
    assert bottom == top.translate(complement)[::-1]
    assert instance_names(structure) == ["A", "B"]
    expected = [DNA[base] for strand in (top, bottom) for base in strand]
    assert component_names(structure) == expected
    assert system.component_monomer_type.tolist() == [MonomerType.DNA] * len(expected)
    assert set(expected) <= set(definitions.by_id)


def test_small_molecule_example(library) -> None:
    structure, definitions = build("small_molecule.json", library)
    system = structure.system

    assert instance_names(structure) == ["CAF", "IBU", "ZN"]
    names = component_names(structure)
    caffeine, ibuprofen, zinc = names
    assert caffeine.startswith("S") and ibuprofen.startswith("S") and caffeine != ibuprofen
    assert zinc == "ZN"
    assert {caffeine, ibuprofen, zinc} <= set(definitions.by_id)
    assert len(definitions.by_id[ibuprofen].stereo_centre) == 1
    assert system.component_monomer_type.tolist() == [MonomerType.NONE] * len(names)


def test_complex_example(library) -> None:
    structure, definitions = build("complex.json", library)
    system = structure.system

    assert instance_names(structure) == ["A", "B", "R", "D", "L", "Z"]
    names = component_names(structure)
    assert names[:10] == ["CYS", "ALA", "GLY", "PRO", "LYS"] * 2
    assert names[10:30] == list("GGGCAAGGUUCGCCUUGCCC")
    assert names[30:42] == [DNA[base] for base in "GATCCTAGCTAG"]
    assert names[-2].startswith("S")
    assert names[-1] == "ZN"
    assert set(names) <= set(definitions.by_id)

    edges = system.bond_origin == BondOrigin.RECIPE
    assert system.bond_order[edges].tolist() == [1]
    assert set(system.edge_index[:, edges].ravel()) == set(
        system.atom_index([AtomSite("A", 0, "SG"), AtomSite("B", 0, "SG")])
    )
    assert system.atom_index([AtomSite("A", 0, "HG"), AtomSite("B", 0, "HG")]).tolist() == [-1, -1]


def test_modified_protein_example(library) -> None:
    structure, definitions = build("modified_protein.json", library)
    system = structure.system

    assert instance_names(structure) == ["A", "B"]
    assert component_names(structure) == ["ALA", "GLY", "MSE", "LYS", "SER", "ALA", "MSE", "GLY"]
    assert "MSE" in definitions.by_id
    assert system.component_monomer_type[2] == MonomerType.PROTEIN
    assert system.component_monomer_type[6] == MonomerType.PROTEIN


def test_constraints_example(library) -> None:
    constraints = load_constraints(EXAMPLES / "constraints.json")
    structure, _ = build("protein.json", library)

    assert len(constraints) == 2
    assert constraints[0].first == AtomSite("A", 0, "N")
    assert constraints[0].second == AtomSite("B", 0, "N")
    assert constraints[1].first == AtomSite("A", 1, "CA")
    assert constraints[1].second == AtomSite("B", 1, "CA")
    rows = resolve_constraint_atoms(constraints, structure.system)
    assert rows.shape == (2, len(constraints))
    assert np.all(rows >= 0)


def test_interaction_constraints_example(library) -> None:
    ic = load_interaction_constraints(EXAMPLES / "interaction_constraints.json")
    structure, _ = build("protein.json", library)

    assert len(ic.sites) == 6
    assert len(ic.contacts) == 1
    resolved = resolve_interaction_constraints(ic, structure.system)
    assert len(resolved.sites) == 6
    assert len(resolved.contacts) == 1
    assert resolved.pair.shape == (26 + 28, 26 + 28, 3)
    assert float(resolved.pair[..., 0].sum()) > 0.0
    assert float(resolved.pair[..., 1].sum()) > 0.0
    assert float(resolved.pair[..., 2].sum()) == 2.0


def test_abag_fused_interaction_constraints_example(polymers) -> None:
    doc = load_recipe("abag.json")
    assert set(doc) == {"name", "entities", "interaction_constraints"}

    records = resolve_records(EXAMPLES / "abag.json")
    assert len(records) == 1
    record = records[0]
    assert record.name == "abag_9q1l"
    assert record.recipe == {"entities": doc["entities"]}
    assert record.interaction_constraints == doc["interaction_constraints"]

    chains = tuple(
        (entity["id"], entity["id"], tuple(AMINO_ACIDS[letter] for letter in entity["protein"]))
        for entity in doc["entities"]
    )
    system = polymers(*chains)
    ic = load_interaction_constraints(record.interaction_constraints)

    assert system.text("instance", system.instance_symbol).tolist() == ["H", "L", "A"]
    assert [len(entity["protein"]) for entity in doc["entities"]] == [230, 214, 47]
    assert len(ic.sites) == 35
    assert len(ic.contacts) == 4
    assert [(c.first.instance, c.first.component, c.second.instance, c.second.component) for c in ic.contacts] == [
        ("H", 55, "A", 17),
        ("H", 59, "A", 20),
        ("H", 105, "A", 22),
        ("L", 29, "A", 23),
    ]
    resolved = resolve_interaction_constraints(ic, system)
    assert len(resolved.sites) == 35
    assert len(resolved.contacts) == 4
    assert resolved.pair.shape == (230 + 214 + 47, 230 + 214 + 47, 3)
    assert float(resolved.pair[..., 0].sum()) == 4095.0
    assert float(resolved.pair[..., 1].sum()) == 4095.0
    assert float(resolved.pair[..., 2].sum()) == 8.0


@pytest.mark.parametrize(("modality_dir", "pdb_id"), TARGET_BUNDLES)
def test_target_manifests_resolve(modality_dir: str, pdb_id: str) -> None:
    assert not (EXAMPLES / "targets").exists()
    target_dir = EXAMPLES / modality_dir
    record_path = target_dir / f"{pdb_id}.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["name"] == pdb_id
    assert set(record) <= {"name", "entities", "bonds", "token_bonds", "msa", "templates"}
    assert record["msa"] == "msa.safetensors"
    assert record["templates"] == "templates.safetensors"
    if pdb_id == "5o45":
        assert "bonds" not in record
        assert record["token_bonds"] == [{"first": ["B", 0], "second": ["B", 12, "CE"]}]

    records = resolve_records(record_path)
    assert len(records) == 1
    assert records[0].name == pdb_id
    expected_recipe = {key: record[key] for key in ("entities", "bonds", "token_bonds") if key in record}
    assert records[0].recipe == expected_recipe
    assert records[0].msa == str(target_dir / "msa.safetensors")
    assert records[0].templates == str(target_dir / "templates.safetensors")

    raw_files = [p for p in target_dir.iterdir() if p.suffix in {".a3m", ".cif", ".mmcif"}]
    assert raw_files == []


@pytest.mark.parametrize(("modality_dir", "pdb_id"), TARGET_BUNDLES)
def test_target_artifacts_load(modality_dir: str, pdb_id: str) -> None:
    target_dir = EXAMPLES / modality_dir
    record = json.loads((target_dir / f"{pdb_id}.json").read_text(encoding="utf-8"))
    valid_entity_ids = {str(i) for i in range(1, len(record["entities"]) + 1)}
    collection = load_msa_collection(target_dir / "msa.safetensors")
    assert len(collection.msas) >= 1
    assert 1 <= collection.row_pairing.shape[0] <= 16384
    assert {msa.entity_id for msa in collection.msas} <= valid_entity_ids
    templates = load_templates(target_dir / "templates.safetensors")
    assert len(templates) >= 1
    assert all(
        len(t.alignments) >= 1
        and all(len(a.residue_pairs) >= 1 and a.target_entity_id in valid_entity_ids for a in t.alignments)
        for t in templates
    )


@pytest.mark.parametrize(("modality_dir", "pdb_id"), TARGET_BUNDLES)
def test_target_recipes_prepare_with_full_ccd(modality_dir: str, pdb_id: str) -> None:
    artifact = os.environ.get("OFOLD_CCD_ARTIFACT")
    if not artifact or not Path(artifact).is_file():
        pytest.skip("requires full OFOLD_CCD_ARTIFACT")
    lib = load_library(artifact)
    target_dir = EXAMPLES / modality_dir
    record = json.loads((target_dir / f"{pdb_id}.json").read_text(encoding="utf-8"))
    recipe = {key: record[key] for key in ("entities", "bonds", "token_bonds") if key in record}
    needed = {
        cid
        for ent in recipe["entities"]
        for key in ("protein", "rna", "dna")
        if key in ent and isinstance(ent[key], list)
        for cid in ent[key]
    }
    needed.update(ent["ccd"] for ent in recipe["entities"] if "ccd" in ent)
    missing = sorted(cid for cid in needed if lib.definition(cid) is None)
    if missing:
        pytest.skip(f"{pdb_id} requires full CCD definitions not in local subset: {missing}")

    structure, _ = resolve_structure_input(recipe, library=lib)
    assert bool(structure.system.component_topology_complete.all())
    msa = load_msa_collection(target_dir / "msa.safetensors")
    templates = load_templates(target_dir / "templates.safetensors")
    prepared = OFoldProcessor().prepare_input(structure, msa=msa, templates=templates)
    tb = prepared.features.token_bonds[0]
    assert tb.shape[0] == tb.shape[1]
    if pdb_id == "5o45":
        system = prepared.context.structure.system
        layout = prepared.context.slots.layout
        c0 = int(system.component_index([ComponentRef("B", 0)])[0])
        t0 = int(np.flatnonzero((layout.token_component == c0) & layout.token_is_residue)[0])
        a_ce = int(system.atom_index([AtomSite("B", 12, "CE")])[0])
        t_ce = int(layout.atom_token[a_ce])
        c_a23 = int(system.component_index([ComponentRef("A", 23)])[0])
        c_a97 = int(system.component_index([ComponentRef("A", 97)])[0])
        t_a23 = int(np.flatnonzero((layout.token_component == c_a23) & layout.token_is_residue)[0])
        t_a97 = int(np.flatnonzero((layout.token_component == c_a97) & layout.token_is_residue)[0])
        assert tb[t0, t_ce].item() == 1.0 and tb[t_ce, t0].item() == 1.0
        assert tb[t_a23, t_a97].item() == 0.0 and tb[t_a97, t_a23].item() == 0.0
        inter_comp_pairs = sorted(
            {
                (min(u, v), max(u, v))
                for u, v in tb.nonzero(as_tuple=False).tolist()
                if int(layout.token_component[u]) != int(layout.token_component[v])
            }
        )
        assert inter_comp_pairs == [(min(t0, t_ce), max(t0, t_ce))]
    if pdb_id == "4ni7":
        system = prepared.context.structure.system
        layout = prepared.context.slots.layout
        for bond in recipe.get("bonds", []):
            if bond["first"][0] == "B" and bond["second"][0] == "B":
                a1 = int(system.atom_index([AtomSite(*bond["first"])])[0])
                a2 = int(system.atom_index([AtomSite(*bond["second"])])[0])
                t1, t2 = int(layout.atom_token[a1]), int(layout.atom_token[a2])
                assert tb[t1, t2].item() == 0.0 and tb[t2, t1].item() == 0.0
        c_74 = int(system.component_index([ComponentRef("A", 74)])[0])
        c_84 = int(system.component_index([ComponentRef("A", 84)])[0])
        t_74 = int(np.flatnonzero((layout.token_component == c_74) & layout.token_is_residue)[0])
        t_84 = int(np.flatnonzero((layout.token_component == c_84) & layout.token_is_residue)[0])
        assert tb[t_74, t_84].item() == 1.0 and tb[t_84, t_74].item() == 1.0
