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

r"""Shared offline fixtures and fakes for automatic search tests."""

from __future__ import annotations

import io
import tarfile
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from ofold.chemistry.construction import PolymerSequence, Recipe, build_system
from ofold.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofold.io.mmcif.encode import encode_mmcif as _encode_mmcif
from ofold.search.http import HttpResponse

PROTEIN_COMPONENTS = ("ALA", "GLY", "LYS", "SER", "PRO", "CYS")
RNA_COMPONENTS = ("A", "C", "G", "U", "A", "C")
DNA_COMPONENTS = ("DA", "DC", "DG", "DT", "DA", "DC")

PROTEIN_SEQUENCE = "AGKSPC"
RNA_SEQUENCE = "ACG UAC".replace(" ", "")
DNA_SEQUENCE = "ACGTAC"

_POLYMER_TYPES = {
    "protein": ("polypeptide(L)", PROTEIN_COMPONENTS),
    "rna": ("polyribonucleotide", RNA_COMPONENTS),
    "dna": ("polydeoxyribonucleotide", DNA_COMPONENTS),
}


def build_polymer_structure(
    library: Any,
    kind: str = "protein",
    *,
    components: Sequence[str] | None = None,
    instances: Sequence[str] = ("A",),
) -> Structure:
    r"""Build a placed one-entity polymer structure of the requested kind."""
    polymer_type, defaults = _POLYMER_TYPES[kind]
    components = tuple(defaults if components is None else components)
    entities = {"P": PolymerSequence(polymer_type, components)}
    mapping = dict.fromkeys(instances, "P")
    system, _, _ = build_system(Recipe(entities, mapping), library)
    reference, _ = system.reference_coordinates()
    owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
    # Give every instance a distinct offset so coordinates remain finite and per-chain separable.
    instance_owner = np.repeat(np.arange(len(instances)), np.diff(system.instance_component_ptr))
    component_instance = instance_owner[owner]
    coordinates = (
        reference
        + 4.0 * owner[:, None] * np.array([1.0, 0.0, 0.0])
        + 10.0 * component_instance[:, None] * np.array([0.0, 1.0, 0.0])
    )
    every = np.ones(len(owner), dtype=bool)
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        np.arange(len(owner)),
        coordinates,
        scope=every,
        evidence=CoordinateEvidence.OBSERVED,
    )
    return structure


def build_complex_structure(
    library: Any,
    entities: Mapping[str, str],
    instances: Mapping[str, str],
) -> Structure:
    r"""Build a multi-entity structure from entity kind labels (``protein``, ``rna``, ``dna``)."""
    recipe_entities = {}
    for entity, kind in entities.items():
        polymer_type, components = _POLYMER_TYPES[kind]
        recipe_entities[entity] = PolymerSequence(polymer_type, components)
    system, _, _ = build_system(Recipe(recipe_entities, dict(instances)), library)
    reference, _ = system.reference_coordinates()
    owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
    coordinates = reference + 4.0 * owner[:, None] * np.array([1.0, 0.0, 0.0])
    every = np.ones(len(owner), dtype=bool)
    structure, _ = replace_coordinates(
        Structure.unobserved(system),
        np.arange(len(owner)),
        coordinates,
        scope=every,
        evidence=CoordinateEvidence.OBSERVED,
    )
    return structure


def mmcif_bytes(
    structure: Structure,
    library: Any,
    *,
    release_date: str | None = "2020-01-02",
    block: str = "test",
) -> bytes:
    r"""Encode a structure as mmCIF, optionally adding a release-date revision history."""
    data, _ = _encode_mmcif(structure, block=block, identity="assign", library=library)
    if release_date is not None:
        data += (
            "\nloop_\n_pdbx_audit_revision_history.ordinal\n"
            f"_pdbx_audit_revision_history.revision_date\n1 {release_date}\n"
        ).encode()
    return data


def tar_gz(files: Mapping[str, bytes | str]) -> bytes:
    r"""Build a gzipped tar archive with the given root-relative members."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            raw = content.encode("utf-8") if isinstance(content, str) else content
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    return buffer.getvalue()


class FakeTransport:
    r"""Scripted HTTP transport recording every call and returning queued responses."""

    def __init__(
        self, responses: Sequence[HttpResponse | Exception | Callable[..., HttpResponse]] | None = None
    ) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        method: str,
        url: str,
        *,
        data: Mapping[str, str] | None,
        headers: Mapping[str, str] | None,
        auth: tuple[str, str] | None,
        timeout: float,
    ) -> HttpResponse:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "data": None if data is None else dict(data),
                "headers": None if headers is None else dict(headers),
                "auth": auth,
                "timeout": timeout,
            }
        )
        response = self.responses.pop(0) if self.responses else None
        if response is None:
            raise AssertionError(f"unexpected request {method} {url}")
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response(method, url, data=data, headers=headers, auth=auth, timeout=timeout)
        return response


class FakeAligner:
    r"""Deterministic sequence aligner used instead of the external Kalign binary."""

    def __init__(self, rows: Callable[[Sequence[str]], Sequence[str]] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.rows = rows

    def align(self, sequences: Sequence[str]) -> list[str]:
        self.calls.append(list(sequences))
        if self.rows is not None:
            return list(self.rows(sequences))
        width = max((len(sequence) for sequence in sequences), default=0)
        return [sequence + "-" * (width - len(sequence)) for sequence in sequences]


@pytest.fixture
def make_polymer(library):
    r"""Builder for protein/RNA/DNA polymer structures."""

    def make(kind: str = "protein", *, components: Sequence[str] | None = None, instances: Sequence[str] = ("A",)):
        return build_polymer_structure(library, kind, components=components, instances=instances)

    return make


@pytest.fixture
def make_complex(library):
    r"""Builder for multi-entity polymer structures."""

    def make(entities: Mapping[str, str], instances: Mapping[str, str]):
        return build_complex_structure(library, entities, instances)

    return make


@pytest.fixture
def encode_mmcif(library):
    r"""Encode a structure to mmCIF bytes with an optional release date."""

    def encode(structure: Structure, *, release_date: str | None = "2020-01-02") -> bytes:
        return mmcif_bytes(structure, library, release_date=release_date)

    return encode
