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

r"""Compatibility readers for AF3-family external input formats.

External JSON inputs (Protenix, Mol-1, OpenDDE, AlphaFold 3 and the AlphaFold Server dialect) and Boltz YAML are
translated into the native OFold inline recipe. Evidence that cannot be represented exactly is rejected with a
field-specific error instead of being dropped.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..data.tokenization import class_sequence, token_classes
from ..errors import StructureRef
from ..msa import MSA
from ..msa.alignment import unique_rows
from ..msa.files import _read
from ..pipelines.input import entity_pools

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is a declared dependency
    yaml = None  # type: ignore[assignment]

_TOP_LEVEL_FIELDS = frozenset(
    {
        "name",
        "sequences",
        "modelSeeds",
        "assembly_id",
        "covalent_bonds",
        "bondedAtomPairs",
        "constraint",
        "constraints",
        "userCCD",
        "userCCDPath",
        "dialect",
        "version",
    }
)

_ENTITY_TYPES = {
    "protein": "protein",
    "proteinChain": "protein",
    "dna": "dna",
    "dnaSequence": "dna",
    "rna": "rna",
    "rnaSequence": "rna",
    "ligand": "ligand",
    "ion": "ligand",
    "ccd": "ligand",
}

_POLYMER_FIELDS = frozenset(
    {
        "id",
        "count",
        "sequence",
        "msa",
        "modifications",
        "glycans",
        "unpairedMsa",
        "pairedMsa",
        "unpairedMsaPath",
        "pairedMsaPath",
        "templates",
        "templatesPath",
        "description",
        "label_entity_id",
        "label_asym_id",
    }
)

_LIGAND_FIELDS = frozenset(
    {
        "id",
        "count",
        "ligand",
        "ion",
        "smiles",
        "ccd",
        "ccdCodes",
        "file",
        "description",
        "modifications",
    }
)

_MSA_PATH_SUFFIXES = (
    ".a3m",
    ".a3m.gz",
    ".a3m.xz",
    ".a3m.zst",
    ".a3m.zstd",
    ".fa",
    ".faa",
    ".fasta",
    ".fas",
    ".fna",
    ".ffn",
    ".frn",
)


@dataclass(frozen=True, slots=True)
class EntityMsaSpec:
    r"""Lazy description of one external entity's explicit MSA evidence."""

    entity_id: str
    field: str
    directory: str | None = None
    paired_path: str | None = None
    unpaired_path: str | None = None
    paired_text: str | None = None
    unpaired_text: str | None = None


@dataclass(frozen=True, slots=True)
class ConvertedCase:
    r"""One external input converted to a native OFold recipe, per-entity MSA specs and raw constraints."""

    recipe: dict[str, Any]
    entity_msa: tuple[EntityMsaSpec, ...] = ()
    constraint: Mapping[str, Any] | list[Any] | None = None


def read_yaml_records(path: Path) -> list[Any]:
    r"""Read a Boltz YAML input as a list of case mappings."""
    if yaml is None:
        raise ValueError(f"YAML input {path} requires PyYAML; install pyyaml")
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML input {path}: {error}") from error
    if document is None:
        raise ValueError(f"A YAML input must be a mapping or nonempty array of cases: {path}")
    if isinstance(document, list):
        if not document:
            raise ValueError(f"A YAML input must be a mapping or nonempty array of cases: {path}")
        return document
    if isinstance(document, Mapping):
        return [document]
    raise ValueError(f"A YAML input must be a mapping or nonempty array of cases: {path}")


def is_external_record(row: Mapping[str, Any]) -> bool:
    r"""Whether a manifest row uses an external AF3-family format rather than the native record schema."""
    if "sequences" in row:
        return True
    if set(row) & {"entities", "structure", "target", "msa", "templates"}:
        return False
    return bool(
        set(row)
        & {
            "modelSeeds",
            "bondedAtomPairs",
            "covalent_bonds",
            "constraint",
            "constraints",
            "dialect",
            "assembly_id",
        }
    )


def convert_external_case(
    row: Mapping[str, Any],
    *,
    source: Path,
    case: str,
    format_hint: str | None = None,
) -> ConvertedCase:
    r"""Convert one Protenix/Mol-1/OpenDDE/AF3/Boltz case mapping into an OFold recipe."""
    if not isinstance(row, Mapping):
        raise ValueError(f"Every external input case must be a JSON/YAML object, got {type(row).__name__}")
    sequences = row.get("sequences")
    label = format_hint or _format_label(row, sequences)
    if sequences is None:
        raise ValueError(f"{label} input case {case!r} is missing required field 'sequences'")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError(f"{label} input case {case!r} requires a nonempty 'sequences' list")

    constraint = _validate_top_level(row, label, case)
    entities: list[dict[str, Any]] = []
    specs: list[EntityMsaSpec] = []
    ids = _ChainIds(case, label)
    for index, item in enumerate(sequences):
        location = f"sequences[{index}]"
        if not isinstance(item, Mapping) or len(item) != 1:
            raise ValueError(f"{label} input case {case!r} {location} must be an object with exactly one sequence type")
        type_key, body = next(iter(item.items()))
        if not isinstance(type_key, str) or type_key not in _ENTITY_TYPES:
            raise ValueError(
                f"unsupported sequence type {type_key!r} in {label} input case {case!r} {location}; "
                f"expected one of: {', '.join(sorted(_ENTITY_TYPES))}"
            )
        if not isinstance(body, Mapping):
            raise ValueError(f"{label} input case {case!r} {location}.{type_key} must be an object")
        kind = _ENTITY_TYPES[type_key]
        field_location = f"{location}.{type_key}"
        native_modifications: list[dict[str, Any]] | None = None
        if kind == "ligand":
            internal_kind, value = _parse_ligand(body, location=field_location, label=label, case=case)
        else:
            sequence = body.get("sequence")
            if not isinstance(sequence, str) or not sequence.strip():
                raise ValueError(f"{label} input case {case!r} {field_location} requires a nonempty string 'sequence'")
            _validate_polymer_fields(body, location=field_location, label=label, case=case, source=source)
            native_modifications = _parse_modifications(
                body.get("modifications"),
                kind=kind,
                sequence_length=len(sequence.strip()),
                location=field_location,
                label=label,
                case=case,
            )
            internal_kind, value = kind, sequence
        chain_ids = ids.value(body, location=field_location, case=case, label=label)
        entity_number = str(len(entities) + 1)
        if kind != "ligand":
            spec = _parse_polymer_msa(
                body,
                entity_id=entity_number,
                source=source,
                location=field_location,
                label=label,
                case=case,
            )
            if spec is not None:
                specs.append(spec)
        entity: dict[str, Any] = {"id": chain_ids, internal_kind: value}
        if native_modifications:
            entity["modifications"] = native_modifications
        entities.append(entity)
    return ConvertedCase({"entities": entities}, tuple(specs), constraint)


def load_entity_msa(specs: Sequence[EntityMsaSpec], structure: Any) -> dict[str, MSA]:
    r"""Load explicit per-entity MSA evidence and bind each pool to every instance of its entity."""
    pools: dict[str, MSA] = {}
    for spec in specs:
        msa = _build_entity_msa(spec, structure)
        pools.update(entity_pools(msa, structure.system))
    return pools


class _ChainIds:
    r"""Generate or validate unique chain instance identifiers across all entities of one case."""

    def __init__(self, case: str, label: str) -> None:
        self.case = case
        self.label = label
        self.used: set[str] = set()
        self.counter = 0

    def generated(self) -> str:
        while True:
            self.counter += 1
            candidate = _letters(self.counter)
            if candidate not in self.used:
                self.used.add(candidate)
                return candidate

    def register(self, value: str, location: str) -> str:
        if not value or value.split() != [value]:
            raise ValueError(f"invalid chain id {value!r} at {self.label} input case {self.case!r} {location}")
        if value in self.used:
            raise ValueError(f"duplicate chain id {value!r} at {self.label} input case {self.case!r} {location}")
        self.used.add(value)
        return value

    def value(self, body: Mapping[str, Any], *, location: str, case: str, label: str) -> str | list[str]:
        count_value = body.get("count")
        count: int | None
        if count_value is None:
            count = None
        else:
            if isinstance(count_value, bool) or not isinstance(count_value, int) or count_value < 1:
                raise ValueError(
                    f"invalid 'count' {count_value!r} at {label} input case {case!r} {location}; "
                    "expected a positive integer"
                )
            count = count_value
        raw = body.get("id")
        if raw is None or raw == "" or raw == []:
            names = [self.generated() for _ in range(1 if count is None else count)]
            return names[0] if len(names) == 1 else names
        if isinstance(raw, str):
            if not raw or raw.split() != [raw]:
                raise ValueError(f"invalid chain id {raw!r} at {label} input case {case!r} {location}")
            if count is None or count == 1:
                return self.register(raw, location)
            names = [raw, *(f"{raw}_{index}" for index in range(2, count + 1))]
            for name in names:
                self.register(name, location)
            return names
        if isinstance(raw, list):
            if not all(isinstance(name, str) and name and name.split() == [name] for name in raw):
                raise ValueError(
                    f"invalid chain id list {raw!r} at {label} input case {case!r} {location}; "
                    "expected nonempty string ids"
                )
            if count is not None and len(raw) != count:
                raise ValueError(
                    f"invalid 'count' {count} at {label} input case {case!r} {location}: "
                    f"id list has {len(raw)} entries"
                )
            for name in raw:
                self.register(name, location)
            return list(raw)
        raise ValueError(
            f"invalid 'id' {raw!r} at {label} input case {case!r} {location}; expected a string or list of strings"
        )


def _format_label(row: Mapping[str, Any], sequences: Any) -> str:
    dialect = row.get("dialect")
    if dialect == "alphafold3":
        return "AlphaFold 3"
    if dialect == "alphafoldserver":
        return "AlphaFold Server"
    keys: set[str] = set()
    if isinstance(sequences, list):
        for item in sequences:
            if isinstance(item, Mapping):
                keys.update(str(key) for key in item)
    if keys & {"proteinChain", "dnaSequence", "rnaSequence", "ion"}:
        return "Protenix/Mol-1/OpenDDE"
    if keys & {"protein", "dna", "rna", "ligand", "ccd"}:
        return "AlphaFold 3"
    return "AF3-family"


def _validate_top_level(row: Mapping[str, Any], label: str, case: str) -> Mapping[str, Any] | list[Any] | None:
    unknown = sorted(set(row) - _TOP_LEVEL_FIELDS)
    if unknown:
        raise ValueError(
            f"unknown top-level field(s) {', '.join(unknown)} in {label} input case {case!r}; "
            f"supported fields are: {', '.join(sorted(_TOP_LEVEL_FIELDS))}"
        )
    if "dialect" in row and row["dialect"] not in {"alphafold3", "alphafoldserver"}:
        raise ValueError(
            f"unsupported dialect {row['dialect']!r} in external input case {case!r}; "
            "expected 'alphafold3' or 'alphafoldserver'"
        )
    if "version" in row:
        version = row["version"]
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError(f"invalid version {version!r} in {label} input case {case!r}; expected a positive integer")
    _validate_optional_list(
        row,
        "modelSeeds",
        label,
        case,
        "non-empty modelSeeds cannot be mapped to OFold seeds; provide inference seeds through the OFold CLI",
    )
    _validate_optional_list(
        row, "covalent_bonds", label, case, "covalent bonds are not converted to OFold recipe bonds"
    )
    _validate_optional_list(
        row, "bondedAtomPairs", label, case, "bonded atom pairs are not converted to OFold recipe bonds"
    )
    for key in ("userCCD", "userCCDPath"):
        value = row.get(key)
        if value:
            raise ValueError(
                f"unsupported field {key!r} in {label} input case {case!r}: " f"{_unsupported_reason(key)}"
            )
    if label == "Boltz YAML":
        value = row.get("constraints")
        if value:
            reason = "Boltz constraints are not converted to OFold constraints"
            if not isinstance(value, list):
                raise ValueError(f"field 'constraints' in {label} input case {case!r} must be a list")
            raise ValueError(f"unsupported field 'constraints' in {label} input case {case!r}: {reason}")
        return None
    present = [key for key in ("constraint", "constraints") if key in row and row[key] is not None]
    if len(present) > 1:
        raise ValueError(f"conflicting fields 'constraint' and 'constraints' in {label} input case {case!r}")
    if not present:
        return None
    key = present[0]
    spec = row[key]
    if not isinstance(spec, (Mapping, list)):
        raise ValueError(f"field {key!r} in {label} input case {case!r} must be a mapping or list")
    return spec


def _validate_optional_list(row: Mapping[str, Any], key: str, label: str, case: str, reason: str) -> None:
    if key not in row:
        return
    value = row[key]
    if value is None:
        return
    if not isinstance(value, list):
        raise ValueError(f"field {key!r} in {label} input case {case!r} must be a list")
    if value:
        raise ValueError(f"unsupported field {key!r} in {label} input case {case!r}: {reason}")


def _unsupported_reason(key: str) -> str:
    if key in {"userCCD", "userCCDPath"}:
        return "user-defined CCD definitions are not converted"
    return "field is not supported"


def _validate_polymer_fields(body: Mapping[str, Any], *, location: str, label: str, case: str, source: Path) -> None:
    unknown = sorted(set(body) - _POLYMER_FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s) {', '.join(unknown)} in {label} input case {case!r} {location}")
    if "description" in body and body["description"] is not None and not isinstance(body["description"], str):
        raise ValueError(f"field 'description' in {label} input case {case!r} {location} must be a string")
    if body.get("glycans"):
        raise ValueError(
            f"unsupported field 'glycans' in {label} input case {case!r} {location}: "
            "glycan modifications cannot be represented in an OFold recipe"
        )
    templates = body.get("templates")
    if templates:
        raise ValueError(
            f"unsupported field 'templates' in {label} input case {case!r} {location}: "
            "AF3/Protenix template dictionaries are not converted to native OFold templates"
        )
    templates_path = body.get("templatesPath")
    if templates_path not in (None, ""):
        if not isinstance(templates_path, str):
            raise ValueError(f"field 'templatesPath' in {label} input case {case!r} {location} must be a string")
        raise ValueError(
            f"unsupported field 'templatesPath' in {label} input case {case!r} {location}: "
            f"{_resolve_external_path(templates_path, source)} cannot be converted to native OFold templates"
        )


def _parse_modifications(
    value: object,
    *,
    kind: str,
    sequence_length: int,
    location: str,
    label: str,
    case: str,
) -> list[dict[str, Any]] | None:
    r"""Convert 1-based external polymer modifications into native zero-based ``{position, ccd}`` entries."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(
            f"field 'modifications' in {label} input case {case!r} {location} must be a list of modification objects"
        )
    if not value:
        return None
    if kind == "protein":
        position_key, ccd_key = "ptmPosition", "ptmType"
    else:
        position_key, ccd_key = "basePosition", "modificationType"
    expected = (position_key, ccd_key)
    native: list[dict[str, Any]] = []
    seen: set[int] = set()
    for index, entry in enumerate(value):
        entry_location = f"{location}.modifications[{index}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label} input case {case!r} {entry_location} must be a modification object")
        keys = set(entry)
        if keys != set(expected):
            missing = sorted(set(expected) - keys)
            unknown = sorted(str(key) for key in keys - set(expected))
            details = []
            if missing:
                details.append(f"missing {', '.join(missing)}")
            if unknown:
                details.append(f"unknown {', '.join(unknown)}")
            suffix = f" ({'; '.join(details)})" if details else ""
            raise ValueError(
                f"invalid modification fields at {label} input case {case!r} {entry_location}: "
                f"expected {position_key!r} and {ccd_key!r}{suffix}"
            )
        position = entry[position_key]
        position_location = f"{entry_location}.{position_key}"
        if type(position) is not int or position < 1:
            raise ValueError(
                f"invalid modification position at {label} input case {case!r} {position_location}: "
                f"expected a positive 1-based integer, got {position!r}"
            )
        if position > sequence_length:
            raise ValueError(
                f"modification position {position} at {label} input case {case!r} {position_location} "
                f"is out of range for sequence length {sequence_length}"
            )
        raw_ccd = entry[ccd_key]
        ccd_location = f"{entry_location}.{ccd_key}"
        if not isinstance(raw_ccd, str):
            raise ValueError(
                f"invalid modification CCD at {label} input case {case!r} {ccd_location}: "
                "expected a nonempty component id"
            )
        ccd = raw_ccd.strip()
        if ccd.startswith("CCD_"):
            ccd = ccd[4:].strip()
        if not ccd or any(character.isspace() for character in ccd):
            raise ValueError(
                f"invalid modification CCD at {label} input case {case!r} {ccd_location}: "
                "expected a nonempty component id"
            )
        native_position = position - 1
        if native_position in seen:
            raise ValueError(
                f"duplicate modification position {position} at {label} input case {case!r} {position_location}"
            )
        seen.add(native_position)
        native.append({"position": native_position, "ccd": ccd})
    return native


def _parse_polymer_msa(
    body: Mapping[str, Any],
    *,
    entity_id: str,
    source: Path,
    location: str,
    label: str,
    case: str,
) -> EntityMsaSpec | None:
    directory: str | None = None
    directory_field = f"{location}.msa.precomputed_msa_dir"
    msa_field = body.get("msa")
    if isinstance(msa_field, str) and label == "Boltz YAML":
        field = f"{location}.msa"
        if msa_field == "empty":
            return EntityMsaSpec(entity_id=entity_id, field=field, unpaired_text="")
        if not msa_field:
            raise ValueError(f"field 'msa' in {label} input case {case!r} {location} must be a path or 'empty'")
        return EntityMsaSpec(entity_id=entity_id, field=field, unpaired_path=_resolve_external_path(msa_field, source))
    if msa_field is not None:
        if not isinstance(msa_field, Mapping):
            raise ValueError(f"field 'msa' in {label} input case {case!r} {location} must be an object")
        unknown = sorted(set(msa_field) - {"precomputed_msa_dir", "pairing_db"})
        if unknown:
            raise ValueError(f"unsupported field(s) {', '.join(unknown)} in {label} input case {case!r} {location}.msa")
        raw_directory = msa_field.get("precomputed_msa_dir")
        if raw_directory not in (None, ""):
            if not isinstance(raw_directory, str):
                raise ValueError(
                    f"field 'msa.precomputed_msa_dir' in {label} input case {case!r} {location} must be a string"
                )
            directory = _resolve_external_path(raw_directory, source)

    values: dict[str, tuple[Path | None, str | None, str]] = {}
    for key, path_key in (("pairedMsa", "pairedMsaPath"), ("unpairedMsa", "unpairedMsaPath")):
        inline = body.get(key)
        path_value = body.get(path_key)
        if inline not in (None, "") and path_value not in (None, ""):
            raise ValueError(f"conflicting fields '{key}' and '{path_key}' in {label} input case {case!r} {location}")
        inline_value: str | None = None
        resolved_path: Path | None = None
        field_name = f"{location}.{key}"
        if path_value not in (None, ""):
            if not isinstance(path_value, str):
                raise ValueError(f"field {path_key!r} in {label} input case {case!r} {location} must be a string")
            resolved_path = Path(_resolve_external_path(path_value, source))
            field_name = f"{location}.{path_key}"
        elif inline is not None:
            if not isinstance(inline, str):
                raise ValueError(f"field {key!r} in {label} input case {case!r} {location} must be a string")
            if _looks_like_path(inline, source):
                resolved_path = Path(_resolve_external_path(inline, source))
                field_name = f"{location}.{key}"
            else:
                inline_value = inline
        values[key] = (resolved_path, inline_value, field_name)

    paired_path, paired_text, paired_field = values["pairedMsa"]
    unpaired_path, unpaired_text, unpaired_field = values["unpairedMsa"]
    has_explicit = any(value is not None for value in (paired_path, paired_text, unpaired_path, unpaired_text))
    if directory is not None and has_explicit:
        raise ValueError(
            f"conflicting MSA fields in {label} input case {case!r} {location}: "
            "use either 'msa.precomputed_msa_dir' or explicit paired/unpaired MSA fields"
        )
    if directory is not None:
        return EntityMsaSpec(entity_id=entity_id, field=directory_field, directory=directory)
    if not has_explicit:
        return None
    fields = []
    if paired_path is not None or paired_text is not None:
        fields.append(paired_field)
    if unpaired_path is not None or unpaired_text is not None:
        fields.append(unpaired_field)
    return EntityMsaSpec(
        entity_id=entity_id,
        field=" / ".join(fields),
        paired_path=None if paired_path is None else str(paired_path),
        unpaired_path=None if unpaired_path is None else str(unpaired_path),
        paired_text=paired_text,
        unpaired_text=unpaired_text,
    )


def _parse_ligand(
    body: Mapping[str, Any],
    *,
    location: str,
    label: str,
    case: str,
) -> tuple[str, str]:
    unknown = sorted(set(body) - _LIGAND_FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s) {', '.join(unknown)} in {label} input case {case!r} {location}")
    if "description" in body and body["description"] is not None and not isinstance(body["description"], str):
        raise ValueError(f"field 'description' in {label} input case {case!r} {location} must be a string")
    if "modifications" in body:
        modifications = body["modifications"]
        if modifications is not None and not isinstance(modifications, list):
            raise ValueError(
                f"field 'modifications' in {label} input case {case!r} {location} "
                "must be a list of modification objects"
            )
        if modifications:
            raise ValueError(
                f"unsupported field 'modifications' in {label} input case {case!r} {location}: "
                "modifications are only supported for protein, rna and dna entities"
            )
    candidates: list[tuple[str, str, str]] = []
    raw_ligand = body.get("ligand")
    if raw_ligand not in (None, ""):
        if not isinstance(raw_ligand, str):
            raise ValueError(f"field 'ligand' in {label} input case {case!r} {location} must be a string")
        if raw_ligand.startswith("CCD_"):
            candidate = _single_ccd(raw_ligand[4:], "ligand", location, label, case)
            candidates.append(("ccd", candidate, "ligand"))
        elif raw_ligand.startswith("FILE_"):
            raise ValueError(
                f"unsupported ligand form 'FILE_' in {label} input case {case!r} {location}; "
                "provide SMILES or a CCD code instead"
            )
        else:
            candidates.append(("smiles", raw_ligand, "ligand"))
    raw_ion = body.get("ion")
    if raw_ion not in (None, ""):
        if not isinstance(raw_ion, str):
            raise ValueError(f"field 'ion' in {label} input case {case!r} {location} must be a string")
        candidates.append(("ccd", _single_ccd(raw_ion.removeprefix("CCD_"), "ion", location, label, case), "ion"))
    for key in ("smiles", "ccd", "ccdCodes"):
        raw = body.get(key)
        if raw in (None, ""):
            continue
        if key == "smiles":
            if not isinstance(raw, str):
                raise ValueError(f"field 'smiles' in {label} input case {case!r} {location} must be a string")
            candidates.append(("smiles", raw, key))
        else:
            codes = _ccd_codes(raw, key, location, label, case)
            candidates.append(("ccd", codes, key))
    if body.get("file") not in (None, ""):
        raise ValueError(
            f"unsupported field 'file' in {label} input case {case!r} {location}: ligand files are not supported"
        )
    if not candidates:
        raise ValueError(
            f"ligand entity at {label} input case {case!r} {location} requires a smiles or CCD specification"
        )
    kinds = {kind for kind, _value, _key in candidates}
    if len(candidates) > 1:
        keys = ", ".join(sorted(key for _kind, _value, key in candidates))
        raise ValueError(
            f"conflicting ligand fields ({keys}) in {label} input case {case!r} {location}; specify exactly one"
        )
    kind, value, _key = candidates[0]
    assert kind in {"ccd", "smiles"} and not kinds - {kind}
    return kind, value


def _ccd_codes(value: object, key: str, location: str, label: str, case: str) -> str:
    if isinstance(value, str):
        return _single_ccd(value.removeprefix("CCD_"), key, location, label, case)
    if isinstance(value, list):
        if not value or not all(isinstance(item, str) and item for item in value):
            raise ValueError(
                f"field {key!r} in {label} input case {case!r} {location} must be a nonempty list of strings"
            )
        if len(value) != 1:
            raise ValueError(
                f"unsupported multi-component CCD ligand in {label} input case {case!r} {location}.{key}: {value!r}"
            )
        return _single_ccd(value[0].removeprefix("CCD_"), key, location, label, case)
    raise ValueError(f"field {key!r} in {label} input case {case!r} {location} must be a string or list of strings")


def _single_ccd(value: str, key: str, location: str, label: str, case: str) -> str:
    if not value:
        raise ValueError(f"field {key!r} in {label} input case {case!r} {location} has an empty CCD code")
    codes = value.split("_")
    if len(codes) > 1:
        raise ValueError(
            f"unsupported multi-component CCD ligand in {label} input case {case!r} {location}.{key}: {value!r}"
        )
    return value


def _looks_like_path(value: str, source: Path) -> bool:
    if any(character in value for character in "\n\r>"):
        return False
    stripped = value.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if any(lower.endswith(suffix) for suffix in _MSA_PATH_SUFFIXES):
        return True
    return Path(_resolve_external_path(stripped, source)).exists()


def _resolve_external_path(value: str, source: Path) -> str:
    r"""Resolve an external relative path against the input file, with compatibility fallbacks for ancestor roots."""
    raw = Path(value).expanduser()
    if raw.is_absolute():
        return str(raw)
    candidates = [source.parent / raw]
    candidates.extend(parent / raw for parent in source.parent.parents)
    candidates.append(Path.cwd() / raw)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def _letters(index: int) -> str:
    chars: list[str] = []
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        chars.append(chr(ord("A") + remainder))
    return "".join(reversed(chars))


def _entity_query(structure: Any, entity_id: str, field: str) -> str:
    system = structure.system
    entities = system.text("entity", system.entity_symbol).tolist()
    matches = np.flatnonzero(np.asarray(entities) == entity_id)
    if len(matches) != 1:
        raise ValueError(f"{field}: recipe entity {entity_id!r} is not present in the built structure")
    arrays = system.arrays()
    instances = np.flatnonzero(arrays["instance_entity"] == matches[0])
    if not len(instances):
        raise ValueError(f"{field}: recipe entity {entity_id!r} has no instances")
    instance = int(instances[0])
    pointer = arrays["instance_component_ptr"]
    classes = token_classes(system).token
    return class_sequence(classes[pointer[instance] : pointer[instance + 1]], StructureRef(instance=instance))


def _build_entity_msa(spec: EntityMsaSpec, structure: Any) -> MSA:
    query = _entity_query(structure, spec.entity_id, spec.field)
    if spec.directory is not None:
        directory = Path(spec.directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"{spec.field}: precomputed MSA directory does not exist: {directory}")
        pairing = directory / "pairing.a3m"
        non_pairing = directory / "non_pairing.a3m"
        missing = [path.name for path in (pairing, non_pairing) if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{spec.field}: precomputed MSA directory {directory} requires pairing.a3m and non_pairing.a3m; "
                f"missing {', '.join(missing)}"
            )
        directory_rows, directory_counts, directory_headers = _read(pairing, None, query)
        other_rows, other_counts, _ = _read(non_pairing, None, query)
        directory_union = directory_rows + other_rows
        directory_row_counts = np.concatenate((directory_counts, other_counts))
        keep = unique_rows(np.array(directory_union, dtype="S"))
        return MSA(
            spec.entity_id,
            tuple(directory_union[k] for k in keep),
            directory_row_counts[keep],
            directory_rows,
            directory_counts,
            directory_headers,
        )

    paired = _read_msa_source(spec.paired_path, spec.paired_text, spec.field, "paired", query)
    unpaired = _read_msa_source(spec.unpaired_path, spec.unpaired_text, spec.field, "unpaired", query)
    if paired is None and unpaired is None:
        raise ValueError(f"{spec.field}: no paired or unpaired MSA source is available")
    if paired is not None and unpaired is not None:
        paired_rows, paired_counts, paired_headers = paired
        unpaired_rows, unpaired_counts, _ = unpaired
        union = paired_rows + unpaired_rows
        counts = np.concatenate((paired_counts, unpaired_counts))
        keep = unique_rows(np.array(union, dtype="S"))
        return MSA(
            spec.entity_id,
            tuple(union[k] for k in keep),
            counts[keep],
            paired_rows,
            paired_counts,
            paired_headers,
        )
    if unpaired is not None:
        rows, counts, headers = unpaired
        return MSA(spec.entity_id, rows, counts, rows[:1], counts[:1].copy(), headers[:1])
    assert paired is not None
    rows, counts, headers = paired
    return MSA(spec.entity_id, rows, counts, rows, counts, headers)


def _read_msa_source(
    path: str | None,
    text: str | None,
    field: str,
    side: str,
    query: str,
) -> tuple[tuple[str, ...], np.ndarray, tuple[str, ...]] | None:
    if path is not None:
        location = Path(path)
        if not location.is_file():
            raise FileNotFoundError(f"{field}: {side} MSA file does not exist: {location}")
        return _read(location, None, query)
    if text == "":
        # AF3 semantics: an explicit empty string is the query alone, not an absent field.
        return (query,), np.zeros((1, len(query)), dtype=np.uint32), ("query",)
    if text is not None:
        with tempfile.TemporaryDirectory(prefix="ofold-msa-") as directory:
            location = Path(directory) / f"{side}.a3m"
            location.write_text(text, encoding="utf-8")
            return _read(location, None, query)
    return None
