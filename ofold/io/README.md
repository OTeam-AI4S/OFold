# I/O

`ofold.io` reads and writes mmCIF, PDB, and native OFold structures.
Read reports retain source metadata and chemical definitions; write reports describe information that an exchange format cannot preserve.

## Usage

Read a structure and write it as mmCIF with the definitions used during the read:

```python
from ofold.io import read_structure, write_structure

structure, report = read_structure("input.cif")
write_report = write_structure(structure, "output.cif", definitions=report.definitions)
print(structure.coordinates.shape)
print(len(write_report.records))
```

Supply your `input.cif`.
Chemical definitions come from the local CCD artifact discovered under `./ccd` or `~/.cache/ofold/ccd`, built automatically on first use, or configured by `OFOLD_CCD_ARTIFACT`.
The [CCD guide](../reference/ccd/README.md) explains artifact resolution, building and configuration.
An explicit `library=` can also be supplied to a read or write.

## Reading Structures

[`read_structure`][ofold.io.read.read_structure] returns a `Structure` and a `ReadReport`.
It accepts a file path or a parsed source.
Parse an ensemble once when reading several models:

```python
from ofold.io import read_source, read_structure

source = read_source("ensemble.pdb")
reads = [read_structure(source, model=number) for number in source.models]
```

| Option        | Selection                                                            |
| ------------- | -------------------------------------------------------------------- |
| `model`       | Model number; the first model by default                             |
| `assembly`    | mmCIF assembly ID or PDB biomolecule; deposited instances by default |
| `altloc`      | Highest occupancy, coherent selection, or a named alternate location |
| `components`  | Caller-supplied component definitions                                |
| `on_conflict` | Raise on conflicts or retain affected facts as undetermined records  |
| `library`     | An explicit CCD library                                              |
| `assumptions` | Explicit consumer assumptions; the default read applies none         |
| `unsafe`      | Warn and retain recoverable PDB or mmCIF conflicts (default `False`) |

For example, `components={"SMIL1": read_smiles("CCO", component_id="SMIL1").component}` supplies a ligand definition created with [`read_smiles`][ofold.chemistry.smiles.read_smiles].

The default `on_conflict="raise"` reports conflicting declarations with `ContradictionError(read_conflicts)`.
Connections admitting several readings, such as a blank-symmetry `SSBOND` combined with a `CONECT` declaration of the same pair, raise `InsufficientInformationError(read_ambiguous_connections)`.
`on_conflict="record"` retains those findings and leaves the affected facts undetermined.

Use `read_structure(path, unsafe=True)` to inspect inconsistent files.
The reader uses the listed `SEQRES` residues when their count disagrees with `numRes` and can retain a chain missing from `_struct_asym` when its entity and residues are unambiguous.
Recoverable conflicts remain in the report. The reader emits one `UserWarning` per code even with `on_conflict="record"`.
Ambiguous covalent connections remain unresolved. Only explicitly requested chemical assumptions apply.
Malformed fields, ambiguous atom identities and invalid assembly references still raise.
`read_input(path, unsafe=True)` forwards the option for PDB and mmCIF only.

For PDB chains without `SEQRES`, `TER` separates fragments even when the chain ID is reused.
Within a fragment, consecutive residue numbers or insertion codes and compatible observed C–N or O3′–P coordinates can establish a standard junction.
The report retains `seqres_absent` and identifies both source rows for each `junction_inferred_from_coordinates`.
A candidate lacking sufficient evidence remains unresolved (`junction_unresolved_missing_seqres`).

Pass `altloc="coherent"` to honor declared mmCIF alternate-ensemble membership and rule out alternatives whose observed heavy atoms overlap atoms at other sites within 1 Å.
It also excludes alternatives that put the observed ends of a declared standard polymer junction more than 4 Å apart when another alternative places them within a plausible bond length.
This policy maximizes the sum of mean reported occupancies over compatible site alternatives.
Standalone water and monoatomic sites with known partial occupancy can omit their coordinates when they overlap an alternative at another site. Their molecular definitions are retained.
Independent sites still use highest occupancy.
The read report records selected labels and absent sites by representative atom row in the source.

The report provides `conflicts()`, `unknowns()`, and `unrealised()` views, document metadata, component definitions, and the outcome of connection declarations.
Select chains, water, and hydrogens on the returned structure with `structure.select(chains=..., water=False, hydrogens=False)`; see [Data](../data/README.md).

## Writing and Native Artifacts

[`write_structure`][ofold.io.write.write_structure] returns a `WriteReport`.
Its records identify information that mmCIF or PDB cannot carry, aggregated by chain instance for repeated atom or residue losses.
Use `identity="assign"` to supply missing required identifiers without exporting assumed chemistry.

`write_structure(..., unsafe=True)` assigns missing identifiers and writes assumptions the format can express.
For example, mmCIF can state a metal coordination explicitly, while a PDB `LINK` only identifies the connected atoms.
Keep the report with the file. The writer warns once about assumptions, conflicts, assignments and losses.
PDB field widths and `require_definitions=True` still apply.

For a structure read from an exchange format, writing that format and reading it under the same CCD library, assumptions, and configuration preserves supported facts.
The report identifies losses, including a frame stated only through `_atom_sites.Cartn_transf_*` and unknown declared branch-link orders.
Projections and model outputs are written with the information that the chosen format supports.

Pass `definitions=report.definitions` when writing mmCIF to retain definitions that differ from the selected CCD library.
A definition equal to its library entry can be recovered from that library on the next read.
An inline definition applies to every occurrence of that component ID in the block. Conflicting definitions raise `definition_set_mismatch`.
Use `require_definitions=True` to refuse a write that would omit a required definition, before publishing the file.
The reader restores local atom and bond configurations and AND/OR stereo groups from the package's private mmCIF categories.
Other readers may only see the standard component tables.

Use native artifacts to retain the full `Structure` value:

```python
from ofold.io import load_structure_with_definitions, save_structure

save_structure(structure, "structure.safetensors", definitions=report.definitions)
restored, definitions = load_structure_with_definitions("structure.safetensors")
print(restored.coordinates.shape)
```

## CIF Syntax

[`read_cif`][ofold.io.cif.read_cif] and [`parse_cif`][ofold.io.cif.parse_cif] expose CIF blocks and categories.
`TokenState` distinguishes a stated value, unknown `?`, inapplicable `.`, and an item absent from its category.
Sequence alignments have their own readers in [MSA](../msa/README.md).

[ofold.chemistry.smiles.read_smiles]: https://ofold.valtech.ai/chemistry/smiles/#ofold.chemistry.smiles.read_smiles
[ofold.io.cif.parse_cif]: https://ofold.valtech.ai/io/cif/#ofold.io.cif.parse_cif
[ofold.io.cif.read_cif]: https://ofold.valtech.ai/io/cif/#ofold.io.cif.read_cif
[ofold.io.read.read_structure]: https://ofold.valtech.ai/io/read/#ofold.io.read.read_structure
[ofold.io.write.write_structure]: https://ofold.valtech.ai/io/write/#ofold.io.write.write_structure
