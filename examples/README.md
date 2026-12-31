# Examples

Ready-to-run native OFold inputs covering proteins, RNA, DNA, small molecules, mixed complexes, residue modifications,
distance restraints and interaction constraints. All JSON recipe files use the native `entities` format accepted directly
by `ofold pred` and Runner manifests (see the [runner guide](../ofold/runners/README.md#sequences-and-ligands)).

Self-contained benchmark target bundles for additional modalities live under `examples/<modality>/`.

| File                           | Modality / content                                                                                                                                                                                       |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `protein.json`                 | Two-chain designed protein heteromer (chains `A` and `B`)                                                                                                                                                |
| `rna.json`                     | 20-nt RNA hairpin with a `UUCG` loop (chain `R`)                                                                                                                                                         |
| `dna.json`                     | 12-bp DNA duplex (complementary chains `A` and `B`)                                                                                                                                                      |
| `small_molecule.json`          | Caffeine and stereochemical (R)-ibuprofen SMILES plus a `ZN` CCD ion                                                                                                                                     |
| `complex.json`                 | Mixed complex: disulfide-linked protein dimer, RNA, DNA, aspirin SMILES ligand and `ZN`                                                                                                                  |
| `modified_protein.json`        | Protein `AGMKS` with zero-based site modification `position: 2, ccd: "MSE"` (chain `A`) and non-standard component list `["ALA", "MSE", "GLY"]` (chain `B`)                                              |
| `abag.json`                    | Fused three-chain antibody–antigen case (PDB `9Q1L`: Fab 6D12 `H` 230 aa, `L` 214 aa, Jug r 2 antigen `A` 47 aa) with inline epitope/paratope `SITE` and CDR–epitope `CONTACT` `interaction_constraints` |
| `constraints.json`             | Native contact/interface distance restraints referencing the two chains in `protein.json`                                                                                                                |
| `interaction_constraints.json` | Trunk `SITE` and `CONTACT` interaction constraints referencing the two chains in `protein.json`                                                                                                          |
| `data/tripeptide.pdb`          | Bundled ALA-GLY-SER PDB structure used by documentation and tests                                                                                                                                        |

`protein.json`, `rna.json`, `dna.json`, `complex.json` and `modified_protein.json` are also buildable from the
bundled test CCD subset; `abag.json` uses the standard 20 canonical amino acids from the OFold CCD artifact, and SMILES
ligands are parsed locally with RDKit and need no CCD entry.

## Run prediction

Pass a recipe file directly to `ofold pred`. Use the OFold-Medium model repository id (or a local model directory) and
write each example to its own output directory:

```shell
ofold pred -i examples/protein.json -m valhalla-technology/ofold-medium -o output/protein --no-search
ofold pred -i examples/rna.json -m valhalla-technology/ofold-medium -o output/rna --no-search
ofold pred -i examples/dna.json -m valhalla-technology/ofold-medium -o output/dna --no-search
ofold pred -i examples/small_molecule.json -m valhalla-technology/ofold-medium -o output/small_molecule --no-search
ofold pred -i examples/complex.json -m valhalla-technology/ofold-medium -o output/complex --no-search
ofold pred -i examples/modified_protein.json -m valhalla-technology/ofold-medium -o output/modified_protein --no-search
ofold pred -i examples/data/tripeptide.pdb -m valhalla-technology/ofold-medium -o output/tripeptide --no-search
```

Apply the bundled distance restraints to the two-chain protein:

```shell
ofold pred -i examples/protein.json --constraints examples/constraints.json \
  -m valhalla-technology/ofold-medium -o output/protein_constrained --no-search
```

When using an interaction-conditioned checkpoint (a model repository with `interactions.enabled: true` in `model.json`),
pass trunk `SITE` and `CONTACT` obligations with `--interaction-constraints`:

```shell
ofold pred -i examples/protein.json --interaction-constraints examples/interaction_constraints.json \
  -m high-constraint -o output/protein_interaction_constrained --no-search
```

### Antibody–antigen (`Ab–Ag`) folding with interaction constraints (recommended)

For antibody–antigen (`Ab–Ag`) complexes (Fab/scFv/mAb `H + L + Ag` or VHH nanobody + `Ag`), **using trunk
`interaction_constraints` on `high-constraint` (`valhalla-technology/ofold-high-constraint`) is recommended when epitope/paratope or
contact evidence is available**; unilateral or partial antigen epitope `SITE`s can also be supplied.
To make constrained prediction the default single-file workflow, `abag.json` fuses `"entities"` and inline
`"interaction_constraints"` in one native record for the human monoclonal Fab 6D12 – Jug r 2 allergen complex
(**PDB `9Q1L`**: heavy chain `H`, light chain `L`, antigen chain `A`; 491 residues total) using zero-based residue
indexing (`0 .. L-1`):

- **Antigen epitope `SITE`s** (`A -> H` and `A -> L`): zero-based antigen residues `[16, 17, 19, 20, 21, 22, 25]` within
  `4.5 Å` of heavy chain `H`, and `[19, 20, 21, 22, 23, 24, 26]` within `4.5 Å` of light chain `L`.
- **Antibody CDR paratope `SITE`s** (`H -> A` and `L -> A`): CDR-H1/H2/H3 residues
  `[31, 32, 34, 51, 53, 55, 57, 59, 101, 102, 105, 106, 107]` on `H` and CDR-L1/L3 residues
  `[27, 28, 29, 31, 90, 91, 92, 93]` on `L` contacting antigen `A`.
- **CDR–epitope `CONTACT`s**: four specific residue-pair contacts (`H:55`–`A:17`, `H:59`–`A:20`, `H:105`–`A:22`,
  `L:29`–`A:23`).

1. **Single-file fused `Ab–Ag` prediction** (`ofold pred` reads both `"entities"` and `"interaction_constraints"`
   directly from `examples/abag.json`; automatic MSA/template search runs by default — append `--no-search` for offline
   runs, and sample multiple seeds for Ab–Ag ranking):

```shell
ofold pred -i examples/abag.json \
  -m high-constraint -o output/abag_constrained \
  -s 101 102 103 --num-samples 5
```

2. **Epitope-only `SITE` conditioning** (when only antigen epitope residues from epitope mapping / HDX-MS / mutagenesis
   are known, without paratope residues or pairwise contacts — fuse `"entities"` with unilateral epitope `"sites"`):

```jsonl
{
  "name": "9q1l_epitope_only",
  "entities": [
    {
      "id": "H",
      "protein": "QVQLLESGPGLVKPSQTLSLTCTVSGDSLSSGSYFWSWIRQPAGKGLEWIGHMHSSGSSNYNPSLKSRVTISVDTSKRQFSLKLRSVTATDTAVYYCARADCSTTSCYTYHIWGQGTMVIVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKRVEPKSCDKTH"
    },
    {
      "id": "L",
      "protein": "DIQMTQSPPSLSASVGVRVTITCQASQDISNYLNWYQQKPGKAPKLLIYAASNLETGVPSRFSGSGSGTDFTFTITSLQPEDVATYYCQQYDTVPLTFGQGTRLEIKRTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC"
    },
    {
      "id": "A",
      "protein": "GMRDPREQYRQCQEYCRRQGQGQRQQQQCQIRCEERLEEDQRSQEER"
    }
  ],
  "interaction_constraints": {
    "sites": [
      {
        "source": {
          "instance": "A",
          "components": [
            16,
            17,
            19,
            20,
            21,
            22,
            25
          ]
        },
        "partner": "H"
      },
      {
        "source": {
          "instance": "A",
          "components": [
            19,
            20,
            21,
            22,
            23,
            24,
            26
          ]
        },
        "partner": "L"
      }
    ]
  }
}
```

3. **Python API prediction & constraint-first candidate ranking** (in multi-chain Fab–antigen `H + L + A` complexes
   where the large `H–L` dimer can dominate global `ipTM`, rank candidates by `interaction_constraints` satisfaction first
   and `ranking_score` second):

```python
import torch
from ofold import pipeline
from ofold.io import write_structure
from ofold.model import evaluate_interaction_constraints
from ofold.pipelines.input import resolve_structure_input
from ofold.runners.dataset import resolve_records

record = resolve_records("examples/abag.json")[0]
structure, definitions = resolve_structure_input(record.recipe)

device = "cuda" if torch.cuda.is_available() else "cpu"
folder = pipeline(model="valhalla-technology/ofold-high-constraint", device=device)
result = folder(
    structure,
    interaction_constraints=record.interaction_constraints,
    num_samples=5,
    seed=101,
)
scored = [
    (evaluate_interaction_constraints(p.structure, record.interaction_constraints), p)
    for p in result.predictions
]
best_report, best = max(
    scored,
    key=lambda item: (
        item[0].summary["overall"]["satisfaction_rate"] or 0.0,
        item[1].scores["ranking_score"].value,
    ),
)
print("ranking_score:", best.scores["ranking_score"].value, "ipTM:", best.scores["iptm"].value)
print("constraint satisfaction:", best_report.summary)
write_structure(best.structure, "abag_best.cif", definitions=definitions)
```

Replace `valhalla-technology/ofold-medium` with `valhalla-technology/ofold-high`, `valhalla-technology/ofold-high-constraint` (`-m high-constraint`), or a local model repository directory such as `./ofold-medium`.
The model and the wwPDB CCD artifact are downloaded and cached on first use; see the
[CCD guide](../ofold/reference/ccd/README.md). To run fully offline, prebuild or point to local copies with
`OFOLD_CCD_ARTIFACT`, and pass `--no-search` to skip automatic MSA/template search (these examples contain no local
MSA or template files; without `--no-search`, search may require network access or local search tools/databases).

## Notes on recipe syntax

- Each entity row has a unique `id` (or list of chain ids for copies) and exactly one of `protein`, `rna`, `dna`,
  `ccd` or `smiles`.
- `bonds` entries use `[instance, zero-based component index, atom name]` endpoints; see `complex.json` for a
  disulfide bond between `A` and `B` Cys 0 (`SG` atoms with leaving `HG`).
- Site-level protein modifications use zero-based `position` values, for example
  `{"id": "A", "protein": "AGMKS", "modifications": [{"position": 2, "ccd": "MSE"}]}`.
- A polymer value may also be a list of CCD component ids in polymer order, as in the `B` chain of
  `modified_protein.json` (`["ALA", "MSE", "GLY"]`).
- `constraints.json` is not an input recipe: pass it with `--constraints`. Its endpoints use the same
  `[instance, zero-based component index, atom name]` addressing as recipe bonds.
- `interaction_constraints.json` is passed with `--interaction-constraints` (or referenced under
  `"interaction_constraints"` in a native manifest row). It declares `sites` (`source` + `partner`) and `contacts`
  (`first` + `second`) at the `<= 4.5 Å` heavy-atom threshold using the same native `instance` and zero-based
  `component` / `components` (and optional `atom`) addressing.

## Expected outputs

Each `ofold pred` run writes the standard inference layout under its output directory:

```text
output/protein/
├── predictions.jsonl
├── inference-failures.jsonl
└── structures/
    └── 000000/
        ├── 1016-0.cif
        ├── 1016-0.confidence.json
        └── ...
```

`structures/<case-index>/<seed>-<sample>.cif` holds each predicted candidate and `predictions.jsonl` records its path,
ranking score and confidence file. A compact `<seed>-<sample>.confidence.json` is written per candidate by default;
use `--save-pae`, `--save-pde`, `--save-contact-probs` or `--save-full-confidence` to also write a
`<seed>-<sample>.matrices.npz` bundle, and `--no-save-confidence` to omit the JSON summary. `inference-failures.jsonl`
lists per-case or per-seed errors.

See the [model guide](../ofold/model/README.md) for OFold usage and the
[runner guide](../ofold/runners/README.md) for training, evaluation, constraints and batch inference.

## Benchmark target bundles (`examples/<modality>/`)

Self-contained native OFold bundles for 8 benchmark complexes live under `examples/<modality>/`. Each subdirectory holds
a manifest record (`<pdb_id>.json`), an uncropped native `msa.safetensors` built with `IndexedMsaLoader(..., max_rows=None)`
and `pair_msas` (entity-deduplicated without row loss for the `3qx3` homodimer), and a date-cut `templates.safetensors`
(`query_release_date - 60 days`, aligned with `BiotiteGlobalAligner`, excluding self-hits and backbone-incomplete hits).

| Path                                    | Complex / modality (Assembly 1)                                                          | Explicit links (`bonds` / `token_bonds`)                               | Uncropped MSA rows (unpaired / paired per entity)                               | Templates (`cutoff`, count)        | Sizes (MSA / templates) |
| --------------------------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ---------------------------------- | ----------------------- |
| `macrocycle_molecule_glue/1fap.json`    | FKBP12 (`A`, 107 aa), FRB (`B`, 95 aa), `RAP` (`C`)                                      | None                                                                   | `1`: 16,991 / 8,427; `2`: 2,610 / 2,013                                         | `1997-05-24`, 4 (`1`: 4, `2`: 0¹)  | 16.25 MiB / 0.26 MiB    |
| `macrocycle_PROTAC/8ymb.json`           | 4-chain protein (`A`–`D`: 128, 122, 98, 161 aa), 5×`CL` (`I`–`M`), `A1LY0` (`N`)         | None                                                                   | `1`: 11,237 / 6,217; `2`: 3,104 / 1,640; `3`: 5,257 / 2,766; `4`: 2,810 / 1,086 | `2024-12-14`, 16 (`1`–`4`: 4 each) | 21.55 MiB / 1.32 MiB    |
| `SOMAmer/4ni7.json`                     | IL-6 (`A`, 186 aa), 32-nt modified DNA (`B`), 2×`NA` (`C`–`D`)                           | 1 disulfide (`A:74↔84`) + 12 DNA `O3'→P` `bonds`²                      | `1`: 485 / 428                                                                  | `2013-11-23`, 4 (`1`: 4)           | 0.85 MiB / 0.43 MiB     |
| `protein_dna_drug/3qx3.json`            | Homodimer (`A`,`B`, 803 aa), DNA duplexes (`C`,`E` 8-nt; `D`,`F` 12-nt), 2×`EVP`, 6×`MG` | 2 phosphotyrosyl `bonds` (`A:402:OH↔F:0:P`, `B:402:OH↔D:0:P`)          | `1`: 17,471 / 8,198 (entity-deduplicated)                                       | `2011-05-07`, 4 (`1`: 4)           | 99.16 MiB / 1.79 MiB    |
| `bicyclic_peptide/4os5.json`            | uPA (`A`, 245 aa), bicyclic peptide (`B`, 15 incl. `81R`, `NH2`), 2×`SO4` (`C`–`D`)      | 5 disulfides on `A` + 2 thioethers on `B` (`1:SE↔12:SG`, `1:SD2↔7:SG`) | `1`: 15,866 / 7,187; `2`: 1 / 1                                                 | `2014-07-26`, 7 (`1`: 4, `2`: 3)   | 27.83 MiB / 0.90 MiB    |
| `stapled_peptide/6y4q.json`             | MDM2 (`A`, 92 aa), stapled peptide (`C`, 13 incl. `ACE`), `O9E` (`E`)                    | 2 staple `bonds` (`C:4:CA↔E:0:C6`, `C:11:CB↔E:0:C22`)                  | `1`: 992 / 1,168; `2`: 1 / 1                                                    | `2020-03-21`, 8 (`1`: 4, `2`: 4)   | 1.06 MiB / 0.29 MiB     |
| `covalent_inhibitors/6oim.json`         | KRAS G12C (`A`, 183 aa), `MG` (`B`), `GDP` (`C`), `MOV` (`D`)                            | 1 covalent `bond` (`A:25:SG↔D:0:C25`)                                  | `1`: 15,909 / 7,071                                                             | `2019-09-07`, 4 (`1`: 4)           | 20.80 MiB / 0.44 MiB    |
| `head_to_side_cyclic_peptide/5o45.json` | PD-L1 (`A`, 129 aa), cyclic peptide (`B`, 15 incl. `MEA`, `9KK`, `SAR`, `CCS`, `NH2`)    | 1 cyclic `token_bonds` (`B:0↔B:12:CE`)                                 | `1`: 5,026 / 3,987; `2`: 1 / 1                                                  | `2017-07-22`, 5 (`1`: 4, `2`: 1)   | 5.98 MiB / 0.55 MiB     |

¹ The sole pre-`1997-05-24` hit for `1fap` entity `2` (`2rig_A`) is CA-only (zero `N`/`C`/`CB` atoms) and is excluded because it produces zero template mask.
² Forward DNA `O3'→P` `bonds` around residues with `UNVERIFIED` CCD 3' ports (`DUZ`, `UPE`, `2JU`, `A2M`) are automatically unlinked by `resolve_structure_input` and kept at `0` in `OFoldInput.token_bonds`.

Run one bundle offline (with a local `OFOLD_CCD_ARTIFACT` or cached full wwPDB CCD):

```shell
ofold pred -i examples/head_to_side_cyclic_peptide/5o45.json -m valhalla-technology/ofold-high -o output/5o45 --no-search
```
