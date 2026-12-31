<h1 align="center">OFold: Scaling and Balancing Biomolecular Structure Prediction with Geometric MoE</h1>

<p align="center">
  OFold is a pretrained all-atom biomolecular structure prediction model for proteins, nucleic acids, small molecules, and their complexes.
</p>

<p align="center">
  <a href="report/OFold-Technical-Report.pdf">📄 Technical Report</a> ·
  <a href="https://huggingface.co/valhalla-technology/ofold-medium">🤗 OFold-Medium</a> ·
  <a href="https://huggingface.co/valhalla-technology/ofold-high">🤗 OFold-High</a> ·
  <a href="https://huggingface.co/valhalla-technology/ofold-high-constraint">🤗 OFold-High-Constraint</a> ·
  <a href="report/results/">📊 Benchmarks</a> ·
  <a href="https://github.com/valhalla-technology/OFold">💻 GitHub</a>
</p>

<div align="center">

[![PyPI](https://img.shields.io/pypi/v/oteam-ofold?label=PyPI)](https://pypi.org/project/oteam-ofold/)
[![License](https://img.shields.io/badge/License-MIT-blue)](license.md)
[![Issues](https://img.shields.io/github/issues/valhalla-technology/OFold)](https://github.com/valhalla-technology/OFold/issues)
[![Slack](https://img.shields.io/badge/Slack-Join-4A154B?logo=slack)](https://app.slack.com/t/valhalla-b996198/join/bMW6BdF2L6t)
[![WeChat Official Account](https://img.shields.io/badge/WeChat_Official_Account-Follow-brightgreen?logo=wechat)](assets/images/wechat-official-account.jpg)
[![WeChat Group](https://img.shields.io/badge/WeChat_Group-Join-brightgreen?logo=wechat)](assets/images/wechat-group.jpg)

</div>

<p align="center">
  <img src="assets/images/ofold-hero.webp" alt="OFold — All-modality biomolecular structure prediction" width="880">
</p>

![OFold performance overview](report/figures/overview.png)

_OFold overview across FoldBench, OpenBench, and the post-2021 Protein–Macrocycle benchmark. See the [Technical Report](report/OFold-Technical-Report.pdf) for the full evaluation._

## Core Results

Clash-penalized success rates (%) on shared evaluation targets; Oracle is the best candidate among 25 samples. Best baseline is the strongest external predictor for each metric.

| Benchmark          | Targets          | Metric | OFold-High |      Best baseline | Margin |
| ------------------ | ---------------- | ------ | ---------: | -----------------: | -----: |
| FoldBench v1.0     | 1,203 interfaces | Top-1  |       70.4 |       64.0 (Mol-1) |   +6.4 |
|                    |                  | Oracle |       82.5 | 74.6 (AlphaFold 3) |   +7.8 |
| OpenBench v1.0.0   | 1,723 interfaces | Top-1  |       57.4 |       49.6 (Mol-1) |   +7.8 |
|                    |                  | Oracle |       72.9 |  63.2 (OpenDDE v2) |   +9.7 |
| Protein–Macrocycle | 663 complexes    | Top-1  |       33.0 |  30.3 (OpenDDE v2) |   +2.7 |
|                    |                  | Oracle |       46.3 |  40.0 (OpenDDE v2) |   +6.3 |

### FoldBench v1.0

OFold-High ranks first in both Top-1 and Oracle accuracy across all four interaction categories. OFold-Medium reaches 76.1% overall Oracle, also above every external baseline.

| Task        |     n | OFold-High Top-1 | OFold-High Oracle | Best baseline Top-1 | Best baseline Oracle |
| ----------- | ----: | ---------------: | ----------------: | ------------------: | -------------------: |
| Prot–Prot   |   266 |             74.4 |              81.6 |        71.8 (Mol-1) |         78.2 (Mol-1) |
| Prot–DNA    |   326 |             74.5 |              85.3 |        64.4 (Mol-1) |   79.8 (AlphaFold 3) |
| Prot–RNA    |    66 |             48.5 |              81.8 |        40.9 (Mol-1) |         62.1 (Mol-1) |
| Prot–Ligand |   545 |             68.6 |              81.3 |        62.8 (Mol-1) |   72.3 (AlphaFold 3) |
| Overall     | 1,203 |             70.4 |              82.5 |        64.0 (Mol-1) |   74.6 (AlphaFold 3) |

![FoldBench evaluation](report/figures/foldbench.png)

_Cross-modal structure prediction accuracy on FoldBench (n = 1,203 shared interfaces). Dark and light bars denote Top-1 and Oracle success rates, respectively._

### OpenBench v1.0.0

Among unconstrained predictors, OFold-High achieves the highest Oracle success rate in all four interaction categories. Adding interface constraints raises overall performance to 75.3% Oracle and 60.2% Top-1.

![OpenBench evaluation](report/figures/openbench.png)

_Cross-modal structure prediction accuracy on OpenBench (n = 1,723 shared interfaces). Dark and light bars denote Top-1 and Oracle success rates, respectively._

### Protein–Macrocycle

OFold-High ranks first among nine predictors in both Oracle (46.3%) and Top-1 (33.0%) accuracy on the 663 shared post-2021 complexes, with Oracle success rates of 55.6% on nonpeptidic macrocycles and 23.4% on cyclic peptides.

![Protein–Macrocycle evaluation](report/figures/macrocycle.png)

_Structure prediction performance on protein–macrocycle complexes (n = 663 shared complexes), stratified by chemical class and primary ring size._

See the [Technical Report](report/OFold-Technical-Report.pdf) for additional results on emerging therapeutic modalities and mixture-of-experts routing, and the [benchmark results](report/results/) for the underlying summary tables.

## Install

Install OFold from PyPI:

```shell
pip install oteam-ofold
```

Or install the latest source version:

```shell
git clone https://github.com/valhalla-technology/OFold && cd OFold
pip install -e .
```

OFold requires Python 3.12 or newer.

Structure preparation reads chemical component definitions from a local CCD artifact.
OFold automatically discovers `./ccd/components.safetensors` or `~/.cache/ofold/ccd/components.safetensors`; if none exists, the first read downloads the wwPDB CCD and builds the cache artifact in `~/.cache/ofold/ccd`.
Set `OFOLD_CCD_ARTIFACT` to use a prebuilt artifact, or prebuild one as described in the [CCD guide](ofold/reference/ccd/README.md).
Set `OFOLD_CCD_AUTO_BUILD=0` to disable automatic downloading and building.

## Quick-start

Download a model, run the environment check, and predict:

```shell
ofold download --model medium
ofold doctor
cat > protein.fasta <<'EOF'
>A
GSHCKNPAGSHCKNPAGSHCKNPAGS
>B
AGCKHSPGNCKHSPAGCKNHSPAGCKHS
EOF
ofold pred -i protein.fasta -m medium -o ./output --no-template-search
```

The FASTA file works from any directory, with or without the source tree (`examples/` is not part of the installed package).
Automatic protein MSA search sends the sequences to the ColabFold MMseqs2 service; add `--no-search` to stay offline.
Template search needs `hmmsearch`, `kalign` and the PDB SEQRES database, so the command above skips it with `--no-template-search`.
To enable it, run `ofold download --databases` and drop the flag (see the [search guide](ofold/search/README.md)).

`medium` / `high` / `high-constraint` are aliases for [valhalla-technology/ofold-medium](https://huggingface.co/valhalla-technology/ofold-medium), [valhalla-technology/ofold-high](https://huggingface.co/valhalla-technology/ofold-high), and [valhalla-technology/ofold-high-constraint](https://huggingface.co/valhalla-technology/ofold-high-constraint); full repository ids and local directories are also accepted.
Hugging Face repositories are cached under `~/.cache/ofold/models` (override with `OFOLD_CACHE_DIR`); local repository paths are used directly without network access.
`ofold download` also accepts `--model high`, `--ccd`, `--databases`, and `--all`. `ofold doctor` checks PyTorch/CUDA, accelerators, cached model weights, CCD integrity, HMMER/Kalign tools, search databases, and MSA service reachability.
See [examples/README.md](examples/README.md) for protein, RNA, DNA, small-molecule, complex, modification, and constraint inputs.

Predictions are written under `output/structures/`, with `output/predictions.jsonl` listing the saved candidates and `output/inference-failures.jsonl` recording any failures.
Interrupted runs resume automatically from verified per-case progress under `output/progress/`; pass `--no-resume` to recompute from scratch.
`ofold pred` exits with `0` (all succeeded), `1` (all failed/runtime error), `2` (input/configuration error), or `3` (partial success under `--allow-incomplete`; pass `--partial-success-exit-zero` for the old success status).

## Models

OFold combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, template embeddings, coordinate diffusion, and confidence heads.
OFold-Medium and OFold-High share the same architecture and parameter count, using shared and routed experts in the trunk and diffusion model.

![OFold architecture](report/figures/architecture.png)

_OFold architecture: multimodal featurization, an OFormer trunk with shared and routed experts, and noise-aware loop diffusion with Early Diffusion Recycling (EDR)._

| Variant                   | Pairformer Blocks | Single Size | Pair Size | Routed Experts | Active Experts | Trunk Passes | Sampling Steps |
| ------------------------- | ----------------- | ----------- | --------- | -------------- | -------------- | ------------ | -------------- |
| OFold-Medium / OFold-High | 32                | 384         | 512       | 64             | 7              | 10           | 200            |

Each routed layer also uses one shared expert.

- **OFold-Medium**: [valhalla-technology/ofold-medium](https://huggingface.co/valhalla-technology/ofold-medium)
- **OFold-High**: [valhalla-technology/ofold-high](https://huggingface.co/valhalla-technology/ofold-high)
- **OFold-High-Constraint**: [valhalla-technology/ofold-high-constraint](https://huggingface.co/valhalla-technology/ofold-high-constraint) (learned trunk `SITE` / `CONTACT` interaction conditioning, `interactions.enabled: true`)

## Predict with OFold

The direct prediction command takes one or more structures and an OFold model repository:

```shell
ofold pred -i INPUT -m MODEL -o OUTPUT [options]
```

`INPUT` can be a structure or protein FASTA file, a directory, a glob, or a JSON/JSONL manifest; Protenix, Mol-1, OpenDDE, AlphaFold 3 JSON, and Boltz YAML inputs are also accepted.
`MODEL` is a model alias (`medium`, `high`, or `high-constraint`), a Hugging Face model repository id, or a local repository directory containing `model.json`, `processor.json`, and safetensors weights.
`OUTPUT` defaults to `./output`.

### Options

| Option                                               | Description                                                                                                    |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `-i, --input INPUT`                                  | Structure or protein FASTA file, directory, glob, or JSON/JSONL manifest                                       |
| `-o, --output OUTPUT`                                | Output directory (default: `./output`)                                                                         |
| `-m, --model MODEL`                                  | Model alias (`medium`/`high`/`high-constraint`), local repository directory, or Hugging Face Hub repository id |
| `-s, --seeds SEED ...`                               | Distinct nonnegative seeds separated by spaces or commas (default: `1016`)                                     |
| `-d, --dtype DTYPE`                                  | Inference dtype: `float32`/`fp32`, `float16`/`fp16`, `bfloat16`/`bf16`, or `float64`/`fp64`                    |
| `--device DEVICE`                                    | Compute device such as `cuda`, `cuda:0`, or `cpu` (default: CUDA when available, otherwise CPU)                |
| `--backend BACKEND`                                  | Operator backend request: `auto`, `eager`, `sdpa`, `oops`, `cueq`, `apex`, or `deepspeed` (default: `auto`)    |
| `--assembly ID`                                      | Biological assembly id for mmCIF and PDB inputs                                                                |
| `--constraints FILE`                                 | Explicit contact/interface distance restraints JSON                                                            |
| `--interaction-constraints FILE`                     | Trunk `SITE`/`CONTACT` interaction constraints JSON (`<= 4.5 Å`; requires interaction-enabled model)           |
| `--no-resume`                                        | Recompute every requested case and seed instead of resuming verified progress                                  |
| `--allow-incomplete`                                 | Record per-case or per-seed failures and continue where possible                                               |
| `--partial-success-exit-zero`                        | Return exit code 0 when some cases fail but others succeed (default: 3)                                        |
| `--save-confidence` / `--no-save-confidence`         | Write compact per-sample confidence JSON (default: enabled)                                                    |
| `--save-full-confidence`                             | Include full per-atom/token values and all metric arrays in confidence JSON and `.npz`                         |
| `--save-pae` / `--save-pde` / `--save-contact-probs` | Write selected pair matrices to per-sample `.npz`                                                              |
| `--save-top-k K`                                     | Export only the top K ranked candidates per case                                                               |
| `--rank-by SCORE`                                    | Rank candidates by a named prediction score and its preferred direction                                        |
| `--msa-index FILE`                                   | Indexed MSA mapping JSON file                                                                                  |
| `--msa-root DIR`                                     | Root directory of indexed MSA entries                                                                          |
| `--no-search`                                        | Disable automatic MSA and structural-template search when evidence is missing                                  |
| `--no-msa-search`                                    | Disable automatic protein/RNA/DNA MSA search                                                                   |
| `--no-template-search`                               | Disable automatic structural-template search                                                                   |
| `--search-cache-dir DIR`                             | Cache directory for searched alignments and downloaded template structures                                     |
| `--search-database-dir DIR`                          | Directory holding default search databases (RNA, PDB SEQRES)                                                   |
| `--dna-database FILE`                                | DNA search database for automatic DNA MSA search (repeatable)                                                  |
| `--seqres-database FILE`                             | PDB SEQRES FASTA database for automatic template search                                                        |
| `--search-email EMAIL`                               | Contact email sent to the protein MSA service                                                                  |
| `--search-max-templates N`                           | Maximum structural templates retained per entity (1-4)                                                         |
| `--num-samples N`                                    | Number of coordinate samples per seed                                                                          |
| `--num-recycles N`                                   | Number of trunk passes, including the initial pass                                                             |
| `--num-sampling-steps N`                             | Number of diffusion transitions                                                                                |
| `--sample-chunk-size N`                              | Maximum number of coordinate samples denoised together                                                         |
| `--num-loop-passes N`                                | Number of high-noise token-refiner passes                                                                      |
| `--churn-rate FLOAT`                                 | Per-call extra-noise fraction                                                                                  |
| `--step-scale FLOAT`                                 | Per-call solver-step multiplier                                                                                |

### Input formats

Structure inputs accept native OFold artifacts (`.safetensors`), mmCIF (`.cif`, `.mmcif`), and PDB (`.pdb`).
Both text formats support gzip compression (`.cif.gz`, `.mmcif.gz`, `.pdb.gz`).
A directory or glob selects matching native artifacts when available and matching mmCIF, PDB and protein FASTA files otherwise.
Pass a protein FASTA file (`.fa`, `.faa`, `.fasta`, `.seq`) for one complex, or pass a JSON/JSONL recipe or manifest for protein, RNA, DNA, SMILES, CCD, covalent bond, modification, and constraint inputs:

```shell
ofold pred -i examples/complex.json -m medium -o ./output --no-search
```

Pass `--no-search` for bundled examples unless DNA/template search databases and tools are configured (see the [search guide](ofold/search/README.md)).

### JSON / JSONL manifest and constraint specification

`ofold pred`, `ofold infer`, `ofold train`, and `ofold eval` share one unified JSON / JSONL specification:

- **Single-case `.json`**: one JSON record object (such as [`examples/protein.json`](examples/protein.json) or [`examples/complex.json`](examples/complex.json)).
- **Multi-case `.json`**: a nonempty JSON array `[ {...}, {...} ]` of record objects.
- **Line-delimited `.jsonl` manifest**: one JSON record object (or plain structure/FASTA path) per line; blank lines and `#` comment lines are ignored. Relative file paths inside any manifest resolve relative to the manifest's parent directory.

#### Native record keys

Each native JSON/JSONL record specifies **either** `structure` **or** `entities` (never both), plus optional case metadata, evidence, constraints, and supervision:

| Key                       | Type                              | Scope                               | Description                                                                                                                                                                                                                                                                                                                                                     |
| ------------------------- | --------------------------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `name`                    | `str`                             | all                                 | Optional unique case identifier in `predictions.jsonl` and evaluation reports (defaults to input filename stem, deduplicated with `_<index>`).                                                                                                                                                                                                                  |
| `structure`               | `str`                             | mutually exclusive with `entities`  | Relative or absolute path to `.safetensors`, `.cif`/`.mmcif` (`.gz`), `.pdb` (`.gz`), or protein FASTA (for example `examples/data/tripeptide.pdb`).                                                                                                                                                                                                            |
| `entities`                | `list[object]`                    | mutually exclusive with `structure` | Inline molecular recipe defining polymer chains, ligands, and ions (see [`examples/`](examples/README.md)).                                                                                                                                                                                                                                                     |
| `bonds`                   | `list[object]`                    | requires `entities`                 | Explicit covalent bonds using zero-based `[instance, component_index, atom_name]` endpoints, optional `order` (integer `1`–`4`; omitted means unspecified, so write `1` for a single bond), and optional `leaving` atom lists ([`examples/complex.json`](examples/complex.json)).                                                                               |
| `token_bonds`             | `list[object]`                    | requires `entities`                 | Explicit cyclic or residue-/atom-addressed covalent links using zero-based `[instance, component]` or `[instance, component, atom]` endpoints, optional `order` (`1`–`4`, default `1`) and `leaving` ([`examples/head_to_side_cyclic_peptide/5o45.json`](examples/head_to_side_cyclic_peptide/5o45.json)); see [Cyclic peptides](#cyclic-peptides-token_bonds). |
| `msa`                     | `str \| {"path", "entity_id"}`    | optional                            | Explicit `.a3m`, aligned FASTA, native MSA collection path, or per-entity mapping `{"path": "msa/1.a3m", "entity_id": "1"}`. Overrides indexed/searched MSAs.                                                                                                                                                                                                   |
| `templates`               | `str`                             | optional                            | Path to a native structural-template `.safetensors` artifact prepared by `ofold template`.                                                                                                                                                                                                                                                                      |
| `constraints`             | `str \| object \| list`           | optional                            | Native TFG distance/interface restraints path or inline JSON/list ([`examples/constraints.json`](examples/constraints.json)); merged with CLI `--constraints`.                                                                                                                                                                                                  |
| `interaction_constraints` | `str \| object`                   | optional                            | Trunk `SITE` / `CONTACT` interaction constraints path or inline JSON ([`examples/interaction_constraints.json`](examples/interaction_constraints.json)); merged with CLI `--interaction-constraints`.                                                                                                                                                           |
| `target`                  | `str \| {"path", "instance_ids"}` | `train` / `eval` only               | Independent ground-truth structure path (and optional scored `instance_ids` subset); ignored during `pred` / `infer`.                                                                                                                                                                                                                                           |

#### Inline `entities`, modifications, ligands, and covalent `bonds`

Every item in `entities` declares a unique chain `id` (`"A"` or a copy list `["A", "B"]` for homo-oligomers) and **exactly one** chemical payload (`protein`, `rna`, `dna`, `smiles`, or `ccd`):

- **Polymers and zero-based modifications** ([`examples/protein.json`](examples/protein.json), [`examples/rna.json`](examples/rna.json), [`examples/dna.json`](examples/dna.json), [`examples/modified_protein.json`](examples/modified_protein.json)):
  polymers accept a one-letter sequence string (with optional zero-based `modifications: [{"position": 2, "ccd": "MSE"}]`) or an explicit list of CCD component IDs in polymer order (`["ALA", "MSE", "GLY"]`).
- **Small molecules and ions** ([`examples/small_molecule.json`](examples/small_molecule.json)):
  `smiles` strings (including chiral/cis–trans stereochemistry) are parsed locally with RDKit without requiring a CCD entry; `ccd` accepts a single wwPDB CCD code (`"ZN"`).
- **Inter- or intra-chain covalent bonds** ([`examples/complex.json`](examples/complex.json)):
  ```json
  {
    "entities": [
      { "id": ["A", "B"], "protein": "CAGPK" },
      { "id": "R", "rna": "GGGCAAGGUUCGCCUUGCCC" },
      { "id": "D", "dna": "GATCCTAGCTAG" },
      { "id": "L", "smiles": "CC(=O)Oc1ccccc1C(=O)O" },
      { "id": "Z", "ccd": "ZN" }
    ],
    "bonds": [
      {
        "first": ["A", 0, "SG"],
        "second": ["B", 0, "SG"],
        "order": 1,
        "leaving": [["HG"], ["HG"]]
      }
    ]
  }
  ```

#### Cyclic peptides (`token_bonds`)

Add `token_bonds` beside `entities` in JSON recipes or JSON/JSONL manifest records (manifest records with `bonds` or `token_bonds` require `entities`). Each entry requires `first` and `second` (zero-based component indices) and accepts optional `order` (integer `1`–`4`, omitted or `null` defaults to `1`) and optional `leaving` (two lists of leaving atom names, omitted or `null` defaults to `[[], []]`).

`token_bonds` both constructs the covalent bond in `MolecularSystem` (removing leaving atoms via Rule L, such as N-terminal `H2`, C-terminal `OXT`/`HXT`, and sidechain carboxyl `-OH`) and sets symmetric `1` entries in `OFoldInput.token_bonds`, including 2-residue (`L = 2`) cyclic closures while keeping ordinary linear adjacent polymer junctions at `0`.

Three cyclization modes are supported:

1. **Head-to-tail standard amino acids (token-level)**: `[chain, res_idx]` resolves the residue's unique open verified backbone port (`N` or `C`). Standard residues also accept `[chain, res_idx, atom_name]`, which maps to that residue's single token.

   ```json
   {
     "entities": [{ "id": "A", "protein": "AGSK" }],
     "token_bonds": [{ "first": ["A", 0], "second": ["A", 3] }]
   }
   ```

2. **Non-standard to non-standard amino acids (atom-level)**: non-standard and modified residues are tokenized per heavy atom, so `atom_name` is required on both endpoints (omitting it raises `InvalidRequestError`).

   ```json
   {
     "entities": [{ "id": "A", "protein": ["MSE", "ALA", "CCS"] }],
     "token_bonds": [{ "first": ["A", 0, "N"], "second": ["A", 2, "CE"] }]
   }
   ```

3. **Standard to non-standard amino acids (mixed token + atom level)**: combine `[chain, std_res_idx]` with `[chain, nstd_res_idx, atom_name]` in either endpoint order, including sidechain functional groups such as carboxyl carbons (for example `CE` on `CCS`).

   ```json
   {
     "entities": [
       {
         "id": "A",
         "protein": "AG",
         "modifications": [{ "position": 1, "ccd": "MSE" }]
       }
     ],
     "token_bonds": [{ "first": ["A", 0], "second": ["A", 1, "C"] }]
   }
   ```

Endpoints also accept `{"instance", "component"}` / `{"instance", "component", "atom"}` objects (or `ComponentRef` / `AtomSite` in Python). Ambiguous token-level standard residues (both backbone ports open on a 1-residue chain, or no open port on an internal residue), hydrogen atoms, unknown atoms, and duplicate polymer junctions raise `InvalidRequestError` (`code="value_invalid"`).

#### Interaction constraints (`interaction_constraints` / `--interaction-constraints`)

Checkpoints configured with `interactions.enabled: true` in `model.json` (such as `high-constraint` / [valhalla-technology/ofold-high-constraint](https://huggingface.co/valhalla-technology/ofold-high-constraint)) accept learned Pairformer trunk `SITE` and `CONTACT` conditioning (`<= 4.5 Å` heavy-atom minimum distance), supplied globally via `--interaction-constraints FILE` or per case under `"interaction_constraints"` (see [`examples/interaction_constraints.json`](examples/interaction_constraints.json)):

- **`sites`** _(directed interface membership)_: each entry specifies `source` and `partner`. Every heavy atom group selected by `source` on one physical chain copy is conditioned to lie within `4.5 Å` of at least one heavy atom on a **distinct** `partner` physical chain copy (`"B"` or `{"instance": "B"}`):
  - **Polymer `SITE`**: selects whole residues by zero-based component index (`["A", 3]`, `{"instance": "A", "component": 3}`, or multi-residue shorthand `{"instance": "A", "components": [2, 3, 4]}`; omit `"atom"`, including for atom-tokenized modified residues such as `MSE`).
  - **Non-polymer ligand `SITE`**: selects a named heavy-atom token (`["L", 0, "O1"]` or `{"instance": "L", "component": 0, "atom": "O1"}`).
- **`contacts`** _(symmetric token-pair contacts)_: each entry specifies `first` and `second`, resolving to two distinct tokens (inter-chain or intra-chain) within `4.5 Å` heavy-atom distance. Standard single-token residues use `[instance, component]`; atom-tokenized modified residues and ligands include the heavy-atom name `[instance, component, atom]`.

```json
{
  "sites": [
    { "source": { "instance": "A", "components": [2, 3, 4] }, "partner": "B" },
    { "source": { "instance": "B", "components": [2, 3, 4] }, "partner": "A" }
  ],
  "contacts": [{ "first": ["A", 3], "second": ["B", 2] }]
}
```

When `interaction_constraints` are supplied, each saved candidate writes a `<seed>-<sample>.interaction_constraints.json` report (`interaction_constraint_path` in `predictions.jsonl`) with per-obligation minimum distances, violations, and `sites` / `contacts` / `overall` satisfaction rates.

> **Antibody–antigen (`Ab–Ag`) usage**: For Fab/scFv/mAb (`H + L + Ag`) or nanobody (`VHH + Ag`) structure prediction, prefer `-m high-constraint` (`valhalla-technology/ofold-high-constraint`) with `interaction_constraints` when epitope/paratope or contact evidence is available; unilateral antigen epitope `sites` alone are accepted. Fuse `"entities"` and inline `"interaction_constraints"` in a single input file as in [`examples/abag.json`](examples/abag.json) (PDB `9Q1L`; see [`examples/README.md`](examples/README.md#antibodyantigen-abag-folding-with-interaction-constraints-recommended)), sample multiple seeds (`-s 101 102 103 --num-samples 5`), and when ranking multi-chain Fab–antigen candidates compare constraint `summary.overall.satisfaction_rate` first and `ranking_score` second.

#### Complete `.jsonl` batch manifest example

```jsonl
# Plain structure path (case name defaults to "tripeptide")
examples/data/tripeptide.pdb

# Structure record with explicit per-entity MSA (replace placeholder path with your alignment)
{"name": "tripeptide_with_msa", "structure": "examples/data/tripeptide.pdb", "msa": {"path": "msa/A.a3m", "entity_id": "A"}}

# Inline two-chain protein recipe with SITE + CONTACT interaction constraints
{"name": "protein_ic", "entities": [{"id": "A", "protein": "GSHCKNPAGSHCKNPAGSHCKNPAGS"}, {"id": "B", "protein": "AGCKHSPGNCKHSPAGCKNHSPAGCKHS"}], "interaction_constraints": "examples/interaction_constraints.json"}

# Modified protein + non-standard residue chain + independent evaluation target
{"name": "modified_eval", "entities": [{"id": "A", "protein": "AGMKS", "modifications": [{"position": 2, "ccd": "MSE"}]}, {"id": "B", "protein": ["ALA", "MSE", "GLY"]}], "target": {"path": "targets/modified_truth.cif", "instance_ids": ["A", "B"]}}
```

External Protenix, Mol-1, OpenDDE, AlphaFold 3 JSON (`"sequences": [...]`) and Boltz YAML cases are also accepted directly as standalone files or rows in JSON/JSONL manifests: supported explicit/precomputed MSA directories are loaded, `constraint.contact` converts to `constraints`, and 1-based external modifications convert to OFold's zero-based positions. Unsupported fields (`constraint.pocket`, glycans, or unsupported covalent bonds) raise explicit validation errors instead of being silently ignored.

### Outputs

```text
output/
├── predictions.jsonl
├── inference-failures.jsonl
├── progress/
│   └── cases/
│       └── 000000.json
└── structures/
    └── 000000/
        ├── 1016-0.cif
        ├── 1016-0.confidence.json
        └── optional 1016-0.matrices.npz / 1016-0.constraints.json / 1016-0.interaction_constraints.json
```

Each candidate is written as an mmCIF structure under `structures/<case-index>/<seed>-<sample>.cif`.
Compact per-sample confidence JSON is written by default; full metric arrays and PAE/PDE/contact-probability matrices are opt-in, and constraint satisfaction reports (`*.constraints.json` and/or `*.interaction_constraints.json`) are written automatically when explicit restraints or trunk interaction constraints are supplied.
`predictions.jsonl` contains one row per saved candidate (including `rank`, `confidence_path`, and optional `matrices_path`, `constraint_path`, and `interaction_constraint_path`):

```json
{
  "case_id": "1abc",
  "seed": "1016",
  "sample": "0",
  "prediction_path": "structures/000000/1016-0.cif",
  "ranking_score": 0.82
}
```

`ranking_score` is omitted when no comparable score is available.
`inference-failures.jsonl` lists failed cases or seeds with `case_id`, `error`, and optional `seed` and `sample`.
Without `--allow-incomplete`, input and execution errors stop the command.
With `--allow-incomplete`, completed outputs are retained and exit status reports partial success separately from total failure.

### Confidence values

Each prediction carries available confidence scores through the Python API:

- `mean_plddt`: mean predicted local distance difference test score on the `0–100` scale.
- `gpde`: gPDE in angstroms, lower is better.
- `ptm` is the global predicted TM-score.
- `iptm` is the predicted TM-score for interfaces between chains.
- `has_clash`: predicted clash indicator, lower is better.
- `ranking_score`: `0.8 * ipTM + 0.2 * pTM - 100 * has_clash`, higher is better; the ipTM term is zero for a single chain.

These values are scientific predictions rather than calibrated probabilities.
See the [results guide](ofold/results/README.md) for score values and candidate selection.

### MSA and template evidence

Pass prepared protein, RNA or DNA alignments as `msa=` and aligned protein, RNA or DNA templates as `templates=` in a pipeline call.
In manifests and Runner splits, `msa` accepts a native MSA collection, an A3M or aligned FASTA path for a single matching entity, or an object with `path` and `entity_id`.
The optional `templates` field points to a native template artifact.
Explicit MSA and template evidence always takes precedence over automatic search and indexed evidence.

`entity_id` names an entity, not a chain.
A chain id such as `A` is an instance; copies like `{"id": ["A", "B"], ...}` are two instances of one entity, and both receive its MSA.
In an `entities` recipe, entities are numbered `"1"`, `"2"`, ... in list order, so `{"path": "msa/1.a3m", "entity_id": "1"}` applies to the first row, whatever its chain ids.
For a structure input, use the entity id stored in the structure.
An unknown `entity_id` raises `msa_entity_unknown`.
An exact `MsaCollection` keeps all of its rows in the prepared input, but the model draws rows from it again on every recycle, so the rows used can differ from pass to pass.

When evidence is missing, `ofold pred` and the Runner search automatically by default:
protein MSAs through the ColabFold MMseqs2 HTTP service, RNA/DNA MSAs through local HMMER (`nhmmer`/`hmmbuild`/`hmmalign`) against configured databases, and structural templates through `hmmsearch` against the PDB SEQRES database plus `kalign` alignment and mmCIF retrieval.
RNA defaults use the clustered AlphaFold 3 RNA databases under the search database directory; DNA requires explicit DNA databases via `--dna-database` or `search.nucleic.dna_databases` and otherwise raises a structured database-missing error.
Configure cache and database directories with `OFOLD_SEARCH_CACHE` / `OFOLD_SEARCH_DATABASE` or the search options, and disable any part with `--no-search`, `--no-msa-search`, or `--no-template-search`.
Automatic template search is skipped when neither the model nor the processor supports templates; explicit templates remain rejected when the model has no template configuration.
Low-level dataset and record loaders keep search opt-in (`search=None`).

For indexed MSA directories, pass `--msa-index` and `--msa-root` to `ofold pred`, or configure `msa_index` and `msa_root` on a Runner split.
The index maps each instance's query sequence to a directory under the MSA root containing `pairing.a3m` and `non_pairing.a3m`.
See the [search guide](ofold/search/README.md), [MSA guide](ofold/msa/README.md), and [template guide](ofold/templates/README.md) for input formats, preparation, tools and databases.

## Python API

Use the `pipeline` entry point to load a model repository (local directory or Hugging Face Hub id) and predict structures directly:

```python
from ofold import pipeline
from ofold.io import read_structure

structure, report = read_structure("input.cif")
folder = pipeline(model="valhalla-technology/ofold-medium")
result = folder(structure, seed=1016)
prediction = result.predictions[0]

print(prediction.structure.coordinates.shape)
print(prediction.scores["ranking_score"].value)
```

`result` contains predicted structures in sampling order and their available confidence values.
Pass `msa=`, `templates=`, `num_samples=`, `num_recycles=`, `num_sampling_steps=`, and `seed=` to control the call.
Use `pipeline(model=..., device=..., dtype=..., backend=...)` to select placement, precision, and operator backend.

For cyclic peptides, pass `token_bonds=` to `folder(...)` / `folder.prepare(...)`, `resolve_structure_input(...)`, or `processor.prepare_input(...)` (also accepting `library=` and `components=` when rebuilding an existing `Structure`):

```python
result = folder(
    {"entities": [{"id": "A", "protein": "AGSK"}]},
    token_bonds=[{"first": ["A", 0], "second": ["A", 3]}],
    seed=1016,
)
```

## Commands

`ofold` provides one entry point for prediction, training, evaluation, and batch inference:

| Command           | What it does                                                                  |
| ----------------- | ----------------------------------------------------------------------------- |
| `ofold pred`      | Predict structures from structures or a manifest with a model repository      |
| `ofold template`  | Prepare a native structural-template artifact from template/target structures |
| `ofold download`  | Download model, CCD, and search database assets into the OFold cache          |
| `ofold doctor`    | Check environment, model, CCD, search tools, databases, and MSA service       |
| `ofold infer`     | Run configured batch inference through a RunnerConfig                         |
| `ofold train`     | Train through a RunnerConfig                                                  |
| `ofold eval`      | Evaluate validation/test splits or saved predictions through a RunnerConfig   |
| `ofold --version` | Print the installed version                                                   |

`ofold evaluate` is an alias for `ofold eval`, and `python -m ofold` invokes the same CLI.
Run `ofold <command> --help` for all options.

Runner commands accept a YAML configuration with `-c/--config` and dotted CLI overrides:

```shell
ofold train -c train.yaml --steps 1000 --optim.lr 1e-4
ofold eval -c train.yaml --checkpoint ./work_dir/latest.pt --eval.metrics lddt,tm_score,rmsd --eval.output ./eval.json
ofold infer --infer.pipeline ./ofold-medium --data.infer cases.json --infer.output ./predictions
ofold eval --eval.predictions ./predictions --data.val cases.json --eval.metrics lddt,tm_score,rmsd,dockq
```

`ofold infer` writes the same `structures/`, `predictions.jsonl`, and `inference-failures.jsonl` layout as `ofold pred`.
It supports explicit manifests, MSA and template evidence, distributed sharding, and separate outputs per inference split.
Launch commands under `torchrun` for multi-GPU data-parallel training, distributed evaluation, or inference sharding.

## Training

Run a small end-to-end CPU example from the repository root with
`ofold train -c examples/mini-train.yaml`. It starts a tiny random model, trains on the bundled tripeptide, and
exports a model repository. See the [runner guide](ofold/runners/README.md#minimal-training-example) for data,
CCD, cropping, and checkpoint details. This example checks the training workflow; it is not a trained predictor.

OFold is trained with coordinate denoising, geometric, and distogram objectives for all-atom structure prediction.

### Training data

Training uses PDB biomolecular structures and distillation structures from MGnify, BindingDB, and AlphaFold DB.

### Training procedure

OFold-Medium and OFold-High use crops of 512 tokens and 64 diffusion samples per structure.
Training uses Muon and AdamW with a learning rate warmed up to 0.001 over 1,000 steps and then held constant.
Training uses modality-aware expert routing, exponential moving averages of the model parameters, and ERMA domain weighting with `gamma1=0.01` and `gamma2=0.05`.

The built-in objective trains on all-atom structures with aligned MSA and optional template evidence.
Training, evaluation, and inference share the same `Runner` implementation; see the [runner guide](ofold/runners/README.md) for configuration, manifests, weighted training views, checkpoints, evaluation metrics, and model export.

## Documentation

- [Model](ofold/model)
- [Pipelines](ofold/pipelines)
- [Runners](ofold/runners)
- [I/O](ofold/io)
- [Chemistry](ofold/chemistry)
- [Search](ofold/search)
- [MSA](ofold/msa)
- [Templates](ofold/templates)
- [Metrics](ofold/metrics)
- [Results](ofold/results)
- [Modules](ofold/modules)
- [CCD reference artifact](ofold/reference/ccd/README.md)
- [Examples](examples/README.md)
- [AI Agent Usage Guide](AGENTS.md)
- [LLM Documentation Index (`llms.txt`)](llms.txt)

## Citation

> [!NOTE]
> The artifacts distributed in this repository are part of the OFold project.
> If OFold supports your research, please cite the OFold project as follows:

```bibtex
@software{chen2026ofold,
  author = {Valhalla Technology},
  title  = {OFold Technical Report},
  year   = {2026},
  url    = {https://github.com/valhalla-technology/OFold},
}
```

## License

We believe openness is the Foundation of Research.

OFold code and documentation are available under the [MIT License](license.md).
The [official OFold weights](https://huggingface.co/valhalla-technology) in the Valhalla Technology namespace are also licensed under MIT.
Third-party software, weights, and datasets retain their own licenses.

Please join us in building an open research community.

`SPDX-License-Identifier: MIT`
