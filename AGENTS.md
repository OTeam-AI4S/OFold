# OFold — AI Agent Usage & Reference

Machine-actionable operational guide for coding agents and LLM assistants using **OFold**, an all-atom biomolecular structure prediction model for proteins, RNA, DNA, modified polymers, small molecules, ions, and covalent complexes.

For a compact [llmstxt.org](https://llmstxt.org) index, see [`llms.txt`](llms.txt). Human-oriented overview and benchmark results are in [`README.md`](README.md).

## 1. Quick Task Routing

| Goal                                                | Command / Entry Point                                                                                                                                       | Example                                                                                                                      |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Install package                                     | `pip install oteam-ofold` or `pip install -e .`                                                                                                             | [`pyproject.toml`](pyproject.toml)                                                                                           |
| Check environment and assets                        | `ofold doctor`                                                                                                                                              | —                                                                                                                            |
| Download model / CCD / search databases             | `ofold download --model medium` (`--model high`, `--model high-constraint`, `--ccd`, `--databases`, `--all`)                                                | —                                                                                                                            |
| Predict structure or protein FASTA                  | `ofold pred -i input.cif -m medium -o ./output`                                                                                                             | [`examples/data/tripeptide.pdb`](examples/data/tripeptide.pdb)                                                               |
| Predict mixed protein/RNA/DNA/ligand/complex recipe | `ofold pred -i case.json -m high -o ./output`                                                                                                               | [`examples/complex.json`](examples/complex.json), [`examples/modified_protein.json`](examples/modified_protein.json)         |
| Prepare a native template artifact                  | `ofold template -t template.cif --target target.cif -o templates.safetensors`                                                                               | [`ofold/templates/README.md`](ofold/templates/README.md)                                                                     |
| Offline / air-gapped prediction                     | Pass `--no-search`; set `OFOLD_CCD_ARTIFACT=/path/components.safetensors` if no local CCD cache                                                             | [`examples/README.md`](examples/README.md)                                                                                   |
| Distance/interface restraints (TFG guidance)        | `--constraints file.json` or manifest `"constraints"`                                                                                                       | [`examples/constraints.json`](examples/constraints.json)                                                                     |
| Learned trunk `SITE`/`CONTACT` conditioning         | Interaction-enabled checkpoint (`model.json`: `interactions.enabled: true`) + `--interaction-constraints file.json` or manifest `"interaction_constraints"` | [`examples/interaction_constraints.json`](examples/interaction_constraints.json), [`examples/abag.json`](examples/abag.json) |
| Predict antibody–antigen (`Ab–Ag`) complex          | `ofold pred -i examples/abag.json -m high-constraint -o ./output -s 101 102 103 --num-samples 5`                                                            | [`examples/abag.json`](examples/abag.json)                                                                                   |
| Predict cyclic peptide or covalent benchmark bundle | `ofold pred -i examples/head_to_side_cyclic_peptide/5o45.json -m high -o ./output --no-search`                                                              | [`examples/README.md`](examples/README.md#benchmark-target-bundles-examplesmodality)                                         |
| Batch prediction                                    | JSONL manifest with `ofold pred -i cases.jsonl -m high -o ./output`                                                                                         | Section 3                                                                                                                    |
| Offline evaluation against truth structures         | `ofold eval --eval.predictions ./output --data.val cases.jsonl --eval.metrics lddt,tm_score,rmsd,dockq --eval.output ./eval.json`                           | [`ofold/runners/README.md`](ofold/runners/README.md)                                                                         |
| Python API                                          | `from ofold import pipeline; folder = pipeline(model="valhalla-technology/ofold-medium")`                                                                   | Section 6                                                                                                                    |

## 2. Environment, Cache, and Search Defaults

- **Python**: `>= 3.12`; PyTorch `>= 2.8` (see [`pyproject.toml`](pyproject.toml)).
- **Distribution vs import**: the PyPI distribution name is `oteam-ofold`, while the import package and CLI remain `ofold`.
- **Inference precision**: released checkpoints load in their saved precision by default (`float32`); override explicitly with `-d`/`--dtype` or `pipeline(..., dtype=...)` (pass a `torch.dtype`, not a string) if needed.
- **Model references (`-m` / `model=`)**:
  - Aliases: `medium` → `valhalla-technology/ofold-medium`, `high` → `valhalla-technology/ofold-high`, `high-constraint` → `valhalla-technology/ofold-high-constraint`.
  - Also accepts a Hugging Face `namespace/name` repo or a local repository directory containing `model.json`, `processor.json`, and `model.safetensors` (or sharded weights plus index).
  - Unified cache root: `~/.cache/ofold` (override `OFOLD_CACHE_DIR`); models live under `models/`.
- **CCD**:
  - Resolution order: `OFOLD_CCD_ARTIFACT` → `./ccd/components.safetensors` → `~/.cache/ofold/ccd/components.safetensors` → auto-build from wwPDB CCD.
  - Disable auto-build with `OFOLD_CCD_AUTO_BUILD=0`.
  - SMILES ligands are parsed locally with RDKit (including chirality and E/Z stereochemistry) and need no CCD code.
- **Automatic MSA and template search**:
  - Enabled by default in `ofold pred` and `Runner` (not in low-level `ofold.pipeline` / `folder(...)`); explicit manifest `"msa"`/`"templates"` and `--msa-index`/`--msa-root` take precedence.
  - Protein MSAs use the ColabFold MMseqs2 HTTP service; RNA/DNA MSAs use local HMMER tools; templates use `hmmsearch` against PDB SEQRES plus `kalign`.
  - Default search artifacts: `~/.cache/ofold/search`; databases: `~/.cache/ofold/databases` (both honor `OFOLD_CACHE_DIR`; override with `OFOLD_SEARCH_CACHE` / `OFOLD_SEARCH_DATABASE` or CLI flags).
  - Pass `--no-search` (or `--no-msa-search` / `--no-template-search`) on air-gapped hosts or smoke tests.
- **Resume**:
  - `ofold pred` and `ofold infer` write per-seed progress under `OUTPUT/progress/<case-index>/<seed>.json` and reuse only verified outputs whose signature and SHA-256 hashes match.
  - Pass `--no-resume` to recompute every requested case and seed.

## 3. Native JSON / JSONL Input Contract

`ofold pred`, `infer`, `train`, and `eval` share `ofold.runners.dataset.resolve_records`:

1. Single-case `.json`: one JSON object.
2. Multi-case `.json`: nonempty JSON array of objects.
3. `.jsonl`: one object or bare structure/FASTA path per line; blank lines and `#` comments are ignored. Relative paths resolve against the manifest file's parent directory.

### Allowed Native Record Keys

Unknown keys raise `ValueError`; do not invent fields. Each record must contain **either** `structure` **or** `entities` (mutually exclusive).

| Key                       | Type                                | Notes                                                                                                                                                                                                                                                                  |
| ------------------------- | ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `name`                    | `str`                               | Optional unique case id.                                                                                                                                                                                                                                               |
| `structure`               | `str`                               | `.safetensors`, `.cif`/`.mmcif` (`.gz`), `.pdb` (`.gz`), or protein FASTA. Cannot combine with `entities`, `bonds`, or `token_bonds`.                                                                                                                                  |
| `entities`                | `list[object]`                      | Nonempty rows; each has `id` (`"A"` or copy list `["A","B"]`) and exactly one of `protein`, `rna`, `dna`, `smiles`, or `ccd`.                                                                                                                                          |
| `bonds`                   | `list[object]`                      | Requires `entities`. Endpoints use 0-based `[instance, component_index, atom]`; optional `order` and `leaving`.                                                                                                                                                        |
| `token_bonds`             | `list[object]`                      | Requires `entities`. Cyclic or residue-/atom-addressed links using `[instance, component]` or `[instance, component, atom]`; optional `order` (`1`–`4`, default `1`) and `leaving`. Also sets symmetric `OFoldInput.token_bonds` entries (including `L = 2` closures). |
| `msa`                     | `str` or `{"path", "entity_id"}`    | Explicit alignment evidence; overrides indexed/searched MSA.                                                                                                                                                                                                           |
| `templates`               | `str`                               | Native template `.safetensors` artifact.                                                                                                                                                                                                                               |
| `constraints`             | `str` or object/list                | Native TFG distance/interface restraints, merged with CLI `--constraints`.                                                                                                                                                                                             |
| `interaction_constraints` | `str` or object                     | Trunk `SITE`/`CONTACT` conditioning, merged with CLI `--interaction-constraints`.                                                                                                                                                                                      |
| `target`                  | `str` or `{"path", "instance_ids"}` | Truth structure for `train`/`eval`; not used by `pred`/`infer`.                                                                                                                                                                                                        |

Entity rules:

- `protein`/`rna`/`dna` values are one-letter sequences or lists of CCD component ids. Optional zero-based `modifications: [{"position": 2, "ccd": "MSE"}]` replaces a base residue.
- `smiles` is a single SMILES string.
- `ccd` is one CCD component id string (for example `"ZN"`), not a list.
- `bonds` example: `{"first": ["A", 0, "SG"], "second": ["B", 0, "SG"], "order": 1, "leaving": [["HG"], ["HG"]]}`.
- `token_bonds` example: `{"first": ["A", 0], "second": ["A", 3]}` closes a standard peptide head-to-tail; non-standard/modified residue endpoints require `[instance, component, atom]` (e.g. `["A", 2, "CE"]`).

### External Dialects

AlphaFold 3, Protenix, Mol-1, OpenDDE JSON (`"sequences": [...]`) and Boltz YAML inputs are accepted standalone or as manifest rows. Modification positions are converted from external 1-based indexing to OFold's 0-based `position`; explicit/precomputed MSAs are loaded; `constraint.contact` becomes native `constraints`. Unsupported fields (`constraint.pocket`, glycans, unrepresentable covalent links) raise explicit errors.

## 4. Native 0-Based Addressing and Constraint Systems

Every native OFold construct uses **0-based component indices** and explicit physical chain `instance` names (`"A"`, `"B"`, `"L"`). Never use 1-based residue numbers or external `left`/`right` keys.

### Two Separate Constraint Systems

1. **`constraints` / `--constraints`** — existing training-free guidance distance/interface restraints applied during diffusion sampling.
2. **`interaction_constraints` / `--interaction-constraints`** — learned Pairformer trunk `SITE`/`CONTACT` conditioning (`<= 4.5 Å` heavy-atom minimum distance), requiring a checkpoint with `interactions.enabled: true` in `model.json` (for example the `high-constraint` alias / `valhalla-technology/ofold-high-constraint`). Non-empty interaction constraints on a model without `interactions` configuration raise an explicit error.

### `interaction_constraints` Rules

JSON has optional `sites` and `contacts` arrays (`schema_version` is always `1` internally):

- `sites` entry: `{"source": ..., "partner": "B"}`. `source` and `partner` must resolve to **distinct physical chain copies**.
  - Polymer `SITE`: whole residue `["A", 3]`, `{"instance": "A", "component": 3}`, or `{"instance": "A", "components": [2, 3, 4]}`; omit `atom`, including for per-atom modified residues such as `MSE`.
  - Non-polymer ligand `SITE`: named heavy atom `["L", 0, "O1"]` or `{"instance": "L", "component": 0, "atom": "O1"}`.
- `contacts` entry: `{"first": ..., "second": ...}` resolving to two **distinct single tokens** (inter- or intra-chain).
  - Standard single-token residues omit `atom` (`["A", 3]`); multi-atom ligands and per-atom modified residues require `atom` (`["L", 0, "O1"]`, `["M", 2, "SE"]`).
- When constraints are supplied, each candidate writes `<seed>-<sample>.interaction_constraints.json` and records `interaction_constraint_path` in `predictions.jsonl`.

### Antibody–Antigen (`Ab–Ag`) Best-Practice Recommendation

- **Prefer `interaction_constraints` for `Ab–Ag` modeling** when epitope, CDR paratope, or residue-pair contact evidence is available: for antibody–antigen targets (Fab/scFv/mAb `H + L + Ag` or VHH nanobody + `Ag`), use `high-constraint` (`valhalla-technology/ofold-high-constraint`) with `interaction_constraints` rather than an unconstrained model.
- **Prefer fused single-record JSON/JSONL inputs**: fuse `"entities"` and inline `"interaction_constraints"` in the same record (as in [`examples/abag.json`](examples/abag.json), PDB `9Q1L`) so `ofold pred -i examples/abag.json -m high-constraint` applies constraints directly without a separate `--interaction-constraints` file. If only antigen epitope mapping is known, supply unilateral epitope `sites` (`source` on antigen `"A"` → `partner` `"H"` / `"L"`) with no `contacts`.
- **Multi-seed sampling & constraint-first ranking**: run multiple seeds (for example `-s 101 102 103 --num-samples 5`). In three-chain Fab–antigen complexes (`H + L + A`), the large `H–L` dimer can dominate global `ipTM` / `ranking_score`; select Top-1 by `<seed>-<sample>.interaction_constraints.json` `summary.overall.satisfaction_rate` (or `evaluate_interaction_constraints(...)`) first, then `ranking_score`.

## 5. Outputs, Confidence, and Exit Codes

```text
output/
├── predictions.jsonl
├── inference-failures.jsonl
├── progress/<case-index>/<seed>.json
└── structures/<6-digit-case-index>/
    ├── <seed>-<sample>.cif
    ├── <seed>-<sample>.confidence.json
    ├── <seed>-<sample>.matrices.npz                  # optional
    ├── <seed>-<sample>.constraints.json               # when --constraints supplied
    └── <seed>-<sample>.interaction_constraints.json   # when interaction_constraints supplied
```

- Select Top-1 per case from `predictions.jsonl` where `"rank": 1` (or highest `ranking_score`).
- `confidence.json` includes top-level `scores` (`{value, unit, preferred}` per score), `metrics`, `chain_confidence`, `chain_pair_confidence`, optional `rank`/`ranking_score`, and optional `matrices` metadata. Compact by default; `--save-full-confidence` and matrix flags add data/`.npz` bundles.
- `ranking_score = 0.8 * ipTM + 0.2 * pTM - 100 * has_clash` (interface term omitted/zero for monomers); higher is better. `mean_plddt` uses 0–100; `gpde` is Å (lower better).
- `ofold pred` exit codes: `0` all succeeded (or `--partial-success-exit-zero`), `1` runtime/all-failed, `2` input/configuration error, `3` partial success under `--allow-incomplete`.

## 6. Python API Recipes

Note: `pipeline(...)` defaults to `device="cpu"`, and `folder(...)` runs without automatic MSA/template search (pass `msa=` / `templates=` explicitly, or use `ofold pred` / `Runner` for automatic search):

```python
import torch
from ofold import pipeline
from ofold.io import write_structure
from ofold.pipelines.input import resolve_structure_input

device = "cuda" if torch.cuda.is_available() else "cpu"
folder = pipeline(model="valhalla-technology/ofold-high", device=device)
recipe = {
    "entities": [
        {"id": "A", "protein": "GSHCKNPAGSHCKNPAGSHCKNPAGS"},
        {"id": "B", "protein": "AGCKHSPGNCKHSPAGCKNHSPAGCKHS"},
    ]
}
structure, definitions = resolve_structure_input(recipe)
result = folder(structure, num_samples=5, seed=1016)
best = result.best_by("ranking_score")
write_structure(best.structure, "best.cif", definitions=definitions)
```

With an interaction-enabled checkpoint (`valhalla-technology/ofold-high-constraint`):

```python
from ofold.model import evaluate_interaction_constraints

ic_folder = pipeline(model="valhalla-technology/ofold-high-constraint", device=device)
result = ic_folder(
    structure,
    interaction_constraints="examples/interaction_constraints.json",
    num_samples=5,
    seed=1016,
)
best = result.best_by("ranking_score")
report = evaluate_interaction_constraints(best.structure, "examples/interaction_constraints.json")
print(report.summary)
```

For cyclic peptides or residue-/atom-addressed covalent links, pass `token_bonds=` to `resolve_structure_input(...)`, `folder(...)`/`folder.prepare(...)`, or `processor.prepare_input(...)` (e.g. `token_bonds=[{"first": ["A", 0], "second": ["A", 3]}]`).

## 7. Repository Map and Contributor Checks

- `ofold/cli.py`: unified CLI (`pred`, `template`, `download`, `doctor`, `infer`, `train`, `eval`).
- `ofold/model/`: model/processor/pipeline config, trunk interaction conditioning (`interactions.py`), checkpoint conversion (`convert.py`).
- `ofold/pipelines/`: pipeline orchestration, recipe/FASTA resolution, TFG constraints, and cyclic token bonds.
- `ofold/runners/`: `Runner`, manifest/dataset loaders, external format adapters, resume, inference exports, evaluation.
- `ofold/search/`, `ofold/msa/`, `ofold/templates/`: automatic search and template preparation.
- `ofold/chemistry/`, `ofold/io/`, `ofold/data/`, `ofold/metrics/`, `ofold/results/`: chemistry/CCD, I/O, molecular data, metrics, scoring.

Development checks:

```shell
pre-commit run --all-files
pytest -q
```

Targeted tests while iterating: `pytest -q --no-cov tests/model/test_interactions.py tests/test_examples.py tests/runners/test_dataset.py tests/runners/test_resume.py`.
Key style settings: black/isort line length 120, flake8, mypy (`ofold`), codespell.
