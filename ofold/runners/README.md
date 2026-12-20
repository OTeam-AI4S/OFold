# Runners

Train, evaluate, and run OFold pipeline inference from one `RunnerConfig` with `ofold train`, `ofold eval`, and `ofold infer`.

For one-command structure prediction without a Runner YAML, use `ofold pred -i INPUT -m MODEL -o OUTPUT`:

```bash
ofold pred -i input.cif -m ./ofold-medium -o ./output
```

It loads a model alias (`medium`/`high`), a local repository, or a Hugging Face Hub repository id (for example
`oteam/ofold-medium`) and publishes the same `structures/`, `predictions.jsonl`, and `inference-failures.jsonl` layout
as `ofold infer`.
Use `ofold download --model medium` / `--model high` to populate the unified `~/.cache/ofold/models` cache, and
`ofold doctor` to check the local environment, model, CCD, search tools, databases, and MSA service.

## Usage

Launch training, evaluation, or inference directly from a YAML configuration and dotted CLI overrides:

```bash
ofold train -c train.yaml --steps 1000 --optim.lr 1e-4
ofold eval -c train.yaml --checkpoint ./work_dir/latest.pt --eval.metrics lddt,tm_score,rmsd --eval.output ./eval.json
ofold infer --infer.pipeline ./ofold-medium --data.infer cases.json --infer.output ./predictions
ofold eval --eval.predictions ./predictions --data.val cases.json --eval.metrics lddt,tm_score,rmsd,dockq
```

Launch any command under `torchrun` for multi-GPU data-parallel training, distributed evaluation, or inference sharding.

OFold uses the shared, rigidly aligned EDM coordinate error over resolved atoms.

## Data Preparation

Processors expose three data operations:

- `prepare_input(structure, ...)` returns features and their preparation context.
- `prepare_target(truth, prepared=input, ...)` aligns supervision to that same layout.
- `prepare(structure, target=truth, ...)` combines the two and returns an ordinary `(input, target)` pair.

Without an explicit target, the second result is `None`.
Training and labelled validation use the same operations; no preparation method infers a train/eval mode.
Batches must have compatible template counts.
Training uses an independent manifest truth when one is supplied, otherwise the source structure is truth.

Input features and supervision remain separate.
The objective constructs noisy model inputs without changing the prepared features.

The automatic cropper is added only to training splits; other scientific options and random generators remain explicit.
Validation evaluates the same objective without a parameter update.
Use a pipeline for full structure prediction or generation.

## Automatic MSA and Template Search

At the CLI and Runner boundary, missing MSA pools and structural templates are searched automatically for protein,
RNA and DNA chains. Explicit evidence takes precedence: manifest `msa`/`templates`, indexed MSAs, and caller-supplied
pools or templates are used unchanged, and search fills only the remaining entities. Low-level `InferenceDataset` and
`StructureRecord.load_input` keep search opt-in via `search=True` or a `SearchConfig`/mapping (`search=None` disables
it).

In a Runner YAML, configure search under `search`:

```yaml
search:
  enabled: true
  msa: true
  templates: true
  cache_dir: ~/.cache/ofold/search
  database_dir: ~/.cache/ofold/databases
  nucleic:
    dna_databases: [dna_database.fasta]
  protein:
    email: user@example.org
  template:
    seqres_database: pdb_seqres_20261001.fasta
    max_templates: 4
```

`ofold pred` accepts the corresponding switches: `--no-search`, `--no-msa-search`, `--no-template-search`,
`--search-cache-dir`, `--search-database-dir`, repeatable `--dna-database`, `--seqres-database`, `--search-email`,
and `--search-max-templates`. The cache and database directory defaults honor `OFOLD_SEARCH_CACHE` and
`OFOLD_SEARCH_DATABASE`.

Protein MSA search uses the ColabFold MMseqs2 HTTP service. RNA/DNA MSA search uses local `nhmmer`/`hmmbuild`/
`hmmalign` and the configured RNA databases (or explicit DNA databases). Template search uses `hmmsearch`/`hmmbuild`/
`kalign`, the PDB SEQRES database, and downloaded or locally cached mmCIF templates. Missing tools, databases or
services raise structured search errors. Automatic template search is skipped when neither the model nor the processor
consumes templates; explicit template evidence is still rejected when the model is configured without templates.
See the [search guide](../search/README.md) for sources, caching and tool requirements.

## Sequences and ligands

A protein FASTA file (`.fa`, `.faa`, `.fasta`, `.seq`) describes one complex. Each record names one chain.
For mixed inputs, save the following recipe as `complex.json`.

```json
{
  "name": "complex",
  "entities": [
    { "id": ["A", "B"], "protein": "GAKG" },
    { "id": "R", "rna": "AGCU" },
    { "id": "D", "dna": "AGCT" },
    { "id": "L", "smiles": "C[C@H](O)F" },
    { "id": "Z", "ccd": "ZN" }
  ]
}
```

Each row defines one entity. A list of chain IDs creates copies. The loader assigns unused component IDs to SMILES ligands.
Polymer values may also be lists of CCD component IDs (`{"protein": ["ALA", "MSE", "GLY"]}`), and polymer rows accept
zero-based site modifications (`{"protein": "MG", "modifications": [{"position": 1, "ccd": "MSE"}]}`).
To declare covalent links, add `bonds` beside `entities`. Each bond names `first` and `second` as `[chain, zero-based component index, atom name]`.
Optional `order` and `leaving` specify the bond order and the two lists of leaving atoms.
For cyclic peptides and residue- or atom-addressed links, add `token_bonds` beside `entities`. Standard single-token polymer residues with one open verified backbone port accept `[chain, zero-based component index]` (or `[chain, index, atom name]`); non-standard or atomized residues require `[chain, index, atom name]` (omitting the atom name raises `InvalidRequestError`). Optional `order` (`1`–`4`, omitted or `null` defaults to `1`) and `leaving` (omitted or `null` defaults to `[[], []]`) behave as in `bonds`, deriving leaving atoms via Rule L when omitted and marking symmetric `1` entries in `OFoldInput.token_bonds` (including `L = 2` closures while linear adjacent junctions stay `0`).
Use a separate `target` structure when scoring sequence or recipe inputs.

The OFold pipeline accepts a protein sequence, FASTA path, typed polymer sequences, a `Recipe` or the `entities`, `bonds` and `token_bonds` mapping.
For direct mmCIF export, retain the definitions returned by `resolve_structure_input` and pass them to `write_structure`.
Runner exports do this automatically.

## Structure manifests

Training, evaluation and inference accept the same JSON array or JSON-lines manifest. A JSON-lines file can also contain plain structure paths, blank lines and comments starting with `#`.
Each record specifies either `structure` or `entities`. Manifest records that specify `bonds` or `token_bonds` must also specify `entities`. Paths are relative to the manifest. An optional unique `name` identifies the case in exports and reports.
If omitted, the name comes from the input filename. Repeated names derived from paths receive numeric suffixes.

```jsonl
{"name": "1abc", "structure": "structures/1abc.cif.gz", "msa": {"path": "msa/1abc_A.a3m", "entity_id": "A"}}
{"structure": "structures/input.pdb", "target": "targets/truth.cif", "templates": "templates/input.safetensors"}
{"structure": "contexts/ligand_site.safetensors", "target": {"path": "targets/ligand_complex.safetensors", "instance_ids": ["L"]}}
```

The `msa` field accepts a native MSA collection, an A3M or aligned FASTA path for a single matching entity, or an object with `path` and `entity_id`.
The named entity's pools apply to all its instances. An explicit MSA takes precedence over the split index.
The optional `templates` field points to a native template artifact.
An optional `constraints` field accepts a native constraint JSON path/inline object and is combined with the CLI
`--constraints` file.
An optional `interaction_constraints` field accepts a native trunk `SITE`/`CONTACT` JSON path or inline object and is
combined with the CLI `--interaction-constraints` file (requires a model repository with `interactions.enabled: true`).
External Protenix/Mol-1/OpenDDE/AF3 JSON and Boltz YAML inputs are also accepted; supported fields such as precomputed
MSA directories and `constraint.contact` are converted, while unsupported fields (`constraint.pocket`, glycans,
unsupported covalent links/modifications) raise explicit errors.

Use `target` for independent supervision, either as a path or as an object with `path` and optional `instance_ids`.
Inputs and targets are matched by instance name, component ordinal and atom name. Missing atoms remain unobserved.
Input chemistry and conditioning come from the input record. Inference never loads `target`.

Structure and target paths accept native artifacts (`.safetensors`), mmCIF (`.cif`, `.mmcif`) and PDB (`.pdb`). Both text formats support gzip compression.
A directory or glob selects matching native artifacts when available and matching mmCIF, PDB and protein FASTA files otherwise.
Use an explicit manifest to mix formats or select structure files from a directory that contains auxiliary CIF files.
The Dataset reads mmCIF and PDB on demand with the strict `read_structure` defaults and uses the configured CCD library.
Set `assembly` on a split to select a biological assembly for its mmCIF and PDB inputs and targets.
Omit it to use the deposited instances.
Native artifacts use their stored instances.
The following example uses assembly 1 for a sequence-indexed mmCIF corpus.

```yaml
data:
  train:
    source: structures/
    assembly: "1"
    msa_index: sequence_to_directory.json
    msa_root: msa/
```

The index maps each instance's query sequence to its directory under `msa_root`, in the indexed layout (`pairing.a3m` and `non_pairing.a3m` per directory; see `ofold.msa.IndexedMsaLoader`).
The Dataset passes the pools by instance to the Processor, which pairs them after its crop.
It does not infer sidecars from structure filenames.

## Weighted Training Views

Weighted training views use a separate JSON-lines index whose rows identify source records by structure path rather than by mutable list position:

```json
{"structure": "structures/1abc.safetensors", "sample_type": "chain", "instance_ids": ["A"], "weight": 2.0}
{"structure": "structures/2xyz.safetensors", "sample_type": "interface", "instance_ids": ["A", "B"], "weight": 1.0}
```

Relative paths are resolved from the sampling index.
Configure it with `data.train.sampling.index`; optional `num_epoch_samples` and `replacement` select the global draw count and weighted-replacement policy.
Chain IDs restrict the eligible crop anchors.
An interface row requires a resolved contact between exactly the two named instances; it never substitutes another interface.
Chain and interface rows require a cropper passed to the Runner.

## Evaluation, Fold Inference, and Export

`Runner.evaluate()` and `ofold eval` evaluate validation or test splits (`evaluate_splits`, or any non-`train`/non-`infer` split).
Reusing a training YAML with `ofold eval` automatically disables `data.train` construction and parameter updates.

Choose a single repository with `model.pretrained` or `infer.pipeline`; both accept a local directory or a Hugging Face Hub repository id. If you set both, their references must agree.
A declared `model.architecture` must match the saved model.
The `eval.objective` setting controls loss computation. For standalone evaluation with online predictions, `infer.dtype` applies to the model and processor even when computing loss.
When inference shares a training model, the weights keep their training dtype and `infer.dtype` applies to the inference processor.
Offline evaluation uses only the predictions and references and does not restore model checkpoints.
Regional compilation uses the model's declared compilation regions and works independently of gradient checkpointing.

Online metrics and structure-supervised objectives use the same records. When a structure file is supplied without `target`, both use that structure as truth.
Offline scoring reads only the selected cases and their exported predictions.
Match predictions by `case_id` in `predictions.jsonl`. For a directory without a manifest, name each prediction file after its case ID.
A single prediction file can score a single case.

For ligand metrics, each candidate lists its reference `ligands`, component IDs, scores and the predicted instance assigned to each pose metric.
The aggregate is the mean of finite scores for each metric, including matched ions.
A different component ID can match a single-component ligand when complete chemical graphs and stereochemistry establish equivalence.

When `eval.metrics` is configured (such as `lddt`, `lddt_anchor`, `lddt_ca`, `rmsd`, `rmsd_anchor`, `rmsd_ca`, `tm_score`, `gdt_ts`, `interchain_lddt`, `dockq`, `ligand_rmsd`, `lddt_pli`, `lddt_lp`, or `sequence_recovery`), both `Runner.evaluate()` and `ofold train` periodic/epoch evaluations (`evaluation.interval`, `evaluation.steps`, or epoch boundaries) score candidate predictions against each case's reference structure alongside the built-in objective loss — preferring `self.ema` weights over `self.model` when EMA is attached — or evaluate saved inference outputs offline through `eval.predictions` and write structured reports to `eval.output`.

`Runner.infer()` executes the configured OFold pipeline over `data.infer` (or `infer_splits`), reusing DanLing's device placement, precision autocast, regional compilation, and distributed case sharding.
When `infer.output` is set, structure predictions are written under `structures/` and `predictions.jsonl` / `inference-failures.jsonl` are published atomically.
The run's `manifest.json` records the package version and `inference_backend` for the current invocation.
`precision` is the autocast setting and `dtype` is the explicit inference dtype.
Structure evaluation records its own environment under `score_backend`. Online evaluation also records `inference_backend`.
The backend setting records the request. Individual operators may use different implementations.
Inference resumes automatically from verified per-case state under `progress/cases/` and skips completed seeds whose
signature and output hashes match; set `infer.resume: false` (or `--no-resume` on `ofold pred`) to recompute all seeds.
Each candidate writes a compact confidence JSON by default; full metric arrays, PAE/PDE/contact-probability matrices,
and constraint reports are opt-in or written when constraints are supplied. `--save-top-k` and `--rank-by` select and
order exported candidates. Exit code `3` reports partial success under `--allow-incomplete` unless
`--partial-success-exit-zero` is set.
Save native inputs with `definitions=` to retain custom components.
If a required definition is unavailable, export raises `write_definition_missing`. With `allow_incomplete`, the runner records the failed candidate in `inference-failures.jsonl` and continues.
A saved candidate reports unencodable facts in `write_losses` by `family`, `item` and `count`.
For example, an isotope may be lost, or standard component tables may need private stereo records to recover the configuration.
Online scoring and export keep every valid structure, even without confidence scores.
Ranking uses one finite score with matching direction, unit and scope across every sample and seed of a case.
Folds prefer `ranking_score`, then monomer pTM with clash penalty, then `confidence_score`, `ptm`, `plddt` or `mean_plddt`.
A lone structure is evaluated directly. When multiple candidates have no comparable score, the report leaves `top1` null for each metric and retains every candidate and the per-metric `best`.
Scores with `preferred="lower"` are negated in the manifest so that higher ranking scores always rank first. The original prediction retains the reported value.
If multiple `infer_splits` are configured, each writes under its own `split-<name>/` directory inside `infer.output`.
Use that directory as `eval.predictions` to evaluate a saved split.
For distributed streaming, consume the iterator to completion on every rank to publish the manifests.

Runner checkpoints retain training state.
Export the trained Model and its processor as a native repository with `save_model` to distribute weights or reload a standalone pipeline; see the [`Runner`][ofold.runners.runner.Runner] reference.

[ofold.runners.runner.Runner]: https://ofold.valtech.ai/runners/runner/#ofold.runners.runner.Runner
