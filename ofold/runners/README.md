# Runners

Train, evaluate, and run OFold pipeline inference from one `RunnerConfig` with `ofold train`, `ofold eval`, and `ofold infer`.

For one-command structure prediction without a Runner YAML, use `ofold pred -i INPUT -m MODEL -o OUTPUT`:

```bash
ofold pred -i input.cif -m ./ofold-medium -o ./output
```

It loads a model alias (`medium`/`high`), a local repository, or a Hugging Face Hub repository id (for example
`valhalla-technology/ofold-medium`) and publishes the same `structures/`, `predictions.jsonl`, and `inference-failures.jsonl` layout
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

The training objective combines rigidly aligned, atom-weighted EDM coordinate error, smooth lDDT, bond-length
error, distogram cross-entropy, and pLDDT, PDE, PAE and resolved confidence losses. It reports the raw value and
valid-structure coverage of each term. A structure without eligible labels contributes zero to that term; terms
are reduced over the structure batch. The `objective` mapping sets their weights and the resolution bounds for
confidence supervision. Confidence supervision excludes unknown resolution by default; enable it explicitly with
`include_unknown_resolution: true` when appropriate for your data.

## Minimal training example

From the repository root, run a single CPU update and export a tiny randomly initialized model:

```bash
ofold train -c examples/mini-train.yaml
```

The example reads `examples/data/tripeptide.pdb`, disables MSA and template search, and writes the model and
processor to `runs/mini-train/model`. A local CCD is required; if none is cached, the first structure read may
build it from wwPDB. Set `OFOLD_CCD_ARTIFACT` to a local CCD artifact and `OFOLD_CCD_AUTO_BUILD=0` for offline use.
Change `data.train.source` to a structure directory or a JSON/JSONL manifest to use your own structures.
A structure used for training must have resolved coordinates; a sequence alone needs a separate target structure.

To load the exported model and generate a prediction using the same local input:

```bash
ofold pred -i examples/data/tripeptide.pdb -m runs/mini-train/model \
  -o runs/mini-train/predictions --no-search --num-samples 1 --num-sampling-steps 2
```

The tiny network, one structure and one step exercise the training path, not a meaningful pretraining run.
The bundled tripeptide has no valid off-diagonal distogram target pairs; a single structure cannot provide
every type of supervision or establish model quality. The example permits
confidence supervision without resolution metadata (`objective.include_unknown_resolution: true`) because the
bundled PDB has no resolution annotation. Its bond loss weight is a starting choice for this demonstration,
not a validated training recommendation. For real
training use separate training and validation sets, a representative dataset, and a resource-appropriate model.

`crop` applies only to training splits. Set `type: mixture` and specify nonnegative `continuous`, `spatial`,
and `interface` probabilities (normalized to sum to one), or set `type` to one of those individual strategies.
`max_tokens` caps the crop while preserving whole component groups. Interface crops fall back to spatial crops
when no fitting interface contact is available. Omit `crop` to leave structures uncropped.

The example disables checkpoints for brevity. `model_output` exports the online model and Processor for inference;
it is separate from a training checkpoint and cannot be used to resume optimizer state. Configure checkpoints
for a longer run. Do not point `model_output` at an existing model directory that you need to retain.

## Mini pretraining configuration

[`examples/mini-pretrain.yaml`](../../examples/mini-pretrain.yaml) trains a 252M-parameter model from
scratch with DDP and BF16. Set the training and FoldBench paths before launching from the repository root.

```bash
torchrun --standalone --nproc-per-node=8 -m ofold train -c examples/mini-pretrain.yaml \
  --data.train.source data/train.jsonl \
  --data.foldbench.source data/foldbench/v1.0/cases.json \
  --data.foldbench.sequences data/foldbench/v1.0/sequences.json
```

Each rank trains on one structure, up to 1,024 tokens and 64 diffusion samples in chunks of four.
One observed conformation supplies all labels after equivalent-chain and atom matching. Include MSA
evidence in the training manifest or configure the MSA index. Each update draws 1–4 trunk passes.
Each pass retains the query and samples a total of up to 16,384 MSA rows. A separate 20-step rollout
provides the confidence labels, including PAE.

Pairformer pair blocks 5–16 and diffusion token blocks 5–8 use 64 routed experts (top 7) and one shared
expert. Muon updates hidden matrices and AdamW handles the remaining parameters. The learning rate warms
up to 0.001 over 2,000 steps and stays constant through step 20,000. EMA decay is 0.999.

Every 1,000 steps the runner scores EMA weights on all FoldBench v1.0 cases with seed 1, one sample and
five diffusion steps. Put [`suite.json`](../benchmarks/README.md) beside `cases.json`.
The manifest supplies case names and MSAs.
`sequences.json` is a list of Protenix records keyed by `name` with `sequences`, chain IDs, modifications
and CCD ligand IDs. Only scoring uses the reference structures. Mini evaluation omits templates.

DanLing keeps each scheduled checkpoint and marks the highest `foldbench/composite_lddt` as best.
Each scored target contributes one Top-1 value, using lDDT for monomers, interface lDDT for polymer
interfaces and lDDT-PLI for protein–ligand targets. Check coverage and task scores in
`foldbench/step-<step>.json`. This reduced sampling budget is for model selection.
`model_output` exports final online weights separately.

## Interaction-conditioned training

For a model with learned interaction conditioning enabled, `sample_interactions: true` samples training
`SITE` and `CONTACT` conditions from the input structure. The option defaults to `false` and requires
`model.interactions.enabled: true` when constructing a fresh model:

```yaml
model:
  architecture: ofold
  interactions:
    enabled: true
sample_interactions: true
```

Sampling applies to training splits only. An explicit manifest `interaction_constraints` value takes priority
for that example, including an empty value, which disables automatic sampling for that example; validation does not automatically sample conditions, but can use explicit constraints. Sampling
with an independent target is not currently supported. A nonempty interaction supervision set is also rejected
when its target is independent or when chain or atom alignment has multiple candidates. These restrictions
avoid assigning interaction labels to an ambiguous permutation.

## Reproducibility on GPU

Setting `seed` alone does not guarantee bitwise-identical GPU training. To request deterministic PyTorch
algorithms, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting the process and call
`torch.use_deterministic_algorithms(True)` from Python before CUDA operations. The Python setting applies to the
process in which it is set; it is not a command-line option for `ofold train`. Deterministic mode can reject
operations without a deterministic implementation and can affect performance. Validate repeatability for your
own workload, hardware, library versions and distributed configuration.

## Current training limits

Training matches a detached confidence rollout to equivalent chains and local symmetric atoms before building
coordinate supervision. For every chain group, the same deterministic anchor-based procedure fits candidate
frames and solves a one-to-one chain assignment with the Hungarian algorithm. It then scores the resulting
assignments after rigid alignment; local atom groups are matched greedily. This approximate staged search does
not guarantee a global optimum across chain and atom permutations.

Matching requires at least three commonly observed, non-collinear rollout atoms when comparing alternatives.
For each movable destination chain, the common mask includes only atoms observed in every candidate source
copy. If that intersection is empty, the chain's source cannot be distinguished by those atoms; deterministic
tie-breaking selects an assignment without identifying its true source. This ambiguity is not currently
reported per sample, so missing observations can reduce effective chain-supervision coverage. Local atom
symmetry searches are limited to 256 mappings; exceeding that search limit raises an error.

The matcher checks candidate permutations against the molecular graph and stereochemistry. It does not enumerate
local atom symmetries for components with incomplete topology, heavy-atom or hydrogen definitions; candidates
that depend on uncertain chemistry are excluded. Known cross-instance bonds are checked for each candidate,
but chain assignments are restricted to permutations generated by individually verified swaps. Legal cycles
outside those swap-generated components and coupled permutations that require individually invalid swaps are
not searched, even if the combined permutation would be valid.
The Runner warns about these limitations. Chain groups with incomplete instance connections or external bonds are
rejected.

An independent target structure must provide a complete atom bijection and a provably matching chemical graph.
Independent targets with directed or external bonds, grouped stereochemistry, stereobonds, or uncertain
stereocentres are currently rejected by this alignment path.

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
Inference from a saved model records each completed seed in `progress/<case-index>/<seed>.json`.
The runner verifies the model, inputs, settings and output files before reuse. Legacy per-case files are ignored.
All requested candidates share a ranking metric. Top-K retains the scores of pruned candidates and reruns
a seed if one of its discarded outputs is needed again. Set `infer.resume: false` or pass `--no-resume` to
`ofold pred` to recompute all seeds. In-memory evaluation and caller-owned generators bypass recovery.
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
