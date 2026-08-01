# Runners

Train, evaluate, and run OFold pipeline inference from one `RunnerConfig` with `ofold train`, `ofold eval`, and `ofold infer`.

For one-command structure prediction without a Runner YAML, use `ofold pred -i INPUT -m MODEL -o OUTPUT`:

```bash
ofold pred -i input.cif -m ./ofold-medium -o ./output
```

It loads a local model repository and publishes the same `structures/`, `predictions.jsonl`, and `inference-failures.jsonl` layout as `ofold infer`.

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

## Structure manifests

Training, evaluation and inference accept the same JSON array or JSON-lines manifest. A JSON-lines file can also contain plain structure paths, blank lines and comments starting with `#`.
Each record requires `structure`. Paths are relative to the manifest. An optional unique `name` identifies the case in exports and reports.
If omitted, the name comes from the structure filename. Repeated names derived from paths receive numeric suffixes.

```jsonl
{"name": "1abc", "structure": "structures/1abc.cif.gz", "msa": {"path": "msa/1abc_A.a3m", "entity_id": "A"}}
{"structure": "structures/input.pdb", "target": "targets/truth.cif", "templates": "templates/input.safetensors"}
{"structure": "contexts/ligand_site.safetensors", "target": {"path": "targets/ligand_complex.safetensors", "instance_ids": ["L"]}}
```

The `msa` field accepts a native MSA collection, an A3M or aligned FASTA path for a single matching entity, or an object with `path` and `entity_id`.
The named entity's pools apply to all its instances. An explicit MSA takes precedence over the split index.
The optional `templates` field points to a native template artifact.

Use `target` for independent supervision, either as a path or as an object with `path` and optional `instance_ids`.
Inputs and targets are matched by instance name, component ordinal and atom name. Missing atoms remain unobserved.
Input chemistry and conditioning come from `structure`. Inference never loads `target`.

Structure and target paths accept native artifacts (`.safetensors`), mmCIF (`.cif`, `.mmcif`) and PDB (`.pdb`). Both text formats support gzip compression.
A directory or glob selects matching native artifacts when available and matching mmCIF and PDB files otherwise.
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

Choose a single repository with `model.pretrained` or `infer.pipeline`. If you set both, their local references must agree.
A declared `model.architecture` must match the saved model.
The `eval.objective` setting controls loss computation. For standalone evaluation with online predictions, `infer.dtype` applies to the model and processor even when computing loss.
When inference shares a training model, the weights keep their training dtype and `infer.dtype` applies to the inference processor.
Offline evaluation uses only the predictions and references and does not restore model checkpoints.
Regional compilation uses the model's declared compilation regions and works independently of gradient checkpointing.

Online metrics and structure-supervised objectives use the same records. If a record omits `target`, both use the input structure as truth.
Offline scoring reads only the selected cases and their exported predictions.
Match predictions by `case_id` in `predictions.jsonl`. For a directory without a manifest, name each prediction file after its case ID.
A single prediction file can score a single case.

When `eval.metrics` is configured (such as `lddt`, `lddt_anchor`, `lddt_ca`, `rmsd`, `rmsd_anchor`, `rmsd_ca`, `tm_score`, `gdt_ts`, `interchain_lddt`, `dockq`, `ligand_rmsd`, `lddt_pli`, `lddt_lp`, or `sequence_recovery`), both `Runner.evaluate()` and `ofold train` periodic/epoch evaluations (`evaluation.interval`, `evaluation.steps`, or epoch boundaries) score candidate predictions against each case's reference structure alongside the built-in objective loss — preferring `self.ema` weights over `self.model` when EMA is attached — or evaluate saved inference outputs offline through `eval.predictions` and write structured reports to `eval.output`.

`Runner.infer()` executes the configured OFold pipeline over `data.infer` (or `infer_splits`), reusing DanLing's device placement, precision autocast, regional compilation, and distributed case sharding.
When `infer.output` is set, structure predictions are written under `structures/` and `predictions.jsonl` / `inference-failures.jsonl` are published atomically.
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

[ofold.runners.runner.Runner]: https://ofoldx.valtech.ai/runners/runner/#ofold.runners.runner.Runner
