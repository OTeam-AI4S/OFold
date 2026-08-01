# OFold

OFold is a pretrained all-atom biomolecular structure prediction model for proteins, nucleic acids, small molecules, and their complexes.

- **Weights**: [OFold-Medium](https://huggingface.co/oteam/ofold-medium), [OFold-High](https://huggingface.co/oteam/ofold-high)
- **Code**: [OTeam-AI4S/OFold](https://github.com/OTeam-AI4S/OFold)
- **Issues**: [GitHub Issues](https://github.com/OTeam-AI4S/OFold/issues)

## Install

Install OFold from PyPI:

```shell
pip install oteam-ofold
```

Or install the latest source version:

```shell
git clone https://github.com/OTeam-AI4S/OFold && cd OFold
pip install -e .
```

OFold requires Python 3.12 or newer.

Structure preparation reads chemical component definitions from a local CCD artifact.
Build or obtain the artifact as described in the [CCD guide](ofold/reference/ccd/README.md), then configure it:

```shell
export OFOLD_CCD_ARTIFACT="$PWD/ccd/components.safetensors"
```

## Quick-start

Download a local model repository from Hugging Face, for example [oteam/ofold-medium](https://huggingface.co/oteam/ofold-medium), and run:

```shell
export OFOLD_CCD_ARTIFACT="$PWD/ccd/components.safetensors"
ofold pred -i input.cif -m ./ofold-medium -o ./output
```

Predictions are written under `output/structures/`, with `output/predictions.jsonl` listing the saved candidates and `output/inference-failures.jsonl` recording any failures.

## Models

OFold combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, template embeddings, coordinate diffusion, and confidence heads.
OFold-Medium and OFold-High share the same architecture and parameter count, using shared and routed experts in the trunk and diffusion model.

| Variant | Pairformer Blocks | Single Size | Pair Size | Routed Experts | Active Experts | Trunk Passes | Sampling Steps |
| ------- | ----------------- | ----------- | --------- | -------------- | -------------- | ------------ | -------------- |
| OFold-Medium / OFold-High | 32 | 384 | 512 | 64 | 7 | 10 | 200 |

Each routed layer also uses one shared expert.

- **OFold-Medium**: [oteam/ofold-medium](https://huggingface.co/oteam/ofold-medium)
- **OFold-High**: [oteam/ofold-high](https://huggingface.co/oteam/ofold-high)

## Predict with OFold

The direct prediction command takes one or more structures and a local OFold model repository:

```shell
ofold pred -i INPUT -m MODEL -o OUTPUT [options]
```

`INPUT` can be a structure file, a directory, a glob, or a JSON/JSONL manifest.
`MODEL` is a local model repository directory containing `model.json`, `processor.json`, and safetensors weights.
`OUTPUT` defaults to `./output`.

### Options

| Option | Description |
| ------ | ----------- |
| `-i, --input INPUT` | Structure file, directory, glob, or JSON/JSONL manifest |
| `-o, --output OUTPUT` | Output directory (default: `./output`) |
| `-m, --model MODEL` | Local OFold model repository directory |
| `-s, --seeds SEED ...` | Distinct nonnegative seeds separated by spaces or commas (default: `1016`) |
| `-d, --dtype DTYPE` | Inference dtype: `float32`/`fp32`, `float16`/`fp16`, `bfloat16`/`bf16`, or `float64`/`fp64` |
| `--device DEVICE` | Compute device such as `cuda`, `cuda:0`, or `cpu` (default: CUDA when available, otherwise CPU) |
| `--backend BACKEND` | Operator backend request: `auto`, `eager`, `sdpa`, `oops`, `cueq`, `apex`, or `deepspeed` (default: `auto`) |
| `--assembly ID` | Biological assembly id for mmCIF and PDB inputs |
| `--msa-index FILE` | Indexed MSA mapping JSON file |
| `--msa-root DIR` | Root directory of indexed MSA entries |
| `--num-samples N` | Number of coordinate samples per seed |
| `--num-recycles N` | Number of trunk passes, including the initial pass |
| `--num-sampling-steps N` | Number of diffusion transitions |
| `--sample-chunk-size N` | Maximum number of coordinate samples denoised together |
| `--num-loop-passes N` | Number of high-noise token-refiner passes |
| `--churn-rate FLOAT` | Per-call extra-noise fraction |
| `--step-scale FLOAT` | Per-call solver-step multiplier |
| `--allow-incomplete` | Record per-case or per-seed failures and continue where possible |

### Input formats

Structure inputs accept native OFold artifacts (`.safetensors`), mmCIF (`.cif`, `.mmcif`), and PDB (`.pdb`).
Both text formats support gzip compression (`.cif.gz`, `.mmcif.gz`, `.pdb.gz`).
A directory or glob selects matching native artifacts when available and matching mmCIF and PDB files otherwise.

For batch prediction, a JSON array or JSON-lines manifest can mix inputs and provide per-case MSA or template evidence.
Paths are relative to the manifest.
Each record requires `structure`; an optional unique `name` identifies the case in outputs and manifests.
A JSON-lines file can also contain plain structure paths, blank lines, and comments starting with `#`.

```jsonl
{"name": "1abc", "structure": "structures/1abc.cif.gz", "msa": {"path": "msa/1abc_A.a3m", "entity_id": "A"}}
{"structure": "structures/input.pdb", "templates": "templates/input.safetensors"}
```

The same manifest format is shared by prediction, inference, training, and evaluation.
For training and evaluation, `target` can provide independent supervision as a path or as an object with `path` and optional `instance_ids`.

### Outputs

```text
output/
├── predictions.jsonl
├── inference-failures.jsonl
└── structures/
    └── 000000/
        ├── 1016-0.cif
        └── 1016-1.cif
```

Each candidate is written as an mmCIF structure under `structures/<case-index>/<seed>-<sample>.cif`.
`predictions.jsonl` contains one row per saved candidate:

```json
{"case_id": "1abc", "seed": "1016", "sample": "0", "prediction_path": "structures/000000/1016-0.cif", "ranking_score": 0.82}
```

`ranking_score` is omitted when no comparable score is available.
`inference-failures.jsonl` lists failed cases or seeds with `case_id`, `error`, and optional `seed` and `sample`.
Without `--allow-incomplete`, input and execution errors stop the command.

### Confidence values

Each prediction carries available confidence scores through the Python API:

- `mean_plddt`: mean predicted local distance difference test score on the `0–100` scale.
- `gpde`: gPDE in angstroms, lower is better.
- `ptm` and `iptm`: interface-aware and global predicted TM-scores.
- `has_clash`: predicted clash indicator, lower is better.
- `ranking_score`: `0.8 * ipTM + 0.2 * pTM - 100 * has_clash`, higher is better; the ipTM term is zero for a single chain.

These values are scientific predictions rather than calibrated probabilities.
See the [results guide](ofold/results/README.md) for score values and candidate selection.

### MSA and template evidence

Pass prepared protein or RNA alignments as `msa=` and aligned protein templates as `templates=` in a pipeline call.
In manifests and Runner splits, `msa` accepts a native MSA collection, an A3M or aligned FASTA path for a single matching entity, or an object with `path` and `entity_id`.
The optional `templates` field points to a native template artifact.
An explicit MSA takes precedence over indexed evidence.

For indexed MSA directories, pass `--msa-index` and `--msa-root` to `ofold pred`, or configure `msa_index` and `msa_root` on a Runner split.
The index maps each instance's query sequence to a directory under the MSA root containing `pairing.a3m` and `non_pairing.a3m`.
See the [MSA guide](ofold/msa/README.md) and [template guide](ofold/templates/README.md) for input formats and preparation.

## Python API

Use the `pipeline` entry point to load a local model repository and predict structures directly:

```python
from ofold import pipeline
from ofold.io import read_structure

structure, report = read_structure("input.cif")
folder = pipeline(model="./ofold-medium")
result = folder(structure, seed=1016)
prediction = result.predictions[0]

print(prediction.structure.coordinates.shape)
print(prediction.scores["ranking_score"].value)
```

`result` contains predicted structures in sampling order and their available confidence values.
Pass `msa=`, `templates=`, `num_samples=`, `num_recycles=`, `num_sampling_steps=`, and `seed=` to control the call.
Use `pipeline(model=..., device=..., dtype=..., backend=...)` to select placement, precision, and operator backend.

## Commands

`ofold` provides one entry point for prediction, training, evaluation, and batch inference:

| Command | What it does |
| ------- | ------------ |
| `ofold pred` | Predict structures from structures or a manifest with a local model repository |
| `ofold infer` | Run configured batch inference through a RunnerConfig |
| `ofold train` | Train through a RunnerConfig |
| `ofold eval` | Evaluate validation/test splits or saved predictions through a RunnerConfig |
| `ofold --version` | Print the installed version |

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
- [MSA](ofold/msa)
- [Templates](ofold/templates)
- [Metrics](ofold/metrics)
- [Results](ofold/results)
- [Modules](ofold/modules)
- [CCD reference artifact](ofold/reference/ccd/README.md)
- [Examples](examples/README.md)

## Citation

> [!NOTE]
> The artifacts distributed in this repository are part of the OFold project.
> If OFold supports your research, please cite the OFold project as follows:

```bibtex
@software{chen2026ofold,
  author = {Valhalla Technology},
  title  = {OFold Technical Report},
  year   = {2026},
  url    = {https://github.com/OTeam-AI4S/OFold},
}
```

## License

We believe openness is the Foundation of Research.

OFold is licensed under the [GNU Affero General Public License](license.md).

For additional terms and clarifications, please refer to our [License FAQ](license-faq.md).

Please join us in building an open research community.

`SPDX-License-Identifier: AGPL-3.0-or-later`
