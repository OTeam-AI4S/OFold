# Pipelines

The OFold pipeline prepares a molecular structure, runs the model, and decodes predictions and confidence values.

## Usage

```python
from ofold import pipeline

folder = pipeline(model="./ofold-medium")
```

`pipeline(model=...)` and `load_pipeline(repository)` load an OFold pipeline from a local repository directory or a
Hugging Face Hub model repository id such as `valhalla-technology/ofold-medium`.

A processor's `prepare_input` returns features and decoding context.
Its `prepare` combines input and optional truth preparation into a pair; the pipeline's `prepare` assembles the state
required by the complete OFold call.

## Complete and Staged Calls

The complete call runs preparation, execution and postprocessing:

```python
from ofold.io import read_structure

structure, report = read_structure("input.cif")
result = folder(structure, num_samples=5, seed=1016)
```

For OFold, the same operation can be run in stages:

```python
import torch

prepared = folder.prepare(structure)
output = folder.forward(prepared, num_samples=5, generator=torch.Generator().manual_seed(1016))
result = folder.postprocess(prepared, output)
```

The generator in this example is for a CPU pipeline.
Use a generator on the sampling device when running elsewhere.
Pass either `seed` or `generator` to a complete call.
OFold preparation uses a NumPy generator for reference-position augmentation and sampling uses a PyTorch generator.
An explicit seed keeps the seeded sequence reproducible. The two forms need not produce identical draws.
For separate `prepare` and `forward` calls, supply the generator each stage expects.
The complete call is also available as `fold`.

`postprocess` receives preparation information to preserve component identity, source coordinates and scientific scope.
Preparation policies travel with the prepared value.
Set the shared observation policy during preparation so later stages use the same observations.

Pass `token_bonds=` to `folder(...)` / `folder.fold(...)` / `folder.prepare(...)` or `resolve_structure_input(...)` (with optional `library=` and `components=` when rebuilding an existing `Structure`) to declare residue- or atom-addressed cyclic and covalent links. The helpers in `ofold.pipelines.token_bonds` (`TokenBond`, `parse_token_bonds`, `resolve_token_bonds`, `token_bond_atom_pairs`, and `apply_token_bonds`) handle parsing, endpoint resolution, and structure rebuilding; pre-existing `BondOrigin.CONNECTION` edges retain their provenance when activated, while `UNKNOWN`-order covalent edges are upgraded to the requested known order while preserving oriented declared leaving atoms.

## Saving and Loading

`OFoldPipeline` combines an `OFoldModel` and `OFoldProcessor` and provides loading, saving, placement and backend
selection.

```python
folder = pipeline(model="./ofold-medium")
folder.save("./ofold-pipeline")
restored = pipeline(model="./ofold-pipeline")
```

A repository saved with `save` contains metadata plus the model and processor weights.
Loading reconstructs the OFold pipeline, model and processor from a local directory or a Hugging Face Hub model
repository id.

## Inference Compute

OFold exposes concrete ways to control inference-time computation:

| Technique                        | Existing scientific operation                     |
| -------------------------------- | ------------------------------------------------- |
| Candidate sampling and selection | OFold sample counts and Result `best` / `best_by` |
| Recycle and diffusion controls   | OFold sampling steps and recycles                 |

These controls belong to OFold structure prediction.
A saved repository contains the OFold model and processor components.
Continuing an active search or optimization also requires its optimizer state, random stream, and schedule.
Consult the OFold API for continuation support; returned logits and trajectories describe scientific
outputs rather than that full execution state.
