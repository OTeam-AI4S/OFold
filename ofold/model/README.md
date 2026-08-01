# Model

OFold predicts all-atom biomolecular structures from a molecular system and its evidence.

## Model

| Input → Output                                   | Weights |
| ------------------------------------------------ | ------- |
| Molecular system + evidence → all-atom structure | OFold   |

OFold uses locally converted parameters.

## Load and Run a Model

Read a structure from `input.cif` and predict its all-atom structure with an OFold checkpoint:

```python
from ofold import pipeline
from ofold.io import read_structure

structure, report = read_structure("input.cif")
folder = pipeline(model="./ofold-medium")
result = folder(structure, seed=1016)
prediction = result.predictions[0]
print(prediction.structure.coordinates.shape)
```

Model files are loaded from local repositories, and the [CCD artifact](../reference/ccd/README.md) is configured locally.
The result contains predicted structures in sampling order and their available confidence values.

The [pipeline guide](../pipelines/README.md) describes preparation, execution and postprocessing.
Use the concrete OFold classes when you need direct access to the model or input processor.

To load the model and processor separately:

```python
from ofold.repository import load_model, load_processor, resolve_repository

snapshot = resolve_repository("./ofold-medium")
model = load_model(snapshot)
processor = load_processor(snapshot)
```

To initialize a new model instead of loading weights, pass its configuration:

```python
from ofold.model import OFoldConfig, OFoldModel

model = OFoldModel(OFoldConfig())
```

A model created from configuration starts in training mode; a model loaded from a repository is in evaluation mode.
`OFoldPipeline.from_pretrained` loads the paired model and processor.

## Save a Model Repository

Use `save_model(directory, model=model, processor=processor)` from `ofold` to save an OFold model–processor pair locally.
It writes `model.json`, `processor.json`, and either a single safetensors weight file or indexed shards.
Load the same directory with `load_model` and `load_processor`.

Use the pipeline's `save` method to save the pipeline's model and processor.

## Processor Data Preparation

Processors use three data operations for preparation:

```python
input = processor.prepare_input(structure)
target = processor.prepare_target(truth, prepared=input)
input, target = processor.prepare(structure, target=truth)
```

`prepare_input` returns a `PreparedInput` with `features` for OFold and a `context` that maps them to the molecular structure.
`prepare_target` aligns coordinate truth to that context, reusing the same crop and molecular correspondence.

`prepare` combines these operations and returns `(input, target)`.
Without an explicit target, it returns `(input, None)`.
To use the source structure as truth, pass `target=structure` explicitly.
Targets contain supervision values separately from the input features.
The [Runner guide](../runners/README.md#data-preparation) explains how objectives use these values for training and evaluation.

## Model Classes and Molecular Inputs

OFold provides implementations of three public interfaces:

- `Model` performs the tensor computation used in training and inference.
- `Processor` builds the model's inputs from molecular data and its supporting evidence.
- `OFoldPipeline` combines preparation, model execution and scientific results.

The [chemistry guide](../chemistry/README.md) explains how to construct molecular inputs from sequences, components and explicit connections.
The [data guide](../data/README.md) describes the molecular values used throughout OFold.
