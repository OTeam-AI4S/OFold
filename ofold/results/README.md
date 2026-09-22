# Results

`ofold.results` holds scientific outputs from OFold: predicted structures, scalar scores, and metrics aligned to molecular axes.

## Usage

After an OFold fold call, inspect the first prediction and save its structure:

```python
from ofold import pipeline
from ofold.io import read_structure, save_structure

structure, report = read_structure("input.cif")
folder = pipeline(model="./ofold-medium")
result = folder(structure, seed=1016)
prediction = result.predictions[0]
print(prediction.scores["ranking_score"].value)
save_structure(prediction.structure, "prediction.safetensors")
```

Model files are loaded from local repositories; the [CCD artifact](../reference/ccd/README.md) is configured locally.
A fold prediction contains the predicted structure, named scores, and available confidence metrics.

## Result Values

| Value        | Contents                                                                                 |
| ------------ | ---------------------------------------------------------------------------------------- |
| `FoldResult` | Generation-ordered `FoldPrediction` values, each with a `structure`, scores, and metrics |

## Scores and Molecular Axes

`Score` carries a scalar `value`, its `unit`, a ranking direction (`preferred`), the molecular `scope`, and optional individual `evaluations`.
Score names belong to the scientific operation and carry stable scientific names.

`best_by(name)` and `best(values, name)` use the named score's ranking direction.
They require matching units, scopes, and directions, preserve generation order for ties, and skip undefined NaN values when another candidate can be ranked.
Consult the API reference for empty and unrankable inputs.

`Metric` has one molecular axis.
`PairMetric` has separate row and column axes.
Keep those references and units alongside the numerical arrays when exporting confidence values or constructing analysis tables.

## Saving and Reusing Outputs

Use `save_structure` and `load_structure` for the full canonical `Structure` value, or `write_structure` for mmCIF and PDB exchange.
The latter returns a write report describing format limitations.
Scores and metric arrays remain in the Result; include their names, units, scopes, and axes in any JSON, CSV, or NumPy export you create.

The pipeline's `save` method persists its model and processor components.
Reload that repository with `pipeline` to run OFold structure prediction.

## Related Modules

- [Pipelines](../pipelines/README.md): complete calls and staged execution.
- [I/O](../io/README.md): native structures and format-aware writes.
- [Metrics](../metrics/README.md): scientific measurements on predictions.
