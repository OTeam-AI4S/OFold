# CCD

OFold structure readers and chemical preparation use a locally built Chemical Component Dictionary artifact.
Each artifact directory includes the artifact and its provenance; OFold validates the schema and checksums before using it.

## Use a Local Artifact

Build or obtain an artifact directory, then configure its `components.safetensors` path before reading structures:

```bash
export OFOLD_CCD_ARTIFACT="$PWD/ccd/components.safetensors"
```

```python
from ofold.io import read_structure
from ofold.reference.ccd import load_library

library = load_library("ccd/components.safetensors")
structure, report = read_structure("input.cif", library=library)
```

A missing or invalid local artifact raises an error.
See the [I/O README](../../io/README.md) for reading options and reports.

## Build an Artifact

The build command is included in the installed package.
Choose the source CCD release and give its identity as `--content-version`:

```bash
python -m ofold.reference.ccd build \
  --content-version YOUR_CCD_RELEASE \
  --output ./ccd
```

The default source is the official wwPDB CCD download.
To use a local release or another source URL, pass `--source`:

```bash
python -m ofold.reference.ccd build \
  --source ./components.cif.gz \
  --content-version YOUR_CCD_RELEASE \
  --output ./ccd
```

`--source` accepts `.cif` and `.cif.gz` input.
Replace `YOUR_CCD_RELEASE` with the identity of the source you selected.
The new output directory contains:

- `components.safetensors`: the versioned OFold CCD artifact.
- `components.safetensors.provenance.json`: the source digest and build provenance.
- `README.md`: a card describing the artifact and how it was built.

The artifact uses the `ofold.ccd/7` schema.
Build provenance records the source used to construct it; `--content-version` identifies that source release.
