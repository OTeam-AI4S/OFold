# CCD

OFold structure readers and chemical preparation use a locally built Chemical Component Dictionary artifact.
Each artifact directory includes the artifact and its provenance; OFold validates the schema and checksums before using it.

## Use a Local Artifact

OFold resolves the CCD library automatically in this order:

1. `OFOLD_CCD_ARTIFACT`, when set, must point to an existing `components.safetensors` file.
2. `./ccd/components.safetensors` in the current working directory.
3. `~/.cache/ofold/ccd/components.safetensors`.
4. If none exists, the first read downloads the wwPDB CCD (~120 MB) and builds `~/.cache/ofold/ccd/components.safetensors`.
   Configure `OFOLD_CCD_SOURCE` for a local `.cif[.gz]` file or another URL, `OFOLD_CCD_CONTENT_VERSION` for the
   artifact version, or `OFOLD_CCD_AUTO_BUILD=0` to disable the automatic build.

No environment variable is needed for normal use. To select a prebuilt artifact explicitly:

```bash
export OFOLD_CCD_ARTIFACT="$PWD/ccd/components.safetensors"
```

```python
from ofold.io import read_structure
from ofold.reference.ccd import load_library

library = load_library("ccd/components.safetensors")
structure, report = read_structure("input.cif", library=library)
```

A missing or invalid explicit override raises an error.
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
