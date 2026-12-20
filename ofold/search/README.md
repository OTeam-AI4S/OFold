# Automatic MSA and Template Search

`ofold.search` fills missing MSA and structural-template evidence for protein, RNA and DNA chains.
Search is a fallback: explicit MSA pools, indexed MSA evidence and template artifacts always take precedence, and only
missing evidence is searched. The CLI (`ofold pred`) and Runner enable automatic search by default at their boundary;
the low-level `InferenceDataset` and `StructureRecord.load_input` keep search opt-in (`search=None`).

External tools, databases and network services are touched lazily only when a missing chain needs to be searched.
Missing tools, databases or failed services raise structured OFold errors instead of opaque import or subprocess
failures.

## Python Usage

Configure search with `SearchConfig` and call `search_missing_evidence` on a `Structure`:

```python
from ofold.io import read_structure
from ofold.search import SearchConfig, search_missing_evidence

structure, report = read_structure("complex.cif")
config = SearchConfig(cache_dir="~/.cache/ofold/search", database_dir="~/.cache/ofold/databases")
evidence = search_missing_evidence(structure, msa=None, templates=None, config=config)
case_msa, case_templates = evidence.msa, evidence.templates
```

Supply explicit `msa=` and/or `templates=` to keep them; search then runs only for the remaining entities.
`SearchConfig(enabled=False)` or `msa=False` / `templates=False` disable the corresponding searches.
The individual searchers (`ProteinMsaSearcher`, `NucleicMsaSearcher`, `TemplateSearcher`) can also be used directly;
their transports, external-tool boundaries, aligners and structure libraries are injectable for offline use.

The cache and database directories default to `OFOLD_SEARCH_CACHE` (`~/.cache/ofold/search`) and
`OFOLD_SEARCH_DATABASE` (`~/.cache/ofold/databases`), honoring `OFOLD_CACHE_DIR`, and can be overridden by
`SearchConfig.cache_dir` and `SearchConfig.database_dir`.

## Evidence Sources

### Protein MSA

`ProteinMsaSearcher` queries the ColabFold MMseqs2 HTTP service. Unique sequences are searched individually on
`ticket/msa` (`mode=env`) and, for multi-sequence complexes, jointly on `ticket/pair` (`mode=pairgreedy`) for paired
alignments. Results are parsed into unpaired and paired `MSA` pools and cached under
`<cache>/protein/unpaired/...` and `<cache>/protein/paired/...`.

### RNA and DNA MSA

`NucleicMsaSearcher` uses local HMMER tools (`nhmmer`, `hmmbuild`, `hmmalign`) against FASTA databases:

- RNA defaults to the three clustered AlphaFold 3 databases (`nt_rna`, `rfam`, `rnacentral`) under the database
  directory, or paths set in `search.nucleic.*_database`. Hits are merged in the order `rfam`, `rnacentral`, `nt_rna`.
- DNA requires one or more explicitly configured databases in `search.nucleic.dna_databases` (or `--dna-database`).
  No DNA database is distributed by default; an unconfigured DNA search raises `search_database_missing`.

Results are cached under `<cache>/nucleic/` and returned as deduplicated `MSA` pools.

### Structural Templates

`TemplateSearcher` builds an HMM from the query MSA (or query sequence), searches the PDB SEQRES FASTA database with
`hmmsearch`, filters hits by release date, alignment ratio, duplicates and length, downloads or reads template mmCIF
files (PDBe by default, or a local `mmcif` directory), aligns query and template chains with `kalign`, and converts
successful hits to native `Template` objects. Up to `max_templates` templates are retained per entity.

Template search uses `hmmsearch`, `hmmbuild` and `kalign`; configure paths in `search.template.*_binary`.
`seqres_database` points to the PDB SEQRES FASTA. Optional `release_dates_path` and `obsolete_pdbs_path` JSON tables
control date cutoffs and obsolete PDB remapping; missing configured tables raise `search_database_missing`.
Protein, RNA and DNA templates are supported.

When neither the model nor the processor consumes template evidence, the CLI and Runner skip automatic template
search. Explicit templates remain subject to the model's template-support check.

## Related Modules

- [MSA](../msa/README.md): alignment pools, row plans, and indexed MSA loading.
- [Templates](../templates/README.md): native template coordinates and alignments.
- [Runners](../runners/README.md): dataset, Runner and CLI integration.
- [Models](../model/README.md): processor MSA and template features.
