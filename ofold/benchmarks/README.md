# FoldBench

Set `OFOLD_FOLDBENCH_ROOT` to the parent of `v1.0/`. The default is `~/.local/share/ofold/foldbench`.
Place `cases.json` and `suite.json` in `v1.0/`. Each entry in the `cases.json` array has a unique target
`name`, an unobserved input `structure` and optional `msa` and `templates` paths relative to the manifest.
Use the benchmark chain IDs. The scorer reads target CSVs and expanded reference assemblies separately.

```json
{
  "targets_dir": "FoldBench/targets",
  "reference_root": "FoldBench/ground_truths",
  "reference_layout": "expanded_assembly_cif"
}
```

For stereochemical checks place `stereo_data.json` next to `suite.json` or set `stereo_data` in that file.
Run the standard budget of five seeds, five samples per seed, ten recycles and 200 diffusion steps with

```sh
python -m ofold.benchmarks run foldbench --model ./model --output ./foldbench-run
```

Use `predict` and `score` for separate phases. The [mini training recipe](../runners/README.md#mini-pretraining-configuration)
uses the same scorer with a smaller sampling budget and sequence-only inputs.
