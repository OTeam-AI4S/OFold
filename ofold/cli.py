# OFold
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFold.

# OFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofold.valtech.ai/about/license-faq/>.

r"""Unified command-line interface for OFold prediction, training, evaluation, and inference."""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

_USAGE = """\
usage: ofold <command> [options]

commands:
  pred     Predict structures from a model repository
  template Prepare a native structural template artifact
  download Download model, CCD, and search database assets
  doctor   Check environment, model, CCD, tools, and databases
  train    Train through a YAML RunnerConfig and CLI overrides
  eval     Evaluate predictions or splits through a RunnerConfig
  infer    Run configured batch inference through a RunnerConfig

Run `ofold <command> --help` for command options.
"""


def main(argv: Sequence[str] | None = None) -> int:
    r"""Dispatch ``ofold [pred|template|train|eval|infer]``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(_USAGE, end="")
        return 0
    if args[0] in {"-V", "--version"}:
        print(_package_version())
        return 0
    command = args.pop(0)
    if command == "pred":
        return predict(args)
    if command in {"template", "templates", "prepare-template"}:
        return template(args)
    if command == "download":
        return download(args)
    if command == "doctor":
        return doctor(args)
    if command in {"train", "eval", "evaluate", "infer"}:
        from .runners import __main__ as runner_cli

        if command == "train":
            return runner_cli.train(args)
        if command in {"eval", "evaluate"}:
            return runner_cli.evaluate(args)
        return runner_cli.infer(args)
    print(f"ofold: error: unknown command {command!r}", file=sys.stderr)
    print("Run `ofold --help` for usage.", file=sys.stderr)
    return 2


def predict(argv: Sequence[str] | None = None) -> int:
    r"""Predict structures with a local OFold model repository."""
    parser = _pred_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        seeds = _parse_seeds(args.seeds)
    except ValueError as error:
        parser.error(str(error))

    options: dict[str, Any] = {}
    for name in (
        "num_samples",
        "num_recycles",
        "num_sampling_steps",
        "sample_chunk_size",
        "num_loop_passes",
        "churn_rate",
        "step_scale",
    ):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    export_options = _export_options_from_args(args)
    signature_options = dict(options)
    signature_options["export"] = export_options

    from ._version import __version__
    from .errors import OFoldError
    from .pipelines import pipeline
    from .runners.dataset import build_msa_loader, resolve_records
    from .runners.environment import inference_backend
    from .runners.infer import (
        InferenceFailure,
        InferenceRecord,
        prediction_sort_descending,
        publish_inference_manifests,
        publish_json,
        resolve_infer_dtype,
        write_case_predictions,
    )
    from .runners.resume import (
        CaseState,
        case_signature,
        expected_sample_count,
        finalize_case_predictions,
        model_fingerprint,
        seed_signature,
    )

    try:
        dtype = resolve_infer_dtype(None if args.dtype is None else args.dtype.lower())
        if args.device is None or args.device.lower() == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = args.device
        output_dir = Path(args.output).expanduser().resolve()
        records = resolve_records(args.input)
        msa_loader = build_msa_loader(args.msa_index, args.msa_root)
        search_config = _search_config_from_args(args)
        constraints: tuple[Any, ...] | None = None
        if args.constraints is not None:
            from .pipelines.constraints import load_constraints

            loaded_constraints = tuple(load_constraints(args.constraints))
            if loaded_constraints:
                constraints = loaded_constraints
        interaction_constraints: Any = None
        if args.interaction_constraints is not None:
            from .model.interactions import load_interaction_constraints

            loaded_interactions = load_interaction_constraints(args.interaction_constraints)
            if not loaded_interactions.is_empty:
                interaction_constraints = loaded_interactions
        folder = pipeline(model=args.model, device=device, dtype=dtype, backend=args.backend)
        supports_templates = (
            getattr(getattr(folder.model, "config", None), "template", None) is not None
            or getattr(getattr(getattr(folder, "processor", None), "config", None), "template_distogram", None)
            is not None
        )
        resume_enabled = not bool(getattr(args, "no_resume", False))
        source = getattr(folder, "source", None)
        model_info = model_fingerprint(
            folder,
            source=source if source is not None else args.model,
            dtype=args.dtype,
            backend=args.backend,
        )
    except (ValueError, TypeError, OSError, OFoldError) as error:
        print(f"ofold pred: error: {error}", file=sys.stderr)
        return 2
    expected_samples = expected_sample_count(options)

    results: list[InferenceRecord] = []
    failed_cases = 0
    successful_cases = 0
    for record in records:
        try:
            case = record.load_input(
                assembly=args.assembly,
                msa_loader=msa_loader,
                allow_incomplete=args.allow_incomplete,
                search=search_config,
                search_templates=supports_templates,
            )
        except OFoldError as error:
            if not args.allow_incomplete:
                print(f"ofold pred: error: {type(error).__name__}: {error}", file=sys.stderr)
                return 2
            results.append(
                InferenceRecord(
                    index=record.index,
                    case_id=record.name,
                    structure_path=record.structure_path,
                    results={},
                    failures=(InferenceFailure(case_id=record.name, error=f"{type(error).__name__}: {error}"),),
                )
            )
            failed_cases += 1
            continue
        if case.error is not None:
            results.append(
                InferenceRecord(
                    index=case.index,
                    case_id=case.name,
                    structure_path=case.structure_path,
                    results={},
                    failures=(InferenceFailure(case_id=case.name, error=case.error),),
                )
            )
            failed_cases += 1
            continue
        assert case.structure is not None
        case_constraints = getattr(case, "constraints", None)
        effective_constraints = constraints
        if case_constraints:
            effective_constraints = tuple(case_constraints) + (tuple(constraints) if constraints else ())
        case_interactions = getattr(case, "interaction_constraints", None)
        effective_interactions = interaction_constraints
        if case_interactions is not None and not getattr(case_interactions, "is_empty", False):
            effective_interactions = (
                case_interactions + interaction_constraints
                if interaction_constraints is not None
                else case_interactions
            )

        if case.templates is not None and folder.model.config.template is None:
            message = "Template evidence requires a model configured with templates"
            if not args.allow_incomplete:
                print(f"ofold pred: error: {message}", file=sys.stderr)
                return 2
            failure = InferenceFailure(case_id=case.name, error=f"ValueError: {message}")
            failures = [failure]
            write_case_predictions(
                {},
                case_id=case.name,
                case_index=case.index,
                output_dir=output_dir,
                definitions=case.definitions,
                failures=failures,
                **export_options,
            )
            results.append(
                InferenceRecord(
                    index=case.index,
                    case_id=case.name,
                    structure_path=case.structure_path,
                    results={},
                    predictions=(),
                    failures=tuple(failures),
                )
            )
            failed_cases += 1
            continue

        base_signature = case_signature(
            model=model_info,
            options=signature_options,
            case_id=case.name,
            case_index=case.index,
            structure_path=case.structure_path,
            structure=case.structure,
            msa=case.msa,
            templates=case.templates,
            constraints=effective_constraints,
            interaction_constraints=effective_interactions,
        )
        if resume_enabled:
            progress = CaseState.load(
                output_dir,
                case.index,
                case_id=case.name,
                base_signature=base_signature,
            )
        else:
            progress = CaseState.fresh(
                output_dir,
                case.index,
                case_id=case.name,
                base_signature=base_signature,
            )

        rows_by_seed: dict[str, list[Any]] = {}
        failures_by_seed: dict[str, list[InferenceFailure]] = {}
        sort_by_seed: dict[str, bool] = {}
        for seed in seeds:
            label = str(seed)
            signature = seed_signature(base_signature, seed)
            reused = (
                progress.reuse_seed(
                    label,
                    signature,
                    expected_samples=None if args.save_top_k is not None else expected_samples,
                )
                if resume_enabled
                else None
            )
            if reused is not None:
                rows_by_seed[label] = list(reused.predictions)
                failures_by_seed[label] = list(reused.failures)
                sort_by_seed[label] = reused.sort_descending
                continue

            call_kwargs = dict(options)
            if case.msa is not None:
                call_kwargs["msa"] = case.msa
            if case.templates is not None:
                call_kwargs["templates"] = case.templates
            if effective_constraints is not None:
                call_kwargs["constraints"] = effective_constraints
            if effective_interactions is not None:
                call_kwargs["interaction_constraints"] = effective_interactions
            call_kwargs["seed"] = seed
            seed_failures: list[InferenceFailure] = []
            try:
                result = folder(case.structure, **call_kwargs)
            except OFoldError as error:
                if not args.allow_incomplete:
                    print(f"ofold pred: error: {type(error).__name__}: {error}", file=sys.stderr)
                    return 1
                failure = InferenceFailure(
                    case_id=case.name,
                    seed=seed,
                    error=f"{type(error).__name__}: {error}",
                )
                seed_failures.append(failure)
                rows_by_seed[label] = []
                failures_by_seed[label] = seed_failures
                sort_by_seed[label] = False
                progress.record_seed(
                    label,
                    signature,
                    (),
                    seed_failures,
                    sort_descending=False,
                    failed=True,
                )
                continue

            write_failures = list(seed_failures)
            saved = write_case_predictions(
                {seed: result},
                case_id=case.name,
                case_index=case.index,
                output_dir=output_dir,
                definitions=case.definitions,
                failures=write_failures if args.allow_incomplete else None,
                interaction_constraints=effective_interactions,
                **export_options,
            )
            sort_descending = prediction_sort_descending({seed: result}, rank_by=args.rank_by)
            rows_by_seed[label] = list(saved)
            failures_by_seed[label] = write_failures
            sort_by_seed[label] = sort_descending
            progress.record_seed(
                label,
                signature,
                saved,
                write_failures,
                sort_descending=sort_descending,
            )

        seed_labels = [str(seed) for seed in seeds]
        saved_predictions = finalize_case_predictions(
            output_dir,
            progress,
            seed_labels,
            rows_by_seed,
            sort_by_seed,
            top_k=args.save_top_k,
        )
        case_failures = tuple(failure for label in seed_labels for failure in failures_by_seed.get(label, ()))
        results.append(
            InferenceRecord(
                index=case.index,
                case_id=case.name,
                structure_path=case.structure_path,
                results={},
                predictions=tuple(saved_predictions),
                failures=case_failures,
            )
        )
        if case_failures:
            failed_cases += 1
        else:
            successful_cases += 1

    publish_json(
        output_dir / "manifest.json",
        {
            "ofold_version": __version__,
            "inference_backend": inference_backend(device, dtype=dtype, precision=None, backend=args.backend),
        },
    )
    print(publish_inference_manifests(output_dir, results))
    if failed_cases and successful_cases == 0:
        return 1
    if failed_cases and successful_cases > 0:
        return 0 if args.partial_success_exit_zero else 3
    return 0


def download(argv: Sequence[str] | None = None) -> int:
    r"""Download model, CCD, and search-database assets into the unified OFold cache."""
    parser = ArgumentParser(
        prog="ofold download",
        description="Download OFold model, CCD, and search-database assets into the unified cache.",
    )
    parser.add_argument(
        "--model", default=None, metavar="NAME", help="Model alias (medium/high), HF repo id, or local path."
    )
    parser.add_argument("--ccd", action="store_true", help="Ensure a local CCD artifact is available.")
    parser.add_argument("--databases", action="store_true", help="Download RNA and PDB SEQRES search databases.")
    parser.add_argument("--all", action="store_true", dest="all_assets", help="Download model, CCD, and databases.")
    parser.add_argument("--cache-dir", default=None, metavar="DIR", help="Override the unified OFold cache directory.")
    parser.add_argument("--database-dir", default=None, metavar="DIR", help="Override the search database directory.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not (args.model is not None or args.ccd or args.databases or args.all_assets):
        parser.error("specify --model, --ccd, --databases, or --all")
    from .download import (
        cache_root,
        download_all,
        download_ccd,
        download_databases,
        download_model,
    )

    root = Path(args.cache_dir).expanduser().absolute() if args.cache_dir is not None else cache_root()
    summary: dict[str, Any]
    try:
        if args.all_assets:
            summary = download_all(
                args.model or "medium",
                ccd=True,
                databases=True,
                cache_dir=root,
                database_dir=args.database_dir,
            )
        else:
            summary = {}
            if args.model is not None:
                summary["model"] = download_model(args.model, cache_dir=root / "models")
            if args.ccd:
                summary["ccd"] = download_ccd(root / "ccd")
            if args.databases:
                database_dir = (
                    Path(args.database_dir).expanduser() if args.database_dir is not None else root / "databases"
                )
                summary["databases"] = download_databases(database_dir)
    except Exception as error:
        print(f"ofold download: error: {error}", file=sys.stderr)
        return 1
    serialized = {
        key: (
            {str(name): str(path) for name, path in value.items()}
            if isinstance(value, dict)
            else str(value) if value is not None else None
        )
        for key, value in summary.items()
    }
    print(json.dumps(serialized, indent=2, sort_keys=True))
    return 0


def doctor(argv: Sequence[str] | None = None) -> int:
    r"""Run environment and asset diagnostics for OFold."""
    parser = ArgumentParser(
        prog="ofold doctor",
        description="Check PyTorch/CUDA, accelerator operators, model weights, CCD, search tools, and databases.",
    )
    parser.add_argument("--model", default="medium", metavar="NAME", help="Model alias, HF repo id, or local path.")
    parser.add_argument("--cache-dir", default=None, metavar="DIR", help="Override the unified OFold cache directory.")
    parser.add_argument("--database-dir", default=None, metavar="DIR", help="Override the search database directory.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print the report as JSON.")
    parser.add_argument("--msa-timeout", type=float, default=2.0, help="MSA service probe timeout in seconds.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    from .doctor import run_doctor

    report = run_doctor(
        args.model,
        cache_dir=args.cache_dir,
        database_dir=args.database_dir,
        msa_timeout=args.msa_timeout,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(report.format_text())
    return report.exit_code


def template(argv: Sequence[str] | None = None) -> int:
    r"""Prepare a native structural-template artifact for one target."""
    parser = _template_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    from .runners.dataset import load_structure
    from .templates import prepare_template, save_templates

    template_structure = load_structure(args.template, assembly=args.assembly)
    target_structure = _load_target_structure(args.target, assembly=args.assembly)
    residue_pairs = _parse_alignment(args.alignment) if args.alignment is not None else None
    prepared = prepare_template(
        template_structure,
        target_structure,
        template_chain=args.chain,
        target_entity_id=args.target_entity,
        target_instance_id=args.target_instance,
        namespace=args.namespace,
        residue_pairs=residue_pairs,
        kalign_binary=args.kalign_binary,
    )
    output = Path(args.output).expanduser()
    save_templates((prepared,), output)
    print(output)
    return 0


def _template_parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="ofold template",
        description="Prepare a native structural-template artifact from a template and target structure.",
    )
    parser.add_argument(
        "-t",
        "--template",
        required=True,
        metavar="PATH",
        help="Template structure file with observed polymer coordinates.",
    )
    parser.add_argument("--chain", default=None, metavar="CHAIN", help="Template polymer chain name.")
    parser.add_argument(
        "--target",
        required=True,
        metavar="PATH",
        help="Target structure file, protein FASTA file, or recipe JSON file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        metavar="PATH",
        help="Output native template artifact path (.safetensors).",
    )
    parser.add_argument("--target-entity", default=None, metavar="ID", help="Target entity id for the alignment.")
    parser.add_argument("--target-instance", default=None, metavar="ID", help="Target instance id for the alignment.")
    parser.add_argument(
        "--namespace",
        choices=("author", "label"),
        default="author",
        help="Template chain namespace (default: author).",
    )
    parser.add_argument(
        "--alignment",
        default=None,
        metavar="FILE",
        help="JSON alignment file with [target_pos, template_pos] pairs or a 'pairs' object.",
    )
    parser.add_argument(
        "--kalign-binary",
        default=None,
        metavar="PATH",
        help="Explicit kalign executable used to align sequences when no alignment file is given.",
    )
    parser.add_argument(
        "-m",
        "--assembly",
        default=None,
        metavar="ID",
        help="Biological assembly id for mmCIF and PDB structure inputs.",
    )
    return parser


def _load_target_structure(path: str, *, assembly: str | None = None) -> Any:
    r"""Load a target structure, manifest/recipe JSON, or protein FASTA for template preparation."""
    from .pipelines.input import PROTEIN_FASTA_SUFFIXES, resolve_structure_input
    from .runners.dataset import load_structure, resolve_records

    lower = path.lower()
    if lower.endswith((".json", ".jsonl", ".yaml", ".yml")):
        records = resolve_records(path)
        if len(records) != 1:
            raise ValueError(f"Template target manifest {path!r} must contain exactly one case (found {len(records)})")
        record = records[0]
        if record.recipe is not None:
            return _unpack_structure(resolve_structure_input(record.recipe))
        return load_structure(record.structure_path, assembly=assembly)
    if lower.endswith(PROTEIN_FASTA_SUFFIXES):
        return _unpack_structure(resolve_structure_input(Path(path)))
    if lower.endswith(_TARGET_STRUCTURE_SUFFIXES):
        return load_structure(path, assembly=assembly)
    return load_structure(path, assembly=assembly)


_TARGET_STRUCTURE_SUFFIXES = (
    ".safetensors",
    ".cif",
    ".cif.gz",
    ".mmcif",
    ".mmcif.gz",
    ".pdb",
    ".pdb.gz",
    ".ent",
    ".ent.gz",
)


def _unpack_structure(result: Any) -> Any:
    r"""Accept either a structure or the ``(structure, definitions)`` pair returned by input resolution."""
    if isinstance(result, tuple) and len(result) == 2:
        return result[0]
    return result


def _parse_alignment(path: str) -> tuple[tuple[int, int], ...]:
    r"""Read an explicit zero-based ``(target, template)`` residue alignment from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if "pairs" not in data:
            raise ValueError("Alignment JSON object must contain a 'pairs' field")
        data = data["pairs"]
    if not isinstance(data, list):
        raise ValueError("Alignment JSON must be a list of [target_pos, template_pos] pairs")
    pairs = []
    for item in data:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Every alignment entry must be a [target_pos, template_pos] pair")
        target_position, template_position = item
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (target_position, template_position)):
            raise ValueError("Alignment positions must be integers")
        pairs.append((target_position, template_position))
    return tuple(pairs)


def _pred_parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="ofold pred",
        description="Predict all-atom structures with an OFold model repository.",
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Structure or protein FASTA file, directory, glob, or JSON/JSONL manifest with paths or entities.",
    )
    parser.add_argument("-o", "--output", default="./output", help="Output directory (default: ./output).")
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        help="Local OFold model repository directory or Hugging Face Hub repository id.",
    )
    parser.add_argument(
        "-s",
        "--seeds",
        nargs="+",
        default=["1016"],
        metavar="SEED",
        help="Distinct nonnegative seeds separated by spaces or commas (default: 1016).",
    )
    parser.add_argument("-d", "--dtype", default=None, help="Inference dtype (for example bf16 or float32).")
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device (for example cuda, cuda:0, or cpu; default: CUDA when available, otherwise CPU).",
    )
    parser.add_argument("--backend", default="auto", help="Operator backend request (default: auto).")
    parser.add_argument("--assembly", default=None, help="Biological assembly id for mmCIF and PDB inputs.")
    parser.add_argument(
        "--constraints",
        default=None,
        metavar="FILE",
        help="Explicit contact/interface constraint file.",
    )
    parser.add_argument(
        "--interaction-constraints",
        default=None,
        metavar="FILE",
        help="SITE/CONTACT trunk interaction conditioning JSON file.",
    )
    parser.add_argument("--msa-index", default=None, help="Indexed MSA mapping JSON file.")
    parser.add_argument("--msa-root", default=None, help="Root directory of indexed MSA entries.")
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="Disable automatic MSA and structural-template search when evidence is missing.",
    )
    parser.add_argument(
        "--no-msa-search",
        action="store_true",
        help="Disable automatic protein/RNA/DNA MSA search when evidence is missing.",
    )
    parser.add_argument(
        "--no-template-search",
        action="store_true",
        help="Disable automatic structural-template search when evidence is missing.",
    )
    parser.add_argument(
        "--search-cache-dir",
        default=None,
        help="Cache directory for searched MSAs and downloaded template structures.",
    )
    parser.add_argument(
        "--search-database-dir",
        default=None,
        help="Directory holding default search databases (RNA, PDB SEQRES).",
    )
    parser.add_argument(
        "--dna-database",
        action="append",
        default=None,
        dest="dna_database",
        help="DNA search database for automatic DNA MSA search (repeatable).",
    )
    parser.add_argument("--seqres-database", default=None, help="PDB SEQRES FASTA database for template search.")
    parser.add_argument("--search-email", default=None, help="Contact email sent to the protein MSA service.")
    parser.add_argument(
        "--search-max-templates",
        type=int,
        default=None,
        help="Maximum structural templates retained per entity (1-4).",
    )
    parser.add_argument("--num-samples", type=int, default=None, help="Number of coordinate samples per seed.")
    parser.add_argument("--num-recycles", type=int, default=None, help="Number of trunk passes.")
    parser.add_argument("--num-sampling-steps", type=int, default=None, help="Number of diffusion steps.")
    parser.add_argument(
        "--sample-chunk-size",
        type=int,
        default=None,
        help="Maximum number of coordinate samples denoised together.",
    )
    parser.add_argument(
        "--num-loop-passes",
        type=int,
        default=None,
        help="Number of high-noise token-refiner passes.",
    )
    parser.add_argument("--churn-rate", type=float, default=None, help="Per-call extra-noise fraction.")
    parser.add_argument("--step-scale", type=float, default=None, help="Per-call solver step multiplier.")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Record per-case failures and continue where possible.",
    )
    parser.add_argument(
        "--partial-success-exit-zero",
        action="store_true",
        help="Return exit code 0 when some cases fail but others succeed (default: 3).",
    )
    parser.add_argument(
        "--save-confidence",
        action="store_true",
        default=True,
        dest="save_confidence",
        help="Write a compact per-sample confidence JSON summary (default: enabled).",
    )
    parser.add_argument(
        "--no-save-confidence",
        action="store_false",
        dest="save_confidence",
        help="Do not write per-sample confidence JSON files.",
    )
    parser.add_argument(
        "--save-full-confidence",
        action="store_true",
        help="Include full one-axis metric arrays in confidence JSON and write all numeric metric arrays to .npz.",
    )
    parser.add_argument(
        "--save-pae",
        action="store_true",
        help="Write the per-sample PAE pair matrix to .npz.",
    )
    parser.add_argument(
        "--save-pde",
        action="store_true",
        help="Write the per-sample PDE pair matrix to .npz.",
    )
    parser.add_argument(
        "--save-contact-probs",
        action="store_true",
        help="Write the per-sample contact probability matrix to .npz.",
    )
    parser.add_argument(
        "--save-top-k",
        type=_positive_int,
        default=None,
        metavar="K",
        help="Export only the top K ranked candidates per case (default: all candidates).",
    )
    parser.add_argument(
        "--rank-by",
        default=None,
        metavar="SCORE",
        help="Rank candidates by this named FoldPrediction score using its preferred direction.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        dest="no_resume",
        help="Disable automatic resume and recompute every requested case and seed.",
    )
    return parser


def _positive_int(value: str) -> int:
    r"""Parse one strict positive integer command-line value."""
    try:
        number = int(value)
    except ValueError as error:
        raise ArgumentTypeError("must be a positive integer") from error
    if number <= 0:
        raise ArgumentTypeError("must be a positive integer")
    return number


def _export_options_from_args(args: Namespace) -> dict[str, Any]:
    r"""Collect confidence, matrix, top-k, and ranking export controls from ``ofold pred`` arguments."""
    return {
        "save_confidence": bool(getattr(args, "save_confidence", True)),
        "save_full_confidence": bool(getattr(args, "save_full_confidence", False)),
        "save_pae": bool(getattr(args, "save_pae", False)),
        "save_pde": bool(getattr(args, "save_pde", False)),
        "save_contact_probs": bool(getattr(args, "save_contact_probs", False)),
        "top_k": getattr(args, "save_top_k", None),
        "rank_by": getattr(args, "rank_by", None),
    }


def _search_config_from_args(args: Namespace) -> Any:
    r"""Build the typed automatic-search configuration from ``ofold pred`` options."""
    from .search import NucleicMsaConfig, ProteinMsaConfig, SearchConfig, TemplateSearchConfig

    protein: dict[str, Any] = {}
    if args.search_email is not None:
        protein["email"] = args.search_email
    nucleic: dict[str, Any] = {}
    if args.dna_database:
        nucleic["dna_databases"] = tuple(args.dna_database)
    template: dict[str, Any] = {}
    if args.seqres_database is not None:
        template["seqres_database"] = args.seqres_database
    if args.search_max_templates is not None:
        template["max_templates"] = args.search_max_templates
    return SearchConfig(
        enabled=not args.no_search,
        msa=not args.no_msa_search,
        templates=not args.no_template_search,
        cache_dir=args.search_cache_dir,
        database_dir=args.search_database_dir,
        protein=ProteinMsaConfig(protein) if protein else ProteinMsaConfig(),
        nucleic=NucleicMsaConfig(nucleic) if nucleic else NucleicMsaConfig(),
        template=TemplateSearchConfig(template) if template else TemplateSearchConfig(),
    )


def _parse_seeds(values: Sequence[str]) -> tuple[int, ...]:
    try:
        seeds = tuple(int(part) for item in values for part in item.replace(",", " ").split())
    except ValueError as error:
        raise ValueError("seeds must be integers separated by commas or spaces") from error
    if not seeds:
        raise ValueError("at least one seed is required")
    if any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    return seeds


def _package_version() -> str:
    with suppress(ImportError):
        from importlib.metadata import version

        return version("oteam-ofold")
    try:
        from ._version import __version__
    except ImportError:
        return "unknown"
    return __version__


if __name__ == "__main__":
    raise SystemExit(main())
