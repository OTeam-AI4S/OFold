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
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Unified command-line interface for OFold prediction, training, evaluation, and inference."""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

_USAGE = """\
usage: ofold <command> [options]

commands:
  pred     Predict structures from a local model repository
  train    Train through a YAML RunnerConfig and CLI overrides
  eval     Evaluate predictions or splits through a RunnerConfig
  infer    Run configured batch inference through a RunnerConfig

Run `ofold <command> --help` for command options.
"""


def main(argv: Sequence[str] | None = None) -> int:
    r"""Dispatch ``ofold [pred|train|eval|infer]``."""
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

    from .errors import OFoldError
    from .pipelines import pipeline
    from .runners.dataset import build_msa_loader, resolve_records
    from .runners.infer import (
        InferenceFailure,
        InferenceRecord,
        publish_inference_manifests,
        resolve_infer_dtype,
        write_case_predictions,
    )

    dtype = resolve_infer_dtype(None if args.dtype is None else args.dtype.lower())
    if args.device is None or args.device.lower() == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    folder = pipeline(model=args.model, device=device, dtype=dtype, backend=args.backend)
    output_dir = Path(args.output).expanduser().resolve()
    records = resolve_records(args.input)
    msa_loader = build_msa_loader(args.msa_index, args.msa_root)

    results: list[InferenceRecord] = []
    for record in records:
        case = record.load_input(
            assembly=args.assembly,
            msa_loader=msa_loader,
            allow_incomplete=args.allow_incomplete,
        )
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
            continue
        assert case.structure is not None

        predictions: dict[int | None, Any] = {}
        failures: list[InferenceFailure] = []
        if case.templates is not None and folder.model.config.template is None:
            message = "Template evidence requires a model configured with templates"
            if not args.allow_incomplete:
                raise ValueError(message)
            failures.append(InferenceFailure(case_id=case.name, error=f"ValueError: {message}"))
        else:
            for seed in seeds:
                call_kwargs = dict(options)
                if case.msa is not None:
                    call_kwargs["msa"] = case.msa
                if case.templates is not None:
                    call_kwargs["templates"] = case.templates
                call_kwargs["seed"] = seed
                try:
                    predictions[seed] = folder(case.structure, **call_kwargs)
                except OFoldError as error:
                    if not args.allow_incomplete:
                        raise
                    failures.append(
                        InferenceFailure(
                            case_id=case.name,
                            seed=seed,
                            error=f"{type(error).__name__}: {error}",
                        )
                    )

        saved = write_case_predictions(
            predictions,
            case_id=case.name,
            case_index=case.index,
            output_dir=output_dir,
            failures=failures if args.allow_incomplete else None,
        )
        results.append(
            InferenceRecord(
                index=case.index,
                case_id=case.name,
                structure_path=case.structure_path,
                results={},
                predictions=tuple(saved),
                failures=tuple(failures),
            )
        )

    print(publish_inference_manifests(output_dir, results))
    return 0


def _pred_parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="ofold pred",
        description="Predict all-atom structures with a local OFold model repository.",
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Structure file, directory, glob, or JSON/JSONL manifest.",
    )
    parser.add_argument("-o", "--output", default="./output", help="Output directory (default: ./output).")
    parser.add_argument("-m", "--model", required=True, help="Local OFold model repository directory.")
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
    parser.add_argument("--msa-index", default=None, help="Indexed MSA mapping JSON file.")
    parser.add_argument("--msa-root", default=None, help="Root directory of indexed MSA entries.")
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
    return parser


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

        return version("ofold")
    try:
        from ._version import __version__
    except ImportError:
        return "unknown"
    return __version__


if __name__ == "__main__":
    raise SystemExit(main())
