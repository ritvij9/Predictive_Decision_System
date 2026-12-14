"""Command-line interface.

Subcommands: ``download``, ``validate``, ``train``, ``score`` and ``demo``. Invoking the
program with no subcommand runs ``train`` (``--download-only`` is still accepted) so the
original usage keeps working.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from . import __version__
from .config import ConfigError, Settings, parse_override
from .data import DataValidationError, download_dataset, load_dataset

LOGGER = logging.getLogger("credit_decisions")
COMMANDS = ("download", "validate", "train", "score", "demo")
DEFAULT_CONFIG = "config/default.yaml"


def _config_path(value: str | None) -> Path:
    path = Path(value or os.environ.get("CREDIT_DECISIONS_CONFIG", DEFAULT_CONFIG))
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path.resolve()}. Run from the "
                          "repository root, pass --config, or set CREDIT_DECISIONS_CONFIG.")
    return path


def _load_settings(args: argparse.Namespace) -> tuple[Path, Settings]:
    path = _config_path(args.config)
    overrides = dict(parse_override(item) for item in getattr(args, "set", None) or [])
    return path, Settings.load(path, overrides)


def _resolve_data(args: argparse.Namespace, settings: Settings, allow_download: bool) -> Path:
    if args.data:
        path = Path(args.data)
        if not path.is_file():
            raise DataValidationError(f"Data file not found: {path}")
        return path
    path = settings.data.default_path
    if path.is_file():
        return path
    if not allow_download:
        raise DataValidationError(f"Data file not found: {path}. Run the download command.")
    return download_dataset(settings.data.source_url, path, settings.data.expected_sha256)


def _cmd_download(args: argparse.Namespace) -> int:
    _, settings = _load_settings(args)
    target = Path(args.data) if args.data else settings.data.default_path
    path = download_dataset(settings.data.source_url, target, settings.data.expected_sha256,
                            overwrite=args.force)
    print(f"Dataset available at {path} (SHA-256 verified: "
          f"{settings.data.expected_sha256 is not None})")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    _, settings = _load_settings(args)
    path = _resolve_data(args, settings, allow_download=False)
    _, report = load_dataset(path, settings, strict=not args.lenient)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .pipeline import run_pipeline

    config_path, settings = _load_settings(args)
    data_path = _resolve_data(args, settings, allow_download=not args.no_download)
    if args.download_only:
        print(f"Dataset available at {data_path}")
        return 0
    result = run_pipeline(config_path, data_path, args.output, model_dir=args.model_dir,
                          settings=settings)
    metrics = result["test_metrics"]
    print(f"Completed. Selected model: {result['selected_model']}")
    print(f"Test ROC-AUC {metrics['roc_auc']:.4f} | Brier {metrics['brier_score']:.4f} | "
          f"ECE {metrics['expected_calibration_error']:.4f} | rows {result['test_rows']:,}")
    print(f"Test decisions: {result['decision_policy']['test_decision_counts']}")
    print(f"Reports: {Path(args.output).resolve()}")
    print(f"Model:   {result['model_artifact']['path']}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    from .artifacts import load_bundle
    from .scoring import score_applicants

    bundle = load_bundle(args.model)
    applicants = pd.read_csv(args.input, dtype=str, keep_default_na=True, na_values=[""])
    scored = score_applicants(bundle, applicants, enforce_capacity=not args.no_capacity,
                              with_reasons=not args.no_reasons)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(args.output, index=False)
        print(f"Scored {len(scored)} application(s) -> {args.output}")
    else:
        scored.to_csv(sys.stdout, index=False)
    counts = scored["decision"].value_counts().to_dict()
    print(f"Decisions: {counts}", file=sys.stderr)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .artifacts import load_bundle
    from .pipeline import run_pipeline
    from .scoring import score_applicants
    from .synthetic import make_applicants, make_loans

    config_path, settings = _load_settings(args)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data_path = out / "synthetic_loans.csv"
    make_loans(n=args.rows, seed=args.seed).to_csv(data_path, index=False)
    print("Synthetic data only: results below carry no empirical meaning.")
    result = run_pipeline(config_path, data_path, out / "reports", model_dir=out / "model",
                          settings=settings)
    applicants = make_applicants(n=12, seed=args.seed)
    scored = score_applicants(load_bundle(out / "model"), applicants)
    scored.to_csv(out / "scored_applicants.csv", index=False)
    columns = ["application_id", "pd", "break_even_pd", "expected_value_usd", "decision",
               "reason_1"]
    with pd.option_context("display.width", 140, "display.max_columns", 10):
        print(scored[columns].round(4).to_string(index=False))
    print(f"Selected model: {result['selected_model']}; outputs in {out.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="credit-decisions",
        description="Credit-risk modelling and approve/review/decline decision simulation.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, data_help: str) -> None:
        p.add_argument("--config", default=None,
                       help=f"YAML configuration (default: $CREDIT_DECISIONS_CONFIG or "
                            f"{DEFAULT_CONFIG})")
        p.add_argument("--data", default=None, help=data_help)
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="Override a configuration value, e.g. split.label_embargo_months=0")

    p = sub.add_parser("download", help="Download and verify the source dataset.")
    common(p, "Destination path (default: data.raw_dir/data.filename)")
    p.add_argument("--force", action="store_true", help="Re-download even if the file exists.")
    p.set_defaults(handler=_cmd_download)

    p = sub.add_parser("validate", help="Run data-quality validation and print the report.")
    common(p, "Source CSV (default: data.raw_dir/data.filename)")
    p.add_argument("--lenient", action="store_true",
                   help="Report quality violations as warnings instead of failing.")
    p.set_defaults(handler=_cmd_validate)

    p = sub.add_parser("train", help="Train, evaluate and save the model bundle.")
    common(p, "Source CSV (default: data.raw_dir/data.filename, downloaded if absent)")
    p.add_argument("--output", default="reports/generated", help="Report directory.")
    p.add_argument("--model-dir", default="models", help="Model bundle directory.")
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--no-download", action="store_true",
                   help="Fail instead of downloading when the data file is absent.")
    p.set_defaults(handler=_cmd_train)

    p = sub.add_parser("score", help="Score new applications with a saved model bundle.")
    p.add_argument("--model", default="models",
                   help="Model bundle file or directory (default: models)")
    p.add_argument("--input", required=True, help="CSV of applications.")
    p.add_argument("--output", default=None, help="Output CSV (default: stdout).")
    p.add_argument("--no-reasons", action="store_true", help="Skip reason codes.")
    p.add_argument("--no-capacity", action="store_true",
                   help="Do not cap manual reviews at the configured capacity.")
    p.set_defaults(handler=_cmd_score)

    p = sub.add_parser("demo", help="Offline end-to-end demonstration on synthetic data.")
    p.add_argument("--config", default=None,
                   help="YAML configuration (default: $CREDIT_DECISIONS_CONFIG or "
                        "config/demo.yaml)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="Override a configuration value.")
    p.add_argument("--output", default="demo_output")
    p.add_argument("--rows", type=int, default=20000)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(handler=_cmd_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or (args_list[0] not in COMMANDS
                         and args_list[0] not in ("-h", "--help", "--version")
                         and not args_list[0].startswith("--log-level")):
        args_list = ["train", *args_list]  # original interface: no subcommand means train
    parser = build_parser()
    args = parser.parse_args(args_list)
    if args.command == "demo" and args.config is None:
        args.config = os.environ.get("CREDIT_DECISIONS_CONFIG", "config/demo.yaml")
    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        return int(args.handler(args))
    except (ConfigError, DataValidationError, FileNotFoundError) as exc:
        LOGGER.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
