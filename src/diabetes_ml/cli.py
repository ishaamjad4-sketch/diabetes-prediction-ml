"""Command-line entry point."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .model import predict, save_artifacts, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Educational diabetes ML project")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Train and evaluate on a stratified holdout")
    fit.add_argument("--data", type=Path, default=Path("data/diabetes.csv"))
    fit.add_argument("--model", type=Path, default=Path("artifacts/svm.joblib"))
    fit.add_argument("--report", type=Path, default=Path("artifacts/metrics.json"))
    fit.add_argument("--seed", type=int, default=42)
    infer = commands.add_parser("predict", help="Classify one JSON input")
    infer.add_argument("--model", type=Path, default=Path("artifacts/svm.joblib"))
    infer.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "train":
            model, report = train(pd.read_csv(args.data), seed=args.seed)
            save_artifacts(model, report, args.model, args.report)
            print(json.dumps(report, indent=2))
        else:
            # Load only model files generated locally or from a trusted source.
            model = joblib.load(args.model)
            values = json.loads(args.input.read_text(encoding="utf-8"))
            print(json.dumps(predict(model, values), indent=2))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
