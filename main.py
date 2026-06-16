"""Command-line entrypoint for the Credit Card Fraud Detection project.

Examples
--------
::

    python main.py generate-data --rows 30000
    python main.py train
    python main.py predict --example
    python main.py serve-api --port 8000
    python main.py dashboard
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger("cli")


def cmd_generate_data(args: argparse.Namespace) -> None:
    from src.preprocessing.data_loader import generate_synthetic_data

    generate_synthetic_data(n_samples=args.rows, fraud_ratio=args.fraud_ratio)
    logger.info("Synthetic dataset written to %s", settings.sample_data_path)


def cmd_train(args: argparse.Namespace) -> None:
    from src.training.train import train_and_select

    use_smote = None
    if args.no_smote:
        use_smote = False
    summary = train_and_select(data_path=args.data, use_smote=use_smote)
    print(json.dumps(summary["best_model_metrics"], indent=2))
    logger.info("Best model: %s", summary["best_model"])


def cmd_predict(args: argparse.Namespace) -> None:
    from src.inference.predictor import RAW_INPUT_COLUMNS, get_predictor

    predictor = get_predictor().load()
    if args.example:
        transaction = {col: 0.0 for col in RAW_INPUT_COLUMNS}
        transaction["Amount"] = 149.62
        transaction["Time"] = 40000.0
    elif args.json:
        transaction = json.loads(Path(args.json).read_text())
    else:
        raise SystemExit("Provide --example or --json <path>.")
    print(json.dumps(predictor.predict(transaction), indent=2))


def cmd_serve_api(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def cmd_dashboard(args: argparse.Namespace) -> None:
    app_path = settings.project_root / "src" / "dashboard" / "app.py"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(args.port),
        ],
        check=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Detection - end-to-end CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-data", help="Generate a synthetic dataset.")
    p_gen.add_argument("--rows", type=int, default=30_000)
    p_gen.add_argument("--fraud-ratio", type=float, default=0.0173, dest="fraud_ratio")
    p_gen.set_defaults(func=cmd_generate_data)

    p_train = sub.add_parser("train", help="Train and select the best model.")
    p_train.add_argument("--data", type=str, default=None)
    p_train.add_argument("--no-smote", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="Score a transaction from the CLI.")
    p_pred.add_argument("--example", action="store_true")
    p_pred.add_argument("--json", type=str, default=None)
    p_pred.set_defaults(func=cmd_predict)

    p_api = sub.add_parser("serve-api", help="Run the FastAPI server.")
    p_api.add_argument("--host", type=str, default=settings.api_host)
    p_api.add_argument("--port", type=int, default=settings.api_port)
    p_api.add_argument("--reload", action="store_true")
    p_api.set_defaults(func=cmd_serve_api)

    p_dash = sub.add_parser("dashboard", help="Run the Streamlit dashboard.")
    p_dash.add_argument("--port", type=int, default=8501)
    p_dash.set_defaults(func=cmd_dashboard)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
