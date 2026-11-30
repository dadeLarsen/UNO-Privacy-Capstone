"""Start the localhost model service."""

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import uvicorn
from uvicorn.config import LOGGING_CONFIG

from .app import create_app
from .settings import Settings


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="model-service",
        description="Classify and rewrite privacy policies with the pinned local models.",
    )
    parser.add_argument(
        "--condition", type=Path, help="Classification condition TOML to run instead of a default one."
    )
    parser.add_argument(
        "--rewrite-condition", type=Path,
        help="Rewrite condition TOML to run for every style instead of the default ones.",
    )
    parser.add_argument(
        "--device",
        choices=("gpu", "cpu"),
        help="Run the default GPU or CPU conditions (default: detected). Cannot be combined with --condition.",
    )
    parser.add_argument("--host", help="Loopback address to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, help="Port to bind (default: 8000).")
    parser.add_argument("--no-preload", action="store_true", help="Load the model on the first request instead.")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    changes = {}
    if args.condition is not None:
        changes["condition"] = args.condition
    if args.rewrite_condition is not None:
        changes["rewrite_condition"] = args.rewrite_condition
    if args.device is not None:
        changes["device"] = args.device
    if args.host is not None:
        changes["host"] = args.host
    if args.port is not None:
        changes["port"] = args.port
    if args.no_preload:
        changes["preload"] = False
    if changes:
        settings = replace(settings, **changes)

    # uvicorn configures only its own loggers, so the service's INFO lines would go nowhere.
    log_config = deepcopy(LOGGING_CONFIG)
    log_config["loggers"]["model_service"] = {"handlers": ["default"], "level": "INFO", "propagate": False}
    uvicorn.run(
        create_app(settings), host=settings.host, port=settings.port, log_config=log_config, log_level="info"
    )


if __name__ == "__main__":
    main()
