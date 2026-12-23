"""Shared CLI options for the revision examples."""

from argparse import ArgumentParser
from pathlib import Path


def argument_parser(description: str) -> ArgumentParser:
    parser = ArgumentParser(description=description)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="Root containing the derived inputs and archived runs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for outputs. Must not already exist.",
    )
    return parser


def fresh_output_directory(parser: ArgumentParser, path: Path) -> Path:
    path = path.resolve()
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"refusing to overwrite {path}")
    return path
