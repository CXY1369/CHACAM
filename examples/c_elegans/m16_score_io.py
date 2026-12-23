"""CSV and status conventions shared by the M16 orchestrator and workers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import resource
import sys

import numpy as np
import pandas as pd


class InvalidOutput(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def write_matrix(path: Path, matrix: pd.DataFrame, index_name: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([index_name, *matrix.columns])
        for key, row in zip(matrix.index, matrix.to_numpy()):
            writer.writerow([key, *(repr(value.item()) for value in row)])


def read_keyed_csv(path: Path, *, value_type: type[str] | type[float] | None = None) -> pd.DataFrame:
    # Keep keys as strings, including numeric-looking ids and literal "NA".
    # Inspect the raw header before pandas has a chance to rename duplicates.
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        if len(header) < 2 or len(set(header[1:])) != len(header) - 1:
            raise InvalidOutput("invalid_keys")
        if any(len(row) != len(header) for row in reader):
            raise InvalidOutput("invalid_keys")
    dtypes = {0: str}
    if value_type is not None:
        dtypes.update({i: value_type for i in range(1, len(header))})
    try:
        frame = pd.read_csv(
            path, header=0, names=range(len(header)), keep_default_na=False, dtype=dtypes,
        ).set_index(0)
    except ValueError as exc:
        if value_type is float:
            raise InvalidOutput("nonfinite_scores") from exc
        raise
    frame.index.name = header[0]
    frame.columns = header[1:]
    if frame.index.has_duplicates:
        raise InvalidOutput("invalid_keys")
    return frame


def validate_scores(
    scores: pd.DataFrame, cells: list[str], identities: list[str]
) -> pd.DataFrame:
    if (
        scores.index.has_duplicates or scores.columns.has_duplicates
        or set(scores.index) != set(cells) or set(scores.columns) != set(identities)
    ):
        raise InvalidOutput("invalid_keys")
    try:
        ordered = scores.loc[cells, identities].astype(float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise InvalidOutput("nonfinite_scores") from exc
    if not np.isfinite(ordered.to_numpy()).all():
        raise InvalidOutput("nonfinite_scores")
    return ordered


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def peak_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024
