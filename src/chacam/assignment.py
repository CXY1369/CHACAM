"""Capacity-aware greedy assignment for the Fig 2 L matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .schema import RESERVED_LABEL


@dataclass
class AssignmentResult:
    labels: pd.Series
    trace: pd.DataFrame

    @property
    def assignments(self) -> pd.Series:
        return self.labels


def _group_name_and_candidates(group: object) -> tuple[str, list[str]]:
    if hasattr(group, "name") and hasattr(group, "candidates"):
        return str(group.name), [str(candidate) for candidate in group.candidates]
    if isinstance(group, dict):
        return str(group["name"]), [str(candidate) for candidate in group["candidates"]]
    raise ValueError("ambiguity_groups entries must expose name and candidates")


def capacities(
    identities: Any,
    ambiguity_groups: Any,
    mode: str,
    overrides: dict[str, int] | None = None,
) -> dict[str, float | int]:
    """Construct per-column capacities for unique or many-to-one assignment."""

    identities = [str(identity) for identity in identities]
    if mode not in {"unique", "many_to_one"}:
        raise ValueError("mode must be unique or many_to_one")
    if mode == "many_to_one":
        return {identity: float("inf") for identity in identities}
    group_capacities = {}
    for group in ambiguity_groups:
        name, candidates = _group_name_and_candidates(group)
        group_capacities[name] = len(candidates)
    overrides = {} if overrides is None else {str(identity): capacity for identity, capacity in overrides.items()}
    return {
        identity: group_capacities.get(identity, overrides.get(identity, 1))
        for identity in identities
    }


def greedy_assign(
    L: pd.DataFrame, capacities: dict[str, float | int], *, include_nonpositive: bool = False
) -> AssignmentResult:
    """Greedily assign the largest available L entry, positive by default."""

    if not isinstance(L, pd.DataFrame):
        raise TypeError("L must be a pandas DataFrame")
    if RESERVED_LABEL in [str(column) for column in L.columns]:
        raise ValueError(f"{RESERVED_LABEL!r} is a reserved label name; rename the identity column")
    values = L.apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("L contains non-finite values")
    missing_capacities = [identity for identity in L.columns if identity not in capacities]
    if missing_capacities:
        raise ValueError(f"capacities missing identities: {', '.join(map(str, missing_capacities))}")
    remaining = {identity: capacities[identity] for identity in L.columns}
    labels = pd.Series(RESERVED_LABEL, index=L.index, dtype=object, name="label")
    trace_rows: list[dict[str, object]] = []
    order = 1
    matrix = values.to_numpy(dtype=float)
    if include_nonpositive:
        row_indices, column_indices = (indices.ravel() for indices in np.indices(matrix.shape))
    else:
        row_indices, column_indices = np.nonzero(matrix > 0)
    item_values = matrix[row_indices, column_indices]
    order_index = np.lexsort((column_indices, row_indices, -item_values))
    items = [
        (int(row_indices[index]), int(column_indices[index]), float(item_values[index]))
        for index in order_index
    ]
    row_assigned = np.zeros(len(L.index), dtype=bool)
    assigned_count = 0
    start = 0
    n_items = len(items)
    n_rows = len(L.index)
    while start < n_items and assigned_count < n_rows:
        while start < n_items:
            row_index, column_index, _value = items[start]
            identity = L.columns[column_index]
            if not row_assigned[row_index] and remaining[identity] > 0:
                break
            start += 1
        if start >= n_items:
            break
        top = items[start][2]
        tolerance = 1e-12 + 1e-12 * abs(top)
        tied: list[tuple[int, int, float]] = []
        cursor = start
        while cursor < n_items:
            row_index, column_index, value = items[cursor]
            if abs(value - top) > tolerance:
                break
            identity = L.columns[column_index]
            if not row_assigned[row_index] and remaining[identity] > 0:
                tied.append((row_index, column_index, value))
            cursor += 1
        row_index, column_index, value = min(tied, key=lambda item: (item[0], item[1]))
        identity = L.columns[column_index]
        tie = len(tied) > 1
        labels.iloc[row_index] = identity
        trace_rows.append(
            {
                "order": order,
                "cell_id": L.index[row_index],
                "identity": identity,
                "L": float(value),
                "tie": tie,
                "status": "tie" if tie else "selected",
            }
        )
        order += 1
        row_assigned[row_index] = True
        assigned_count += 1
        if not np.isinf(remaining[identity]):
            remaining[identity] -= 1
    trace = pd.DataFrame(trace_rows, columns=["order", "cell_id", "identity", "L", "tie", "status"])
    return AssignmentResult(labels=labels, trace=trace)


def optimal_assign(L: pd.DataFrame, capacities: dict[str, int]) -> AssignmentResult:
    """Maximize total assignment score under integer identity capacities.

    SciPy's ``linear_sum_assignment`` determines which optimal solution is returned
    when multiple matchings have exactly the same score.  Repeated calls are
    deterministic within a SciPy version, but tie results are not promised across
    SciPy versions.
    """

    if not isinstance(L, pd.DataFrame):
        raise TypeError("L must be a pandas DataFrame")
    if RESERVED_LABEL in [str(column) for column in L.columns]:
        raise ValueError(f"{RESERVED_LABEL!r} is a reserved label name; rename the identity column")
    values = L.apply(pd.to_numeric, errors="coerce")
    matrix = values.to_numpy(dtype=float)
    if values.isna().any().any() or not np.isfinite(matrix).all():
        raise ValueError("L contains non-finite values")
    missing_capacities = [identity for identity in L.columns if identity not in capacities]
    if missing_capacities:
        raise ValueError(f"capacities missing identities: {', '.join(map(str, missing_capacities))}")
    for identity in L.columns:
        value = capacities[identity]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"capacity for {identity!r} must be a positive integer")

    labels = pd.Series(RESERVED_LABEL, index=L.index, dtype=object, name="label")
    trace_columns = ["order", "cell_id", "identity", "L", "tie", "status"]
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return AssignmentResult(labels=labels, trace=pd.DataFrame(columns=trace_columns))

    slot_identities = [
        identity
        for identity in L.columns
        for _ in range(int(capacities[identity]))
    ]
    slot_matrix = matrix[:, [L.columns.get_loc(identity) for identity in slot_identities]]
    row_indices, slot_indices = linear_sum_assignment(slot_matrix, maximize=True)
    pairs = sorted(zip(row_indices.tolist(), slot_indices.tolist()), key=lambda pair: pair[0])
    trace_rows: list[dict[str, object]] = []
    for order, (row_index, slot_index) in enumerate(pairs, start=1):
        identity = slot_identities[slot_index]
        value = float(matrix[row_index, L.columns.get_loc(identity)])
        labels.iloc[row_index] = identity
        trace_rows.append(
            {
                "order": order,
                "cell_id": L.index[row_index],
                "identity": identity,
                "L": value,
                "tie": False,
                "status": "selected",
            }
        )
    trace = pd.DataFrame(trace_rows, columns=trace_columns)
    return AssignmentResult(labels=labels, trace=trace)
