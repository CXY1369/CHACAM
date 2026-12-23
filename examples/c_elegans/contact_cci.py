"""M11 contact-area weighted CCI analysis.

The module keeps the formal entry point deliberately small.  The public helpers
are data-independent so the complete test suite can use synthetic tables; the
no-argument entry point is the only code path that reads the real expression
matrices.
"""

import hashlib
import importlib.util
import json
import subprocess
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from chacam.schema import AmbiguityGroup
from chacam.triangulation import triangulate


DATASET_ORDER = ("T16", "CY15", "CY28", "CY51")
DATASET_DIRECTORIES = {
    "T16": Path("data/reference/derived"),
    "CY15": Path("data/reference/derived_cole_yanai/stage15"),
    "CY28": Path("data/reference/derived_cole_yanai/stage28"),
    "CY51": Path("data/reference/derived_cole_yanai/stage51"),
}
FRAME_CONTACT_DIRECTORIES = {
    "T16": Path("data/reference/derived_cshaper_frames/tintori16"),
    "CY15": Path("data/reference/derived_cshaper_frames/stage15"),
    "CY28": Path("data/reference/derived_cshaper_frames/stage28"),
    "CY51": Path("data/reference/derived_cshaper_frames/stage51"),
}
T16_GROUP_LABELS = frozenset({"ABalx", "ABarx", "ABplx", "ABprx"})
EXPECTED_FINE_COUNTS = {"T16": 8, "CY15": 7, "CY28": 12, "CY51": 25}
EXPECTED_DECISION_COUNTS = {"T16": 13, "CY15": 10, "CY28": 17, "CY51": 29}
EXPECTED_UNIT_COUNTS = [10, 6, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 1]
EXPECTED_EXCLUDED_DECISIONS = frozenset(
    {
        ("CY51", "48c", "ABalapa/ABalapp"),
        ("CY51", "48c", "ABalppa/ABalppp"),
        ("CY51", "48c", "MSaaa/MSaap"),
        ("CY51", "51c", "Cpa/Cpp"),
        ("CY51", "55c", "Caa/Cap"),
    }
)
EXPECTED_SISTER_PAIR_COUNT = 21
EXPECTED_REFERENCE_COUNTS = {"ABalppa": 20, "ABalppp": 21}
EXPECTED_LR_TABLE_COUNTS = {"table": 280, "P": 109, "Q": 98}
EXPECTED_RETAINED_COUNTS = {
    "T16": {"P": 109, "Q": 97},
    "CY15": {"P": 109, "Q": 98},
    "CY28": {"P": 109, "Q": 98},
    "CY51": {"P": 109, "Q": 98},
}
EXPECTED_PREDICTIONS_SHA256 = "09656341a5eaabfb8877bcf8d0605cc064d21787f619a942aff83ada17088159"
# Published scientific extract, not the original internal specification.
SPECIFICATION_PATH = "specifications/contact_geometry_test.md"
EXPECTED_EXTRACT_SHA256 = "fdda829b7b82a02275fefd377cb302674380d4d5429c400cfcd0f691e21badcc"
AREA_XY_UM = 0.09
AREA_Z_UM = 0.42
VOXEL_UM = 0.25
TIE_RTOL = 1e-12
TIE_ATOL = 0.0
METHOD_ORDER = ("D1", "D2", "D3", "S1", "S2a", "S2b", "S3")


def _load_cshaper_module() -> ModuleType:
    path = Path(__file__).with_name("convert_cshaper_frames.py")
    spec = importlib.util.spec_from_file_location("m11_convert_cshaper_frames", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert_cshaper_frames = _load_cshaper_module()


@dataclass(frozen=True)
class Decision:
    dataset: str
    sample_id: str
    unit: str
    x: str
    y: str
    c1: str
    c2: str
    reference_cells: tuple[str, ...]
    all_cells: tuple[str, ...]
    true_labels: Mapping[str, str]


@dataclass(frozen=True)
class Score:
    delta: float
    margin: float
    call: int


@dataclass(frozen=True)
class FastTerms:
    base_delta: float
    delta_by_bit: np.ndarray
    base_margin: float
    margin_by_bit: np.ndarray
    unit_bit: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_expression_header(path: Path) -> list[str]:
    """Read only an expression table's header; this never reads expression values."""

    return [str(column) for column in pd.read_csv(path, nrows=0).columns if str(column) != "cell_id"]


def read_expression_values(path: Path) -> pd.DataFrame:
    """Read an expression matrix after all entry gates have passed."""

    expression = pd.read_csv(path).set_index("cell_id")
    expression.index = expression.index.astype(str)
    expression.columns = expression.columns.astype(str)
    numeric = expression.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if numeric.isna().any().any() or not np.isfinite(values).all():
        raise ValueError(f"expression contains non-finite values: {path}")
    return numeric


def _pair_key(first: object, second: object) -> tuple[str, str]:
    return tuple(sorted((str(first), str(second))))  # type: ignore[return-value]


def _unit_name(first: str, second: str) -> str:
    return f"{first}/{second}"


def sister_pairs(identities: Iterable[str]) -> list[tuple[str, str]]:
    labels = sorted({str(identity) for identity in identities})
    pairs: list[tuple[str, str]] = []
    for index, first in enumerate(labels):
        if not first:
            continue
        for second in labels[index + 1 :]:
            if first[:-1] == second[:-1] and first[-1] != second[-1]:
                pairs.append((first, second))
    return pairs


def dataset_sister_pairs(fine_identities: Mapping[str, set[str]]) -> list[tuple[str, str]]:
    return sorted({pair for identities in fine_identities.values() for pair in sister_pairs(identities)})


def _pair_index(pairs: Sequence[tuple[str, str]]) -> dict[str, tuple[int, str]]:
    result: dict[str, tuple[int, str]] = {}
    for index, (first, second) in enumerate(pairs):
        result[first] = (index, second)
        result[second] = (index, first)
    return result


def flip_label(label: object, pairs: Sequence[tuple[str, str]], bits: Mapping[int, int] | Sequence[int] | int | None = None) -> str:
    value = str(label)
    lookup = _pair_index(pairs)
    if value not in lookup:
        return value
    index, sibling = lookup[value]
    if bits is None:
        return value
    if isinstance(bits, int):
        bit = (bits >> index) & 1
    elif isinstance(bits, Mapping):
        bit = int(bits.get(index, 0))
    else:
        bit = int(bits[index])
    return sibling if bit else value


def compute_area_atlas(identities: Sequence[str], embryos: Sequence[object]) -> pd.DataFrame:
    """Compute directed contact-area ratios using numpy row positions."""

    names = sorted({str(identity) for identity in identities})
    rows: list[dict[str, object]] = []
    for first in names:
        for second in names:
            if first == second:
                continue
            embryo_values: list[float] = []
            for embryo in embryos:
                surface = embryo.surface
                if first not in surface.columns or second not in surface.columns:
                    raise ValueError(f"{getattr(embryo, 'sample_id', 'embryo')}: missing identity")
                first_surface = surface[first].to_numpy(dtype=float)
                second_surface = surface[second].to_numpy(dtype=float)
                coexist = np.isfinite(first_surface) & np.isfinite(second_surface)
                if int(coexist.sum()) < 2:
                    continue
                raw = np.asarray(
                    getattr(embryo, "contact_by_pair", {}).get(_pair_key(first, second), np.zeros(len(surface))),
                    dtype=float,
                )
                if len(raw) != len(surface):
                    raise ValueError(f"{getattr(embryo, 'sample_id', 'embryo')}: contact/surface length mismatch")
                raw = np.where(np.isfinite(raw), raw, 0.0)
                with np.errstate(divide="raise", invalid="raise"):
                    ratios = np.divide(raw[coexist], second_surface[coexist])
                if not np.isfinite(ratios).all():
                    raise ValueError("non-finite contact-area ratio")
                embryo_values.append(float(np.mean(ratios)))
            m = len(embryo_values)
            value = float(np.mean(embryo_values)) if m >= 9 else 0.0
            rows.append({"identity_i": first, "identity_j": second, "m": m, "a": value})
    return pd.DataFrame(rows, columns=["identity_i", "identity_j", "m", "a"])


def _normalise_coordinates(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    result.columns = [str(column) for column in result.columns]
    required = {"Cell", "Time", "Z", "X", "Y"}
    if not required.issubset(result.columns):
        raise ValueError("coordinate table must contain Cell Time Z X Y")
    result["Cell"] = result["Cell"].astype(str)
    for column in ("Time", "Z", "X", "Y"):
        result[column] = pd.to_numeric(result[column], errors="raise")
    return result


def read_coordinates(path: Path) -> pd.DataFrame:
    return _normalise_coordinates(pd.read_csv(path, sep=r"\s+", engine="python"))


def compute_distance_atlas(identities: Sequence[str], coordinates: Mapping[str, pd.DataFrame] | Sequence[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    names = sorted({str(identity) for identity in identities})
    tables = dict(coordinates) if not isinstance(coordinates, Mapping) else dict(coordinates)
    by_sample: dict[str, dict[str, pd.DataFrame]] = {}
    for sample_id, raw_table in tables.items():
        table = _normalise_coordinates(raw_table)
        by_sample[str(sample_id)] = {
            str(cell): group.groupby("Time", sort=False)[["X", "Y", "Z"]].mean()
            for cell, group in table.groupby("Cell", sort=False)
        }
    rows: list[dict[str, object]] = []
    for first in names:
        for second in names:
            if first == second:
                continue
            values: list[float] = []
            for sample_id, sample_cells in by_sample.items():
                if first not in sample_cells or second not in sample_cells:
                    continue
                first_table = sample_cells[first]
                second_table = sample_cells[second]
                common_times = sorted(set(first_table.index) & set(second_table.index))
                if len(common_times) < 2:
                    continue
                left = first_table.loc[common_times, ["X", "Y", "Z"]].to_numpy(dtype=float)
                right = second_table.loc[common_times, ["X", "Y", "Z"]].to_numpy(dtype=float)
                scale = np.asarray([AREA_XY_UM, AREA_XY_UM, AREA_Z_UM])
                distances = np.linalg.norm((left - right) * scale, axis=1)
                values.append(float(np.mean(distances)))
            m = len(values)
            rows.append(
                {
                    "identity_i": first,
                    "identity_j": second,
                    "m": m,
                    "d_um": float(np.mean(values)) if m >= 9 else np.nan,
                }
            )
    return pd.DataFrame(rows, columns=["identity_i", "identity_j", "m", "d_um"])


def compute_stage_diameters(
    dataset_identities: Mapping[str, Sequence[str]],
    volume_tables: Mapping[str, pd.DataFrame] | Mapping[str, Mapping[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset, identities in dataset_identities.items():
        source = volume_tables[dataset] if dataset in volume_tables else volume_tables
        values: list[float] = []
        for table in source.values():  # type: ignore[union-attr]
            table = table.copy()
            table.columns = table.columns.astype(str)
            for identity in identities:
                if identity not in table.columns:
                    raise ValueError(f"volume table missing identity {identity}")
                finite = pd.to_numeric(table[identity], errors="coerce").to_numpy(dtype=float)
                finite = finite[np.isfinite(finite)]
                if finite.size == 0:
                    continue
                mean_volume = float(np.mean(finite))
                diameter = VOXEL_UM * (6.0 * mean_volume / np.pi) ** (1.0 / 3.0)
                values.append(diameter)
        if not values:
            raise ValueError(f"no finite volume combinations for {dataset}")
        rows.append({"dataset": dataset, "D_s_um": float(np.mean(values)), "n_combinations": len(values)})
    return pd.DataFrame(rows, columns=["dataset", "D_s_um", "n_combinations"])


def secreted_weight(distance_um: float | None, diameter_um: float) -> float:
    if distance_um is None or not np.isfinite(distance_um) or diameter_um <= 0:
        return 0.0
    return float(2.0 ** (-float(distance_um) / float(diameter_um)))


def load_lr_sets(lr_table: pd.DataFrame, expression_columns: Mapping[str, Sequence[str]]) -> dict[str, object]:
    required = {"ligand", "receptor", "pathway_name", "annotation"}
    if not required.issubset(lr_table.columns):
        raise ValueError("L-R table is missing required category columns")
    table = lr_table.copy().reset_index(drop=True)
    table["source_row"] = np.arange(len(table), dtype=int)
    for column in ("ligand", "receptor", "pathway_name", "annotation"):
        table[column] = table[column].astype(str).str.strip()
    p_mask = table["annotation"].isin({"Cell-Cell Contact", "ECM-Receptor"}) & table["pathway_name"].ne("Stress response")
    p_pairs = set(zip(table.loc[p_mask, "ligand"], table.loc[p_mask, "receptor"]))
    q_mask = (
        table["annotation"].eq("Secreted Signaling")
        & table["pathway_name"].ne("Insulin signaling")
        & ~table.apply(lambda row: (row["ligand"], row["receptor"]) in p_pairs, axis=1)
    )
    table["set"] = np.select([p_mask, q_mask], ["P", "Q"], default="unused")
    table["weight"] = 1.0
    kept: dict[str, pd.DataFrame] = {}
    for dataset, columns in expression_columns.items():
        genes = {str(column) for column in columns}
        kept[dataset] = {}
        for method_set in ("P", "Q"):
            selected = table.loc[table["set"].eq(method_set)].copy()
            selected["kept"] = selected["ligand"].isin(genes) & selected["receptor"].isin(genes)
            kept[dataset][method_set] = selected.loc[selected["kept"]].sort_values("source_row", kind="mergesort").reset_index(drop=True)
    return {"table": table, "P": table.loc[p_mask].sort_values("source_row", kind="mergesort").reset_index(drop=True), "Q": table.loc[q_mask].sort_values("source_row", kind="mergesort").reset_index(drop=True), "kept": kept}


def _as_weight_map(weights: Mapping[tuple[str, str], float] | pd.DataFrame | None, *, directed: bool) -> dict[tuple[str, str], float]:
    if weights is None:
        return {}
    if isinstance(weights, pd.DataFrame):
        columns = {"identity_i", "identity_j"}
        value_column = "a" if "a" in weights.columns else "b"
        if not columns.issubset(weights.columns) or value_column not in weights.columns:
            raise ValueError("weight table has invalid columns")
        result = {(str(row.identity_i), str(row.identity_j)): float(getattr(row, value_column)) for row in weights.itertuples()}
        return result
    result = {(str(first), str(second)): float(value) for (first, second), value in weights.items()}
    if directed:
        return result
    for (first, second), value in list(result.items()):
        result.setdefault((second, first), value)
    return result


def _dataset_weight_input(weights: object, dataset: str) -> object:
    if isinstance(weights, Mapping) and dataset in weights:
        return weights[dataset]
    return weights


def _ordered_lr_rows(lr_table: pd.DataFrame) -> list[dict[str, object]]:
    table = lr_table.copy()
    if "source_row" not in table.columns:
        table["source_row"] = np.arange(len(table), dtype=int)
    return table.sort_values("source_row", kind="mergesort").to_dict(orient="records")


def _weight_difference(
    method: str,
    reference_identity: str,
    x: str,
    y: str,
    *,
    area_weights: Mapping[tuple[str, str], float],
    contact_weights: Mapping[tuple[str, str], float],
    secreted_weights: Mapping[tuple[str, str], float],
) -> tuple[float, float] | None:
    if method == "D1":
        left = contact_weights.get((reference_identity, x), contact_weights.get(_pair_key(reference_identity, x)))
        right = contact_weights.get((reference_identity, y), contact_weights.get(_pair_key(reference_identity, y)))
        if left is None or right is None:
            return None
        if {left, right} != {0.0, 1.0}:
            return None
        difference = left - right
        return difference, difference
    if method == "D2":
        left = contact_weights.get((reference_identity, x), contact_weights.get(_pair_key(reference_identity, x)))
        right = contact_weights.get((reference_identity, y), contact_weights.get(_pair_key(reference_identity, y)))
        if left is None or right is None:
            return None
        if {left, right} != {0.0, 1.0}:
            return None
        return (
            area_weights.get((reference_identity, x), 0.0) - area_weights.get((reference_identity, y), 0.0),
            area_weights.get((x, reference_identity), 0.0) - area_weights.get((y, reference_identity), 0.0),
        )
    if method in {"D3", "S3"}:
        return (
            area_weights.get((reference_identity, x), 0.0) - area_weights.get((reference_identity, y), 0.0),
            area_weights.get((x, reference_identity), 0.0) - area_weights.get((y, reference_identity), 0.0),
        )
    if method == "S2a":
        difference = secreted_weights.get(_pair_key(reference_identity, x), 0.0) - secreted_weights.get(_pair_key(reference_identity, y), 0.0)
        return difference, difference
    raise ValueError(f"unsupported one-term method {method}")


def _prediction_map(predictions: Any, dataset: str, sample_id: str) -> dict[str, str]:
    if predictions is None:
        return {}
    if isinstance(predictions, Mapping):
        return {str(cell): str(label) for cell, label in predictions.items()}
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a mapping or DataFrame")
    required = {"dataset", "method", "fold", "cell_id", "assigned"}
    if not required.issubset(predictions.columns):
        raise ValueError("predictions must contain assigned, not only label")
    rows = predictions.loc[
        predictions["dataset"].astype(str).eq(dataset)
        & predictions["method"].astype(str).eq("M10")
        & predictions["fold"].astype(str).eq(sample_id)
    ]
    return dict(zip(rows["cell_id"].astype(str), rows["assigned"].astype(str)))


def _reference_rows(
    decision: Decision,
    method: str,
    bits: Mapping[int, int] | Sequence[int] | int | None,
    pairs: Sequence[tuple[str, str]],
    *,
    predictions: Any,
    fine_identities: set[str] | None,
) -> list[tuple[str, str]]:
    if method == "S1":
        predicted = _prediction_map(predictions, decision.dataset, decision.sample_id)
        if not predicted:
            raise ValueError("S1 requires M10 assigned predictions")
        if not fine_identities:
            raise ValueError("S1 requires fine_identities")
        fine = set(fine_identities)
        rows = []
        for cell_id in decision.all_cells:
            if cell_id in {decision.c1, decision.c2} or cell_id not in predicted:
                continue
            label = flip_label(predicted[cell_id], pairs, bits)
            if label in fine and label not in {decision.x, decision.y}:
                rows.append((cell_id, label))
        return rows
    rows = []
    for cell_id in decision.reference_cells:
        label = flip_label(decision.true_labels[cell_id], pairs, bits)
        rows.append((cell_id, label))
    return rows


def _centering_vector(expression: pd.DataFrame, rows: Sequence[tuple[str, str]]) -> pd.Series:
    if not rows:
        return pd.Series(0.0, index=expression.columns)
    by_identity: list[pd.Series] = []
    for identity in sorted({identity for _, identity in rows}):
        cells = [cell_id for cell_id, label in rows if label == identity]
        by_identity.append(expression.loc[cells].mean(axis=0))
    return pd.concat(by_identity, axis=1).mean(axis=1)


def _score_reference(
    expression: pd.DataFrame,
    reference_cell: str,
    reference_identity: str,
    count: int,
    c1: str,
    c2: str,
    lr_table: pd.DataFrame,
    method: str,
    *,
    area_weights: Mapping[tuple[str, str], float],
    contact_weights: Mapping[tuple[str, str], float],
    secreted_weights: Mapping[tuple[str, str], float],
    center: pd.Series | None = None,
    candidate_x: str | None = None,
    candidate_y: str | None = None,
) -> tuple[float, float]:
    if count <= 0:
        raise ValueError("reference identity count must be positive")
    reference_values = expression.loc[reference_cell]
    if center is not None:
        reference_values = reference_values - center
    deltas: list[float] = []
    margins: list[float] = []
    weight_x = candidate_x if candidate_x is not None else c1
    weight_y = candidate_y if candidate_y is not None else c2
    for row in _ordered_lr_rows(lr_table):
        ligand = str(row["ligand"])
        receptor = str(row["receptor"])
        weight = float(row.get("weight", 1.0))
        if method == "S2a":
            d_ref, d_cand = _weight_difference(
                method,
                reference_identity,
                weight_x,
                weight_y,
                area_weights=area_weights,
                contact_weights=contact_weights,
                secreted_weights=secreted_weights,
            ) or (0.0, 0.0)
        else:
            d_ref, d_cand = _weight_difference(
                method,
                reference_identity,
                weight_x,
                weight_y,
                area_weights=area_weights,
                contact_weights=contact_weights,
                secreted_weights=secreted_weights,
            ) or (0.0, 0.0)
        first = float(reference_values[ligand]) * d_ref * float(expression.loc[c1, receptor] - expression.loc[c2, receptor]) * weight
        second = float(reference_values[receptor]) * d_cand * float(expression.loc[c1, ligand] - expression.loc[c2, ligand]) * weight
        deltas.append((first + second) / count)
        margins.append((abs(first) + abs(second)) / count)
    return float(np.sum(deltas)), float(np.sum(margins))


def score_decision(
    decision: Decision,
    expression: pd.DataFrame,
    lr_table: pd.DataFrame,
    *,
    method: str = "D3",
    area_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    contact_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    secreted_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    predictions: Any = None,
    fine_identities: set[str] | None = None,
    bits: Mapping[int, int] | Sequence[int] | int | None = None,
    sister_pair_list: Sequence[tuple[str, str]] = (),
    s2a_lr_table: pd.DataFrame | None = None,
) -> Score:
    if method == "S2b":
        d3 = score_decision(decision, expression, lr_table, method="D3", area_weights=area_weights, contact_weights=contact_weights, secreted_weights=secreted_weights, predictions=predictions, fine_identities=fine_identities, bits=bits, sister_pair_list=sister_pair_list)
        s2 = score_decision(decision, expression, s2a_lr_table if s2a_lr_table is not None else lr_table, method="S2a", area_weights=area_weights, contact_weights=contact_weights, secreted_weights=secreted_weights, predictions=predictions, fine_identities=fine_identities, bits=bits, sister_pair_list=sister_pair_list)
        return Score(d3.delta + s2.delta, d3.margin + s2.margin, classify_delta(d3.delta + s2.delta, d3.margin + s2.margin))
    if method not in {"D1", "D2", "D3", "S1", "S2a", "S3"}:
        raise ValueError(f"unsupported method {method}")
    expression = expression.copy()
    expression.index = expression.index.astype(str)
    expression.columns = expression.columns.astype(str)
    area_map = _as_weight_map(area_weights, directed=True)
    contact_map = _as_weight_map(contact_weights, directed=False)
    secreted_map = _as_weight_map(secreted_weights, directed=False)
    rows = _reference_rows(decision, method, bits, sister_pair_list, predictions=predictions, fine_identities=fine_identities)
    counts = pd.Series([label for _, label in rows]).value_counts().to_dict()
    center = _centering_vector(expression, rows) if method == "S3" else None
    total_delta = 0.0
    total_margin = 0.0
    c1 = decision.c1
    c2 = decision.c2
    pair_lookup = _pair_index(sister_pair_list)
    if decision.x in pair_lookup and bits is not None:
        pair_bit = pair_lookup[decision.x][0]
        if isinstance(bits, int):
            flip_candidate = (bits >> pair_bit) & 1
        elif isinstance(bits, Mapping):
            flip_candidate = int(bits.get(pair_bit, 0))
        else:
            flip_candidate = int(bits[pair_bit])
        if flip_candidate:
            c1, c2 = c2, c1
    for cell_id, identity in sorted(rows, key=lambda value: value[0]):
        delta, margin = _score_reference(
            expression,
            cell_id,
            identity,
            int(counts[identity]),
            c1,
            c2,
            lr_table,
            "S2a" if method == "S2a" else ("D3" if method in {"S1", "S3"} else method),
            area_weights=area_map,
            contact_weights=contact_map,
            secreted_weights=secreted_map,
            center=center,
            candidate_x=decision.x,
            candidate_y=decision.y,
        )
        total_delta += delta
        total_margin += margin
    return Score(total_delta, total_margin, classify_delta(total_delta, total_margin))


def classify_delta(delta: float, margin: float) -> int:
    tolerance = TIE_RTOL * max(1.0, float(margin))
    if abs(float(delta)) <= tolerance:
        return 0
    return 1 if delta > 0 else -1


def _exclusive(identity: str, x: str, y: str, contacts: Mapping[tuple[str, str], float]) -> bool:
    left = contacts.get(_pair_key(identity, x))
    right = contacts.get(_pair_key(identity, y))
    if left is None or right is None:
        return False
    return {left, right} == {0.0, 1.0}


def geometry_nonzero_reference_count(decision: Decision, area_weights: Mapping[tuple[str, str], float]) -> int:
    count = 0
    for cell_id in decision.reference_cells:
        identity = decision.true_labels[cell_id]
        if (
            area_weights.get((identity, decision.x), 0.0) - area_weights.get((identity, decision.y), 0.0) != 0
            or area_weights.get((decision.x, identity), 0.0) - area_weights.get((decision.y, identity), 0.0) != 0
        ):
            count += 1
    return count


def d0_decision(
    decision: Decision,
    expression: pd.DataFrame,
    contacts: pd.DataFrame,
    lr_table: pd.DataFrame,
) -> tuple[int, str]:
    contact_map = {
        _pair_key(row.identity_a, row.identity_b): float(row.contact)
        for row in contacts.itertuples()
    }
    reference_identities = sorted(
        {
            decision.true_labels[cell_id]
            for cell_id in decision.reference_cells
            if _exclusive(decision.true_labels[cell_id], decision.x, decision.y, contact_map)
        }
    )
    group_name = f"{decision.x}|{decision.y}"
    labels = pd.Series({cell_id: decision.true_labels[cell_id] for cell_id in decision.all_cells}, dtype=object)
    labels.loc[decision.c1] = group_name
    labels.loc[decision.c2] = group_name
    group = AmbiguityGroup(group_name, (decision.x, decision.y), tuple(reference_identities))
    result = triangulate(
        labels,
        expression.loc[list(decision.all_cells)],
        group,
        contacts,
        lr_table,
        "none",
        "both",
        sample_id=decision.sample_id,
    )
    if result.status.empty or result.status.eq("resolved").all():
        if result.status.empty:
            return 0, "unresolved_bucket_size"
        first = str(result.labels.loc[decision.c1])
        return (1 if first == decision.x else -1), ""
    return 0, str(result.reasons.iloc[0])


def _term_for_reference(
    decision: Decision,
    expression: pd.DataFrame,
    lr_table: pd.DataFrame,
    method: str,
    source_cell: str,
    source_label: str,
    all_rows: Sequence[tuple[str, str]],
    *,
    area_map: Mapping[tuple[str, str], float],
    contact_map: Mapping[tuple[str, str], float],
    secreted_map: Mapping[tuple[str, str], float],
) -> tuple[float, float]:
    counts = pd.Series([label for _, label in all_rows]).value_counts().to_dict()
    center = _centering_vector(expression, all_rows) if method == "S3" else None
    return _score_reference(
        expression,
        source_cell,
        source_label,
        int(counts[source_label]),
        decision.c1,
        decision.c2,
        lr_table,
        "D3" if method in {"S1", "S3"} else method,
        area_weights=area_map,
        contact_weights=contact_map,
        secreted_weights=secreted_map,
        center=center,
        candidate_x=decision.x,
        candidate_y=decision.y,
    )


def precompute_fast_terms(
    decisions: Sequence[Decision],
    expression_by_dataset: Mapping[str, pd.DataFrame],
    lr_by_dataset: Mapping[str, pd.DataFrame],
    *,
    method: str,
    sister_pair_list: Sequence[tuple[str, str]],
    area_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    contact_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    secreted_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    predictions: Any = None,
    fine_identities: Mapping[str, set[str]] | set[str] | None = None,
    s2a_lr_by_dataset: Mapping[str, pd.DataFrame] | None = None,
) -> list[FastTerms]:
    if method == "S2b":
        left = precompute_fast_terms(decisions, expression_by_dataset, lr_by_dataset, method="D3", sister_pair_list=sister_pair_list, area_weights=area_weights, contact_weights=contact_weights, secreted_weights=secreted_weights, predictions=predictions, fine_identities=fine_identities)
        right = precompute_fast_terms(decisions, expression_by_dataset, s2a_lr_by_dataset or lr_by_dataset, method="S2a", sister_pair_list=sister_pair_list, area_weights=area_weights, contact_weights=contact_weights, secreted_weights=secreted_weights, predictions=predictions, fine_identities=fine_identities)
        return [FastTerms(a.base_delta + b.base_delta, a.delta_by_bit + b.delta_by_bit, a.base_margin + b.base_margin, a.margin_by_bit + b.margin_by_bit, a.unit_bit) for a, b in zip(left, right)]
    area_map = _as_weight_map(area_weights, directed=True)
    lookup = _pair_index(sister_pair_list)
    terms: list[FastTerms] = []
    for decision in decisions:
        expression = expression_by_dataset[decision.dataset].copy()
        expression.index = expression.index.astype(str)
        expression.columns = expression.columns.astype(str)
        lr_table = lr_by_dataset[decision.dataset]
        contact_map = _as_weight_map(_dataset_weight_input(contact_weights, decision.dataset), directed=False)
        secreted_map = _as_weight_map(_dataset_weight_input(secreted_weights, decision.dataset), directed=False)
        identity_set = fine_identities[decision.dataset] if isinstance(fine_identities, Mapping) else (fine_identities or set())
        base_rows = _reference_rows(decision, method, None, sister_pair_list, predictions=predictions, fine_identities=identity_set)
        base_delta = 0.0
        base_margin = 0.0
        delta_by_bit = np.zeros(len(sister_pair_list), dtype=float)
        margin_by_bit = np.zeros(len(sister_pair_list), dtype=float)
        for source_cell, original_label in base_rows:
            if original_label not in lookup:
                variants = (0,)
                bit_index = None
            else:
                bit_index = lookup[original_label][0]
                variants = (0, 1)
            values: list[tuple[float, float]] = []
            for bit in variants:
                label = flip_label(original_label, sister_pair_list, {bit_index: bit} if bit_index is not None else None)
                variant_rows = []
                for cell_id, current in base_rows:
                    if current in lookup:
                        current_index = lookup[current][0]
                        current = flip_label(current, sister_pair_list, {current_index: bit if current_index == bit_index else 0})
                    variant_rows.append((cell_id, current))
                values.append(
                    _term_for_reference(
                        decision,
                        expression,
                        lr_table,
                        method,
                        source_cell,
                        label,
                        variant_rows,
                        area_map=area_map,
                        contact_map=contact_map,
                        secreted_map=secreted_map,
                    )
                )
            base_delta += values[0][0]
            base_margin += values[0][1]
            if bit_index is not None:
                delta_by_bit[bit_index] += values[1][0] - values[0][0]
                margin_by_bit[bit_index] += values[1][1] - values[0][1]
        unit_bit = lookup.get(decision.x, (0, ""))[0] if decision.x in lookup else -1
        terms.append(FastTerms(base_delta, delta_by_bit, base_margin, margin_by_bit, unit_bit))
    return terms


def fast_score(terms: FastTerms, mask: int) -> Score:
    if terms.delta_by_bit.size:
        bits = np.asarray([(mask >> index) & 1 for index in range(len(terms.delta_by_bit))], dtype=float)
        delta = terms.base_delta + float(np.dot(terms.delta_by_bit, bits))
        margin = terms.base_margin + float(np.dot(terms.margin_by_bit, bits))
    else:
        delta, margin = terms.base_delta, terms.base_margin
    if terms.unit_bit >= 0 and (mask >> terms.unit_bit) & 1:
        delta = -delta
    return Score(delta, margin, classify_delta(delta, margin))


def _assert_identity_score_calls_match(method: str, scores: Sequence[Score], terms: Sequence[FastTerms]) -> None:
    fast_calls = [fast_score(term, 0).call for term in terms]
    score_calls = [score.call for score in scores]
    if fast_calls != score_calls:
        raise AssertionError(f"{method} identity element disagrees between fast and score_decision paths")


def naive_flip_scores(
    decisions: Sequence[Decision],
    expression_by_dataset: Mapping[str, pd.DataFrame],
    lr_by_dataset: Mapping[str, pd.DataFrame],
    *,
    method: str,
    mask: int,
    sister_pair_list: Sequence[tuple[str, str]],
    area_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    contact_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    secreted_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    predictions: Any = None,
    fine_identities: Mapping[str, set[str]] | set[str] | None = None,
    s2a_lr_by_dataset: Mapping[str, pd.DataFrame] | None = None,
) -> list[Score]:
    results: list[Score] = []
    for decision in decisions:
        identity_set = fine_identities[decision.dataset] if isinstance(fine_identities, Mapping) else (fine_identities or set())
        results.append(score_decision(decision, expression_by_dataset[decision.dataset], lr_by_dataset[decision.dataset], method=method, area_weights=area_weights, contact_weights=_dataset_weight_input(contact_weights, decision.dataset), secreted_weights=_dataset_weight_input(secreted_weights, decision.dataset), predictions=predictions, fine_identities=identity_set, bits=mask, sister_pair_list=sister_pair_list, s2a_lr_table=s2a_lr_by_dataset[decision.dataset] if s2a_lr_by_dataset is not None else None))
    return results


def group_size(sister_pair_list: Sequence[tuple[str, str]]) -> int:
    return 1 << len(sister_pair_list)


def _unit_summary(decisions: Sequence[Decision], scores: Sequence[Score]) -> tuple[dict[str, dict[str, int]], float, int]:
    counts: dict[str, dict[str, int]] = {}
    unit_n = pd.Series([decision.unit for decision in decisions]).value_counts().to_dict()
    for decision, score in zip(decisions, scores):
        item = counts.setdefault(decision.unit, {"C": 0, "W": 0, "ties": 0, "n_u": int(unit_n[decision.unit])})
        if score.call > 0:
            item["C"] += 1
        elif score.call < 0:
            item["W"] += 1
        else:
            item["ties"] += 1
    tint = 0
    total = 0.0
    for item in counts.values():
        difference = item["C"] - item["W"]
        tint += (2520 * difference) // item["n_u"]
        total += difference / item["n_u"]
        item["s_u"] = difference / item["n_u"]
    return counts, total, int(tint)


def _d0_summary(decisions: Sequence[Decision], calls: Sequence[int]) -> dict[str, object]:
    scores = [Score(float(call), 0.0, int(call)) for call in calls]
    units, total, tint = _unit_summary(decisions, scores)
    return {
        "description": "observed value only; no permutation p-value",
        "T": total,
        "T_int": tint,
        "C": sum(item["C"] for item in units.values()),
        "W": sum(item["W"] for item in units.values()),
        "ties": sum(item["ties"] for item in units.values()),
    }


def _secondary_output(method: str, result: Mapping[str, object]) -> dict[str, object]:
    output = {key: value for key, value in result.items() if key not in {"units", "terms"}}
    if method != "D0":
        output["description"] = "descriptive only"
    return output


def evaluate_group_element(
    decisions: Sequence[Decision],
    expression_by_dataset: Mapping[str, pd.DataFrame],
    lr_by_dataset: Mapping[str, pd.DataFrame],
    *,
    method: str,
    mask: int,
    sister_pair_list: Sequence[tuple[str, str]],
    area_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    contact_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    secreted_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    predictions: Any = None,
    fine_identities: Mapping[str, set[str]] | set[str] | None = None,
) -> dict[str, object]:
    scores = naive_flip_scores(decisions, expression_by_dataset, lr_by_dataset, method=method, mask=mask, sister_pair_list=sister_pair_list, area_weights=area_weights, contact_weights=contact_weights, secreted_weights=secreted_weights, predictions=predictions, fine_identities=fine_identities)
    units, total, tint = _unit_summary(decisions, scores)
    return {"scores": scores, "units": units, "T": total, "T_int": tint}


def enumerate_group(
    decisions: Sequence[Decision],
    expression_by_dataset: Mapping[str, pd.DataFrame],
    lr_by_dataset: Mapping[str, pd.DataFrame],
    *,
    method: str,
    sister_pair_list: Sequence[tuple[str, str]],
    area_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    contact_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    secreted_weights: Mapping[tuple[str, str], float] | pd.DataFrame | None = None,
    predictions: Any = None,
    fine_identities: Mapping[str, set[str]] | set[str] | None = None,
    masks: Iterable[int] | None = None,
    chunk_size: int = 8192,
    s2a_lr_by_dataset: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, object]:
    terms = precompute_fast_terms(decisions, expression_by_dataset, lr_by_dataset, method=method, sister_pair_list=sister_pair_list, area_weights=area_weights, contact_weights=contact_weights, secreted_weights=secreted_weights, predictions=predictions, fine_identities=fine_identities, s2a_lr_by_dataset=s2a_lr_by_dataset)
    identity_scores = [fast_score(term, 0) for term in terms]
    identity_units, identity_t, identity_tint = _unit_summary(decisions, identity_scores)
    if masks is not None:
        mask_list = list(masks)
        count_ge = 0
        for mask in mask_list:
            scores = [fast_score(term, int(mask)) for term in terms]
            _, _, tint = _unit_summary(decisions, scores)
            count_ge += int(tint >= identity_tint)
        size = len(mask_list)
        return {"T": identity_t, "T_int": identity_tint, "C": sum(v["C"] for v in identity_units.values()), "W": sum(v["W"] for v in identity_units.values()), "ties": sum(v["ties"] for v in identity_units.values()), "count_ge": count_ge, "p": count_ge / size if size else np.nan, "group_size": size, "units": identity_units, "terms": terms}
    total_masks = group_size(sister_pair_list)
    count_ge = 0
    unit_matrix = np.zeros((len(decisions), len(identity_units)), dtype=np.int64)
    unit_names = list(identity_units)
    unit_indices = {name: i for i, name in enumerate(unit_names)}
    for row, decision in enumerate(decisions):
        unit_matrix[row, unit_indices[decision.unit]] = 1
    multipliers = np.asarray([2520 // int(identity_units[name]["n_u"]) for name in unit_names], dtype=np.int64)
    bases = np.asarray([term.base_delta for term in terms], dtype=float)
    coeff = np.asarray([term.delta_by_bit for term in terms], dtype=float)
    margin_bases = np.asarray([term.base_margin for term in terms], dtype=float)
    margin_coeff = np.asarray([term.margin_by_bit for term in terms], dtype=float)
    unit_bits = np.asarray([term.unit_bit for term in terms], dtype=int)
    for start in range(0, total_masks, chunk_size):
        stop = min(start + chunk_size, total_masks)
        masks_chunk = np.arange(start, stop, dtype=np.int64)
        bits = ((masks_chunk[:, None] >> np.arange(len(sister_pair_list), dtype=np.int64)) & 1).astype(float)
        deltas = bases[None, :] + bits @ coeff.T
        margins = margin_bases[None, :] + bits @ margin_coeff.T
        if len(unit_bits):
            signs = 1.0 - 2.0 * bits[:, unit_bits]
            deltas *= signs
        tolerances = TIE_RTOL * np.maximum(1.0, margins)
        outcomes = np.where(deltas > tolerances, 1, np.where(deltas < -tolerances, -1, 0)).astype(np.int64)
        unit_scores = outcomes @ unit_matrix
        tint = unit_scores @ multipliers
        count_ge += int(np.count_nonzero(tint >= identity_tint))
    return {"T": identity_t, "T_int": identity_tint, "C": sum(v["C"] for v in identity_units.values()), "W": sum(v["W"] for v in identity_units.values()), "ties": sum(v["ties"] for v in identity_units.values()), "count_ge": count_ge, "p": count_ge / total_masks, "group_size": total_masks, "units": identity_units, "terms": terms}


def enumerate_decisions(
    cells_by_dataset: Mapping[str, pd.DataFrame],
    fine_identities: Mapping[str, set[str]],
) -> tuple[list[Decision], list[tuple[str, str, str]]]:
    pairs = dataset_sister_pairs(fine_identities)
    decisions: list[Decision] = []
    excluded: list[tuple[str, str, str]] = []
    for dataset in DATASET_ORDER:
        cells = cells_by_dataset[dataset].copy()
        cells["cell_id"] = cells["cell_id"].astype(str)
        cells["sample_id"] = cells["sample_id"].astype(str)
        cells["label"] = cells["label"].astype(str)
        fine = fine_identities[dataset]
        for sample_id, embryo in cells.groupby("sample_id", sort=True):
            embryo = embryo.sort_values("cell_id", kind="mergesort")
            labels = set(embryo["label"]) & fine
            for x, y in pairs:
                if x not in fine or y not in fine or x not in labels or y not in labels:
                    continue
                x_cells = embryo.loc[embryo["label"].eq(x), "cell_id"].tolist()
                y_cells = embryo.loc[embryo["label"].eq(y), "cell_id"].tolist()
                if len(x_cells) != 1 or len(y_cells) != 1:
                    excluded.append((dataset, str(sample_id), _unit_name(x, y)))
                    continue
                c1, c2 = x_cells[0], y_cells[0]
                reference = tuple(
                    embryo.loc[embryo["label"].isin(fine) & ~embryo["cell_id"].isin({c1, c2}), "cell_id"].tolist()
                )
                true_labels = dict(zip(embryo["cell_id"], embryo["label"]))
                decisions.append(Decision(dataset, str(sample_id), _unit_name(x, y), x, y, c1, c2, reference, tuple(embryo["cell_id"]), true_labels))
    decisions.sort(key=lambda decision: (DATASET_ORDER.index(decision.dataset), decision.sample_id, decision.x, decision.y))
    return decisions, excluded


def build_units(decisions: Sequence[Decision], sister_pair_list: Sequence[tuple[str, str]]) -> pd.DataFrame:
    counts = pd.Series([decision.unit for decision in decisions]).value_counts()
    rows = []
    bit_lookup = {pair: index for index, pair in enumerate(sister_pair_list)}
    for unit, n in sorted(counts.items(), key=lambda item: (-int(item[1]), item[0])):
        x, y = unit.split("/", 1)
        rows.append({"unit": unit, "bit": bit_lookup.get((x, y)), "n_u": int(n)})
    return pd.DataFrame(rows, columns=["unit", "bit", "n_u"])


def check_scale_counts(
    cells_by_dataset: Mapping[str, pd.DataFrame],
    fine_identities: Mapping[str, set[str]],
    lr_sets: Mapping[str, object],
    expression_columns: Mapping[str, Sequence[str]],
) -> tuple[list[Decision], list[tuple[str, str, str]], list[tuple[str, str]]]:
    for dataset in DATASET_ORDER:
        if len(fine_identities[dataset]) != EXPECTED_FINE_COUNTS[dataset]:
            raise ValueError(f"fine identity count mismatch for {dataset}")
    decisions, excluded = enumerate_decisions(cells_by_dataset, fine_identities)
    observed_decisions = {dataset: sum(decision.dataset == dataset for decision in decisions) for dataset in DATASET_ORDER}
    if observed_decisions != EXPECTED_DECISION_COUNTS:
        raise ValueError(f"decision counts mismatch: {observed_decisions}")
    units = build_units(decisions, dataset_sister_pairs(fine_identities))
    if sorted(units["n_u"].tolist(), reverse=True) != EXPECTED_UNIT_COUNTS:
        raise ValueError("unit counts mismatch")
    pairs = dataset_sister_pairs(fine_identities)
    if len(pairs) != EXPECTED_SISTER_PAIR_COUNT:
        raise ValueError(f"sister bit count mismatch: {len(pairs)}")
    reference_counts = {
        identity: sum(decision.true_labels[cell_id] == identity for decision in decisions for cell_id in decision.reference_cells)
        for identity in ("ABalppa", "ABalppp")
    }
    if reference_counts != EXPECTED_REFERENCE_COUNTS:
        raise ValueError(f"non-decision sister reference counts mismatch: {reference_counts}")
    table = lr_sets["table"]
    if (
        len(table) != EXPECTED_LR_TABLE_COUNTS["table"]
        or len(lr_sets["P"]) != EXPECTED_LR_TABLE_COUNTS["P"]
        or len(lr_sets["Q"]) != EXPECTED_LR_TABLE_COUNTS["Q"]
    ):
        raise ValueError("L-R set counts mismatch")
    retained = {dataset: {name: len(lr_sets["kept"][dataset][name]) for name in ("P", "Q")} for dataset in DATASET_ORDER}
    if retained != EXPECTED_RETAINED_COUNTS:
        raise ValueError(f"L-R header-retention counts mismatch: {retained}")
    if frozenset(excluded) != EXPECTED_EXCLUDED_DECISIONS:
        raise ValueError(f"excluded decision records mismatch: {excluded}")
    return decisions, excluded, pairs


def _metadata(repo_root: Path) -> tuple[str, bool]:
    commit = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], check=True, capture_output=True, text=True).stdout)
    return commit, dirty


def check_entry_gates(
    *,
    git_status: str,
    output_dir: Path,
    incomplete_dir: Path,
    specification_hash: str,
    prediction_hash: str,
) -> None:
    """Pure prerequisite checks used by the entry-gate tests and formal run."""

    if git_status:
        raise RuntimeError("working tree is not clean")
    if specification_hash != EXPECTED_EXTRACT_SHA256:
        raise ValueError("specification SHA-256 mismatch")
    if prediction_hash != EXPECTED_PREDICTIONS_SHA256:
        raise ValueError("M10 predictions SHA-256 mismatch")
    if output_dir.exists():
        raise RuntimeError(f"output directory already exists: {output_dir}")
    if incomplete_dir.exists():
        raise RuntimeError(f"incomplete output directory already exists: {incomplete_dir}")


def entry_gates(repo_root: Path) -> dict[str, object]:
    """Run all pre-expression gates and return metadata for the formal run."""

    status = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], check=True, capture_output=True, text=True).stdout
    if status:
        raise RuntimeError("working tree is not clean")
    specification = repo_root / SPECIFICATION_PATH
    if not specification.is_file():
        raise FileNotFoundError(specification)
    specification_hash = sha256(specification)
    output_dir = repo_root / "runs/m11_contact_cci"
    incomplete = output_dir.parent / ".m11_contact_cci-incomplete"
    if output_dir.exists():
        raise RuntimeError(f"output directory already exists: {output_dir}")
    if incomplete.exists():
        raise RuntimeError(f"incomplete output directory already exists: {incomplete}")
    if specification_hash != EXPECTED_EXTRACT_SHA256:
        raise ValueError(f"specification SHA-256 mismatch: {specification_hash}")
    cshaper_dir = repo_root / "data/reference/cshaper"
    input_hashes = {
        "cshaper": convert_cshaper_frames.verify_sha256sums(cshaper_dir, cshaper_dir / "SHA256SUMS", expected_count=52),
        "cd": convert_cshaper_frames.verify_sha256sums(cshaper_dir / "CD", cshaper_dir / "CD/SHA256SUMS", expected_count=17),
    }
    predictions_path = repo_root / "runs/stage1_benchmark/predictions.csv"
    prediction_hash = sha256(predictions_path)
    check_entry_gates(git_status=status, output_dir=output_dir, incomplete_dir=incomplete, specification_hash=specification_hash, prediction_hash=prediction_hash)
    cells_by_dataset: dict[str, pd.DataFrame] = {}
    fine_identities: dict[str, set[str]] = {}
    expression_columns: dict[str, list[str]] = {}
    for dataset in DATASET_ORDER:
        directory = repo_root / DATASET_DIRECTORIES[dataset]
        cells = pd.read_csv(directory / "cells.csv", dtype=str)
        cells_by_dataset[dataset] = cells
        if dataset == "T16":
            fine_identities[dataset] = set(cells["label"]) - set(T16_GROUP_LABELS)
        else:
            fine_identities[dataset] = set(cells.loc[cells["label_kind"].eq("fine"), "label"])
        expression_columns[dataset] = read_expression_header(directory / "expression.csv")
    lr_table = pd.read_csv(repo_root / "data/reference/derived/lr_pairs.csv")
    lr_sets = load_lr_sets(lr_table, expression_columns)
    decisions, excluded, pairs = check_scale_counts(cells_by_dataset, fine_identities, lr_sets, expression_columns)
    if not excluded:
        raise ValueError("expected excluded decision records")
    return {"input_hashes": input_hashes, "prediction_hash": prediction_hash, "specification_hash": specification_hash, "cells": cells_by_dataset, "fine_identities": fine_identities, "expression_columns": expression_columns, "lr_sets": lr_sets, "decisions": decisions, "excluded": excluded, "pairs": pairs, "output_dir": output_dir, "dirty": False}


def run_analysis(repo_root: Path, gates: Mapping[str, object]) -> Path:
    """Run the post-gate analysis and atomically publish its outputs."""

    output_dir = Path(gates["output_dir"])
    incomplete = output_dir.parent / ".m11_contact_cci-incomplete"
    if output_dir.exists() or incomplete.exists():
        raise RuntimeError("M11 output path already exists")
    incomplete.parent.mkdir(parents=True, exist_ok=True)
    incomplete.mkdir()
    started = time.perf_counter()
    try:
        fine_identities = gates["fine_identities"]
        decisions = gates["decisions"]
        pairs = gates["pairs"]
        lr_sets = gates["lr_sets"]
        embryos = [convert_cshaper_frames.read_embryo(sample_id, repo_root / "data/reference/cshaper") for sample_id in convert_cshaper_frames.SAMPLE_IDS]
        area = compute_area_atlas(sorted(set().union(*fine_identities.values())), embryos)
        coordinates = {sample_id: read_coordinates(repo_root / "data/reference/cshaper/CD" / f"CDSample{sample_id}.txt") for sample_id in convert_cshaper_frames.SAMPLE_IDS}
        distance = compute_distance_atlas(sorted(set().union(*fine_identities.values())), coordinates)
        volume_tables = {dataset: {embryo.sample_id: embryo.volume for embryo in embryos} for dataset in DATASET_ORDER}
        diameters = compute_stage_diameters(fine_identities, volume_tables)
        area_map = _as_weight_map(area, directed=True)
        distance_map = {(row.identity_i, row.identity_j): float(row.d_um) for row in distance.itertuples() if pd.notna(row.d_um)}
        diameter_map = dict(zip(diameters["dataset"], diameters["D_s_um"]))
        secreted_maps = {
            dataset: {
                _pair_key(row.identity_i, row.identity_j): secreted_weight(distance_map.get((row.identity_i, row.identity_j)), float(diameter_map[dataset]))
                for row in distance.itertuples()
            }
            for dataset in DATASET_ORDER
        }
        expressions = load_expression_matrices(repo_root, gates, geometry_ready=True)
        expression_by_dataset = expressions
        p_lr = {dataset: lr_sets["kept"][dataset]["P"] for dataset in DATASET_ORDER}
        q_lr = {dataset: lr_sets["kept"][dataset]["Q"] for dataset in DATASET_ORDER}
        contact_maps = {}
        for dataset in DATASET_ORDER:
            contacts_path = repo_root / FRAME_CONTACT_DIRECTORIES[dataset] / "contacts.csv"
            contacts = pd.read_csv(contacts_path)
            contact_maps[dataset] = contacts
        predictions = pd.read_csv(repo_root / "runs/stage1_benchmark/predictions.csv")
        datasets_fine = fine_identities
        scores_by_method: dict[str, list[Score]] = {}
        for method in ("D1", "D2", "D3", "S3"):
            scores_by_method[method] = []
            for decision in decisions:
                c_map = {_pair_key(row.identity_a, row.identity_b): float(row.contact) for row in contact_maps[decision.dataset].itertuples()}
                scores_by_method[method].append(score_decision(decision, expressions[decision.dataset], p_lr[decision.dataset], method=method, area_weights=area_map, contact_weights=c_map, fine_identities=datasets_fine[decision.dataset], sister_pair_list=pairs))
        scores_by_method["S1"] = []
        for decision in decisions:
            scores_by_method["S1"].append(score_decision(decision, expressions[decision.dataset], p_lr[decision.dataset], method="S1", area_weights=area_map, predictions=predictions, fine_identities=datasets_fine[decision.dataset], sister_pair_list=pairs))
        scores_by_method["S2a"] = []
        scores_by_method["S2b"] = []
        for decision in decisions:
            s2 = score_decision(decision, expressions[decision.dataset], q_lr[decision.dataset], method="S2a", secreted_weights=secreted_maps[decision.dataset], fine_identities=datasets_fine[decision.dataset], sister_pair_list=pairs)
            d3 = scores_by_method["D3"][len(scores_by_method["S2a"])]
            scores_by_method["S2a"].append(s2)
            scores_by_method["S2b"].append(Score(d3.delta + s2.delta, d3.margin + s2.margin, classify_delta(d3.delta + s2.delta, d3.margin + s2.margin)))
        decision_rows = []
        for index, decision in enumerate(decisions):
            c_map = {_pair_key(row.identity_a, row.identity_b): float(row.contact) for row in contact_maps[decision.dataset].itertuples()}
            d0, d0_reason = d0_decision(decision, expressions[decision.dataset], contact_maps[decision.dataset], p_lr[decision.dataset])
            row = {"dataset": decision.dataset, "sample_id": decision.sample_id, "unit": decision.unit, "X": decision.x, "Y": decision.y, "c1": decision.c1, "c2": decision.c2, "n_reference": len(decision.reference_cells), "n_nonzero_reference": geometry_nonzero_reference_count(decision, area_map), "n_exclusive_reference": sum(_exclusive(decision.true_labels[cell], decision.x, decision.y, c_map) for cell in decision.reference_cells), "n_s1_reference": len(_reference_rows(decision, "S1", None, pairs, predictions=predictions, fine_identities=datasets_fine[decision.dataset])), "D0": d0, "D0_reason": d0_reason}
            for method in ("D1", "D2", "D3", "S1", "S2a", "S2b", "S3"):
                score = scores_by_method[method][index]
                row[f"{method}_delta"] = score.delta
                row[f"{method}_M"] = score.margin
                row[f"{method}_call"] = score.call
            decision_rows.append(row)
        decision_frame = pd.DataFrame(decision_rows)
        unit_rows = []
        bit_lookup = {pair: index for index, pair in enumerate(pairs)}
        for method in ("D0", "D1", "D2", "D3", "S1", "S2a", "S2b", "S3"):
            if method == "D0":
                calls = [row["D0"] for row in decision_rows]
            else:
                calls = [score.call for score in scores_by_method[method]]
            by_unit = {}
            for decision, call in zip(decisions, calls):
                item = by_unit.setdefault(decision.unit, {"unit": decision.unit, "bit": bit_lookup.get((decision.x, decision.y)), "method": method, "n_u": 0, "C_u": 0, "W_u": 0, "ties": 0})
                item["n_u"] += 1
                item["C_u"] += int(call > 0)
                item["W_u"] += int(call < 0)
                item["ties"] += int(call == 0)
            for item in by_unit.values():
                item["s_u"] = (item["C_u"] - item["W_u"]) / item["n_u"]
                unit_rows.append(item)
        units_frame = pd.DataFrame(unit_rows)
        primary_result = enumerate_group(decisions, expressions, p_lr, method="D3", sister_pair_list=pairs, area_weights=area_map, fine_identities=datasets_fine)
        _assert_identity_score_calls_match("D3", scores_by_method["D3"], primary_result["terms"])
        secondary_results = {}
        for method in ("D1", "D2", "S1", "S2a", "S2b", "S3"):
            kwargs = {"area_weights": area_map, "predictions": predictions if method == "S1" else None, "fine_identities": datasets_fine}
            if method in {"D1", "D2"}:
                kwargs["contact_weights"] = {
                    dataset: {_pair_key(row.identity_a, row.identity_b): float(row.contact) for row in contact_maps[dataset].itertuples()}
                    for dataset in DATASET_ORDER
                }
            if method in {"S2a", "S2b"}:
                kwargs["secreted_weights"] = secreted_maps
            if method == "S2b":
                result = enumerate_group(decisions, expressions, p_lr, method=method, sister_pair_list=pairs, s2a_lr_by_dataset=q_lr, **kwargs)
            else:
                result = enumerate_group(decisions, expressions, q_lr if method == "S2a" else p_lr, method=method, sister_pair_list=pairs, **kwargs)
            _assert_identity_score_calls_match(method, scores_by_method[method], result["terms"])
            secondary_results[method] = result
        d0_calls = [row["D0"] for row in decision_rows]
        secondary_results["D0"] = _d0_summary(decisions, d0_calls)
        lr_output = lr_sets["table"].copy()
        for dataset in DATASET_ORDER:
            genes = set(gates["expression_columns"][dataset])
            lr_output[f"retained_{dataset}"] = lr_output["set"].isin({"P", "Q"}) & lr_output["ligand"].isin(genes) & lr_output["receptor"].isin(genes)
        output_frames = {
            "geometry_area.csv": area,
            "geometry_distance.csv": distance,
            "stage_diameter.csv": diameters,
            "lr_sets.csv": lr_output,
            "decisions.csv": decision_frame,
            "units.csv": units_frame,
        }
        for filename, frame in output_frames.items():
            frame.to_csv(incomplete / filename, index=False, lineterminator="\n", na_rep="")
        (incomplete / "primary.json").write_text(json.dumps({"method": "D3", **{key: value for key, value in primary_result.items() if key not in {"units", "terms"}}, "alpha": 0.05, "conclusion": "通过" if primary_result["p"] <= 0.05 else "不通过"}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (incomplete / "secondary.json").write_text(json.dumps({method: _secondary_output(method, result) for method, result in secondary_results.items()}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        commit, dirty = _metadata(repo_root)
        input_hashes = dict(gates["input_hashes"])
        data_hashes = {
            f"{dataset}/{filename}": sha256(repo_root / DATASET_DIRECTORIES[dataset] / filename)
            for dataset in DATASET_ORDER
            for filename in ("cells.csv", "expression.csv")
        }
        data_hashes["lr_pairs.csv"] = sha256(repo_root / "data/reference/derived/lr_pairs.csv")
        data_hashes["predictions.csv"] = gates["prediction_hash"]
        data_hashes["cshaper/CD/SOURCE.md"] = sha256(repo_root / "data/reference/cshaper/CD/SOURCE.md")
        data_hashes.update(
            {
                f"derived_cshaper_frames/{dataset}/contacts.csv": sha256(repo_root / FRAME_CONTACT_DIRECTORIES[dataset] / "contacts.csv")
                for dataset in DATASET_ORDER
            }
        )
        input_hashes["data"] = data_hashes
        manifest = {"commit": commit, "dirty": dirty, "specification_extract_sha256": gates["specification_hash"], "input_sha256": input_hashes, "lr_sets_source_rows": {name: lr_sets[name]["source_row"].astype(int).tolist() for name in ("P", "Q")}, "versions": {name: version(name) for name in ("numpy", "pandas", "scipy")}, "geometry_constants": {"xy_um_per_pixel": AREA_XY_UM, "z_um_per_slice": AREA_Z_UM, "voxel_um": VOXEL_UM, "note": "S2 secondary analysis; xy is an empirical conversion"}, "runtime_seconds": time.perf_counter() - started}
        manifest["output_sha256"] = {path.name: sha256(path) for path in incomplete.iterdir() if path.is_file()}
        (incomplete / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        incomplete.replace(output_dir)
    except Exception:
        raise
    return output_dir


def load_expression_matrices(repo_root: Path, gates: Mapping[str, object], *, geometry_ready: bool = False) -> dict[str, pd.DataFrame]:
    """Read expression values only after the non-expression geometry gate is complete."""

    if not geometry_ready:
        raise RuntimeError("expression values require completed geometry gates")
    return {
        dataset: read_expression_values(repo_root / DATASET_DIRECTORIES[dataset] / "expression.csv")
        for dataset in DATASET_ORDER
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    gates = entry_gates(repo_root)
    run_analysis(repo_root, gates)


if __name__ == "__main__":
    main()
