"""Post-hoc distance-kernel sensitivity analysis for M11.

This module consumes the frozen M11 geometry outputs and reuses M11's scoring
and flip-group primitives.  Its entry point is deliberately separate from M11:
the sensitivity analysis is exploratory and never changes the M11 result.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


def _load_contact_cci() -> ModuleType:
    path = Path(__file__).with_name("contact_cci.py")
    spec = importlib.util.spec_from_file_location("m11_contact_cci_sensitivity_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


contact_cci = _load_contact_cci()
read_expression_header = contact_cci.read_expression_header
read_expression_values = contact_cci.read_expression_values
load_lr_sets = contact_cci.load_lr_sets
check_scale_counts = contact_cci.check_scale_counts
score_decision = contact_cci.score_decision
precompute_fast_terms = contact_cci.precompute_fast_terms
fast_score = contact_cci.fast_score
naive_flip_scores = contact_cci.naive_flip_scores
as_weight_map = contact_cci._as_weight_map
pair_key = contact_cci._pair_key
unit_summary = contact_cci._unit_summary
classify_delta = contact_cci.classify_delta
secreted_weight = contact_cci.secreted_weight
FastTerms = contact_cci.FastTerms
TIE_RTOL = contact_cci.TIE_RTOL
DATASET_ORDER = contact_cci.DATASET_ORDER
DATASET_DIRECTORIES = contact_cci.DATASET_DIRECTORIES
T16_GROUP_LABELS = contact_cci.T16_GROUP_LABELS
metadata = contact_cci._metadata


# Published extract of the parent analysis; this post hoc grid is described in Methods 2.5.4.
SPECIFICATION_PATH = "specifications/contact_geometry_test.md"
EXPECTED_EXTRACT_SHA256 = "fdda829b7b82a02275fefd377cb302674380d4d5429c400cfcd0f691e21badcc"
EXPECTED_CONTACT_CCI_SHA256 = "b3849be87cd497efcab862fb6f6f208366ada39f8d5cd9461ed800998b77e752"
EXPECTED_M11_MANIFEST_SHA256 = "0d224dfe8fc9114476377a45f427ceb7c8f0e9ec85e7e683940da5c17322d554"
EXPECTED_DECISION_COUNT = 69
EXPECTED_BIT_COUNT = 21
EXPECTED_P_COUNT = 109
EXPECTED_Q_RETAINED = {"T16": 97, "CY15": 98, "CY28": 98, "CY51": 98}
EXPECTED_REFERENCE_CELLS = 803
EXPECTED_REFERENCE_LOOKUPS = 1606
EXPECTED_FLIPPED_LOOKUPS = 1436
M11_OUTPUT_FILES = (
    "geometry_distance.csv",
    "stage_diameter.csv",
    "geometry_area.csv",
    "primary.json",
    "secondary.json",
)
SENSITIVITY_OUTPUT_FILES = ("grid.csv", "decisions.csv", "weights.csv", "summary.json")
KERNEL_DEFINITIONS = (
    ("E0.25", "E_h", 0.25),
    ("E0.5", "E_h", 0.5),
    ("E1", "E_h", 1.0),
    ("E2", "E_h", 2.0),
    ("E4", "E_h", 4.0),
    ("G200", "G_200", 200.0),
    ("G3600", "G_3600", 3600.0),
)
GRID_ROWS = (
    *(dict(row=f"Q-E{h:g}", lr_set="Q", kernel=f"E{h:g}", param=h) for h in (0.25, 0.5, 1.0, 2.0, 4.0)),
    {"row": "Q-G200", "lr_set": "Q", "kernel": "G200", "param": 200.0},
    {"row": "Q-G3600", "lr_set": "Q", "kernel": "G3600", "param": 3600.0},
    *(dict(row=f"P-E{h:g}", lr_set="P", kernel=f"E{h:g}", param=h) for h in (0.25, 0.5, 1.0, 2.0, 4.0)),
    {"row": "P-G200", "lr_set": "P", "kernel": "G200", "param": 200.0},
    {"row": "P-G3600", "lr_set": "P", "kernel": "G3600", "param": 3600.0},
    {"row": "Xie", "lr_set": "P+Q", "kernel": "G_200+G_3600", "param": None},
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_geometry_inputs(
    distance_path: Path,
    diameter_path: Path,
    area_path: Path,
    primary_path: Path | None = None,
    secondary_path: Path | None = None,
) -> dict[str, object]:
    return {
        "distance": pd.read_csv(distance_path),
        "diameters": pd.read_csv(diameter_path),
        "area": pd.read_csv(area_path),
        "primary": json.loads(primary_path.read_text(encoding="utf-8")) if primary_path is not None else {},
        "secondary": json.loads(secondary_path.read_text(encoding="utf-8")) if secondary_path is not None else {},
    }


def distance_kernel(kernel: str, distance_um: float | None, diameter_um: float | None = None, *, h: float | None = None) -> float:
    if distance_um is None or not np.isfinite(float(distance_um)):
        return 0.0
    distance = float(distance_um)
    if kernel == "E_h":
        if diameter_um is None or h is None or diameter_um <= 0 or h <= 0:
            return 0.0
        return float(2.0 ** (-distance / (float(h) * float(diameter_um))))
    if kernel == "G_200":
        return float(math.exp(-(distance**2) / 200.0))
    if kernel == "G_3600":
        return float(math.exp(-(distance**2) / 3600.0))
    raise ValueError(f"unknown distance kernel: {kernel}")


def _distance_lookup(distance: pd.DataFrame) -> dict[tuple[str, str], float | None]:
    lookup: dict[tuple[str, str], float | None] = {}
    for row in distance.itertuples():
        first, second = str(row.identity_i), str(row.identity_j)
        if first == second:
            continue
        key = pair_key(first, second)
        value = None if pd.isna(row.d_um) else float(row.d_um)
        if key in lookup and lookup[key] is not None and value is not None and lookup[key] != value:
            raise ValueError(f"distance table is not symmetric for {key}")
        if key not in lookup or lookup[key] is None:
            lookup[key] = value
        lookup[(first, second)] = lookup[key]
        lookup[(second, first)] = lookup[key]
    return lookup


def build_kernel_tables(
    distance: pd.DataFrame,
    diameters: pd.DataFrame,
    *,
    identities: Sequence[str] | None = None,
) -> tuple[dict[str, dict[str, dict[tuple[str, str], float]]], dict[tuple[str, str], float | None]]:
    lookup = _distance_lookup(distance)
    if identities is None:
        identities = sorted({str(value) for value in distance["identity_i"]} | {str(value) for value in distance["identity_j"]})
    identity_list = sorted(set(identities))
    all_pairs = [directed_pair for index, first in enumerate(identity_list) for second in identity_list[index + 1 :] for directed_pair in ((first, second), (second, first))]
    diameter_map = {str(row.dataset): float(row.D_s_um) for row in diameters.itertuples()}
    weights: dict[str, dict[str, dict[tuple[str, str], float]]] = {name: {} for name, _, _ in KERNEL_DEFINITIONS}
    for kernel_name, formula, parameter in KERNEL_DEFINITIONS:
        for dataset, diameter in diameter_map.items():
            weights[kernel_name][dataset] = {
                key: distance_kernel(formula, lookup.get(key), diameter, h=parameter if formula == "E_h" else None)
                for key in all_pairs
            }
    return weights, lookup


def distance_coverage(
    decisions: Sequence[contact_cci.Decision],
    pairs: Sequence[tuple[str, str]],
    distance_lookup: Mapping[tuple[str, str], float | None],
) -> dict[str, int]:
    sisters = {identity: sibling for first, second in pairs for identity, sibling in ((first, second), (second, first))}
    reference_cells = sum(len(decision.reference_cells) for decision in decisions)
    reference_lookups = 0
    reference_missing = 0
    flipped_lookups = 0
    flipped_missing = 0
    for decision in decisions:
        for cell_id in decision.reference_cells:
            identity = decision.true_labels[cell_id]
            for candidate in (decision.x, decision.y):
                reference_lookups += 1
                if distance_lookup.get(pair_key(identity, candidate)) is None:
                    reference_missing += 1
            if identity in sisters:
                sibling = sisters[identity]
                for candidate in (decision.x, decision.y):
                    flipped_lookups += 1
                    if distance_lookup.get(pair_key(sibling, candidate)) is None:
                        flipped_missing += 1
    return {
        "reference_cells": reference_cells,
        "reference_lookups": reference_lookups,
        "reference_missing": reference_missing,
        "flipped_lookups": flipped_lookups,
        "flipped_missing": flipped_missing,
    }


def combine_fast_terms(left: Sequence[FastTerms], right: Sequence[FastTerms]) -> list[FastTerms]:
    if len(left) != len(right):
        raise ValueError("cannot combine fast terms of different lengths")
    return [
        FastTerms(a.base_delta + b.base_delta, a.delta_by_bit + b.delta_by_bit, a.base_margin + b.base_margin, a.margin_by_bit + b.margin_by_bit, a.unit_bit)
        for a, b in zip(left, right)
    ]


def _combine_scores(left: Sequence[contact_cci.Score], right: Sequence[contact_cci.Score]) -> list[contact_cci.Score]:
    return [contact_cci.Score(a.delta + b.delta, a.margin + b.margin, classify_delta(a.delta + b.delta, a.margin + b.margin)) for a, b in zip(left, right)]


def xie_naive_scores(
    decisions: Sequence[contact_cci.Decision],
    expressions: Mapping[str, pd.DataFrame],
    p_lr: Mapping[str, pd.DataFrame],
    q_lr: Mapping[str, pd.DataFrame],
    p_weights: Mapping[str, Mapping[tuple[str, str], float]],
    q_weights: Mapping[str, Mapping[tuple[str, str], float]],
    *,
    mask: int,
    sister_pair_list: Sequence[tuple[str, str]],
    fine_identities: Mapping[str, set[str]],
) -> list[contact_cci.Score]:
    p_scores = naive_flip_scores(decisions, expressions, p_lr, method="S2a", mask=mask, sister_pair_list=sister_pair_list, secreted_weights=p_weights, fine_identities=fine_identities)
    q_scores = naive_flip_scores(decisions, expressions, q_lr, method="S2a", mask=mask, sister_pair_list=sister_pair_list, secreted_weights=q_weights, fine_identities=fine_identities)
    return _combine_scores(p_scores, q_scores)


def _unit_matrices(decisions: Sequence[contact_cci.Decision]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    unit_names: list[str] = []
    unit_n: dict[str, int] = {}
    for decision in decisions:
        if decision.unit not in unit_n:
            unit_names.append(decision.unit)
            unit_n[decision.unit] = 0
        unit_n[decision.unit] += 1
    unit_indices = {name: index for index, name in enumerate(unit_names)}
    matrix = np.zeros((len(decisions), len(unit_names)), dtype=np.int64)
    for row, decision in enumerate(decisions):
        matrix[row, unit_indices[decision.unit]] = 1
    multipliers = np.asarray([2520 // unit_n[name] for name in unit_names], dtype=np.int64)
    return matrix, multipliers, unit_names


def _family_tints_for_masks(
    terms_by_row: Mapping[str, Sequence[FastTerms]],
    decisions: Sequence[contact_cci.Decision],
    pairs: Sequence[tuple[str, str]],
    masks: Sequence[int],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    mask_array = np.asarray(list(masks), dtype=np.int64)
    bits = np.zeros((len(mask_array), len(pairs)), dtype=float)
    if pairs:
        bits = ((mask_array[:, None] >> np.arange(len(pairs), dtype=np.int64)) & 1).astype(float)
    unit_matrix, multipliers, _ = _unit_matrices(decisions)
    tints: dict[str, np.ndarray] = {}
    for row_name, terms in terms_by_row.items():
        if len(terms) != len(decisions):
            raise ValueError(f"term count mismatch for {row_name}")
        bases = np.asarray([term.base_delta for term in terms], dtype=float)
        coefficients = np.asarray([term.delta_by_bit for term in terms], dtype=float)
        margin_bases = np.asarray([term.base_margin for term in terms], dtype=float)
        margin_coefficients = np.asarray([term.margin_by_bit for term in terms], dtype=float)
        unit_bits = np.asarray([term.unit_bit for term in terms], dtype=int)
        deltas = bases[None, :] + bits @ coefficients.T
        margins = margin_bases[None, :] + bits @ margin_coefficients.T
        signs = np.ones_like(deltas)
        valid_unit_bits = unit_bits >= 0
        if np.any(valid_unit_bits):
            signs[:, valid_unit_bits] = 1.0 - 2.0 * bits[:, unit_bits[valid_unit_bits]]
        deltas *= signs
        tolerances = TIE_RTOL * np.maximum(1.0, margins)
        outcomes = np.where(deltas > tolerances, 1, np.where(deltas < -tolerances, -1, 0)).astype(np.int64)
        unit_scores = outcomes @ unit_matrix
        tints[row_name] = np.asarray(unit_scores @ multipliers, dtype=np.int64)
    max_tints = np.max(np.vstack([tints[row_name] for row_name in terms_by_row]), axis=0) if terms_by_row else np.zeros(len(mask_array), dtype=np.int64)
    return tints, max_tints


def evaluate_family_masks(
    terms_by_row: Mapping[str, Sequence[FastTerms]],
    decisions: Sequence[contact_cci.Decision],
    pairs: Sequence[tuple[str, str]],
    masks: Iterable[int],
) -> dict[str, object]:
    mask_list = [int(mask) for mask in masks]
    tints, max_tints = _family_tints_for_masks(terms_by_row, decisions, pairs, mask_list)
    return {"masks": mask_list, "tints": {row: [int(value) for value in values] for row, values in tints.items()}, "tmax": [int(value) for value in max_tints]}


def enumerate_family(
    terms_by_row: Mapping[str, Sequence[FastTerms]],
    decisions: Sequence[contact_cci.Decision],
    pairs: Sequence[tuple[str, str]],
    *,
    chunk_size: int = 8192,
) -> dict[str, object]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not terms_by_row:
        raise ValueError("family must contain at least one row")
    row_names = list(terms_by_row)
    observed: dict[str, dict[str, object]] = {}
    for row_name, terms in terms_by_row.items():
        scores = [fast_score(term, 0) for term in terms]
        units, total, tint = unit_summary(decisions, scores)
        observed[row_name] = {
            "row": row_name,
            "C": sum(item["C"] for item in units.values()),
            "W": sum(item["W"] for item in units.values()),
            "ties": sum(item["ties"] for item in units.values()),
            "T": total,
            "T_int": tint,
            "count_ge": 0,
            "p": 0.0,
            "count_ge_adj": 0,
            "p_adj": 0.0,
            "in_family": True,
        }
    group_size = 1 << len(pairs)
    count_ge = {row_name: 0 for row_name in row_names}
    count_ge_adj = {row_name: 0 for row_name in row_names}
    for start in range(0, group_size, chunk_size):
        stop = min(start + chunk_size, group_size)
        masks = np.arange(start, stop, dtype=np.int64)
        tints, max_tints = _family_tints_for_masks(terms_by_row, decisions, pairs, masks)
        if start == 0:
            for row_name in row_names:
                if int(tints[row_name][0]) != int(observed[row_name]["T_int"]):
                    raise ValueError(f"mask zero does not reproduce observed T_int for {row_name}")
        for row_name in row_names:
            count_ge[row_name] += int(np.count_nonzero(tints[row_name] >= int(observed[row_name]["T_int"])))
            count_ge_adj[row_name] += int(np.count_nonzero(max_tints >= int(observed[row_name]["T_int"])))
    rows = []
    for row_name in row_names:
        row = dict(observed[row_name])
        row["count_ge"] = count_ge[row_name]
        row["p"] = count_ge[row_name] / group_size
        row["count_ge_adj"] = count_ge_adj[row_name]
        row["p_adj"] = count_ge_adj[row_name] / group_size
        rows.append(row)
    max_observed = max(int(row["T_int"]) for row in rows)
    best_rows = [str(row["row"]) for row in rows if int(row["T_int"]) == max_observed]
    return {
        "family_size": len(rows),
        "group_size": group_size,
        "rows": rows,
        "max_observed_T_int": max_observed,
        "best_rows": best_rows,
        "best_row": best_rows[0],
        "family_adjusted_p": min(float(row["p_adj"]) for row in rows),
    }


def _read_cells_and_headers(repo_root: Path) -> tuple[dict[str, pd.DataFrame], dict[str, set[str]], dict[str, list[str]]]:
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
    return cells_by_dataset, fine_identities, expression_columns


def _check_retained_counts(lr_sets: Mapping[str, object]) -> dict[str, dict[str, int]]:
    return {dataset: {name: len(lr_sets["kept"][dataset][name]) for name in ("P", "Q")} for dataset in DATASET_ORDER}


def entry_gates(repo_root: Path) -> dict[str, object]:
    status = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], check=True, capture_output=True, text=True).stdout
    if status:
        raise RuntimeError("working tree is not clean")
    contact_path = repo_root / "examples/c_elegans/contact_cci.py"
    if sha256(contact_path) != EXPECTED_CONTACT_CCI_SHA256:
        raise ValueError("contact_cci.py SHA-256 mismatch")
    specification_path = repo_root / SPECIFICATION_PATH
    if not specification_path.is_file():
        raise FileNotFoundError(specification_path)
    specification_hash = sha256(specification_path)
    if specification_hash != EXPECTED_EXTRACT_SHA256:
        raise ValueError("parent specification extract SHA-256 mismatch")
    m11_dir = repo_root / "runs/m11_contact_cci"
    m11_manifest_path = m11_dir / "run_manifest.json"
    if sha256(m11_manifest_path) != EXPECTED_M11_MANIFEST_SHA256:
        raise ValueError("M11 manifest SHA-256 mismatch")
    m11_manifest = json.loads(m11_manifest_path.read_text(encoding="utf-8"))
    output_hashes = m11_manifest.get("output_sha256", {})
    for filename in M11_OUTPUT_FILES:
        path = m11_dir / filename
        if filename not in output_hashes or sha256(path) != output_hashes[filename]:
            raise ValueError(f"M11 output hash mismatch: {filename}")
    output_dir = repo_root / "runs/m11_sensitivity"
    incomplete = output_dir.parent / ".m11_sensitivity-incomplete"
    if output_dir.exists() or incomplete.exists():
        raise RuntimeError("sensitivity output path already exists")
    cells_by_dataset, fine_identities, expression_columns = _read_cells_and_headers(repo_root)
    lr_table = pd.read_csv(repo_root / "data/reference/derived/lr_pairs.csv")
    lr_sets = load_lr_sets(lr_table, expression_columns)
    decisions, excluded, pairs = check_scale_counts(cells_by_dataset, fine_identities, lr_sets, expression_columns)
    retained = _check_retained_counts(lr_sets)
    if len(decisions) != EXPECTED_DECISION_COUNT:
        raise ValueError(f"decision count mismatch: {len(decisions)}")
    if len(pairs) != EXPECTED_BIT_COUNT:
        raise ValueError(f"sister bit count mismatch: {len(pairs)}")
    if len(lr_sets["P"]) != EXPECTED_P_COUNT or retained != {dataset: {"P": EXPECTED_P_COUNT, "Q": EXPECTED_Q_RETAINED[dataset]} for dataset in DATASET_ORDER}:
        raise ValueError("L-R retention counts mismatch")
    geometry = read_geometry_inputs(
        m11_dir / "geometry_distance.csv",
        m11_dir / "stage_diameter.csv",
        m11_dir / "geometry_area.csv",
        m11_dir / "primary.json",
        m11_dir / "secondary.json",
    )
    identities = sorted(set().union(*fine_identities.values()))
    weights_by_kernel, distance_lookup = build_kernel_tables(geometry["distance"], geometry["diameters"], identities=identities)
    coverage = distance_coverage(decisions, pairs, distance_lookup)
    if coverage["reference_cells"] != EXPECTED_REFERENCE_CELLS or coverage["reference_lookups"] != EXPECTED_REFERENCE_LOOKUPS or coverage["flipped_lookups"] != EXPECTED_FLIPPED_LOOKUPS:
        raise ValueError(f"distance coverage count mismatch: {coverage}")
    if coverage["reference_missing"] or coverage["flipped_missing"]:
        raise ValueError(f"distance coverage has missing values: {coverage}")
    input_hashes = {
        "m11_manifest": sha256(m11_manifest_path),
        "m11_outputs": {filename: sha256(m11_dir / filename) for filename in M11_OUTPUT_FILES},
        "cells": {dataset: sha256(repo_root / DATASET_DIRECTORIES[dataset] / "cells.csv") for dataset in DATASET_ORDER},
        "lr_pairs.csv": sha256(repo_root / "data/reference/derived/lr_pairs.csv"),
    }
    return {
        "output_dir": output_dir,
        "incomplete_dir": incomplete,
        "specification_hash": specification_hash,
        "contact_cci_hash": EXPECTED_CONTACT_CCI_SHA256,
        "m11_manifest_hash": EXPECTED_M11_MANIFEST_SHA256,
        "m11_manifest": m11_manifest,
        "m11_primary": geometry["primary"],
        "m11_secondary": geometry["secondary"],
        "cells": cells_by_dataset,
        "fine_identities": fine_identities,
        "expression_columns": expression_columns,
        "lr_sets": lr_sets,
        "decisions": decisions,
        "excluded": excluded,
        "pairs": pairs,
        "geometry": geometry,
        "weights_by_kernel": weights_by_kernel,
        "distance_lookup": distance_lookup,
        "coverage": coverage,
        "input_hashes": input_hashes,
    }


def _load_expression_matrices(repo_root: Path, gates: Mapping[str, object]) -> dict[str, pd.DataFrame]:
    return {dataset: read_expression_values(repo_root / DATASET_DIRECTORIES[dataset] / "expression.csv") for dataset in DATASET_ORDER}


def check_reproduction(
    *,
    q_e1: Mapping[str, object],
    q_e1_expected: Mapping[str, object],
    d3: Mapping[str, object],
    d3_expected: Mapping[str, object],
    identity_calls: Mapping[str, tuple[Sequence[int], Sequence[int]]],
) -> dict[str, object]:
    fields = ("C", "W", "ties", "T_int", "count_ge")
    for label, observed, expected in (("Q-E1", q_e1, q_e1_expected), ("D3", d3, d3_expected)):
        for field in fields:
            if observed.get(field) != expected.get(field):
                raise ValueError(f"reproduction mismatch for {label}: {field}")
    for row, (fast_calls, score_calls) in identity_calls.items():
        if list(fast_calls) != list(score_calls):
            raise ValueError(f"identity reproduction mismatch for {row}")
    return {"Q-E1": dict(q_e1), "D3": dict(d3), "identity_rows": sorted(identity_calls)}


def _grid_row_terms(
    decisions: Sequence[contact_cci.Decision],
    expressions: Mapping[str, pd.DataFrame],
    lr_sets: Mapping[str, pd.DataFrame],
    fine_identities: Mapping[str, set[str]],
    pairs: Sequence[tuple[str, str]],
    weights_by_kernel: Mapping[str, Mapping[str, Mapping[tuple[str, str], float]]],
) -> dict[str, list[FastTerms]]:
    terms: dict[str, list[FastTerms]] = {}
    for spec in GRID_ROWS:
        if spec["row"] == "Xie":
            p_terms = precompute_fast_terms(decisions, expressions, lr_sets["P"], method="S2a", sister_pair_list=pairs, secreted_weights=weights_by_kernel["G200"], fine_identities=fine_identities)
            q_terms = precompute_fast_terms(decisions, expressions, lr_sets["Q"], method="S2a", sister_pair_list=pairs, secreted_weights=weights_by_kernel["G3600"], fine_identities=fine_identities)
            terms[spec["row"]] = combine_fast_terms(p_terms, q_terms)
        else:
            terms[spec["row"]] = precompute_fast_terms(
                decisions,
                expressions,
                lr_sets[spec["lr_set"]],
                method="S2a",
                sister_pair_list=pairs,
                secreted_weights=weights_by_kernel[spec["kernel"]],
                fine_identities=fine_identities,
            )
    return terms


def _row_scores(
    row_name: str,
    decisions: Sequence[contact_cci.Decision],
    expressions: Mapping[str, pd.DataFrame],
    lr_sets: Mapping[str, pd.DataFrame],
    fine_identities: Mapping[str, set[str]],
    pairs: Sequence[tuple[str, str]],
    weights_by_kernel: Mapping[str, Mapping[str, Mapping[tuple[str, str], float]]],
    area_weights: Mapping[tuple[str, str], float],
) -> list[contact_cci.Score]:
    if row_name == "Xie":
        return xie_naive_scores(decisions, expressions, lr_sets["P"], lr_sets["Q"], weights_by_kernel["G200"], weights_by_kernel["G3600"], mask=0, sister_pair_list=pairs, fine_identities=fine_identities)
    spec = next(spec for spec in GRID_ROWS if spec["row"] == row_name)
    return [
        score_decision(
            decision,
            expressions[decision.dataset],
            lr_sets[spec["lr_set"]][decision.dataset],
            method="S2a",
            secreted_weights=weights_by_kernel[spec["kernel"]][decision.dataset],
            fine_identities=fine_identities[decision.dataset],
            sister_pair_list=pairs,
        )
        for decision in decisions
    ]


def _weight_summary(
    decisions: Sequence[contact_cci.Decision],
    weights_by_kernel: Mapping[str, Mapping[str, Mapping[tuple[str, str], float]]],
) -> pd.DataFrame:
    rows = []
    for kernel_name, _, _ in KERNEL_DEFINITIONS:
        for dataset in DATASET_ORDER:
            differences = []
            for decision in decisions:
                if decision.dataset != dataset:
                    continue
                for cell_id in decision.reference_cells:
                    identity = decision.true_labels[cell_id]
                    differences.append(abs(weights_by_kernel[kernel_name][dataset].get(pair_key(identity, decision.x), 0.0) - weights_by_kernel[kernel_name][dataset].get(pair_key(identity, decision.y), 0.0)))
            values = np.asarray(differences, dtype=float)
            rows.append(
                {
                    "kernel": kernel_name,
                    "dataset": dataset,
                    "n_reference": int(values.size),
                    "median_abs_diff": float(np.median(values)),
                    "q90_abs_diff": float(np.quantile(values, 0.9)),
                    "max_abs_diff": float(np.max(values)),
                    "nonzero_fraction": float(np.mean(values > 0.0)),
                }
            )
    return pd.DataFrame(rows, columns=["kernel", "dataset", "n_reference", "median_abs_diff", "q90_abs_diff", "max_abs_diff", "nonzero_fraction"])


def run_analysis(repo_root: Path, gates: Mapping[str, object]) -> Path:
    output_dir = Path(gates["output_dir"])
    incomplete = Path(gates["incomplete_dir"])
    if output_dir.exists() or incomplete.exists():
        raise RuntimeError("sensitivity output path already exists")
    incomplete.parent.mkdir(parents=True, exist_ok=True)
    incomplete.mkdir()
    started = time.perf_counter()
    try:
        expressions = _load_expression_matrices(repo_root, gates)
        decisions = gates["decisions"]
        fine_identities = gates["fine_identities"]
        pairs = gates["pairs"]
        lr_sets = {name: {dataset: gates["lr_sets"]["kept"][dataset][name] for dataset in DATASET_ORDER} for name in ("P", "Q")}
        weights_by_kernel = gates["weights_by_kernel"]
        terms_by_row = _grid_row_terms(decisions, expressions, lr_sets, fine_identities, pairs, weights_by_kernel)
        family = enumerate_family(terms_by_row, decisions, pairs)
        area_weights = as_weight_map(gates["geometry"]["area"], directed=True)
        d3_result = contact_cci.enumerate_group(decisions, expressions, lr_sets["P"], method="D3", sister_pair_list=pairs, area_weights=area_weights, fine_identities=fine_identities)
        identity_calls = {}
        for row_name, terms in terms_by_row.items():
            fast_calls = [fast_score(term, 0).call for term in terms]
            score_calls = [score.call for score in _row_scores(row_name, decisions, expressions, lr_sets, fine_identities, pairs, weights_by_kernel, area_weights)]
            identity_calls[row_name] = (fast_calls, score_calls)
        d3_scores = [score_decision(decision, expressions[decision.dataset], lr_sets["P"][decision.dataset], method="D3", area_weights=area_weights, fine_identities=fine_identities[decision.dataset], sister_pair_list=pairs) for decision in decisions]
        identity_calls["D3"] = ([fast_score(term, 0).call for term in d3_result["terms"]], [score.call for score in d3_scores])
        family_rows = {row["row"]: row for row in family["rows"]}
        q_e1_expected = gates["m11_secondary"]["S2a"]
        d3_expected = gates["m11_primary"]
        q_e1_observed = family_rows["Q-E1"]
        d3_observed = {field: d3_result[field] for field in ("C", "W", "ties", "T_int", "count_ge")}
        reproduction = check_reproduction(q_e1=q_e1_observed, q_e1_expected=q_e1_expected, d3=d3_observed, d3_expected=d3_expected, identity_calls=identity_calls)
        grid_rows = []
        for spec in GRID_ROWS:
            row = dict(family_rows[spec["row"]])
            row.update({"lr_set": spec["lr_set"], "kernel": spec["kernel"], "param": spec["param"]})
            grid_rows.append(row)
        grid_rows.append({"row": "D3", "lr_set": "P", "kernel": "area", "param": None, "C": d3_result["C"], "W": d3_result["W"], "ties": d3_result["ties"], "T": d3_result["T"], "T_int": d3_result["T_int"], "count_ge": d3_result["count_ge"], "p": d3_result["p"], "count_ge_adj": None, "p_adj": None, "in_family": False})
        grid_frame = pd.DataFrame(grid_rows, columns=["row", "lr_set", "kernel", "param", "C", "W", "ties", "T", "T_int", "count_ge", "p", "count_ge_adj", "p_adj", "in_family"])
        score_rows = []
        for row_name, terms in terms_by_row.items():
            scores = [fast_score(term, 0) for term in terms]
            for decision, score in zip(decisions, scores):
                score_rows.append({"row": row_name, "dataset": decision.dataset, "sample_id": decision.sample_id, "unit": decision.unit, "X": decision.x, "Y": decision.y, "c1": decision.c1, "c2": decision.c2, "delta": score.delta, "M": score.margin, "call": score.call})
        for decision, score in zip(decisions, d3_scores):
            score_rows.append({"row": "D3", "dataset": decision.dataset, "sample_id": decision.sample_id, "unit": decision.unit, "X": decision.x, "Y": decision.y, "c1": decision.c1, "c2": decision.c2, "delta": score.delta, "M": score.margin, "call": score.call})
        decisions_frame = pd.DataFrame(score_rows, columns=["row", "dataset", "sample_id", "unit", "X", "Y", "c1", "c2", "delta", "M", "call"])
        weights_frame = _weight_summary(decisions, weights_by_kernel)
        summary = {
            "family_size": family["family_size"],
            "group_size": family["group_size"],
            "max_observed_T_int": family["max_observed_T_int"],
            "best_row": family["best_row"],
            "best_rows": family["best_rows"],
            "family_adjusted_p": family["family_adjusted_p"],
            "rows": [{"row": row["row"], "T_int": row["T_int"], "p": row["p"], "p_adj": row["p_adj"]} for row in family["rows"]],
            "reproduction_checks": reproduction,
            "description": "post hoc exploratory; does not change M11 conclusions",
        }
        grid_frame.to_csv(incomplete / "grid.csv", index=False, lineterminator="\n", na_rep="")
        decisions_frame.to_csv(incomplete / "decisions.csv", index=False, lineterminator="\n", na_rep="")
        weights_frame.to_csv(incomplete / "weights.csv", index=False, lineterminator="\n", na_rep="")
        (incomplete / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        commit, dirty = metadata(repo_root)
        input_hashes = dict(gates["input_hashes"])
        input_hashes["expression"] = {dataset: sha256(repo_root / DATASET_DIRECTORIES[dataset] / "expression.csv") for dataset in DATASET_ORDER}
        manifest = {
            "commit": commit,
            "dirty": dirty,
            "parent_specification_extract_sha256": gates["specification_hash"],
            "contact_cci_sha256": gates["contact_cci_hash"],
            "m11_manifest_sha256": gates["m11_manifest_hash"],
            "input_sha256": input_hashes,
            "versions": {name: version(name) for name in ("numpy", "pandas", "scipy")},
            "runtime_seconds": time.perf_counter() - started,
        }
        manifest["output_sha256"] = {name: sha256(incomplete / name) for name in SENSITIVITY_OUTPUT_FILES}
        (incomplete / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        incomplete.replace(output_dir)
    except Exception:
        raise
    return output_dir


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    gates = entry_gates(repo_root)
    run_analysis(repo_root, gates)


if __name__ == "__main__":
    main()
