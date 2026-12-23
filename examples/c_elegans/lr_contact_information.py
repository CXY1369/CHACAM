"""M7: identity-level L-R contact information with sister-direction nulls."""

import hashlib
import importlib.util
import itertools
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


MODULE_DIR = Path(__file__).resolve().parent
M6_PATH = MODULE_DIR / "pseudo_ambiguity.py"
_M6_SPEC = importlib.util.spec_from_file_location("pseudo_ambiguity", M6_PATH)
if _M6_SPEC is None or _M6_SPEC.loader is None:
    raise ImportError(f"cannot import M6 reader from {M6_PATH}")
_M6 = importlib.util.module_from_spec(_M6_SPEC)
sys.modules.setdefault("pseudo_ambiguity", _M6)
_M6_SPEC.loader.exec_module(_M6)
_load_stage_dataset = _M6._load_stage_dataset


SEED = 20261029
B = 999
K_VALUES = (10, 50, 200, 1000)
KMAX = 1000
DATASET_ORDER = (
    ("Tintori 16", 16, "data/reference/derived"),
    ("Cole-Yanai", 15, "data/reference/derived_cole_yanai/stage15"),
    ("Cole-Yanai", 28, "data/reference/derived_cole_yanai/stage28"),
    ("Cole-Yanai", 51, "data/reference/derived_cole_yanai/stage51"),
)


@dataclass(frozen=True)
class LineageNode:
    name: str
    children: tuple[str, str]
    depth: int


@dataclass
class CandidateIndexData:
    genes: tuple[str, ...]
    rows: dict[str, np.ndarray]
    cols: dict[str, np.ndarray]


@dataclass
class StageState:
    dataset: str
    stage: int
    cells: pd.DataFrame
    expression: pd.DataFrame
    identity_expression: pd.DataFrame
    lr_pairs: pd.DataFrame
    contacts: pd.DataFrame
    fine_labels: tuple[str, ...]
    h_genes: tuple[str, ...]
    layers: dict[str, list[tuple[str, str]]]
    nodes: list[LineageNode]
    candidate_indices: CandidateIndexData | None = None
    candidate_expression: np.ndarray | None = None
    contact_first: np.ndarray | None = None
    contact_second: np.ndarray | None = None
    contact_values: np.ndarray | None = None


def _canonical_pair(first: object, second: object) -> tuple[str, str]:
    return tuple(sorted((str(first), str(second))))  # type: ignore[return-value]


def _normalise_contacts(contacts: pd.DataFrame, identities: Iterable[str]) -> pd.DataFrame:
    identity_set = set(str(identity) for identity in identities)
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for row in contacts.to_dict(orient="records"):
        first, second = _canonical_pair(row["identity_a"], row["identity_b"])
        if first == second or first not in identity_set or second not in identity_set:
            continue
        contact = int(row["contact"])
        if contact not in {0, 1}:
            continue
        if (first, second) in seen:
            continue
        seen.add((first, second))
        rows.append({"identity_a": first, "identity_b": second, "contact": contact})
    rows.sort(key=lambda row: (str(row["identity_a"]), str(row["identity_b"])))
    return pd.DataFrame(rows, columns=["identity_a", "identity_b", "contact"])


def identity_mean_expression(
    cells: pd.DataFrame,
    expression: pd.DataFrame,
    fine_labels: Iterable[str],
) -> pd.DataFrame:
    """Average every fine identity over all of its cells, retaining duplicate cells."""

    expression = expression.copy()
    expression.index = expression.index.astype(str)
    labels = cells["label"].astype(str)
    rows = []
    names = sorted(set(str(label) for label in fine_labels))
    for label in names:
        cell_ids = cells.index[labels.eq(label)].astype(str)
        rows.append(expression.loc[cell_ids].mean(axis=0) if len(cell_ids) else pd.Series(np.nan, index=expression.columns))
    result = pd.DataFrame(rows, index=names, columns=expression.columns)
    if result.isna().any().any():
        raise ValueError("fine identity has no expression rows")
    return result.astype(float)


def select_high_variance_genes(
    identity_expression: pd.DataFrame,
    required_genes: Iterable[str] = (),
    *,
    max_genes: int = 2000,
) -> list[str]:
    """Select positive-variance genes, then union the required L-R genes."""

    expression = identity_expression.astype(float)
    variances = expression.var(axis=0, ddof=0)
    ranked = sorted(
        (str(gene) for gene, variance in variances.items() if float(variance) > 0.0),
        key=lambda gene: (-float(variances[gene]), gene),
    )
    selected = ranked[:max_genes]
    selected.extend(str(gene) for gene in sorted(set(required_genes)) if str(gene) not in selected)
    return list(dict.fromkeys(selected))


def build_candidate_layers(
    lr_pairs: pd.DataFrame,
    expression_columns: Iterable[str],
    h_genes: Iterable[str],
) -> dict[str, list[tuple[str, str]]]:
    """Build a/b/c candidate pools, collecting roles before unordered deduplication."""

    genes = {str(gene) for gene in expression_columns}
    filtered_rows = [
        (str(row["ligand"]), str(row["receptor"]))
        for row in lr_pairs.to_dict(orient="records")
        if str(row["ligand"]) in genes and str(row["receptor"]) in genes
    ]
    ligands = {ligand for ligand, _receptor in filtered_rows}
    receptors = {receptor for _ligand, receptor in filtered_rows}
    a: list[tuple[str, str]] = []
    seen_a: set[tuple[str, str]] = set()
    for ligand, receptor in filtered_rows:
        pair = _canonical_pair(ligand, receptor)
        if pair not in seen_a:
            a.append(pair)
            seen_a.add(pair)
    b = sorted({_canonical_pair(ligand, receptor) for ligand in ligands for receptor in receptors})
    h = {str(gene) for gene in h_genes if str(gene) in genes}
    c = sorted(set(b) | {(first, second) for first, second in itertools.combinations(sorted(h), 2)})
    return {"a": a, "b": b, "c": c}


def _prepare_candidate_indices(
    candidate_layers: Mapping[str, Sequence[tuple[str, str]]],
    expression_columns: Iterable[str],
) -> CandidateIndexData:
    """Prepare one sorted gene axis and per-tier indices without changing candidate order."""

    expression_genes = {str(gene) for gene in expression_columns}
    genes = tuple(
        sorted(
            {
                gene
                for candidates in candidate_layers.values()
                for pair in candidates
                for gene in pair
                if str(gene) in expression_genes
            }
        )
    )
    positions = {gene: index for index, gene in enumerate(genes)}
    rows: dict[str, np.ndarray] = {}
    cols: dict[str, np.ndarray] = {}
    for tier in ("a", "b", "c"):
        candidates = candidate_layers[tier]
        rows[tier] = np.asarray([positions[first] for first, _second in candidates], dtype=np.int32)
        cols[tier] = np.asarray([positions[second] for _first, second in candidates], dtype=np.int32)
    return CandidateIndexData(genes=genes, rows=rows, cols=cols)


def compute_effect_matrix(
    identity_expression: pd.DataFrame,
    training_contacts: pd.DataFrame,
    genes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute E.T @ (A1/n1 - A0/n0) @ E once for one training set."""

    expression = identity_expression.copy()
    expression.index = expression.index.astype(str)
    expression.columns = expression.columns.astype(str)
    if genes is not None:
        columns = [str(gene) for gene in genes]
        expression = expression.loc[:, columns]
    else:
        columns = list(expression.columns)
    contacts = _normalise_contacts(training_contacts, expression.index)
    n = len(expression.index)
    index = {name: position for position, name in enumerate(expression.index)}
    a1 = np.zeros((n, n), dtype=float)
    a0 = np.zeros((n, n), dtype=float)
    for row in contacts.itertuples(index=False):
        first = index[row.identity_a]
        second = index[row.identity_b]
        target = a1 if int(row.contact) == 1 else a0
        target[first, second] = 1.0
        target[second, first] = 1.0
    n1 = int(np.count_nonzero(a1) // 2)
    n0 = int(np.count_nonzero(a0) // 2)
    if n1 == 0 or n0 == 0:
        return pd.DataFrame(0.0, index=columns, columns=columns)
    values = expression.to_numpy(dtype=float)
    weights = a1 / n1 - a0 / n0
    effect = values.T @ weights @ values
    return pd.DataFrame(effect, index=columns, columns=columns)


def _candidate_effects(effect_matrix: pd.DataFrame, candidates: Sequence[tuple[str, str]]) -> np.ndarray:
    if not candidates:
        return np.empty(0, dtype=float)
    row_positions = effect_matrix.index.get_indexer([first for first, _second in candidates])
    column_positions = effect_matrix.columns.get_indexer([second for _first, second in candidates])
    if (row_positions < 0).any() or (column_positions < 0).any():
        raise KeyError("candidate gene is absent from effect matrix")
    matrix = effect_matrix.to_numpy(copy=False)
    return np.asarray(matrix[row_positions, column_positions], dtype=float)


def select_candidates(
    effect_matrix: pd.DataFrame,
    candidates: Sequence[tuple[str, str]],
    top_k: int,
) -> list[tuple[str, str]]:
    """Select positive effects with stable candidate-order tie handling."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    values = _candidate_effects(effect_matrix, candidates)
    positive_indices = np.flatnonzero(values > 0.0)
    if len(positive_indices) <= KMAX:
        chosen_array = positive_indices
    else:
        positive_values = values[positive_indices]
        threshold_index = int(np.argpartition(-positive_values, KMAX - 1)[KMAX - 1])
        threshold = float(positive_values[threshold_index])
        above = positive_indices[positive_values > threshold]
        ties = positive_indices[positive_values == threshold][: KMAX - len(above)]
        chosen_array = np.concatenate((above, ties))
    order = np.lexsort((chosen_array, -values[chosen_array]))
    chosen = chosen_array[order][:top_k]
    return [tuple(candidates[int(index)]) for index in chosen]


def _select_candidate_indices(
    effect: np.ndarray,
    candidate_indices: CandidateIndexData,
    tier: str,
    top_k: int,
) -> np.ndarray:
    """Array-only counterpart of select_candidates; candidate order is already encoded by index."""

    values = effect[candidate_indices.rows[tier], candidate_indices.cols[tier]]
    positive_indices = np.flatnonzero(values > 0.0)
    if len(positive_indices) <= KMAX:
        chosen_array = positive_indices
    else:
        positive_values = values[positive_indices]
        threshold_index = int(np.argpartition(-positive_values, KMAX - 1)[KMAX - 1])
        threshold = float(positive_values[threshold_index])
        above = positive_indices[positive_values > threshold]
        ties = positive_indices[positive_values == threshold][: KMAX - len(above)]
        chosen_array = np.concatenate((above, ties))
    order = np.lexsort((chosen_array, -values[chosen_array]))
    return chosen_array[order][:top_k].astype(np.int32, copy=False)


def _compute_effect_array(
    expression_values: np.ndarray,
    first_indices: np.ndarray,
    second_indices: np.ndarray,
    contact_values: np.ndarray,
) -> np.ndarray:
    """Compute one effect matrix using only NumPy arrays on the hot path."""

    n_identities = expression_values.shape[0]
    a1 = np.zeros((n_identities, n_identities), dtype=np.float64)
    a0 = np.zeros((n_identities, n_identities), dtype=np.float64)
    positive = contact_values == 1
    negative = contact_values == 0
    a1[first_indices[positive], second_indices[positive]] = 1.0
    a1[second_indices[positive], first_indices[positive]] = 1.0
    a0[first_indices[negative], second_indices[negative]] = 1.0
    a0[second_indices[negative], first_indices[negative]] = 1.0
    n1 = int(np.count_nonzero(positive))
    n0 = int(np.count_nonzero(negative))
    if n1 == 0 or n0 == 0:
        return np.zeros((expression_values.shape[1], expression_values.shape[1]), dtype=np.float64)
    return expression_values.T @ (a1 / n1 - a0 / n0) @ expression_values


def _score_pair_prefix(
    expression_values: np.ndarray,
    first_index: int,
    second_index: int,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    """Return sequential candidate contributions accumulated in selection order."""

    contributions = (
        expression_values[first_index, rows] * expression_values[second_index, cols]
        + expression_values[second_index, rows] * expression_values[first_index, cols]
    )
    return np.cumsum(contributions, dtype=np.float64)


def _cache_stage_arrays(stage: StageState) -> None:
    if stage.candidate_indices is None:
        stage.candidate_indices = _prepare_candidate_indices(stage.layers, stage.identity_expression.columns)
    if stage.candidate_expression is None:
        stage.candidate_expression = stage.identity_expression.loc[:, list(stage.candidate_indices.genes)].to_numpy(dtype=np.float64)
    if stage.contact_first is None or stage.contact_second is None or stage.contact_values is None:
        index = {label: position for position, label in enumerate(stage.identity_expression.index.astype(str))}
        first: list[int] = []
        second: list[int] = []
        values: list[int] = []
        for row in stage.contacts.itertuples(index=False):
            first.append(index[str(row.identity_a)])
            second.append(index[str(row.identity_b)])
            values.append(int(row.contact))
        stage.contact_first = np.asarray(first, dtype=np.int32)
        stage.contact_second = np.asarray(second, dtype=np.int32)
        stage.contact_values = np.asarray(values, dtype=np.int8)


def _evaluate_stage_scores_fast(
    stage: StageState,
    expression_values: np.ndarray,
    *,
    top_ks: Sequence[int] = K_VALUES,
    return_selections: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[tuple[int, str], np.ndarray]]:
    """Evaluate a stage without rebuilding DataFrames or candidate gene indices."""

    _cache_stage_arrays(stage)
    assert stage.candidate_indices is not None
    assert stage.contact_first is not None and stage.contact_second is not None and stage.contact_values is not None
    labels = list(stage.identity_expression.index.astype(str))
    max_k = max(top_ks)
    rows: list[dict[str, object]] = []
    selections: dict[tuple[int, str], np.ndarray] = {}
    for evaluation_index, (first_index, second_index, contact) in enumerate(
        zip(stage.contact_first, stage.contact_second, stage.contact_values)
    ):
        held_out = (stage.contact_first != first_index) & (stage.contact_second != first_index)
        held_out &= stage.contact_first != second_index
        held_out &= stage.contact_second != second_index
        effect = _compute_effect_array(
            expression_values,
            stage.contact_first[held_out],
            stage.contact_second[held_out],
            stage.contact_values[held_out],
        )
        for tier in ("a", "b", "c"):
            selected = _select_candidate_indices(effect, stage.candidate_indices, tier, max_k)
            selections[(evaluation_index, tier)] = selected.copy()
            prefix = _score_pair_prefix(
                expression_values,
                int(first_index),
                int(second_index),
                stage.candidate_indices.rows[tier][selected],
                stage.candidate_indices.cols[tier][selected],
            )
            for k in top_ks:
                score = 0.0 if len(prefix) == 0 else float(prefix[min(k, len(prefix)) - 1])
                rows.append(
                    {
                        "tier": tier,
                        "k": int(k),
                        "identity_a": labels[int(first_index)],
                        "identity_b": labels[int(second_index)],
                        "contact": int(contact),
                        "score": score,
                    }
                )
    result = pd.DataFrame(rows, columns=["tier", "k", "identity_a", "identity_b", "contact", "score"])
    return (result, selections) if return_selections else result


def score_identity_pairs(
    identity_expression: pd.DataFrame,
    identity_pairs: Sequence[tuple[str, str]],
    selected_candidates: Sequence[tuple[str, str]],
) -> np.ndarray:
    """Score identity pairs with score_pairs(direction='both')'s formula."""

    expression = identity_expression.copy()
    expression.index = expression.index.astype(str)
    expression.columns = expression.columns.astype(str)
    values = expression.to_numpy(dtype=float)
    index = {name: position for position, name in enumerate(expression.index)}
    gene_index = {name: position for position, name in enumerate(expression.columns)}
    scores = np.zeros(len(identity_pairs), dtype=float)
    for pair_index, (first, second) in enumerate(identity_pairs):
        i, j = index[str(first)], index[str(second)]
        for ligand, receptor in selected_candidates:
            g, h = gene_index[str(ligand)], gene_index[str(receptor)]
            scores[pair_index] += values[i, g] * values[j, h] + values[j, g] * values[i, h]
    return scores


def evaluate_contact_scores(
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    candidate_layers: Mapping[str, Sequence[tuple[str, str]]],
    *,
    top_ks: Sequence[int] = K_VALUES,
) -> pd.DataFrame:
    """Evaluate every known contact pair after leaving both endpoints out of training."""

    expression = identity_expression.copy()
    expression.index = expression.index.astype(str)
    known = _normalise_contacts(contacts, expression.index)
    evaluation_pairs = [tuple(pair) for pair in known[["identity_a", "identity_b"]].itertuples(index=False, name=None)]
    all_candidates = sorted(set(itertools.chain.from_iterable(candidate_layers.values())))
    all_genes = sorted({gene for pair in all_candidates for gene in pair})
    rows: list[dict[str, object]] = []
    max_k = max(top_ks)
    for held_out_first, held_out_second in evaluation_pairs:
        held_out = {held_out_first, held_out_second}
        training = known.loc[
            ~known["identity_a"].isin(held_out) & ~known["identity_b"].isin(held_out)
        ].reset_index(drop=True)
        effect = compute_effect_matrix(expression, training, all_genes)
        contact = int(
            known.loc[
                (known["identity_a"] == held_out_first) & (known["identity_b"] == held_out_second),
                "contact",
            ].iat[0]
        )
        for tier in ("a", "b", "c"):
            ranked = select_candidates(effect, candidate_layers[tier], max_k)
            for k in top_ks:
                scores = score_identity_pairs(expression, [(held_out_first, held_out_second)], ranked[:k])
                rows.append(
                    {
                        "tier": tier,
                        "k": int(k),
                        "identity_a": held_out_first,
                        "identity_b": held_out_second,
                        "contact": contact,
                        "score": float(scores[0]),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=["tier", "k", "identity_a", "identity_b", "contact", "score"],
    )


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    scores_array = np.asarray(scores, dtype=float)
    labels_array = np.asarray(labels, dtype=int)
    positives = scores_array[labels_array == 1]
    negatives = scores_array[labels_array == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    comparisons = positives[:, None] - negatives[None, :]
    return float((np.count_nonzero(comparisons > 0) + 0.5 * np.count_nonzero(comparisons == 0)) / comparisons.size)


def _auroc_numerator(scores: Sequence[float], labels: Sequence[int]) -> tuple[float, int]:
    scores_array = np.asarray(scores, dtype=float)
    labels_array = np.asarray(labels, dtype=int)
    positives = scores_array[labels_array == 1]
    negatives = scores_array[labels_array == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return 0.0, 0
    comparisons = positives[:, None] - negatives[None, :]
    numerator = float(np.count_nonzero(comparisons > 0) + 0.5 * np.count_nonzero(comparisons == 0))
    return numerator, int(len(positives) * len(negatives))


def _sum_2u(scores: Sequence[float], labels: Sequence[int]) -> int:
    scores_array = np.asarray(scores, dtype=float)
    labels_array = np.asarray(labels, dtype=int)
    positives = scores_array[labels_array == 1]
    negatives = scores_array[labels_array == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return 0
    comparisons = positives[:, None] - negatives[None, :]
    return int(2 * np.count_nonzero(comparisons > 0) + np.count_nonzero(comparisons == 0))


def _sum_2u_from_stage_u(stage_u: Sequence[float]) -> int:
    return int(round(2.0 * sum(float(value) for value in stage_u)))


def _count_ge_sum_2u(observed_sum_2u: int, null_sum_2u: Sequence[int]) -> int:
    return int(np.count_nonzero(np.asarray(null_sum_2u, dtype=np.int64) >= int(observed_sum_2u)))


def _stratified_auroc_from_sum_2u(sum_2u: int, denominators: Sequence[int]) -> float:
    denominator = 2 * sum(int(value) for value in denominators)
    return float(sum_2u / denominator) if denominator else float("nan")


def stratified_auroc(strata: Sequence[tuple[Sequence[float], Sequence[int]]]) -> float:
    numerator = 0.0
    denominator = 0
    for scores, labels in strata:
        partial, pairs = _auroc_numerator(scores, labels)
        numerator += partial
        denominator += pairs
    return float(numerator / denominator) if denominator else float("nan")


def monte_carlo_p(count: int, B_value: int) -> float:
    return (1 + int(count)) / (int(B_value) + 1)


def exact_p(statistics: Sequence[float], observed: float) -> float:
    return float(np.count_nonzero(np.asarray(statistics, dtype=float) >= observed) / len(statistics))


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    adjusted_sorted = np.maximum.accumulate((len(values) - np.arange(len(values))) * values[order])
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


_SPECIAL_PARENTS = {
    "P0": None,
    "AB": "P0",
    "P1": "P0",
    "EMS": "P1",
    "P2": "P1",
    "MS": "EMS",
    "E": "EMS",
    "C": "P2",
    "P3": "P2",
    "D": "P3",
    "P4": "P3",
}


def _parent(name: str) -> str | None:
    if name in _SPECIAL_PARENTS:
        return _SPECIAL_PARENTS[name]
    if not name:
        return None
    return name[:-1]


def _path_to_root(name: str) -> list[str]:
    path: list[str] = []
    current: str | None = name
    while current is not None and current != "P0":
        path.append(current)
        current = _parent(current)
    path.append("P0")
    return list(reversed(path))


def lineage_distance(first: str, second: str) -> int:
    first_path = _path_to_root(str(first))
    second_path = _path_to_root(str(second))
    common = 0
    for left, right in zip(first_path, second_path):
        if left != right:
            break
        common += 1
    return (len(first_path) - common) + (len(second_path) - common)


def _is_descendant(name: str, ancestor: str) -> bool:
    return ancestor in _path_to_root(name)


def find_flippable_nodes(labels: Iterable[str]) -> list[LineageNode]:
    fine_labels = tuple(sorted(set(str(label) for label in labels)))
    candidate_nodes: set[str] = set()
    for label in fine_labels:
        candidate_nodes.update(_path_to_root(label)[1:-1])
    result: list[LineageNode] = []
    for node in candidate_nodes:
        children = sorted(
            {
                path[index + 1]
                for label in fine_labels
                for path in [_path_to_root(label)]
                for index, item in enumerate(path[:-1])
                if item == node
            }
        )
        if len(children) != 2:
            continue
        first, second = children
        if len(first) != len(second) or first[:-1] != second[:-1] or first[-1] == second[-1]:
            continue
        first_subtree = {label for label in fine_labels if _is_descendant(label, first)}
        second_subtree = {label for label in fine_labels if _is_descendant(label, second)}
        translated = {
            label[: len(node)] + second[-1] + label[len(node) + 1 :]
            for label in first_subtree
        }
        translated_back = {
            label[: len(node)] + first[-1] + label[len(node) + 1 :]
            for label in second_subtree
        }
        if translated == second_subtree and translated_back == first_subtree:
            result.append(LineageNode(node, (first, second), len(node)))
    return sorted(result, key=lambda node: (-node.depth, node.name))


def permutation_from_bits(
    labels: Iterable[str],
    nodes: Sequence[LineageNode],
    bits: Sequence[int],
) -> dict[str, str]:
    fine_labels = tuple(str(label) for label in labels)
    mapping = {label: label for label in fine_labels}
    for node, bit in zip(nodes, bits):
        if not int(bit):
            continue
        first, second = node.children
        for label in fine_labels:
            if _is_descendant(label, first):
                mapping[label] = mapping[label][: node.depth] + second[-1] + mapping[label][node.depth + 1 :]
            elif _is_descendant(label, second):
                mapping[label] = mapping[label][: node.depth] + first[-1] + mapping[label][node.depth + 1 :]
    return mapping


def sequential_flip(
    labels: Iterable[str],
    nodes: Sequence[LineageNode],
    bits: Sequence[int],
    *,
    order: str = "deep_to_shallow",
) -> dict[str, str]:
    if order == "deep_to_shallow":
        order_indices = sorted(range(len(nodes)), key=lambda index: (-nodes[index].depth, nodes[index].name))
    elif order == "shallow_to_deep":
        order_indices = sorted(range(len(nodes)), key=lambda index: (nodes[index].depth, nodes[index].name))
    else:
        raise ValueError("order must be deep_to_shallow or shallow_to_deep")
    current = {str(label): str(label) for label in labels}
    for index in order_indices:
        if not int(bits[index]):
            continue
        node = nodes[index]
        first, second = node.children
        replacement: dict[str, str] = {}
        for original, value in current.items():
            if value.startswith(first):
                replacement[original] = value[: node.depth] + second[-1] + value[node.depth + 1 :]
            elif value.startswith(second):
                replacement[original] = value[: node.depth] + first[-1] + value[node.depth + 1 :]
            else:
                replacement[original] = value
        current = replacement
    return current


def enumerate_sister_permutations(labels: Iterable[str]) -> list[dict[str, str]]:
    fine_labels = tuple(str(label) for label in labels)
    nodes = find_flippable_nodes(fine_labels)
    return [
        permutation_from_bits(fine_labels, nodes, bits)
        for bits in itertools.product([0, 1], repeat=len(nodes))
    ]


def _apply_permutation(expression: pd.DataFrame, mapping: Mapping[str, str]) -> pd.DataFrame:
    labels = [str(label) for label in expression.index]
    result = expression.copy()
    for original in labels:
        result.loc[mapping[original]] = expression.loc[original].to_numpy()
    return result.loc[labels].copy()


def _apply_permutation_array(
    expression_values: np.ndarray,
    labels: Sequence[str],
    mapping: Mapping[str, str],
) -> np.ndarray:
    positions = {str(label): index for index, label in enumerate(labels)}
    result = np.empty_like(expression_values)
    for original, target in mapping.items():
        result[positions[str(target)]] = expression_values[positions[str(original)]]
    return result


def _random_permutation(
    labels: Iterable[str],
    nodes: Sequence[LineageNode],
    rng: np.random.Generator,
    *,
    dataset: str | None = None,
    stage: int | None = None,
    permutation: int | None = None,
    trace: list[dict[str, object]] | None = None,
) -> dict[str, str]:
    bits = []
    for node in nodes:
        value = int(rng.integers(0, 2))
        bits.append(value)
        if trace is not None:
            trace.append(
                {
                    "permutation": int(permutation),
                    "dataset": dataset,
                    "stage": int(stage),
                    "node": node.name,
                    "value": value,
                }
            )
    return permutation_from_bits(labels, nodes, bits)


def sample_permutation_trace(
    stage_specs: Sequence[tuple[str, int, Iterable[str]]],
    *,
    B: int,
    seed: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    trace: list[dict[str, object]] = []
    for permutation in range(B):
        for dataset, stage, labels in stage_specs:
            fine_labels = tuple(str(label) for label in labels)
            _random_permutation(
                fine_labels,
                find_flippable_nodes(fine_labels),
                rng,
                dataset=dataset,
                stage=stage,
                permutation=permutation,
                trace=trace,
            )
    return trace


def _pearson_scores(identity_expression: pd.DataFrame, contacts: pd.DataFrame, genes: Sequence[str]) -> pd.DataFrame:
    values = identity_expression.loc[:, list(genes)].to_numpy(dtype=float)
    labels = list(identity_expression.index)
    rows = []
    for row in _normalise_contacts(contacts, labels).itertuples(index=False):
        first = values[labels.index(row.identity_a)]
        second = values[labels.index(row.identity_b)]
        if np.std(first) == 0.0 or np.std(second) == 0.0:
            score = 0.0
        else:
            score = float(np.corrcoef(first, second)[0, 1])
        rows.append({"identity_a": row.identity_a, "identity_b": row.identity_b, "contact": int(row.contact), "score": score})
    return pd.DataFrame(rows)


def _stage_auc_by_tier(scores: pd.DataFrame, top_ks: Sequence[int]) -> dict[tuple[str, int], float]:
    return {
        (tier, int(k)): auroc(
            frame["score"].to_numpy(), frame["contact"].to_numpy()
        )
        for (tier, k), frame in scores.groupby(["tier", "k"], sort=False)
    }


def _stage_sum_2u_by_tier(scores: pd.DataFrame, top_ks: Sequence[int]) -> dict[tuple[str, int], int]:
    return {
        (tier, int(k)): _sum_2u(frame["score"].to_numpy(), frame["contact"].to_numpy())
        for (tier, k), frame in scores.groupby(["tier", "k"], sort=False)
    }


def _stage_denominators(scores: pd.DataFrame, top_ks: Sequence[int]) -> dict[tuple[str, int], int]:
    return {
        (tier, int(k)): int((frame["contact"] == 1).sum() * (frame["contact"] == 0).sum())
        for (tier, k), frame in scores.groupby(["tier", "k"], sort=False)
    }


def _null_summary(
    observed: float,
    null_values: Sequence[float],
    *,
    exact: bool,
) -> tuple[float, float, float, int]:
    values = np.asarray(null_values, dtype=float)
    count = int(np.count_nonzero(values >= observed))
    p_value = exact_p(values, observed) if exact else monte_carlo_p(count, len(values))
    return float(np.mean(values)), float(np.std(values, ddof=0)), float(p_value), count


def analyze_identity_dataset(
    dataset: str,
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    lr_pairs: pd.DataFrame,
    *,
    B: int = 999,
    seed: int = SEED,
) -> dict[str, object]:
    """Run one identity-level dataset, used by tests and as the core stage routine."""
    stage = _make_identity_stage_state(dataset, 0, identity_expression, contacts, lr_pairs)
    assert stage.candidate_expression is not None
    observed_edges, observed_selections = _evaluate_stage_scores_fast(
        stage, stage.candidate_expression, top_ks=K_VALUES, return_selections=True
    )
    observed_auc = _stage_auc_by_tier(observed_edges, K_VALUES)
    observed_sum_2u = _stage_sum_2u_by_tier(observed_edges, K_VALUES)
    denominators = _stage_denominators(observed_edges, K_VALUES)
    nodes = stage.nodes
    rng = np.random.default_rng(seed)
    random_null: dict[tuple[str, int], list[float]] = {(tier, k): [] for tier in "abc" for k in K_VALUES}
    random_null_2u: dict[tuple[str, int], list[int]] = {(tier, k): [] for tier in "abc" for k in K_VALUES}
    similarity_rows: list[dict[str, object]] = []
    observed_similarity = _pearson_scores(stage.identity_expression, stage.contacts, stage.h_genes)
    similarity_rows.append(
        {
            "scope": "stage",
            "dataset": dataset,
            "stage": stage.stage,
            "permutation": "observed",
            "auroc": auroc(observed_similarity["score"], observed_similarity["contact"]),
            "sum_2u": _sum_2u(observed_similarity["score"], observed_similarity["contact"]),
        }
    )
    random_similarity_2u: list[int] = []
    random_similarity_auc: list[float] = []
    for permutation in range(B):
        mapping = _random_permutation(identity_expression.index, nodes, rng)
        permuted_values = _apply_permutation_array(stage.candidate_expression, identity_expression.index, mapping)
        permuted_edges = _evaluate_stage_scores_fast(stage, permuted_values, top_ks=K_VALUES)
        for key, value in _stage_auc_by_tier(permuted_edges, K_VALUES).items():
            random_null[key].append(value)
        for key, value in _stage_sum_2u_by_tier(permuted_edges, K_VALUES).items():
            random_null_2u[key].append(value)
        permuted_expression = pd.DataFrame(
            permuted_values, index=identity_expression.index, columns=stage.candidate_indices.genes
        )
        permuted_similarity = _pearson_scores(permuted_expression, stage.contacts, stage.h_genes)
        sim_2u = _sum_2u(permuted_similarity["score"], permuted_similarity["contact"])
        random_similarity_2u.append(sim_2u)
        random_similarity_auc.append(auroc(permuted_similarity["score"], permuted_similarity["contact"]))
        similarity_rows.append(
            {
                "scope": "stage",
                "dataset": dataset,
                "stage": stage.stage,
                "permutation": permutation,
                "auroc": random_similarity_auc[-1],
                "sum_2u": sim_2u,
            }
        )
    group_size = 2 ** len(nodes)
    if group_size <= B:
        exact_null: dict[tuple[str, int], list[float]] = {key: [] for key in random_null}
        exact_null_2u: dict[tuple[str, int], list[int]] = {key: [] for key in random_null}
        for mapping in enumerate_sister_permutations(identity_expression.index):
            permuted_values = _apply_permutation_array(stage.candidate_expression, identity_expression.index, mapping)
            permuted_edges = _evaluate_stage_scores_fast(stage, permuted_values, top_ks=K_VALUES)
            for key, value in _stage_auc_by_tier(permuted_edges, K_VALUES).items():
                exact_null[key].append(value)
            for key, value in _stage_sum_2u_by_tier(permuted_edges, K_VALUES).items():
                exact_null_2u[key].append(value)
        null_for_summary = exact_null
        null_for_summary_2u = exact_null_2u
        p_method = "exact"
    else:
        null_for_summary = random_null
        null_for_summary_2u = random_null_2u
        p_method = "monte_carlo"
    summary_rows = []
    per_stage_rows = []
    for tier in "abc":
        for k in K_VALUES:
            key = (tier, k)
            values = null_for_summary[key]
            values_2u = null_for_summary_2u[key]
            count = _count_ge_sum_2u(observed_sum_2u[key], values_2u)
            p_value = exact_p(values_2u, observed_sum_2u[key]) if p_method == "exact" else monte_carlo_p(count, len(values_2u))
            observed_value = _stratified_auroc_from_sum_2u(observed_sum_2u[key], [denominators[key]])
            summary_rows.append(
                {
                    "dataset": dataset,
                    "tier": tier,
                    "k": k,
                    "observed_auroc": observed_value,
                    "null_mean": float(np.mean(values)),
                    "null_std": float(np.std(values, ddof=0)),
                    "p_value": p_value,
                    "p_count": count,
                    "null_n": len(values),
                    "group_size": group_size,
                }
            )
            for permutation, (value, value_2u) in enumerate(zip(values, values_2u)):
                per_stage_rows.append(
                    {
                        "dataset": dataset,
                        "stage": stage.stage,
                        "tier": tier,
                        "k": k,
                        "permutation": permutation,
                        "statistic": value,
                        "sum_2u": value_2u,
                        "group_size": group_size,
                        "p_method": p_method,
                        "count_ge_observed": count,
                        "n_reference": len(values),
                        "p_value": p_value,
                    }
                )
    similarity_observed_2u = int(similarity_rows[0]["sum_2u"])
    similarity_denominator = int((observed_similarity["contact"] == 1).sum() * (observed_similarity["contact"] == 0).sum())
    similarity_count = _count_ge_sum_2u(similarity_observed_2u, random_similarity_2u)
    similarity_rows.append(
        {
            "scope": "stratified",
            "dataset": "",
            "stage": "",
            "permutation": "",
            "observed_auroc": _stratified_auroc_from_sum_2u(similarity_observed_2u, [similarity_denominator]),
            "null_mean": float(np.mean(random_similarity_auc)),
            "null_std": float(np.std(random_similarity_auc, ddof=0)),
            "count_ge_observed": similarity_count,
            "n_permutations": B,
            "p_method": "monte_carlo",
            "p_value": monte_carlo_p(similarity_count, B),
        }
    )
    return {
        "summary": pd.DataFrame(summary_rows),
        "edges": observed_edges,
        "per_stage_null": pd.DataFrame(per_stage_rows),
        "null": random_null,
        "h_genes": tuple(stage.h_genes),
        "layers": stage.layers,
        "nodes": stage.nodes,
        "similarity_baseline": pd.DataFrame(similarity_rows),
    }


def _ordered_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()


def serialize_analysis_result(result: Mapping[str, object]) -> bytes:
    chunks: list[bytes] = []
    for name in (
        "edges",
        "summary",
        "per_stage_null",
        "null_distribution",
        "sister_triples",
        "top_pairs_tier_c",
        "similarity_baseline",
    ):
        table = result.get(name)
        if not isinstance(table, pd.DataFrame):
            continue
        ordered = table.sort_index(axis=1)
        if len(ordered.columns):
            ordered = ordered.sort_values(list(ordered.columns), kind="mergesort", na_position="first")
        chunks.append(name.encode() + b"\n" + _ordered_csv(ordered))
    return b"\n---\n".join(chunks)


# Published scientific extract, not the original internal specification.
SPECIFICATION_PATH = "specifications/contact_information_tests.md"
SPECIFICATION_EXTRACT_SHA256 = "829dcddb860754ed965e61254f8fc3060985b847ca5062fc470823559b7c2b5c"

# Candidate-layer sizes (tiers a and b) for the two versions of the inputs, keyed by the
# SHA-256 of lr_pairs.csv. The formal runs used the 280-row table; a later correction of the
# gene-name map gave the current 281-row table.
LAYER_SIZES = {
    "121806a7429d3db20aaeb40cceace1ab569a9800d84dd64a39a42104e7b27581": {
        "Tintori 16": (276, 13390), "Cole-Yanai": (278, 13722),
    },
    "0909062eeca63cbf17ad3b33b527acbcafc4083d383577eb3fff27ab131f9dbc": {
        "Tintori 16": (279, 13872), "Cole-Yanai": (279, 13872),
    },
}


def specification_extract_sha256(repo_root: Path) -> str:
    """Return the digest of the published extract, or stop if it is missing or altered."""

    digest = hashlib.sha256((repo_root / SPECIFICATION_PATH).read_bytes()).hexdigest()
    if digest != SPECIFICATION_EXTRACT_SHA256:
        raise ValueError(f"specification extract SHA-256 mismatch: {digest}")
    return digest


def _load_stage_state(dataset: str, stage: int, root: Path) -> StageState:
    cells, expression, lr_pairs, contacts, group_names, fine_labels = _load_stage_dataset(dataset, stage, root)
    identity = identity_mean_expression(cells, expression, fine_labels)
    required = set(lr_pairs["ligand"].astype(str)) | set(lr_pairs["receptor"].astype(str))
    h_genes = select_high_variance_genes(identity, required)
    layers = build_candidate_layers(lr_pairs, identity.columns, h_genes)
    nodes = find_flippable_nodes(fine_labels)
    # Cells, contacts and flippable nodes are the same in both input versions.
    expected = {
        ("Tintori 16", 16): (8, 21, 9, 3),
        ("Cole-Yanai", 15): (7, 19, 5, 4),
        ("Cole-Yanai", 28): (12, 53, 11, 8),
        ("Cole-Yanai", 51): (25, 162, 25, 20),
    }
    lr_digest = hashlib.sha256((root / "lr_pairs.csv").read_bytes()).hexdigest()
    if lr_digest not in LAYER_SIZES:
        raise AssertionError(f"unregistered lr_pairs.csv for {dataset} {stage}: {lr_digest}")
    known = _normalise_contacts(contacts, fine_labels)
    actual = (
        len(fine_labels),
        len(known),
        int(known["contact"].sum()),
        len(nodes),
        len(layers["a"]),
        len(layers["b"]),
    )
    expected_prefix = expected[(dataset, stage)] + LAYER_SIZES[lr_digest][dataset]
    if actual != expected_prefix:
        raise AssertionError(f"M7 input scale mismatch for {dataset} {stage}: actual={actual} expected={expected_prefix}")
    state = StageState(dataset, stage, cells, expression, identity, lr_pairs, known, tuple(fine_labels), tuple(h_genes), layers, nodes)
    _cache_stage_arrays(state)
    return state


def _make_identity_stage_state(
    dataset: str,
    stage: int,
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    lr_pairs: pd.DataFrame,
) -> StageState:
    expression = identity_expression.copy().astype(float)
    expression.index = expression.index.astype(str)
    expression.columns = expression.columns.astype(str)
    filtered_lr = lr_pairs.loc[
        lr_pairs["ligand"].astype(str).isin(expression.columns)
        & lr_pairs["receptor"].astype(str).isin(expression.columns)
    ].reset_index(drop=True)
    required = set(filtered_lr["ligand"].astype(str)) | set(filtered_lr["receptor"].astype(str))
    h_genes = select_high_variance_genes(expression, required)
    layers = build_candidate_layers(filtered_lr, expression.columns, h_genes)
    fine_labels = tuple(expression.index)
    state = StageState(
        dataset,
        stage,
        pd.DataFrame(index=expression.index),
        expression.copy(),
        expression,
        filtered_lr,
        _normalise_contacts(contacts, fine_labels),
        fine_labels,
        tuple(h_genes),
        layers,
        find_flippable_nodes(fine_labels),
    )
    _cache_stage_arrays(state)
    return state


def _stage_min_training_counts(stage: StageState) -> tuple[int, int]:
    values = []
    for row in stage.contacts.itertuples(index=False):
        held_out = {row.identity_a, row.identity_b}
        training = stage.contacts.loc[
            ~stage.contacts["identity_a"].isin(held_out) & ~stage.contacts["identity_b"].isin(held_out)
        ]
        values.append((int((training["contact"] == 1).sum()), int((training["contact"] == 0).sum())))
    return min(value[0] for value in values), min(value[1] for value in values)


def _stage_observed_and_null(
    stage: StageState,
    rng: np.random.Generator,
    B_value: int,
) -> tuple[pd.DataFrame, dict[tuple[str, int], list[float]], dict[tuple[str, int], list[float]], list[dict[str, object]]]:
    observed_edges = evaluate_contact_scores(stage.identity_expression, stage.contacts, stage.layers, top_ks=K_VALUES)
    observed_auc = _stage_auc_by_tier(observed_edges, K_VALUES)
    null_values: dict[tuple[str, int], list[float]] = {(tier, k): [] for tier in "abc" for k in K_VALUES}
    trace: list[dict[str, object]] = []
    for permutation in range(B_value):
        mapping = _random_permutation(
            stage.identity_expression.index,
            stage.nodes,
            rng,
            dataset=stage.dataset,
            stage=stage.stage,
            permutation=permutation,
            trace=trace,
        )
        permuted = _apply_permutation(stage.identity_expression, mapping)
        scores = evaluate_contact_scores(permuted, stage.contacts, stage.layers, top_ks=K_VALUES)
        for key, value in _stage_auc_by_tier(scores, K_VALUES).items():
            null_values[key].append(value)
    return observed_edges, observed_auc, null_values, trace


def _sister_triples(stage: StageState) -> list[tuple[str, str, str]]:
    sister_pairs = set()
    for first, second in itertools.combinations(stage.fine_labels, 2):
        if _parent(first) == _parent(second) and first[:-1] == second[:-1] and first[-1] != second[-1]:
            sister_pairs.add((first, second))
    contact_map = {
        _canonical_pair(row.identity_a, row.identity_b): int(row.contact)
        for row in stage.contacts.itertuples(index=False)
    }
    triples = []
    for first, second in sister_pairs:
        for reference in stage.fine_labels:
            if reference in {first, second}:
                continue
            left = contact_map.get(_canonical_pair(reference, first))
            right = contact_map.get(_canonical_pair(reference, second))
            if left is not None and right is not None and left != right:
                triples.append((reference, first, second))
    return sorted(triples)


def _triple_accuracy(edges: pd.DataFrame, triples: Sequence[tuple[str, str, str]], tier: str, k: int) -> tuple[int, int]:
    frame = edges.loc[edges["tier"].eq(tier) & edges["k"].eq(k)]
    score_map = {
        _canonical_pair(row.identity_a, row.identity_b): (float(row.score), int(row.contact))
        for row in frame.itertuples(index=False)
    }
    correct = 0
    for reference, first, second in triples:
        left = score_map.get(_canonical_pair(reference, first))
        right = score_map.get(_canonical_pair(reference, second))
        if left is None or right is None or left[0] == right[0]:
            continue
        winner = left if left[0] > right[0] else right
        if winner[1] == 1:
            correct += 1
    return correct, len(triples)


def _input_hashes(stage: StageState, root: Path) -> dict[str, str]:
    prefix = f"{stage.dataset} {stage.stage}/"
    hashes = {}
    for name in ("cells.csv", "expression.csv", "lr_pairs.csv", "contacts.csv"):
        path = root / name
        hashes[prefix + name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _git_value(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def _top_pair_counts_from_selections(
    stage: StageState,
    selections: Mapping[tuple[int, str], np.ndarray],
    top_ks: Sequence[int],
) -> dict[int, dict[tuple[str, str], int]]:
    counts_by_k: dict[int, dict[tuple[str, str], int]] = {}
    for k in top_ks:
        counts: dict[tuple[str, str], int] = {}
        for evaluation_index in range(len(stage.contacts)):
            selected = selections[(evaluation_index, "c")]
            for candidate_index in selected[:k]:
                pair = stage.layers["c"][int(candidate_index)]
                counts[pair] = counts.get(pair, 0) + 1
        counts_by_k[int(k)] = counts
    return counts_by_k


def run_analysis(
    stages: Sequence[StageState],
    *,
    B_value: int = B,
    seed: int = SEED,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    observed_edges: list[pd.DataFrame] = []
    observed_by_stage: dict[tuple[str, int], dict[tuple[str, int], float]] = {}
    observed_sum_2u_by_stage: dict[tuple[str, int], dict[tuple[str, int], int]] = {}
    denominators_by_stage: dict[tuple[str, int], dict[tuple[str, int], int]] = {}
    selection_cache: dict[tuple[str, int], dict[tuple[int, str], np.ndarray]] = {}
    null_by_stage: dict[tuple[str, int], dict[tuple[str, int], list[float]]] = {}
    null_sum_2u_by_stage: dict[tuple[str, int], dict[tuple[str, int], list[int]]] = {}
    traces: list[dict[str, object]] = []
    for stage in stages:
        assert stage.candidate_expression is not None
        edges, selections = _evaluate_stage_scores_fast(
            stage, stage.candidate_expression, top_ks=K_VALUES, return_selections=True
        )
        key = (stage.dataset, stage.stage)
        observed_edges.append(edges.assign(dataset=stage.dataset, stage=stage.stage))
        observed_by_stage[key] = _stage_auc_by_tier(edges, K_VALUES)
        observed_sum_2u_by_stage[key] = _stage_sum_2u_by_tier(edges, K_VALUES)
        denominators_by_stage[key] = _stage_denominators(edges, K_VALUES)
        selection_cache[key] = selections
        null_by_stage[key] = {(tier, k): [] for tier in "abc" for k in K_VALUES}
        null_sum_2u_by_stage[key] = {(tier, k): [] for tier in "abc" for k in K_VALUES}

    similarity_rows: list[dict[str, object]] = []
    similarity_observed_2u: dict[tuple[str, int], int] = {}
    similarity_denominators: dict[tuple[str, int], int] = {}
    similarity_null_2u: dict[tuple[str, int], list[int]] = {}
    similarity_null_auc: dict[tuple[str, int], list[float]] = {}
    for stage in stages:
        key = (stage.dataset, stage.stage)
        observed_similarity = _pearson_scores(stage.identity_expression, stage.contacts, stage.h_genes)
        sim_sum_2u = _sum_2u(observed_similarity["score"], observed_similarity["contact"])
        similarity_observed_2u[key] = sim_sum_2u
        similarity_denominators[key] = int(
            (observed_similarity["contact"] == 1).sum() * (observed_similarity["contact"] == 0).sum()
        )
        similarity_null_2u[key] = []
        similarity_null_auc[key] = []
        similarity_rows.append(
            {
                "scope": "stage",
                "dataset": stage.dataset,
                "stage": stage.stage,
                "permutation": "observed",
                "auroc": auroc(observed_similarity["score"], observed_similarity["contact"]),
                "sum_2u": sim_sum_2u,
            }
        )

    # The RNG stream is permutation-major: each permutation visits all stages
    # in the pre-registered order before the next permutation begins.
    for permutation in range(B_value):
        for stage in stages:
            key = (stage.dataset, stage.stage)
            assert stage.candidate_expression is not None and stage.candidate_indices is not None
            mapping = _random_permutation(
                stage.identity_expression.index,
                stage.nodes,
                rng,
                dataset=stage.dataset,
                stage=stage.stage,
                permutation=permutation,
                trace=traces,
            )
            permuted_values = _apply_permutation_array(
                stage.candidate_expression, stage.identity_expression.index, mapping
            )
            scores = _evaluate_stage_scores_fast(stage, permuted_values, top_ks=K_VALUES)
            for statistic_key, value in _stage_auc_by_tier(scores, K_VALUES).items():
                null_by_stage[key][statistic_key].append(value)
            for statistic_key, value in _stage_sum_2u_by_tier(scores, K_VALUES).items():
                null_sum_2u_by_stage[key][statistic_key].append(value)

            permuted_expression = pd.DataFrame(
                permuted_values,
                index=stage.identity_expression.index,
                columns=stage.candidate_indices.genes,
            )
            similarity = _pearson_scores(permuted_expression, stage.contacts, stage.h_genes)
            sim_sum_2u = _sum_2u(similarity["score"], similarity["contact"])
            sim_auc = auroc(similarity["score"], similarity["contact"])
            similarity_null_2u[key].append(sim_sum_2u)
            similarity_null_auc[key].append(sim_auc)
            similarity_rows.append(
                {
                    "scope": "stage",
                    "dataset": stage.dataset,
                    "stage": stage.stage,
                    "permutation": permutation,
                    "auroc": sim_auc,
                    "sum_2u": sim_sum_2u,
                }
            )

    summary_rows: list[dict[str, object]] = []
    null_rows: list[dict[str, object]] = []
    for tier in "abc":
        for k in K_VALUES:
            statistic_key = (tier, k)
            observed_sum = sum(observed_sum_2u_by_stage[(stage.dataset, stage.stage)][statistic_key] for stage in stages)
            denominators = [denominators_by_stage[(stage.dataset, stage.stage)][statistic_key] for stage in stages]
            observed_stat = _stratified_auroc_from_sum_2u(observed_sum, denominators)
            null_sums = [
                sum(null_sum_2u_by_stage[(stage.dataset, stage.stage)][statistic_key][permutation] for stage in stages)
                for permutation in range(B_value)
            ]
            null_stats = [_stratified_auroc_from_sum_2u(value, denominators) for value in null_sums]
            count = _count_ge_sum_2u(observed_sum, null_sums)
            p_value = monte_carlo_p(count, B_value)
            for permutation, (null_sum, null_stat) in enumerate(zip(null_sums, null_stats)):
                null_rows.append(
                    {
                        "tier": tier,
                        "k": k,
                        "permutation": permutation,
                        "stratified_auroc": null_stat,
                        "sum_2u": null_sum,
                    }
                )
            stage_auroc = ";".join(
                f"{stage.dataset} {stage.stage}:{observed_by_stage[(stage.dataset, stage.stage)][statistic_key]:.17g}"
                for stage in stages
            )
            summary_rows.append(
                {
                    "tier": tier,
                    "k": k,
                    "observed_auroc": observed_stat,
                    "null_mean": float(np.mean(null_stats)),
                    "null_std": float(np.std(null_stats, ddof=0)),
                    "p_value": p_value,
                    "p_count": count,
                    "n_permutations": B_value,
                    "stage_auroc": stage_auroc,
                }
            )
    summary = pd.DataFrame(summary_rows)
    primary_mask = summary["k"].isin([50, 1000])
    summary.loc[primary_mask, "holm_p_value"] = holm_adjust(summary.loc[primary_mask, "p_value"].to_numpy())
    summary["primary"] = primary_mask
    edges = pd.concat(observed_edges, ignore_index=True)

    per_stage_null_rows: list[dict[str, object]] = []
    for stage in stages:
        key = (stage.dataset, stage.stage)
        group_size = 2 ** len(stage.nodes)
        if group_size <= B_value:
            values_by_key = {(tier, k): [] for tier in "abc" for k in K_VALUES}
            sum_2u_by_key = {(tier, k): [] for tier in "abc" for k in K_VALUES}
            for mapping in enumerate_sister_permutations(stage.identity_expression.index):
                assert stage.candidate_expression is not None
                permuted_values = _apply_permutation_array(
                    stage.candidate_expression, stage.identity_expression.index, mapping
                )
                exact_edges = _evaluate_stage_scores_fast(stage, permuted_values, top_ks=K_VALUES)
                for statistic_key, value in _stage_auc_by_tier(exact_edges, K_VALUES).items():
                    values_by_key[statistic_key].append(value)
                for statistic_key, value in _stage_sum_2u_by_tier(exact_edges, K_VALUES).items():
                    sum_2u_by_key[statistic_key].append(value)
            p_method = "exact"
        else:
            values_by_key = null_by_stage[key]
            sum_2u_by_key = null_sum_2u_by_stage[key]
            p_method = "monte_carlo"
        for tier in "abc":
            for k in K_VALUES:
                statistic_key = (tier, k)
                observed_sum = observed_sum_2u_by_stage[key][statistic_key]
                values = values_by_key[statistic_key]
                sums = sum_2u_by_key[statistic_key]
                count = _count_ge_sum_2u(observed_sum, sums)
                n_reference = len(sums)
                p_value = float(count / n_reference) if p_method == "exact" else monte_carlo_p(count, n_reference)
                for permutation, (value, sum_2u) in enumerate(zip(values, sums)):
                    per_stage_null_rows.append(
                        {
                            "dataset": stage.dataset,
                            "stage": stage.stage,
                            "tier": tier,
                            "k": k,
                            "permutation": permutation,
                            "statistic": value,
                            "sum_2u": sum_2u,
                            "group_size": group_size,
                            "p_method": p_method,
                            "count_ge_observed": count,
                            "n_reference": n_reference,
                            "p_value": p_value,
                        }
                    )

    triples_rows = []
    top_pair_rows = []
    for stage, stage_edges in zip(stages, observed_edges):
        triples = _sister_triples(stage)
        for tier in "abc":
            for k in K_VALUES:
                correct, total = _triple_accuracy(stage_edges, triples, tier, k)
                triples_rows.append(
                    {"dataset": stage.dataset, "stage": stage.stage, "tier": tier, "k": k, "correct": correct, "total": total}
                )
        counts_by_k = _top_pair_counts_from_selections(
            stage, selection_cache[(stage.dataset, stage.stage)], (50, 1000)
        )
        a_set = set(stage.layers["a"])
        b_set = set(stage.layers["b"])
        for k, counts in counts_by_k.items():
            for rank, (pair, count) in enumerate(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:30], 1):
                top_pair_rows.append(
                    {
                        "dataset": stage.dataset,
                        "stage": stage.stage,
                        "k": k,
                        "ligand_or_gene_a": pair[0],
                        "gene_b": pair[1],
                        "count": count,
                        "in_tier_a": pair in a_set,
                        "in_tier_b": pair in b_set,
                        "rank": rank,
                    }
                )

    similarity_denominator_total = sum(similarity_denominators.values())
    similarity_observed_sum = sum(similarity_observed_2u.values())
    similarity_null_sums = [
        sum(similarity_null_2u[(stage.dataset, stage.stage)][permutation] for stage in stages)
        for permutation in range(B_value)
    ]
    similarity_null_stats = [
        _stratified_auroc_from_sum_2u(value, list(similarity_denominators.values()))
        for value in similarity_null_sums
    ]
    similarity_count = _count_ge_sum_2u(similarity_observed_sum, similarity_null_sums)
    similarity_rows.append(
        {
            "scope": "stratified",
            "dataset": "",
            "stage": "",
            "permutation": "",
            "observed_auroc": _stratified_auroc_from_sum_2u(similarity_observed_sum, list(similarity_denominators.values())),
            "null_mean": float(np.mean(similarity_null_stats)),
            "null_std": float(np.std(similarity_null_stats, ddof=0)),
            "count_ge_observed": similarity_count,
            "n_permutations": B_value,
            "p_method": "monte_carlo",
            "p_value": monte_carlo_p(similarity_count, B_value),
        }
    )
    return {
        "summary": summary,
        "edges": edges,
        "per_stage_null": pd.DataFrame(per_stage_null_rows),
        "null_distribution": pd.DataFrame(null_rows),
        "sister_triples": pd.DataFrame(triples_rows),
        "top_pairs_tier_c": pd.DataFrame(top_pair_rows),
        "similarity_baseline": pd.DataFrame(similarity_rows),
        "traces": traces,
    }


def write_outputs(result: Mapping[str, object], output_dir: Path, manifest: Mapping[str, object] | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "edge_scores.csv": result.get("edges"),
        "summary.csv": result.get("summary"),
        "per_stage_null.csv": result.get("per_stage_null"),
        "null_distribution.csv": result.get("null_distribution"),
        "sister_triples.csv": result.get("sister_triples"),
        "top_pairs_tier_c.csv": result.get("top_pairs_tier_c"),
        "similarity_baseline.csv": result.get("similarity_baseline"),
    }
    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            output_dir.joinpath(name).write_bytes(_ordered_csv(table))
    if manifest is not None:
        (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _run_timing_precheck(repo_root: Path, iterations: int = 1) -> list[float]:
    stage = _load_stage_state("Cole-Yanai", 51, repo_root / "data/reference/derived_cole_yanai/stage51")
    assert stage.candidate_expression is not None
    rng = np.random.default_rng(SEED)
    elapsed = []
    for _ in range(iterations):
        started = time.perf_counter()
        mapping = _random_permutation(stage.identity_expression.index, stage.nodes, rng)
        permuted_values = _apply_permutation_array(stage.candidate_expression, stage.identity_expression.index, mapping)
        _ = _evaluate_stage_scores_fast(stage, permuted_values, top_ks=K_VALUES)
        elapsed.append(time.perf_counter() - started)
    return elapsed


def _main() -> None:
    started = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[2]
    if "--timing-precheck" in sys.argv:
        iterations = int(sys.argv[sys.argv.index("--timing-precheck") + 1]) if len(sys.argv) > sys.argv.index("--timing-precheck") + 1 else 1
        for index, seconds in enumerate(_run_timing_precheck(repo_root, iterations), 1):
            print(f"precheck_iteration={index} elapsed_seconds={seconds:.3f}")
        return

    specification_extract_sha256(repo_root)
    stages = [
        _load_stage_state(dataset, stage, repo_root / root)
        for dataset, stage, root in DATASET_ORDER
    ]
    result = run_analysis(stages, B_value=B, seed=SEED)
    output_dir = repo_root / "runs" / "lr_contact_information"
    manifest = {
        "commit": _git_value("rev-parse", "HEAD"),
        "dirty": bool(_git_value("status", "--porcelain")),
        "specification_extract_sha256": specification_extract_sha256(repo_root),
        "seed": SEED,
        "B": B,
        "h_genes": {
            f"{stage.dataset} {stage.stage}": {
                "size": len(stage.h_genes),
                "sha256": hashlib.sha256("\n".join(stage.h_genes).encode()).hexdigest(),
            }
            for stage in stages
        },
        "candidate_counts": {
            f"{stage.dataset} {stage.stage}": {tier: len(stage.layers[tier]) for tier in "abc"}
            for stage in stages
        },
        "flip_group_sizes": {f"{stage.dataset} {stage.stage}": 2 ** len(stage.nodes) for stage in stages},
        "input_sha256": {
            f"{stage.dataset} {stage.stage}": _input_hashes(stage, repo_root / root)
            for stage, (_dataset, _stage, root) in zip(stages, DATASET_ORDER)
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_outputs(result, output_dir, manifest)
    print(f"elapsed_seconds={time.perf_counter() - started:.3f}")


if __name__ == "__main__":
    _main()
