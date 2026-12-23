"""M10 stage-one benchmark.

The no-argument ``main`` entry point is intentionally guarded for the formal
run.  Unit tests use the small, data-independent helpers in this module and
never load the real expression matrices.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import chacam
from chacam.assignment import greedy_assign, optimal_assign
from chacam.attention import attention
from chacam.preprocess import _align_labels, _marker_scores, fit_standardizer, select_hvg_genes, select_markers


DATASET_ORDER = ("T16", "CY15", "CY28", "CY51")
METHOD_ORDER = ("M4", "B0", "M10", "A1_no_scale", "A2_hvg", "A3_greedy", "A4_on_S", "A5_argmax", "LR", "LR_argmax")
TRANSFER_METHODS = ("M10", "B0", "LR_argmax")
T16_GROUP_LABELS = {"ABalx", "ABarx", "ABplx", "ABprx"}
T16_FINE_LABELS = {"MSp", "MSa", "Cp", "Ea", "Ep", "Ca", "P4", "D"}
CY_REACHABLE_FINE = {"CY15": 28, "CY28": 56, "CY51": 94}
OUTPUT_FILENAMES = ("predictions.csv", "summary.csv", "per_embryo.csv", "markers.csv", "transfer.csv", "acceptance.json")

COARSE_LABELS = {
    "T16": {
        "ABalx": "ABal",
        "ABarx": "ABar",
        "ABplx": "ABp",
        "ABprx": "ABp",
        "Ca": "C",
        "Cp": "C",
        "MSa": "MS",
        "MSp": "MS",
        "Ea": "Ea",
        "Ep": "Ep",
        "D": "P",
        "P4": "P",
    },
    "CY15": {
        "ABala": "ABal",
        "ABalp": "ABal",
        "ABara": "ABar",
        "ABarp": "ABar",
        "ABpxa": "ABp",
        "ABpxp": "ABp",
        "Cx": "C",
        "MSx": "MS",
        "Ea": "Ea",
        "Ep": "Ep",
        "P3": "P",
    },
}


@dataclass
class Dataset:
    name: str
    expression: pd.DataFrame
    cells: pd.DataFrame
    m4_genes: list[str] = field(default_factory=list)
    input_paths: dict[str, Path] = field(default_factory=dict)
    ambiguity_groups: tuple[object, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if not self.expression.index.equals(self.cells.index):
            raise ValueError("expression and cells index do not match")
        if "sample_id" not in self.cells.columns or "label" not in self.cells.columns:
            raise ValueError("cells must contain sample_id and label columns")
        if self.expression.empty:
            raise ValueError("expression must contain at least one row")
        numeric = self.expression.apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError("expression contains non-finite values")
        if self.name != "T16" and not {"label_kind", "s4_state"}.issubset(self.cells.columns):
            raise ValueError("CY cells must contain label_kind and s4_state columns")


@dataclass
class LogisticModel:
    genes: list[object]
    identities: list[str]
    weights: np.ndarray
    intercept: np.ndarray

    def predict_proba(self, expression: pd.DataFrame) -> pd.DataFrame:
        missing = [gene for gene in self.genes if gene not in expression.columns]
        if missing:
            raise ValueError("expression is missing logistic-regression genes")
        values = expression.loc[:, self.genes].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        logits = values @ self.weights.T + self.intercept
        probabilities = _softmax(logits)
        return pd.DataFrame(probabilities, index=expression.index, columns=self.identities)


@dataclass
class FoldArtifacts:
    target_ids: list[str]
    training_ids: list[str]
    genes: list[str]
    profiles: pd.DataFrame
    standardizer: object | None
    marker_rows: list[dict[str, object]]
    logistic: LogisticModel | None


@dataclass
class TransferStandardizer:
    genes: list[str]
    active_genes: list[str]
    zero_sigma_genes: list[str]
    mean: pd.Series
    std: pd.Series
    clip: float = 10.0

    def transform(self, expression: pd.DataFrame) -> pd.DataFrame:
        numeric = _numeric(expression)
        missing = [gene for gene in self.genes if gene not in numeric.columns]
        if missing:
            raise ValueError("expression is missing genes: " + ", ".join(missing))
        selected = numeric.loc[:, self.active_genes]
        return selected.subtract(self.mean.loc[self.active_genes], axis="columns").divide(
            self.std.loc[self.active_genes], axis="columns"
        ).clip(lower=-self.clip, upper=self.clip)

    def transform_with_zero_sigma(self, expression: pd.DataFrame) -> pd.DataFrame:
        transformed = pd.DataFrame(0.0, index=expression.index, columns=self.genes)
        if self.active_genes:
            transformed.loc[:, self.active_genes] = self.transform(expression)
        return transformed


def _ordered_unique(values: Iterable[object]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values))


def _numeric(expression: pd.DataFrame) -> pd.DataFrame:
    numeric = expression.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if numeric.isna().any().any() or not np.isfinite(values).all():
        raise ValueError("expression contains non-finite values")
    return numeric


def _labels_for(expression: pd.DataFrame, labels: pd.Series | Iterable[str]) -> pd.Series:
    return _align_labels(labels, expression.index)


def marker_records(
    expression: pd.DataFrame,
    labels: pd.Series | Iterable[str],
    n: int,
    *,
    exclude: Iterable[str] = (),
) -> list[dict[str, object]]:
    """Return the per-identity marker ranking used by ``markers.csv``."""

    numeric = _numeric(expression)
    aligned = _labels_for(numeric, labels)
    excluded = {str(gene) for gene in exclude}
    genes = [str(gene) for gene in numeric.columns if str(gene) not in excluded]
    selected = select_markers(numeric, aligned, n, exclude=exclude)
    identities, scores = _marker_scores(numeric, aligned, genes)
    rows: list[dict[str, object]] = []
    for identity in identities:
        ranked = [gene for gene in genes if scores.loc[identity, gene] > 0]
        ranked.sort(key=lambda gene: -float(scores.loc[identity, gene]))
        for rank, gene in enumerate(ranked[:n], start=1):
            rows.append(
                {
                    "identity": identity,
                    "rank": rank,
                    "gene": gene,
                    "score": float(scores.loc[identity, gene]),
                    "n_train_cells": int((aligned == identity).sum()),
                    "n_detected": int(numeric.loc[aligned == identity, gene].gt(0).sum()),
                }
            )
    if not selected:
        raise ValueError("no positive marker genes were selected")
    return rows


def training_reference(expression: pd.DataFrame, labels: pd.Series | Iterable[str]) -> pd.DataFrame:
    """Build identity means from an already transformed training matrix."""

    numeric = _numeric(expression)
    aligned = _labels_for(numeric, labels)
    identities = _ordered_unique(aligned.tolist())
    reference = numeric.assign(_label=aligned).groupby("_label", sort=False, observed=False).mean(numeric_only=True)
    reference = reference.reindex(identities)
    reference.index.name = "identity"
    return reference


def method_genes(
    expression: pd.DataFrame,
    labels: pd.Series | Iterable[str],
    dataset_name: str,
    method: str,
    m4_genes: Iterable[str],
) -> list[str]:
    exclude = ("F19F10.1",) if dataset_name == "T16" and method != "M4" else ()
    if method == "M4":
        genes = [str(gene) for gene in m4_genes]
        missing = [gene for gene in genes if gene not in expression.columns]
        if missing:
            raise ValueError("M4 features are missing from expression: " + ", ".join(missing))
        return genes
    if method in {"B0", "A2_hvg"}:
        return select_hvg_genes(expression, 500, exclude=exclude)
    if method in {"M10", "A1_no_scale", "A3_greedy", "A4_on_S", "A5_argmax", "LR", "LR_argmax"}:
        return select_markers(expression, labels, 20, exclude=exclude)
    raise ValueError(f"unknown benchmark method {method!r}")


def capacities_for_dataset(
    cells: pd.DataFrame,
    identities: Iterable[str],
    dataset_name: str,
    *,
    ambiguity_groups: Iterable[object] = (),
) -> dict[str, int]:
    identities = [str(identity) for identity in identities]
    if dataset_name == "T16":
        groups = list(ambiguity_groups) or list(_t16_groups())
        group_capacities = {
            str(group.name): len(tuple(str(candidate) for candidate in group.candidates))
            for group in groups
        }
        return {identity: group_capacities.get(identity, 1) for identity in identities}
    if not {"label", "label_kind", "s4_state"}.issubset(cells.columns):
        raise ValueError("CY cells must contain label, label_kind, and s4_state")
    result: dict[str, int] = {}
    for identity in identities:
        rows = cells.loc[cells["label"].astype(str).eq(identity)]
        if rows.empty:
            raise ValueError(f"capacity identity {identity!r} is absent from cells")
        kinds = _ordered_unique(rows["label_kind"].tolist())
        if len(kinds) != 1:
            raise ValueError(f"identity {identity!r} has inconsistent label_kind")
        if kinds[0] == "fine":
            result[identity] = 1
        elif kinds[0] == "equivalence":
            counts = {len(str(value).split()) for value in rows["s4_state"]}
            if len(counts) != 1 or not counts or next(iter(counts)) <= 0:
                raise ValueError(f"identity {identity!r} has invalid s4_state")
            result[identity] = next(iter(counts))
        else:
            raise ValueError(f"unknown label_kind {kinds[0]!r}")
    return result


def _fold_ids(dataset: Dataset, fold: str) -> tuple[list[str], list[str]]:
    samples = dataset.cells["sample_id"].astype(str)
    target = dataset.cells.index.astype(str)[samples.eq(str(fold))].tolist()
    training = dataset.cells.index.astype(str)[~samples.eq(str(fold))].tolist()
    if not target:
        raise ValueError(f"sample_id {fold!r} is absent")
    if not training:
        raise ValueError("training fold is empty")
    return target, training


def fit_fold_artifacts(dataset: Dataset, fold: str, method: str) -> FoldArtifacts:
    dataset.validate()
    target_ids, training_ids = _fold_ids(dataset, fold)
    training_expression = dataset.expression.loc[training_ids]
    training_labels = dataset.cells.loc[training_ids, "label"].astype(str)
    genes = method_genes(training_expression, training_labels, dataset.name, method, dataset.m4_genes)
    scaled_methods = {"M10", "A2_hvg", "A3_greedy", "A4_on_S", "A5_argmax", "LR", "LR_argmax"}
    standardizer = fit_standardizer(training_expression, genes) if method in scaled_methods else None
    transformed_training = standardizer.transform(training_expression) if standardizer is not None else training_expression.loc[:, genes]
    profiles = training_reference(transformed_training, training_labels)
    marker_rows = (
        marker_records(training_expression, training_labels, 20, exclude=("F19F10.1",) if dataset.name == "T16" else ())
        if method in {"M10", "A1_no_scale", "A3_greedy", "A4_on_S", "A5_argmax", "LR", "LR_argmax"}
        else []
    )
    logistic = fit_logistic_regression(transformed_training, training_labels) if method in {"LR", "LR_argmax"} else None
    return FoldArtifacts(
        target_ids=target_ids,
        training_ids=training_ids,
        genes=genes,
        profiles=profiles,
        standardizer=standardizer,
        marker_rows=marker_rows,
        logistic=logistic,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def logistic_objective_gradient(
    params: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
) -> tuple[float, np.ndarray]:
    n_features = X.shape[1]
    weights = params[: n_classes * n_features].reshape(n_classes, n_features)
    intercept = params[n_classes * n_features :]
    probabilities = _softmax(X @ weights.T + intercept)
    value = float(-np.log(probabilities[np.arange(len(y)), y]).sum() + 0.5 * np.square(weights).sum())
    residual = probabilities.copy()
    residual[np.arange(len(y)), y] -= 1.0
    gradient_weights = residual.T @ X + weights
    gradient_intercept = residual.sum(axis=0)
    return value, np.concatenate([gradient_weights.ravel(), gradient_intercept])


def fit_logistic_regression(
    expression: pd.DataFrame,
    labels: pd.Series | Iterable[str],
    *,
    maxiter: int = 1000,
) -> LogisticModel:
    numeric = _numeric(expression)
    aligned = _labels_for(numeric, labels)
    identities = _ordered_unique(aligned.tolist())
    identity_index = {identity: index for index, identity in enumerate(identities)}
    X = numeric.to_numpy(dtype=float)
    y = np.asarray([identity_index[label] for label in aligned], dtype=int)
    initial = np.zeros(len(identities) * X.shape[1] + len(identities), dtype=float)

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        return logistic_objective_gradient(params, X, y, len(identities))

    try:
        result = minimize(
            lambda params: objective(params)[0],
            initial,
            jac=lambda params: objective(params)[1],
            method="L-BFGS-B",
            options={"gtol": 1e-6, "maxiter": maxiter},
        )
    except Exception as exc:  # pragma: no cover - SciPy owns the error details
        raise ValueError(f"logistic regression did not converge: {exc}") from exc
    if not result.success:
        raise ValueError(f"logistic regression did not converge: {result.message}")
    n_features = X.shape[1]
    return LogisticModel(
        genes=list(numeric.columns),
        identities=identities,
        weights=result.x[: len(identities) * n_features].reshape(len(identities), n_features),
        intercept=result.x[len(identities) * n_features :],
    )


def _scores_and_assignment(dataset: Dataset, method: str, artifacts: FoldArtifacts) -> pd.Series:
    target_expression = dataset.expression.loc[artifacts.target_ids]
    transformed_target = artifacts.standardizer.transform(target_expression) if artifacts.standardizer is not None else target_expression.loc[:, artifacts.genes]
    if artifacts.logistic is not None:
        scores = artifacts.logistic.predict_proba(transformed_target)
        if method == "LR_argmax":
            return scores.idxmax(axis=1).astype(object)
        assignment = optimal_assign(
            scores,
            capacities_for_dataset(
                dataset.cells,
                scores.columns,
                dataset.name,
                ambiguity_groups=dataset.ambiguity_groups,
            ),
        )
        return assignment.labels
    normalization = "l1" if method in {"M4", "B0"} else "softmax"
    result = attention(transformed_target, artifacts.profiles, normalization)
    if method == "A4_on_S":
        scores = result.S
    else:
        scores = result.L
    if method in {"A5_argmax"}:
        return scores.idxmax(axis=1).astype(object)
    if method == "A3_greedy" or method in {"M4", "B0"}:
        assignment = greedy_assign(
            scores,
            capacities_for_dataset(
                dataset.cells,
                scores.columns,
                dataset.name,
                ambiguity_groups=dataset.ambiguity_groups,
            ),
        )
    else:
        assignment = optimal_assign(
            scores,
            capacities_for_dataset(
                dataset.cells,
                scores.columns,
                dataset.name,
                ambiguity_groups=dataset.ambiguity_groups,
            ),
        )
    return assignment.labels


def _t16_groups() -> list[object]:
    config_path = Path(__file__).with_name("config_tintori16.yaml")
    if not config_path.exists():
        raise ValueError(f"T16 configuration is missing: {config_path}")
    return list(chacam.load_config(config_path).ambiguity_groups)


def _metric_masks(dataset: Dataset) -> tuple[pd.Series, pd.Series]:
    labels = dataset.cells["label"].astype(str)
    if dataset.name == "T16":
        fine = labels.isin(T16_FINE_LABELS)
    else:
        fine = dataset.cells["label_kind"].astype(str).eq("fine")
    return fine, ~fine


def _predictions_for_dataset(
    dataset: Dataset,
    methods: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    marker_rows: list[dict[str, object]] = []
    selected_methods = tuple(methods) if methods is not None else (METHOD_ORDER if dataset.name == "T16" else METHOD_ORDER[1:])
    for fold in _ordered_unique(dataset.cells["sample_id"].tolist()):
        for method in selected_methods:
            artifacts = fit_fold_artifacts(dataset, fold, method)
            assigned = _scores_and_assignment(dataset, method, artifacts)
            if method == "M10":
                marker_rows.extend({"dataset": dataset.name, "fold": str(fold), **row} for row in artifacts.marker_rows)
            target_cells = dataset.cells.loc[artifacts.target_ids]
            observed_labels = target_cells["label"].astype(str)
            present = set(observed_labels.tolist())
            for cell_id in artifacts.target_ids:
                observed = str(observed_labels.loc[cell_id])
                assigned_label = str(assigned.loc[cell_id])
                if dataset.name == "T16":
                    label_kind = "fine" if observed in T16_FINE_LABELS else "group"
                else:
                    label_kind = str(target_cells.loc[cell_id, "label_kind"])
                rows.append(
                    {
                        "dataset": dataset.name,
                        "method": method,
                        "fold": str(fold),
                        "cell_id": str(cell_id),
                        "label": observed,
                        "label_kind": label_kind,
                        "assigned": assigned_label,
                        "correct": assigned_label == observed,
                        "assigned_in_embryo": assigned_label in present,
                    }
                )
    return pd.DataFrame(rows), marker_rows


def _summary_tables(predictions: pd.DataFrame, datasets: list[Dataset]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    embryo_rows: list[dict[str, object]] = []
    for dataset in datasets:
        fine, group = _metric_masks(dataset)
        dataset_predictions = predictions.loc[predictions["dataset"].eq(dataset.name)]
        for method in _ordered_unique(dataset_predictions["method"].tolist()):
            method_predictions = dataset_predictions.loc[dataset_predictions["method"].eq(method)].copy()
            fine_labels = set(dataset.cells.index[fine].tolist())
            # The masks are keyed by cell IDs, while predictions carry the ID as a value.
            fine_predictions = method_predictions.loc[method_predictions["cell_id"].isin(fine_labels)]
            group_predictions = method_predictions.loc[~method_predictions["cell_id"].isin(fine_labels)]
            fine_correct = int(fine_predictions["correct"].sum())
            group_correct = int(group_predictions["correct"].sum())
            fold_fine_rates = []
            fold_group_rates = []
            for fold, fold_rows in method_predictions.groupby("fold", sort=False):
                fold_fine = fold_rows.loc[fold_rows["cell_id"].isin(fine_labels)]
                fold_group = fold_rows.loc[~fold_rows["cell_id"].isin(fine_labels)]
                fold_fine_rates.append(float(fold_fine["correct"].mean()) if not fold_fine.empty else float("nan"))
                fold_group_rates.append(float(fold_group["correct"].mean()) if not fold_group.empty else float("nan"))
                embryo_rows.append(
                    {
                        "dataset": dataset.name,
                        "method": method,
                        "fold": fold,
                        "fine_correct": int(fold_fine["correct"].sum()),
                        "fine_total": int(len(fold_fine)),
                        "group_correct": int(fold_group["correct"].sum()),
                        "group_total": int(len(fold_group)),
                    }
                )
            summary_rows.append(
                {
                    "dataset": dataset.name,
                    "method": method,
                    "fine_correct": fine_correct,
                    "fine_total": int(len(fine_predictions)),
                    "fine_mean_embryo": float(np.nanmean(fold_fine_rates)),
                    "fine_reachable_total": CY_REACHABLE_FINE.get(dataset.name, int(len(fine_predictions))),
                    "group_correct": group_correct,
                    "group_total": int(len(group_predictions)),
                    "group_mean_embryo": float(np.nanmean(fold_group_rates)),
                    "MS_C_correct": int(method_predictions.loc[method_predictions["label"].isin({"MSa", "MSp", "Ca", "Cp"}), "correct"].sum()),
                    "MS_C_total": int(method_predictions["label"].isin({"MSa", "MSp", "Ca", "Cp"}).sum()),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(embryo_rows)


def coarse_label(label: str, dataset_name: str) -> str:
    try:
        return COARSE_LABELS[dataset_name][str(label)]
    except KeyError as exc:
        raise ValueError(f"label {label!r} is outside the transfer coarse-class table for {dataset_name}") from exc


def transfer_target_standardizer(
    expression: pd.DataFrame,
    cells: pd.DataFrame,
    target_fold: str,
    genes: Iterable[str],
):
    requested = list(dict.fromkeys(str(gene) for gene in genes))
    if not requested:
        raise ValueError("genes must not be empty")
    training_ids = cells.index.astype(str)[cells["sample_id"].astype(str).ne(str(target_fold))].tolist()
    if not training_ids:
        raise ValueError("expression must contain at least one row outside the target embryo")
    numeric = _numeric(expression)
    missing = [gene for gene in requested if gene not in numeric.columns]
    if missing:
        raise ValueError("expression is missing genes: " + ", ".join(missing))
    training = numeric.loc[training_ids, requested]
    mean = training.mean(axis=0)
    std = training.std(axis=0, ddof=0)
    zero_sigma_genes = [gene for gene in requested if std.loc[gene] == 0.0]
    active_genes = [gene for gene in requested if gene not in zero_sigma_genes]
    if not active_genes:
        raise ValueError("no genes remain after removing target zero-sigma genes")
    return TransferStandardizer(
        genes=requested,
        active_genes=active_genes,
        zero_sigma_genes=zero_sigma_genes,
        mean=mean,
        std=std,
    )


def _transfer_direction(source: Dataset, target: Dataset) -> pd.DataFrame:
    common_genes = [gene for gene in source.expression.columns if gene in target.expression.columns]
    if not common_genes:
        raise ValueError("transfer datasets have no overlapping genes")
    source_expression = source.expression.loc[:, common_genes]
    source_labels = source.cells["label"].astype(str)
    rows: list[dict[str, object]] = []
    for method in TRANSFER_METHODS:
        exclude = ("F19F10.1",) if source.name == "T16" else ()
        if method == "B0":
            genes = select_hvg_genes(source_expression, 500, exclude=exclude)
            source_fit = None
            training_source = source_expression.loc[:, genes]
            model = None
        else:
            genes = select_markers(source_expression, source_labels, 20, exclude=exclude)
            source_fit = fit_standardizer(source_expression, genes)
            training_source = source_fit.transform(source_expression)
            model = fit_logistic_regression(training_source, source_labels) if method == "LR_argmax" else None
        profiles = training_reference(training_source, source_labels)
        for fold in _ordered_unique(target.cells["sample_id"].tolist()):
            target_ids, _ = _fold_ids(target, fold)
            target_expression = target.expression.loc[target_ids, genes]
            n_target_zero_sigma = 0
            if method == "B0":
                target_transformed = target_expression
                active_genes = genes
            else:
                target_fit = transfer_target_standardizer(target.expression, target.cells, fold, genes)
                n_target_zero_sigma = len(target_fit.zero_sigma_genes)
                active_genes = target_fit.active_genes
                if method == "LR_argmax":
                    target_transformed = target_fit.transform_with_zero_sigma(target_expression)
                else:
                    target_transformed = target_fit.transform(target_expression)
            if model is not None:
                assigned = model.predict_proba(target_transformed).idxmax(axis=1)
            else:
                normalization = "l1" if method == "B0" else "softmax"
                scores = attention(target_transformed, profiles.loc[:, active_genes], normalization).L
                assigned = scores.idxmax(axis=1)
            present = target.cells.loc[target_ids, "label"].astype(str)
            for cell_id in target_ids:
                true_coarse = coarse_label(str(present.loc[cell_id]), target.name)
                assigned_coarse = coarse_label(str(assigned.loc[cell_id]), source.name)
                rows.append(
                    {
                        "direction": f"{source.name}_to_{target.name}",
                        "method": method,
                        "fold": str(fold),
                        "cell_id": str(cell_id),
                        "true_coarse": true_coarse,
                        "assigned_coarse": assigned_coarse,
                        "correct": true_coarse == assigned_coarse,
                        "n_target_zero_sigma": n_target_zero_sigma,
                    }
                )
    return pd.DataFrame(rows)


def run_transfer(t16: Dataset, cy15: Dataset) -> pd.DataFrame:
    return pd.concat([_transfer_direction(t16, cy15), _transfer_direction(cy15, t16)], ignore_index=True)


def classify_acceptance(
    e_b: int,
    e_m: int,
    per_period_b: Iterable[int],
    per_period_m: Iterable[int],
    *,
    common_lower_bound: int = 8,
    minimum_reduction: int = 5,
) -> str:
    e_b, e_m = int(e_b), int(e_m)
    b_values = [int(value) for value in per_period_b]
    m_values = [int(value) for value in per_period_m]
    if len(b_values) != len(m_values):
        raise ValueError("per-period error lists must have the same length")
    reduction = e_b - e_m
    if (
        reduction >= minimum_reduction
        and 4 * reduction >= e_b - common_lower_bound
        and all(m <= b for b, m in zip(b_values, m_values))
    ):
        return "improved"
    if e_m > e_b:
        return "worse"
    if e_b - common_lower_bound < minimum_reduction:
        return "near_upper_bound"
    return "not_met"


def sign_flip_p(differences: Iterable[int]) -> float:
    values = [int(value) for value in differences]
    observed = sum(values)
    numerator = 0
    for signs in np.ndindex(*(2,) * len(values)):
        signed_sum = sum(value if sign else -value for value, sign in zip(values, signs))
        if signed_sum >= observed:
            numerator += 1
    return numerator / float(2 ** len(values))


def _acceptance(predictions: pd.DataFrame, datasets: list[Dataset]) -> dict[str, object]:
    def errors(dataset_name: str, method: str) -> tuple[int, list[int]]:
        subset = predictions.loc[predictions["dataset"].eq(dataset_name) & predictions["method"].eq(method)]
        fine = subset["label_kind"].eq("fine")
        fine_errors = subset.loc[fine & ~subset["correct"]]
        per_fold = [int(len(fine_errors.loc[fine_errors["fold"].eq(fold)])) for fold in _ordered_unique(subset["fold"].tolist())]
        return int(len(fine_errors)), per_fold

    cy_periods = ("CY15", "CY28", "CY51")
    b_errors = {name: errors(name, "B0") for name in cy_periods}
    m_errors = {name: errors(name, "M10") for name in cy_periods}
    lr_errors = {name: errors(name, "LR") for name in cy_periods}
    b_total = sum(value[0] for value in b_errors.values())
    m_total = sum(value[0] for value in m_errors.values())
    lr_total = sum(value[0] for value in lr_errors.values())
    b_fold = [value for name in cy_periods for value in b_errors[name][1]]
    m_fold = [value for name in cy_periods for value in m_errors[name][1]]
    lr_fold = [value for name in cy_periods for value in lr_errors[name][1]]
    def pair_counts(method_a: str, method_b: str, dataset_names: tuple[str, ...]) -> dict[str, int]:
        left = predictions.loc[
            predictions["dataset"].isin(dataset_names)
            & predictions["method"].eq(method_a)
            & predictions["label_kind"].eq("fine"),
            ["dataset", "fold", "cell_id", "correct"],
        ].rename(columns={"correct": "left"})
        right = predictions.loc[
            predictions["dataset"].isin(dataset_names)
            & predictions["method"].eq(method_b)
            & predictions["label_kind"].eq("fine"),
            ["dataset", "fold", "cell_id", "correct"],
        ].rename(columns={"correct": "right"})
        joined = left.merge(right, on=["dataset", "fold", "cell_id"])
        return {
            "only_left": int((joined["left"] & ~joined["right"]).sum()),
            "only_right": int((~joined["left"] & joined["right"]).sum()),
            "both_correct": int((joined["left"] & joined["right"]).sum()),
            "both_wrong": int((~joined["left"] & ~joined["right"]).sum()),
        }
    result = {
        "CY_B0_vs_M10": {
            "E_B": b_total,
            "E_M": m_total,
            "per_period": {
                name: {"B0": b_errors[name][0], "M10": m_errors[name][0]}
                for name in cy_periods
            },
            "per_embryo": {"B0": b_fold, "M10": m_fold},
            "result": classify_acceptance(b_total, m_total, [b_errors[name][0] for name in cy_periods], [m_errors[name][0] for name in cy_periods]),
            "sign_flip_p": sign_flip_p([b - m for b, m in zip(b_fold, m_fold)]),
            "pair_counts": pair_counts("B0", "M10", ("CY15", "CY28", "CY51")),
        },
        "CY_M10_vs_LR": {
            "E_B": m_total,
            "E_M": lr_total,
            "per_period": {
                name: {"M10": m_errors[name][0], "LR": lr_errors[name][0]}
                for name in cy_periods
            },
            "per_embryo": {"M10": m_fold, "LR": lr_fold},
            "result": classify_acceptance(m_total, lr_total, [m_errors[name][0] for name in cy_periods], [lr_errors[name][0] for name in cy_periods]),
            "pair_counts": pair_counts("M10", "LR", ("CY15", "CY28", "CY51")),
        },
    }
    t16_m4_total, t16_m4_fold = errors("T16", "M4")
    t16_m10_total, t16_m10_fold = errors("T16", "M10")
    t16_b0_total, t16_b0_fold = errors("T16", "B0")
    result["T16_M4_vs_M10"] = {
        "E_M4": t16_m4_total,
        "E_M10": t16_m10_total,
        "per_period": {"T16": {"M4": t16_m4_total, "M10": t16_m10_total}},
        "per_embryo": {"M4": t16_m4_fold, "M10": t16_m10_fold},
        "result": classify_acceptance(t16_m4_total, t16_m10_total, [t16_m4_total], [t16_m10_total], common_lower_bound=0),
        "pair_counts": pair_counts("M4", "M10", ("T16",)),
    }
    result["T16_B0_vs_M10"] = {
        "E_B0": t16_b0_total,
        "E_M10": t16_m10_total,
        "per_period": {"T16": {"B0": t16_b0_total, "M10": t16_m10_total}},
        "per_embryo": {"B0": t16_b0_fold, "M10": t16_m10_fold},
        "result": classify_acceptance(t16_b0_total, t16_m10_total, [t16_b0_total], [t16_m10_total], common_lower_bound=0),
        "pair_counts": pair_counts("B0", "M10", ("T16",)),
    }
    decomposition: dict[str, int] = {}
    for method in ("A1_no_scale", "A2_hvg", "A3_greedy", "A4_on_S", "A5_argmax"):
        decomposition[method] = sum(errors(name, method)[0] for name in ("CY15", "CY28", "CY51")) - m_total
    result["decomposition_error_difference_vs_M10"] = decomposition
    return result


# Published scientific extract, not the original internal specification.
SPECIFICATION_PATH = "specifications/stage1_benchmark.md"
SPECIFICATION_EXTRACT_SHA256 = "5e96a9d7c87a9d7062394d9b7d04ae12ba358eb810e0bfef809b472813e0a57b"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path, repo_root: Path) -> str:
    path, root = Path(path).resolve(), Path(repo_root).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name


def _write_csv(path: Path, frame: pd.DataFrame, columns: list[str]) -> None:
    path.write_text(frame.reindex(columns=columns).to_csv(index=False, lineterminator="\n", na_rep=""), encoding="utf-8")


def _git_metadata(repo_root: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], check=True, capture_output=True, text=True).stdout)
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "", False


def check_m4_reproduction(predictions: pd.DataFrame, reference: pd.DataFrame) -> None:
    required = {"fold", "cell_id", "stage1_label"}
    if not required.issubset(predictions.columns) or not required.issubset(reference.columns):
        raise ValueError("M4 reproduction tables must contain fold, cell_id, and stage1_label")
    left = predictions.loc[:, ["fold", "cell_id", "stage1_label"]].copy()
    right = reference.loc[:, ["fold", "cell_id", "stage1_label"]].copy()
    left[["fold", "cell_id", "stage1_label"]] = left[["fold", "cell_id", "stage1_label"]].astype(str)
    right[["fold", "cell_id", "stage1_label"]] = right[["fold", "cell_id", "stage1_label"]].astype(str)
    left = left.sort_values(["fold", "cell_id"], kind="mergesort").reset_index(drop=True)
    right = right.sort_values(["fold", "cell_id"], kind="mergesort").reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("M4 reproduction check failed")


def check_entry_gates(repo_root: Path, output_dir: Path, reference: pd.DataFrame, *, git_status: str | None = None) -> None:
    if git_status is None:
        git_status = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], check=True, capture_output=True, text=True).stdout
    if git_status:
        raise RuntimeError("working tree is not clean")
    specification = repo_root / SPECIFICATION_PATH
    if not specification.is_file() or _sha256(specification) != SPECIFICATION_EXTRACT_SHA256:
        raise RuntimeError(f"specification extract is missing or altered: {SPECIFICATION_PATH}")
    if output_dir.exists():
        raise RuntimeError(f"output directory already exists: {output_dir}")
    if not reference.empty and not {"fold", "cell_id", "stage1_label"}.issubset(reference.columns):
        raise ValueError("M4 reference table is missing required columns")


def run_analysis(datasets: list[Dataset], output_dir: Path, *, repo_root: Path) -> Path:
    if output_dir.exists():
        raise RuntimeError(f"output directory already exists: {output_dir}")
    incomplete = output_dir.parent / ".stage1_benchmark-incomplete"
    if incomplete.exists():
        raise RuntimeError(f"incomplete output directory already exists: {incomplete}")
    for dataset in datasets:
        dataset.validate()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    incomplete.mkdir()
    try:
        prediction_frames = []
        marker_rows: list[dict[str, object]] = []
        for dataset in datasets:
            frame, dataset_markers = _predictions_for_dataset(dataset)
            prediction_frames.append(frame)
            marker_rows.extend(dataset_markers)
        predictions = pd.concat(prediction_frames, ignore_index=True)
        summary, per_embryo = _summary_tables(predictions, datasets)
        by_name = {dataset.name: dataset for dataset in datasets}
        transfer = run_transfer(by_name["T16"], by_name["CY15"])
        acceptance = _acceptance(predictions, datasets)
        predictions_columns = ["dataset", "method", "fold", "cell_id", "label", "label_kind", "assigned", "correct", "assigned_in_embryo"]
        summary_columns = ["dataset", "method", "fine_correct", "fine_total", "fine_mean_embryo", "fine_reachable_total", "group_correct", "group_total", "group_mean_embryo", "MS_C_correct", "MS_C_total"]
        embryo_columns = ["dataset", "method", "fold", "fine_correct", "fine_total", "group_correct", "group_total"]
        marker_columns = ["dataset", "fold", "identity", "rank", "gene", "score", "n_train_cells", "n_detected"]
        transfer_columns = ["direction", "method", "fold", "cell_id", "true_coarse", "assigned_coarse", "correct", "n_target_zero_sigma"]
        _write_csv(incomplete / "predictions.csv", predictions, predictions_columns)
        _write_csv(incomplete / "summary.csv", summary, summary_columns)
        _write_csv(incomplete / "per_embryo.csv", per_embryo, embryo_columns)
        _write_csv(incomplete / "markers.csv", pd.DataFrame(marker_rows), marker_columns)
        _write_csv(incomplete / "transfer.csv", transfer, transfer_columns)
        (incomplete / "acceptance.json").write_text(json.dumps(acceptance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        commit, dirty = _git_metadata(repo_root)
        input_hashes = {}
        for dataset in datasets:
            for kind, path in sorted(dataset.input_paths.items()):
                input_hashes[f"{dataset.name}/{kind}"] = {"path": _relative(path, repo_root), "sha256": _sha256(path)}
        specification_path = repo_root / SPECIFICATION_PATH
        manifest = {
            "commit": commit,
            "dirty": dirty,
            "specification_extract": {"path": SPECIFICATION_PATH, "sha256": _sha256(specification_path)},
            "input_sha256": input_hashes,
            "versions": {"numpy": version("numpy"), "pandas": version("pandas"), "scipy": version("scipy")},
            "parameters": {
                "marker_genes_per_identity": 20,
                "standardizer_clip": 10.0,
                "softmax_temperature": 1.0,
                "hvg_genes": 500,
                "logistic_regression": {"objective": "sum cross_entropy + 0.5 * ||W||_F^2", "method": "L-BFGS-B", "initial": "zeros", "gtol": 1e-6, "maxiter": 1000},
                "acceptance": {"common_lower_bound": 8, "minimum_reduction": 5, "avoidable_reduction": 0.25},
            },
            "output_sha256": {filename: _sha256(incomplete / filename) for filename in OUTPUT_FILENAMES},
        }
        (incomplete / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        incomplete.replace(output_dir)
    except Exception:
        if incomplete.exists():
            shutil.rmtree(incomplete)
        raise
    return output_dir


def _load_dataset(root: Path, name: str, directory: Path) -> Dataset:
    cells_path = directory / "cells.csv"
    expression_path = directory / "expression.csv"
    cells = pd.read_csv(cells_path, dtype=str).set_index("cell_id")
    expression = pd.read_csv(expression_path).set_index("cell_id")
    if set(cells.index) != set(expression.index):
        raise ValueError(f"{name} expression and cells cell_id sets differ")
    expression = expression.reindex(cells.index)
    m4_genes = []
    input_paths = {"cells.csv": cells_path, "expression.csv": expression_path}
    if name == "T16":
        features_path = directory / "features.csv"
        m4_genes = pd.read_csv(features_path)["gene"].astype(str).tolist()
        input_paths["features.csv"] = features_path
    ambiguity_groups = tuple(_t16_groups()) if name == "T16" else tuple()
    return Dataset(
        name=name,
        expression=expression,
        cells=cells,
        m4_genes=m4_genes,
        input_paths=input_paths,
        ambiguity_groups=ambiguity_groups,
    )


def load_real_datasets(root: Path) -> list[Dataset]:
    directories = {
        "T16": root / "data/reference/derived",
        "CY15": root / "data/reference/derived_cole_yanai/stage15",
        "CY28": root / "data/reference/derived_cole_yanai/stage28",
        "CY51": root / "data/reference/derived_cole_yanai/stage51",
    }
    datasets = [_load_dataset(root, name, directories[name]) for name in DATASET_ORDER]
    datasets[0].input_paths["config_tintori16.yaml"] = root / "examples/c_elegans/config_tintori16.yaml"
    datasets[0].input_paths["d2_stage1_cells.csv"] = root / "runs/c_elegans_tintori16_diagnosis/d2_stage1_cells.csv"
    return datasets


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    output_dir = root / "runs/stage1_benchmark"
    reference_path = root / "runs/c_elegans_tintori16_diagnosis/d2_stage1_cells.csv"
    reference = pd.read_csv(reference_path)
    check_entry_gates(root, output_dir, reference)
    datasets = load_real_datasets(root)
    t16_m4_rows, _ = _predictions_for_dataset(datasets[0], methods=("M4",))
    m4_reference = reference.loc[
        reference["gene_set"].eq("tintori26") & reference["normalization"].eq("l1") & reference["assignment"].eq("unique"),
        ["fold", "cell_id", "stage1_label"],
    ]
    check_m4_reproduction(
        t16_m4_rows.loc[t16_m4_rows["method"].eq("M4"), ["fold", "cell_id", "assigned"]].rename(columns={"assigned": "stage1_label"}),
        m4_reference,
    )
    run_analysis(datasets, output_dir, repo_root=root)


if __name__ == "__main__":
    main()
