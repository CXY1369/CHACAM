"""Training-only gene selection and expression standardization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


def _validate_n(n: int) -> int:
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) or n <= 0:
        raise ValueError("n must be a positive integer")
    return int(n)


def _numeric_expression(expression: pd.DataFrame, *, require_rows: bool = True) -> pd.DataFrame:
    if not isinstance(expression, pd.DataFrame):
        raise TypeError("expression must be a pandas DataFrame")
    if expression.columns.duplicated().any():
        raise ValueError("expression contains duplicate gene columns")
    if require_rows and expression.empty:
        raise ValueError("expression must contain at least one row")
    numeric = expression.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if numeric.isna().any().any() or not np.isfinite(values).all():
        raise ValueError("expression contains non-finite values")
    return numeric


def _gene_pool(expression: pd.DataFrame, exclude: Iterable[str]) -> list[str]:
    excluded = {str(gene) for gene in exclude}
    genes = [str(gene) for gene in expression.columns if str(gene) not in excluded]
    if not genes:
        raise ValueError("gene pool is empty")
    return genes


def select_hvg_genes(expression: pd.DataFrame, n: int, *, exclude: Iterable[str] = ()) -> list[str]:
    """Select the top-n genes by population variance in stable column order."""

    n = _validate_n(n)
    numeric = _numeric_expression(expression)
    genes = _gene_pool(numeric, exclude)
    variances = numeric.loc[:, genes].var(axis=0, ddof=0).to_numpy(dtype=float)
    order = np.argsort(-variances, kind="stable")[:n]
    return [genes[int(index)] for index in order]


def _align_labels(labels: pd.Series | Iterable[str], index: pd.Index) -> pd.Series:
    if isinstance(labels, pd.DataFrame):
        if "label" not in labels.columns:
            raise ValueError("labels DataFrame must contain a label column")
        labels = labels["label"]
    if isinstance(labels, pd.Series):
        if labels.index.equals(index):
            aligned = labels.copy()
        elif set(index).issubset(set(labels.index)):
            aligned = labels.reindex(index)
        else:
            raise ValueError("labels cannot be aligned to expression rows by cell ID")
    else:
        values = list(labels)
        if len(values) != len(index):
            raise ValueError("labels and expression must have the same number of rows")
        aligned = pd.Series(values, index=index)
    if aligned.isna().any():
        raise ValueError("labels contain missing values")
    return aligned.astype(str)


def _marker_scores(expression: pd.DataFrame, labels: pd.Series, genes: list[str]) -> tuple[list[str], pd.DataFrame]:
    identities = list(dict.fromkeys(labels.tolist()))
    if len(identities) < 2:
        raise ValueError("select_markers requires at least two identities")
    means = expression.loc[:, genes].assign(_label=labels).groupby(
        "_label", sort=False, observed=False
    ).mean(numeric_only=True)
    score_rows: list[pd.Series] = []
    for identity in identities:
        rest = means.drop(index=identity).mean(axis=0)
        score_rows.append(means.loc[identity] - rest)
    scores = pd.DataFrame(score_rows, index=identities, columns=genes)
    return identities, scores


def select_markers(
    expression: pd.DataFrame,
    labels: pd.Series | Iterable[str],
    n: int,
    *,
    exclude: Iterable[str] = (),
) -> list[str]:
    """Select up to n positive identity-vs-other mean-difference markers per identity."""

    n = _validate_n(n)
    numeric = _numeric_expression(expression)
    aligned_labels = _align_labels(labels, numeric.index)
    genes = _gene_pool(numeric, exclude)
    identities, scores = _marker_scores(numeric, aligned_labels, genes)
    selected: list[str] = []
    for identity in identities:
        identity_scores = scores.loc[identity]
        positive = [gene for gene in genes if identity_scores[gene] > 0]
        positive.sort(key=lambda gene: -float(identity_scores[gene]))
        selected.extend(positive[:n])
    selected = list(dict.fromkeys(selected))
    if not selected:
        raise ValueError("no positive marker genes were selected")
    return selected


@dataclass
class Standardizer:
    genes: list[str]
    mean: pd.Series
    std: pd.Series
    clip: float

    def transform(self, expression: pd.DataFrame) -> pd.DataFrame:
        numeric = _numeric_expression(expression, require_rows=False)
        missing = [gene for gene in self.genes if gene not in numeric.columns]
        if missing:
            raise ValueError("expression is missing genes: " + ", ".join(missing))
        selected = numeric.loc[:, self.genes]
        transformed = selected.subtract(self.mean, axis="columns").divide(self.std, axis="columns")
        return transformed.clip(lower=-self.clip, upper=self.clip)


def fit_standardizer(
    expression: pd.DataFrame,
    genes: Iterable[str],
    *,
    clip: float = 10.0,
) -> Standardizer:
    """Fit a population z-score transform on the supplied training rows."""

    if not isinstance(clip, (int, float, np.integer, np.floating)) or isinstance(clip, (bool, np.bool_)):
        raise ValueError("clip must be a positive finite number")
    clip = float(clip)
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be a positive finite number")
    numeric = _numeric_expression(expression)
    requested = list(dict.fromkeys(str(gene) for gene in genes))
    if not requested:
        raise ValueError("genes must not be empty")
    missing = [gene for gene in requested if gene not in numeric.columns]
    if missing:
        raise ValueError("expression is missing genes: " + ", ".join(missing))
    selected = numeric.loc[:, requested]
    mean = selected.mean(axis=0)
    std = selected.std(axis=0, ddof=0)
    if (std <= 0).any() or not np.isfinite(std.to_numpy(dtype=float)).all():
        raise ValueError("standard deviation must be positive for every gene")
    return Standardizer(genes=requested, mean=mean, std=std, clip=clip)
