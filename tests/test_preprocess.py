import numpy as np
import pandas as pd
import pytest

from chacam.preprocess import Standardizer, fit_standardizer, select_hvg_genes, select_markers


def test_select_markers_scores_ties_excludes_nonpositive_and_deduplicates_in_order():
    expression = pd.DataFrame(
        [
            [3.0, 0.0, 0.0, 1.0],
            [3.0, 0.0, 0.0, 1.0],
            [0.0, 2.0, 0.0, 1.0],
            [0.0, 2.0, 0.0, 1.0],
            [2.0, 1.0, 0.0, 1.0],
        ],
        index=["a1", "a2", "b1", "b2", "c1"],
        columns=["g1", "g2", "g3", "g4"],
    )
    labels = pd.Series(["A", "A", "B", "B", "C"], index=expression.index)

    assert select_markers(expression, labels, 20) == ["g1", "g2"]
    assert select_markers(expression, labels, 20, exclude=["g1"]) == ["g2"]


def test_select_markers_uses_equal_weight_for_other_identities():
    rows = [[0.8, 0.5, "B"]]
    rows.extend([[0.0, 0.0, "A"] for _ in range(100)])
    rows.append([1.0, 0.0, "C"])
    expression = pd.DataFrame(rows, columns=["x", "y", "label"]).drop(columns="label")
    labels = pd.Series([row[2] for row in rows], index=expression.index)

    assert select_markers(expression, labels, 1)[0] == "y"


def test_select_hvg_uses_population_variance_stable_order_and_exclusion():
    expression = pd.DataFrame(
        [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        columns=["first", "tie", "last"],
    )
    assert select_hvg_genes(expression, 2) == ["first", "tie"]
    assert select_hvg_genes(expression, 2, exclude=["first"]) == ["tie", "last"]


def test_fit_standardizer_is_training_only_ddof_zero_and_clips_transform():
    training = pd.DataFrame([[0.0, 1.0], [2.0, 3.0]], index=["t1", "t2"], columns=["g1", "g2"])
    standardizer = fit_standardizer(training, ["g1", "g2"])

    assert isinstance(standardizer, Standardizer)
    np.testing.assert_allclose(standardizer.mean.to_numpy(), [1.0, 2.0])
    np.testing.assert_allclose(standardizer.std.to_numpy(), [1.0, 1.0])
    target = pd.DataFrame([[101.0, -100.0]], index=["heldout"], columns=["g1", "g2"])
    transformed = standardizer.transform(target)
    np.testing.assert_allclose(transformed.to_numpy(), [[10.0, -10.0]])


def test_fit_standardizer_rejects_zero_rows_and_zero_variance():
    with pytest.raises(ValueError, match="at least one row"):
        fit_standardizer(pd.DataFrame(columns=["g1"]), ["g1"])
    with pytest.raises(ValueError, match="standard deviation"):
        fit_standardizer(pd.DataFrame([[1.0], [1.0]], columns=["g1"]), ["g1"])


def test_hvg_and_marker_preprocessing_reject_nonfinite_and_empty_markers():
    with pytest.raises(ValueError, match="finite"):
        select_hvg_genes(pd.DataFrame([[np.inf]], columns=["g1"]), 1)
    with pytest.raises(ValueError, match="no positive"):
        select_markers(
            pd.DataFrame([[1.0], [1.0]], columns=["g1"]),
            pd.Series(["A", "B"]),
            1,
        )
