import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_BENCHMARK_PATH = Path(__file__).parents[1] / "examples" / "c_elegans" / "stage1_benchmark.py"
_BENCHMARK_SPEC = importlib.util.spec_from_file_location("stage1_benchmark", _BENCHMARK_PATH)
benchmark = importlib.util.module_from_spec(_BENCHMARK_SPEC)
sys.modules["stage1_benchmark"] = benchmark
assert _BENCHMARK_SPEC.loader is not None
_BENCHMARK_SPEC.loader.exec_module(benchmark)


def _small_dataset(name: str) -> benchmark.Dataset:
    labels = ["ABalx", "ABarx", "MSa", "Ca"] if name == "T16" else ["ABala", "ABara", "MSx", "Cx"]
    rows = []
    cell_rows = []
    for fold in ("e1", "e2"):
        for index, label in enumerate(labels):
            values = [0.0] * 4
            values[index] = 4.0
            rows.append([f"{fold}_{index}", *values])
            if name == "T16":
                kind, state = ("group", "") if label.endswith("x") else ("fine", "")
            else:
                kind, state = (("equivalence", "a b") if label in {"MSx", "Cx"} else ("fine", label))
            cell_rows.append([f"{fold}_{index}", fold, label, kind, state])
    expression = pd.DataFrame(rows, columns=["cell_id", "g1", "g2", "g3", "g4"]).set_index("cell_id")
    cells = pd.DataFrame(cell_rows, columns=["cell_id", "sample_id", "label", "label_kind", "s4_state"]).set_index("cell_id")
    return benchmark.Dataset(name=name, expression=expression, cells=cells, m4_genes=["g1", "g2", "g3", "g4"])


def _zero_sigma_transfer_datasets() -> tuple[benchmark.Dataset, benchmark.Dataset]:
    source_expression = pd.DataFrame(
        [[10.0, 0.0], [0.0, 10.0], [0.0, 1.0], [1.0, 0.0]],
        index=["s0", "s1", "s2", "s3"],
        columns=["g1", "g2"],
    )
    source_cells = pd.DataFrame(
        {
            "sample_id": ["source"] * 4,
            "label": ["ABalx", "ABarx", "MSa", "Ca"],
        },
        index=source_expression.index,
    )
    source = benchmark.Dataset("T16", source_expression, source_cells, ["g1", "g2"])

    target_rows = []
    target_cells = []
    labels = ["ABala", "ABara", "MSx", "Cx"]
    for fold, g1_values, g2_values in (
        ("e1", [5.0, 5.0, 5.0, 5.0], [0.0, 1.0, 3.0, 3.0]),
        ("e2", [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 2.0, 3.0]),
        ("e3", [0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]),
    ):
        for index, label in enumerate(labels):
            cell_id = f"{fold}_{index}"
            target_rows.append([cell_id, g1_values[index], g2_values[index]])
            kind, state = (("equivalence", "a b") if label in {"MSx", "Cx"} else ("fine", label))
            target_cells.append([cell_id, fold, label, kind, state])
    target_expression = pd.DataFrame(target_rows, columns=["cell_id", "g1", "g2"]).set_index("cell_id")
    target_cells = pd.DataFrame(
        target_cells,
        columns=["cell_id", "sample_id", "label", "label_kind", "s4_state"],
    ).set_index("cell_id")
    target = benchmark.Dataset("CY15", target_expression, target_cells, ["g1", "g2"])
    return source, target


def test_reference_spectra_use_method_specific_training_path():
    expression = pd.DataFrame([[100.0], [101.0], [0.0]], index=["a", "b", "c"], columns=["g"])
    labels = pd.Series(["A", "A", "B"], index=expression.index)
    records = benchmark.marker_records(expression, labels, 1)
    assert records[0]["gene"] == "g"
    assert records[0]["n_train_cells"] == 2
    assert records[0]["n_detected"] == 2

    standardized = benchmark.fit_standardizer(expression.iloc[:2], ["g"])
    reference = benchmark.training_reference(standardized.transform(expression.iloc[:2]), labels.iloc[:2])
    assert reference.loc["A", "g"] == pytest.approx(0.0)
    large = pd.DataFrame([[0.0]] * 101 + [[100.0]], columns=["g"])
    large_labels = pd.Series(["B"] * 101 + ["A"])
    large_standardizer = benchmark.fit_standardizer(large, ["g"])
    clipped_reference = benchmark.training_reference(large_standardizer.transform(large), large_labels)
    unclipped_reference = benchmark.training_reference(
        (large - large_standardizer.mean) / large_standardizer.std,
        large_labels,
    )
    assert clipped_reference.loc["A", "g"] == pytest.approx(10.0)
    assert unclipped_reference.loc["A", "g"] > clipped_reference.loc["A", "g"]

    rows = [["heldout", "e2", "A"]]
    rows.extend([[f"b{index}", "e1", "B"] for index in range(101)])
    rows.append(["a_outlier", "e1", "A"])
    fold_expression = pd.DataFrame(
        [[0.0] for _ in range(1)] + [[0.0] for _ in range(101)] + [[100.0]],
        index=[row[0] for row in rows],
        columns=["g"],
    )
    fold_cells = pd.DataFrame(rows, columns=["cell_id", "sample_id", "label"]).set_index("cell_id")
    fold_dataset = benchmark.Dataset("T16", fold_expression, fold_cells, ["g"])
    for method in ("B0", "M4", "A1_no_scale"):
        fold_artifacts = benchmark.fit_fold_artifacts(fold_dataset, "e2", method)
        assert fold_artifacts.profiles.loc["A", "g"] == pytest.approx(100.0)
    fold_artifacts = benchmark.fit_fold_artifacts(fold_dataset, "e2", "M10")
    assert fold_artifacts.profiles.loc["A", "g"] == pytest.approx(10.0)


def test_transfer_b0_reference_is_raw_identity_mean(monkeypatch):
    source = _small_dataset("T16")
    source.expression.loc[:, "g1"] = 20.0
    target = _small_dataset("CY15")
    captured = []
    real_attention = benchmark.attention

    def record_attention(target_expression, reference, normalization):
        captured.append(reference.copy())
        return real_attention(target_expression, reference, normalization)

    monkeypatch.setattr(benchmark, "TRANSFER_METHODS", ("B0",))
    monkeypatch.setattr(benchmark, "select_hvg_genes", lambda *args, **kwargs: ["g1"])
    monkeypatch.setattr(benchmark, "attention", record_attention)
    benchmark._transfer_direction(source, target)
    assert captured
    assert all(reference.loc["ABalx", "g1"] == pytest.approx(20.0) for reference in captured)


def test_fold_artifacts_do_not_change_when_heldout_expression_or_labels_change():
    dataset = _small_dataset("T16")
    first = benchmark.fit_fold_artifacts(dataset, "e1", "LR")
    changed = dataset.expression.copy()
    changed.loc["e1_0", "g1"] = 999.0
    changed_cells = dataset.cells.copy()
    changed_cells.loc["e1_0", "label"] = "MSa"
    changed_dataset = benchmark.Dataset(
        name=dataset.name,
        expression=changed,
        cells=changed_cells,
        m4_genes=dataset.m4_genes,
    )
    second = benchmark.fit_fold_artifacts(changed_dataset, "e1", "LR")
    assert first.genes == second.genes
    pd.testing.assert_frame_equal(first.profiles, second.profiles)
    np.testing.assert_allclose(first.standardizer.mean, second.standardizer.mean)
    np.testing.assert_allclose(first.standardizer.std, second.standardizer.std)
    np.testing.assert_allclose(first.logistic.weights, second.logistic.weights)
    np.testing.assert_allclose(first.logistic.intercept, second.logistic.intercept)


def test_t16_non_m4_gene_pool_excludes_f19f10_1():
    expression = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]], columns=["F19F10.1", "g"])
    labels = pd.Series(["A", "B"])
    assert "F19F10.1" in benchmark.method_genes(expression, labels, "T16", "M4", ["F19F10.1", "g"])
    assert "F19F10.1" not in benchmark.method_genes(expression, labels, "T16", "B0", ["F19F10.1", "g"])
    assert "F19F10.1" not in benchmark.method_genes(expression, labels, "T16", "M10", ["F19F10.1", "g"])


def test_cy_label_kind_uses_cells_column_before_t16_label_set():
    dataset = _small_dataset("CY15")
    dataset.cells.loc["e1_0", "label"] = "Ca"
    dataset.cells.loc["e1_0", "label_kind"] = "equivalence"
    predictions, _ = benchmark._predictions_for_dataset(dataset, methods=("B0",))
    row = predictions.loc[predictions["cell_id"].eq("e1_0")].iloc[0]
    assert row["label_kind"] == "equivalence"


def test_cy_capacity_table_uses_fine_one_and_equivalence_state_count():
    cells = pd.DataFrame(
        {
            "label": ["fine", "eq", "eq"],
            "label_kind": ["fine", "equivalence", "equivalence"],
            "s4_state": ["fine", "a b", "a b"],
        }
    )
    assert benchmark.capacities_for_dataset(cells, ["fine", "eq"], "CY15") == {"fine": 1, "eq": 2}


def test_t16_capacity_uses_configured_group_candidates():
    groups = [SimpleNamespace(name="ABalx", candidates=("a", "b", "c"))]
    assert benchmark.capacities_for_dataset(pd.DataFrame(), ["ABalx", "MSa"], "T16", ambiguity_groups=groups) == {
        "ABalx": 3,
        "MSa": 1,
    }


def test_logistic_gradient_and_fit_are_deterministic():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([0, 1, 2])
    params = np.linspace(-0.2, 0.3, 3 * 2 + 3)
    value, gradient = benchmark.logistic_objective_gradient(params, X, y, 3)
    numerical = np.zeros_like(params)
    epsilon = 1e-6
    for index in range(len(params)):
        plus = params.copy()
        minus = params.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numerical[index] = (
            benchmark.logistic_objective_gradient(plus, X, y, 3)[0]
            - benchmark.logistic_objective_gradient(minus, X, y, 3)[0]
        ) / (2 * epsilon)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-6)
    first = benchmark.fit_logistic_regression(pd.DataFrame(X), pd.Series(["A", "B", "C"]))
    second = benchmark.fit_logistic_regression(pd.DataFrame(X), pd.Series(["A", "B", "C"]))
    np.testing.assert_allclose(first.predict_proba(pd.DataFrame(X)), second.predict_proba(pd.DataFrame(X)))
    np.testing.assert_allclose(first.predict_proba(pd.DataFrame(X)).sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="did not converge"):
        benchmark.fit_logistic_regression(pd.DataFrame(X), pd.Series(["A", "B", "C"]), maxiter=0)


@pytest.mark.parametrize(
    ("e_b", "e_m", "b", "m", "expected"),
    [
        (19, 8, [1] * 3, [0] * 3, "improved"),
        (10, 6, [1] * 3, [0] * 3, "near_upper_bound"),
        (12, 8, [1] * 3, [0] * 3, "near_upper_bound"),
        (13, 8, [1] * 3, [0] * 3, "improved"),
        (13, 10, [1] * 3, [0] * 3, "not_met"),
        (28, 23, [2] * 3, [1] * 3, "improved"),
        (20, 20, [1] * 3, [1] * 3, "not_met"),
        (20, 19, [1, 1, 0], [1, 0, 0], "not_met"),
        (20, 14, [2, 2, 2], [1, 1, 3], "not_met"),
        (10, 11, [1] * 3, [1] * 3, "worse"),
        (29, 24, [10, 10, 9], [9, 9, 6], "not_met"),
    ],
)
def test_acceptance_rules_cover_boundaries(e_b, e_m, b, m, expected):
    assert benchmark.classify_acceptance(e_b, e_m, b, m) == expected
    if e_b == 19:
        assert benchmark.classify_acceptance(19, 8, [1] * 16, [0] * 16) == "improved"
        assert benchmark.classify_acceptance(20, 16, [1] * 16, [0] * 16) == "not_met"


def test_sign_flip_p_handles_zero_and_all_nonnegative_differences():
    assert benchmark.sign_flip_p([2, 0, 1]) == pytest.approx(0.25)
    assert benchmark.sign_flip_p([0, 0]) == pytest.approx(1.0)


def test_acceptance_uses_period_totals_for_denial_but_embryos_for_sign_flip():
    rows = []
    for dataset_name in ("CY15", "CY28", "CY51"):
        for fold in ("e1", "e2"):
            for method in ("B0", "M10", "LR"):
                n_wrong = 7 if method == "B0" else (8 if method == "M10" and fold == "e1" else 0)
                if method == "LR":
                    n_wrong = 8 if fold == "e1" else 0
                for index in range(8):
                    rows.append(
                        {
                            "dataset": dataset_name,
                            "method": method,
                            "fold": fold,
                            "cell_id": f"{dataset_name}_{fold}_{method}_{index}",
                            "label_kind": "fine",
                            "correct": index >= n_wrong,
                        }
                    )
    comparison = benchmark._acceptance(pd.DataFrame(rows), [])["CY_B0_vs_M10"]
    assert comparison["result"] == "improved"
    assert comparison["per_period"] == {
        "CY15": {"B0": 14, "M10": 8},
        "CY28": {"B0": 14, "M10": 8},
        "CY51": {"B0": 14, "M10": 8},
    }
    assert comparison["per_embryo"]["B0"] == [7, 7, 7, 7, 7, 7]
    assert comparison["per_embryo"]["M10"] == [8, 0, 8, 0, 8, 0]


def test_acceptance_pair_counts_only_include_fine_cells():
    rows = []
    for method, values in (("M4", [True, True]), ("M10", [False, True])):
        for cell_id, label_kind, correct in zip(("fine", "group"), ("fine", "group"), values):
            rows.append(
                {
                    "dataset": "T16",
                    "method": method,
                    "fold": "e1",
                    "cell_id": cell_id,
                    "label_kind": label_kind,
                    "correct": correct,
                }
            )
    result = benchmark._acceptance(pd.DataFrame(rows), [])
    assert result["T16_M4_vs_M10"]["pair_counts"] == {
        "only_left": 1,
        "only_right": 0,
        "both_correct": 0,
        "both_wrong": 0,
    }


def test_transfer_map_and_target_standardizer_exclude_current_embryo():
    assert benchmark.coarse_label("ABplx", "T16") == "ABp"
    assert benchmark.coarse_label("ABpxa", "CY15") == "ABp"
    with pytest.raises(ValueError, match="outside"):
        benchmark.coarse_label("outside", "CY15")

    expression = pd.DataFrame([[0.0], [2.0], [100.0]], index=["e1", "e2", "e3"], columns=["g"])
    cells = pd.DataFrame({"sample_id": ["fold", "other", "other"]}, index=expression.index)
    first = benchmark.transfer_target_standardizer(expression, cells, "fold", ["g"])
    changed = expression.copy()
    changed.loc["e1", "g"] = 9999.0
    second = benchmark.transfer_target_standardizer(changed, cells, "fold", ["g"])
    pd.testing.assert_series_equal(first.mean, second.mean)
    pd.testing.assert_series_equal(first.std, second.std)
    with pytest.raises(ValueError, match="at least one row"):
        benchmark.transfer_target_standardizer(expression.iloc[:1], pd.DataFrame({"sample_id": ["fold"]}, index=["e1"]), "fold", ["g"])


def test_transfer_target_zero_sigma_is_removed_from_m10_and_zeroed_for_lr(monkeypatch):
    source, target = _zero_sigma_transfer_datasets()
    target_fit = benchmark.transfer_target_standardizer(target.expression, target.cells, "e1", ["g1", "g2"])
    outside = target.expression.loc[target.cells["sample_id"].ne("e1"), ["g1", "g2"]]
    pd.testing.assert_series_equal(target_fit.mean, outside.mean(), check_names=False)
    pd.testing.assert_series_equal(target_fit.std, outside.std(ddof=0), check_names=False)
    monkeypatch.setattr(benchmark, "select_markers", lambda *args, **kwargs: ["g1", "g2"])
    monkeypatch.setattr(benchmark, "TRANSFER_METHODS", ("M10", "LR_argmax"))
    result = benchmark._transfer_direction(source, target)
    e1 = result.loc[result["fold"].eq("e1")]
    assert set(e1["n_target_zero_sigma"]) == {1}

    monkeypatch.setattr(benchmark, "TRANSFER_METHODS", ("M10",))
    monkeypatch.setattr(benchmark, "select_markers", lambda *args, **kwargs: ["g2"])
    removed = benchmark._transfer_direction(source, target)
    pd.testing.assert_series_equal(
        e1.loc[e1["method"].eq("M10"), "assigned_coarse"].reset_index(drop=True),
        removed.loc[removed["fold"].eq("e1"), "assigned_coarse"].reset_index(drop=True),
    )

    monkeypatch.setattr(benchmark, "TRANSFER_METHODS", ("LR_argmax",))
    monkeypatch.setattr(benchmark, "select_markers", lambda *args, **kwargs: ["g1", "g2"])
    changed_target = benchmark.Dataset(
        target.name,
        target.expression.copy(),
        target.cells.copy(),
        target.m4_genes,
    )
    changed_target.expression.loc[changed_target.cells["sample_id"].eq("e1"), "g1"] = 999.0
    changed = benchmark._transfer_direction(source, changed_target)
    original_lr = result.loc[(result["method"].eq("LR_argmax")) & result["fold"].eq("e1"), "assigned_coarse"].reset_index(drop=True)
    changed_lr = changed.loc[changed["fold"].eq("e1"), "assigned_coarse"].reset_index(drop=True)
    pd.testing.assert_series_equal(original_lr, changed_lr)

    source_fit = benchmark.fit_standardizer(source.expression, ["g1", "g2"])
    profiles = benchmark.training_reference(source_fit.transform(source.expression), source.cells["label"])
    target_training = target.expression.loc[target.cells["sample_id"].ne("e1"), ["g1", "g2"]]
    target_mean = target_training.mean()
    target_std = target_training.std(ddof=0).replace(0.0, 1.0)
    bad_target = ((target.expression.loc[["e1_2"], ["g1", "g2"]] - target_mean) / target_std)
    bad_label = benchmark.attention(bad_target, profiles, "softmax").L.idxmax(axis=1).iloc[0]
    good_label = benchmark.attention(
        bad_target.loc[:, ["g2"]], profiles.loc[:, ["g2"]], "softmax"
    ).L.idxmax(axis=1).iloc[0]
    assert bad_label != good_label


def test_transfer_scores_only_current_target_embryo_for_all_methods(monkeypatch):
    source, target = _small_dataset("T16"), _small_dataset("CY15")
    monkeypatch.setattr(benchmark, "select_markers", lambda *args, **kwargs: ["g1", "g2"])
    monkeypatch.setattr(benchmark, "select_hvg_genes", lambda *args, **kwargs: ["g1", "g2"])
    monkeypatch.setattr(benchmark, "TRANSFER_METHODS", ("M10", "B0", "LR_argmax"))
    calls = []
    real_attention = benchmark.attention
    real_predict = benchmark.LogisticModel.predict_proba

    def record_attention(target_expression, reference, normalization):
        calls.append(("attention", tuple(target_expression.index)))
        return real_attention(target_expression, reference, normalization)

    def record_predict(model, target_expression):
        calls.append(("predict_proba", tuple(target_expression.index)))
        return real_predict(model, target_expression)

    monkeypatch.setattr(benchmark, "attention", record_attention)
    monkeypatch.setattr(benchmark.LogisticModel, "predict_proba", record_predict)
    benchmark._transfer_direction(source, target)
    expected = {tuple(target.cells.index[target.cells["sample_id"].eq(fold)]) for fold in ("e1", "e2")}
    assert calls
    assert {indices for _kind, indices in calls} == expected
    assert {kind for kind, _indices in calls} == {"attention", "predict_proba"}


def test_transfer_b0_current_rows_are_not_affected_by_other_embryo_cells(monkeypatch):
    source = benchmark.Dataset(
        "T16",
        pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=["s0", "s1"], columns=["g1", "g2"]),
        pd.DataFrame({"sample_id": ["s" , "s"], "label": ["ABalx", "ABarx"]}, index=["s0", "s1"]),
        ["g1", "g2"],
    )
    target = benchmark.Dataset(
        "CY15",
        pd.DataFrame([[1.0, 0.95], [1.0, 0.0]], index=["e1_0", "e2_0"], columns=["g1", "g2"]),
        pd.DataFrame(
            {
                "sample_id": ["e1", "e2"],
                "label": ["ABala", "ABara"],
                "label_kind": ["fine", "fine"],
                "s4_state": ["ABala", "ABara"],
            },
            index=["e1_0", "e2_0"],
        ),
        ["g1", "g2"],
    )
    monkeypatch.setattr(benchmark, "TRANSFER_METHODS", ("B0",))
    monkeypatch.setattr(benchmark, "select_hvg_genes", lambda *args, **kwargs: ["g1", "g2"])
    first = benchmark._transfer_direction(source, target)
    changed_target = benchmark.Dataset(target.name, target.expression.copy(), target.cells.copy(), target.m4_genes)
    changed_target.expression.loc["e2_0", :] = [0.0, 1.0]
    second = benchmark._transfer_direction(source, changed_target)
    first_e1 = first.loc[first["fold"].eq("e1"), "assigned_coarse"].reset_index(drop=True)
    second_e1 = second.loc[second["fold"].eq("e1"), "assigned_coarse"].reset_index(drop=True)
    pd.testing.assert_series_equal(first_e1, second_e1)

    reference = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=["A", "B"], columns=["g1", "g2"])
    current = pd.DataFrame([[1.0, 0.95]], index=["current"], columns=["g1", "g2"])
    other = pd.DataFrame([[1.0, 0.0]], index=["other"], columns=["g1", "g2"])
    alone = benchmark.attention(current, reference, "l1").L.idxmax(axis=1).iloc[0]
    mixed = benchmark.attention(pd.concat([current, other]), reference, "l1").L.loc["current"].idxmax()
    assert alone != mixed


def test_m4_reproduction_check_and_entry_gates(tmp_path):
    reference = pd.DataFrame({"fold": ["e1"], "cell_id": ["c1"], "stage1_label": ["A"]})
    prediction = reference.copy()
    benchmark.check_m4_reproduction(prediction, reference)
    with pytest.raises(ValueError, match="M4"):
        benchmark.check_m4_reproduction(prediction.assign(stage1_label=["B"]), reference)
    output = tmp_path / "stage1_benchmark"
    with pytest.raises(RuntimeError, match="missing or altered"):
        benchmark.check_entry_gates(tmp_path, output, reference, git_status="")
    extract = tmp_path / benchmark.SPECIFICATION_PATH
    extract.parent.mkdir()
    extract.write_bytes((Path(__file__).parents[1] / benchmark.SPECIFICATION_PATH).read_bytes())
    benchmark.check_entry_gates(tmp_path, output, reference, git_status="")
    with pytest.raises(RuntimeError, match="not clean"):
        benchmark.check_entry_gates(tmp_path, output, reference, git_status=" M code.py")
    output.mkdir()
    with pytest.raises(RuntimeError, match="already exists"):
        benchmark.check_entry_gates(tmp_path, output, reference, git_status="")


def test_error_paths_are_explicit():
    with pytest.raises(ValueError, match="no positive"):
        benchmark.marker_records(pd.DataFrame([[1.0], [1.0]], columns=["g"]), pd.Series(["A", "B"]), 1)
    with pytest.raises(ValueError, match="non-finite"):
        benchmark.Dataset(
            name="T16",
            expression=pd.DataFrame([[np.inf]], columns=["g"]),
            cells=pd.DataFrame({"sample_id": ["e1"], "label": ["MSa"]}),
            m4_genes=["g"],
        ).validate()
    with pytest.raises(ValueError, match="index"):
        benchmark.Dataset(
            name="T16",
            expression=pd.DataFrame([[1.0]], index=["a"], columns=["g"]),
            cells=pd.DataFrame({"sample_id": ["e1"], "label": ["MSa"]}, index=["b"]),
            m4_genes=["g"],
        ).validate()


def test_hvg_wrapper_is_single_implementation():
    diagnose_path = Path(__file__).parents[1] / "examples" / "c_elegans" / "diagnose_stage1.py"
    diagnose_spec = importlib.util.spec_from_file_location("diagnose_stage1", diagnose_path)
    diagnose_stage1 = importlib.util.module_from_spec(diagnose_spec)
    assert diagnose_spec.loader is not None
    diagnose_spec.loader.exec_module(diagnose_stage1)

    expression = pd.DataFrame([[0.0, 1.0], [2.0, 1.0]], index=["a", "b"], columns=["g1", "g2"])
    assert diagnose_stage1.select_hvg_genes(expression, ["a", "b"], 1) == benchmark.select_hvg_genes(expression, 1)


def test_synthetic_end_to_end_is_byte_stable_and_manifest_covers_outputs(tmp_path):
    datasets = [_small_dataset("T16"), _small_dataset("CY15"), _small_dataset("CY28"), _small_dataset("CY51")]
    first_dir = tmp_path / "run1"
    second_dir = tmp_path / "run2"
    extract = tmp_path / benchmark.SPECIFICATION_PATH
    extract.parent.mkdir()
    extract.write_bytes((Path(__file__).parents[1] / benchmark.SPECIFICATION_PATH).read_bytes())
    benchmark.run_analysis(datasets, first_dir, repo_root=tmp_path)
    benchmark.run_analysis(datasets, second_dir, repo_root=tmp_path)
    filenames = ["predictions.csv", "summary.csv", "per_embryo.csv", "markers.csv", "transfer.csv", "acceptance.json", "run_manifest.json"]
    for filename in filenames:
        assert (first_dir / filename).read_bytes() == (second_dir / filename).read_bytes()
    manifest = json.loads((first_dir / "run_manifest.json").read_text())
    assert {"commit", "dirty", "specification_extract", "input_sha256", "versions", "parameters", "output_sha256"} <= set(manifest)
    assert set(manifest["output_sha256"]) == set(filenames[:-1])
    for filename in filenames[:-1]:
        assert manifest["output_sha256"][filename] == hashlib.sha256((first_dir / filename).read_bytes()).hexdigest()
    assert list(pd.read_csv(first_dir / "transfer.csv").columns) == [
        "direction",
        "method",
        "fold",
        "cell_id",
        "true_coarse",
        "assigned_coarse",
        "correct",
        "n_target_zero_sigma",
    ]
