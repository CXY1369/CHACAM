"""Synthetic acceptance checks for the registered M16 benchmark."""

from collections import Counter
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
with pytest.MonkeyPatch.context() as setup:
    setup.syspath_prepend(str(ROOT / "examples/c_elegans"))
    import constraint_benchmark as m16
    from m16_score_io import InvalidOutput, read_keyed_csv, write_json, write_matrix


def dataset(name="CY15"):
    ids = [f"c{i}" for i in range(9)]
    labels = ["Ea", "ABalx", "ABalx"] * 3
    cells = pd.DataFrame({"sample_id": np.repeat(["e2", "e1", "e3"], 3), "label": labels}, index=ids)
    if name != "T16":
        cells["label_kind"] = ["fine", "equivalence", "equivalence"] * 3
        cells["s4_state"] = ["Ea", "a b", "a b"] * 3
    expression = pd.DataFrame(np.arange(36).reshape(9, 4), index=ids, columns=["01", "NA", "F19F10.1", "g4"])
    return m16.Dataset(name, expression, cells)


def test_decoders_with_ties_capacity_two_and_surplus_slots():
    scores = pd.DataFrame([[-1, -1, -6], [-3, -4, -9], [-7, -2, -8]], columns=list("ABC"))
    capacities = {"A": 2, "B": 1, "C": 1}
    assert m16.decode(scores, capacities, "argmax").tolist() == ["A", "A", "B"]
    assert m16.decode(scores, capacities, "greedy").tolist() == ["A", "A", "B"]
    assert m16.decode(scores, capacities, "optimal").tolist() == ["A", "A", "B"]


@pytest.mark.parametrize("decoder", ["greedy", "optimal"])
def test_deficit_and_row_offset(decoder):
    scores = pd.DataFrame([[8, 0, -5], [-5, 7, 0], [0, -5, 6], [2, 1, 0]], columns=list("ABC"))
    capacities = dict.fromkeys(scores, 1)
    assert m16.decode(scores, capacities, decoder).tolist() == ["A", "B", "C", "unassigned"]
    scores.iloc[3] += 10
    assert m16.decode(scores, capacities, decoder).tolist() == ["unassigned", "B", "C", "A"]


def test_move_drops_only_the_donor_column_from_constrained_input():
    scores = pd.DataFrame([[10, 2, 0], [4, -2, 0]], columns=list("ABC"))
    move = m16.Perturbation("CY15", "e1", "MOVE", 1, donor="A", recipient="B")
    original = {"A": 1, "B": 1, "C": 1}
    remaining, capacities = m16.perturb_inputs(scores, original, move)
    assert capacities == {"B": 2, "C": 1}
    assert m16.decode(remaining, original, "argmax").tolist() == ["A", "A"]
    for decoder in ("greedy", "optimal"):
        assert m16.decode(remaining[list(capacities)], capacities, decoder).tolist() == ["B", "C"]
    assert original["A"] == 1


def test_correlation_scorers_with_constant_and_one_cell_class():
    target = pd.DataFrame([[1, 0, -1], [0.1, 0.1, 0.1], [-1, 0, 1]])
    train = pd.DataFrame([[1, 0, -1], [-1, 0, 1], [-1, 0, 1]], index=["a", "b", "c"])
    labels = pd.Series(["first", "first", "only"], index=train.index)
    profiles = pd.DataFrame([[0, 0, 0], [-1, 0, 1]], index=["first", "only"])
    np.testing.assert_allclose(m16.pearson(target, profiles), [[0, -1], [0, 0], [0, 1]])
    np.testing.assert_allclose(m16.nearest_pearson(target, train, labels), [[1, -1], [0, 0], [1, 1]])


def test_capacities_exclude_heldout_labels_and_fields():
    data = dataset()
    fold = m16.make_folds(data)[0]
    data.cells.loc[fold.target, ["label", "label_kind", "s4_state"]] = ["new", "equivalence", "c d e f"]
    changed = m16.make_folds(data)[0]
    assert changed.capacities == fold.capacities == {"Ea": 1, "ABalx": 2}


@pytest.mark.parametrize("name", ("T16", "CY15"))
def test_permutation_moves_joint_annotations_within_each_embryo(name):
    data = dataset(name)
    columns = ["label"]
    if name != "T16":
        columns.extend(["label_kind", "s4_state"])
        # The two repeated labels per embryo carry distinct kinds and states.
        data.cells["label_kind"] = ["fine", "equivalence", "fine"] * 3
        data.cells["s4_state"] = ["Ea", "a b", "c"] * 3
    permuted = m16.permute_labels(data, np.random.default_rng(1))
    pd.testing.assert_frame_equal(permuted.expression, data.expression)
    assert permuted.cells["sample_id"].equals(data.cells["sample_id"])
    assert not permuted.cells.equals(data.cells)
    for embryo in data.cells["sample_id"].unique():
        mask = data.cells["sample_id"].eq(embryo)
        original = Counter(data.cells.loc[mask, columns].itertuples(index=False, name=None))
        shuffled = Counter(permuted.cells.loc[mask, columns].itertuples(index=False, name=None))
        assert shuffled == original


def test_r_inputs_use_safe_ids_order_and_remove_t16_excluded_gene(tmp_path):
    data = dataset("T16")
    fold = m16.make_folds(data)[0]
    mapping = m16.write_r_inputs(tmp_path, data, fold)
    assert mapping == {"Ea": "L001", "ABalx": "L002"}
    for filename, ids in (("query", fold.target), ("reference", fold.training)):
        received = read_keyed_csv(tmp_path / f"{filename}.csv")
        assert received.index.tolist() == ["01", "NA", "g4"]
        assert received.columns.tolist() == ids
    assert read_keyed_csv(tmp_path / "training_labels.csv", value_type=str)["label"].tolist() == [
        mapping[label] for label in fold.labels
    ]


def worker_files(work, fold, prefix="SR"):
    status = seurat_status(fold) if prefix == "SU" else {"status": "ok", "seconds": 1.0, "peak_bytes": 10}
    write_json(work / f"{prefix}_status.json", status)
    write_matrix(work / f"{prefix}_scores.csv", pd.DataFrame(
        [[9.0, 3.0], [8.0, 2.0], [7.0, 1.0]], index=fold.target[::-1], columns=["L002", "L001"],
    ), "cell_id")
    (work / f"{prefix}_native.csv").write_text(
        f"cell_id,label\n{fold.target[1]},L001\n{fold.target[2]},L002\n{fold.target[0]},L002\n"
    )


def test_r_score_and_native_reordering_use_independent_keys(tmp_path):
    fold = m16.make_folds(dataset())[0]
    worker_files(tmp_path, fold)
    result = m16.read_worker_output(tmp_path, "SR", fold, {"Ea": "L001", "ABalx": "L002"})
    assert result.code is None and result.seconds == 1
    assert result.scores.index.tolist() == fold.target
    assert result.scores.columns.tolist() == fold.identities
    assert result.scores.iloc[0].tolist() == [1.0, 7.0]
    assert result.native.tolist() == ["ABalx", "Ea", "ABalx"]


@pytest.mark.parametrize(("file", "content", "code"), [
    ("scores", "cell_id,L002,L002\nc0,9,3\nc1,8,2\nc2,7,1\n", "invalid_keys"),
    ("scores", "cell_id,L002,L001\nc0,9,3\nc0,8,2\nc2,7,1\n", "invalid_keys"),
    ("scores", "cell_id,L002,L001\nc0,9,3\nc1,8,2\n", "invalid_keys"),
    ("scores", "cell_id,L002,L001\nc0,9,3\nc1,8,2\nc2,7,1\nc3,6,0\n", "invalid_keys"),
    ("scores", "cell_id,L002,L003\nc0,9,3\nc1,8,2\nc2,7,1\n", "invalid_keys"),
    ("scores", "cell_id,L002,L001\nc0,inf,3\nc1,8,2\nc2,7,1\n", "nonfinite_scores"),
    ("scores", "cell_id,L002,L001\nc0,9,3\nc1,8,\nc2,7,1\n", "nonfinite_scores"),
    ("native", "cell_id,label\nc0,L002\nc1,L003\nc2,L001\n", "invalid_keys"),
    ("native", "cell_id,label\nc0,L002\nc0,L002\nc2,L001\n", "invalid_keys"),
    ("native", "cell_id,label\nc0,L002\nc1,L002\n", "invalid_keys"),
    ("native", "cell_id,label\nc0,L002\nc1,L002\nc2,L001\nc3,L001\n", "invalid_keys"),
    ("native", None, "missing_output"),
    ("scores", None, "missing_output"),
])
def test_invalid_outputs_fail_closed(tmp_path, file, content, code):
    fold = m16.make_folds(dataset())[0]
    worker_files(tmp_path, fold)
    path = tmp_path / f"SR_{file}.csv"
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    result = m16.read_worker_output(tmp_path, "SR", fold, {"Ea": "L001", "ABalx": "L002"})
    assert result.code == code and result.scores is None


def test_sr_failure_does_not_discard_seurat_result(tmp_path, monkeypatch):
    data = dataset()
    fold = m16.make_folds(data)[0]
    work = tmp_path / "r"

    def run(*args, **kwargs):
        write_json(work / "SR_status.json", {"status": "failed", "code": "scorer_error",
                                             "exception_class": "simpleError", "error": "hidden detail"})
        worker_files(work, fold, "SU")
        return m16.subprocess.CompletedProcess(args[0], 0)

    monkeypatch.setattr(m16.subprocess, "run", run)
    results = m16.run_r("unused", work, data, fold)
    assert results["SR"].code == "scorer_error"
    assert results["SR"].exception_class == "simpleError"
    assert results["SU"].code is None
    assert results["SU"].scores is not None


def test_missing_worker_output_preserves_cells_and_only_coverage_in_primary(tmp_path):
    data = dataset()
    frames = []
    truth = data.cells["label"]
    for i, fold in enumerate(m16.make_folds(data)[:2]):
        labels = truth.loc[fold.target]
        outputs = dict.fromkeys(m16.decoder_keys("SR"), labels) if i == 0 else None
        if outputs is None:
            result = m16.read_worker_output(tmp_path, "SR", fold)
            assert result.code == "missing_output"
        frames.append(m16.prediction_rows(fold, "SR", None, labels, labels.eq("Ea"), outputs))
    predictions = pd.concat(frames, ignore_index=True)
    failed = predictions.loc[predictions["status"].eq("failed")]
    assert failed["cell_id"].nunique() == 3
    assert failed["assigned"].isna().all() and not failed["correct"].any()
    summary, per_embryo = m16.summarize(predictions)
    primary = summary.loc[summary["scope"].eq("all_folds")]
    assert primary["coverage"].eq(0.5).all() and primary["accuracy"].isna().all()
    assert primary["fine_correct"].isna().all() and primary["group_correct"].isna().all()
    secondary = summary.loc[summary["scope"].eq("successful_folds")]
    assert secondary["accuracy"].eq(1).all() and secondary["successful_folds"].eq(1).all()
    assert per_embryo.loc[per_embryo["status"].eq("failed"), "fine_correct"].isna().all()


def reporting_fixture(changes=(2, -1, 0), group_delta=0, failed=None, omitted=None):
    frames = []
    for stage in m16.DATASET_ORDER:
        for tool in m16.R_TOOLS:
            for i, difference in enumerate(changes if (stage, tool) == ("CY15", "SR") else (1, 0, 0)):
                if omitted == (stage, tool, i):
                    continue
                target = [f"c{i}:{j}" for j in range(8)]
                fold = m16.Fold(stage, f"fold{i}", target, [], pd.Series(dtype=str), {})
                truth = pd.Series(["Ea"] * 6 + ["ABalx"] * 2, index=target)
                fine = truth.eq("Ea")
                before = pd.Series(["Ea"] * 3 + ["X"] * 3 + ["ABalx", "X"], index=target)
                after_fine = 3 + difference
                after_group = 1 + (group_delta if (stage, tool, i) == ("CY15", "SR", 0) else 0)
                after = pd.Series(
                    ["Ea"] * after_fine + ["unassigned"] * (6 - after_fine)
                    + ["ABalx"] * after_group + ["X"] * (2 - after_group), index=target,
                )
                outputs = {key: after if key[0] == "optimal" else before for key in m16.decoder_keys(tool)}
                frames.append(m16.prediction_rows(fold, tool, None, truth, fine,
                                                  None if failed == (stage, tool, i) else outputs))
    _, embryo = m16.summarize(pd.concat(frames, ignore_index=True))
    expected_folds = dict.fromkeys(m16.CY_STAGES, {"fold0", "fold1", "fold2"})
    return m16.reporting_rule(embryo, expected_folds)


@pytest.mark.parametrize(("delta", "group", "expected"), [
    ((2, -1, 0), 0, (True, True, True)),
    ((1, -1, 0), 0, (False, True, True)),
    ((3, -1, -1), 0, (True, False, True)),
    ((2, -1, 0), -1, (True, True, False)),
])
def test_reporting_rule_end_to_end(delta, group, expected):
    result = reporting_fixture(delta, group)
    stage = result["tools"]["SR"]["stages"]["CY15"]
    assert tuple(stage["conditions"].values()) == expected
    assert stage["fine_delta"] == sum(delta)
    assert stage["fine_optimal"] == 9 + sum(delta)
    assert stage["group_optimal"] == 3 + group
    assert result["outcome"] == ("both_pass" if all(expected) else "mixed")


def test_reporting_failure_scope_and_missing_tool():
    assert reporting_fixture(failed=("T16", "SU", 0))["outcome"] == "both_pass"
    result = reporting_fixture(failed=("CY28", "SU", 0))
    assert result["tools"]["SU"]["status"] == "not_evaluable"
    assert result["tools"]["SU"]["stages"]["CY28"]["failed_folds"] == ["fold0"]
    assert result["tools"]["SR"]["status"] == "pass"
    assert "SU was not evaluable" in result["wording"]


def test_f5_reporting_rejects_fold_missing_from_both_decoders():
    result = reporting_fixture(omitted=("CY28", "SU", 1))
    assert result["outcome"] == "mixed"
    assert result["tools"]["SU"]["stages"]["CY28"]["failed_folds"] == ["fold1"]


def test_ledger_is_reproducible_and_frozen_scores_are_sliced(monkeypatch):
    data = dataset()
    folds = {data.name: m16.make_folds(data)}
    ledger = m16.build_ledger([data], folds)
    fold = folds[data.name][0]
    first = [row for row in ledger if row.fold == fold.name]
    assert len(first) == 82
    assert all(len(row.deleted) == len(set(row.deleted)) == 2 for row in first if row.code == "DEL2")
    assert all(row.donor != row.recipient for row in first if row.code == "MOVE")
    scores = pd.DataFrame([[8., .1], [7., 6.], [5., 4.]], index=fold.target, columns=fold.identities)
    truth = data.cells.loc[fold.target, "label"]
    assignments = {(key, "native"): m16.decode(scores, fold.capacities, key) for key in ("argmax", "optimal")}
    deletion = next(row for row in first if row.code == "DEL1")
    frozen = scores.drop(index=list(deletion.deleted))
    real_decode = m16.decode

    def verify_scores(frame, capacities, decoder):
        pd.testing.assert_frame_equal(frame, frozen)
        assert decoder == "optimal"
        return real_decode(frame, capacities, decoder)

    monkeypatch.setattr(m16, "decode", verify_scores)
    success = m16.robustness_rows([(4, deletion)], fold, "SR", truth, truth.eq("Ea"), scores, assignments)
    failure = m16.robustness_rows([(4, deletion)], fold, "SU", truth, truth.eq("Ea"), None, None)
    assert [row["ledger_id"] for row in success] == [row["ledger_id"] for row in failure] == [4, 4]
    assert all(row["status"] == "failed" for row in failure)
    assert m16.build_ledger([data], folds) == ledger


def test_metrics_truth_labels_and_unassigned():
    rows = pd.DataFrame({
        "label": ["A", "A", "B", "C"], "assigned": ["A", "unassigned", "A", "C"],
        "correct": [True, False, False, True], "assigned_in_embryo": [True, False, False, True],
        "label_kind": ["fine", "fine", "fine", "group"], "status": ["ok"] * 4, "fold": ["a"] * 4,
    })
    metrics = m16.metrics(rows)
    assert metrics["fine_correct"] == 1 and metrics["group_correct"] == 1
    assert metrics["accuracy"] == 0.5 and metrics["coverage"] == 0.75
    assert metrics["assigned_in_embryo"] == pytest.approx(2 / 3)
    assert metrics["balanced_accuracy"] == 0.5 and metrics["macro_f1"] == 0.5


def test_all_switch_categories():
    before = pd.DataFrame({"assigned": ["A", "B", "A", "C", "B"], "correct": [True, False, True, False, False]})
    after = pd.DataFrame({"assigned": ["A", "A", "C", "C", "unassigned"], "correct": [True, True, False, False, False]})
    assert m16.switch_categories(before, after).tolist() == [
        "both_right", "corrected", "harmed", "both_wrong_same", "both_wrong_changed",
    ]


def test_bootstrap_counts_duplicated_embryos_with_their_cell_weights(monkeypatch):
    class FixedDraw:
        def integers(self, n, size):
            assert (n, size) == (3, (m16.BOOTSTRAP_RESAMPLES, 3))
            return np.tile([0, 0, 2], (size[0], 1))

    def fixed_seed(seed):
        assert seed == 20261219
        return FixedDraw()

    monkeypatch.setattr(m16.np.random, "default_rng", fixed_seed)
    assert m16.bootstrap_interval(np.array([3, -5, -1]), np.array([6, 9, 10])) == (5 / 22, 5 / 22)


def test_raw_counts_superset_drops_all_duplicate_genes(tmp_path):
    gz = tmp_path / "counts.tsv"
    gz.write_text("sample:\textra\tNA\t001\ng1\t8\t1\t2\ng2\t9\t2\t3\ng1\t7\t3\t4\n")
    kept, removed = m16.load_raw_counts(gz, ["001", "NA"])
    assert kept.index.tolist() == ["g2"] and kept.columns.tolist() == ["001", "NA"]
    assert kept.iloc[0].tolist() == [3, 2] and removed == 2
    gz.write_text("sample:\tNA\t001\ng1\t-1\t2\n")
    with pytest.raises(ValueError, match="non-negative integers"):
        m16.load_raw_counts(gz, ["001", "NA"])


def test_gate_refuses_dirty_tree_existing_output_and_changed_input(tmp_path, monkeypatch):
    doc = tmp_path / "spec.md"
    doc.write_text("frozen")
    inputs = tmp_path / "input.csv"
    inputs.write_text("input")
    monkeypatch.setattr(m16, "SPECIFICATION_EXTRACTS", {"spec.md": m16._sha256(doc)})
    monkeypatch.setattr(m16, "INPUT_SHA256", {"input.csv": m16._sha256(inputs)})
    dirty = False

    def git_command(command, **kwargs):
        return ("?? stray\n" if dirty else "") if "status" in command else "commit\n"

    monkeypatch.setattr(m16.subprocess, "check_output", git_command)
    output = tmp_path / "output"
    assert m16.check_entry(tmp_path, output)["commit"] == "commit"
    dirty = True
    with pytest.raises(RuntimeError, match="dirty"):
        m16.check_entry(tmp_path, output)
    dirty = False
    output.mkdir()
    with pytest.raises(RuntimeError, match="already exists"):
        m16.check_entry(tmp_path, output)
    output.rmdir()
    inputs.write_text("changed")
    with pytest.raises(RuntimeError, match="input.csv"):
        m16.check_entry(tmp_path, output)
    doc.write_text("changed")
    with pytest.raises(RuntimeError, match="spec.md"):
        m16.check_entry(tmp_path, output)


def test_python_scorers_fit_and_score_synthetic_fold():
    data = dataset()
    data.expression.loc[:] = [
        [9, 1, 2, 1], [1, 8, 1, 3], [2, 8, 1, 4],
        [9, 1, 2, 2], [1, 9, 1, 3], [2, 7, 1, 5],
        [8, 1, 2, 3], [1, 7, 1, 3], [0, 8, 1, 6],
    ]
    fold = m16.make_folds(data)[0]
    results = m16.python_scores(data, fold)
    for tool in m16.PYTHON_TOOLS:
        result = results[tool]
        assert result.code is None, (tool, result)
        assert result.scores.index.tolist() == fold.target
        assert result.scores.columns.tolist() == fold.identities
        assert m16.decode_result(result, fold, tool)["argmax", "native"].tolist() == ["Ea", "ABalx", "ABalx"]


def test_formal_output_contract_on_synthetic_inputs(tmp_path, monkeypatch):
    datasets = [dataset(name) for name in m16.DATASET_ORDER]
    monkeypatch.setattr(m16, "load_real_datasets", lambda root: datasets)
    monkeypatch.setattr(m16, "load_raw_counts",
                        lambda path, ids: (pd.DataFrame(1, index=["g0"], columns=list(dict.fromkeys(ids))), 2))

    def result(fold, *, native=False):
        columns = fold.identities
        scores = pd.DataFrame([[0.45, 0.55], [0.2, 0.8], [0.3, 0.7]], index=fold.target, columns=columns)
        return m16.Scored(scores=scores, native=scores.idxmax(axis=1) if native else None)

    monkeypatch.setattr(m16, "python_scores", lambda data, fold: {tool: result(fold) for tool in m16.PYTHON_TOOLS})
    monkeypatch.setattr(m16, "run_r", lambda image, work, data, fold: {
        tool: result(fold, native=True) for tool in m16.R_TOOLS if not (
            tool == "SR" and fold.dataset == "CY15" and fold.name == "e2"
        )
    })
    monkeypatch.setattr(m16, "run_scanvi_seed", lambda python, work, fold, seed: (
        m16.Scored(code="missing_output", exception_class="FileNotFoundError")
        if fold.dataset == "CY51" and seed == 3 and fold.name == "e1" else result(fold)
    ))

    imports = tmp_path / m16.IMPORT_DIR
    imports.mkdir(parents=True)
    counts, predictions = [], []
    for data in datasets:
        for method in (("M4", "B0", "M10") if data.name == "T16" else ("B0", "M10")):
            counts.append({"dataset": data.name, "method": method, "fine_correct": 3, "fine_total": 3,
                           "group_correct": 6, "group_total": 6})
            for cell, row in data.cells.iterrows():
                predictions.append({
                    "dataset": data.name, "method": method, "cell_id": cell, "fold": row["sample_id"],
                    "label": row["label"], "assigned": row["label"],
                    "label_kind": "fine" if row["label"] == "Ea" else "group",
                })
    pd.DataFrame(counts).to_csv(imports / "summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(imports / "predictions.csv", index=False)

    output = tmp_path / "new" / "outputs"
    m16.formal_run(tmp_path, output, {"commit": "synthetic"}, "test-image", tmp_path / "fake-python")
    assert not m16.incomplete_path(output).exists()
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["parameters"]["raw_counts_duplicate_gene_rows_removed"] == 2
    assert manifest["notes"]["successful_folds"] == "Macro metrics use the full-dataset truth-label set."
    actual = {path.relative_to(output).as_posix(): m16._sha256(path)
              for path in output.rglob("*") if path.is_file() and path.name != "run_manifest.json"}
    assert manifest["output_sha256"] == actual
    expected = 3 * (4 * sum(len(m16.decoder_keys(tool)) for tool in (*m16.PYTHON_TOOLS, *m16.R_TOOLS)) + 3 * 5 * 3)
    rows = pd.read_csv(output / "predictions.csv")
    assert len(rows) == expected * 3  # three synthetic embryos per dataset
    failures = pd.read_csv(output / "failures.csv")
    assert failures[["scorer", "dataset", "fold", "code"]].values.tolist() == [
        ["SR", "CY15", "e2", "missing_output"], ["SCANVI", "CY51", "e1", "missing_output"],
    ]
    assert not (output / "scores/CY15/SR/e2.csv").exists()
    assert (output / "scores/CY15/SU/e2.csv").is_file()
    assert (output / "scores/CY51/SCANVI/e1_seed2.csv").is_file()
    assert not (output / "scores/CY51/SCANVI/e1_seed3.csv").exists()
    rule = json.loads((output / "reporting_rule.json").read_text())
    assert rule["tools"]["SR"]["status"] == "not_evaluable"
    assert rule["tools"]["SU"]["status"] == "pass"
    summary = pd.read_csv(output / "summary.csv")
    lr_log = summary.loc[summary["scorer"].eq("LR") & summary["scale"].eq("log")]
    np.testing.assert_allclose(lr_log["accuracy_delta_vs_native_argmax"], 1 / 3)
    assert lr_log["fine_correct_delta_vs_native_argmax"].eq(3).all()
    assert lr_log["group_correct_delta_vs_native_argmax"].eq(0).all()
    assert lr_log["paired_cells"].eq(9).all()
    table = pd.read_csv(output / "r1_5_table.csv")
    assert not table["scorer"].eq("SCANVI").any() and not table["scale"].eq("log").any()
    assert table["source"].eq("imported").sum() == 9
    ranges = pd.read_csv(output / "scanvi_seed_ranges.csv")
    assert ranges.loc[ranges["dataset"].eq("CY51"), "successful_seeds"].eq(4).all()


def test_mocked_permuted_mode_cleans_up_and_reports_sanitized_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m16, "load_real_datasets", lambda root: [dataset()])
    work = None

    def run(datasets, scratch, root, image_id, python, *, output, progress):
        nonlocal work
        assert output is None
        work = scratch
        (work / "synthetic_score.csv").write_text("do not retain")
        raise RuntimeError("do not report details")

    monkeypatch.setattr(m16, "run_folds", run)
    assert m16.permuted_smoke(tmp_path, "test-image", tmp_path / "fake-python") == 1
    assert not work.exists()
    report = json.loads(capsys.readouterr().out)
    assert report["temporary_outputs_deleted"] and report["code"] == "smoke_error"
    assert not report["fold_status"]


def seurat_status(fold):
    n_ref, n_q = len(fold.training), len(fold.target)
    return {"status": "ok", "seconds": 1.0, "peak_bytes": 10, "params": {
        "d": min(30, n_ref - 1, n_q - 1), "a": min(5, n_q - 1), "s": min(30, n_q - 1),
        "U": n_q, "w": min(50, n_q), "run_pca_seed": 42,
    }}


@pytest.mark.parametrize("change", [
    {"seconds": None}, {"seconds": -0.1}, {"peak_bytes": 1.5}, {"peak_bytes": True},
    {"params": {}}, {"params": {"U": 1, "w": 1}}, {"params": {"U": 4, "w": 4}},
    {"params": {"a": 1}}, {"params": {"d": 1}}, {"params": {"s": 1}},
    {"params": {"w": 2}}, {"params": {"run_pca_seed": False}},
    {"params": {"extra": [float("inf")]}},
])
def test_f1_invalid_seurat_success_record(tmp_path, change):
    fold = m16.make_folds(dataset())[0]
    worker_files(tmp_path, fold, "SU")
    status = seurat_status(fold)
    if change.get("params"):
        status["params"].update(change["params"])
    else:
        status.update(change)
    (tmp_path / "SU_status.json").write_text(json.dumps(status))
    result = m16.read_worker_output(tmp_path, "SU", fold, {"Ea": "L001", "ABalx": "L002"})
    assert result.code == "invalid_status" and result.scores is None


@pytest.mark.parametrize("params", [
    {},
    {"scvi_epochs": 200, "scanvi_epochs": 100, "labelled_class_sizes": {"Ea": 2, "ABalx": 3}},
    {"scvi_epochs": 200, "scanvi_epochs": False, "labelled_class_sizes": {"Ea": 2, "ABalx": 4}},
])
def test_f1_scanvi_success_requires_epochs_and_class_counts(tmp_path, params):
    fold = m16.make_folds(dataset())[0]
    write_json(tmp_path / "seed0_status.json", {"status": "ok", "seconds": 1.0, "peak_bytes": 10, "params": params})
    scores = pd.DataFrame(0.5, index=fold.target, columns=fold.identities)
    write_matrix(tmp_path / "seed0_scores.csv", scores, "cell_id")
    result = m16.read_worker_output(tmp_path, "seed0", fold)
    assert result.code == "invalid_status" and result.scores is None


def test_f3_outer_docker_late_exit_invalidates_both_tools(tmp_path, monkeypatch):
    data = dataset()
    fold = m16.make_folds(data)[0]
    work = tmp_path / "r"

    def late_exit(command, **kwargs):
        for tool in m16.R_TOOLS:
            worker_files(work, fold, tool)
        write_json(work / "SU_status.json", seurat_status(fold))
        return m16.subprocess.CompletedProcess(command, 137)

    monkeypatch.setattr(m16.subprocess, "run", late_exit)
    results = m16.run_r("unused", work, data, fold)
    assert all(result.code == "worker_exit" and result.scores is None for result in results.values())


def test_f4_image_mismatch_rejected_before_docker(monkeypatch):
    commands = []

    def docker(command, **kwargs):
        commands.append(command)
        raise RuntimeError("unexpected Docker command")

    monkeypatch.setattr(m16.subprocess, "check_output", docker)
    with pytest.raises(RuntimeError, match="registered scoring image ID"):
        m16.docker_metadata(ROOT, "sha256:" + "0" * 64, hash_archive=False)
    assert not commands


def mock_image_metadata(monkeypatch, *, r_version="4.6.2", changed=None):
    image = getattr(m16, "R_SCORER_ID", "sha256:" + "1" * 64)
    script = ROOT / m16.R_DIR / "score_singler_seurat.R"
    versions = {"SingleR": "2.16.0", "Seurat": "5.6.0", "SeuratObject": "5.4.0", "scrapper": "1.8.0"}
    versions.update(changed or {})
    results = iter([
        f"{image} {m16.R_PLATFORM}",
        '["parent"]\n["parent", "scorer"]\n',
        f"{m16._sha256(script)} /opt/m16/score_singler_seurat.R",
        json.dumps({"r_version": r_version, "versions": versions, "sessionInfo": []}),
    ])
    monkeypatch.setattr(m16.subprocess, "check_output", lambda *args, **kwargs: next(results))
    return image


@pytest.mark.parametrize(("r_version", "changed"), [
    ("4.4.0", None), ("4.6.2", {"SingleR": "0"}), ("4.6.2", {"Seurat": "0"}),
    ("4.6.2", {"SeuratObject": "0"}), ("4.6.2", {"scrapper": "0"}),
])
def test_f4_image_versions_must_match_lock(monkeypatch, r_version, changed):
    image = mock_image_metadata(monkeypatch, r_version=r_version, changed=changed)
    with pytest.raises(RuntimeError, match="renv.lock"):
        m16.docker_metadata(ROOT, image, hash_archive=False)


@pytest.mark.parametrize("fault", ["missing_status", "duplicate_status", "missing_cell", "duplicate_cell", "missing_score", "extra_score"])
def test_f5_corrupted_artifacts_cannot_reach_summary(tmp_path, monkeypatch, fault):
    data = dataset("T16")
    monkeypatch.setattr(m16, "load_real_datasets", lambda root: [data])

    def corrupted_run(datasets, scratch, root, image, python, *, output, **kwargs):
        statuses, predictions = [], []
        for fold in m16.make_folds(data):
            truth = data.cells.loc[fold.target, "label"]
            for tool, seed in m16.roster("T16"):
                key = {"dataset": "T16", "fold": fold.name, "scorer": tool, "seed": seed}
                statuses.append({**key, "status": "ok", "code": None})
                assignments = dict.fromkeys(m16.decoder_keys(tool), truth)
                predictions.append(m16.prediction_rows(fold, tool, seed, truth, truth.eq("Ea"), assignments))
                score = output / "scores" / "T16" / tool / f"{fold.name}.csv"
                score.parent.mkdir(parents=True, exist_ok=True)
                score.touch()
        if fault == "missing_status":
            statuses.pop()
        elif fault == "duplicate_status":
            statuses.append(statuses[0])
        elif fault == "missing_cell":
            predictions[0] = predictions[0].iloc[1:]
        elif fault == "duplicate_cell":
            predictions.append(predictions[0].iloc[:1])
        elif fault == "missing_score":
            score.unlink()
        else:
            (score.parent / "extra.csv").touch()
        return {"statuses": statuses, "predictions": predictions, "log_failures": []}

    monkeypatch.setattr(m16, "run_folds", corrupted_run)

    def summarize_too_early(*args):
        pytest.fail("summary reached with unreconciled outputs")

    monkeypatch.setattr(m16, "summarize", summarize_too_early)
    output = tmp_path / "outputs"
    with pytest.raises(RuntimeError, match="reconciliation"):
        m16.formal_run(tmp_path, output, {}, "test-image", tmp_path / "fake-python")
    assert not output.exists() and not m16.incomplete_path(output).exists()


def test_f6_log_only_failure_keeps_native_scores_and_rows(tmp_path, monkeypatch):
    data = dataset("T16")
    monkeypatch.setattr(m16, "python_scores", lambda *args: {})

    def seurat(*args):
        fold = args[-1]
        scores = pd.DataFrame([[0.45, 0.55], [0.2, 0.8], [0.3, 0.7]], index=fold.target, columns=fold.identities)
        return {"SU": m16.Scored(scores=scores, native=scores.idxmax(axis=1),
                                 params={"dataset": "spoofed", "note": 7})}

    native_decode = m16.decode

    def fail_log(scores, capacities, decoder):
        if scores.lt(0).all().all():
            raise ValueError("synthetic log failure")
        return native_decode(scores, capacities, decoder)

    monkeypatch.setattr(m16, "run_r", seurat)
    monkeypatch.setattr(m16, "decode", fail_log)
    run = m16.run_folds([data], tmp_path, tmp_path, "test-image", tmp_path / "fake-python", output=tmp_path)
    rows = pd.concat(run["predictions"], ignore_index=True)
    seurat_rows = rows.loc[rows["scorer"].eq("SU")]
    assert seurat_rows.loc[seurat_rows["scale"].eq("native"), "status"].eq("ok").all()
    log = seurat_rows.loc[seurat_rows["scale"].eq("log")]
    assert log["status"].eq("failed").all() and log["assigned"].isna().all()
    assert all(row["code"] == "log_decoder_error" for row in run["log_failures"])
    assert len(run["log_failures"]) == 3
    assert len(list((tmp_path / "scores/T16/SU").glob("*.csv"))) == 3


def test_f7_smoke_preserves_completed_fold_diagnostics(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m16, "load_real_datasets", lambda root: [dataset("T16")])

    def python_scores(data, fold):
        if fold.name == "e1":
            raise RuntimeError("sensitive sentinel")
        scores = pd.DataFrame(0.5, index=fold.target, columns=fold.identities)
        return {"LR": m16.Scored(scores=scores, seconds=1)}

    monkeypatch.setattr(m16, "python_scores", python_scores)
    monkeypatch.setattr(m16, "run_r", lambda *args: {})
    assert m16.permuted_smoke(tmp_path, "test-image", tmp_path / "fake-python") == 1
    report = json.loads(capsys.readouterr().out)
    assert report["temporary_outputs_deleted"] and report["code"] == "smoke_error"
    assert len(report["fold_status"]) == len(report["runtimes"]) == 7
    assert {row["fold"] for row in report["fold_status"]} == {"e2"}
    assert report["runtimes"][0]["seconds"] == 1
    assert "sensitive sentinel" not in str(report)


def test_f8_dockerfile_uses_frozen_environment_digest():
    dockerfile = (ROOT / m16.R_DIR / "Dockerfile").read_text()
    parent = next(line.split()[1] for line in dockerfile.splitlines() if line.startswith("FROM "))
    assert parent == m16.R_ENV_ID or parent.endswith("@" + m16.R_ENV_ID)


def test_f9_entry_requires_frozen_pandas(tmp_path, monkeypatch):
    monkeypatch.setattr(m16, "SPECIFICATION_EXTRACTS", {})
    monkeypatch.setattr(m16, "INPUT_SHA256", {})
    monkeypatch.setattr(m16.subprocess, "check_output", lambda command, **kw: "" if "status" in command else "commit")
    monkeypatch.setattr(m16, "version", lambda name: {"scipy": "1.18.1", "pandas": "3.1.1"}[name])
    with pytest.raises(RuntimeError, match="pandas"):
        m16.check_entry(tmp_path, tmp_path / "output")


def test_f9_manifest_identifies_constant_base_digest(monkeypatch):
    image = mock_image_metadata(monkeypatch)
    result = m16.docker_metadata(ROOT, image, hash_archive=False)
    assert result["base_digest_source"] == "frozen_build_time_constant"


def test_f1_worker_params_are_nested_under_roster_keys(tmp_path, monkeypatch):
    data = dataset("T16")
    monkeypatch.setattr(m16, "python_scores", lambda *args: {})

    def run_r(*args):
        fold = args[-1]
        scores = pd.DataFrame(0.5, index=fold.target, columns=fold.identities)
        return {"SU": m16.Scored(scores=scores, native=scores.idxmax(axis=1),
                                 params={"dataset": "spoofed", "seed": 9, "U": 3})}

    monkeypatch.setattr(m16, "run_r", run_r)
    run = m16.run_folds([data], tmp_path, tmp_path, "test-image", tmp_path / "fake-python", output=tmp_path)
    record = run["params"][0]
    assert record == {"dataset": "T16", "scorer": "SU", "fold": "e2", "seed": None,
                      "params": {"dataset": "spoofed", "seed": 9, "U": 3}}


def test_f10_successful_smoke_prints_exact_sanitized_fields(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m16, "load_real_datasets", lambda root: [dataset()])
    key = {"dataset": "CY15", "scorer": "SU", "fold": "e2", "seed": None, "status": "ok"}
    status = {**key, "code": None}
    runtime = {**key, "seconds": 1.5}
    directories = []

    def run(datasets, scratch, root, image, python, *, output, progress=None):
        assert output is None
        directories.append(scratch)
        (scratch / "synthetic_score.csv").write_text("not retained")
        statuses = [{**status, "exception_class": None, "label": "synthetic private value"}]
        timing = [{**runtime, "peak_bytes": 10, "process": "R_worker", "scores": [0.5]}]
        if progress is not None:
            progress.statuses.extend(statuses)
            progress.timing.extend(timing)
        return {"statuses": statuses, "timing": timing}

    monkeypatch.setattr(m16, "run_folds", run)
    assert m16.permuted_smoke(tmp_path, "test-image", tmp_path / "fake-python") == 0
    assert len(directories) == 1 and not directories[0].exists()
    assert json.loads(capsys.readouterr().out) == {
        "exit_status": 0, "code": None, "fold_status": [status], "runtimes": [runtime],
        "temporary_outputs_deleted": True,
    }


@pytest.fixture
def synthetic_sensitivity_folds(monkeypatch):
    data = dataset("T16")
    scratch_dirs = set()

    def result(fold):
        scores = pd.DataFrame(
            [[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]], index=fold.target, columns=fold.identities,
        )
        if fold.name == "e2":
            scores.iloc[0] = [0.45, 0.55]  # Argmax misses one fine cell on the log-failed fold.
        return m16.Scored(scores=scores, native=scores.idxmax(axis=1), seconds=1)

    def run_r(image, work, data, fold):
        scratch_dirs.add(work.parent.parent)
        work.mkdir()
        (work / "synthetic_scores.csv").write_text("temporary")
        return {tool: result(fold) for tool in m16.R_TOOLS}

    monkeypatch.setattr(m16, "load_real_datasets", lambda root: [data])
    monkeypatch.setattr(m16, "python_scores", lambda data, fold: {tool: result(fold) for tool in m16.PYTHON_TOOLS})
    monkeypatch.setattr(m16, "run_r", run_r)
    return data, scratch_dirs


def test_g1_log_only_failure_fails_synthetic_smoke(synthetic_sensitivity_folds, tmp_path, monkeypatch, capsys):
    data, scratch_dirs = synthetic_sensitivity_folds
    decode_result = m16.decode_result
    succeeded = []
    failed = []

    def decode(result, fold, tool, *, scale="native"):
        if (fold.name, tool, scale) == ("e2", "SU", "log"):
            failed.append((tool, fold.name))
            raise ValueError("synthetic failure detail")
        decoded = decode_result(result, fold, tool, scale=scale)
        if scale == "native":
            succeeded.append((tool, fold.name))
        return decoded

    monkeypatch.setattr(m16, "decode_result", decode)
    exit_status = m16.permuted_smoke(tmp_path, "test-image", tmp_path / "fake-python")
    report = json.loads(capsys.readouterr().out)
    expected_keys = {(tool, fold) for tool, _ in m16.roster(data.name) for fold in data.cells["sample_id"]}
    assert set(succeeded) == expected_keys and len(succeeded) == len(expected_keys)
    assert failed == [("SU", "e2")]
    assert exit_status == report["exit_status"] == 1
    assert set(report) == {"exit_status", "code", "fold_status", "runtimes", "temporary_outputs_deleted"}
    assert report["code"] is None and report["temporary_outputs_deleted"]
    assert len(scratch_dirs) == 1 and all(not folder.exists() for folder in scratch_dirs)
    assert len(report["fold_status"]) == len(report["runtimes"]) == len(expected_keys)
    assert {(row["scorer"], row["fold"]) for row in report["fold_status"]} == expected_keys
    failed_statuses = [row for row in report["fold_status"] if row["status"] == "failed"]
    assert failed_statuses == [
        {"dataset": "T16", "scorer": "SU", "fold": "e2", "seed": None,
         "status": "failed", "code": "log_decoder_error"},
    ]
    assert all(set(row) == {*m16.ROSTER_KEYS, "status", "code"} for row in report["fold_status"])
    assert all(set(row) == {*m16.ROSTER_KEYS, "status", "seconds"} for row in report["runtimes"])


@pytest.mark.parametrize(
    ("native_failed_fold", "log_failed_folds", "paired_cells"),
    [
        (None, {"e2"}, 6),
        ("e1", {"e2"}, 3),
        ("e1", {"e2", "e3"}, 0),
    ],
    ids=["log-only", "different-folds", "no-pairs"],
)
def test_g2_log_deltas_pair_only_cells_with_both_results(
    synthetic_sensitivity_folds, tmp_path, monkeypatch, native_failed_fold, log_failed_folds, paired_cells,
):
    data, _ = synthetic_sensitivity_folds
    decode_result = m16.decode_result

    def decode(result, fold, tool, *, scale="native"):
        if tool == "SU" and (
            (scale == "native" and fold.name == native_failed_fold)
            or (scale == "log" and fold.name in log_failed_folds)
        ):
            raise ValueError("synthetic decoder failure")
        return decode_result(result, fold, tool, scale=scale)

    monkeypatch.setattr(m16, "decode_result", decode)
    monkeypatch.setattr(m16, "PERTURBATION_REPLICATES", 1)
    run = m16.run_folds([data], tmp_path, tmp_path, "test-image", tmp_path / "fake-python", output=tmp_path)
    predictions = pd.concat(run["predictions"], ignore_index=True)
    predictions["seed"] = predictions["seed"].astype("Int64")
    m16.reconcile_outputs([data], tmp_path, run["statuses"], predictions, run["log_failures"])
    summary, _ = m16.summarize(predictions)
    log = summary.loc[summary["scorer"].eq("SU") & summary["scale"].eq("log")]
    assert set(log["scope"]) == {"all_folds", "successful_folds"}
    deltas = ["accuracy_delta_vs_native_argmax", "fine_correct_delta_vs_native_argmax",
              "group_correct_delta_vs_native_argmax"]
    expected_delta = 0.0 if paired_cells else np.nan
    np.testing.assert_array_equal(log.loc[log["scope"].eq("successful_folds"), deltas],
                                  np.full((2, 3), expected_delta))
    np.testing.assert_array_equal(log[deltas], np.full((4, 3), expected_delta))
    assert log["paired_cells"].eq(paired_cells).all()
    overall = log.loc[log["scope"].eq("all_folds")]
    assert overall.loc[:, list(m16.AGREEMENT_FIELDS)].isna().all().all()
    np.testing.assert_allclose(overall["coverage"], paired_cells / len(data.cells))
