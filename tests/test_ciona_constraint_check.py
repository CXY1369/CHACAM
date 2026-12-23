"""Synthetic coverage of the frozen M17 metrics, reporting and run contract."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
with pytest.MonkeyPatch.context() as setup:
    setup.syspath_prepend(str(ROOT))
    from examples.ciona import constraint_check as m17

m16 = m17.m16


def synthetic_inputs(root):
    rng = np.random.default_rng(m17.ORDER_SEED)
    labels = np.concatenate([rng.permutation(m17.IDENTITIES) for _ in m17.FOLDS])
    cells = pd.DataFrame({
        "sample_id": np.repeat(m17.FOLDS, 8), "label": labels, "label_kind": "fine", "s4_state": labels,
    }, index=pd.Index(m17.CELL_IDS, name="cell_id"))
    reads = np.random.default_rng(17)
    rates = np.full((32, 240), 2.0)
    for row, label in enumerate(labels):
        start = m17.IDENTITIES.index(label) * 25
        rates[row, start:start + 25] += 15
    counts = pd.DataFrame(reads.poisson(rates), index=cells.index,
                          columns=pd.Index([f"gene-{i:03}" for i in range(240)], name="gene_id"))
    expression = np.log1p(counts.div(counts.sum(axis=1), axis="index") * 1e6)
    for platform in m17.DATASETS.values():
        path = root / m17.DERIVED / platform
        path.mkdir(parents=True)
        cells.assign(platform=platform).to_csv(path / "cells.csv")
        m16.write_matrix(path / "expression.csv", expression, "cell_id")
        m16.write_matrix(path / "counts.csv", counts.T, "gene_id")
    return m17.load_datasets(root)


def tie_rows(a, o, *, amin=None, amax=None, omin=None, omax=None, omit=()):
    minima_a = a if amin is None else amin
    maxima_a = a if amax is None else amax
    minima_o = o if omin is None else omin
    maxima_o = o if omax is None else omax
    return pd.DataFrame([
        {"fold": fold, "status": "ok", "registered_argmax": a[i], "registered_optimal": o[i],
         "argmax_min": minima_a[i], "argmax_max": maxima_a[i],
         "optimal_min": minima_o[i], "optimal_max": maxima_o[i]}
        for i, fold in enumerate(m17.FOLDS) if fold not in omit
    ])


def outcome(a, o, *, tool="SR", failures=None, **extrema):
    rows = tie_rows(a, o, **extrema)
    switches = pd.DataFrame({
        "corrected": [sum(max(0, after - before) for before, after in zip(a, o, strict=True))],
        "harmed": [sum(max(0, before - after) for before, after in zip(a, o, strict=True))],
    })
    return m17.tool_outcome(tool, rows, switches, failures or {})


@pytest.mark.parametrize(("a", "o", "extrema", "expected", "robust", "near"), [
    ([8, 8, 8, 7], [8, 8, 8, 6], {}, "worse", None, True),
    ([8] * 4, [8, 8, 8, 6], {}, "worse", None, False),
    ([8, 8, 8, 7], [8] * 4, {}, "consistent", True, True),
    ([8] * 4, [8] * 4, {}, "ceiling", True, False),
    ([8] * 4, [8] * 4, {"omin": [8, 8, 8, 6]}, "ceiling", False, False),
    ([2] * 4, [3] * 4, {}, "consistent", True, False),
    ([2] * 4, [3] * 4, {"omin": [2] * 4}, "consistent", False, False),
    ([2] * 4, [3] * 4, {"amax": [8] * 4}, "consistent", False, False),
    ([2] * 4, [6, 1, 1, 2], {}, "mixed", None, False),
    ([2] * 4, [2] * 4, {}, "no gain", True, False),
    ([2] * 4, [3, 1, 2, 2], {"omin": [2, 1, 2, 2]}, "no gain", False, False),
    ([2] * 4, [4, 1, 2, 2], {}, "consistent", True, False),
    ([2] * 4, [3] * 4, {"omit": ("E4",)}, "not evaluable", None, None),
])
def test_outcomes(a, o, extrema, expected, robust, near):
    result = outcome(a, o, **extrema)
    assert result["outcome"] == expected
    assert result["tie_robust"] is robust
    assert result["near_ceiling"] is near
    assert result["passes_worst_case"] is (robust if expected == "consistent" else None)
    if expected == "not evaluable":
        assert result["d_e"] == {"E1": 1, "E2": 1, "E3": 1, "E4": None}
        assert result["A"] is result["A_min"] is result["harmed"] is result["fraction"] is None
        assert result["sentence"] == "SingleR could not be evaluated: missing_output (E4)."
    else:
        assert result["corrected"] - result["harmed"] == sum(o) - sum(a)
        if near and expected == "worse":
            assert result["harmed"] == 1
            assert "in the registered order" in result["sentence"]


def test_v3_counterexample_text():
    direction = outcome([3] * 4, [6, 4, 4, 4], omin=[6, 2, 2, 3])
    assert list(direction["d_e_worst"].values()) == [3, -1, -1, 0]
    assert direction["sentence"].split(". ")[-1] == (
        "A conservative analysis of tied scores did not guarantee the embryo direction."
    )
    ceiling = outcome([8] * 4, [8] * 4, amin=[8] * 4, amax=[8] * 4, omin=[8, 8, 8, 6])
    assert ceiling["A_min"] == ceiling["A_max"] == 32 and ceiling["O_min"] == 30
    assert ceiling["sentence"].split(". ")[-1] == (
        "A conservative analysis of tied scores did not guarantee perfect agreement for optimal assignment."
    )
    print(direction["sentence"])
    print(ceiling["sentence"])


def test_ceiling_named_decoder():
    for a_min, o_min, name in ((7, 8, "argmax"), (8, 7, "optimal assignment"), (7, 7, "either decoder")):
        result = outcome([8] * 4, [8] * 4, amin=[8, 8, 8, a_min], omin=[8, 8, 8, o_min])
        assert result["sentence"].endswith(f"perfect agreement for {name}.")


def lead_cases(tool):
    return [
        outcome([2] * 4, [3] * 4, tool=tool, omit=("E4",), failures={"E4": "worker_exit"}),
        outcome([8, 8, 8, 7], [8, 8, 8, 6], tool=tool),
        outcome([8] * 4, [8] * 4, tool=tool),
        outcome([8] * 4, [8] * 4, tool=tool, amin=[7] * 4),
        outcome([2] * 4, [3] * 4, tool=tool),
        outcome([2] * 4, [3] * 4, tool=tool, omin=[2] * 4),
        outcome([2] * 4, [6, 1, 1, 2], tool=tool),
        outcome([2] * 4, [2] * 4, tool=tool),
        outcome([2] * 4, [2] * 4, tool=tool, amin=[0] * 4),
    ]


def test_every_lead_combination_and_rendered_text():
    # Rows are SR cases, columns are SU cases in lead_cases order.
    expected_lines = (
        "213333133", "111111111", "315555155",
        "315555155", "315545155", "315555155",
        "111111111", "315555155", "315555155",
    )
    for (i, sr), (j, su) in product(enumerate(lead_cases("SR")), enumerate(lead_cases("SU"))):
        expected = int(expected_lines[i][j])
        ch_l = lead_cases("CH_L")[i]
        rendered = m17.render_report({"SR": sr, "SU": su, "CH_L": ch_l})
        assert rendered["lead_line"] == expected, (i, j)
        text = rendered["rendered_text"]
        assert sr["sentence"] in text and su["sentence"] in text and ch_l["sentence"] in text
        assert text.index(ch_l["sentence"]) > max(text.index(sr["sentence"]), text.index(su["sentence"]))
        if expected == 3:
            ok, failed = (su, sr) if i == 0 else (sr, su)
            assert text.startswith(ok["sentence"]) and text.index(failed["sentence"]) > text.index(ok["sentence"])
        elif expected == 5:
            assert rendered["lead_text"] is None and text.startswith(sr["sentence"])
        else:
            assert text.startswith(m17.LEADS[expected])
        assert "attainable floor" in text and "embryo and batch are confounded" in text
        assert m17.render_report({"SR": sr, "SU": su, "CH_L": lead_cases("CH_L")[j]})["lead_line"] == expected


@pytest.mark.parametrize(("differences", "fraction", "floor"), [
    ([1, 1, 1, 1], 1 / 16, 1 / 16), ([1, 0, 0, 0], 8 / 16, 1 / 2),
    ([2, -1, 0, 0], 8 / 16, 1 / 4), ([0, 0, 0, 0], 1, 1),
])
def test_signflip(differences, fraction, floor):
    stats = m17.signflip(differences)
    assert stats["fraction"] == fraction and stats["floor"] == floor


def test_all_equal_ties_use_registered_order(tmp_path):
    dataset = synthetic_inputs(tmp_path)[0]
    rows, predictions = [], []
    for fold in m16.make_folds(dataset):
        scores = pd.DataFrame(0.5, index=fold.target, columns=fold.identities)
        truth = dataset.cells.loc[fold.target, "label"]
        assignments = m16.decode_result(m16.Scored(scores=scores), fold, "CH_L")
        diagnostic = m17.tie_diagnostics(scores, fold, truth, assignments)
        assert diagnostic["top2_tied_rows"] == 8 and diagnostic["n_cooptimal"] == 40320
        assert diagnostic["argmax_min"] == diagnostic["optimal_min"] == 0
        assert diagnostic["argmax_max"] == diagnostic["optimal_max"] == 8
        rows.append({"fold": fold.name, "status": "ok", **diagnostic})
        predictions.append(m16.prediction_rows(fold, "CH_L", None, truth, truth.notna(), assignments))
    assert [row["registered_optimal"] for row in rows] == [2, 2, 0, 2]
    assert [row["registered_argmax"] for row in rows] == [1, 1, 1, 1]
    switches, _ = m17.paired_tables(pd.concat(predictions, ignore_index=True))
    argmax = switches.loc[switches["baseline"].eq("argmax")]
    results = {tool: m17.tool_outcome(tool, pd.DataFrame(rows), argmax, {}) for tool in m17.TOOLS}
    assert results["SR"]["A"] == 4 and results["SR"]["O"] == 6
    assert results["SR"]["outcome"] == "consistent" and results["SR"]["passes_worst_case"] is False
    robust = {tool: outcome([2] * 4, [3] * 4, tool=tool) for tool in m17.TOOLS}
    for tool in ("SR", "SU"):
        assert m17.render_report({**robust, tool: results[tool]})["lead_line"] == 5
    assert m17.render_report(robust)["lead_line"] == 4
    print("All equal: A=4 O=6 per-fold O=(2, 2, 0, 2) co-optimal=40320 "
          "passes_worst_case=false lead_line=5 with a robust partner in either position")


def test_near_ties_and_cooptimal_without_row_ties(tmp_path):
    dataset = synthetic_inputs(tmp_path)[0]
    fold = m16.make_folds(dataset)[0]
    truth = dataset.cells.loc[fold.target, "label"]
    values = 1.0 + (np.arange(64) * 2e-15).reshape(8, 8)
    scores = pd.DataFrame(values, index=fold.target, columns=fold.identities)
    assert all(len(set(row)) == 8 for row in values)
    ans = m16.decode_result(m16.Scored(scores=scores), fold, "CH_L")
    diagnostic = m17.tie_diagnostics(scores, fold, truth, ans)
    assert diagnostic["top2_tied_rows"] == 8 and diagnostic["n_cooptimal"] == 40320

    values = np.full((8, 8), -100.0)
    np.fill_diagonal(values, 3.0)
    values[:2, :2] = [3, 2]
    scores.iloc[:, :] = values
    ans = m16.decode_result(m16.Scored(scores=scores), fold, "CH_L")
    diagnostic = m17.tie_diagnostics(scores, fold, truth, ans)
    assert diagnostic["top2_tied_rows"] == 0 and diagnostic["n_cooptimal"] == 2


def test_two_platform_ledger_and_move(tmp_path):
    folds = {data.name: m16.make_folds(data) for data in synthetic_inputs(tmp_path)}
    ledger = m17.build_ledger(folds)
    assert len(ledger) == 800
    for name, fold_id in product(m17.DATASETS, m17.FOLDS):
        fold = next(x for x in folds[name] if x.name == fold_id)
        entries = [p for p in ledger if (p.dataset, p.fold) == (name, fold_id)]
        assert Counter(p.code for p in entries) == {"DEL1": 8, "DEL2": 28, "MOVE": 56, "PLUS": 8}
        assert [p.deleted[0] for p in entries if p.code == "DEL1"] == fold.target
        scores = pd.DataFrame(0.5, index=fold.target, columns=fold.identities)
        perturbation = next(p for p in entries if p.code == "MOVE")
        remaining, changed = m16.perturb_inputs(scores, fold.capacities, perturbation)
        assert remaining.equals(scores) and perturbation.donor not in changed
        assert changed[perturbation.recipient] == 2 and len(fold.capacities) == 8
        assert perturbation.donor not in m16.decode(remaining.loc[:, list(changed)], changed, "optimal").values


def synthetic_scores(dataset, fold, *_):
    truth = dataset.cells.loc[fold.target, "label"]
    scores = pd.DataFrame(0.25, index=fold.target, columns=fold.identities)
    for cell, label in truth.items():
        scores.loc[cell, label] = 0.9
    results = {key: m16.Scored(scores=scores.copy(), native=truth, seconds=0.01) for key in m17.roster(dataset.name)}
    if dataset.name == "CI16H" and fold.name == "E2":
        results["SR", None] = m16.Scored(code="worker_exit")
    if dataset.name == "CI16H" and fold.name == "E3":
        result = results["SU", None]
        result.scores.iloc[0, (fold.identities.index(truth.iloc[0]) + 1) % 8] = -0.1
    return results


def test_synthetic_formal_tables_and_failure_placeholders(tmp_path, monkeypatch):
    datasets = synthetic_inputs(tmp_path)
    assert all(np.isfinite(d.expression.to_numpy()).all() for d in datasets)
    calls = []
    def scored(dataset, fold, *args):
        calls.append((dataset.name, fold.name))
        return synthetic_scores(dataset, fold, *args)
    monkeypatch.setattr(m17, "score_fold", scored)
    output = tmp_path / "formal-output"
    m17.formal_run(tmp_path, output, {}, "synthetic-image", Path("synthetic-python"))
    assert calls == list(product(m17.DATASETS, m17.FOLDS))
    expected = {
        "predictions": 2688, "timing": 96, "perturbation_ledger": 800, "robustness": 9600,
        "signflip": 48, "ties": 96, "ciona_table": 84, "confusion": 5376,
    }
    tables = {name: pd.read_csv(output / f"{name}.csv") for name in expected}
    assert {name: len(rows) for name, rows in tables.items()} == expected
    assert not m16.incomplete_path(output).exists()
    assert not (output / "crosswalk.csv").exists()
    failures = pd.read_csv(output / "failures.csv")
    assert list(failures[["scorer", "fold", "scale", "code"]].itertuples(index=False, name=None)) == [
        ("SR", "E2", "native", "worker_exit"), ("SU", "E3", "log", "log_decoder_error"),
    ]
    su = tables["ciona_table"].query("dataset == 'CI16H' and scorer == 'SU' and decoder == 'optimal'")
    assert su.loc[su["scale"].eq("native"), "correct"].item() == 32
    assert su.loc[su["scale"].eq("log"), "correct"].isna().all()
    assert su.loc[su["scale"].eq("log"), "coverage"].item() == 0.75
    sf = tables["signflip"].query("dataset == 'CI16H' and scorer == 'SR'")
    assert sf[["d_E2", "sum", "n_plus", "n_minus", "fraction", "floor"]].isna().all().all()
    assert sf[["d_E1", "d_E3", "d_E4"]].eq(0).all().all()
    confusions = tables["confusion"].query("dataset == 'CI16H' and scorer == 'SU' and decoder == 'optimal'")
    assert confusions.loc[confusions["scale"].eq("native"), "count"].sum() == 32
    assert confusions.loc[confusions["scale"].eq("log"), "count"].isna().all()
    assert confusions.groupby("scale")["sister_pair"].sum().eq(8).all()
    placeholders = tables["robustness"].query("dataset == 'CI16H' and scorer == 'SR' and fold == 'E2'")
    assert len(placeholders) == 200 and placeholders["status"].eq("failed").all()
    assert placeholders["fine_correct"].isna().all()
    ranges = pd.read_csv(output / "scanvi_seed_ranges.csv")
    assert ranges.query("metric == 'group_correct'")[["min", "max"]].isna().all().all()
    report = json.loads((output / "reporting_rule.json").read_text())
    assert report["lead_line"] == 3 and report["per_tool"]["SR"]["failed_folds"] == {"E2": "worker_exit"}
    assert report["per_tool"]["SR"]["O"] is None
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["parameters"]["order_seed"] == 20261220
    assert all(m17._sha256(output / name) == digest for name, digest in manifest["output_sha256"].items())


def test_all_failed_run_keeps_metric_columns(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path)
    def failed(dataset, fold, *_):
        return {}
    monkeypatch.setattr(m17, "score_fold", failed)
    output = tmp_path / "failed-formal-output"
    m17.formal_run(tmp_path, output, {}, "synthetic-image", Path("synthetic-python"))
    rows = pd.read_csv(output / "robustness.csv")
    assert len(rows) == 9600 and rows["status"].eq("failed").all()
    assert list(rows.columns) == list(m17.ROBUSTNESS_FIELDS)
    assert rows[["fine_correct", "corrected", "harmed"]].isna().all().all()
    reporting = json.loads((output / "reporting_rule.json").read_text())
    assert reporting["lead_line"] == 2


def test_formal_run_drops_outputs_if_inputs_change(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path)
    source = tmp_path / m17.DERIVED / "hiseq" / "expression.csv"
    expected = str(source.relative_to(tmp_path))
    manifest = {"input_sha256": {expected: m17._sha256(source)}}
    def mutate(*args, **kwargs):
        source.write_text("changed synthetic file")
    monkeypatch.setattr(m17, "run_folds", mutate)
    output = tmp_path / "formal-output"
    with pytest.raises(m17.Stop, match="input_hash_mismatch"):
        m17.formal_run(tmp_path, output, manifest, "synthetic-image", Path("synthetic-python"))
    assert not output.exists() and not m16.incomplete_path(output).exists()


def test_reused_python_scorers_on_synthetic_ciona_fold(tmp_path):
    data = synthetic_inputs(tmp_path)[0]
    fold = m16.make_folds(data)[0]
    assert list(fold.capacities.values()) == [1] * 8
    for result in m16.python_scores(data, fold).values():
        assert result.code is None
        assert result.scores.index.tolist() == fold.target
        assert result.scores.columns.tolist() == fold.identities


def test_permuted_smoke_uses_same_permutation_and_discards_outputs(tmp_path, monkeypatch):
    originals = synthetic_inputs(tmp_path)
    seen = {}
    def scored(dataset, fold, *args):
        seen[dataset.name] = dataset.cells.copy()
        assert (dataset.cells["label"] == dataset.cells["s4_state"]).all()
        return synthetic_scores(dataset, fold, *args)

    monkeypatch.setattr(m17, "score_fold", scored)
    out = m17.permuted_smoke(tmp_path, "synthetic-image", Path("synthetic-python"))
    pd.testing.assert_frame_equal(
        seen["CI16H"].drop(columns="platform"), seen["CI16M"].drop(columns="platform"),
    )
    assert not seen["CI16H"]["label"].equals(originals[0].cells["label"])
    assert out["temporary_outputs_deleted"] and out["exit_status"] == 1
    assert len(out["fold_status"]) == len(out["runtimes"]) == 96
    assert {row["code"] for row in out["fold_status"]} == {None, "worker_exit", "log_decoder_error"}
    assert set(out["fold_status"][0]) == {*m16.ROSTER_KEYS, "status", "code"}
    assert set(out["runtimes"][0]) == {*m16.ROSTER_KEYS, "status", "seconds"}
    assert "params" not in json.dumps(out)


def test_entry_stops_before_data_and_protects_dangling_paths(tmp_path, monkeypatch):
    spec = tmp_path / m17.SPEC
    spec.parent.mkdir(parents=True)
    spec.write_text("synthetic frozen spec")
    monkeypatch.setattr(m17, "SPEC_SHA256", m17._sha256(spec))
    registered = dict(m17.INPUT_SHA256)
    assert registered.keys() == m17.REQUIRED_INPUTS
    monkeypatch.setattr(m17, "INPUT_SHA256", {})
    output = tmp_path / m17.OUTPUT
    output.parent.mkdir()
    def git(args, **kwargs):
        return "synthetic-commit" if args[3] == "rev-parse" else ""
    monkeypatch.setattr(m17.subprocess, "check_output", git)
    for path in (output, m16.incomplete_path(output)):
        path.symlink_to(tmp_path / "missing")
        with pytest.raises(m17.Stop, match="output_exists"):
            m17.check_entry(tmp_path, output)
        path.unlink()
    with pytest.raises(m17.Stop, match="intake_allowlist_pending"):
        m17.check_entry(tmp_path, output)
    spec.write_text("different synthetic spec")
    with pytest.raises(m17.Stop, match="specification_hash_mismatch"):
        m17.check_entry(tmp_path, output)
    spec.unlink()
    with pytest.raises(m17.Stop, match="specification_hash_mismatch"):
        m17.check_entry(tmp_path, output)
    spec.write_text("synthetic frozen spec")
    monkeypatch.setattr(m17, "INPUT_SHA256", registered)
    with pytest.raises(m17.Stop, match="input_hash_mismatch"):
        m17.check_entry(tmp_path, output)


def test_cli_suppresses_unvalidated_stdout_stderr_and_exceptions(monkeypatch, capfd):
    import os
    import warnings

    def error(*_):
        print("sensitive-data")
        os.write(2, b"sensitive-native-stderr")
        warnings.warn("sensitive-warning", stacklevel=1)
        raise RuntimeError("sensitive-exception")

    monkeypatch.setattr(m17, "check_entry", error)
    assert m17.main(["--permuted-smoke"]) == 1
    captured = capfd.readouterr()
    assert json.loads(captured.out) == {"exit_status": 1, "code": "entry_error"}
    assert captured.err == ""
    assert m17.main(["--sensitive-arg"]) == 1
    captured = capfd.readouterr()
    assert json.loads(captured.out) == {"exit_status": 1, "code": "invalid_arguments"}
    assert captured.err == ""


def test_m17_synthetic_r_workers(tmp_path):
    data = synthetic_inputs(tmp_path)[0]
    fold = m16.make_folds(data)[0]
    metadata = m16.docker_metadata(ROOT, m16.R_SCORER_ID, hash_archive=False)
    assert metadata["image_id"] == m16.R_SCORER_ID and metadata["platform"] == "linux/arm64"
    with TemporaryDirectory(prefix="m17-synthetic-r-", dir=Path("/tmp").resolve()) as folder:
        work = Path(folder) / "r"
        results = m16.run_r(m16.R_SCORER_ID, work, data, fold)
        for tool, result in results.items():
            assert result.code is None, (tool, result.code)
            assert result.scores.shape == (8, 8)
            assert result.native.index.tolist() == fold.target
        su = results["SU"].params
        assert (su["d"], su["a"], su["s"], su["w"]) == (7, 5, 7, min(50, su["U"]))
        print(f"R pinned image={metadata['image_id']} platform={metadata['platform']} "
              f"n_ref=24 n_query=8 SR=ok SU=ok d={su['d']} k.anchor={su['a']} "
              f"k.score={su['s']} U={su['U']} k.weight={su['w']}")
        safe_ids = m16.write_r_inputs(work, data, fold)
        subprocess.run(m16.docker_run(
            m16.R_SCORER_ID, "Rscript", "-e",
            'source("/opt/m16/score_singler_seurat.R"); '
            'FindTransferAnchors <- function(...) { '
            'a <- Seurat::FindTransferAnchors(...); '
            'a@anchors <- a@anchors[a@anchors[,"cell2"] == a@anchors[1,"cell2"],,drop=FALSE]; a }; '
            'run_tool("/work", "SR"); run_tool("/work", "SU")',
            work=work,
        ), check=True, capture_output=True)
        sr = m16.read_worker_output(work, "SR", fold, safe_ids)
        su = m16.read_worker_output(work, "SU", fold, safe_ids)
        assert sr.code is None and sr.scores.shape == (8, 8)
        assert su.code == "insufficient_anchors" and su.params["U"] == 1 and su.scores is None
        print("R synthetic injected U=1: SR=ok SU=failed code=insufficient_anchors")


def test_m17_synthetic_scanvi_worker(tmp_path):
    data = synthetic_inputs(tmp_path)[0]
    fold = m16.make_folds(data)[0]
    raw = m17.load_raw_counts(tmp_path, data)
    python = ROOT / ".venv-scvi/bin/python"
    m16.scvi_metadata(python, ROOT / m16.SCVI_REQUIREMENTS)
    m16.write_scanvi_inputs(tmp_path, raw, fold)
    result = m16.run_scanvi_seed(python, tmp_path, fold, 0)
    assert result.code is None and result.scores.shape == (8, 8), result.code
    assert result.scores.index.tolist() == fold.target and result.scores.columns.tolist() == fold.identities
    assert list(result.params["labelled_class_sizes"].values()) == [3] * 8
    assert result.params["scvi_epochs"] == 200 and result.params["scanvi_epochs"] == 100
    print("scANVI synthetic cells=32 training=24 target=8 class_sizes=3×8 seed=0 epochs=(200,100) status=ok")
