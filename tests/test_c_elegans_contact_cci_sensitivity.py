from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


MODULE_PATH = Path(__file__).parents[1] / "examples" / "c_elegans" / "contact_cci_sensitivity.py"


@pytest.fixture(scope="module")
def sensitivity():
    spec = importlib.util.spec_from_file_location("contact_cci_sensitivity", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot load sensitivity implementation: {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _decision(module, dataset, unit, x, y, c1, c2, reference, identity):
    return module.contact_cci.Decision(
        dataset,
        f"{dataset}-e1",
        unit,
        x,
        y,
        c1,
        c2,
        (reference,),
        (c1, c2, reference),
        {c1: x, c2: y, reference: identity},
    )


def _family_fixture(module):
    pairs = [("Aa", "Ap"), ("Ba", "Bp"), ("Ca", "Cp")]
    decisions = [
        _decision(module, "T16", "Aa/Ap", "Aa", "Ap", "a1", "a2", "ra", "Ba"),
        _decision(module, "T16", "Ba/Bp", "Ba", "Bp", "b1", "b2", "rb", "Ca"),
        _decision(module, "CY15", "Ca/Cp", "Ca", "Cp", "c1", "c2", "rc", "Rc"),
    ]
    expression = {
        "T16": pd.DataFrame(
            {"L": [4, 1, 2, 3, 8, 2], "R": [3, 1, 5, 2, 4, 1]},
            index=["a1", "a2", "ra", "b1", "b2", "rb"],
        ),
        "CY15": pd.DataFrame({"L": [5, 1, 2], "R": [2, 1, 6]}, index=["c1", "c2", "rc"]),
    }
    lr = pd.DataFrame({"source_row": [0], "ligand": ["L"], "receptor": ["R"], "weight": [1.0]})
    lr_by_dataset = {"T16": lr, "CY15": lr}
    weights_a = {
        "T16": {("Ba", "Aa"): 0.0, ("Ba", "Ap"): 1.0, ("Bp", "Aa"): 0.1, ("Bp", "Ap"): 0.05, ("Ca", "Ba"): 1.0, ("Ca", "Bp"): 0.0, ("Cp", "Ba"): 0.0, ("Cp", "Bp"): 1.0},
        "CY15": {("Rc", "Ca"): 0.9, ("Rc", "Cp"): 0.3},
    }
    weights_b = {
        "T16": {("Ba", "Aa"): 0.4, ("Ba", "Ap"): 0.1, ("Bp", "Aa"): 0.3, ("Bp", "Ap"): 0.2, ("Ca", "Ba"): 0.6, ("Ca", "Bp"): 0.2, ("Cp", "Ba"): 0.2, ("Cp", "Bp"): 0.1},
        "CY15": {("Rc", "Ca"): 0.5, ("Rc", "Cp"): 0.05},
    }
    fine = {"T16": {"Aa", "Ap", "Ba", "Bp", "Ca", "Cp", "Ra", "Rb"}, "CY15": {"Ca", "Cp", "Rc"}}
    return pairs, decisions, expression, lr_by_dataset, weights_a, weights_b, fine


def _gate_fixture(module, root, monkeypatch, events=None):
    events = [] if events is None else events
    output = root / "runs/m11_sensitivity"
    incomplete = root / "runs/.m11_sensitivity-incomplete"
    contact_path = root / "examples/c_elegans/contact_cci.py"
    specification_path = root / "specifications/contact_geometry_test.md"
    m11_manifest_path = root / "runs/m11_contact_cci/run_manifest.json"
    contact_path.parent.mkdir(parents=True, exist_ok=True)
    specification_path.parent.mkdir(parents=True, exist_ok=True)
    m11_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    contact_path.write_text("synthetic contact module\n", encoding="utf-8")
    specification_path.write_text("synthetic sensitivity specification\n", encoding="utf-8")
    output_hashes = {name: f"hash-{name}" for name in module.M11_OUTPUT_FILES}
    (m11_manifest_path.parent / "run_manifest.json").write_text(json.dumps({"output_sha256": output_hashes}), encoding="utf-8")
    for name in module.M11_OUTPUT_FILES:
        (m11_manifest_path.parent / name).write_text(f"synthetic-{name}\n", encoding="utf-8")
    for dataset, directory in module.DATASET_DIRECTORIES.items():
        data_directory = root / directory
        data_directory.mkdir(parents=True, exist_ok=True)
        columns = {"cell_id": ["cell"], "sample_id": ["e1"], "label": ["Aa"]}
        if dataset != "T16":
            columns["label_kind"] = ["fine"]
        pd.DataFrame(columns).to_csv(data_directory / "cells.csv", index=False)
    lr_path = root / "data/reference/derived/lr_pairs.csv"
    lr_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ligand": ["L"], "receptor": ["R"], "pathway_name": ["contact"], "annotation": ["Cell-Cell Contact"]}).to_csv(lr_path, index=False)

    def clean_run(command, *args, **kwargs):
        if "status" in command:
            return module.subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess call: {command}")

    monkeypatch.setattr(module.subprocess, "run", clean_run)

    def fake_sha256(path):
        path = Path(path)
        if path == contact_path:
            return module.EXPECTED_CONTACT_CCI_SHA256
        if path == specification_path:
            return module.EXPECTED_EXTRACT_SHA256
        if path == m11_manifest_path:
            return module.EXPECTED_M11_MANIFEST_SHA256
        if path.name in output_hashes:
            return output_hashes[path.name]
        return f"input-{path.name}"

    monkeypatch.setattr(module, "sha256", fake_sha256)
    monkeypatch.setattr(module, "read_expression_header", lambda path: events.append(("header", str(path))) or ["L", "R"])
    monkeypatch.setattr(module, "read_expression_values", lambda path: events.append(("values", str(path))) or pd.DataFrame())
    monkeypatch.setattr(module, "load_lr_sets", lambda table, columns: {"table": table, "P": table, "Q": table, "kept": {dataset: {"P": table, "Q": table} for dataset in module.DATASET_ORDER}})
    decision = _decision(module, "T16", "Aa/Ap", "Aa", "Ap", "c1", "c2", "r1", "Ra")
    monkeypatch.setattr(module, "check_scale_counts", lambda *args, **kwargs: ([decision], [], [("Aa", "Ap")]))
    monkeypatch.setattr(module, "read_geometry_inputs", lambda *args, **kwargs: {"distance": pd.DataFrame(), "diameters": pd.DataFrame(), "area": pd.DataFrame(), "primary": {}, "secondary": {}})
    monkeypatch.setattr(module, "build_kernel_tables", lambda *args, **kwargs: ({"E0.25": {}, "E0.5": {}, "E1": {}, "E2": {}, "E4": {}, "G200": {}, "G3600": {}}, {}))
    monkeypatch.setattr(module, "distance_coverage", lambda *args, **kwargs: {"reference_cells": 1, "reference_lookups": 1, "reference_missing": 0, "flipped_lookups": 1, "flipped_missing": 0})
    monkeypatch.setattr(module, "EXPECTED_DECISION_COUNT", 1)
    monkeypatch.setattr(module, "EXPECTED_BIT_COUNT", 1)
    monkeypatch.setattr(module, "EXPECTED_P_COUNT", 1)
    monkeypatch.setattr(module, "EXPECTED_Q_RETAINED", {dataset: 1 for dataset in module.DATASET_ORDER})
    monkeypatch.setattr(module, "EXPECTED_REFERENCE_CELLS", 1)
    monkeypatch.setattr(module, "EXPECTED_REFERENCE_LOOKUPS", 1)
    monkeypatch.setattr(module, "EXPECTED_FLIPPED_LOOKUPS", 1)
    return output, incomplete, contact_path, specification_path, m11_manifest_path, output_hashes


def test_kernels(sensitivity, tmp_path):
    distance_path = tmp_path / "geometry_distance.csv"
    diameter_path = tmp_path / "stage_diameter.csv"
    area_path = tmp_path / "geometry_area.csv"
    distance_before = pd.DataFrame(
        {
            "identity_i": ["A", "B", "A", "C"],
            "identity_j": ["B", "A", "C", "A"],
            "m": [9, 9, 9, 9],
            "d_um": [2.0, 2.0, 0.12345678901234567, 0.12345678901234567],
        }
    )
    diameter_before = pd.DataFrame({"dataset": ["T16"], "D_s_um": [4.0], "n_combinations": [1]})
    area_before = pd.DataFrame({"identity_i": ["A"], "identity_j": ["B"], "m": [9], "a": [0.2]})
    distance_before.to_csv(distance_path, index=False)
    diameter_before.to_csv(diameter_path, index=False)
    area_before.to_csv(area_path, index=False)
    weights_before, _ = sensitivity.build_kernel_tables(distance_before, diameter_before, identities=["A", "B", "C", "D"])
    geometry = sensitivity.read_geometry_inputs(distance_path, diameter_path, area_path)
    assert [None if pd.isna(value) else float(value).hex() for value in distance_before["d_um"]] == [None if pd.isna(value) else float(value).hex() for value in geometry["distance"]["d_um"]]
    assert [float(value).hex() for value in diameter_before["D_s_um"]] == [float(value).hex() for value in geometry["diameters"]["D_s_um"]]
    assert sensitivity.distance_kernel("E_h", 2.0, 4.0, h=1.0) == sensitivity.contact_cci.secreted_weight(2.0, 4.0)
    assert sensitivity.distance_kernel("G_200", 2.0) == math.exp(-4.0 / 200.0)
    assert sensitivity.distance_kernel("G_3600", 2.0) == math.exp(-4.0 / 3600.0)
    assert sensitivity.distance_kernel("E_h", None, 4.0, h=1.0) == 0.0
    assert sensitivity.distance_kernel("E_h", np.nan, 4.0, h=1.0) == 0.0
    weights, _ = sensitivity.build_kernel_tables(geometry["distance"], geometry["diameters"], identities=["A", "B", "C", "D"])
    expected = {
        "E0.25": 0.25,
        "E0.5": 0.5,
        "E1": 2.0 ** (-0.5),
        "E2": 2.0 ** (-0.25),
        "E4": 2.0 ** (-0.125),
        "G200": math.exp(-4.0 / 200.0),
        "G3600": math.exp(-4.0 / 3600.0),
    }
    for kernel, expected_value in expected.items():
        assert weights[kernel]["T16"][("A", "B")] == pytest.approx(expected_value, rel=0.0, abs=1e-15)
        assert weights[kernel]["T16"][("A", "B")] == weights[kernel]["T16"][("B", "A")]
    for kernel in expected:
        assert weights[kernel]["T16"][("A", "D")] == 0.0
    assert weights_before == sensitivity.build_kernel_tables(geometry["distance"], geometry["diameters"], identities=["A", "B", "C", "D"])[0]
    round_trip = sensitivity.read_geometry_inputs(distance_path, diameter_path, area_path)
    weights_round_trip, _ = sensitivity.build_kernel_tables(round_trip["distance"], round_trip["diameters"], identities=["A", "B", "C", "D"])
    assert weights_round_trip == weights_before


def test_family_matches_enumerate_group(sensitivity):
    pairs, decisions, expressions, lr_by_dataset, weights_a, weights_b, fine = _family_fixture(sensitivity)
    terms_by_row = {
        "row_a": sensitivity.precompute_fast_terms(decisions, expressions, lr_by_dataset, method="S2a", sister_pair_list=pairs, secreted_weights=weights_a, fine_identities=fine),
        "row_b": sensitivity.precompute_fast_terms(decisions, expressions, lr_by_dataset, method="S2a", sister_pair_list=pairs, secreted_weights=weights_b, fine_identities=fine),
    }
    family = sensitivity.enumerate_family(terms_by_row, decisions, pairs, chunk_size=2)
    masks = list(range(1 << len(pairs)))
    values = sensitivity.evaluate_family_masks(terms_by_row, decisions, pairs, masks)
    assert any(np.any(term.delta_by_bit != 0.0) for terms in terms_by_row.values() for term in terms)
    ordered_tints = {row_name: [] for row_name in terms_by_row}
    reversed_tints = {row_name: [] for row_name in terms_by_row}
    for mask in masks:
        for row_name, terms in terms_by_row.items():
            ordered_scores = [sensitivity.fast_score(term, mask) for term in terms]
            reversed_terms = [sensitivity.FastTerms(term.base_delta, term.delta_by_bit[::-1], term.base_margin, term.margin_by_bit, term.unit_bit) for term in terms]
            reversed_scores = [sensitivity.fast_score(term, mask) for term in reversed_terms]
            ordered_tints[row_name].append(sensitivity.unit_summary(decisions, ordered_scores)[2])
            reversed_tints[row_name].append(sensitivity.unit_summary(decisions, reversed_scores)[2])
    assert any(ordered_tints[row_name][index] != reversed_tints[row_name][index] for row_name in terms_by_row for index in range(len(masks)))
    for index, mask in enumerate(masks):
        independent = {}
        for row_name, terms in terms_by_row.items():
            scores = [sensitivity.fast_score(term, mask) for term in terms]
            _, _, tint = sensitivity.unit_summary(decisions, scores)
            independent[row_name] = tint
            assert values["tints"][row_name][index] == tint
            weights = weights_a if row_name == "row_a" else weights_b
            naive_scores = sensitivity.naive_flip_scores(decisions, expressions, lr_by_dataset, method="S2a", mask=mask, sister_pair_list=pairs, secreted_weights=weights, fine_identities=fine)
            for fast, naive in zip(scores, naive_scores):
                assert fast.delta == pytest.approx(naive.delta)
                assert fast.margin == pytest.approx(naive.margin)
                assert fast.call == naive.call
        assert values["tmax"][index] == max(independent.values())
    for row_name, weights in (("row_a", weights_a), ("row_b", weights_b)):
        row = next(item for item in family["rows"] if item["row"] == row_name)
        separate = sensitivity.contact_cci.enumerate_group(decisions, expressions, lr_by_dataset, method="S2a", sister_pair_list=pairs, secreted_weights=weights, fine_identities=fine, chunk_size=2)
        assert row["T_int"] == separate["T_int"]
        assert row["count_ge"] == separate["count_ge"]
        assert row["p"] == separate["p"]
        assert values["tints"][row_name][0] == row["T_int"]
        for mask in (1, 2, 5):
            naive = sensitivity.naive_flip_scores(decisions, expressions, lr_by_dataset, method="S2a", mask=mask, sister_pair_list=pairs, secreted_weights=weights, fine_identities=fine)
            _, _, naive_tint = sensitivity.unit_summary(decisions, naive)
            assert values["tints"][row_name][mask] == naive_tint


def test_max_t_adjustment(sensitivity):
    decisions = [
        _decision(sensitivity, "T16", "Aa/Ap", "Aa", "Ap", "a1", "a2", "ra", "Ra"),
        _decision(sensitivity, "T16", "Ba/Bp", "Ba", "Bp", "b1", "b2", "rb", "Rb"),
    ]
    pairs = [("Aa", "Ap"), ("Ba", "Bp")]
    zero = np.zeros(2)
    row_1 = [sensitivity.FastTerms(1.0, zero.copy(), 1.0, zero.copy(), 0), sensitivity.FastTerms(-1.0, zero.copy(), 1.0, zero.copy(), 1)]
    row_2 = [sensitivity.FastTerms(1.0, zero.copy(), 1.0, zero.copy(), 0), sensitivity.FastTerms(1.0, zero.copy(), 1.0, zero.copy(), 1)]
    family = sensitivity.enumerate_family({"r1": row_1, "r2": row_2, "r3": row_2}, decisions, pairs, chunk_size=1)
    rows = {row["row"]: row for row in family["rows"]}
    assert rows["r1"]["p"] == pytest.approx(0.75)
    assert rows["r1"]["p_adj"] == 1.0
    assert rows["r2"]["p"] == pytest.approx(0.25)
    assert rows["r2"]["p_adj"] == pytest.approx(0.5)
    assert rows["r1"]["p_adj"] >= rows["r1"]["p"]
    assert rows["r2"]["p_adj"] >= rows["r2"]["p"]
    assert family["best_rows"] == ["r2", "r3"]
    assert family["best_row"] == "r2"
    assert family["family_adjusted_p"] == pytest.approx(0.5)
    single = sensitivity.enumerate_family({"r1": row_1}, decisions, pairs, chunk_size=1)
    assert single["family_adjusted_p"] == single["rows"][0]["p"]


def test_xie_row_sum(sensitivity, monkeypatch):
    pairs, decisions, expressions, lr_by_dataset, weights_a, weights_b, fine = _family_fixture(sensitivity)
    p_lr = {dataset: table.copy() for dataset, table in lr_by_dataset.items()}
    q_lr = {dataset: table.assign(weight=table["weight"] * 2.0) for dataset, table in lr_by_dataset.items()}
    calls = []
    original = sensitivity.precompute_fast_terms

    def spy(*args, **kwargs):
        calls.append((kwargs["method"], args[2], kwargs["secreted_weights"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(sensitivity, "precompute_fast_terms", spy)
    with monkeypatch.context() as patch:
        patch.setattr(sensitivity, "GRID_ROWS", ({"row": "Q-E1", "lr_set": "Q", "kernel": "E1", "param": 1.0}, {"row": "Xie", "lr_set": "P+Q", "kernel": "G_200+G_3600", "param": None}))
        selected = sensitivity._grid_row_terms(decisions, expressions, {"P": p_lr, "Q": q_lr}, fine, pairs, {"E1": weights_b, "G200": weights_a, "G3600": weights_b})
        assert len(selected["Q-E1"]) == len(decisions)
        assert len(selected["Xie"]) == len(decisions)
    assert calls == [("S2a", q_lr, weights_b), ("S2a", p_lr, weights_a), ("S2a", q_lr, weights_b)]
    assert all(method != "S2b" for method, _, _ in calls)
    expected_p = original(decisions, expressions, p_lr, method="S2a", sister_pair_list=pairs, secreted_weights=weights_a, fine_identities=fine)
    expected_q = original(decisions, expressions, q_lr, method="S2a", sister_pair_list=pairs, secreted_weights=weights_b, fine_identities=fine)
    expected_xie = sensitivity.combine_fast_terms(expected_p, expected_q)
    for got, expected_term in zip(selected["Xie"], expected_xie):
        assert got.base_delta == expected_term.base_delta
        assert np.array_equal(got.delta_by_bit, expected_term.delta_by_bit)
        assert got.base_margin == expected_term.base_margin
        assert np.array_equal(got.margin_by_bit, expected_term.margin_by_bit)
        assert got.unit_bit == expected_term.unit_bit
    wrong_xie = sensitivity.combine_fast_terms(
        original(decisions, expressions, p_lr, method="S2a", sister_pair_list=pairs, secreted_weights=weights_b, fine_identities=fine),
        expected_q,
    )
    assert any(got.base_delta != wrong.base_delta or not np.array_equal(got.delta_by_bit, wrong.delta_by_bit) for got, wrong in zip(selected["Xie"], wrong_xie))
    for mask in (0, 1, 5):
        got = sensitivity.xie_naive_scores(decisions, expressions, p_lr, q_lr, weights_a, weights_b, mask=mask, sister_pair_list=pairs, fine_identities=fine)
        for score, term in zip(got, selected["Xie"]):
            fast = sensitivity.fast_score(term, mask)
            assert score.delta == pytest.approx(fast.delta)
            assert score.margin == pytest.approx(fast.margin)
            assert score.call == fast.call


def test_grid_rows(sensitivity):
    assert list(sensitivity.GRID_ROWS) == [
        {"row": "Q-E0.25", "lr_set": "Q", "kernel": "E0.25", "param": 0.25},
        {"row": "Q-E0.5", "lr_set": "Q", "kernel": "E0.5", "param": 0.5},
        {"row": "Q-E1", "lr_set": "Q", "kernel": "E1", "param": 1.0},
        {"row": "Q-E2", "lr_set": "Q", "kernel": "E2", "param": 2.0},
        {"row": "Q-E4", "lr_set": "Q", "kernel": "E4", "param": 4.0},
        {"row": "Q-G200", "lr_set": "Q", "kernel": "G200", "param": 200.0},
        {"row": "Q-G3600", "lr_set": "Q", "kernel": "G3600", "param": 3600.0},
        {"row": "P-E0.25", "lr_set": "P", "kernel": "E0.25", "param": 0.25},
        {"row": "P-E0.5", "lr_set": "P", "kernel": "E0.5", "param": 0.5},
        {"row": "P-E1", "lr_set": "P", "kernel": "E1", "param": 1.0},
        {"row": "P-E2", "lr_set": "P", "kernel": "E2", "param": 2.0},
        {"row": "P-E4", "lr_set": "P", "kernel": "E4", "param": 4.0},
        {"row": "P-G200", "lr_set": "P", "kernel": "G200", "param": 200.0},
        {"row": "P-G3600", "lr_set": "P", "kernel": "G3600", "param": 3600.0},
        {"row": "Xie", "lr_set": "P+Q", "kernel": "G_200+G_3600", "param": None},
    ]


def test_coverage_and_weight_summary(sensitivity, monkeypatch):
    decision = sensitivity.contact_cci.Decision(
        "T16",
        "T16-e1",
        "Aa/Ap",
        "Aa",
        "Ap",
        "c1",
        "c2",
        ("r1", "r2"),
        ("c1", "c2", "r1", "r2"),
        {"c1": "Aa", "c2": "Ap", "r1": "Ra", "r2": "Ba"},
    )
    pairs = [("Ba", "Bp")]
    distance_lookup = {
        sensitivity.pair_key("Ra", "Aa"): 1.0,
        sensitivity.pair_key("Ra", "Ap"): 2.0,
        sensitivity.pair_key("Ba", "Aa"): 3.0,
        sensitivity.pair_key("Bp", "Aa"): 4.0,
    }
    assert sensitivity.distance_coverage([decision], pairs, distance_lookup) == {
        "reference_cells": 2,
        "reference_lookups": 4,
        "reference_missing": 1,
        "flipped_lookups": 2,
        "flipped_missing": 1,
    }
    monkeypatch.setattr(sensitivity, "DATASET_ORDER", ("T16",))
    base = {sensitivity.pair_key("Ra", "Aa"): 0.8, sensitivity.pair_key("Ra", "Ap"): 0.2, sensitivity.pair_key("Ba", "Aa"): 0.4, sensitivity.pair_key("Ba", "Ap"): 0.1}
    weights = {kernel: {"T16": dict(base)} for kernel, _, _ in sensitivity.KERNEL_DEFINITIONS}
    summary = sensitivity._weight_summary([decision], weights)
    row = summary.loc[summary["kernel"].eq("E1")].iloc[0]
    assert row["n_reference"] == 2
    assert row["median_abs_diff"] == pytest.approx(0.45)
    assert row["q90_abs_diff"] == pytest.approx(0.57)
    assert row["max_abs_diff"] == pytest.approx(0.6)
    assert row["nonzero_fraction"] == pytest.approx(1.0)


def test_gates(sensitivity, monkeypatch, tmp_path):
    cases = []
    cases.append(("dirty", lambda patch, context: patch.setattr(sensitivity.subprocess, "run", lambda *args, **kwargs: sensitivity.subprocess.CompletedProcess(args[0], 0, stdout=" M dirty.py\n", stderr=""))))
    cases.append(("contact hash", lambda patch, context: patch.setattr(sensitivity, "sha256", lambda path: "bad" if Path(path).name == "contact_cci.py" else context["sha256"](path))))
    cases.append(("plan hash", lambda patch, context: patch.setattr(sensitivity, "sha256", lambda path: "bad" if Path(path).name == "contact_geometry_test.md" else context["sha256"](path))))
    cases.append(("M11 manifest hash", lambda patch, context: patch.setattr(sensitivity, "sha256", lambda path: "bad" if Path(path).name == "run_manifest.json" else context["sha256"](path))))
    cases.append(("M11 output hash", lambda patch, context: patch.setattr(sensitivity, "sha256", lambda path: "bad" if Path(path).name == "geometry_distance.csv" else context["sha256"](path))))
    cases.append(("output exists", lambda patch, context: context["output"].mkdir(parents=True)))
    cases.append(("reference distance missing", lambda patch, context: patch.setattr(sensitivity, "distance_coverage", lambda *args, **kwargs: {"reference_cells": 1, "reference_lookups": 1, "reference_missing": 1, "flipped_lookups": 1, "flipped_missing": 0})))
    cases.append(("flipped distance missing", lambda patch, context: patch.setattr(sensitivity, "distance_coverage", lambda *args, **kwargs: {"reference_cells": 1, "reference_lookups": 1, "reference_missing": 0, "flipped_lookups": 1, "flipped_missing": 1})))
    for name, mutate in cases:
        with monkeypatch.context() as patch:
            events = []
            case_root = tmp_path / name.replace(" ", "_")
            output, incomplete, _, _, _, _ = _gate_fixture(sensitivity, case_root, patch, events)
            context = {"output": output, "incomplete": incomplete, "sha256": sensitivity.sha256}
            mutate(patch, context)
            try:
                sensitivity.entry_gates(case_root)
            except (RuntimeError, ValueError, FileNotFoundError) as error:
                assert re.search("(?i)(dirty|contact|hash|exists|missing|distance|clean|m11|specification|output)", str(error))
            else:
                pytest.fail(f"gate case did not fail: {name}")
            assert output.exists() if name == "output exists" else not output.exists(), name
            assert not incomplete.exists(), name


def test_no_expression_before_gates(sensitivity, monkeypatch, tmp_path):
    events = []
    _gate_fixture(sensitivity, tmp_path, monkeypatch, events)
    sensitivity.entry_gates(tmp_path)
    assert [kind for kind, _ in events] == ["header"] * 4
    assert not any(kind == "values" for kind, _ in events)


def test_reproduction_check(sensitivity, monkeypatch, tmp_path):
    decision = _decision(sensitivity, "T16", "Aa/Ap", "Aa", "Ap", "c1", "c2", "r1", "Ra")
    term = sensitivity.FastTerms(1.0, np.zeros(0), 1.0, np.zeros(0), -1)
    empty_lr = pd.DataFrame(columns=["source_row", "ligand", "receptor", "weight"])
    area = pd.DataFrame({"identity_i": ["Aa"], "identity_j": ["Ap"], "a": [0.2]})
    expected_q = {"C": 1, "W": 0, "ties": 0, "T_int": 2520, "count_ge": 1}
    expected_d3 = {"C": 1, "W": 0, "ties": 0, "T_int": 2520, "count_ge": 1}

    def run_case(root, *, alter_q=False, alter_identity=False):
        gates = {
            "output_dir": root / "runs/m11_sensitivity",
            "incomplete_dir": root / "runs/.m11_sensitivity-incomplete",
            "decisions": [decision],
            "fine_identities": {dataset: {"Aa", "Ap", "Ra"} for dataset in sensitivity.DATASET_ORDER},
            "pairs": [],
            "lr_sets": {"kept": {dataset: {"P": empty_lr, "Q": empty_lr} for dataset in sensitivity.DATASET_ORDER}},
            "weights_by_kernel": {},
            "geometry": {"area": area},
            "m11_secondary": {"S2a": {**expected_q, "C": 0} if alter_q else expected_q},
            "m11_primary": expected_d3,
            "input_hashes": {},
            "specification_hash": "spec",
            "contact_cci_hash": "contact",
            "m11_manifest_hash": "m11",
        }
        with monkeypatch.context() as patch:
            patch.setattr(sensitivity, "_load_expression_matrices", lambda repo_root, gate_values: {"T16": pd.DataFrame()})
            patch.setattr(sensitivity, "_grid_row_terms", lambda *args, **kwargs: {"Q-E1": [term]})
            patch.setattr(
                sensitivity,
                "enumerate_family",
                lambda *args, **kwargs: {
                    "family_size": 1,
                    "group_size": 1,
                    "max_observed_T_int": 2520,
                    "best_rows": ["Q-E1"],
                    "best_row": "Q-E1",
                    "family_adjusted_p": 1.0,
                    "rows": [{"row": "Q-E1", **expected_q, "T": 1, "p": 1.0, "p_adj": 1.0, "in_family": True}],
                },
            )
            patch.setattr(
                sensitivity.contact_cci,
                "enumerate_group",
                lambda *args, **kwargs: {**expected_d3, "T": 1, "p": 1.0, "terms": [term]},
            )
            patch.setattr(
                sensitivity,
                "_row_scores",
                lambda *args, **kwargs: [sensitivity.contact_cci.Score(1.0, 1.0, -1 if alter_identity else 1)],
            )
            patch.setattr(sensitivity, "score_decision", lambda *args, **kwargs: sensitivity.contact_cci.Score(1.0, 1.0, 1))
            with pytest.raises(ValueError, match="reproduction|identity"):
                sensitivity.run_analysis(root, gates)
        assert not gates["output_dir"].exists()

    run_case(tmp_path / "q_mismatch", alter_q=True)
    run_case(tmp_path / "identity_mismatch", alter_identity=True)
