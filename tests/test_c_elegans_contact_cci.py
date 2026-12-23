from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


MODULE_PATH = Path(__file__).parents[1] / "examples" / "c_elegans" / "contact_cci.py"


@pytest.fixture(scope="module")
def contact_cci():
    spec = importlib.util.spec_from_file_location("contact_cci", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot load M11 implementation: {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _embryo(module, sample_id, contact_values, surface_a, surface_b, *, labels=(0, 1, 2)):
    surface = pd.DataFrame(
        {"A": np.asarray(surface_a, dtype=float), "B": np.asarray(surface_b, dtype=float)},
        index=pd.Index(labels),
    )
    return SimpleNamespace(
        sample_id=sample_id,
        surface=surface,
        contact_by_pair={("A", "B"): pd.Series(np.asarray(contact_values, dtype=float), index=range(1, len(contact_values) + 1))},
    )


def _decision(module, *, dataset="T16", sample_id="e1", x="Aa", y="Ap", refs=("r1", "r2", "r2b", "s1"), labels=None):
    labels = dict(labels or {"c1": x, "c2": y, "r1": "Ra", "r2": "Ra", "r2b": "Ra", "s1": "Sa"})
    return module.Decision(dataset, sample_id, f"{x}/{y}", x, y, "c1", "c2", tuple(refs), tuple(labels), labels)


def _expression(index=("c1", "c2", "r1", "r2", "r2b", "s1")):
    return pd.DataFrame(
        {
            "L1": [13, 3, 2, 2, 2, 1],
            "R1": [5, 1, 3, 3, 3, 2],
            "L2": [17, 4, 5, 5, 5, 3],
            "R2": [11, 2, 7, 7, 7, 4],
        },
        index=index,
    )


def _lr(module, *, genes=("L1", "R1", "L2", "R2")):
    return pd.DataFrame(
        {
            "source_row": [0, 1],
            "ligand": [genes[0], genes[2]],
            "receptor": [genes[1], genes[3]],
            "weight": [1.0, 1.0],
        }
    )


def _area_weights():
    return {
        ("Ra", "Aa"): 0.7,
        ("Ra", "Ap"): 0.2,
        ("Aa", "Ra"): 0.5,
        ("Ap", "Ra"): 0.25,
        ("Sa", "Aa"): 0.1,
        ("Sa", "Ap"): 0.3,
        ("Aa", "Sa"): 0.2,
        ("Ap", "Sa"): 0.4,
    }


def _contact_weights():
    return {
        tuple(sorted(pair)): value
        for pair, value in {
            ("Ra", "Aa"): 1.0,
            ("Ra", "Ap"): 0.0,
            ("Sa", "Aa"): 0.0,
            ("Sa", "Ap"): 1.0,
        }.items()
    }


def _small_scale_inputs(module):
    fine = {
        dataset: {"Aa", "Ap", "ABalppa", "ABalppp"}
        for dataset in module.DATASET_ORDER
    }
    cells = {}
    for dataset in module.DATASET_ORDER:
        cells[dataset] = pd.DataFrame(
            {
                "cell_id": [f"{dataset}_x", f"{dataset}_y", f"{dataset}_u", f"{dataset}_v", f"{dataset}_v2"],
                "sample_id": ["e1"] * 5,
                "label": ["Aa", "Ap", "ABalppa", "ABalppp", "ABalppp"],
            }
        )
    table = pd.DataFrame(
        {
            "source_row": [0, 1],
            "ligand": ["L", "S"],
            "receptor": ["R", "T"],
            "set": ["P", "Q"],
        }
    )
    lr_sets = {
        "table": table,
        "P": table.iloc[[0]],
        "Q": table.iloc[[1]],
        "kept": {
            dataset: {"P": table.iloc[[0]], "Q": table.iloc[[1]]}
            for dataset in module.DATASET_ORDER
        },
    }
    expression_columns = {dataset: ["L", "R", "S", "T"] for dataset in module.DATASET_ORDER}
    return cells, fine, lr_sets, expression_columns


def _patch_small_scale_expectations(module, monkeypatch):
    monkeypatch.setattr(module, "EXPECTED_FINE_COUNTS", {dataset: 4 for dataset in module.DATASET_ORDER})
    monkeypatch.setattr(module, "EXPECTED_DECISION_COUNTS", {dataset: 1 for dataset in module.DATASET_ORDER})
    monkeypatch.setattr(module, "EXPECTED_UNIT_COUNTS", [4])
    monkeypatch.setattr(
        module,
        "EXPECTED_EXCLUDED_DECISIONS",
        frozenset((dataset, "e1", "ABalppa/ABalppp") for dataset in module.DATASET_ORDER),
    )
    monkeypatch.setattr(module, "EXPECTED_SISTER_PAIR_COUNT", 2)
    monkeypatch.setattr(module, "EXPECTED_REFERENCE_COUNTS", {"ABalppa": 4, "ABalppp": 8})
    monkeypatch.setattr(module, "EXPECTED_LR_TABLE_COUNTS", {"table": 2, "P": 1, "Q": 1})
    monkeypatch.setattr(
        module,
        "EXPECTED_RETAINED_COUNTS",
        {dataset: {"P": 1, "Q": 1} for dataset in module.DATASET_ORDER},
    )


def _prepare_entry_gate_repo(module, root):
    for dataset, directory in module.DATASET_DIRECTORIES.items():
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        columns = ["cell_id", "sample_id", "label"]
        if dataset != "T16":
            columns.append("label_kind")
        pd.DataFrame([{column: "x" for column in columns}]).to_csv(path / "cells.csv", index=False)
    lr_path = root / "data/reference/derived/lr_pairs.csv"
    lr_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "ligand": ["L"],
            "receptor": ["R"],
            "pathway_name": ["contact"],
            "annotation": ["Cell-Cell Contact"],
        }
    ).to_csv(lr_path, index=False)
    specification = root / "specifications/contact_geometry_test.md"
    specification.parent.mkdir(parents=True, exist_ok=True)
    specification.write_text("synthetic specification\n", encoding="utf-8")


def _patch_entry_gate_dependencies(module, monkeypatch, events):
    def clean_run(command, *args, **kwargs):
        if "status" in command:
            return module.subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess call: {command}")

    monkeypatch.setattr(module.subprocess, "run", clean_run)
    monkeypatch.setattr(module.convert_cshaper_frames, "verify_sha256sums", lambda *args, **kwargs: {"ok": True})

    def fake_sha256(path):
        return module.EXPECTED_EXTRACT_SHA256 if path.name == "contact_geometry_test.md" else module.EXPECTED_PREDICTIONS_SHA256

    monkeypatch.setattr(module, "sha256", fake_sha256)

    def read_header(path):
        events.append(("header", str(path)))
        return ["L", "R"]

    def read_values(path):
        events.append(("values", str(path)))
        raise AssertionError("expression values were read before entry_gates returned")

    monkeypatch.setattr(module, "read_expression_header", read_header)
    monkeypatch.setattr(module, "read_expression_values", read_values)
    monkeypatch.setattr(module, "load_lr_sets", lambda table, columns: {"table": table, "P": table, "Q": table, "kept": {dataset: {"P": table, "Q": table} for dataset in module.DATASET_ORDER}})
    monkeypatch.setattr(module, "check_scale_counts", lambda *args, **kwargs: ([], [("synthetic", "e1", "Aa/Ap")], []))


def test_area_atlas_hand_computed(contact_cci):
    embryos = [
        _embryo(contact_cci, f"e{i}", [0.0, 2.0, 0.0], [1, 1, 1], [2, 4, 2])
        for i in range(9)
    ]
    embryos.append(_embryo(contact_cci, "one_frame", [1.0, 0.0, 0.0], [1, np.nan, np.nan], [2, np.nan, np.nan]))

    atlas = contact_cci.compute_area_atlas(["A", "B"], embryos)
    row = atlas.loc[(atlas["identity_i"] == "A") & (atlas["identity_j"] == "B")].iloc[0]
    assert row["m"] == 9
    assert row["a"] == pytest.approx(1 / 6)

    reverse = atlas.loc[(atlas["identity_i"] == "B") & (atlas["identity_j"] == "A")].iloc[0]
    assert reverse["m"] == 9
    assert reverse["a"] == pytest.approx(2 / 3)


def test_area_is_directed(contact_cci):
    embryos = [_embryo(contact_cci, f"e{i}", [1.0, 1.0], [2, 2], [4, 4], labels=(0, 1)) for i in range(9)]
    atlas = contact_cci.compute_area_atlas(["A", "B"], embryos)
    values = {(row.identity_i, row.identity_j): row.a for row in atlas.itertuples()}
    assert values["A", "B"] == pytest.approx(0.25)
    assert values["B", "A"] == pytest.approx(0.5)


def test_delta_hand_computed(contact_cci):
    decision = _decision(contact_cci)
    expression = _expression()
    score = contact_cci.score_decision(decision, expression, _lr(contact_cci), area_weights=_area_weights(), method="D3")
    assert score.delta == pytest.approx(36.15)
    assert score.margin == pytest.approx(77.35)
    assert score.call == 1


def test_tie_rules(contact_cci):
    decision = _decision(contact_cci, refs=("r1",), labels={"c1": "Aa", "c2": "Ap", "r1": "Ra"})
    expression = _expression(index=("c1", "c2", "r1", "r2", "r2b", "s1"))
    assert contact_cci.score_decision(decision, expression, _lr(contact_cci), area_weights={}).call == 0
    assert contact_cci.classify_delta(0.5e-12, 1.0) == 0
    assert contact_cci.classify_delta(2.0e-12, 1.0) == 1
    d3 = contact_cci.score_decision(decision, expression, _lr(contact_cci), area_weights=_area_weights(), method="D3")
    s2 = contact_cci.score_decision(decision, expression, _lr(contact_cci), secreted_weights={("Ra", "Aa"): 0.8, ("Ra", "Ap"): 0.2}, method="S2a")
    both = contact_cci.score_decision(decision, expression, _lr(contact_cci), area_weights=_area_weights(), secreted_weights={("Ra", "Aa"): 0.8, ("Ra", "Ap"): 0.2}, method="S2b")
    assert both.delta == pytest.approx(d3.delta + s2.delta)
    assert both.margin == pytest.approx(d3.margin + s2.margin)


def test_d0_calls_triangulate(contact_cci, monkeypatch):
    decision = _decision(contact_cci, refs=("r1", "s1"))
    expression = _expression()
    contacts = pd.DataFrame(
        {"identity_a": ["Ra", "Ra", "Sa", "Sa"], "identity_b": ["Aa", "Ap", "Aa", "Ap"], "contact": [1, 0, 0, 1]}
    )
    original = contact_cci.triangulate
    calls = []

    def spy(*args, **kwargs):
        calls.append(args[2])
        return original(*args, **kwargs)

    monkeypatch.setattr(contact_cci, "triangulate", spy)
    result, reason = contact_cci.d0_decision(decision, expression, contacts, _lr(contact_cci))
    assert result == 0 and reason == "unresolved_reference_conflict"
    assert calls[0].name == "Aa|Ap"
    assert calls[0].references == ("Ra", "Sa")

    no_exclusive = contacts.assign(contact=[1, 1, 1, 1])
    result, reason = contact_cci.d0_decision(decision, expression, no_exclusive, _lr(contact_cci))
    assert result == 0 and reason == "unresolved_no_reference"
    with pytest.raises(ValueError, match="must contact exactly one"):
        original(
            pd.Series({"c1": "Aa|Ap", "c2": "Aa|Ap", "r1": "Ra", "s1": "Sa"}),
            expression,
            contact_cci.AmbiguityGroup("Aa|Ap", ("Aa", "Ap"), ("Ra",)),
            no_exclusive,
            _lr(contact_cci),
            "none",
            "both",
            sample_id="e1",
        )


def test_reference_sets(contact_cci):
    decision = _decision(contact_cci, refs=("r1", "s1"))
    expression = _expression()
    rows = contact_cci._reference_rows(decision, "D3", None, [], predictions=None, fine_identities={"Aa", "Ap", "Ra", "Sa"})
    assert [cell for cell, _ in rows] == ["r1", "s1"]
    d1 = contact_cci.score_decision(decision, expression, _lr(contact_cci), method="D1", contact_weights={("Ra", "Aa"): 1, ("Ra", "Ap"): 1, ("Sa", "Aa"): 0, ("Sa", "Ap"): 1})
    d3 = contact_cci.score_decision(decision, expression, _lr(contact_cci), method="D3", area_weights=_area_weights())
    assert d1.delta != d3.delta
    assert d3.delta != 0
    missing = contact_cci.score_decision(decision, expression, _lr(contact_cci), method="D1", contact_weights={("Ra", "Aa"): 1, ("Sa", "Aa"): 0})
    assert missing.delta == 0
    with pytest.raises(ValueError, match="fine_identities"):
        contact_cci._reference_rows(decision, "S1", None, [], predictions={"r1": "Ra"}, fine_identities=None)


def test_decisions_and_units(contact_cci):
    fine = {dataset: {"Ea", "Ep", "ABalppa", "ABalppp", "D", "P4"} for dataset in contact_cci.DATASET_ORDER}
    cells = pd.DataFrame(
        {
            "cell_id": ["ea", "ep", "ua", "up1", "up2", "d", "p4"],
            "sample_id": ["e1"] * 7,
            "label": ["Ea", "Ep", "ABalppa", "ABalppp", "ABalppp", "D", "P4"],
        }
    )
    decisions, excluded = contact_cci.enumerate_decisions({dataset: cells for dataset in contact_cci.DATASET_ORDER}, fine)
    assert all(decision.unit == "Ea/Ep" for decision in decisions)
    assert len(decisions) == 4
    assert all(decision.unit != "D/P4" for decision in decisions)
    assert len(excluded) == 4
    assert {"up1", "up2"}.issubset(set(decisions[0].reference_cells))
    pairs = contact_cci.dataset_sister_pairs(fine)
    assert len(pairs) == 2 and ("ABalppa", "ABalppp") in pairs
    units = contact_cci.build_units(decisions, [("Ea", "Ep"), ("ABalppa", "ABalppp")])
    assert units.loc[units["unit"].eq("Ea/Ep"), "n_u"].iloc[0] == 4


def test_fast_flip_equals_naive(contact_cci):
    pairs = [("Aa", "Ap"), ("Ba", "Bp"), ("Ca", "Cp"), ("Ua", "Up")]
    decisions = [
        contact_cci.Decision("T16", "e1", "Aa/Ap", "Aa", "Ap", "c1", "c2", ("r1", "r2", "r3"), ("c1", "c2", "r1", "r2", "r3"), {"c1": "Aa", "c2": "Ap", "r1": "Ua", "r2": "Up", "r3": "Cp"}),
        contact_cci.Decision("T16", "e2", "Ba/Bp", "Ba", "Bp", "d1", "d2", ("q1", "q2"), ("d1", "d2", "q1", "q2"), {"d1": "Ba", "d2": "Bp", "q1": "Ca", "q2": "Cp"}),
        contact_cci.Decision("CY15", "e3", "Ca/Cp", "Ca", "Cp", "f1", "f2", ("z1",), ("f1", "f2", "z1"), {"f1": "Ca", "f2": "Cp", "z1": "Aa"}),
    ]
    large_pairs = pairs + [(f"A{i:02d}a", f"A{i:02d}p") for i in range(17)]
    expression_by_dataset = {
        "T16": pd.DataFrame({"L1": [1, 2, 3, 0, 5, 6, 7, 8, 9], "R1": [2, 1, 4, 0, 6, 5, 8, 7, 10]}, index=["c1", "c2", "r1", "r2", "r3", "d1", "d2", "q1", "q2"]),
        "CY15": pd.DataFrame({"L1": [1, 2, 3], "R1": [2, 1, 4]}, index=["f1", "f2", "z1"]),
    }
    lr_p = pd.DataFrame({"source_row": [0], "ligand": ["L1"], "receptor": ["R1"], "weight": [1.0]})
    lr_q = pd.DataFrame({"source_row": [0], "ligand": ["R1"], "receptor": ["L1"], "weight": [1.0]})
    lr_by_dataset = {"T16": lr_p, "CY15": lr_p}
    q_lr_by_dataset = {"T16": lr_q, "CY15": lr_q}
    area = {}
    contact = {}
    secreted = {}
    for pair in pairs:
        area[(pair[0], "Aa")] = 0.4
        area[(pair[1], "Aa")] = 0.1
        area[("Aa", pair[0])] = 0.3
        area[("Aa", pair[1])] = 0.2
        contact[tuple(sorted((pair[0], "Aa")))] = 1.0
        contact[tuple(sorted((pair[1], "Aa")))] = 0.0
        secreted[tuple(sorted((pair[0], "Aa")))] = 0.8
        secreted[tuple(sorted((pair[1], "Aa")))] = 0.2
    contact[tuple(sorted(("Ua", "Aa")))] = 1.0
    contact[tuple(sorted(("Ua", "Ap")))] = 0.0
    contact[tuple(sorted(("Up", "Aa")))] = 1.0
    contact[tuple(sorted(("Up", "Ap")))] = 1.0
    predictions = {"r1": "Ba", "r2": "Ba", "r3": "Bp", "q1": "Ca", "q2": "Cp", "z1": "Ba"}
    fine = {"T16": set(sum((list(pair) for pair in large_pairs), [])), "CY15": set(sum((list(pair) for pair in large_pairs), []))}
    labels0 = contact_cci._reference_rows(decisions[0], "D1", 0, pairs, predictions=predictions, fine_identities=fine["T16"])
    labels1 = contact_cci._reference_rows(decisions[0], "D1", 1 << 3, pairs, predictions=predictions, fine_identities=fine["T16"])
    eligible0 = {cell for cell, label in labels0 if contact_cci._exclusive(label, "Aa", "Ap", contact)}
    eligible1 = {cell for cell, label in labels1 if contact_cci._exclusive(label, "Aa", "Ap", contact)}
    assert "r1" in eligible0
    assert "r1" not in eligible1
    for method in ("D1", "D2", "D3", "S1", "S2a", "S2b", "S3"):
        kwargs = {"area_weights": area, "contact_weights": contact, "secreted_weights": secreted}
        method_lr = q_lr_by_dataset if method == "S2a" else lr_by_dataset
        s2a_lr = q_lr_by_dataset if method == "S2b" else None
        for current_pairs, masks in ((pairs, list(range(1 << len(pairs)))), (large_pairs, np.random.default_rng(20261103).integers(0, 1 << len(large_pairs), size=200).tolist())):
            terms = contact_cci.precompute_fast_terms(decisions, expression_by_dataset, method_lr, method=method, sister_pair_list=current_pairs, predictions=predictions, fine_identities=fine, s2a_lr_by_dataset=s2a_lr, **kwargs)
            for mask in masks:
                fast = [contact_cci.fast_score(term, mask) for term in terms]
                naive = contact_cci.naive_flip_scores(decisions, expression_by_dataset, method_lr, method=method, mask=mask, sister_pair_list=current_pairs, predictions=predictions, fine_identities=fine, s2a_lr_by_dataset=s2a_lr, **kwargs)
                for left, right in zip(fast, naive):
                    assert left.delta == pytest.approx(right.delta, rel=1e-12, abs=1e-15)
                    assert left.margin == pytest.approx(right.margin, rel=1e-12, abs=1e-15)
                    assert left.call == right.call
                assert contact_cci._unit_summary(decisions, fast)[2] == contact_cci._unit_summary(decisions, naive)[2]


def test_group_and_p(contact_cci):
    decision = _decision(contact_cci, refs=("r1",), labels={"c1": "Aa", "c2": "Ap", "r1": "Ra"})
    expression = pd.DataFrame({"L1": [10, 0, 1], "R1": [1, 1, 1]}, index=["c1", "c2", "r1"])
    lr = pd.DataFrame({"source_row": [0], "ligand": ["L1"], "receptor": ["R1"], "weight": [1.0]})
    result = contact_cci.enumerate_group([decision], {"T16": expression}, {"T16": lr}, method="D3", sister_pair_list=[("Aa", "Ap")], area_weights={("Ra", "Aa"): 1, ("Ra", "Ap"): 0, ("Aa", "Ra"): 1, ("Ap", "Ra"): 0})
    assert result["group_size"] == 2
    assert result["T_int"] == 2520
    assert result["count_ge"] == 1
    assert result["p"] == pytest.approx(0.5)
    twenty_one = [(f"A{i:02d}a", f"A{i:02d}p") for i in range(21)]
    assert contact_cci.group_size(twenty_one) == 2**21
    assert twenty_one == sorted(twenty_one)


def test_flip_synchronised(contact_cci):
    decision = _decision(contact_cci, refs=("r1", "r2", "r2b"))
    pairs = [("Ra", "Rp"), ("Aa", "Ap")]
    rows0 = contact_cci._reference_rows(decision, "D3", 0, pairs, predictions=None, fine_identities={"Aa", "Ap", "Ra", "Rp"})
    rows1 = contact_cci._reference_rows(decision, "D3", 1, pairs, predictions=None, fine_identities={"Aa", "Ap", "Ra", "Rp"})
    assert [cell for cell, _ in rows0] == [cell for cell, _ in rows1]
    assert {label for _, label in rows1} == {"Rp"}
    assert contact_cci.flip_label("Ra", pairs, 1) == "Rp"
    assert contact_cci.flip_label("Aa", pairs, 2) == "Ap"
    assert decision.c1 == "c1" and decision.c2 == "c2"
    assert len(decision.reference_cells) == len(rows0)


def test_lr_sets(contact_cci):
    table = pd.DataFrame(
        {
            "ligand": [" L ", "hsp-1", "mix", "ins", "L", "ok"],
            "receptor": ["R", "hsp-2", "R", "R", "R", "R"],
            "pathway_name": ["contact", "Stress response", "contact", "Insulin signaling", "other", "other"],
            "annotation": [" Cell-Cell Contact ", "Cell-Cell Contact", "Ligand", "Secreted Signaling", "Secreted Signaling", "Secreted Signaling"],
        }
    )
    result = contact_cci.load_lr_sets(table, {"T16": ["L", "R"], "CY15": ["R", "ok"]})
    assert len(result["P"]) == 1
    assert len(result["Q"]) == 1
    assert len(result["kept"]["T16"]["Q"]) == 0
    assert result["P"].iloc[0].source_row == 0
    decision = _decision(contact_cci, refs=("r1",), labels={"c1": "Aa", "c2": "Ap", "r1": "Ra"})
    with pytest.raises(KeyError):
        contact_cci.score_decision(decision, pd.DataFrame({"L": [1, 2, 3]}, index=["c1", "c2", "r1"]), pd.DataFrame({"source_row": [0], "ligand": ["missing"], "receptor": ["L"], "weight": [1.0]}), area_weights={})


def test_distance_and_diameter(contact_cci, tmp_path):
    coordinates = {}
    for index in range(9):
        coordinates[f"e{index}"] = pd.DataFrame({"Cell": ["A", "A", "B", "B"], "Time": [0, 1, 0, 1], "Z": [0.5, 0.5, 0.5, 0.5], "X": [0, 0, 10, 10], "Y": [0, 0, 0, 0]})
    distance = contact_cci.compute_distance_atlas(["A", "B"], coordinates)
    row = distance.loc[(distance["identity_i"] == "A") & (distance["identity_j"] == "B")].iloc[0]
    assert row["m"] == 9
    assert row["d_um"] == pytest.approx(0.9)
    cd_path = tmp_path / "CDSample99.txt"
    cd_path.write_bytes(b"Cell Time Z X Y\r\nA 0 0.5 0 0\r\nB 0 2.5 0 0\r\nA 1 0.5 0 0\r\nB 1 2.5 0 0\r\n")
    parsed = contact_cci.read_coordinates(cd_path)
    assert parsed.loc[0, "Z"] == pytest.approx(0.5)
    z_distance = contact_cci.compute_distance_atlas(["A", "B"], {"e0": parsed} | {f"e{i}": parsed for i in range(1, 8)})
    assert pd.isna(z_distance.loc[0, "d_um"])
    z_distance = contact_cci.compute_distance_atlas(["A", "B"], {f"e{i}": parsed for i in range(9)})
    assert z_distance.loc[0, "d_um"] == pytest.approx(2 * 0.42)
    volume = pd.DataFrame({"A": [1.0, np.nan], "B": [8.0, 8.0]})
    diameters = contact_cci.compute_stage_diameters({"S": ["A", "B"]}, {"S": {"e": volume}})
    expected = np.mean([0.25 * (6 / np.pi) ** (1 / 3), 0.25 * (48 / np.pi) ** (1 / 3)])
    assert diameters.loc[0, "n_combinations"] == 2
    assert diameters.loc[0, "D_s_um"] == pytest.approx(expected)
    assert contact_cci.secreted_weight(0.9, expected) == pytest.approx(2 ** (-0.9 / expected))


def test_s1_uses_predicted_references(contact_cci):
    decision = contact_cci.Decision("T16", "e1", "Aa/Ap", "Aa", "Ap", "c1", "c2", ("r1", "r2", "r3", "r4", "r5"), ("c1", "c2", "r1", "r2", "r3", "r4", "r5"), {"c1": "Aa", "c2": "Ap", "r1": "Ra", "r2": "Ra", "r3": "Ra", "r4": "Ra", "r5": "Ra"})
    predictions = pd.DataFrame({"dataset": ["T16"] * 5, "method": ["M10"] * 5, "fold": ["e1"] * 5, "cell_id": ["r1", "r2", "r3", "r4", "r5"], "label": ["keep"] * 5, "assigned": ["Ra", "ABgroup", "unassigned", "Aa", "Sa"], "assigned_in_embryo": [True, True, True, True, False]})
    pairs = [("Aa", "Ap"), ("Ra", "Rp"), ("Sa", "Sp")]
    rows = contact_cci._reference_rows(decision, "S1", 0, pairs, predictions=predictions, fine_identities={"Aa", "Ap", "Ra", "Rp", "Sa", "Sp"})
    assert [cell for cell, _ in rows] == ["r1", "r5"]
    assert rows[-1][1] == "Sa"
    flipped = contact_cci._reference_rows(decision, "S1", 2, pairs, predictions=predictions, fine_identities={"Aa", "Ap", "Ra", "Rp", "Sa", "Sp"})
    assert flipped[0][1] == "Rp"


def test_s3_centering(contact_cci):
    decision = _decision(contact_cci, refs=("r1", "r2", "s1"))
    expression = _expression()
    expression.loc[["r1", "r2", "s1"], "L1"] = [2, 4, 10]
    expression.loc[["r1", "r2", "s1"], "R1"] = 0
    center = contact_cci._centering_vector(expression, [("r1", "Ra"), ("r2", "Ra"), ("s1", "Sa")])
    assert center["L1"] == pytest.approx(6.5)
    swapped = contact_cci._centering_vector(expression, [("r1", "Sa"), ("r2", "Sa"), ("s1", "Ra")])
    assert swapped["L1"] == pytest.approx(center["L1"])
    d3 = contact_cci.score_decision(decision, expression, _lr(contact_cci), method="D3", area_weights=_area_weights())
    s3 = contact_cci.score_decision(decision, expression, _lr(contact_cci), method="S3", area_weights=_area_weights())
    assert s3.delta != d3.delta
    constant = expression.copy()
    constant.loc[:, "L1"] = 2
    constant.loc[:, "R1"] = 0
    constant.loc[:, "L2"] = 2
    constant.loc[:, "R2"] = 0
    assert contact_cci.score_decision(decision, constant, _lr(contact_cci), method="S3", area_weights=_area_weights()).delta == pytest.approx(0)


def test_scale_count_validation_branches(contact_cci, monkeypatch):
    cells, fine, lr_sets, expression_columns = _small_scale_inputs(contact_cci)
    _patch_small_scale_expectations(contact_cci, monkeypatch)
    decisions, excluded, pairs = contact_cci.check_scale_counts(cells, fine, lr_sets, expression_columns)
    assert len(decisions) == 4
    assert len(excluded) == 4
    assert pairs == [("ABalppa", "ABalppp"), ("Aa", "Ap")]

    bad_cases = [
        ("fine identity count", "EXPECTED_FINE_COUNTS", {dataset: 4 for dataset in contact_cci.DATASET_ORDER} | {"T16": 3}, "fine identity count"),
        ("decision count", "EXPECTED_DECISION_COUNTS", {dataset: 1 for dataset in contact_cci.DATASET_ORDER} | {"T16": 0}, "decision counts"),
        ("excluded records", "EXPECTED_EXCLUDED_DECISIONS", frozenset({("T16", "e1", "Aa/Ap")}), "excluded decision records"),
        ("unit n sequence", "EXPECTED_UNIT_COUNTS", [3], "unit counts"),
        ("sister bit count", "EXPECTED_SISTER_PAIR_COUNT", 3, "sister bit count"),
        ("reference counts", "EXPECTED_REFERENCE_COUNTS", {"ABalppa": 5, "ABalppp": 4}, "reference counts"),
        ("L-R table counts", "EXPECTED_LR_TABLE_COUNTS", {"table": 3, "P": 1, "Q": 1}, "L-R set counts"),
        (
            "header-retention counts",
            "EXPECTED_RETAINED_COUNTS",
            {dataset: {"P": 1, "Q": 1} for dataset in contact_cci.DATASET_ORDER} | {"T16": {"P": 2, "Q": 1}},
            "header-retention counts",
        ),
    ]
    for _, constant, value, message in bad_cases:
        with monkeypatch.context() as patch:
            patch.setattr(contact_cci, constant, value)
            with pytest.raises(ValueError, match=message):
                contact_cci.check_scale_counts(cells, fine, lr_sets, expression_columns)


def test_missing_specification_rejects_without_output(contact_cci, monkeypatch, tmp_path):
    def clean_run(command, *args, **kwargs):
        return contact_cci.subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(contact_cci.subprocess, "run", clean_run)
    with pytest.raises(FileNotFoundError, match="contact_geometry_test"):
        contact_cci.entry_gates(tmp_path)
    assert not (tmp_path / "runs").exists()


def test_no_expression_values_before_gates(contact_cci, monkeypatch, tmp_path):
    _prepare_entry_gate_repo(contact_cci, tmp_path)
    events = []
    _patch_entry_gate_dependencies(contact_cci, monkeypatch, events)
    result = contact_cci.entry_gates(tmp_path)
    assert result["decisions"] == []
    assert [kind for kind, _ in events] == ["header"] * 4
    assert not any(kind == "values" for kind, _ in events)

    def bad_header(path):
        events.append(("header", str(path)))
        contact_cci.read_expression_values(path)
        return ["L", "R"]

    monkeypatch.setattr(contact_cci, "read_expression_header", bad_header)
    with pytest.raises(AssertionError, match="expression values"):
        contact_cci.entry_gates(tmp_path)


def test_identity_fast_path_matches_score_decision(contact_cci):
    decision = _decision(contact_cci, refs=("r1",), labels={"c1": "Aa", "c2": "Ap", "r1": "Ra"})
    expression = pd.DataFrame({"L1": [10, 0, 1], "R1": [1, 1, 1]}, index=["c1", "c2", "r1"])
    lr = pd.DataFrame({"source_row": [0], "ligand": ["L1"], "receptor": ["R1"], "weight": [1.0]})
    pairs = [("Aa", "Ap")]
    terms = contact_cci.precompute_fast_terms(
        [decision],
        {"T16": expression},
        {"T16": lr},
        method="D3",
        sister_pair_list=pairs,
        area_weights={("Ra", "Aa"): 1, ("Ra", "Ap"): 0, ("Aa", "Ra"): 1, ("Ap", "Ra"): 0},
        fine_identities={"T16": {"Aa", "Ap", "Ra"}},
    )
    scores = [contact_cci.score_decision(decision, expression, lr, method="D3", area_weights={("Ra", "Aa"): 1, ("Ra", "Ap"): 0, ("Aa", "Ra"): 1, ("Ap", "Ra"): 0})]
    contact_cci._assert_identity_score_calls_match("D3", scores, terms)
    bad_terms = [replace(terms[0], base_delta=-10.0)]
    with pytest.raises(AssertionError, match="identity element"):
        contact_cci._assert_identity_score_calls_match("D3", scores, bad_terms)


def test_metadata_preserves_dirty_state(contact_cci, monkeypatch, tmp_path):
    def fake_run(command, *args, **kwargs):
        if "rev-parse" in command:
            return contact_cci.subprocess.CompletedProcess(command, 0, stdout="abc123\n", stderr="")
        return contact_cci.subprocess.CompletedProcess(command, 0, stdout=" M synthetic.py\n", stderr="")

    monkeypatch.setattr(contact_cci.subprocess, "run", fake_run)
    assert contact_cci._metadata(tmp_path) == ("abc123", True)


def test_secondary_output_contract(contact_cci):
    decision = _decision(contact_cci, refs=("r1",), labels={"c1": "Aa", "c2": "Ap", "r1": "Ra"})
    d0 = contact_cci._d0_summary([decision], [1])
    assert d0["T"] == pytest.approx(1.0)
    assert d0["T_int"] == 2520
    assert d0["C"] == 1 and d0["W"] == 0 and d0["ties"] == 0
    assert d0["description"] == "observed value only; no permutation p-value"
    for method in ("D1", "D2", "S1", "S2a", "S2b", "S3"):
        assert contact_cci._secondary_output(method, {"T": 0})["description"] == "descriptive only"


def test_entry_gates(contact_cci, monkeypatch, tmp_path):
    output = tmp_path / "runs" / "m11_contact_cci"
    incomplete = output.parent / ".m11_contact_cci-incomplete"
    valid = {"specification_hash": contact_cci.EXPECTED_EXTRACT_SHA256, "prediction_hash": contact_cci.EXPECTED_PREDICTIONS_SHA256}
    contact_cci.check_entry_gates(git_status="", output_dir=output, incomplete_dir=incomplete, **valid)
    for kwargs, message in [
        ({"git_status": " M file"}, "clean"),
        ({"specification_hash": "bad"}, "SHA-256"),
        ({"prediction_hash": "bad"}, "SHA-256"),
    ]:
        with pytest.raises((RuntimeError, ValueError), match=message):
            contact_cci.check_entry_gates(git_status=kwargs.get("git_status", ""), output_dir=output, incomplete_dir=incomplete, specification_hash=kwargs.get("specification_hash", valid["specification_hash"]), prediction_hash=kwargs.get("prediction_hash", valid["prediction_hash"]))
    output.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="already exists"):
        contact_cci.check_entry_gates(git_status="", output_dir=output, incomplete_dir=incomplete, **valid)
    sums = tmp_path / "SHA256SUMS"
    data = tmp_path / "data"
    data.write_text("x\n")
    sums.write_text("0" * 64 + "  data\n")
    with pytest.raises(ValueError, match="SHA-256"):
        contact_cci.convert_cshaper_frames.verify_sha256sums(tmp_path, sums)
    original_run = contact_cci.subprocess.run

    def dirty_run(command, *args, **kwargs):
        if "status" in command:
            return contact_cci.subprocess.CompletedProcess(command, 0, stdout=" M synthetic.py\n", stderr="")
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(contact_cci.subprocess, "run", dirty_run)
    with pytest.raises(RuntimeError, match="not clean"):
        contact_cci.entry_gates(tmp_path)


def test_atomic_output(contact_cci, monkeypatch, tmp_path):
    output = tmp_path / "runs" / "m11_contact_cci"
    gates = {
        "output_dir": output,
        "cells": {},
        "fine_identities": {dataset: set() for dataset in contact_cci.DATASET_ORDER},
        "decisions": [],
        "pairs": [],
        "lr_sets": {"kept": {dataset: {"P": pd.DataFrame(), "Q": pd.DataFrame()} for dataset in contact_cci.DATASET_ORDER}},
    }
    def fail_after_partial(*args, **kwargs):
        partial = output.parent / ".m11_contact_cci-incomplete" / "partial.txt"
        partial.write_text("partial\n")
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(contact_cci, "load_expression_matrices", fail_after_partial)
    monkeypatch.setattr(contact_cci.convert_cshaper_frames, "read_embryo", lambda sample_id, root: SimpleNamespace(sample_id=sample_id, volume=pd.DataFrame()))
    monkeypatch.setattr(contact_cci, "read_coordinates", lambda path: pd.DataFrame())
    monkeypatch.setattr(contact_cci, "compute_area_atlas", lambda identities, embryos: pd.DataFrame(columns=["identity_i", "identity_j", "m", "a"]))
    monkeypatch.setattr(contact_cci, "compute_distance_atlas", lambda identities, coordinates: pd.DataFrame(columns=["identity_i", "identity_j", "m", "d_um"]))
    monkeypatch.setattr(contact_cci, "compute_stage_diameters", lambda identities, volumes: pd.DataFrame(columns=["dataset", "D_s_um", "n_combinations"]))
    with pytest.raises(RuntimeError, match="synthetic failure"):
        contact_cci.run_analysis(tmp_path, gates)
    assert not output.exists()
    assert (output.parent / ".m11_contact_cci-incomplete").exists()
    assert (output.parent / ".m11_contact_cci-incomplete" / "partial.txt").exists()
