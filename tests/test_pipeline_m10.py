"""Synthetic-only tests for the training-marker pipeline path and its gates."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

import chacam.pipeline as pipeline_module
from chacam.assignment import AssignmentResult, capacities, greedy_assign, optimal_assign
from chacam.attention import attention
from chacam.pipeline import fit_fold, run
from chacam.preprocess import _marker_scores, fit_standardizer, select_markers
from chacam.reference import training_mean
from chacam.schema import Inputs, load_config, load_inputs


ROOT = Path(__file__).parents[1]


def _make_fixture(seed: int = 0, samples: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = ["I5", "T2", "T1", "I3", "I0", "I4", "I1", "I2", "Cx", "Cx"]
    genes = [f"g{i}" for i in range(24)]
    centers = {label: rng.gamma(1.0, 1.0, len(genes)) * 0.3 for label in ["I0", "I1", "I2", "I3", "I4", "I5", "T", "Cx", "Rare"]}
    for center in centers.values():
        indices = rng.choice(len(genes), 4, replace=False)
        center[indices] += 0.5 * rng.uniform(1, 3, len(indices))
    expression_rows: list[np.ndarray] = []
    metadata: list[tuple[str, str, str, str, str]] = []
    cell_number = 0
    for sample in range(samples):
        labels = list(base) + (["Rare"] if sample == 0 else [])
        if sample == 1:
            labels = labels[::-1]
        twin: np.ndarray | None = None
        for label in labels:
            center_label = "T" if label in {"T1", "T2"} else label
            if label in {"T1", "T2"}:
                if twin is None:
                    twin = np.clip(centers[center_label] + rng.normal(0, 2.0, len(genes)), 0, None)
                values = twin.copy()
            else:
                values = np.clip(centers[center_label] + rng.normal(0, 2.0, len(genes)), 0, None)
            cell_id = f"c{cell_number}"
            expression_rows.append(values)
            metadata.append(
                (
                    cell_id,
                    f"s{sample}",
                    label,
                    "equivalence" if label == "Cx" else "fine",
                    "P Q" if label == "Cx" else label,
                )
            )
            cell_number += 1
    cells = pd.DataFrame(metadata, columns=["cell_id", "sample_id", "label", "label_kind", "s4_state"]).set_index("cell_id")
    expression = pd.DataFrame(expression_rows, index=cells.index, columns=genes)
    order = rng.permutation(len(expression))
    return expression.iloc[order], cells


def _write_config(
    tmp_path: Path,
    expression: pd.DataFrame | None = None,
    cells: pd.DataFrame | None = None,
    *,
    reference_mode: str = "train_markers_zscore",
    n_markers: int | None = 4,
    clip: float | None = 10.0,
    exclude_genes: list[str] | None = None,
    normalization: str = "softmax",
    solver: str | None = "optimal",
    capacities_config: dict[str, int] | None = None,
    features: bool = False,
    ambiguity_groups: list[dict[str, object]] | None = None,
    output_dir: str = "runs/output",
    lr_selection: str = "given",
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    if expression is None or cells is None:
        expression, cells = _make_fixture()
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    expression.rename_axis("cell_id").to_csv(data_dir / "expression.csv")
    cells.reset_index().to_csv(data_dir / "cells.csv", index=False)
    pd.DataFrame(columns=["ligand", "receptor", "weight"]).to_csv(data_dir / "lr_pairs.csv", index=False)
    pd.DataFrame(columns=["identity_a", "identity_b", "contact"]).to_csv(data_dir / "contacts.csv", index=False)
    if features:
        pd.DataFrame({"gene": expression.columns}).to_csv(data_dir / "features.csv", index=False)
    raw: dict[str, object] = {
        "provenance": "framework_baseline",
        "seed": 0,
        "inputs": {
            "expression": "data/expression.csv",
            "cells": "data/cells.csv",
            "lr_pairs": "data/lr_pairs.csv",
            "contacts": "data/contacts.csv",
            "expression_scale": "counts",
        },
        "reference": {"mode": reference_mode},
        "attention": {"normalization": normalization, "temperature": 1.0},
        "assignment": {"mode": "unique"},
        "cci": {"transform": "none", "direction": "both", "lr_selection": lr_selection, "top_k": 50},
        "ambiguity_groups": ambiguity_groups or [],
        "output_dir": output_dir,
    }
    if reference_mode == "train_markers_zscore":
        if n_markers is not None:
            raw["reference"]["n_markers"] = n_markers  # type: ignore[index]
        if clip is not None:
            raw["reference"]["clip"] = clip  # type: ignore[index]
        if exclude_genes is not None:
            raw["reference"]["exclude_genes"] = exclude_genes  # type: ignore[index]
    else:
        raw["inputs"]["features"] = "data/features.csv"  # type: ignore[index]
    if solver is not None:
        raw["assignment"]["solver"] = solver  # type: ignore[index]
    if capacities_config is not None:
        raw["assignment"]["capacities"] = capacities_config  # type: ignore[index]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return expression, cells, config_path


def _direct_inputs(expression: pd.DataFrame, cells: pd.DataFrame) -> Inputs:
    return Inputs(
        expression=expression,
        cells=cells,
        features=None,
        lr_pairs=pd.DataFrame(columns=["ligand", "receptor", "weight"]),
        contacts=pd.DataFrame(columns=["identity_a", "identity_b", "contact"]),
        ambiguity_groups=tuple(),
        used_feature_genes=[],
        missing_feature_genes=[],
        dropped_lr_pairs=[],
    )


def test_config_validation(tmp_path):
    _, cells, base = _write_config(tmp_path)
    raw = yaml.safe_load(base.read_text())

    invalids = []
    for key in ("n_markers", "clip"):
        value = dict(raw["reference"])
        value.pop(key)
        candidate = dict(raw)
        candidate["reference"] = value
        invalids.append((candidate, "requires"))
    for value in (0, True, 1.5):
        candidate = dict(raw)
        candidate["reference"] = {**raw["reference"], "n_markers": value}
        invalids.append((candidate, "n_markers"))
    for value in (0, True, float("inf"), "1"):
        candidate = dict(raw)
        candidate["reference"] = {**raw["reference"], "clip": value}
        invalids.append((candidate, "clip"))
    for key, value in (("n_markers", 2), ("clip", 1.0), ("exclude_genes", "g0")):
        candidate = dict(raw)
        candidate["reference"] = {"mode": "training_mean", key: value}
        candidate["inputs"] = {**raw["inputs"], "features": "data/features.csv"}
        (tmp_path / "data" / "features.csv").write_text("gene\ng0\n", encoding="utf-8")
        invalids.append((candidate, "does not accept"))
    candidate = dict(raw)
    candidate["attention"] = {"normalization": "l1"}
    invalids.append((candidate, "cannot use"))
    for value, match in ((["g0", "g0"], "duplicates"), ("g0", "list of strings"), ([1], "list of strings")):
        candidate = dict(raw)
        candidate["reference"] = {**raw["reference"], "exclude_genes": value}
        invalids.append((candidate, match))
    for assignment, match in (
        ({"mode": "unique", "solver": "bad"}, "solver"),
        ({"mode": "many_to_one", "solver": "optimal"}, "many_to_one"),
        ({"mode": "unique", "capacities": []}, "mapping"),
        ({"mode": "unique", "capacities": {1: 2}}, "keys"),
        ({"mode": "unique", "capacities": {"I0": True}}, "positive integer"),
        ({"mode": "unique", "capacities": {"Cx": 2}}, "ambiguity groups"),
        ({"mode": "many_to_one", "capacities": {"I0": 2}}, "many_to_one"),
    ):
        candidate = dict(raw)
        candidate["assignment"] = assignment
        candidate["ambiguity_groups"] = [{"name": "Cx", "candidates": ["A", "B"], "references": ["I0"]}]
        invalids.append((candidate, match))

    for index, (candidate, match) in enumerate(invalids):
        path = tmp_path / f"invalid_{index}.yaml"
        path.write_text(yaml.safe_dump(candidate, sort_keys=False), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_config(path)

    old_raw = dict(raw)
    old_raw["reference"] = {"mode": "training_mean"}
    old_raw["inputs"] = {**raw["inputs"], "features": "data/features.csv"}
    old_raw["assignment"] = {"mode": "unique"}
    old_path = tmp_path / "old.yaml"
    old_path.write_text(yaml.safe_dump(old_raw, sort_keys=False), encoding="utf-8")
    old = load_config(old_path)
    assert old.assignment.solver == "greedy"
    assert old.assignment.capacities == {}

    missing_capacity = dict(raw)
    missing_capacity["assignment"] = {"mode": "unique", "capacities": {"missing": 2}}
    missing_path = tmp_path / "missing_capacity.yaml"
    missing_path.write_text(yaml.safe_dump(missing_capacity, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="absent from cells"):
        load_inputs(load_config(missing_path))

    missing_gene = dict(raw)
    missing_gene["reference"] = {**raw["reference"], "exclude_genes": ["not_a_gene"]}
    missing_gene_path = tmp_path / "missing_gene.yaml"
    missing_gene_path.write_text(yaml.safe_dump(missing_gene, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="absent from expression"):
        load_inputs(load_config(missing_gene_path))


def test_features_optional(tmp_path):
    _, _, config = _write_config(tmp_path)
    loaded = load_config(config)
    assert loaded.inputs.features is None
    assert load_inputs(loaded).features is None
    with_features = yaml.safe_load(config.read_text())
    with_features["inputs"]["features"] = "data/features.csv"
    with_features_path = tmp_path / "with_features.yaml"
    with_features_path.write_text(yaml.safe_dump(with_features, sort_keys=False))
    with pytest.raises(ValueError, match="must be omitted"):
        load_config(with_features_path)

    old_raw = yaml.safe_load(config.read_text())
    old_raw["reference"] = {"mode": "training_mean"}
    old_raw["inputs"].pop("features", None)
    old_path = tmp_path / "old_missing_features.yaml"
    old_path.write_text(yaml.safe_dump(old_raw, sort_keys=False))
    with pytest.raises(ValueError, match="inputs.features"):
        load_config(old_path)


def test_matches_stage1_benchmark(tmp_path, monkeypatch):
    expression, cells, config_path = _write_config(tmp_path, n_markers=20, capacities_config={"Cx": 2})
    assert not expression.index.equals(cells.index)
    config = load_config(config_path)
    inputs = load_inputs(config)
    import importlib.util
    spec = importlib.util.spec_from_file_location("synthetic_stage1", ROOT / "examples/c_elegans/stage1_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["synthetic_stage1"] = module
    spec.loader.exec_module(module)
    dataset = module.Dataset(name="CY15", expression=expression.reindex(cells.index), cells=cells)
    captured = {}
    original_attention = pipeline_module.attention

    def capture(target, profiles, normalization, temperature):
        captured[str(len(captured))] = target.copy()
        return original_attention(target, profiles, normalization, temperature)

    monkeypatch.setattr(pipeline_module, "attention", capture)
    result = run(config)
    for fold in dict.fromkeys(cells.sample_id.astype(str)):
        fit = fit_fold(inputs, config, fold)
        artifacts = module.fit_fold_artifacts(dataset, fold, "M10")
        assert fit.profiles.columns.tolist() == artifacts.genes
        assert fit.profiles.index.tolist() == artifacts.profiles.index.tolist()
        np.testing.assert_array_equal(fit.profiles.to_numpy(), artifacts.profiles.to_numpy())
        target_ids = cells.index[cells.sample_id.astype(str).eq(fold)].tolist()
        transformed = fit.standardizer.transform(inputs.expression.loc[target_ids, fit.profiles.columns])
        assert any(frame.equals(transformed) for frame in captured.values())
        expected = module._scores_and_assignment(dataset, "M10", artifacts)
        actual = result.predictions.loc[result.predictions["fold"].eq(fold)].set_index("cell_id")["stage1_label"]
        pd.testing.assert_series_equal(actual.astype(str), expected.astype(str), check_names=False)


def test_no_leak(tmp_path):
    expression, cells, config_path = _write_config(tmp_path, n_markers=1)
    config = load_config(config_path)
    inputs = load_inputs(config)
    before = fit_fold(inputs, config, "s3")
    changed_expression = inputs.expression.copy()
    target_ids = cells.index[cells.sample_id.eq("s3")]
    changed_expression.loc[target_ids, "g0"] += 1000
    changed_cells = inputs.cells.copy()
    changed_cells.loc[target_ids[0], "label"] = "I0"
    after = fit_fold(
        Inputs(
            expression=changed_expression,
            cells=changed_cells,
            features=inputs.features,
            lr_pairs=inputs.lr_pairs,
            contacts=inputs.contacts,
            ambiguity_groups=inputs.ambiguity_groups,
            used_feature_genes=inputs.used_feature_genes,
            missing_feature_genes=inputs.missing_feature_genes,
            dropped_lr_pairs=inputs.dropped_lr_pairs,
        ),
        config,
        "s3",
    )
    assert before.profiles.columns.tolist() == after.profiles.columns.tolist()
    pd.testing.assert_series_equal(before.standardizer.mean, after.standardizer.mean)
    pd.testing.assert_series_equal(before.standardizer.std, after.standardizer.std)
    pd.testing.assert_frame_equal(before.profiles, after.profiles)

    training_ids = inputs.cells.index[inputs.cells.sample_id.ne("s3")].tolist()
    training_expression = inputs.expression.loc[training_ids]
    training_labels = inputs.cells.loc[training_ids, "label"]
    changed_all = pd.concat([training_expression, changed_expression.loc[target_ids]])
    changed_labels = pd.concat([training_labels, changed_cells.loc[target_ids, "label"]])
    assert select_markers(changed_all, changed_labels, 1) != before.profiles.columns.tolist()
    leaked = fit_standardizer(changed_all, select_markers(changed_all, changed_labels, 1))
    assert not leaked.mean.equals(before.standardizer.mean)
    assert not leaked.std.equals(before.standardizer.std)


def test_clip_before_mean(tmp_path):
    expression = pd.DataFrame({"g0": [10.0, 0, 0, 0, 0, 0], "g1": [0, 0, 5, 4, 0, 1]}, index=list("abcdef"))
    cells = pd.DataFrame({"sample_id": ["s1"] * 5 + ["s2"], "label": ["A", "A", "B", "B", "C", "C"]}, index=expression.index)
    cells.index.name = "cell_id"
    cells["label_kind"] = "fine"
    cells["s4_state"] = cells["label"]
    expression, cells, config_path = _write_config(tmp_path, expression, cells, n_markers=2, clip=1.0)
    config = load_config(config_path)
    inputs = load_inputs(config)
    fit = fit_fold(inputs, config, "s2")
    genes = fit.profiles.columns.tolist()
    standardizer = fit_standardizer(inputs.expression.loc[["a", "b", "c", "d", "e"]], genes, clip=1.0)
    expected = training_mean(
        standardizer.transform(inputs.expression.loc[["a", "b", "c", "d", "e"]]),
        inputs.cells.loc[["a", "b", "c", "d", "e"], "label"],
        genes,
        expected_labels=["A", "B", "C"],
    )
    pd.testing.assert_frame_equal(fit.profiles, expected)
    unclipped = (inputs.expression.loc[["a", "b", "c", "d", "e"], genes] - standardizer.mean) / standardizer.std
    assert (unclipped.abs() > 1.0).any().any()
    assert not expected.equals(
        training_mean(unclipped, inputs.cells.loc[["a", "b", "c", "d", "e"], "label"], genes, expected_labels=["A", "B", "C"]).clip(-1, 1)
    )


def test_target_transformed(tmp_path, monkeypatch):
    _, _, config_path = _write_config(tmp_path)
    config = load_config(config_path)
    inputs = load_inputs(config)
    captured = []
    original_attention = pipeline_module.attention

    def capture(target, profiles, normalization, temperature):
        captured.append(target.copy())
        return original_attention(target, profiles, normalization, temperature)

    monkeypatch.setattr(pipeline_module, "attention", capture)
    run(config)
    fit = fit_fold(inputs, config, "s0")
    target_ids = inputs.cells.index[inputs.cells.sample_id.eq("s0")].tolist()
    expected = fit.standardizer.transform(inputs.expression.loc[target_ids, fit.profiles.columns])
    pd.testing.assert_frame_equal(captured[0], expected)


def test_second_step_uses_raw_expression(tmp_path, monkeypatch):
    groups = [{"name": "Ax", "candidates": ["A1", "A2"], "references": ["R1"]}]
    expression, cells, config_path = _write_config(
        tmp_path,
        reference_mode="train_markers_zscore",
        ambiguity_groups=groups,
        lr_selection="train_topk",
    )
    # Give the synthetic table the identities needed by the declared contact group.
    cells = cells.copy()
    cells.loc[cells.index[0], "label"] = "Ax"
    cells.loc[cells.index[1], "label"] = "R1"
    cells.to_csv(tmp_path / "data" / "cells.csv", index=True, index_label="cell_id")
    pd.DataFrame(
        [("R1", "A1", 1.0), ("R1", "A2", 0.0)],
        columns=["identity_a", "identity_b", "contact"],
    ).to_csv(tmp_path / "data" / "contacts.csv", index=False)
    pd.DataFrame([("g0", "g1", 1.0)], columns=["ligand", "receptor", "weight"]).to_csv(
        tmp_path / "data" / "lr_pairs.csv", index=False
    )
    config = load_config(config_path)
    inputs = load_inputs(config)
    seen = []

    class Selection:
        table = pd.DataFrame(columns=["ligand", "receptor", "weight", "selection", "effect"])
        n_contact_pairs = 0
        n_noncontact_pairs = 0

    def fake_topk(expression_arg, *args):
        seen.append(expression_arg.copy())
        return Selection()

    monkeypatch.setattr(pipeline_module, "train_topk", fake_topk)
    fit_fold(inputs, config, "s0")
    assert seen and seen[0].equals(inputs.expression)

    triangulate_seen = []
    def fake_triangulate(labels, expression_arg, *_args, **_kwargs):
        triangulate_seen.append(expression_arg.copy())
        return SimpleNamespace(
            labels=pd.Series("A1", index=labels.index),
            status=pd.Series("assigned", index=labels.index),
            reasons=pd.Series("", index=labels.index),
            evidence=pd.DataFrame(),
        )

    def fake_optimal(L, _capacities):
        labels = pd.Series("Ax", index=L.index, dtype=object, name="label")
        trace = pd.DataFrame(columns=["order", "cell_id", "identity", "L", "tie", "status"])
        return AssignmentResult(labels=labels, trace=trace)

    monkeypatch.setattr(pipeline_module, "triangulate", fake_triangulate)
    monkeypatch.setattr(pipeline_module, "optimal_assign", fake_optimal)
    run(config)
    assert seen and all(frame.equals(inputs.expression) for frame in seen)
    assert triangulate_seen and all(frame.equals(inputs.expression) for frame in triangulate_seen)


def test_exclude_genes(tmp_path, monkeypatch):
    expression, cells = _make_fixture()
    _, _, config_without = _write_config(tmp_path / "without", expression, cells, exclude_genes=[])
    _, _, config_with = _write_config(tmp_path / "with", expression, cells, exclude_genes=["g0"])
    for directory in (tmp_path / "without" / "data", tmp_path / "with" / "data"):
        pd.DataFrame([("g0", "g1", 1.0)], columns=["ligand", "receptor", "weight"]).to_csv(
            directory / "lr_pairs.csv", index=False
        )
    fit_without = fit_fold(load_inputs(load_config(config_without)), load_config(config_without), "s3")
    fit_with = fit_fold(load_inputs(load_config(config_with)), load_config(config_with), "s3")
    assert "g0" in fit_without.profiles.columns
    assert "g0" not in fit_with.profiles.columns
    assert not fit_with.lr_table.empty
    assert set(fit_with.lr_table["ligand"]) == {"g0"}

    _, _, topk_config_path = _write_config(
        tmp_path / "topk",
        expression,
        cells,
        exclude_genes=["g0"],
        lr_selection="train_topk",
    )
    topk_directory = tmp_path / "topk" / "data"
    pd.DataFrame([("g0", "g1", 1.0)], columns=["ligand", "receptor", "weight"]).to_csv(
        topk_directory / "lr_pairs.csv", index=False
    )
    topk_config = load_config(topk_config_path)
    topk_inputs = load_inputs(topk_config)
    captured = []

    def fake_topk(expression_arg, *_args):
        captured.append(expression_arg.copy())
        return SimpleNamespace(
            table=pd.DataFrame([("g0", "g1", 1.0)], columns=["ligand", "receptor", "weight"]),
            n_contact_pairs=0,
            n_noncontact_pairs=0,
        )

    monkeypatch.setattr(pipeline_module, "train_topk", fake_topk)
    fit_fold(topk_inputs, topk_config, "s3")
    assert captured and captured[0].equals(topk_inputs.expression)

    group_cells = cells.copy()
    group_cells.loc[group_cells.index[0], "label"] = "Ax"
    group_cells.loc[group_cells.index[1], "label"] = "R1"
    groups = [{"name": "Ax", "candidates": ["A1", "A2"], "references": ["R1"]}]
    _, _, group_config_path = _write_config(
        tmp_path / "group",
        expression,
        group_cells,
        exclude_genes=["g0"],
        ambiguity_groups=groups,
    )
    group_directory = tmp_path / "group" / "data"
    pd.DataFrame([("g0", "g1", 1.0)], columns=["ligand", "receptor", "weight"]).to_csv(
        group_directory / "lr_pairs.csv", index=False
    )
    pd.DataFrame(
        [("R1", "A1", 1.0), ("R1", "A2", 0.0)],
        columns=["identity_a", "identity_b", "contact"],
    ).to_csv(group_directory / "contacts.csv", index=False)
    group_config = load_config(group_config_path)
    group_inputs = load_inputs(group_config)
    triangulate_expression = []

    def fake_triangulate(labels, expression_arg, *_args, **_kwargs):
        triangulate_expression.append(expression_arg.copy())
        index = labels.index
        return SimpleNamespace(
            labels=pd.Series("A1", index=index),
            status=pd.Series("assigned", index=index),
            reasons=pd.Series("", index=index),
            evidence=pd.DataFrame(),
        )

    monkeypatch.setattr(pipeline_module, "triangulate", fake_triangulate)
    run(group_config)
    assert triangulate_expression and all(
        frame.equals(group_inputs.expression) for frame in triangulate_expression
    )


def test_capacities_override(tmp_path, monkeypatch):
    scores = pd.DataFrame([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]], index=["c1", "c2", "c3"], columns=["Cx", "A"])
    default = capacities(scores.columns, [], "unique")
    overridden = capacities(scores.columns, [], "unique", {"Cx": 2})
    assert default == {"Cx": 1, "A": 1}
    assert overridden == {"Cx": 2, "A": 1}
    for assigner in (greedy_assign, optimal_assign):
        assert (assigner(scores, overridden).labels == "Cx").sum() == 2
        assert (assigner(scores, default).labels == "Cx").sum() == 1
    assert capacities(scores.columns, [], "unique") == default
    assert capacities(["A"], [], "unique", {"Cx": 2}) == {"A": 1}

    _, _, config_path = _write_config(tmp_path / "pipeline", capacities_config={"I0": 2})
    config = load_config(config_path)
    captured = []
    original_capacities = pipeline_module.capacities

    def capture(identities, ambiguity_groups, mode, overrides=None):
        captured.append(dict(overrides or {}))
        return original_capacities(identities, ambiguity_groups, mode, overrides)

    monkeypatch.setattr(pipeline_module, "capacities", capture)
    run(config)
    assert captured and all(overrides == {"I0": 2} for overrides in captured)


def test_old_config_unchanged(tmp_path):
    expression, cells, config_path = _write_config(
        tmp_path,
        reference_mode="training_mean",
        normalization="l1",
        solver=None,
        features=True,
    )
    config = load_config(config_path)
    result = run(config)
    inputs = load_inputs(config)
    labels = []
    traces = []
    for fold in dict.fromkeys(cells.sample_id.astype(str)):
        target_ids = inputs.cells.index[inputs.cells.sample_id.astype(str).eq(fold)].tolist()
        training_ids = inputs.cells.index[inputs.cells.sample_id.astype(str).ne(fold)].tolist()
        profiles = training_mean(inputs.expression.loc[training_ids], inputs.cells.loc[training_ids, "label"], inputs.used_feature_genes, expected_labels=list(dict.fromkeys(inputs.cells.label.astype(str))))
        att = attention(inputs.expression.loc[target_ids, profiles.columns], profiles, "l1", 1.0)
        assignment = greedy_assign(att.L, capacities(profiles.index, config.ambiguity_groups, "unique"))
        labels.extend(assignment.labels.items())
        trace = assignment.trace.copy()
        trace.insert(0, "fold", fold)
        traces.append(trace)
    expected_labels = pd.Series(dict(labels), name="stage1_label")
    actual_labels = result.predictions.set_index("cell_id")["stage1_label"]
    pd.testing.assert_series_equal(actual_labels.astype(str), expected_labels.reindex(actual_labels.index).astype(str), check_names=False)
    expected_trace = pd.concat(traces, ignore_index=True).to_csv(index=False, columns=["fold", "order", "cell_id", "identity", "L", "tie", "status"])
    assert (result.output_dir / "assignment_trace.csv").read_text() == expected_trace
    manifest = json.loads((result.output_dir / "manifest.json").read_text())
    assert manifest["config"]["reference"] == {"mode": "training_mean"}
    assert manifest["config"]["assignment"] == {"mode": "unique"}
    optimal = optimal_assign(att.L, capacities(att.L.columns, [], "unique"))
    assert not optimal.labels.equals(assignment.labels)


def test_manifest_fields(tmp_path):
    _, _, new_path = _write_config(
        tmp_path / "new",
        exclude_genes=["g0"],
        capacities_config={"I0": 2},
    )
    new_config = load_config(new_path)
    run(new_config)
    new_inputs = load_inputs(new_config)
    new_manifest = json.loads((new_config.output_dir / "manifest.json").read_text())
    assert "scipy" in new_manifest["versions"]
    assert new_manifest["config"]["inputs"]["features"] is None
    assert new_manifest["config"]["reference"]["n_markers"] == 4
    assert new_manifest["config"]["reference"]["exclude_genes"] == ["g0"]
    assert new_manifest["config"]["assignment"]["solver"] == "optimal"
    assert new_manifest["config"]["assignment"]["capacities"] == {"I0": 2}
    for fold, fold_manifest in new_manifest["folds"].items():
        fit = fit_fold(new_inputs, new_config, fold)
        assert fold_manifest["selected_genes"] == fit.profiles.columns.tolist()

    _, _, old_path = _write_config(tmp_path / "old", reference_mode="training_mean", normalization="l1", solver=None, features=True)
    old_config = load_config(old_path)
    run(old_config)
    old_manifest = json.loads((old_config.output_dir / "manifest.json").read_text())
    assert "scipy" in old_manifest["versions"]
    assert old_manifest["config"]["reference"] == {"mode": "training_mean"}
    assert old_manifest["config"]["assignment"] == {"mode": "unique"}
    assert all("selected_genes" not in fold for fold in old_manifest["folds"].values())


def test_entry_gates(tmp_path, monkeypatch):
    import importlib.util
    import sys
    entry_spec = importlib.util.spec_from_file_location("m12_entry", ROOT / "examples/c_elegans/run_m10_pipeline.py")
    entry = importlib.util.module_from_spec(entry_spec)
    sys.modules["m12_entry"] = entry
    entry_spec.loader.exec_module(entry)
    real_check_gates = entry.check_gates

    monkeypatch.setattr(entry, "_git", lambda *_args: "dirty")
    with pytest.raises(RuntimeError, match="gate 1"):
        entry.gate_worktree_clean(tmp_path)
    plan = tmp_path / "plan.md"
    plan.write_text("wrong")
    with pytest.raises(RuntimeError, match="gate 2"):
        entry.gate_plan_hash(plan)
    monkeypatch.setattr(entry, "version", lambda name: "wrong")
    with pytest.raises(RuntimeError, match="gate 5"):
        entry.gate_scipy_version()
    final = tmp_path / "final"
    final.mkdir()
    marker = final / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(RuntimeError, match="gate 6"):
        entry.gate_output_paths({"final_output": final, "incomplete_output": tmp_path / "missing"})
    assert marker.read_text() == "keep"
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    incomplete_marker = incomplete / "keep.txt"
    incomplete_marker.write_text("keep")
    with pytest.raises(RuntimeError, match="gate 6"):
        entry.gate_output_paths({"final_output": tmp_path / "missing_final", "incomplete_output": incomplete})
    assert incomplete_marker.read_text() == "keep"

    config = SimpleNamespace(
        inputs=SimpleNamespace(cells=tmp_path / "cells.csv"),
        ambiguity_groups=tuple(),
        assignment=SimpleNamespace(mode="unique", capacities={}),
    )
    config.inputs.cells.write_text("cell_id,label\nc1,A\n")
    monkeypatch.setattr(entry, "load_config", lambda path: config)
    benchmark = SimpleNamespace(capacities_for_dataset=lambda *args, **kwargs: {"A": 1})
    monkeypatch.setattr(entry, "capacities", lambda *args, **kwargs: {"A": 2})
    with pytest.raises(RuntimeError, match="gate 7"):
        entry.gate_capacity_tables(tmp_path, {name: tmp_path / f"{name}.yaml" for name in entry.DATASET_ORDER}, benchmark)
    old = SimpleNamespace(ambiguity_groups=("old",), cci="old", inputs=SimpleNamespace(expression="e", cells="c", lr_pairs="l", contacts="t"))
    new = SimpleNamespace(ambiguity_groups=("new",), cci="new", inputs=SimpleNamespace(expression="e", cells="c", lr_pairs="l", contacts="t"))
    monkeypatch.setattr(entry, "load_config", lambda path: old if path == "old" else new)
    with pytest.raises(RuntimeError, match="gate 8"):
        entry.gate_t16_config({"old_config": "old", "T16": "new"})

    cleanup_root = tmp_path / "cleanup"
    cleanup_root.mkdir()
    (cleanup_root / "runs" / "stage1_benchmark").mkdir(parents=True)
    (cleanup_root / "runs" / "stage1_benchmark" / "run_manifest.json").write_text("{}")
    monkeypatch.setattr(entry, "check_gates", lambda _root: {})
    monkeypatch.setattr(entry, "_git", lambda *_args: "commit" if "rev-parse" in _args else "")
    monkeypatch.setattr(entry, "version", lambda _name: "1")

    def fail_after_first(config):
        config.output_dir.mkdir(parents=True, exist_ok=True)
        fail_after_first.calls += 1
        if fail_after_first.calls == 2:
            raise RuntimeError("synthetic run failure")

    fail_after_first.calls = 0
    monkeypatch.setattr(entry, "run", fail_after_first)
    monkeypatch.setattr(entry, "load_config", lambda _path: load_config(config_path_for_entry))
    _, _, config_path_for_entry = _write_config(cleanup_root / "config")
    for path in entry._input_files(cleanup_root, entry._paths(cleanup_root)).values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(path), encoding="utf-8")
    with pytest.raises(RuntimeError, match="synthetic run failure"):
        entry.main(cleanup_root)
    assert not (cleanup_root / "runs" / ".m12_m10_pipeline-incomplete").exists()

    m10_root = tmp_path / "m10_gate3"
    m10_root.mkdir()
    for filename in ("predictions.csv", "markers.csv"):
        (m10_root / filename).write_text(filename, encoding="utf-8")
    real_sha256 = entry._sha256
    monkeypatch.setattr(entry, "EXPECTED_BENCHMARK_SHA256", {
        filename: real_sha256(m10_root / filename) for filename in ("predictions.csv", "markers.csv")
    })
    entry.gate_benchmark_tables(m10_root)
    (m10_root / "predictions.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="gate 3"):
        entry.gate_benchmark_tables(m10_root)

    hash_root = tmp_path / "hash_gate4"
    registered_inputs = {}
    for relative in entry.EXPECTED_INPUT_SHA256:
        path = hash_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
        registered_inputs[relative] = real_sha256(path)
    monkeypatch.setattr(entry, "EXPECTED_INPUT_SHA256", registered_inputs)
    entry.gate_input_hashes(hash_root)
    (hash_root / "data/reference/derived_cole_yanai/stage15/cells.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="gate 4"):
        entry.gate_input_hashes(hash_root)

    same = SimpleNamespace(
        ambiguity_groups=("same",),
        cci="same",
        inputs=SimpleNamespace(expression="e", cells="c", lr_pairs="l", contacts="t"),
    )
    different_inputs = SimpleNamespace(
        ambiguity_groups=("same",),
        cci="same",
        inputs=SimpleNamespace(expression="different", cells="c", lr_pairs="l", contacts="t"),
    )
    different_cci = SimpleNamespace(
        ambiguity_groups=("same",),
        cci="different",
        inputs=SimpleNamespace(expression="e", cells="c", lr_pairs="l", contacts="t"),
    )
    monkeypatch.setattr(entry, "load_config", lambda path: same if path == "old" else different_inputs)
    with pytest.raises(RuntimeError, match="gate 8"):
        entry.gate_t16_config({"old_config": "old", "T16": "new"})
    monkeypatch.setattr(entry, "load_config", lambda path: same if path == "old" else different_cci)
    with pytest.raises(RuntimeError, match="gate 8"):
        entry.gate_t16_config({"old_config": "old", "T16": "new"})

    gate_names = (
        "gate_worktree_clean", "gate_plan_hash", "gate_benchmark_tables", "gate_input_hashes",
        "gate_scipy_version", "gate_output_paths", "gate_capacity_tables", "gate_t16_config",
    )
    monkeypatch.setattr(entry, "check_gates", real_check_gates)
    monkeypatch.setattr(entry, "_load_benchmark_module", lambda _root: SimpleNamespace())
    for gate_number, target in enumerate(gate_names, start=1):
        gate_root = tmp_path / f"gate_{gate_number}"
        preserved = gate_root / "runs" / ".m12_m10_pipeline-incomplete"
        preserved.mkdir(parents=True)
        marker = preserved / "preserve.txt"
        marker.write_text("preserve", encoding="utf-8")
        called = []

        def stub(name, number):
            def call(*_args, **_kwargs):
                called.append(name)
                if name == target:
                    raise RuntimeError(f"gate {number} synthetic")
                return None

            return call

        for number, name in enumerate(gate_names, start=1):
            monkeypatch.setattr(entry, name, stub(name, number))
        with pytest.raises(RuntimeError, match=f"gate {gate_number}"):
            entry.main(gate_root)
        assert called == list(gate_names[:gate_number])
        assert marker.read_text(encoding="utf-8") == "preserve"
        assert not (gate_root / "runs" / "m12_m10_pipeline").exists()

    for name in gate_names:
        monkeypatch.setattr(
            entry,
            name,
            lambda *_args, **_kwargs: None,
        )
    monkeypatch.setattr(entry, "_load_benchmark_module", lambda _root: SimpleNamespace())
    success_root = tmp_path / "success"
    success_root.mkdir()
    real_config_specs = (
        ("T16", ROOT / "examples/c_elegans/config_tintori16.yaml", "config_tintori16.yaml"),
        ("T16", ROOT / "examples/c_elegans/config_m10_t16.yaml", "config_m10_t16.yaml"),
        ("CY15", ROOT / "examples/c_elegans/config_m10_cy15.yaml", "config_m10_cy15.yaml"),
        ("CY28", ROOT / "examples/c_elegans/config_m10_cy28.yaml", "config_m10_cy28.yaml"),
        ("CY51", ROOT / "examples/c_elegans/config_m10_cy51.yaml", "config_m10_cy51.yaml"),
    )
    expected_input_paths = {}
    for dataset_name, config_path, config_name in real_config_specs:
        real_config = load_config(config_path)
        for field in ("expression", "cells", "lr_pairs", "contacts"):
            expected_input_paths[f"{dataset_name}/{field}.csv"] = success_root / getattr(real_config.inputs, field).relative_to(ROOT)
        if real_config.inputs.features is not None:
            expected_input_paths[f"{dataset_name}/features.csv"] = success_root / real_config.inputs.features.relative_to(ROOT)
        expected_input_paths[f"{dataset_name}/{config_name}"] = success_root / config_path.relative_to(ROOT)
    for path in expected_input_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(path), encoding="utf-8")
    _, _, success_config_path = _write_config(success_root / "config")
    success_config = load_config(success_config_path)

    run_outputs = []

    def successful_run(current):
        run_outputs.append(current.output_dir)
        current.output_dir.mkdir(parents=True, exist_ok=True)
        (current.output_dir / "marker.txt").write_text(str(current.output_dir), encoding="utf-8")

    def successful_reproduction(_repo_root, output_root):
        shutil.rmtree(output_root / "old_t16")
        return {"synthetic": True}

    monkeypatch.setattr(entry, "load_config", lambda _path: success_config)
    monkeypatch.setattr(entry, "run", successful_run)
    monkeypatch.setattr(entry, "reproduction_check", successful_reproduction)
    monkeypatch.setattr(entry, "_git", lambda *_args: "commit" if "rev-parse" in _args else "")
    monkeypatch.setattr(entry, "version", lambda _name: "1")
    entry.main(success_root)
    final_output = success_root / "runs" / "m12_m10_pipeline"
    incomplete_output = success_root / "runs" / ".m12_m10_pipeline-incomplete"
    assert run_outputs == [
        incomplete_output / "old_t16",
        incomplete_output / "t16",
        incomplete_output / "cy15",
        incomplete_output / "cy28",
        incomplete_output / "cy51",
    ]
    assert final_output.exists()
    assert not incomplete_output.exists()
    assert not (final_output / "old_t16").exists()
    assert {path.name for path in final_output.iterdir() if path.is_dir()} == {"t16", "cy15", "cy28", "cy51"}
    assert (final_output / "reproduction.json").exists()
    success_manifest = json.loads((final_output / "run_manifest.json").read_text(encoding="utf-8"))
    assert set(success_manifest) == {
        "commit",
        "dirty",
        "specification_extract_sha256",
        "benchmark_sha256",
        "input_sha256",
        "versions",
        "runtime_seconds",
        "gates",
        "reproduction",
        "output_sha256",
    }
    assert set(success_manifest["input_sha256"]) == set(expected_input_paths)
    for key, path in expected_input_paths.items():
        assert success_manifest["input_sha256"][key]["path"] == path.relative_to(success_root).as_posix()
        assert success_manifest["input_sha256"][key]["sha256"] == entry._sha256(path)
    assert success_manifest["output_sha256"] == entry._output_hashes(final_output)

def _make_reproduction_fixture(root: Path):
    dataset_order = ("T16", "CY15", "CY28", "CY51")

    old = root / "old_t16"
    expected_old = root / "official_old"
    for target in (old, expected_old):
        (target / "attention").mkdir(parents=True)
        (target / "topk").mkdir()
        (target / "predictions.csv").write_text("x\n1\n")
        (target / "assignment_trace.csv").write_text("x\n1\n")
        (target / "cci_evidence.csv").write_text("x\n1\n")
        (target / "metrics.json").write_text("{}\n")
        (target / "attention" / "a.npz").write_bytes(b"a")
        (target / "topk" / "a.csv").write_text("x\n1\n")
        (target / "manifest.json").write_text(json.dumps({"config": {"output_dir": str(target)}}))
    for dataset in dataset_order:
        directory = root / dataset.lower()
        directory.mkdir()
        rows = []
        for index in range(2):
            label = "L" if index == 0 else "R"
            rows.append({"cell_id": f"{dataset}_{index}", "sample_id": "s1", "fold": "s1", "stage1_label": label, "final_label": label, "status": "assigned", "unresolved_reason": "", "provenance": "framework_baseline"})
        pd.DataFrame(rows).to_csv(directory / "predictions.csv", index=False)
        pd.DataFrame(columns=["fold", "sample_id", "group", "reference_identity", "reference_cell", "bucket_cell", "contribution"]).to_csv(directory / "cci_evidence.csv", index=False)
        _write = {"folds": {"s1": {"selected_genes": ["g1", "g0"]}}}
        (directory / "manifest.json").write_text(json.dumps(_write))
    m10_rows = []
    markers = []
    for dataset in dataset_order:
        for index in range(2):
            label = "L" if index == 0 else "R"
            m10_rows.append({"dataset": dataset, "method": "M10", "fold": "s1", "cell_id": f"{dataset}_{index}", "label": label, "label_kind": "fine", "assigned": label, "correct": "True", "assigned_in_embryo": "True"})
        markers.extend(
            [
                {"dataset": dataset, "fold": "s1", "identity": "L", "rank": "1", "gene": "g1", "score": "1", "n_train_cells": "1", "n_detected": "1"},
                {"dataset": dataset, "fold": "s1", "identity": "L", "rank": "2", "gene": "g0", "score": "0.5", "n_train_cells": "1", "n_detected": "1"},
            ]
        )
    m10_rows.append(
        {
            "dataset": "T16",
            "method": "OTHER",
            "fold": "s1",
            "cell_id": "other",
            "label": "L",
            "label_kind": "fine",
            "assigned": "L",
            "correct": "True",
            "assigned_in_embryo": "True",
        }
    )
    benchmark = root / "benchmark"
    benchmark.mkdir()
    pd.DataFrame(m10_rows).to_csv(benchmark / "predictions.csv", index=False)
    pd.DataFrame(markers).to_csv(benchmark / "markers.csv", index=False)
    return old, expected_old, benchmark


def test_reproduction_check(tmp_path, monkeypatch):
    import importlib.util
    import sys
    entry_spec = importlib.util.spec_from_file_location("m12_entry_repro", ROOT / "examples/c_elegans/run_m10_pipeline.py")
    entry = importlib.util.module_from_spec(entry_spec)
    sys.modules["m12_entry_repro"] = entry
    entry_spec.loader.exec_module(entry)

    monkeypatch.setattr(entry, "DATASET_ORDER", ("T16", "CY15", "CY28", "CY51"))
    monkeypatch.setattr(entry, "EXPECTED_CELL_COUNTS", {name: 2 for name in entry.DATASET_ORDER})
    monkeypatch.setattr(entry, "EXPECTED_FINE_ERRORS", {name: 0 for name in entry.DATASET_ORDER})
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    baseline_old, baseline_expected_old, baseline_benchmark = _make_reproduction_fixture(baseline)
    entry.reproduction_check(
        baseline,
        baseline,
        benchmark_dir=baseline_benchmark,
        official_old_output=baseline_expected_old,
    )
    assert not baseline_old.exists()
    assert not (baseline / "runs" / "m12_m10_pipeline").exists()

    mutations = [
        "assigned", "selected_genes", "error_count", "final_label", "status", "cci",
        "old", "missing", "duplicate", "dataset", "fold", "marker_fold",
    ]
    for mutation in mutations:
        case = tmp_path / mutation
        case.mkdir()
        old, expected_old, benchmark = _make_reproduction_fixture(case)
        if mutation == "assigned":
            frame = pd.read_csv(case / "t16" / "predictions.csv")
            frame.loc[0, "stage1_label"] = "bad"
            frame.to_csv(case / "t16" / "predictions.csv", index=False)
        elif mutation == "selected_genes":
            (case / "t16" / "manifest.json").write_text(json.dumps({"folds": {"s1": {"selected_genes": ["bad"]}}}))
        elif mutation == "error_count":
            frame = pd.read_csv(benchmark / "predictions.csv")
            frame.loc[0, "label"] = "bad"
            frame.to_csv(benchmark / "predictions.csv", index=False)
        elif mutation == "final_label":
            frame = pd.read_csv(case / "cy15" / "predictions.csv")
            frame.loc[0, "final_label"] = "bad"
            frame.to_csv(case / "cy15" / "predictions.csv", index=False)
        elif mutation == "status":
            frame = pd.read_csv(case / "cy15" / "predictions.csv")
            frame.loc[0, "status"] = "bad"
            frame.to_csv(case / "cy15" / "predictions.csv", index=False)
        elif mutation == "cci":
            (case / "cy15" / "cci_evidence.csv").write_text("group\nrow\n")
        elif mutation == "old":
            (old / "metrics.json").write_text("changed")
        elif mutation == "missing":
            frame = pd.read_csv(case / "t16" / "predictions.csv")
            frame.iloc[:-1].to_csv(case / "t16" / "predictions.csv", index=False)
        elif mutation == "duplicate":
            frame = pd.read_csv(case / "t16" / "predictions.csv")
            pd.concat([frame, frame.iloc[[0]]]).to_csv(case / "t16" / "predictions.csv", index=False)
        elif mutation == "dataset":
            frame = pd.read_csv(case / "benchmark" / "predictions.csv")
            frame.loc[0, "dataset"] = "BAD"
            frame.to_csv(case / "benchmark" / "predictions.csv", index=False)
        elif mutation == "fold":
            frame = pd.read_csv(case / "benchmark" / "predictions.csv")
            frame.loc[0, "fold"] = "bad"
            frame.to_csv(case / "benchmark" / "predictions.csv", index=False)
        elif mutation == "marker_fold":
            frame = pd.read_csv(case / "benchmark" / "markers.csv")
            extra = frame.iloc[[0]].copy()
            extra["fold"] = "bad"
            pd.concat([frame, extra], ignore_index=True).to_csv(case / "benchmark" / "markers.csv", index=False)
        with pytest.raises(RuntimeError):
            entry.reproduction_check(case, case, benchmark_dir=benchmark, official_old_output=expected_old)
        assert not (case / "runs" / "m12_m10_pipeline").exists()
        assert not (case / "runs" / ".m12_m10_pipeline-incomplete").exists()
        shutil.rmtree(case)

    reproduction_root = tmp_path / "reproduction_cleanup"
    reproduction_root.mkdir()
    _, _, config_path = _write_config(reproduction_root / "config")
    config = load_config(config_path)

    def fail_reproduction(*_args, **_kwargs):
        raise RuntimeError("synthetic reproduction failure")

    monkeypatch.setattr(entry, "check_gates", lambda _root: {})
    monkeypatch.setattr(entry, "load_config", lambda _path: config)
    monkeypatch.setattr(entry, "run", lambda current: current.output_dir.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(entry, "reproduction_check", fail_reproduction)
    for path in entry._input_files(reproduction_root, entry._paths(reproduction_root)).values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(path), encoding="utf-8")
    with pytest.raises(RuntimeError, match="synthetic reproduction failure"):
        entry.main(reproduction_root)
    assert not (reproduction_root / "runs" / ".m12_m10_pipeline-incomplete").exists()
    assert not (reproduction_root / "runs" / "m12_m10_pipeline").exists()


def test_n_markers_used(tmp_path):
    expression, cells = _make_fixture()
    _, _, config_one = _write_config(tmp_path / "one", expression, cells, n_markers=1)
    _, _, config_two = _write_config(tmp_path / "two", expression, cells, n_markers=2)
    labels = cells.loc[cells.sample_id.ne("s3"), "label"]
    training = expression.loc[labels.index]
    genes = [str(gene) for gene in training.columns]
    identities, scores = _marker_scores(training, labels, genes)
    expected_by_n = {}
    for n in (1, 2):
        selected = []
        for identity in identities:
            positive = [gene for gene in genes if scores.loc[identity, gene] > 0]
            positive.sort(key=lambda gene: -float(scores.loc[identity, gene]))
            selected.extend(positive[:n])
        expected_by_n[n] = list(dict.fromkeys(selected))
    fit_one = fit_fold(load_inputs(load_config(config_one)), load_config(config_one), "s3")
    fit_two = fit_fold(load_inputs(load_config(config_two)), load_config(config_two), "s3")
    assert fit_one.profiles.columns.tolist() == expected_by_n[1]
    assert fit_two.profiles.columns.tolist() == expected_by_n[2]
    assert len(expected_by_n[2]) >= len(expected_by_n[1])
    assert load_config(config_one).reference.n_markers == 1
    assert load_config(config_two).reference.n_markers == 2


def test_fixture_discriminates():
    greedy_diff = False
    expression_order_diff = False
    nonlexical_order = False
    missing_label = False
    sorted_profile_diff = False
    no_scale_diff = False
    no_capacity_diff = False
    fold_order_changed = False
    for seed in (0,):
        expression, cells = _make_fixture(seed)
        fold_orders = []
        for fold in dict.fromkeys(cells.sample_id.astype(str)):
            target = cells.index[cells.sample_id.astype(str).eq(fold)].tolist()
            training = cells.index[cells.sample_id.astype(str).ne(fold)].tolist()
            labels = cells.loc[training, "label"].astype(str)
            fold_orders.append(tuple(dict.fromkeys(labels)))
            genes = select_markers(expression.loc[training], labels, 20)
            standardizer = fit_standardizer(expression.loc[training], genes)
            profiles = training_mean(standardizer.transform(expression.loc[training]), labels, genes, expected_labels=list(dict.fromkeys(cells.label)))
            transformed = standardizer.transform(expression.loc[target, profiles.columns])
            scores = attention(transformed, profiles, "softmax", 1.0).L
            cap = {identity: (2 if identity == "Cx" else 1) for identity in profiles.index}
            greedy = greedy_assign(scores, cap).labels
            optimal = optimal_assign(scores, cap).labels
            greedy_diff |= not greedy.equals(optimal)
            expression_order_genes = select_markers(expression.loc[[cell for cell in expression.index if cell in training]], labels.reindex([cell for cell in expression.index if cell in training]), 20)
            expression_order_diff |= expression_order_genes != genes
            nonlexical_order |= list(dict.fromkeys(labels)) != sorted(set(labels))
            missing_label |= bool(set(profiles.index) - set(labels) or "Rare" not in profiles.index)
            sorted_profiles = profiles.sort_index()
            sorted_scores = attention(transformed.loc[:, sorted_profiles.columns], sorted_profiles, "softmax", 1.0).L
            sorted_profile_diff |= not optimal_assign(sorted_scores, {identity: (2 if identity == "Cx" else 1) for identity in sorted_profiles.index}).labels.equals(optimal)
            raw_scores = attention(expression.loc[target, profiles.columns], profiles, "softmax", 1.0).L
            no_scale_diff |= not optimal.equals(optimal_assign(raw_scores, cap).labels)
            no_capacity_diff |= not optimal.equals(optimal_assign(scores, {identity: 1 for identity in profiles.index}).labels)
            if "Rare" not in labels.tolist():
                assert "Rare" not in profiles.index and "Cx" in profiles.index
                missing_label = True
        fold_order_changed |= len(set(fold_orders)) > 1
    assert greedy_diff
    assert expression_order_diff
    assert nonlexical_order
    assert missing_label
    assert sorted_profile_diff
    assert no_scale_diff
    assert no_capacity_diff
    assert fold_order_changed


def test_old_output_comparison_ignores_machine_paths_only(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("m12_compare", ROOT / "examples/c_elegans/run_m10_pipeline.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    def write(name, root, cells="cells.csv", top_k=50):
        directory = tmp_path / name
        directory.mkdir()
        config = {
            "config_path": f"{root}/config.yaml", "output_dir": f"{root}/{name}",
            "inputs": {"cells": f"{root}/{cells}", "expression_scale": "log1p", "truth": None},
            "cci": {"top_k": top_k},
        }
        (directory / "manifest.json").write_text(json.dumps({"config": config}), encoding="utf-8")
        return directory

    archived = write("archived", "/one/machine")
    entry._compare_old_output(write("same", "/another"), archived)
    for name, change in (("other_file", {"cells": "other.csv"}), ("other_value", {"top_k": 10})):
        with pytest.raises(RuntimeError, match="manifest differs"):
            entry._compare_old_output(write(name, "/another", **change), archived)
