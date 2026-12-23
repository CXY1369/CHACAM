from __future__ import annotations

import hashlib
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chacam.cci import score_pairs, train_topk


MODULE_PATH = Path(__file__).parents[1] / "examples" / "c_elegans" / "lr_contact_information.py"


@pytest.fixture
def analysis_module():
    if not MODULE_PATH.exists():
        raise AssertionError(f"M7 implementation has not been added: {MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("lr_contact_information", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot load M7 implementation: {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _effect_matrix(candidates: list[tuple[str, str]], values: list[float]) -> pd.DataFrame:
    genes = sorted({gene for pair in candidates for gene in pair})
    effect = pd.DataFrame(0.0, index=genes, columns=genes)
    for (first, second), value in zip(candidates, values):
        effect.loc[first, second] = value
        effect.loc[second, first] = value
    return effect


def _all_pairs(labels: list[str], values: list[int]) -> pd.DataFrame:
    pairs = list(itertools.combinations(labels, 2))
    return pd.DataFrame(
        {
            "identity_a": [first for first, _ in pairs],
            "identity_b": [second for _, second in pairs],
            "contact": values,
        }
    )


def _directional_positive_fixture():
    labels = ["ABala", "ABalp", "ABara", "ABarp", "Ea", "Ep", "MSaa", "MSap"]
    x = np.arange(1.0, 9.0)
    y = np.arange(8.0, 0.0, -1.0)
    target_score = np.outer(x, y) + np.outer(y, x)
    pair_indices = list(itertools.combinations(range(len(labels)), 2))
    threshold = sorted((target_score[first, second] for first, second in pair_indices), reverse=True)[9]
    contacts = _all_pairs(labels, [int(target_score[first, second] >= threshold) for first, second in pair_indices])
    expression = pd.DataFrame(
        {"L": np.zeros(8), "R": np.zeros(8), "x": x, "y": y},
        index=labels,
    )
    lr_pairs = pd.DataFrame({"ligand": ["L"], "receptor": ["R"], "weight": [1.0]})
    return expression, contacts, lr_pairs


def _lineage_symmetric_fixture():
    labels = ["ABala", "ABalp", "ABara", "ABarp", "Ea", "Ep", "MSaa", "MSap"]
    ab = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    expression = pd.DataFrame({"x": ab, "y": ab}, index=labels)
    contacts = _all_pairs(labels, [int(first < 4 and second < 4) for first, second in itertools.combinations(range(8), 2)])
    lr_pairs = pd.DataFrame({"ligand": ["x"], "receptor": ["y"], "weight": [1.0]})
    return expression, contacts, lr_pairs


def test_matrix_effect_and_selection_match_train_topk_and_boundary_rules(analysis_module, monkeypatch):
    expression = pd.DataFrame(
        {
            "g1": [1.0, 2.0, 0.0, 1.0],
            "g2": [3.0, 0.0, 2.0, 1.0],
            "g3": [0.0, 1.0, 4.0, 2.0],
        },
        index=["A", "B", "C", "D"],
    )
    cells = pd.DataFrame({"sample_id": ["s1"] * 4, "label": expression.index}, index=expression.index)
    contacts = pd.DataFrame(
        {
            "identity_a": ["A", "A", "A", "B"],
            "identity_b": ["B", "C", "D", "C"],
            "contact": [1, 0, 0, 0],
        }
    )
    lr_pairs = pd.DataFrame(
        {"ligand": ["g1", "g1", "g2"], "receptor": ["g2", "g3", "g3"], "weight": [1.0] * 3}
    )
    effect = analysis_module.compute_effect_matrix(expression, contacts)
    reference = train_topk(expression, cells, lr_pairs, contacts, (), "none", top_k=10)
    for row in reference.table.itertuples(index=False):
        assert effect.loc[row.ligand, row.receptor] == pytest.approx(
            row.effect,
            abs=1e-12,
        )

    assert analysis_module.select_candidates(effect, list(zip(lr_pairs["ligand"], lr_pairs["receptor"])), 10) == [
        (row.ligand, row.receptor) for row in reference.table.itertuples(index=False)
    ]

    tied = [(f"g{i}", f"h{i}") for i in range(30)]
    tied_effect = _effect_matrix(tied, [5.0] * 3 + [1.0] * 20 + [0.1] * 7)
    expected = tied[:10]
    direct_argpartition = np.argpartition(
        -np.asarray([tied_effect.loc[first, second] for first, second in tied]), 10
    )[:10]
    assert set(direct_argpartition) != set(range(10))
    assert analysis_module.select_candidates(tied_effect, tied, 10) == expected
    reversed_tied = list(reversed(tied))
    assert analysis_module.select_candidates(tied_effect, reversed_tied, 10) == [
        reversed_tied[index] for index in [27, 28, 29, 7, 8, 9, 10, 11, 12, 13]
    ]

    original_argpartition = analysis_module.np.argpartition
    monkeypatch.setattr(analysis_module.np, "argpartition", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))
    few = [("a", "b"), ("a", "c")]
    few_effect = _effect_matrix(few, [1.0, -1.0])
    assert analysis_module.select_candidates(few_effect, few, 1000) == [("a", "b")]
    fewer_positive = [(f"p{i}", f"q{i}") for i in range(3)]
    fewer_effect = _effect_matrix(fewer_positive, [2.0, 1.0, -1.0])
    assert analysis_module.select_candidates(fewer_effect, fewer_positive, 1000) == fewer_positive[:2]
    monkeypatch.setattr(analysis_module.np, "argpartition", original_argpartition)


def test_identity_scoring_matches_score_pairs(analysis_module):
    expression = pd.DataFrame(
        {"L": [2.0, 3.0, 5.0], "R": [7.0, 11.0, 13.0], "G": [17.0, 19.0, 23.0]},
        index=["A", "B", "C"],
    )
    pairs = [("A", "B"), ("C", "A")]
    selected = [("L", "R"), ("G", "R")]
    lr_pairs = pd.DataFrame(
        {"ligand": ["L", "G"], "receptor": ["R", "R"], "weight": [1.0, 1.0]}
    )
    expected = (
        score_pairs(expression, pairs, lr_pairs, "none", "both")
        .groupby(["reference_cell", "bucket_cell"], sort=False)["contribution"]
        .sum()
        .to_numpy()
    )
    actual = analysis_module.score_identity_pairs(expression, pairs, selected)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_leaveout_excludes_both_endpoints_and_empty_class_is_zero(analysis_module, monkeypatch):
    expression = pd.DataFrame({"L": [1.0, 2.0, 3.0], "R": [2.0, 4.0, 8.0]}, index=["A", "B", "C"])
    contacts = pd.DataFrame(
        {"identity_a": ["A", "A", "B"], "identity_b": ["B", "C", "C"], "contact": [1, 0, 0]}
    )
    layers = {"a": [("L", "R")], "b": [("L", "R")], "c": [("L", "R")]}
    calls = []
    original = analysis_module.compute_effect_matrix

    def wrapped(identity_expression, training_contacts, genes=None):
        calls.append(training_contacts.copy())
        return original(identity_expression, training_contacts, genes)

    monkeypatch.setattr(analysis_module, "compute_effect_matrix", wrapped)
    result = analysis_module.evaluate_contact_scores(expression, contacts, layers, top_ks=(10,))
    expected_held_out = [set(pair) for pair in itertools.combinations(expression.index, 2)]
    assert len(calls) == len(expected_held_out)
    for index, training in enumerate(calls):
        held_out = expected_held_out[index]
        assert all(
            held_out.isdisjoint({row.identity_a, row.identity_b})
            for row in training.itertuples(index=False)
        )

    empty = contacts.assign(contact=0)
    empty_result = analysis_module.evaluate_contact_scores(expression, empty, layers, top_ks=(10,))
    assert np.allclose(empty_result["score"], 0.0)


def test_candidate_layers_deduplicate_preserve_roles_and_have_expected_real_sizes(analysis_module):
    lr_pairs = pd.DataFrame(
        {
            "ligand": ["T19D12.6", "T19D12.6", "nlg-1", "nrx-1"],
            "receptor": ["casy-1", "casy-1", "nrx-1", "nlg-1"],
        }
    )
    expression = pd.DataFrame(columns=["T19D12.6", "casy-1", "nlg-1", "nrx-1", "h1", "h2"])
    layers = analysis_module.build_candidate_layers(lr_pairs, expression.columns, ("h1", "h2"))
    assert layers["a"] == [("T19D12.6", "casy-1"), ("nlg-1", "nrx-1")]
    assert ("nlg-1", "nlg-1") in layers["b"]
    assert ("nrx-1", "nrx-1") in layers["b"]
    assert set(layers["a"]).issubset(layers["b"])
    assert set(layers["b"]).issubset(layers["c"])
    assert len(layers["a"]) == len(set(layers["a"]))
    assert len(layers["b"]) == len(set(layers["b"]))
    assert len(layers["c"]) == len(set(layers["c"]))
    assert all(first != second for first, second in set(layers["c"]) - set(layers["b"]))

    identity_expression = pd.DataFrame(
        [[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [3.0, 2.0, 3.0]],
        index=["A", "B", "C"],
        columns=["h1", "h2", "h3"],
    )
    h1 = analysis_module.select_high_variance_genes(identity_expression, ("h3",))
    h2 = analysis_module.select_high_variance_genes(identity_expression, ("h3",))
    assert set(h1).issubset(identity_expression.columns)
    assert h1 == h2

    repo_root = Path(__file__).parents[1]
    for dataset, stage, root in [
        ("Tintori 16", 16, repo_root / "data/reference/derived"),
        ("Cole-Yanai", 15, repo_root / "data/reference/derived_cole_yanai/stage15"),
    ]:
        digest = hashlib.sha256((root / "lr_pairs.csv").read_bytes()).hexdigest()
        expected_a, expected_b = analysis_module.LAYER_SIZES[digest][dataset]
        _cells, real_expression, real_lr, _contacts, _groups, _fine = analysis_module._load_stage_dataset(
            dataset, stage, root
        )
        real_layers = analysis_module.build_candidate_layers(real_lr, real_expression.columns, ())
        assert len(real_layers["a"]) == expected_a
        assert len(real_layers["b"]) == expected_b


def test_sister_direction_group_is_exact_and_uses_node_local_letters(analysis_module):
    labels = ["ABala", "ABalp", "ABara", "ABarp", "Ea", "Ep", "MSaa", "MSap"]
    nodes = analysis_module.find_flippable_nodes(labels)
    node_names = [node.name for node in nodes]
    assert set(node_names) == {"ABa", "ABal", "ABar", "E", "MSa"}
    assert "EMS" not in node_names

    permutations = analysis_module.enumerate_sister_permutations(labels)
    assert len(permutations) == 2 ** len(nodes)
    assert len({tuple(sorted(mapping.items())) for mapping in permutations}) == len(permutations)
    for mapping in permutations:
        assert set(mapping) == set(labels)
        assert set(mapping.values()) == set(labels)
        for first, second in itertools.combinations(labels, 2):
            assert analysis_module.lineage_distance(first, second) == analysis_module.lineage_distance(
                mapping[first], mapping[second]
            )

    missing = [label for label in labels if label != "ABalp"]
    assert "ABal" not in {node.name for node in analysis_module.find_flippable_nodes(missing)}
    for bits in itertools.product([0, 1], repeat=len(nodes)):
        assert analysis_module.permutation_from_bits(labels, nodes, bits) == analysis_module.sequential_flip(
            labels, nodes, bits, order="deep_to_shallow"
        )
    bits = [int(node.name in {"ABa", "ABal"}) for node in nodes]
    assert analysis_module.permutation_from_bits(labels, nodes, bits) != analysis_module.sequential_flip(
        labels, nodes, bits, order="shallow_to_deep"
    )

    repo_root = Path(__file__).parents[1]
    for dataset, stage, root in [("Tintori 16", 16, repo_root / "data/reference/derived"), ("Cole-Yanai", 28, repo_root / "data/reference/derived_cole_yanai/stage28")]:
        _cells, _expression, _lr, _contacts, _groups, fine = analysis_module._load_stage_dataset(dataset, stage, root)
        real_nodes = analysis_module.find_flippable_nodes(fine)
        assert all(mapping.get("D") != "P4" for mapping in analysis_module.enumerate_sister_permutations(fine))
        swapped = {label: ("P4" if label == "D" else "D" if label == "P4" else label) for label in fine}
        assert all(
            analysis_module.lineage_distance(first, second)
            == analysis_module.lineage_distance(swapped[first], swapped[second])
            for first, second in itertools.combinations(fine, 2)
        )

    _cells, _expression, _lr, _contacts, _groups, fine51 = analysis_module._load_stage_dataset(
        "Cole-Yanai", 51, repo_root / "data/reference/derived_cole_yanai/stage51"
    )
    nodes51 = analysis_module.find_flippable_nodes(fine51)
    assert len(nodes51) == 20
    for index in range(len(nodes51)):
        bits = [0] * len(nodes51)
        bits[index] = 1
        mapping = analysis_module.permutation_from_bits(fine51, nodes51, bits)
        assert set(mapping.values()) == set(fine51)
        for first, second in itertools.combinations(fine51, 2):
            assert analysis_module.lineage_distance(first, second) == analysis_module.lineage_distance(
                mapping[first], mapping[second]
            )


def test_auroc_and_stratified_auroc_use_within_stage_ties(analysis_module):
    assert analysis_module.auroc(np.array([2.0, 1.0, 1.0, 0.0]), np.array([1, 1, 0, 0])) == pytest.approx(0.875)
    assert analysis_module.auroc(np.ones(4), np.array([1, 1, 0, 0])) == pytest.approx(0.5)
    strata = [
        (np.array([2.0, 0.0, -1.0, -2.0]), np.array([1, 0, 0, 0])),
        (np.array([0.0, 1.0, 2.0, 3.0]), np.array([1, 0, 0, 0])),
    ]
    assert analysis_module.stratified_auroc(strata) == pytest.approx(0.5)
    assert analysis_module.stratified_auroc(strata) != pytest.approx(
        analysis_module.auroc(np.concatenate([scores for scores, _ in strata]), np.concatenate([labels for _, labels in strata]))
    )


def test_monte_carlo_exact_p_and_holm_are_pre_registered(analysis_module):
    assert analysis_module.monte_carlo_p(2, 9) == pytest.approx(0.3)
    assert analysis_module.exact_p([1.0, 0.5, 0.2], 1.0) == pytest.approx(1 / 3)
    assert np.allclose(analysis_module.holm_adjust([0.02, 0.03, 0.049]), [0.06, 0.06, 0.06])
    assert np.all(analysis_module.holm_adjust([0.02, 0.03, 0.049]) > 0.05)
    # Hochberg would reject all three here, while Holm's step-down rule rejects none.


def test_synthetic_positive_control_only_expanded_candidates_detects_signal(analysis_module):
    expression, contacts, lr_pairs = _directional_positive_fixture()
    result = analysis_module.analyze_identity_dataset(
        "synthetic-positive", expression, contacts, lr_pairs, B=99, seed=20261029
    )
    summary = result["summary"]
    tier_a = summary.loc[(summary["tier"] == "a") & (summary["k"] == 50), "p_value"].iat[0]
    tier_c = summary.loc[(summary["tier"] == "c") & (summary["k"] == 50), "p_value"].iat[0]
    assert tier_a >= 0.05
    assert tier_c < 0.05


def test_synthetic_lineage_symmetric_negative_control_is_invariant(analysis_module):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    result = analysis_module.analyze_identity_dataset(
        "synthetic-negative", expression, contacts, lr_pairs, B=99, seed=20261029
    )
    summary = result["summary"]
    assert summary["observed_auroc"].min() >= 0.75
    assert summary["null_std"].max() == pytest.approx(0.0)
    assert summary["p_value"].min() == pytest.approx(1.0)


def test_permutation_rng_order_and_values_are_locked(analysis_module):
    stage_specs = [
        ("Tintori 16", 16, ["Ea", "Ep"]),
        ("Cole-Yanai 15", 15, ["ABala", "ABalp"]),
        ("Cole-Yanai 28", 28, ["ABala", "ABalp", "ABara", "ABarp", "Ea", "Ep"]),
        ("Cole-Yanai 51", 51, ["ABala", "ABalp", "ABara", "ABarp", "Ea", "Ep", "MSaa", "MSap"]),
    ]
    trace = analysis_module.sample_permutation_trace(stage_specs, B=1, seed=20261029)
    assert [(row["dataset"], row["stage"], row["node"]) for row in trace] == [
        ("Tintori 16", 16, "E"),
        ("Cole-Yanai 15", 15, "ABal"),
        ("Cole-Yanai 28", 28, "ABal"),
        ("Cole-Yanai 28", 28, "ABar"),
        ("Cole-Yanai 28", 28, "ABa"),
        ("Cole-Yanai 28", 28, "E"),
        ("Cole-Yanai 51", 51, "ABal"),
        ("Cole-Yanai 51", 51, "ABar"),
        ("Cole-Yanai 51", 51, "ABa"),
        ("Cole-Yanai 51", 51, "MSa"),
        ("Cole-Yanai 51", 51, "E"),
    ]
    assert [row["value"] for row in trace] == [0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0]


def test_analysis_serialization_is_byte_deterministic(analysis_module):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    first = analysis_module.analyze_identity_dataset("synthetic", expression, contacts, lr_pairs, B=3, seed=7)
    second = analysis_module.analyze_identity_dataset("synthetic", expression, contacts, lr_pairs, B=3, seed=7)
    assert analysis_module.serialize_analysis_result(first) == analysis_module.serialize_analysis_result(second)


def test_all_output_files_are_byte_deterministic_and_hash_keys_are_relative(analysis_module, tmp_path):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    first = analysis_module.analyze_identity_dataset("synthetic", expression, contacts, lr_pairs, B=3, seed=7)
    second = analysis_module.analyze_identity_dataset("synthetic", expression, contacts, lr_pairs, B=3, seed=7)
    manifest = {"dataset": "synthetic", "stage": 0, "input_sha256": {"synthetic 0/cells.csv": "abc"}}
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    analysis_module.write_outputs(first, first_dir, manifest)
    analysis_module.write_outputs(second, second_dir, manifest)
    assert sorted(path.name for path in first_dir.iterdir()) == sorted(path.name for path in second_dir.iterdir())
    for path in first_dir.iterdir():
        assert path.read_bytes() == (second_dir / path.name).read_bytes()


def test_input_hash_keys_are_dataset_stage_relative(analysis_module, tmp_path):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    stage = _make_stage(analysis_module, "synthetic", 3, expression, contacts, lr_pairs)
    for name in ("cells.csv", "expression.csv", "lr_pairs.csv", "contacts.csv"):
        (tmp_path / name).write_text(name)
    hashes = analysis_module._input_hashes(stage, tmp_path)
    assert set(hashes) == {
        "synthetic 3/cells.csv",
        "synthetic 3/expression.csv",
        "synthetic 3/lr_pairs.csv",
        "synthetic 3/contacts.csv",
    }
    assert all(not key.startswith("/") for key in hashes)


def _make_stage(analysis_module, dataset, stage, expression, contacts, lr_pairs):
    return analysis_module._make_identity_stage_state(dataset, stage, expression, contacts, lr_pairs)


def _reference_selections(analysis_module, expression, contacts, layers, top_ks):
    known = analysis_module._normalise_contacts(contacts, expression.index)
    result = {}
    for evaluation_index, row in enumerate(known.itertuples(index=False)):
        held_out = {row.identity_a, row.identity_b}
        training = known.loc[
            ~known["identity_a"].isin(held_out) & ~known["identity_b"].isin(held_out)
        ].reset_index(drop=True)
        all_genes = sorted({gene for pair in itertools.chain.from_iterable(layers.values()) for gene in pair})
        effect = analysis_module.compute_effect_matrix(expression, training, all_genes)
        for tier in ("a", "b", "c"):
            result[(evaluation_index, tier)] = analysis_module.select_candidates(
                effect, layers[tier], max(top_ks)
            )
    return result


def test_array_hot_path_is_bitwise_equivalent_and_preserves_candidate_order(analysis_module):
    expression, contacts, _lr_pairs = _lineage_symmetric_fixture()
    lr_pairs = pd.DataFrame(
        {
            "ligand": ["z", "a", "x", "x"],
            "receptor": ["m", "b", "x", "y"],
        }
    )
    expression = expression.assign(z=np.arange(8.0), m=np.arange(8.0)[::-1], a=np.arange(8.0) * 0.0, b=np.arange(8.0) * 0.0)
    stage = _make_stage(analysis_module, "synthetic", 1, expression, contacts, lr_pairs)
    # Deliberately make tier a's file order differ from dictionary order; tier b includes x/x.
    stage.layers["a"] = [("z", "m"), ("a", "b")]
    stage.layers["b"] = [("x", "x"), ("x", "y"), ("z", "m"), ("a", "b")]
    stage.layers["c"] = list(stage.layers["b"])
    stage.candidate_indices = analysis_module._prepare_candidate_indices(stage.layers, expression.columns)
    stage.candidate_expression = expression.loc[:, list(stage.candidate_indices.genes)].to_numpy(dtype=float)

    top_ks = (10, 50, 200, 1000)
    reference_edges = analysis_module.evaluate_contact_scores(expression, contacts, stage.layers, top_ks=top_ks)
    fast_edges, selections = analysis_module._evaluate_stage_scores_fast(
        stage, stage.candidate_expression, top_ks=top_ks, return_selections=True
    )
    assert np.array_equal(reference_edges["score"].to_numpy(), fast_edges["score"].to_numpy())
    expected_selections = _reference_selections(analysis_module, expression, contacts, stage.layers, top_ks)
    for key, expected in expected_selections.items():
        actual = [stage.layers[key[1]][int(index)] for index in selections[key]]
        assert actual == expected
    for tier in ("a", "b", "c"):
        for k in top_ks:
            reference_frame = reference_edges.loc[(reference_edges["tier"] == tier) & (reference_edges["k"] == k)]
            fast_frame = fast_edges.loc[(fast_edges["tier"] == tier) & (fast_edges["k"] == k)]
            assert analysis_module._sum_2u(reference_frame["score"], reference_frame["contact"]) == analysis_module._sum_2u(
                fast_frame["score"], fast_frame["contact"]
            )
    assert (reference_edges["score"] != 0).any()
    assert reference_edges.loc[reference_edges["score"] != 0, "score"].duplicated().any()

    # The same index representation must also reject the two order-corrupting
    # implementations used in the reverse check, even when the full fixture's
    # held-out effects happen to be non-positive.
    axes = analysis_module._prepare_candidate_indices(stage.layers, expression.columns)
    effect = np.zeros((len(axes.genes), len(axes.genes)))
    effect[axes.rows["a"][0], axes.cols["a"][0]] = 2.0
    effect[axes.rows["a"][1], axes.cols["a"][1]] = 1.0
    good = analysis_module._select_candidate_indices(effect, axes, "a", 1000)
    good_pairs = [stage.layers["a"][int(index)] for index in good]

    shuffled_axes = analysis_module.CandidateIndexData(
        genes=axes.genes,
        rows={tier: values.copy() for tier, values in axes.rows.items()},
        cols={tier: values.copy() for tier, values in axes.cols.items()},
    )
    shuffled_axes.rows["a"] = shuffled_axes.rows["a"][::-1]
    shuffled = analysis_module._select_candidate_indices(effect, shuffled_axes, "a", 1000)
    assert [stage.layers["a"][int(index)] for index in shuffled] != good_pairs

    sorted_layers = dict(stage.layers)
    sorted_layers["a"] = sorted(sorted_layers["a"])
    sorted_axes = analysis_module._prepare_candidate_indices(sorted_layers, expression.columns)
    sorted_selection = analysis_module._select_candidate_indices(effect, sorted_axes, "a", 1000)
    assert [stage.layers["a"][int(index)] for index in sorted_selection] != good_pairs


def test_prepare_candidate_indices_is_cached_across_evaluations(analysis_module, monkeypatch):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    calls = []
    original = analysis_module._prepare_candidate_indices

    def wrapped(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(analysis_module, "_prepare_candidate_indices", wrapped)
    stage = _make_stage(analysis_module, "synthetic", 1, expression, contacts, lr_pairs)
    for _ in range(3):
        analysis_module._evaluate_stage_scores_fast(stage, stage.candidate_expression, top_ks=(10, 50))
    assert len(calls) == 1


def test_fast_score_uses_sequential_cumsum_not_numpy_sum(analysis_module):
    rng = np.random.default_rng(20261029)
    a, b, c, d = (rng.normal(size=8) for _ in range(4))
    expression = pd.DataFrame(
        {**{f"g{i}": [a[i], c[i]] for i in range(8)}, **{f"h{i}": [d[i], b[i]] for i in range(8)}},
        index=["A", "B"],
    )
    candidates = [(f"g{i}", f"h{i}") for i in range(8)]
    expected = analysis_module.score_identity_pairs(expression, [("A", "B")], candidates)
    axes = analysis_module._prepare_candidate_indices({"a": candidates, "b": candidates, "c": candidates}, expression.columns)
    prefix = analysis_module._score_pair_prefix(expression.to_numpy(dtype=float), 0, 1, axes.rows["a"], axes.cols["a"])
    assert np.array_equal(prefix[-1:], expected)
    contributions = expression.to_numpy()[0, axes.rows["a"]] * expression.to_numpy()[1, axes.cols["a"]]
    contributions += expression.to_numpy()[1, axes.rows["a"]] * expression.to_numpy()[0, axes.cols["a"]]
    assert np.sum(contributions) != expected[0]


def test_stratified_integer_comparison_uses_v2_u_example_and_mc_p(analysis_module):
    u_values = (90.0, 56.5, 77.0, 1807.0)
    denominators = (108, 70, 462, 3425)
    direct = sum(u_values) / sum(denominators)
    old_style = sum((u / denominator) * denominator for u, denominator in zip(u_values, denominators)) / sum(denominators)
    assert old_style < direct
    observed_sum_2u = analysis_module._sum_2u_from_stage_u(u_values)
    assert analysis_module._count_ge_sum_2u(observed_sum_2u, [observed_sum_2u]) == 1
    assert analysis_module.monte_carlo_p(1, 1) == pytest.approx(1.0)

    lower = observed_sum_2u - 1
    higher = observed_sum_2u + 1
    assert analysis_module._count_ge_sum_2u(observed_sum_2u, [lower, higher]) == 1
    assert analysis_module._count_ge_sum_2u(observed_sum_2u, [observed_sum_2u, higher]) == 2


def test_per_stage_null_contract_and_write_readback_cover_exact_and_mc(analysis_module, tmp_path):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    exact = analysis_module.analyze_identity_dataset("synthetic", expression, contacts, lr_pairs, B=99, seed=7)
    monte_carlo = analysis_module.analyze_identity_dataset("synthetic", expression, contacts, lr_pairs, B=3, seed=7)
    for result, expected_method, expected_n in [(exact, "exact", 32), (monte_carlo, "monte_carlo", 3)]:
        output_dir = tmp_path / expected_method
        analysis_module.write_outputs(result, output_dir)
        frame = pd.read_csv(output_dir / "per_stage_null.csv")
        assert {"dataset", "stage", "tier", "k", "permutation", "statistic", "group_size", "p_method", "count_ge_observed", "n_reference", "p_value"}.issubset(frame.columns)
        assert len(frame) == 3 * 4 * expected_n
        assert set(frame["p_method"]) == {expected_method}
        assert frame["p_value"].notna().all()
        assert set(frame["n_reference"]) == {expected_n}
        for row in frame.itertuples(index=False):
            assert row.p_value == pytest.approx(
                row.count_ge_observed / row.n_reference
                if expected_method == "exact"
                else (1 + row.count_ge_observed) / (1 + row.n_reference)
            )


def test_similarity_baseline_has_stratified_contract_and_readback(analysis_module, tmp_path):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    first = _make_stage(analysis_module, "synthetic-a", 1, expression, contacts, lr_pairs)
    second = _make_stage(analysis_module, "synthetic-b", 2, expression, contacts, lr_pairs)
    result = analysis_module.run_analysis([first, second], B_value=3, seed=7)
    output_dir = tmp_path / "similarity"
    analysis_module.write_outputs(result, output_dir)
    frame = pd.read_csv(output_dir / "similarity_baseline.csv")
    required = {"scope", "observed_auroc", "null_mean", "null_std", "count_ge_observed", "n_permutations", "p_method", "p_value"}
    assert required.issubset(frame.columns)
    assert set(frame["scope"]) == {"stage", "stratified"}
    summary = frame.loc[frame["scope"] == "stratified"].iloc[0]
    assert summary["p_method"] == "monte_carlo"
    assert int(summary["n_permutations"]) == 3
    assert not pd.isna(summary["p_value"])
    null_distribution = pd.read_csv(output_dir / "null_distribution.csv")
    assert "sum_2u" in null_distribution.columns
    assert pd.api.types.is_integer_dtype(null_distribution["sum_2u"])


def test_top_pair_counts_reuse_observed_selection(analysis_module):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    stage = _make_stage(analysis_module, "synthetic", 1, expression, contacts, lr_pairs)
    top_ks = (10, 50, 200, 1000)
    _edges, selections = analysis_module._evaluate_stage_scores_fast(
        stage, stage.candidate_expression, top_ks=top_ks, return_selections=True
    )
    reused = analysis_module._top_pair_counts_from_selections(stage, selections, (50, 1000))
    reference = {}
    expected = _reference_selections(analysis_module, expression, contacts, stage.layers, top_ks)
    for k in (50, 1000):
        counts = {}
        for evaluation_index in range(len(_normalise_contacts_for_test(analysis_module, contacts, expression.index))):
            for pair in expected[(evaluation_index, "c")][:k]:
                counts[pair] = counts.get(pair, 0) + 1
        reference[k] = counts
    assert reused == reference


def _normalise_contacts_for_test(analysis_module, contacts, identities):
    return analysis_module._normalise_contacts(contacts, identities)


def _small_run_stage(analysis_module):
    labels = ["Ea", "Ep", "MSaa", "MSap", "C", "P3"]
    rng = np.random.default_rng(0)
    expression = pd.DataFrame(
        {
            "x": rng.normal(size=6),
            "y": rng.normal(size=6),
        },
        index=labels,
    )
    contacts = _all_pairs(labels, [0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0])
    lr_pairs = pd.DataFrame({"ligand": ["x"], "receptor": ["y"]})
    return _make_stage(analysis_module, "synthetic-small", 1, expression, contacts, lr_pairs)


def _large_fast_stage(analysis_module):
    labels = [
        "ABalaaa", "ABalaap", "ABalapa", "ABalapp", "ABalpaa", "ABalpap", "ABalppa", "ABalppp",
        "ABaraaa", "ABaraap", "ABarapa", "ABarapp", "Caa", "Cap", "Cpa", "Cpp",
        "MSaaa", "MSaap", "MSapa", "MSapp", "MSpaa", "MSpap", "MSppa", "MSppp", "P4",
    ]
    rng = np.random.default_rng(20261029)
    base = rng.integers(0, 4, size=(len(labels), 26)).astype(float)
    expression = pd.DataFrame(
        np.repeat(base, 10, axis=1),
        index=labels,
        columns=[f"g{i:03d}" for i in range(260)],
    )
    lr_pairs = pd.DataFrame(
        {
            "ligand": [f"g{i % 6:03d}" for i in range(30)],
            "receptor": [f"g{6 + i // 6:03d}" for i in range(30)],
        }
    )
    pairs = list(itertools.combinations(range(len(labels)), 2))[:60]
    contacts = pd.DataFrame(
        {
            "identity_a": [labels[first] for first, _second in pairs],
            "identity_b": [labels[second] for _first, second in pairs],
            "contact": [int((first + second) % 3 == 0) for first, second in pairs],
        }
    )
    return _make_stage(analysis_module, "synthetic-large", 28, expression, contacts, lr_pairs)


def _permutation_sensitive_run_stage(analysis_module):
    labels = ["ABala", "ABalp", "ABara", "ABarp", "Ea", "Ep", "MSaa", "MSap"]
    rng = np.random.default_rng(11)
    expression = pd.DataFrame(
        {"x": rng.normal(size=8), "y": rng.normal(size=8)},
        index=labels,
    )
    pairs = list(itertools.combinations(range(8), 2))
    contacts = _all_pairs(labels, rng.integers(0, 2, size=len(pairs)).tolist())
    lr_pairs = pd.DataFrame({"ligand": ["x"], "receptor": ["y"]})
    return _make_stage(analysis_module, "synthetic-permutation-sensitive", 2, expression, contacts, lr_pairs)


def _assert_stage_p_values_from_output(analysis_module, result, stages):
    edges = result["edges"]
    per_stage = result["per_stage_null"]
    for stage in stages:
        key = (stage.dataset, stage.stage)
        stage_edges = edges.loc[(edges["dataset"] == stage.dataset) & (edges["stage"] == stage.stage)]
        stage_null = per_stage.loc[
            (per_stage["dataset"] == stage.dataset) & (per_stage["stage"] == stage.stage)
        ]
        for tier in "abc":
            for k in (10, 50, 200, 1000):
                frame = stage_edges.loc[(stage_edges["tier"] == tier) & (stage_edges["k"] == k)]
                observed_sum_2u = _manual_sum_2u(frame["score"], frame["contact"])
                rows = stage_null.loc[(stage_null["tier"] == tier) & (stage_null["k"] == k)]
                count = int((rows["sum_2u"] >= observed_sum_2u).sum())
                n_reference = int(rows["n_reference"].iat[0])
                method = rows["p_method"].iat[0]
                expected = count / n_reference if method == "exact" else (1 + count) / (1 + n_reference)
                assert rows["count_ge_observed"].eq(count).all()
                assert rows["p_value"].eq(expected).all()
                if method == "exact":
                    assert int(rows.loc[rows["permutation"] == 0, "sum_2u"].iat[0]) == observed_sum_2u


def _manual_sum_2u(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    comparisons = positive[:, None] - negative[None, :]
    return int(2 * np.count_nonzero(comparisons > 0) + np.count_nonzero(comparisons == 0))


def test_run_analysis_single_stage_exact_and_monte_carlo_p_values(analysis_module):
    stages = [_small_run_stage(analysis_module), _permutation_sensitive_run_stage(analysis_module)]
    result = analysis_module.run_analysis(stages, B_value=5, seed=20261029)
    _assert_stage_p_values_from_output(analysis_module, result, stages)
    per_stage = result["per_stage_null"]
    assert set(per_stage.loc[per_stage["dataset"] == "synthetic-small", "p_method"]) == {"exact"}
    assert set(per_stage.loc[per_stage["dataset"] == "synthetic-permutation-sensitive", "p_method"]) == {"monte_carlo"}
    assert set(per_stage.loc[per_stage["dataset"] == "synthetic-small", "n_reference"]) == {4}
    assert set(per_stage.loc[per_stage["dataset"] == "synthetic-permutation-sensitive", "n_reference"]) == {5}
    exact_counts = per_stage.loc[per_stage["dataset"] == "synthetic-small", "count_ge_observed"]
    assert any(0 < int(count) < 4 for count in exact_counts)


def test_run_analysis_stratified_holm_and_similarity_are_recomputed_from_all_stages(analysis_module):
    first = _small_run_stage(analysis_module)
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    second = _make_stage(analysis_module, "synthetic-large-run", 2, expression, contacts, lr_pairs)
    stages = [first, second]
    B_value = 5
    result = analysis_module.run_analysis(stages, B_value=B_value, seed=7)
    edges = result["edges"]
    summary = result["summary"]
    null_distribution = result["null_distribution"]
    for tier in "abc":
        for k in (10, 50, 200, 1000):
            observed_sum = 0
            denominators = []
            for stage in stages:
                frame = edges.loc[
                    (edges["dataset"] == stage.dataset)
                    & (edges["stage"] == stage.stage)
                    & (edges["tier"] == tier)
                    & (edges["k"] == k)
                ]
                observed_sum += _manual_sum_2u(frame["score"], frame["contact"])
                denominators.append(analysis_module._stage_denominators(frame, (k,))[(tier, k)])
            row = summary.loc[(summary["tier"] == tier) & (summary["k"] == k)].iloc[0]
            assert row["observed_auroc"] == pytest.approx(
                analysis_module._stratified_auroc_from_sum_2u(observed_sum, denominators)
            )
            null_rows = null_distribution.loc[
                (null_distribution["tier"] == tier) & (null_distribution["k"] == k)
            ]
            count = int((null_rows["sum_2u"] >= observed_sum).sum())
            assert int(row["p_count"]) == count
            assert row["p_value"] == pytest.approx((1 + count) / (B_value + 1))
    primary = summary.loc[summary["primary"], "p_value"].to_numpy()
    assert np.allclose(summary.loc[summary["primary"], "holm_p_value"], analysis_module.holm_adjust(primary))

    similarity = result["similarity_baseline"]
    observed_rows = similarity.loc[(similarity["scope"] == "stage") & (similarity["permutation"] == "observed")]
    observed_sum = 0
    denominators = []
    for stage in stages:
        observed_similarity = analysis_module._pearson_scores(stage.identity_expression, stage.contacts, stage.h_genes)
        observed_sum += _manual_sum_2u(observed_similarity["score"], observed_similarity["contact"])
        denominators.append(int((stage.contacts["contact"] == 1).sum() * (stage.contacts["contact"] == 0).sum()))
    null_rows = similarity.loc[(similarity["scope"] == "stage") & (similarity["permutation"] != "observed")]
    null_sums = null_rows.groupby("permutation", sort=True)["sum_2u"].sum()
    summary_row = similarity.loc[similarity["scope"] == "stratified"].iloc[0]
    count = int((null_sums >= observed_sum).sum())
    assert summary_row["observed_auroc"] == pytest.approx(
        analysis_module._stratified_auroc_from_sum_2u(observed_sum, denominators)
    )
    assert int(summary_row["count_ge_observed"]) == count
    assert summary_row["p_value"] == pytest.approx((1 + count) / (B_value + 1))


def test_run_analysis_stratified_comparison_uses_integer_sum_2u(analysis_module, monkeypatch):
    expression, contacts, lr_pairs = _lineage_symmetric_fixture()
    stages = [
        _make_stage(analysis_module, f"synthetic-{index}", index, expression, contacts, lr_pairs)
        for index in range(4)
    ]
    u_values = (90.0, 56.5, 77.0, 1807.0)
    denominators = (108, 70, 462, 3425)
    call_counts = {"sum": 0, "auc": 0, "den": 0, "numerator": 0}

    def _index(name):
        index = call_counts[name] % 4
        call_counts[name] += 1
        return index

    def fake_sum(_scores, _top_ks):
        index = _index("sum")
        target = int(round(2 * u_values[index]))
        return {(tier, k): (target if (tier, k) == ("a", 50) else 0) for tier in "abc" for k in (10, 50, 200, 1000)}

    def fake_auc(_scores, _top_ks):
        index = _index("auc")
        target = u_values[index] / denominators[index]
        return {(tier, k): (target if (tier, k) == ("a", 50) else 0.0) for tier in "abc" for k in (10, 50, 200, 1000)}

    def fake_den(_scores, _top_ks):
        index = _index("den")
        return {(tier, k): (denominators[index] if (tier, k) == ("a", 50) else 1) for tier in "abc" for k in (10, 50, 200, 1000)}

    def fake_numerator(_scores, _labels):
        index = _index("numerator")
        return u_values[index], denominators[index]

    monkeypatch.setattr(analysis_module, "_stage_sum_2u_by_tier", fake_sum)
    monkeypatch.setattr(analysis_module, "_stage_auc_by_tier", fake_auc)
    monkeypatch.setattr(analysis_module, "_stage_denominators", fake_den)
    monkeypatch.setattr(analysis_module, "_auroc_numerator", fake_numerator)
    result = analysis_module.run_analysis(stages, B_value=1, seed=7)
    row = result["summary"].loc[(result["summary"]["tier"] == "a") & (result["summary"]["k"] == 50)].iloc[0]
    assert int(row["p_count"]) == 1
    assert row["p_value"] == pytest.approx(1.0)


def test_large_fixture_exercises_fast_path_selection_order_scores_and_sum_2u(analysis_module):
    stage = _large_fast_stage(analysis_module)
    assert len(stage.layers["c"]) > 1000
    assert stage.candidate_expression.shape == (25, 260)
    first_index, second_index = stage.contact_first[0], stage.contact_second[0]
    held_out = (
        (stage.contact_first != first_index)
        & (stage.contact_second != first_index)
        & (stage.contact_first != second_index)
        & (stage.contact_second != second_index)
    )
    effect = analysis_module._compute_effect_array(
        stage.candidate_expression,
        stage.contact_first[held_out],
        stage.contact_second[held_out],
        stage.contact_values[held_out],
    )
    a_values = effect[stage.candidate_indices.rows["a"], stage.candidate_indices.cols["a"]]
    c_values = effect[stage.candidate_indices.rows["c"], stage.candidate_indices.cols["c"]]
    positive_c = c_values[c_values > 0]
    threshold = np.partition(positive_c, -1000)[-1000]
    assert 10 <= int(np.count_nonzero(a_values > 0)) <= 50
    assert len(positive_c) > 1000
    assert int(np.count_nonzero(positive_c == threshold)) > 1
    assert int(np.count_nonzero(positive_c > threshold)) < 1000

    values_to_compare = [stage.candidate_expression]
    mapping_one = analysis_module._random_permutation(stage.identity_expression.index, stage.nodes, np.random.default_rng(1))
    mapping_two = analysis_module._random_permutation(stage.identity_expression.index, stage.nodes, np.random.default_rng(2))
    values_to_compare.extend(
        [
            analysis_module._apply_permutation_array(stage.candidate_expression, stage.identity_expression.index, mapping_one),
            analysis_module._apply_permutation_array(stage.candidate_expression, stage.identity_expression.index, mapping_two),
        ]
    )
    for values in values_to_compare:
        fast_edges, selections = analysis_module._evaluate_stage_scores_fast(
            stage, values, top_ks=(10, 50, 200, 1000), return_selections=True
        )
        expression = pd.DataFrame(values, index=stage.identity_expression.index, columns=stage.candidate_indices.genes)
        reference_edges = analysis_module.evaluate_contact_scores(
            expression, stage.contacts, stage.layers, top_ks=(10, 50, 200, 1000)
        )
        assert np.array_equal(reference_edges["score"].to_numpy(), fast_edges["score"].to_numpy())
        expected = _reference_selections(analysis_module, expression, stage.contacts, stage.layers, (10, 50, 200, 1000))
        for key, selected in expected.items():
            assert [stage.layers[key[1]][int(index)] for index in selections[key]] == selected
        for tier in "abc":
            for k in (10, 50, 200, 1000):
                reference_frame = reference_edges.loc[(reference_edges["tier"] == tier) & (reference_edges["k"] == k)]
                fast_frame = fast_edges.loc[(fast_edges["tier"] == tier) & (fast_edges["k"] == k)]
                assert analysis_module._sum_2u(reference_frame["score"], reference_frame["contact"]) == analysis_module._sum_2u(
                    fast_frame["score"], fast_frame["contact"]
                )
