import importlib.util
import itertools
import json
import sys
from concurrent.futures import Future
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples/c_elegans/reference_probe.py"
SPEC = importlib.util.spec_from_file_location("reference_probe", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"cannot import reference probe from {MODULE_PATH}")
reference_probe = importlib.util.module_from_spec(SPEC)
sys.modules["reference_probe"] = reference_probe
SPEC.loader.exec_module(reference_probe)


def _profile(sample_id: str, **genes: float):
    return reference_probe.EmbryoProfile(sample_id, pd.Series(genes, dtype=float))


def _probe_fixture():
    q = pd.DataFrame(
        {
            "g": [2.0, 4.0, 0.0, 3.0, 1.0],
            "h": [3.0, 5.0, 1.0, 4.0, 2.0],
            "x": [0.0, 1.0, 2.0, 3.0, 4.0],
            "y": [4.0, 3.0, 2.0, 1.0, 0.0],
        },
        index=["r", "X", "Y", "A", "B"],
    )
    contacts = pd.DataFrame(
        [
            {"identity_a": "r", "identity_b": "X", "contact": 1},
            {"identity_a": "r", "identity_b": "Y", "contact": 0},
            {"identity_a": "r", "identity_b": "A", "contact": 1},
            {"identity_a": "r", "identity_b": "B", "contact": 0},
        ]
    )
    candidates = (
        reference_probe.OrderedCandidate("g", "h", 0),
        reference_probe.OrderedCandidate("h", "g", 1),
    )
    return q, contacts, candidates


def _production_fixture():
    q, contacts, candidates = _probe_fixture()
    labels = tuple(q.index)
    profiles = {
        label: q.loc[[label]].to_numpy(dtype=float) for label in labels
    }
    triples = reference_probe.build_production_training_indices(
        labels,
        contacts,
        (reference_probe.ProductionTriple("r", "X", "Y"),),
    )
    stability = tuple(
        {label: np.array([0], dtype=int) for label in labels} for _ in range(2)
    )
    return q, contacts, candidates, profiles, triples, stability


def test_tier_a_ordered_dedup():
    pairs = pd.DataFrame(
        {
            "ligand": ["nlg-1", "nrx-1", "nlg-1", "T19D12.6", "T19D12.6"],
            "receptor": ["nrx-1", "nlg-1", "nrx-1", "casy-1", "casy-1"],
        }
    )

    candidates = reference_probe.ordered_lr_candidates(pairs, ["nlg-1", "nrx-1", "T19D12.6", "casy-1"])

    assert [(item.ligand, item.receptor) for item in candidates] == [
        ("nlg-1", "nrx-1"),
        ("nrx-1", "nlg-1"),
        ("T19D12.6", "casy-1"),
    ]
    assert [item.file_order for item in candidates] == [0, 1, 3]


def test_specification_extract_is_enforced_without_reading_real_data(tmp_path, monkeypatch):
    plan_path = tmp_path / reference_probe.SPECIFICATION_PATH
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text("synthetic plan", encoding="utf-8")
    monkeypatch.setattr(reference_probe, "SPECIFICATION_EXTRACT_SHA256", reference_probe._sha256(plan_path))

    reference_probe.assert_specification_extract(tmp_path)

    monkeypatch.setattr(reference_probe, "SPECIFICATION_EXTRACT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="extract SHA-256 mismatch"):
        reference_probe.assert_specification_extract(tmp_path)


def test_permutation_moves_whole_lists():
    profiles = {
        "A": (_profile("e1", x=1.0), _profile("e2", x=2.0)),
        "B": (_profile("e3", x=3.0),),
    }

    moved = reference_probe.apply_list_permutation(profiles, {"A": "B", "B": "A"})

    assert [item.sample_id for item in moved["A"]] == ["e3"]
    assert [item.sample_id for item in moved["B"]] == ["e1", "e2"]
    assert [item.values["x"] for item in moved["B"]] == [1.0, 2.0]


def test_h_invariant_under_permutation():
    profiles = {
        "A": (_profile("e1", x=0.0, y=4.0, z1=0.0, z2=0.0), _profile("e2", x=1.0, y=3.0, z1=10.0, z2=1.0)),
        "B": (_profile("e3", x=4.0, y=0.0, z1=0.0, z2=10.0), _profile("e4", x=5.0, y=1.0, z1=1.0, z2=0.0)),
        "C": (_profile("e5", x=2.0, y=2.0, z1=5.0, z2=5.0), _profile("e6", x=3.0, y=2.0, z1=6.0, z2=4.0)),
    }
    lr_pairs = pd.DataFrame({"ligand": ["x"], "receptor": ["y"]})

    expression = reference_probe.identity_expression_from_profiles(profiles)
    truncated = reference_probe.select_h_genes(expression, lr_pairs, max_genes=1)
    complete = reference_probe.select_h_genes(expression, lr_pairs, max_genes=2000)
    assert set(complete) != set(truncated)
    assert {"x", "y"}.issubset(truncated)

    before = truncated
    after_profiles = reference_probe.apply_list_permutation(profiles, {"A": "B", "B": "A", "C": "C"})
    after = reference_probe.select_h_genes(
        reference_probe.identity_expression_from_profiles(after_profiles), lr_pairs, max_genes=1
    )

    assert after == before


def test_sigma_pooled_and_invariant():
    profiles = {
        "A": (_profile("e1", x=0.0, flat=1.0), _profile("e2", x=2.0, flat=1.0)),
        "B": (_profile("e3", x=4.0, flat=2.0), _profile("e4", x=8.0, flat=2.0)),
    }

    before = reference_probe.compute_sigma_x(profiles).set_index("gene")
    after_profiles = reference_probe.apply_list_permutation(profiles, {"A": "B", "B": "A"})
    after = reference_probe.compute_sigma_x(after_profiles).set_index("gene")

    assert before.loc["x", "sigma_x"] == np.sqrt(5.0)
    assert before.loc["flat", "within_sigma_x"] == 0.0
    assert before.loc["flat", "identity_mean_sigma_x"] == np.sqrt(0.5)
    assert before.loc["flat", "sigma_x"] == np.sqrt(0.5)
    pd.testing.assert_frame_equal(before, after)


def test_training_set_excludes_evaluated_pair():
    q, contacts, _candidates = _probe_fixture()

    effects = reference_probe.compute_training_effects(q, contacts, "r", "X", "Y")

    assert "X" not in effects.positive_labels + effects.negative_labels
    assert "Y" not in effects.positive_labels + effects.negative_labels


def test_empty_training_side_is_tie():
    q, contacts, candidates = _probe_fixture()
    contacts = contacts.loc[~contacts["identity_b"].isin(["A", "B"])]

    score = reference_probe.score_tier_a(
        q, contacts, "r", "X", "Y", candidates, m=1, effect="raw"
    )

    assert score.w == 0.5
    assert score.d == 0.0


def test_empty_candidate_set_is_tie():
    q, contacts, _candidates = _probe_fixture()

    score = reference_probe.score_tier_a(
        q, contacts, "r", "X", "Y", (), m=1, effect="raw"
    )

    assert score.w == 0.5
    assert score.d == 0.0


def test_tier_a_reading_formulas():
    q, contacts, candidates = _probe_fixture()

    ranked = reference_probe.rank_tier_a_candidates(
        q, contacts, "r", "X", "Y", candidates, effect="raw"
    )
    by_reading = {item.key: item for item in ranked}

    assert by_reading["a:0:send"].effect == 4.0
    assert by_reading["a:0:send"].contribution == 8.0
    assert by_reading["a:0:receive"].effect == 6.0
    assert by_reading["a:0:receive"].contribution == 12.0


def test_tier_a_total_order():
    q, contacts, _candidates = _probe_fixture()
    candidates = (
        reference_probe.OrderedCandidate("g", "h", 0),
        reference_probe.OrderedCandidate("h", "g", 1),
    )
    q.loc["r", "g"] = 3.0
    q.loc["r", "h"] = 3.0

    ranked = reference_probe.rank_tier_a_candidates(
        q, contacts, "r", "X", "Y", candidates, effect="raw"
    )

    assert [(item.file_order, item.reading) for item in ranked[:2]] == [(0, "send"), (0, "receive")]


def test_tier_c_matches_dedup_pair_bruteforce():
    q, contacts, _candidates = _probe_fixture()
    h_genes = ("g", "h", "x", "y")

    score = reference_probe.score_tier_c(
        q, contacts, "r", "X", "Y", h_genes, m=3, effect="raw"
    )
    brute = reference_probe.bruteforce_tier_c_selection(
        q, contacts, "r", "X", "Y", h_genes, m=3, effect="raw"
    )

    assert [item.key for item in score.selected] == [item.key for item in brute]
    diagonal_q = pd.DataFrame(
        {
            "g": [6.0726688861, 7.151638937, 1.0683546343, 5.7228918428, 1.2636862319],
            "h": [8.7933478727, 0.8387129368, 2.5548414627, 4.5529145941, 0.0510567955],
            "x": [5.1622989943, 0.5634294372, 0.4838679102, 0.0894935364, 7.9622739038],
            "y": [6.1258977578, 0.3039782643, 5.964463433, 5.1918276116, 9.1065301145],
        },
        index=["r", "X", "Y", "A", "B"],
    )
    diagonal_score = reference_probe.score_tier_c(
        diagonal_q, contacts, "r", "X", "Y", h_genes, m=1, effect="raw"
    )
    diagonal_brute = reference_probe.bruteforce_tier_c_selection(
        diagonal_q, contacts, "r", "X", "Y", h_genes, m=1, effect="raw"
    )
    assert [item.key for item in diagonal_score.selected] == [item.key for item in diagonal_brute]
    zero_reference = q.copy()
    zero_reference.loc["r", :] = 0.0
    assert reference_probe.score_tier_c(
        zero_reference, contacts, "r", "X", "Y", h_genes, m=3, effect="raw"
    ).w == 0.5


def test_tier_c_ignores_reference_scale():
    q, contacts, _candidates = _probe_fixture()
    first = reference_probe.score_tier_c(q, contacts, "r", "X", "Y", ("g", "h"), m=2, effect="raw")
    scaled = q.copy()
    scaled.loc["r"] *= 7.0
    second = reference_probe.score_tier_c(scaled, contacts, "r", "X", "Y", ("g", "h"), m=2, effect="raw")

    assert [item.key for item in first.selected] == [item.key for item in second.selected]
    assert first.w == second.w


def test_standardized_denominator():
    q, contacts, _candidates = _probe_fixture()

    effects = reference_probe.compute_training_effects(q, contacts, "r", "X", "Y")

    assert effects.denominators["h"] == np.std([4.0, 2.0], ddof=1)
    assert effects.denominators["g"] == np.std([3.0, 1.0], ddof=1)


def test_standardized_divides_contribution_both_tiers():
    q, contacts, candidates = _probe_fixture()
    raw_a = reference_probe.score_tier_a(q, contacts, "r", "X", "Y", candidates, m=1, effect="raw")
    std_a = reference_probe.score_tier_a(q, contacts, "r", "X", "Y", candidates, m=1, effect="standardized")
    raw_c = reference_probe.score_tier_c(q, contacts, "r", "X", "Y", ("g", "h"), m=1, effect="raw")
    std_c = reference_probe.score_tier_c(q, contacts, "r", "X", "Y", ("g", "h"), m=1, effect="standardized")

    assert std_a.selected[0].contribution != raw_a.selected[0].contribution
    assert std_c.selected[0].contribution != raw_c.selected[0].contribution


def test_stability_threshold():
    base = [reference_probe.RankedProbe("a", 3.0, 1.0), reference_probe.RankedProbe("b", 2.0, 2.0)]
    resampled = [["a"]] * 20 + [["a", "b"]] * 9 + [["b"]] * 21

    assert reference_probe.stable_candidate_keys(resampled, threshold=30) == {"b"}
    selected = reference_probe.select_stable_candidates(base, resampled, m=3, pi=0.6)
    assert [item.key for item in selected] == ["b"]
    assert sum(item.contribution for item in selected) == 2.0


def test_stability_resamples_permuted_lists():
    profiles = {"A": (_profile("e1", x=1.0),), "B": (_profile("e2", x=4.0), _profile("e3", x=8.0))}
    permuted = reference_probe.apply_list_permutation(profiles, {"A": "B", "B": "A"})

    resampled = reference_probe.resample_identity_expression(
        permuted, {"A": np.array([0, 1]), "B": np.array([0])}
    )

    assert resampled.loc["A", "x"] == 6.0
    assert resampled.loc["B", "x"] == 1.0


def test_null_recomputes_probe():
    q, contacts, candidates = _probe_fixture()
    observed = reference_probe.score_tier_a(q, contacts, "r", "X", "Y", candidates, m=1, effect="raw")
    permuted = q.copy()
    permuted.loc[["X", "Y"]] = permuted.loc[["Y", "X"]].to_numpy()
    recomputed = reference_probe.score_tier_a(permuted, contacts, "r", "X", "Y", candidates, m=1, effect="raw")

    assert recomputed.d != observed.d or recomputed.w != observed.w


def test_main_rng_matches_m7_consumption():
    labels = ("Aa", "Ap", "Ba", "Bp")
    stage_specs = [("synthetic", 1, labels)]

    expected = reference_probe.M7.sample_permutation_trace(stage_specs, B=3, seed=20261030)
    actual = reference_probe.sample_permutation_trace(stage_specs, B=3, seed=20261030)

    assert actual == expected


def test_per_stage_exact_enumeration():
    labels = ("Aa", "Ap", "Ba", "Bp")
    nodes = [
        reference_probe.M7.LineageNode("A", ("Aa", "Ap"), 1),
        reference_probe.M7.LineageNode("B", ("Ba", "Bp"), 1),
    ]

    mappings = reference_probe.enumerate_permutations(labels, nodes)

    assert len(mappings) == 4
    assert {tuple(mapping[label] for label in labels) for mapping in mappings}.__len__() == 4
    assert {label: label for label in labels} in mappings


def test_calibration_worlds_uniform():
    labels = ("Aa", "Ap", "Ba", "Bp", "Ca", "Cp")
    nodes = [
        reference_probe.M7.LineageNode("A", ("Aa", "Ap"), 1),
        reference_probe.M7.LineageNode("B", ("Ba", "Bp"), 1),
        reference_probe.M7.LineageNode("C", ("Ca", "Cp"), 1),
    ]
    rng = np.random.default_rng(20261032)
    identity = {label: label for label in labels}
    draws = [reference_probe.draw_random_permutation(labels, nodes, rng) for _ in range(8000)]

    assert sum(draw == identity for draw in draws) / 8000 == pytest.approx(0.125, abs=0.015)


def test_calibration_outputs_no_world_statistics():
    frames = reference_probe.calibration_output_frames(
        reference_probe.CalibrationSummary(
            detections=pd.DataFrame([{"tier": "a", "variant": "m1_raw_off", "delta": 0.0, "k": 0, "trials": 20}]),
            selected=pd.DataFrame([{"tier": "a", "variant": "m1_raw_off"}]),
            delta_zero=pd.DataFrame([{"tier": "a", "variant": "m1_raw_off", "k": 0, "trials": 20, "cp_lower": 0.0, "cp_upper": 0.1}]),
            stop_rules=pd.DataFrame([{"rule": "delta_zero", "triggered": False}]),
        )
    )

    text = "\n".join(frame.to_csv(index=False) for frame in frames.values())
    assert "world" not in text
    assert "p_value" not in text
    assert "statistic" not in text


def test_plant_on_contact_partners_only():
    profiles = {
        "r": (_profile("e1", h=0.0),),
        "x": (_profile("e1", h=1.0), _profile("e2", h=2.0)),
        "y": (_profile("e1", h=3.0),),
    }
    contacts = pd.DataFrame(
        [
            {"identity_a": "r", "identity_b": "x", "contact": 1},
            {"identity_a": "r", "identity_b": "y", "contact": 0},
        ]
    )
    event = reference_probe.PlantEvent("r", "a", "h", 1.0)
    stage = reference_probe.make_production_stage(
        labels=("r", "x", "y"),
        gene_names=("h",),
        profiles={
            label: np.asarray([[profile.values["h"]] for profile in values])
            for label, values in profiles.items()
        },
        candidates=(reference_probe.OrderedCandidate("h", "h", 0),),
        h_genes=("h",),
        reference_identities=("r",),
        sigma_x={"h": 3.0},
        contacts=contacts,
    )
    planted = reference_probe._production_apply_events(
        stage.profiles, stage.labels, stage.gene_names, stage.contact_partners,
        (event,), delta=2.0, sigma_x=stage.sigma_x,
    )

    assert planted["x"][:, 0].tolist() == [7.0, 8.0]
    assert planted["y"][:, 0].tolist() == [3.0]

    empty_stage = replace(stage, labels=("r", "s"), profiles={"r": stage.profiles["r"], "s": stage.profiles["r"]}, contact_partners={"r": (), "s": ()}, candidates=(), h_genes=())
    with pytest.raises(ValueError, match="empty tier-a ligand candidates"):
        reference_probe.plant_production_events(
            empty_stage, empty_stage.profiles, np.random.default_rng(1)
        )


def test_variant_selection_rule():
    detections = pd.DataFrame(
        [
            {"tier": "a", "variant": "m3_raw_off", "delta": 0.5, "k": 18},
            {"tier": "a", "variant": "m1_std_06", "delta": 0.5, "k": 18},
            {"tier": "a", "variant": "m1_raw_off", "delta": 0.5, "k": 18},
            {"tier": "a", "variant": "m1_raw_off", "delta": 1.0, "k": 18},
            {"tier": "a", "variant": "m3_raw_off", "delta": 1.0, "k": 18},
            {"tier": "a", "variant": "m1_std_06", "delta": 1.0, "k": 18},
        ]
    )

    selected, step = reference_probe.select_variants(detections)

    assert selected["a"] == "m1_raw_off"
    assert step["a"] == "m"


def test_stop_rules():
    assert reference_probe.CALIBRATION_SEEDS["check_world"] != reference_probe.CALIBRATION_SEEDS["world"]
    assert reference_probe.CALIBRATION_SEEDS["check_null"] != reference_probe.CALIBRATION_SEEDS["null"]
    assert reference_probe.CALIBRATION_SEEDS["check_stability"] != reference_probe.CALIBRATION_SEEDS["stability"]
    detections = pd.DataFrame(
        [
            {"tier": "a", "variant": "chosen_a", "delta": 2.0, "k": 10},
            {"tier": "c", "variant": "chosen_c", "delta": 2.0, "k": 10},
        ]
    )
    zero = pd.DataFrame(
        [
            {"tier": "a", "variant": "chosen_a", "k": 3},
            {"tier": "c", "variant": "chosen_c", "k": 2},
        ]
    )
    frame = reference_probe._stop_rule_frame(zero, detections, {"a": "chosen_a", "c": "chosen_c"})
    assert not bool(frame.loc[frame["rule"] == "overall_stop", "triggered"].iloc[0])

    zero.loc[0, "k"] = reference_probe.DELTA_ZERO_STOP_COUNT
    frame = reference_probe._stop_rule_frame(zero, detections, {"a": "chosen_a", "c": "chosen_c"})
    assert bool(frame.loc[frame["rule"] == "overall_stop", "triggered"].iloc[0])

    zero.loc[0, "k"] = 0
    detections.loc[detections["tier"] == "a", "k"] = reference_probe.DELTA_TWO_MIN_COUNT - 1
    detections.loc[detections["tier"] == "c", "k"] = reference_probe.DELTA_TWO_MIN_COUNT - 1
    frame = reference_probe._stop_rule_frame(zero, detections, {"a": "chosen_a", "c": "chosen_c"})
    assert bool(frame.loc[frame["rule"] == "overall_stop", "triggered"].iloc[0])


def test_secondary_sums():
    triple_scores = pd.DataFrame(
        [
            {"stage": 16, "triple_id": "a", "w": 1.0, "high_confidence": True},
            {"stage": 16, "triple_id": "b", "w": 0.5, "high_confidence": False},
        ]
    )
    cousin_scores = pd.DataFrame([{"w": 1.0}, {"w": 0.5}])

    result = reference_probe.secondary_sums(triple_scores, cousin_scores)

    assert result["all_triples"] == 1.5
    assert result["high_confidence"] == 1.0
    assert result["cousin"] == 1.5


def _group_stage_fixture():
    labels = ("Aa", "Ap", "Ba", "Bp", "Ca", "Cp", "Da", "Dp")
    genes = ("x", "y", "l1", "l2", "l3", "h1", "h2", "h3")
    ligand_values = {
        "Aa": (10.0, 8.0, 6.0), "Ap": (1.0, 11.0, 9.0),
        "Ba": (9.0, 8.0, 7.0), "Bp": (2.0, 10.0, 9.0),
        "Ca": (9.0, 7.0, 5.0), "Cp": (3.0, 11.0, 10.0),
        "Da": (9.0, 6.0, 4.0), "Dp": (4.0, 10.0, 8.0),
    }
    profiles = {
        label: np.asarray(
            [[0.0, 0.0, *ligand_values[label], *(float(ord(label[0]) - 64) * index for index in (1, 2, 3))]]
        )
        for label in labels
    }
    contacts = pd.DataFrame(
        [
            {"identity_a": "Aa", "identity_b": "Ap", "contact": 1},
            {"identity_a": "Aa", "identity_b": "Bp", "contact": 0},
            {"identity_a": "Aa", "identity_b": "Ca", "contact": 1},
            {"identity_a": "Aa", "identity_b": "Cp", "contact": 0},
        ]
    )
    candidates = tuple(
        reference_probe.OrderedCandidate(ligand, receptor, index)
        for index, (ligand, receptor) in enumerate(
            (("l1", "h1"), ("l2", "h2"), ("l3", "h3"))
        )
    )
    nodes = tuple(
        reference_probe.M7.LineageNode(name, (f"{name}a", f"{name}p"), 1)
        for name in ("A", "B", "C", "D")
    )
    return reference_probe.make_production_stage(
        labels=labels,
        gene_names=genes,
        profiles=profiles,
        candidates=candidates,
        h_genes=("h1", "h2", "h3"),
        reference_identities=("Aa", "Ba", "Ca", "Da"),
        sigma_x={gene: 1.0 for gene in genes},
        contacts=contacts,
        triples=(reference_probe.ProductionTriple("Aa", "Ap", "Bp"),),
        nodes=nodes,
    )


def _exact_stage_fixture(dataset, stage_number, node_count):
    node_names = tuple("ABCDEFGH"[:node_count])
    labels = tuple(
        label
        for name in node_names
        for label in (f"{name}a", f"{name}p")
    )
    genes = ("l1", "h1", "l2", "h2")
    profiles = {}
    for index, label in enumerate(labels):
        base = np.asarray(
            [index + 1.0, index + 2.0, 2.0 * index + 1.0, 2.0 * index + 2.0]
        )
        profiles[label] = np.vstack([base + 0.1 * row for row in range(2 + index % 2)])
    contacts = pd.DataFrame(
        [
            {"identity_a": "Aa", "identity_b": "Ap", "contact": 1},
            {"identity_a": "Aa", "identity_b": "Bp", "contact": 0},
        ]
    )
    candidates = (
        reference_probe.OrderedCandidate("l1", "h1", 0),
        reference_probe.OrderedCandidate("l2", "h2", 1),
    )
    nodes = tuple(
        reference_probe.M7.LineageNode(
            name, (f"{name}a", f"{name}p"), 1
        )
        for name in node_names
    )
    return reference_probe.make_production_stage(
        labels=labels,
        gene_names=genes,
        profiles=profiles,
        candidates=candidates,
        h_genes=("h1", "h2"),
        reference_identities=tuple(f"{name}a" for name in node_names),
        sigma_x={gene: 1.0 for gene in genes},
        contacts=contacts,
        triples=(reference_probe.ProductionTriple("Aa", "Ap", "Bp"),),
        nodes=nodes,
        dataset=dataset,
        stage=stage_number,
    )


def _primary_exact_stages():
    return (
        _exact_stage_fixture("Tintori 16", 16, 3),
        _exact_stage_fixture("Cole-Yanai", 15, 4),
        _exact_stage_fixture("Cole-Yanai", 28, 8),
    )


def test_selection_distribution_group_invariant():
    stage = _group_stage_fixture()
    group = reference_probe.enumerate_permutations(stage.labels, stage.nodes)

    def event_signature(start_stage, world_mappings, *, wrong_quantile=False):
        plant_rng = np.random.default_rng(reference_probe.CALIBRATION_SEEDS["plant"])
        events = []
        for world_mapping in world_mappings:
            world_profiles = reference_probe._production_apply_mapping(
                start_stage.profiles, start_stage.labels, world_mapping
            )
            world_stage = replace(start_stage, profiles=world_profiles)
            quantile_profiles = stage.profiles if wrong_quantile else None
            drawn = reference_probe.plant_production_events(
                world_stage,
                world_profiles,
                plant_rng,
                use_unflipped_quantile=wrong_quantile,
                quantile_profiles=quantile_profiles,
            )
            events.append(
                tuple(
                    (event.reference, event.tier, event.signal_gene)
                    for event in drawn["a"] + drawn["c"]
                )
            )
        return tuple(sorted(events))

    def manual_event_signature(start_stage, world_mappings):
        rng = np.random.default_rng(reference_probe.CALIBRATION_SEEDS["plant"])
        events = []
        ligands_to_receptors = {}
        for candidate in start_stage.candidates:
            if start_stage.sigma_x.get(candidate.receptor, 0.0) > 0.0:
                ligands_to_receptors.setdefault(candidate.ligand, []).append(candidate.receptor)
        ligands = sorted(ligands_to_receptors)
        c_candidates = [
            gene for gene in start_stage.h_genes if start_stage.sigma_x.get(gene, 0.0) > 0.0
        ]
        for world_mapping in world_mappings:
            world_profiles = reference_probe._production_apply_mapping(
                start_stage.profiles, start_stage.labels, world_mapping
            )
            q = reference_probe._production_q(world_profiles, start_stage.labels)
            positions = {gene: index for index, gene in enumerate(start_stage.gene_names)}
            selected = sorted(
                str(value)
                for value in rng.choice(
                    tuple(sorted(start_stage.reference_identities)),
                    size=len(start_stage.reference_identities) // 2,
                    replace=False,
                )
            )
            world_events = []
            for reference in selected:
                threshold = float(
                    np.quantile(
                        [q[start_stage.labels.index(reference), positions[gene]] for gene in ligands],
                        0.75,
                        method="linear",
                    )
                )
                eligible = [
                    gene
                    for gene in ligands
                    if q[start_stage.labels.index(reference), positions[gene]] >= threshold
                ]
                ligand = str(rng.choice(eligible))
                receptor = str(rng.choice(ligands_to_receptors[ligand]))
                world_events.append((reference, "a", receptor))
            for reference in selected:
                world_events.append((reference, "c", str(rng.choice(c_candidates))))
            events.append(tuple(world_events))
        return tuple(sorted(events))

    def evaluate(start_mapping, *, wrong_quantile=False):
        start_profiles = reference_probe._production_apply_mapping(
            stage.profiles, stage.labels, start_mapping
        )
        start_stage = replace(stage, profiles=start_profiles)
        variants = (
            reference_probe.Variant(1, "raw", None),
            reference_probe.Variant(3, "raw", None),
        )
        selections = []
        all_events = []
        for pair in world_pairs:
            worlds, _null_trace, _stability_trace = reference_probe._prepare_production_worlds(
                (start_stage,),
                W=2,
                B_cal=9,
                B_s=1,
                seeds=reference_probe.CALIBRATION_SEEDS,
                use_unflipped_quantile=wrong_quantile,
                quantile_stages=(stage,),
                world_mappings=pair,
            )
            result = reference_probe.calibrate_production(
                (start_stage,),
                W=2,
                B_cal=9,
                B_s=1,
                deltas=(0.5, 1.0),
                n_workers=1,
                variants=variants,
                prepared_worlds=worlds,
            )
            selected, _steps = reference_probe.select_variants(result.detections)
            selections.append(tuple(sorted(selected.items())))
            all_events.append(
                event_signature(start_stage, pair, wrong_quantile=wrong_quantile)
            )
        expected_events = tuple(
            manual_event_signature(start_stage, pair) for pair in world_pairs
        )
        return tuple(selections), tuple(all_events), tuple(expected_events)

    world_pairs = tuple(itertools.product(group, repeat=2))
    correct = [evaluate(mapping) for mapping in group]
    assert len({tuple(sorted(result[0])) for result in correct}) == 1
    assert len(set(correct[0][0])) > 1
    assert correct[0][1] == correct[0][2]

    wrong = [evaluate(mapping, wrong_quantile=True) for mapping in group]
    assert any(
        tuple(sorted(result[0])) != tuple(sorted(correct[index][0]))
        for index, result in enumerate(wrong)
    )


def test_tier_c_total_order():
    q, contacts, _candidates = _probe_fixture()
    q.loc["A", ["g", "h"]] = [2.0, 2.0]
    q.loc["B", ["g", "h"]] = [0.0, 0.0]

    score = reference_probe.score_tier_c(q, contacts, "r", "X", "Y", ("h", "g"), m=2, effect="raw")

    assert [item.key for item in score.selected] == ["g", "h"]


def test_stability_stream_trace_deterministic():
    profiles = {
        "A": (_profile("e1", x=1.0), _profile("e2", x=2.0)),
        "B": (_profile("e3", x=3.0),),
    }

    first = reference_probe.stability_stream_trace(
        profiles,
        evaluations=3,
        B_s=4,
        seed=20261035,
        variants=(reference_probe.Variant(1, "raw", None),),
    )
    second = reference_probe.stability_stream_trace(
        profiles,
        evaluations=3,
        B_s=4,
        seed=20261035,
        variants=(reference_probe.Variant(1, "raw", 0.6),),
    )

    assert first == second


def test_precheck_gate_blocks_formal_run(monkeypatch, tmp_path):
    monkeypatch.setattr(reference_probe, "assert_specification_extract", lambda _repo_root: None)
    monkeypatch.setattr(
        reference_probe,
        "run_precheck",
        lambda _repo_root: {
            "status": "completed",
            "extrapolation": {"S": 6 * 3600 + 1},
        },
    )
    formal_called = False

    def formal(*_args, **_kwargs):
        nonlocal formal_called
        formal_called = True
        raise AssertionError("formal calibration must not start")

    monkeypatch.setattr(reference_probe, "run_formal_calibration", formal)
    assert reference_probe.stage1_main(tmp_path) == tmp_path / "runs/reference_probe/calibration/precheck.json"
    assert not formal_called


def test_precheck_extrapolation_formula():
    result = reference_probe.precheck_extrapolation(
        t_a=0.11,
        t_c=0.22,
        t_P=99.0,
        t_prep=7.0,
        P=4,
        W=20,
        B_cal=199,
        delta_count=5,
    )
    per_evaluation = 0.03
    assert result["main_seconds"] == pytest.approx(per_evaluation * 20 * 5 * 200)
    assert result["delta_zero_seconds"] == pytest.approx(per_evaluation * 20 * 200)
    assert result["S"] == pytest.approx(per_evaluation * 20 * 6 * 200)
    assert result["gate"] == "single"
    assert result["E_P"] == pytest.approx(99.0 / 11.0 * 5 * 1200 + 2 * 20 * 7.0)


def test_precheck_gate_has_three_registered_outcomes():
    budget = 24 * 3600
    assert reference_probe.decide_precheck_gate(budget, 10**9) == "single"
    assert reference_probe.decide_precheck_gate(budget + 1, budget) == "parallel"
    assert reference_probe.decide_precheck_gate(budget + 1, budget + 1) == "stop"
    assert reference_probe.decide_precheck_gate(36000, 10**9) == "single"
    assert reference_probe.decide_precheck_gate(165458.871089938, 68945.14694847337) == "parallel"


def test_stability_indices_are_drawn_sorted_and_split():
    profiles = {
        "z": np.zeros((2, 1)),
        "a": np.zeros((3, 1)),
        "m": np.zeros((1, 1)),
    }
    actual = reference_probe._draw_production_indices(
        profiles, np.random.default_rng(20261035)
    )
    rng = np.random.default_rng(20261035)
    expected_parts = [
        rng.integers(0, len(profiles[label]), size=len(profiles[label]))
        for label in ("a", "m", "z")
    ]
    assert actual.labels == ("a", "m", "z")
    assert actual.lengths == (3, 1, 2)
    np.testing.assert_array_equal(actual.values, np.concatenate(expected_parts))
    split = actual.as_mapping()
    for label, expected in zip(("a", "m", "z"), expected_parts):
        np.testing.assert_array_equal(split[label], expected)


def test_production_trace_is_opt_in():
    stage = replace(
        _calibration_stage_fixture(),
        nodes=(reference_probe.M7.LineageNode("", ("A", "B"), 0),),
    )
    result = reference_probe.calibrate_production(
        (stage,), W=1, B_cal=1, B_s=1, deltas=(0.0,), n_workers=1
    )
    assert result.null_mapping_trace == ()
    assert result.stability_trace == ()
    traced = reference_probe.calibrate_production(
        (stage,), W=1, B_cal=1, B_s=1, deltas=(0.0,), n_workers=1,
        record_trace=True,
    )
    assert traced.null_mapping_trace
    assert traced.stability_trace


def test_formal_gate_validates_recorded_process_count(tmp_path, monkeypatch):
    plan_path = tmp_path / reference_probe.SPECIFICATION_PATH
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text("registered plan", encoding="utf-8")
    monkeypatch.setattr(reference_probe, "SPECIFICATION_EXTRACT_SHA256", reference_probe._sha256(plan_path))
    monkeypatch.setattr(
        reference_probe,
        "_git_value",
        lambda *args: "head" if args[-2:] == ("rev-parse", "HEAD") else "",
    )
    record = {
        "status": "completed",
        "specification_extract_sha256": reference_probe.SPECIFICATION_EXTRACT_SHA256,
        "gate": "single",
        "P": 3,
        "limit_seconds": 86400,
        "commit": "head",
        "dirty": False,
        "extrapolation": {
            "S": 36000.0,
            "S_hours": 25.0,
            "gate": "single",
            "limit_seconds": 86400,
        },
        "parallel": {"P": 3, "E_P_seconds": 36000.0},
    }
    output = tmp_path / "runs/reference_probe/calibration"
    output.mkdir(parents=True)
    (output / "precheck.json").write_text(json.dumps(record), encoding="utf-8")
    assert reference_probe.formal_calibration_gate(tmp_path) == ("single", 3, record)

    invalid_records = []
    invalid = json.loads(json.dumps(record))
    invalid["P"] = reference_probe.CALIBRATION_W + 1
    invalid["parallel"]["P"] = reference_probe.CALIBRATION_W + 1
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["parallel"]["P"] = 2
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["extrapolation"].pop("S")
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["parallel"].pop("E_P_seconds")
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["extrapolation"]["S"] = float("inf")
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["extrapolation"]["S"] = 90000.0
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["gate"] = "parallel"
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["extrapolation"]["gate"] = "parallel"
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["limit_seconds"] = 0
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["extrapolation"]["limit_seconds"] = 0
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["commit"] = "other-head"
    invalid_records.append(invalid)
    invalid = json.loads(json.dumps(record))
    invalid["dirty"] = True
    invalid_records.append(invalid)
    for invalid in invalid_records:
        (output / "precheck.json").write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            reference_probe.formal_calibration_gate(tmp_path)

    (output / "precheck.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(reference_probe, "_git_value", lambda *args: " M fake" if args[-2:] == ("status", "--porcelain") else "head")
    with pytest.raises(ValueError, match="dirty"):
        reference_probe.formal_calibration_gate(tmp_path)


def test_parallel_payload_has_no_expression_arrays(monkeypatch, tmp_path):
    stage = _calibration_stage_fixture()
    submitted = []

    class _Executor:
        def __init__(self, *args, **kwargs):
            self.initializer = kwargs["initializer"]
            self.initargs = kwargs["initargs"]

        def __enter__(self):
            self.initializer(*self.initargs)
            return self

        def __exit__(self, *args):
            return False

        def submit(self, function, payload):
            submitted.append(payload)
            future = Future()
            future.set_result(function(payload))
            return future

    monkeypatch.setattr(reference_probe, "ProcessPoolExecutor", _Executor)
    reference_probe.calibrate_production(
        (stage,), W=2, B_cal=1, B_s=1, deltas=(0.0,), n_workers=2,
        initializer_pid_path=tmp_path / "pids",
    )

    def walk(value):
        yield value
        if isinstance(value, dict):
            for child in value.values():
                yield from walk(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                yield from walk(child)
        elif hasattr(value, "__dict__"):
            for child in vars(value).values():
                yield from walk(child)

    for payload in submitted:
        assert not any(
            isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating)
            for value in walk(payload)
        )
        assert not any(isinstance(value, reference_probe.ProductionStage) for value in walk(payload))


def test_parallel_initializer_runs_once_per_worker(tmp_path):
    stage = _calibration_stage_fixture()
    pid_path = tmp_path / "worker-pids"
    reference_probe.calibrate_production(
        (stage,), W=2, B_cal=1, B_s=1, deltas=(0.0,), n_workers=2,
        initializer_pid_path=pid_path,
    )
    pids = [line for line in pid_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(pids) == len(set(pids))
    assert pids


def test_formal_calibration_uses_production_entry(monkeypatch, tmp_path):
    stage = _calibration_stage_fixture()
    calls = []
    variants = reference_probe.all_variants()
    rows = [
        {"tier": tier, "variant": variant.name, "delta": delta, "k": 16, "trials": 20, "detection_rate": 0.8}
        for tier in ("a", "c")
        for variant in variants
        for delta in reference_probe.CALIBRATION_DELTAS
    ]
    fake = reference_probe.ProductionCalibrationResult((), pd.DataFrame(rows), (), ())

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return fake

    monkeypatch.setattr(reference_probe, "assert_specification_extract", lambda _repo_root: None)
    monkeypatch.setattr(reference_probe, "formal_calibration_gate", lambda _repo_root: ("parallel", 3, {"gate": "parallel", "P": 3}))
    monkeypatch.setattr(reference_probe, "collect_survey", lambda _repo_root: reference_probe.Survey([stage]))
    monkeypatch.setattr(reference_probe, "assert_expected_survey", lambda _survey: None)
    monkeypatch.setattr(reference_probe, "production_stages_from_survey", lambda _survey: (stage,))
    monkeypatch.setattr(reference_probe, "calibrate_production", spy)
    monkeypatch.setattr(reference_probe, "build_calibration_manifest", lambda *args, **kwargs: {})

    reference_probe.run_formal_calibration(tmp_path)

    assert len(calls) == 2
    assert calls[0]["n_workers"] == calls[1]["n_workers"] == 3
    assert calls[0]["plant"] is True
    assert calls[0]["seeds"] == {key: reference_probe.CALIBRATION_SEEDS[key] for key in ("world", "plant", "null", "stability")}
    assert calls[1]["plant"] is False
    assert calls[1]["deltas"] == (0.0,)
    assert calls[1]["seeds"] == {
        "world": reference_probe.CALIBRATION_SEEDS["check_world"],
        "null": reference_probe.CALIBRATION_SEEDS["check_null"],
        "stability": reference_probe.CALIBRATION_SEEDS["check_stability"],
    }
    for old_name in (
        "_score_stage_evaluation",
        "_score_calibration_evaluation",
        "_calibration_counts_for_world",
        "_fast_rank_tier_a",
        "_fast_rank_tier_c",
        "_prepare_world",
        "_run_precheck_once",
        "_draw_stage_mappings",
        "_draw_stability_for_mappings",
        "sample_plant_events",
    ):
        assert old_name not in vars(reference_probe)


def test_formal_gate_runs_before_world_preparation_and_output(monkeypatch, tmp_path):
    monkeypatch.setattr(reference_probe, "assert_specification_extract", lambda _repo_root: None)
    monkeypatch.setattr(
        reference_probe,
        "formal_calibration_gate",
        lambda _repo_root: (_ for _ in ()).throw(ValueError("gate is stop")),
    )
    monkeypatch.setattr(
        reference_probe,
        "collect_survey",
        lambda _repo_root: (_ for _ in ()).throw(AssertionError("survey must not be read")),
    )
    with pytest.raises(ValueError, match="gate is stop"):
        reference_probe.run_formal_calibration(tmp_path)
    assert not (tmp_path / "runs/reference_probe/calibration").exists()


def test_main_dispatches_by_exact_flag(monkeypatch):
    calls = []
    monkeypatch.setattr(reference_probe, "assert_specification_extract", lambda *_args: calls.append("sha"))
    monkeypatch.setattr(reference_probe, "run_formal_calibration", lambda *_args: calls.append("formal") or Path("formal"))
    monkeypatch.setattr(reference_probe, "run_precheck", lambda *_args: calls.append("precheck") or {"status": "completed"})
    monkeypatch.setattr(reference_probe, "stage1_main", lambda *_args: calls.append("calibration") or Path("stage1"))
    monkeypatch.setattr(reference_probe, "collect_survey", lambda *_args: (_ for _ in ()).throw(AssertionError("survey read")))
    monkeypatch.setattr(reference_probe, "write_outputs", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("survey output")))

    for flag, expected in (
        ("--calibration-formal", "formal"),
        ("--precheck", "precheck"),
        ("--calibration", "calibration"),
    ):
        calls.clear()
        monkeypatch.setattr(reference_probe.sys, "argv", ["reference_probe.py", flag])
        reference_probe.main()
        assert calls == ["sha", expected]

    calls.clear()
    monkeypatch.setattr(reference_probe.sys, "argv", ["reference_probe.py", "--calibration-formal-extra"])
    with pytest.raises(ValueError, match="unknown or invalid"):
        reference_probe.main()
    assert calls == []

    for flags in (
        ("--precheck", "--calibration"),
        ("--precheck", "--calibration-formal"),
        ("--calibration", "--calibration-formal"),
    ):
        calls.clear()
        monkeypatch.setattr(reference_probe.sys, "argv", ["reference_probe.py", *flags])
        with pytest.raises(ValueError, match="mutually exclusive"):
            reference_probe.main()
        assert calls == []


def test_parallel_in_flight_is_bounded(monkeypatch):
    serial_stage = _group_stage_fixture()
    parallel_stage = _group_stage_fixture()
    kwargs = {
        "W": 5,
        "B_cal": 1,
        "B_s": 1,
        "deltas": (0.5,),
        "variants": (reference_probe.Variant(1, "raw", None),),
    }
    def fake_world_worker(payload):
        world, variants, deltas = payload
        counts = {
            (layer, variant.name, float(delta)): world.world_index
            for layer in ("a", "c")
            for variant in variants
            for delta in deltas
        }
        return world.world_index, counts

    monkeypatch.setattr(reference_probe, "_production_world_worker", fake_world_worker)
    expected = reference_probe.calibrate_production(
        (serial_stage,), **kwargs, n_workers=1
    )
    events = []
    in_flight = set()
    future_payload = {}
    completed = []

    original_stream = reference_probe._production_world_stream

    def wrapped_stream(*args, **kwargs):
        for item in original_stream(*args, **kwargs):
            events.append(("yield", item[0].world_index))
            yield item

    class _Executor:
        def __init__(self, *args, **kwargs):
            self.initializer = kwargs["initializer"]
            self.initargs = kwargs["initargs"]

        def __enter__(self):
            self.initializer(*self.initargs)
            return self

        def __exit__(self, *args):
            return False

        def submit(self, function, payload):
            future = Future()
            future_payload[future] = (function, payload)
            in_flight.add(future)
            events.append(("submit", payload[0].world_index, len(in_flight)))
            return future

    def fake_wait(futures, *, return_when):
        assert return_when is reference_probe.FIRST_COMPLETED
        events.append(("wait",))
        target = max(futures, key=lambda future: future_payload[future][1][0].world_index)
        function, payload = future_payload[target]
        target.set_result(function(payload))
        in_flight.discard(target)
        completed.append(payload[0].world_index)
        return {target}, set(futures) - {target}

    monkeypatch.setattr(reference_probe, "_production_world_stream", wrapped_stream)
    monkeypatch.setattr(reference_probe, "ProcessPoolExecutor", _Executor)
    monkeypatch.setattr(reference_probe, "wait", fake_wait, raising=False)
    parallel = reference_probe.calibrate_production(
        (parallel_stage,), **kwargs, n_workers=2
    )

    assert max(event[2] for event in events if event[0] == "submit") <= 2
    third_world = events.index(("yield", 2))
    first_wait = next(index for index, event in enumerate(events) if event[0] == "wait")
    assert third_world > first_wait
    assert completed != sorted(completed)
    assert parallel.world_counts == expected.world_counts
    pd.testing.assert_frame_equal(parallel.detections, expected.detections)


def test_delta_zero_streams_are_world_null_and_stability_only():
    stage = replace(
        _calibration_stage_fixture(),
        nodes=(reference_probe.M7.LineageNode("", ("A", "B"), 0),),
    )
    seeds = {
        "world": reference_probe.CALIBRATION_SEEDS["check_world"],
        "null": reference_probe.CALIBRATION_SEEDS["check_null"],
        "stability": reference_probe.CALIBRATION_SEEDS["check_stability"],
    }
    worlds, _, _ = reference_probe._prepare_production_worlds(
        (stage,), W=2, B_cal=2, B_s=3, seeds=seeds, plant=False, record_trace=True
    )
    assert all(event == {"a": (), "c": ()} for world in worlds for event in world.events)

    world_rng = np.random.default_rng(seeds["world"])
    expected_worlds = [
        reference_probe.draw_random_permutation(stage.labels, stage.nodes, world_rng)
        for _ in range(2)
    ]
    assert [world.world_mappings[0] for world in worlds] == expected_worlds

    null_rng = np.random.default_rng(seeds["null"])
    expected_null = []
    for world_index in range(2):
        expected_null.append(
            tuple(
                (
                    reference_probe.M7._random_permutation(
                        stage.labels, stage.nodes, null_rng,
                        dataset=stage.dataset, stage=stage.stage,
                        permutation=world_index * 2 + permutation,
                    ),
                )
                for permutation in range(2)
            )
        )
    assert [world.null_mappings for world in worlds] == expected_null

    stability_rng = np.random.default_rng(seeds["stability"])
    for world in worlds:
        world_profiles = reference_probe._production_apply_mapping(
            stage.profiles, stage.labels, world.world_mappings[0]
        )
        expected_evaluations = [
            (
                tuple(
                    reference_probe._draw_production_indices(
                        reference_probe._production_apply_mapping(
                            world_profiles, stage.labels, mapping[0]
                        ),
                        stability_rng,
                    )
                    for _ in range(3)
                ),
            )
            for mapping in (
                ({label: label for label in stage.labels},),
                *world.null_mappings,
            )
        ]
        for actual_evaluation, expected_evaluation in zip(
            world.stability_indices, expected_evaluations
        ):
            for actual_stage, expected_stage in zip(actual_evaluation, expected_evaluation):
                for actual, expected in zip(actual_stage, expected_stage):
                    assert actual.labels == expected.labels
                    assert actual.lengths == expected.lengths
                    np.testing.assert_array_equal(actual.values, expected.values)


def test_calibration_total_is_sum_of_w():
    q, contacts, candidates, profiles, triples, stability = _production_fixture()
    result = reference_probe.score_production_stage(
        profiles,
        gene_names=tuple(q.columns),
        training=triples,
        candidates=candidates,
        h_genes=tuple(q.columns),
        contact_partners={},
        events=(),
        delta=0.0,
        layer="a",
        stability_indices=stability,
        variants=reference_probe.all_variants(),
    )
    aggregate = result.variants["m1_raw_off"]

    assert aggregate.T == sum(aggregate.w)
    assert aggregate.T != pytest.approx(sum(aggregate.d))


def test_tier_a_contribution_axis():
    q = pd.DataFrame(
        {
            "x": [1.0, 3.0, 0.0, 2.0, 1.0],
            "y": [2.0, 4.0, 1.0, 3.0, 2.0],
            "g": [5.0, 4.0, 1.0, 3.0, 2.0],
            "h": [6.0, 5.0, 2.0, 4.0, 3.0],
        },
        index=["r", "X", "Y", "A", "B"],
    )
    contacts = pd.DataFrame(
        [
            {"identity_a": "r", "identity_b": "X", "contact": 1},
            {"identity_a": "r", "identity_b": "Y", "contact": 0},
            {"identity_a": "r", "identity_b": "A", "contact": 1},
            {"identity_a": "r", "identity_b": "B", "contact": 0},
        ]
    )
    candidates = (
        reference_probe.OrderedCandidate("g", "h", 0),
        reference_probe.OrderedCandidate("h", "g", 1),
    )
    labels = tuple(q.index)
    result = reference_probe.score_production_stage(
        {label: q.loc[[label]].to_numpy(dtype=float) for label in labels},
        gene_names=tuple(q.columns),
        training=reference_probe.build_production_training_indices(
            labels, contacts, (reference_probe.ProductionTriple("r", "X", "Y"),)
        ),
        candidates=candidates,
        h_genes=tuple(q.columns),
        contact_partners={},
        events=(),
        delta=0.0,
        layer="a",
        stability_indices=tuple({label: np.array([0]) for label in labels} for _ in range(2)),
        variants=(reference_probe.Variant(1, "raw", None),),
    )
    reference = reference_probe.rank_tier_a_candidates(
        q, contacts, "r", "X", "Y", candidates, effect="raw"
    )
    observed = result.variants["m1_raw_off"]

    assert observed.selected[0] == tuple(item.key for item in reference[:1])
    assert observed.d[0] == pytest.approx(sum(item.contribution for item in reference[:1]))


def test_stable_candidate_beyond_top10():
    labels = ("r", "X", "Y", "A", "B")
    gene_names = tuple([f"n{index:02d}" for index in range(1, 11)] + ["c"])
    q = pd.DataFrame(0.0, index=labels, columns=gene_names)
    q.loc["r", :] = 1.0
    q.loc["A", [f"n{index:02d}" for index in range(1, 11)]] = list(range(12, 2, -1))
    q.loc["A", "c"] = 2.5
    q.loc["B", :] = 0.0
    q.loc["X", :] = 1.0
    q.loc["Y", :] = 0.0
    contacts = pd.DataFrame(
        [
            {"identity_a": "r", "identity_b": "X", "contact": 1},
            {"identity_a": "r", "identity_b": "Y", "contact": 0},
            {"identity_a": "r", "identity_b": "A", "contact": 1},
            {"identity_a": "r", "identity_b": "B", "contact": 0},
        ]
    )
    profiles = {label: q.loc[[label]].to_numpy(dtype=float) for label in labels}
    training = reference_probe.build_production_training_indices(
        labels,
        contacts,
        (reference_probe.ProductionTriple("r", "X", "Y"),),
    )
    stability = tuple({label: np.array([0]) for label in labels} for _ in range(50))
    stability_expressions = []
    for index in range(50):
        shifted = q.copy()
        if index < 30:
            shifted.loc["A", "c"] = 10.0
        stability_expressions.append(
            {label: shifted.loc[[label]].to_numpy(dtype=float) for label in labels}
        )
    result = reference_probe.score_production_stage(
        profiles,
        gene_names=gene_names,
        training=training,
        candidates=(),
        h_genes=gene_names,
        contact_partners={},
        events=(),
        delta=0.0,
        layer="c",
        stability_indices=stability,
        variants=(reference_probe.Variant(10, "raw", 0.6),),
        stability_expressions=tuple(stability_expressions),
    )

    assert "c" in result.variants["m10_raw_06"].selected[0]
    positions = {gene: index for index, gene in enumerate(gene_names)}
    base_ranked = reference_probe._production_rank_c(
        q.to_numpy(dtype=float), positions, gene_names, training[0], effect="raw"
    )
    stable = reference_probe.stable_candidate_keys(
        [
            [
                item.key
                for item in reference_probe._production_rank_c(
                    reference_probe._production_q(expression, labels),
                    positions,
                    gene_names,
                    training[0],
                    effect="raw",
                )[:10]
            ]
            for expression in stability_expressions
        ],
        threshold=30,
    )
    wrong_selected = [item.key for item in base_ranked[:10] if item.key in stable]
    assert "c" not in wrong_selected


def test_plant_rng_order():
    labels = ("r1", "r2", "r3", "r4")
    gene_names = ("l1", "l2", "h1", "h2", "h3", "x")
    profiles = {
        label: np.array([[index + 1.0] * len(gene_names)])
        for index, label in enumerate(labels)
    }
    for index, label in enumerate(labels):
        profiles[label][0, 0] = float(index + 4)
        profiles[label][0, 1] = float(index + 4)
    stage = reference_probe.make_production_stage(
        labels=labels,
        gene_names=gene_names,
        profiles=profiles,
        candidates=(
            reference_probe.OrderedCandidate("l1", "h1", 0),
            reference_probe.OrderedCandidate("l1", "h2", 1),
            reference_probe.OrderedCandidate("l2", "h2", 2),
            reference_probe.OrderedCandidate("l2", "h3", 3),
        ),
        h_genes=("h1", "h2", "h3"),
        reference_identities=labels,
        sigma_x={gene: 1.0 for gene in gene_names},
    )
    seed = 20261033
    actual = reference_probe.plant_production_events(
        stage, profiles, np.random.default_rng(seed)
    )
    rng = np.random.default_rng(seed)
    selected = sorted(str(value) for value in rng.choice(labels, size=2, replace=False))
    expected = []
    for reference in selected:
        ligand = str(rng.choice(["l1", "l2"]))
        receptor = str(rng.choice({"l1": ["h1", "h2"], "l2": ["h2", "h3"]}[ligand]))
        expected.append((reference, "a", receptor))
    for reference in selected:
        expected.append((reference, "c", str(rng.choice(["h1", "h2", "h3"]))))

    actual_rows = [
        (event.reference, event.tier, event.signal_gene)
        for tier in ("a", "c")
        for event in actual[tier]
    ]
    assert actual_rows == expected


def test_production_matches_reference():
    q, contacts, candidates = _probe_fixture()
    q["const"] = np.log(4.0)
    labels = tuple(q.index)
    variants = reference_probe.all_variants()

    def compare(expression, contact_table, h_genes, layer):
        profiles = {
            label: expression.loc[[label]].to_numpy(dtype=float) for label in expression.index
        }
        training = reference_probe.build_production_training_indices(
            tuple(expression.index),
            contact_table,
            (reference_probe.ProductionTriple("r", "X", "Y"),),
        )
        stability = tuple(
            {label: np.array([0]) for label in expression.index} for _ in range(3)
        )
        production = reference_probe.score_production_stage(
            profiles,
            gene_names=tuple(expression.columns),
            training=training,
            candidates=candidates,
            h_genes=h_genes,
            contact_partners={},
            events=(),
            delta=0.0,
            layer=layer,
            stability_indices=stability,
            variants=variants,
        )
        reference_scores = {
            variant.name: (
                reference_probe.score_tier_a(
                    expression,
                    contact_table,
                    "r",
                    "X",
                    "Y",
                    candidates,
                    m=variant.m,
                    effect=variant.effect,
                )
                if layer == "a"
                else reference_probe.score_tier_c(
                    expression,
                    contact_table,
                    "r",
                    "X",
                    "Y",
                    h_genes,
                    m=variant.m,
                    effect=variant.effect,
                )
            )
            for variant in variants
        }
        for variant in variants:
            actual = production.variants[variant.name]
            expected = reference_scores[variant.name]
            assert actual.selected[0] == tuple(item.key for item in expected.selected)
            assert actual.d[0] == pytest.approx(expected.d, abs=1e-12)
            assert actual.w[0] == expected.w

    compare(q, contacts, tuple(q.columns), "a")
    compare(q[["x", "y", "g", "h", "const"]], contacts, ("x", "y", "g", "h", "const"), "a")
    compare(q, contacts, tuple(q.columns), "c")
    tie_q = q.copy()
    tie_q["h"] = tie_q["g"]
    compare(tie_q, contacts, ("h", "g", "x", "y", "const"), "c")
    zero_reference = q.copy()
    zero_reference.loc["r", :] = 0.0
    compare(zero_reference, contacts, tuple(zero_reference.columns), "c")
    no_positive = contacts.loc[contacts["identity_b"] != "A"].copy()
    compare(q, no_positive, tuple(q.columns), "a")


def test_production_matches_reference_full_fixture():
    labels = ("r", "X", "Y", *[f"P{index}" for index in range(10)], *[f"N{index}" for index in range(7)])
    columns = ("junk0", "l1", "const_ln4", "h1", "junk1", "l2", "const01", "h2", "l3", "h3", "junk2")
    rng = np.random.default_rng(20261031)
    base = rng.normal(size=(len(labels), len(columns)))
    base[:, columns.index("const_ln4")] = np.log(4.0)
    base[:, columns.index("const01")] = 0.1
    for index, label in enumerate(labels):
        base[index, columns.index("l1")] += 0.4 * index
        base[index, columns.index("h1")] += (-1.0 if label.startswith("N") else 1.0) * (index + 1)
    wide = np.empty((len(labels), len(columns) * 2), dtype=float)
    wide[:, ::2] = base
    wide[:, 1::2] = -999.0
    expression_values = wide[:, ::2]
    expression = pd.DataFrame(expression_values, index=labels, columns=columns)
    profiles = {
        label: expression_values[index : index + 1].repeat(2, axis=0)
        + rng.normal(scale=0.2, size=(2, len(columns)))
        for index, label in enumerate(labels)
    }
    for label in labels:
        profiles[label][:, columns.index("const_ln4")] = np.log(4.0)
        profiles[label][:, columns.index("const01")] = 0.1
    identity_values = np.vstack([profiles[label].mean(axis=0) for label in labels])
    expression = pd.DataFrame(identity_values, index=labels, columns=columns)
    contacts = pd.DataFrame(
        [
            {"identity_a": "r", "identity_b": label, "contact": int(label.startswith("P") or label == "X")}
            for label in labels
            if label != "r"
        ]
    )
    triples = tuple(
        reference_probe.ProductionTriple("r", first, second)
        for first, second in (("X", "Y"), ("P0", "N0"), ("P1", "N1"))
    )
    candidates = (
        reference_probe.OrderedCandidate("l1", "h1", 7),
        reference_probe.OrderedCandidate("l2", "h2", 2),
        reference_probe.OrderedCandidate("l3", "h3", 11),
    )
    training = reference_probe.build_production_training_indices(labels, contacts, triples)
    stability = tuple(
        {
            label: rng.integers(0, 2, size=2, dtype=int)
            for label in labels
        }
        for _ in range(5)
    )
    assert not np.array_equal(identity_values, np.vstack([profiles[label][0] for label in labels]))
    production = reference_probe.score_production_stage(
        profiles,
        gene_names=columns,
        training=training,
        candidates=candidates,
        h_genes=("h1", "h2", "h3", "const_ln4", "const01"),
        contact_partners={},
        events=(),
        delta=0.0,
        layer="a",
        stability_indices=stability,
        variants=reference_probe.all_variants(),
    )
    production_c = reference_probe.score_production_stage(
        profiles,
        gene_names=columns,
        training=training,
        candidates=candidates,
        h_genes=("h1", "h2", "h3", "const_ln4", "const01"),
        contact_partners={},
        events=(),
        delta=0.0,
        layer="c",
        stability_indices=stability,
        variants=reference_probe.all_variants(),
    )
    h_genes = ("h1", "h2", "h3", "const_ln4", "const01")
    for record_index, triple in enumerate(triples):
        assert len(training[record_index].positive_indices) + len(training[record_index].negative_indices) >= 17
        for genes in (tuple(gene for candidate in candidates for gene in (candidate.ligand, candidate.receptor)), h_genes):
            genes = tuple(dict.fromkeys(genes))
            positions = [columns.index(gene) for gene in genes]
            noncontiguous_source = np.empty((len(labels), len(genes) * 2), dtype=float)
            noncontiguous_source[:, ::2] = identity_values[:, positions]
            noncontiguous_source[:, 1::2] = -123.0
            for q_values in (identity_values[:, positions], noncontiguous_source[:, ::2]):
                positive, negative, expected_effects, expected_denominators = reference_probe._training_statistics(
                    expression, contacts, triple.reference, triple.contact_identity, triple.noncontact_identity, genes
                )
                actual_effects, actual_denominators = reference_probe._production_training_arrays(
                    q_values, training[record_index], range(q_values.shape[1])
                )
                assert tuple(positive) == tuple(labels[index] for index in training[record_index].positive_indices)
                assert tuple(negative) == tuple(labels[index] for index in training[record_index].negative_indices)
                assert np.array_equal(actual_effects, expected_effects.to_numpy(dtype=float))
                assert np.array_equal(actual_denominators, expected_denominators.to_numpy(dtype=float))
        for layer, result in (("a", production), ("c", production_c)):
            for variant in reference_probe.all_variants():
                if layer == "a":
                    base_ranked = reference_probe.rank_tier_a_candidates(
                        expression, contacts, triple.reference, triple.contact_identity,
                        triple.noncontact_identity, candidates, effect=variant.effect,
                    )
                    rank = reference_probe.rank_tier_a_candidates
                    rank_args = (candidates,)
                else:
                    base_ranked = reference_probe.rank_tier_c_candidates(
                        expression, contacts, triple.reference, triple.contact_identity,
                        triple.noncontact_identity, h_genes, effect=variant.effect,
                    )
                    rank = reference_probe.rank_tier_c_candidates
                    rank_args = (h_genes,)
                if variant.pi is None:
                    expected_selected = base_ranked[: variant.m]
                else:
                    resampled = []
                    for indices in stability:
                        q_star = pd.DataFrame(
                            np.vstack([profiles[label][indices[label]].mean(axis=0) for label in labels]),
                            index=labels,
                            columns=columns,
                        )
                        resampled.append(
                            rank(q_star, contacts, triple.reference, triple.contact_identity,
                                 triple.noncontact_identity, *rank_args, effect=variant.effect)
                        )
                    expected_selected = reference_probe.select_stable_candidates(
                        base_ranked,
                        [[item.key for item in ranking] for ranking in resampled],
                        m=variant.m,
                        pi=variant.pi,
                    )
                observed = result.variants[variant.name]
                assert observed.selected[record_index] == tuple(item.key for item in expected_selected), (layer, record_index, variant.name)
                expected_d = sum(item.contribution for item in expected_selected)
                assert observed.d[record_index] == expected_d
                assert observed.w[record_index] == reference_probe.d_to_w(expected_d)


def _calibration_stage_fixture():
    q, contacts, candidates = _probe_fixture()
    labels = tuple(q.index)
    profiles = {label: q.loc[[label]].to_numpy(dtype=float) for label in labels}
    return reference_probe.make_production_stage(
        labels=labels,
        gene_names=tuple(q.columns),
        profiles=profiles,
        candidates=candidates,
        h_genes=tuple(q.columns),
        reference_identities=("r",),
        sigma_x={gene: 1.0 for gene in q.columns},
        contacts=contacts,
        triples=(reference_probe.ProductionTriple("r", "X", "Y"),),
    )


def test_parallel_matches_serial(monkeypatch):
    serial_stage = _group_stage_fixture()
    parallel_stage = _group_stage_fixture()
    serial_profiles = {
        label: values.copy() for label, values in serial_stage.profiles.items()
    }
    kwargs = {
        "W": 2,
        "B_cal": 9,
        "B_s": 4,
        "deltas": (0.5,),
        "n_workers": 1,
        "variants": (reference_probe.Variant(1, "raw", None),),
    }
    serial = reference_probe.calibrate_production((serial_stage,), **kwargs)
    for label, values in serial_profiles.items():
        np.testing.assert_array_equal(serial_stage.profiles[label], values)
    parallel = reference_probe.calibrate_production(
        (parallel_stage,), **{**kwargs, "n_workers": 2}
    )

    assert serial.world_counts == parallel.world_counts
    pd.testing.assert_frame_equal(serial.detections, parallel.detections)
    monkeypatch.setattr(reference_probe.os, "cpu_count", lambda: 1)
    assert reference_probe.default_process_count(2) == 1
    monkeypatch.setattr(reference_probe.os, "cpu_count", lambda: None)
    assert reference_probe.default_process_count(2) == 1


def test_calibration_null_mapping_consumption():
    labels = ("Aa", "Ap", "Ba", "Bp")
    stage = reference_probe.make_production_stage(
        labels=labels,
        gene_names=("l", "h"),
        profiles={
            label: np.asarray([[float(index), 1.0]])
            for index, label in enumerate(labels)
        },
        candidates=(reference_probe.OrderedCandidate("l", "h", 0),),
        h_genes=("h",),
        reference_identities=("Aa", "Ba"),
        sigma_x={"l": 1.0, "h": 1.0},
        nodes=tuple(reference_probe.M7.find_flippable_nodes(labels)),
    )
    result = reference_probe.calibrate_production(
        (stage,), W=2, B_cal=3, B_s=1, deltas=(0.0,), n_workers=1,
        record_trace=True,
    )
    expected = reference_probe.M7.sample_permutation_trace(
        [("synthetic", 1, stage.labels)], B=6, seed=20261034
    )

    assert result.null_mapping_trace == tuple(expected)


def test_stability_stream_independent_of_variant():
    stage = _calibration_stage_fixture()
    off = reference_probe.calibrate_production(
        (stage,), W=1, B_cal=2, B_s=3, deltas=(0.0,), n_workers=1,
        variants=tuple(reference_probe.Variant(m, e, None) for m in (1, 3, 10) for e in ("raw", "standardized")),
        record_trace=True,
    )
    on = reference_probe.calibrate_production(
        (stage,), W=1, B_cal=2, B_s=3, deltas=(0.0,), n_workers=1,
        variants=reference_probe.all_variants(),
        record_trace=True,
    )

    assert off.stability_trace
    assert on.stability_trace
    assert off.stability_trace == on.stability_trace


def test_pi_off_skips_stability_indices_but_pi_on_reads_them(monkeypatch):
    stage = _calibration_stage_fixture()

    off_variant = reference_probe.Variant(1, "raw", None)
    on_variant = reference_probe.Variant(1, "raw", 0.6)
    real_indices = tuple(
        reference_probe.ProductionStabilityIndices(
            tuple(sorted(stage.labels)),
            tuple(1 for _label in sorted(stage.labels)),
            np.zeros(len(stage.labels), dtype=int),
        )
        for _ in range(1)
    )
    expected = reference_probe.score_production_stage(
        stage.profiles,
        gene_names=stage.gene_names,
        training=stage.training,
        candidates=stage.candidates,
        h_genes=stage.h_genes,
        contact_partners=stage.contact_partners,
        events=(),
        delta=0.0,
        layer="a",
        stability_indices=real_indices,
        variants=(off_variant,),
    )
    original_mapping = reference_probe._production_indices_mapping

    def fail_on_mapping(_indices):
        raise AssertionError("_production_indices_mapping was called")

    monkeypatch.setattr(reference_probe, "_production_indices_mapping", fail_on_mapping)
    actual = reference_probe.score_production_stage(
        stage.profiles,
        gene_names=stage.gene_names,
        training=stage.training,
        candidates=stage.candidates,
        h_genes=stage.h_genes,
        contact_partners=stage.contact_partners,
        events=(),
        delta=0.0,
        layer="a",
        stability_indices=real_indices,
        variants=(off_variant,),
    )
    assert actual == expected
    calls = []

    def record_mapping(indices):
        calls.append(indices)
        return original_mapping(indices)

    monkeypatch.setattr(reference_probe, "_production_indices_mapping", record_mapping)
    reference_probe.score_production_stage(
        stage.profiles,
        gene_names=stage.gene_names,
        training=stage.training,
        candidates=stage.candidates,
        h_genes=stage.h_genes,
        contact_partners=stage.contact_partners,
        events=(),
        delta=0.0,
        layer="a",
        stability_indices=real_indices,
        variants=(on_variant,),
    )
    assert len(calls) == 1
    assert calls[0] is real_indices[0]


@lru_cache(maxsize=1)
def _real_survey():
    return reference_probe.collect_survey(REPO_ROOT)


def test_survey_counts():
    survey = _real_survey()
    reference_probe.assert_expected_survey(survey)

    # The two registered input versions differ only in these counts.
    formal = survey.stages[0].candidate_count == 277
    tintori, cole_yanai, sigma = (277, 279, 19063) if formal else (280, 280, 19105)
    expected = [
        (9, 9, 0, 0, 1, 8, 24, tintori, 6, 0, sigma, sigma),
        (3, 1, 1, 0, 2, 4, 4, cole_yanai, 3, 0, 7549, 7549),
        (12, 10, 0, 0, 3, 8, 16, cole_yanai, 8, 0, 6350, 6350),
        (45, 36, 0, 0, 2, 24, 92, cole_yanai, 21, 0, 6958, 6958),
    ]
    for stage, expected_row in zip(survey.stages, expected):
        triples = stage.sister_triples
        assert (
            len(triples),
            int(triples["high_confidence"].sum()),
            int((triples["n_plus"] == 0).sum()),
            int((triples["n_minus"] == 0).sum()),
            int((triples["n_plus"] == 1).sum()),
            len(stage.cousin_pairs),
            len(stage.cousin_comparisons),
            stage.candidate_count,
            len(stage.reference_identities),
            stage.cross_quadruple_count,
            int((stage.sigma_x["within_sigma_x"] == 0).sum()),
            int((stage.sigma_x["sigma_x"] == 0).sum()),
        ) == expected_row

    stage28 = survey.stages[2]
    counts = stage28.identity_cells.drop_duplicates("identity")["embryo_count"].sort_values().tolist()
    assert counts == [3, 4, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6]
    assert stage28.candidate_count == cole_yanai


def test_flip_maps_form_group():
    m7 = reference_probe.M7
    for stage in reference_probe.load_stage_states(REPO_ROOT):
        labels = tuple(stage.fine_labels)
        if stage.stage in (15, 28):
            maps = m7.enumerate_sister_permutations(labels)
            map_keys = {tuple(mapping[label] for label in labels) for mapping in maps}
            identity = {label: label for label in labels}
            assert tuple(identity[label] for label in labels) in map_keys
            for mapping in maps:
                inverse_found = any(
                    all(candidate[mapping[label]] == label for label in labels)
                    for candidate in maps
                )
                assert inverse_found
            for left, right in itertools.product(maps, repeat=2):
                composed = {label: right[left[label]] for label in labels}
                assert tuple(composed[label] for label in labels) in map_keys
        else:
            nodes = m7.find_flippable_nodes(labels)
            rng = np.random.default_rng(20261030)
            for _ in range(1000):
                left = m7.permutation_from_bits(
                    labels, nodes, rng.integers(0, 2, size=len(nodes), dtype=np.int8)
                )
                right = m7.permutation_from_bits(
                    labels, nodes, rng.integers(0, 2, size=len(nodes), dtype=np.int8)
                )
                composed = {label: right[left[label]] for label in labels}
                bits = reference_probe.mapping_to_bits(labels, nodes, composed)
                assert m7.permutation_from_bits(labels, nodes, bits) == composed


def test_main_dispatches_primary_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(reference_probe, "assert_specification_extract", lambda *_args: calls.append("extract"))
    monkeypatch.setattr(reference_probe, "run_primary_precheck", lambda *_args: calls.append("precheck") or Path("precheck"))
    monkeypatch.setattr(reference_probe, "run_primary", lambda *_args: calls.append("primary") or Path("primary"))
    monkeypatch.setattr(reference_probe, "run_precheck", lambda *_args: calls.append("stage1-precheck"))
    monkeypatch.setattr(reference_probe, "stage1_main", lambda *_args: calls.append("stage1"))
    monkeypatch.setattr(reference_probe, "run_formal_calibration", lambda *_args: calls.append("formal"))
    monkeypatch.setattr(reference_probe, "collect_survey", lambda *_args: (_ for _ in ()).throw(AssertionError("survey read")))

    for flag, expected in (("--primary-precheck", "precheck"), ("--primary", "primary")):
        calls.clear()
        monkeypatch.setattr(reference_probe.sys, "argv", ["reference_probe.py", flag])
        reference_probe.main()
        assert calls == ["extract", expected]

    for flag in ("--primary-precheck-typo", "--primaryx", "--foo"):
        calls.clear()
        monkeypatch.setattr(reference_probe.sys, "argv", ["reference_probe.py", flag])
        with pytest.raises(ValueError, match="unknown or invalid"):
            reference_probe.main()
        assert calls == []

    for flags in (("--primary", "--precheck"), ("--primary-precheck", "--primary"), ("--primary", "--primary")):
        calls.clear()
        monkeypatch.setattr(reference_probe.sys, "argv", ["reference_probe.py", *flags])
        with pytest.raises(ValueError, match="mutually exclusive"):
            reference_probe.main()
        assert calls == []

    calls.clear()
    monkeypatch.setattr(reference_probe.sys, "argv", ["reference_probe.py"])
    monkeypatch.setattr(reference_probe, "assert_specification_extract", lambda *_args: calls.append("extract"))
    monkeypatch.setattr(reference_probe, "collect_survey", lambda *_args: "survey")
    monkeypatch.setattr(reference_probe, "assert_expected_survey", lambda survey: calls.append(survey))
    monkeypatch.setattr(reference_probe, "write_outputs", lambda survey, *_args, **_kwargs: calls.append("write") or Path("survey"))
    reference_probe.main()
    assert calls == ["extract", "survey", "write"]


def test_primary_counts_and_holm():
    assert reference_probe.primary_count_ge([3, 3, 2], 3) == 2
    assert reference_probe.primary_mc_p(2, 999) == pytest.approx(3 / 1000)
    assert reference_probe.holm_adjust_primary((0.025, 0.05)) == pytest.approx((0.05, 0.05))
    assert reference_probe.holm_adjust_primary((0.05, 0.05)) == pytest.approx((0.1, 0.1))
    assert reference_probe.holm_adjust_primary((0.05, 0.001)) == pytest.approx((0.05, 0.002))


def test_primary_statistics_are_integers():
    assert reference_probe.t2_from_w((1.0, 0.5, 0.0)) == (2, 1, 0)
    assert all(isinstance(value, int) for value in reference_probe.t2_from_w((1.0, 0.5, 0.0)))
    with pytest.raises(ValueError):
        reference_probe.t2_from_w((0.1 + 0.2,))


def test_primary_stream_has_identity_and_registered_consumption():
    stage = _calibration_stage_fixture()
    stream = reference_probe.primary_evaluation_stream(
        (stage,), B=2, seeds=reference_probe.PRIMARY_SEEDS
    )
    first = next(stream)
    second = next(stream)
    assert first.evaluation_index == 0
    assert first.mappings[0] == {label: label for label in stage.labels}
    assert second.evaluation_index == 1
    assert first.stability_indices
    assert second.stability_indices


def test_primary_null_stream_matches_m7_consumption_and_allows_identity():
    stage = _group_stage_fixture()
    stream = reference_probe.primary_evaluation_stream((stage,), B=2)
    first, second, third = next(stream), next(stream), next(stream)
    assert first.mappings[0] == {label: label for label in stage.labels}
    rng = np.random.default_rng(reference_probe.PRIMARY_SEEDS["null"])
    expected_second = reference_probe.M7._random_permutation(stage.labels, stage.nodes, rng)
    expected_third = reference_probe.M7._random_permutation(stage.labels, stage.nodes, rng)
    assert second.mappings[0] == expected_second
    assert third.mappings[0] == expected_third


def test_primary_exact_enumeration_identity_matches_observed_for_stable_variant():
    stages = _primary_exact_stages()
    observed = next(reference_probe.primary_evaluation_stream(stages, B=1))
    for variant in (
        reference_probe.Variant(1, "raw", None),
        reference_probe.Variant(1, "standardized", 0.6),
    ):
        variants = {"a": variant, "c": variant}
        frame, _ = reference_probe.enumerate_primary_stages(
            stages, observed, variants=variants
        )
        observed_value = reference_probe.score_primary_evaluation(
            stages, observed, variants=variants
        ).per_stage_t2["Tintori 16 16"]["a"]
        assert frame.iloc[0]["T2_a"] == observed_value
        assert frame.loc[
            (frame["dataset"] == "Tintori 16") & (frame["stage"] == 16), "T2_a"
        ].ge(observed_value).sum() >= 1
        assert frame.groupby(["dataset", "stage"]).size().to_dict() == {
            ("Tintori 16", 16): 8,
            ("Cole-Yanai", 15): 16,
            ("Cole-Yanai", 28): 256,
        }


def test_primary_exact_identity_reuses_observed_stability_indices(monkeypatch):
    stages = _primary_exact_stages()
    observed = next(reference_probe.primary_evaluation_stream(stages, B=1))
    variants = {"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)}
    identity_checks = []

    frame, _ = reference_probe.enumerate_primary_stages(stages, observed, variants=variants)
    for stage_index, (dataset, stage_number, group_size) in enumerate(
        (("Tintori 16", 16, 8), ("Cole-Yanai", 15, 16), ("Cole-Yanai", 28, 256))
    ):
        identity = frame.loc[
            (frame["dataset"] == dataset)
            & (frame["stage"] == stage_number)
            & (frame["group_index"] == 0)
        ].iloc[0]
        assert int(identity["group_index"]) == 0
        assert int(identity["T2_a"]) == reference_probe._score_primary_stage_t2(
            stages[stage_index], observed.stability_indices[stage_index], variants=variants
        )["a"]
        assert group_size > 0


def test_primary_exact_enumeration_uses_registered_rng_for_nonidentity_indices():
    stages = _primary_exact_stages()
    observed = next(reference_probe.primary_evaluation_stream(stages, B=1))
    variants = {"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)}
    frame, _ = reference_probe.enumerate_primary_stages(stages, observed, variants=variants)
    rng = np.random.default_rng(20261039)
    expected = {}
    for stage_index, stage in enumerate(stages):
        group = reference_probe.enumerate_permutations(stage.labels, stage.nodes)
        for group_index, mapping in enumerate(group):
            mapped_profiles = reference_probe._production_apply_mapping(stage.profiles, stage.labels, mapping)
            drawn = tuple(
                reference_probe._draw_production_indices(mapped_profiles, rng)
                for _ in range(reference_probe.B_S)
            )
            if group_index == 0:
                actual = observed.stability_indices[stage_index]
            else:
                actual = drawn
            if group_index < 2:
                expected[(stage.dataset, stage.stage, group_index)] = tuple(
                    int(value) for value in actual[0].values[:8]
                )
    assert frame.attrs["enumeration_stability_trace"] == [
        {
            "dataset": dataset,
            "stage": stage_number,
            "group_index": group_index,
            "values": list(values),
        }
        for (dataset, stage_number, group_index), values in expected.items()
    ]


def test_primary_exact_enumeration_asserts_identity_matches_observed(monkeypatch):
    stages = _primary_exact_stages()
    observed = next(reference_probe.primary_evaluation_stream(stages, B=1))
    variants = {"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)}
    original = reference_probe.evaluate_primary_enumeration

    def bad_results(*args, **kwargs):
        results = original(*args, **kwargs)
        return [
            replace(results[0], t2_a=results[0].t2_a + 1),
            *results[1:],
        ]

    monkeypatch.setattr(reference_probe, "evaluate_primary_enumeration", bad_results)
    with pytest.raises(ValueError, match="identity does not match observed"):
        reference_probe.enumerate_primary_stages(stages, observed, variants=variants)


def test_primary_exact_enumeration_does_not_score_full_evaluation(monkeypatch):
    stages = _primary_exact_stages()
    observed = next(reference_probe.primary_evaluation_stream(stages, B=1))
    variants = {"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)}
    monkeypatch.setattr(
        reference_probe,
        "score_primary_evaluation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("full evaluation used")),
    )
    frame, _ = reference_probe.enumerate_primary_stages(stages, observed, variants=variants)
    assert len(frame) == 8 + 16 + 256


def test_primary_exact_enumeration_uses_requested_pool_width(monkeypatch):
    stages = _primary_exact_stages()
    observed = next(reference_probe.primary_evaluation_stream(stages, B=1))
    variants = {"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)}
    original = reference_probe.evaluate_primary_enumeration
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["n_workers"])
        return original(*args, **kwargs)

    monkeypatch.setattr(reference_probe, "evaluate_primary_enumeration", spy)
    reference_probe.enumerate_primary_stages(
        stages, observed, variants=variants, n_workers=2
    )
    assert seen == [2]


def test_primary_exact_enumeration_uses_bounded_pool(monkeypatch):
    stages = _primary_exact_stages()
    observed = next(reference_probe.primary_evaluation_stream(stages, B=1))
    variants = {"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)}
    original = reference_probe._bounded_primary_map
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["n_workers"])
        return original(*args, **kwargs)

    monkeypatch.setattr(reference_probe, "_bounded_primary_map", spy)
    reference_probe.enumerate_primary_stages(
        stages, observed, variants=variants, n_workers=2
    )
    assert seen == [2]


def test_primary_exact_p_uses_count_over_group_size():
    stage = replace(_group_stage_fixture(), dataset="Tintori 16", stage=16)
    observed = reference_probe.PrimaryEvaluationResult(
        0,
        {"a": 2, "c": 2},
        {"Tintori 16 16": {"a": 2, "c": 2}},
        {}, {}, {},
    )
    enumeration = pd.DataFrame(
        {
            "dataset": ["Tintori 16"] * 16,
            "stage": [16] * 16,
            "T2_a": [2] + [1] * 15,
            "T2_c": [2] + [1] * 15,
        }
    )
    frame = reference_probe.primary_output_frames(
        reference_probe.Survey([]), (stage,), (observed,), enumeration
    )["per_stage.csv"]
    row = frame.loc[frame["tier"].eq("a")].iloc[0]
    count = int((enumeration["T2_a"] >= int(row["T2_obs"])).sum())
    assert row["p"] == pytest.approx(count / 16)


def _primary_gate_record():
    formula = reference_probe.primary_precheck_extrapolation(
        t_single=1.0, t_P=1.0, t_draw=0.0, P=1
    )
    return {
        "status": "completed",
        "specification_extract_sha256": reference_probe.SPECIFICATION_EXTRACT_SHA256,
        "P": 1,
        "parallel_rule": True,
        "t_single": 1.0,
        "t_P": 1.0,
        "t_draw": 0.0,
        "S2_seconds": formula["S2_seconds"],
        "E_P2_seconds": formula["E_P2_seconds"],
        "gate": formula["gate"],
        "limit_seconds": reference_probe.PRIMARY_BUDGET_SECONDS,
        "commit": "head",
        "dirty": False,
        "extrapolation": {
            "S2_seconds": formula["S2_seconds"],
            "E_P2_seconds": formula["E_P2_seconds"],
            "gate": formula["gate"],
            "limit_seconds": reference_probe.PRIMARY_BUDGET_SECONDS,
        },
    }


def _write_primary_gate_fixture(tmp_path, monkeypatch, record=None):
    monkeypatch.setattr(reference_probe, "assert_specification_extract", lambda *_args: None)
    monkeypatch.setattr(reference_probe, "_assert_primary_survey_anchors", lambda *_args: None)
    monkeypatch.setattr(
        reference_probe,
        "_git_value",
        lambda _root, *args: "head" if args == ("rev-parse", "HEAD") else "",
    )
    primary_dir = tmp_path / "runs/reference_probe/primary"
    primary_dir.mkdir(parents=True)
    record = _primary_gate_record() if record is None else record
    precheck = primary_dir / "precheck.json"
    precheck.write_text(json.dumps(record), encoding="utf-8")
    digest = reference_probe._sha256(precheck)
    (primary_dir / "precheck.confirmed.sha256").write_text(
        f"{digest}  precheck.json\n", encoding="utf-8"
    )
    return primary_dir


def test_primary_gate_rejects_registered_integrity_changes(tmp_path, monkeypatch):
    _write_primary_gate_fixture(tmp_path, monkeypatch)
    assert reference_probe.primary_gate(tmp_path)[:2] == ("single", 1)
    primary_dir = tmp_path / "runs/reference_probe/primary"
    record = json.loads((primary_dir / "precheck.json").read_text())
    changed = json.loads(json.dumps(record))
    changed["unrelated_record"] = "changed"
    (primary_dir / "precheck.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="confirmation hash"):
        reference_probe.primary_gate(tmp_path)
    (primary_dir / "precheck.json").write_text(json.dumps(record))
    digest = reference_probe._sha256(primary_dir / "precheck.json")
    (primary_dir / "precheck.confirmed.sha256").write_text(f"{digest}  precheck.json\n")
    for key, value in (
        ("specification_extract_sha256", "0" * 64),
        ("P", 2),
        ("parallel_rule", False),
        ("S2_seconds", 999999.0),
        ("commit", "other"),
        ("dirty", True),
    ):
        changed = json.loads(json.dumps(record))
        changed[key] = value
        (primary_dir / "precheck.json").write_text(json.dumps(changed))
        digest = reference_probe._sha256(primary_dir / "precheck.json")
        (primary_dir / "precheck.confirmed.sha256").write_text(
            f"{digest}  precheck.json\n"
        )
        with pytest.raises(ValueError):
            reference_probe.primary_gate(tmp_path)
    (primary_dir / "precheck.json").write_text(json.dumps(record))
    digest = reference_probe._sha256(primary_dir / "precheck.json")
    (primary_dir / "precheck.confirmed.sha256").write_text(f"{digest}  precheck.json\n")
    (primary_dir / "results").mkdir()
    with pytest.raises(ValueError, match="already exist"):
        reference_probe.primary_gate(tmp_path)


def test_primary_gate_compares_process_count_only_to_available_cpus(tmp_path, monkeypatch):
    record = _primary_gate_record()
    record["P"] = reference_probe.CALIBRATION_W + 1
    formula = reference_probe.primary_precheck_extrapolation(
        t_single=record["t_single"],
        t_P=record["t_P"],
        t_draw=record["t_draw"],
        P=record["P"],
    )
    record.update(
        {
            "S2_seconds": formula["S2_seconds"],
            "E_P2_seconds": formula["E_P2_seconds"],
            "gate": formula["gate"],
        }
    )
    record["extrapolation"].update(
        {
            "S2_seconds": formula["S2_seconds"],
            "E_P2_seconds": formula["E_P2_seconds"],
            "gate": formula["gate"],
        }
    )
    _write_primary_gate_fixture(tmp_path, monkeypatch, record=record)
    monkeypatch.setattr(reference_probe.os, "cpu_count", lambda: reference_probe.CALIBRATION_W + 2)
    assert reference_probe.primary_gate(tmp_path)[1] == reference_probe.CALIBRATION_W + 1


def test_primary_gate_checks_selected_and_survey_hash_anchors(tmp_path, monkeypatch):
    real_anchor_check = reference_probe._assert_primary_survey_anchors
    primary_dir = _write_primary_gate_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(reference_probe, "_assert_primary_survey_anchors", real_anchor_check)
    survey_dir = tmp_path / "runs/reference_probe/survey"
    calibration_dir = tmp_path / "runs/reference_probe/calibration"
    survey_dir.mkdir(parents=True)
    calibration_dir.mkdir(parents=True)
    input_path = tmp_path / "input.csv"
    input_path.write_text("input", encoding="utf-8")
    selected_path = calibration_dir / "selected_variants.csv"
    selected_path.write_text("tier,variant\na,m3_std_06\nc,m10_raw_off\n", encoding="utf-8")
    calibration_manifest = calibration_dir / "run_manifest.json"
    calibration_manifest.write_text("{}\n", encoding="utf-8")
    sister = survey_dir / "02_sister_triples.csv"
    sister.write_text("dataset,stage,reference,contact_identity,noncontact_identity,high_confidence\n", encoding="utf-8")
    cousin = survey_dir / "03_cousin_records.csv"
    cousin.write_text("dataset,stage,record_type,reference,contact_identity,noncontact_identity\n", encoding="utf-8")
    manifest = survey_dir / "run_manifest.json"
    manifest.write_text(json.dumps({"input_sha256": {"input.csv": reference_probe._sha256(input_path)}}), encoding="utf-8")
    monkeypatch.setattr(reference_probe, "SELECTED_VARIANTS_SHA256", reference_probe._sha256(selected_path))
    monkeypatch.setattr(reference_probe, "SURVEY_SISTER_TRIPLES_SHA256", reference_probe._sha256(sister))
    monkeypatch.setattr(reference_probe, "SURVEY_COUSIN_RECORDS_SHA256", reference_probe._sha256(cousin))
    monkeypatch.setattr(reference_probe, "_input_paths", lambda _root: [input_path])
    assert reference_probe.primary_gate(tmp_path)[:2] == ("single", 1)
    selected_path.write_text("tier,variant\na,wrong\nc,m10_raw_off\n", encoding="utf-8")
    with pytest.raises(ValueError, match="anchor hash"):
        reference_probe.primary_gate(tmp_path)
    selected_path.write_text("tier,variant\na,m3_std_06\nc,m10_raw_off\n", encoding="utf-8")
    input_path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="input hashes"):
        reference_probe.primary_gate(tmp_path)


def test_primary_refuses_existing_results_and_incomplete(tmp_path, monkeypatch):
    _write_primary_gate_fixture(tmp_path, monkeypatch)
    primary_dir = tmp_path / "runs/reference_probe/primary"
    (primary_dir / "results").mkdir()
    with pytest.raises(ValueError):
        reference_probe.primary_gate(tmp_path)
    (primary_dir / "results").rmdir()
    (primary_dir / ".results-incomplete").mkdir()
    with pytest.raises(ValueError):
        reference_probe.primary_gate(tmp_path)


def test_primary_exact_enumeration_uses_observed_identity_indices():
    stages = _primary_exact_stages()
    observed = next(reference_probe.primary_evaluation_stream(stages, B=1))
    variants = {
        "a": reference_probe.Variant(1, "raw", None),
        "c": reference_probe.Variant(1, "raw", None),
    }
    frame, _ = reference_probe.enumerate_primary_stages(
        stages, observed, variants=variants
    )
    assert len(frame) == 8 + 16 + 256
    assert frame.iloc[0]["group_index"] == 0
    assert frame.iloc[0]["T2_a"] == reference_probe._score_primary_stage_t2(
        stages[0], observed.stability_indices[0], variants=variants
    )["a"]
    assert frame.loc[
        (frame["dataset"] == "Tintori 16") & (frame["stage"] == 16), "T2_a"
    ].ge(frame.iloc[0]["T2_a"]).sum() >= 1


def test_split_readings_match_reference():
    q, contacts, candidates = _probe_fixture()
    stage = _calibration_stage_fixture()
    indices = tuple({label: np.array([0]) for label in q.index} for _ in range(2))
    for reading in ("send", "receive"):
        actual = reference_probe.score_production_stage(
            stage.profiles,
            gene_names=stage.gene_names,
            training=stage.training,
            candidates=candidates,
            h_genes=stage.h_genes,
            contact_partners={},
            events=(),
            delta=0.0,
            layer="a",
            reading=reading,
            stability_indices=indices,
            variants=(reference_probe.Variant(1, "raw", None),),
        ).variants["m1_raw_off"]
        expected = reference_probe.rank_tier_a_candidates(
            q, contacts, "r", "X", "Y", candidates, effect="raw", reading=reading
        )[:1]
        assert actual.selected[0] == tuple(item.key for item in expected)
        assert actual.d[0] == pytest.approx(sum(item.contribution for item in expected))

    edge_q = q.copy()
    edge_q.loc["r", "g"] = 1.0
    edge_q.loc["r", "h"] = 10.0
    edge_stage = reference_probe.make_production_stage(
        labels=tuple(edge_q.index),
        gene_names=tuple(edge_q.columns),
        profiles={label: edge_q.loc[[label]].to_numpy() for label in edge_q.index},
        candidates=candidates,
        h_genes=tuple(edge_q.columns),
        reference_identities=("r",),
        sigma_x={gene: 1.0 for gene in edge_q.columns},
        contacts=contacts,
        triples=(reference_probe.ProductionTriple("r", "X", "Y"),),
    )
    combined = reference_probe.rank_tier_a_candidates(
        edge_q, contacts, "r", "X", "Y", candidates, effect="raw"
    )[:1]
    send_only = reference_probe.rank_tier_a_candidates(
        edge_q, contacts, "r", "X", "Y", candidates, effect="raw", reading="send"
    )[:1]
    assert combined[0].reading == "receive"
    assert send_only[0].reading == "send"
    actual = reference_probe.score_production_stage(
        edge_stage.profiles,
        gene_names=edge_stage.gene_names,
        training=edge_stage.training,
        candidates=candidates,
        h_genes=edge_stage.h_genes,
        contact_partners={},
        events=(),
        delta=0.0,
        layer="a",
        reading="send",
        stability_indices=indices,
        variants=(reference_probe.Variant(1, "raw", None),),
    ).variants["m1_raw_off"]
    assert actual.selected[0] == (send_only[0].key,)

    multi_profiles = {
        label: np.vstack([values, values.copy()])
        for label, values in edge_stage.profiles.items()
    }
    multi_stage = replace(edge_stage, profiles=multi_profiles)
    stability_indices = tuple(
        reference_probe.ProductionStabilityIndices(
            tuple(sorted(multi_stage.labels)),
            tuple(2 for _label in sorted(multi_stage.labels)),
            np.asarray(
                [value for _label in sorted(multi_stage.labels) for value in (0, 1)],
                dtype=int,
            ),
        )
        for _ in range(2)
    )
    stable_actual = reference_probe.score_production_stage(
        multi_stage.profiles,
        gene_names=multi_stage.gene_names,
        training=multi_stage.training,
        candidates=multi_stage.candidates,
        h_genes=multi_stage.h_genes,
        contact_partners={},
        events=(),
        delta=0.0,
        layer="a",
        reading="send",
        stability_indices=stability_indices,
        variants=(reference_probe.Variant(1, "raw", 0.6),),
    ).variants["m1_raw_06"]
    base_ranked = reference_probe.rank_tier_a_candidates(
        edge_q, contacts, "r", "X", "Y", candidates, effect="raw", reading="send"
    )
    reference_resampled = []
    for indices_for_resample in stability_indices:
        index_map = indices_for_resample.as_mapping()
        q_star = pd.DataFrame(
            np.vstack([
                multi_stage.profiles[label][index_map[label]].mean(axis=0)
                for label in multi_stage.labels
            ]),
            index=multi_stage.labels,
            columns=edge_q.columns,
        )
        reference_resampled.append(
            [
                item.key
                for item in reference_probe.rank_tier_a_candidates(
                    q_star, contacts, "r", "X", "Y", candidates,
                    effect="raw", reading="send"
                )[:1]
            ]
        )
    expected_stable = reference_probe.select_stable_candidates(
        base_ranked,
        reference_resampled,
        m=1,
        pi=0.6,
    )
    assert stable_actual.selected[0] == tuple(item.key for item in expected_stable)
    assert stable_actual.d[0] == pytest.approx(sum(item.contribution for item in expected_stable))


def test_cousin_contrasts_exclude_both_evaluated_identities():
    q, contacts, candidates = _probe_fixture()
    stage = reference_probe.make_production_stage(
        labels=tuple(q.index),
        gene_names=tuple(q.columns),
        profiles={label: q.loc[[label]].to_numpy() for label in q.index},
        candidates=candidates,
        h_genes=tuple(q.columns),
        reference_identities=("r",),
        sigma_x={gene: 1.0 for gene in q.columns},
        contacts=contacts,
        triples=(reference_probe.ProductionTriple("r", "X", "Y"),),
        cousin_triples=(reference_probe.ProductionTriple("r", "A", "B"),),
        sister_high_confidence=(True,),
    )
    cousin = stage.cousin_training[0]
    assert 3 not in cousin.positive_indices + cousin.negative_indices
    assert 4 not in cousin.positive_indices + cousin.negative_indices
    assert set((cousin.reference_index, cousin.contact_index, cousin.noncontact_index)) == {0, 3, 4}


def test_reproducibility_counts_reference_cells_not_triples():
    stage = _calibration_stage_fixture()
    stage = replace(
        stage,
        training=reference_probe.build_production_training_indices(
            stage.labels,
            pd.DataFrame(
                [
                    {"identity_a": "r", "identity_b": "X", "contact": 1},
                    {"identity_a": "r", "identity_b": "Y", "contact": 0},
                    {"identity_a": "r", "identity_b": "A", "contact": 1},
                    {"identity_a": "r", "identity_b": "B", "contact": 0},
                ]
            ),
            (reference_probe.ProductionTriple("r", "X", "Y"),) * 2,
        ),
        sister_high_confidence=(True, True),
    )
    observed = next(reference_probe.primary_evaluation_stream((stage,), B=1))
    result = reference_probe.score_primary_evaluation(
        (stage,), observed,
        variants={"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)},
    )
    assert result.reproducibility[("synthetic 1", "a")] == 1


def test_primary_parallel_matches_single():
    stage = _group_stage_fixture()
    variants = {"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)}
    def fake_worker(payload):
        evaluation, _variants = payload
        value = evaluation.evaluation_index
        return reference_probe.PrimaryEvaluationResult(
            value,
            {"a": value, "c": value},
            {"synthetic 1": {"a": value, "c": value}},
            {}, {}, {},
        )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(reference_probe, "_primary_worker", fake_worker)
    serial_inputs = reference_probe.primary_evaluation_stream((stage,), B=3)
    serial = reference_probe.evaluate_primary((stage,), serial_inputs, variants=variants, n_workers=1)
    pending_payloads = {}
    max_pending = 0

    class FakeExecutor:
        def __init__(self, *args, **kwargs):
            self.initializer = kwargs["initializer"]
            self.initargs = kwargs["initargs"]

        def __enter__(self):
            self.initializer(*self.initargs)
            return self

        def __exit__(self, *args):
            return False

        def submit(self, function, payload):
            nonlocal max_pending
            future = Future()
            pending_payloads[future] = (function, payload)
            max_pending = max(max_pending, len(pending_payloads))
            return future

    def fake_wait(futures, *, return_when):
        assert return_when is reference_probe.FIRST_COMPLETED
        target = max(futures, key=lambda future: pending_payloads[future][1][0].evaluation_index)
        function, payload = pending_payloads[target]
        target.set_result(function(payload))
        pending_payloads.pop(target)
        return {target}, set(futures) - {target}

    monkeypatch.setattr(reference_probe, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(reference_probe, "wait", fake_wait)
    parallel_inputs = reference_probe.primary_evaluation_stream((stage,), B=3)
    parallel = reference_probe.evaluate_primary((stage,), parallel_inputs, variants=variants, n_workers=2)
    monkeypatch.undo()
    assert serial == parallel
    assert max_pending <= 2


def test_primary_end_to_end_spawn_matches_serial_and_manifest_fields(tmp_path, monkeypatch):
    stages = _primary_exact_stages()
    original_b = reference_probe.PRIMARY_B
    original_bs = reference_probe.B_S
    monkeypatch.setattr(reference_probe, "PRIMARY_B", 2)
    monkeypatch.setattr(reference_probe, "B_S", 2)
    variants = {
        "a": reference_probe.Variant(3, "standardized", 0.6),
        "c": reference_probe.Variant(10, "raw", None),
    }
    monkeypatch.setattr(reference_probe, "_selected_primary_variant_objects", lambda: variants)
    monkeypatch.setattr(reference_probe, "collect_survey", lambda _root: reference_probe.Survey([]))
    monkeypatch.setattr(reference_probe, "assert_expected_survey", lambda _survey: None)
    monkeypatch.setattr(reference_probe, "_assert_primary_survey_units", lambda *_args: None)
    monkeypatch.setattr(reference_probe, "production_stages_from_survey", lambda _survey: stages)
    monkeypatch.setattr(reference_probe, "copy_m8_comparison", lambda _root, destination: destination.write_bytes(b"m8"))
    monkeypatch.setattr(reference_probe, "_input_paths", lambda _root: [])
    monkeypatch.setattr(reference_probe, "_git_value", lambda _root, *args: "head" if args == ("rev-parse", "HEAD") else "")

    def prepare_manifest_inputs(root):
        for relative in (
            reference_probe.SPECIFICATION_PATH,
        ):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(relative), encoding="utf-8")
        anchor_paths = {
            "selected_variants": root / "runs/reference_probe/calibration/selected_variants.csv",
            "calibration_manifest": root / "runs/reference_probe/calibration/run_manifest.json",
            "survey_manifest": root / "runs/reference_probe/survey/run_manifest.json",
            "survey_sister": root / "runs/reference_probe/survey/02_sister_triples.csv",
            "survey_cousin": root / "runs/reference_probe/survey/03_cousin_records.csv",
        }
        for path in anchor_paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(path.name), encoding="utf-8")
        return anchor_paths

    def run(root, process_count):
        anchor_paths = prepare_manifest_inputs(root)
        monkeypatch.setattr(reference_probe, "_primary_anchor_paths", lambda _root: anchor_paths)
        monkeypatch.setattr(reference_probe, "primary_gate", lambda _root: ("single", process_count, {"status": "completed"}))
        primary = root / "runs/reference_probe/primary"
        primary.mkdir(parents=True)
        (primary / "precheck.confirmed.sha256").write_text("confirmation\n")
        return reference_probe.run_primary(root)

    serial_root = tmp_path / "serial"
    parallel_root = tmp_path / "parallel"

    serial_results = run(serial_root, 1)
    parallel_results = run(parallel_root, 2)
    csv_names = {
        "primary.csv", "per_stage.csv", "secondary.csv", "reproducibility.csv",
        "triples.csv", "null_distribution.csv", "enumeration.csv", "m8_comparison.csv",
    }
    assert {path.name for path in serial_results.iterdir() if path.suffix == ".csv"} == csv_names
    assert {path.name for path in parallel_results.iterdir() if path.suffix == ".csv"} == csv_names
    for name in sorted(csv_names):
        assert (serial_results / name).read_bytes() == (parallel_results / name).read_bytes()
    serial_manifest = json.loads((serial_results / "run_manifest.json").read_text())
    parallel_manifest = json.loads((parallel_results / "run_manifest.json").read_text())
    assert serial_manifest["P"] == 1
    assert parallel_manifest["P"] == 2
    for manifest in (serial_manifest, parallel_manifest):
        assert manifest["gate"] == "single"
        assert manifest["seeds"] == reference_probe.PRIMARY_SEEDS
        assert manifest["B"] == 2
        assert manifest["B_s"] == 2
        assert manifest["stream_traces"]["enumeration_stability"]
        assert all("values" in item for item in manifest["stream_traces"]["enumeration_stability"])
        assert len(manifest["stream_traces"]["enumeration_stability"][0]["values"]) == 8
    assert serial_manifest["output_sha256"] == parallel_manifest["output_sha256"]


def test_primary_precheck_formula_and_no_observed_evaluation(tmp_path, monkeypatch):
    result = reference_probe.primary_precheck_extrapolation(
        t_single=10.0, t_P=20.0, t_draw=0.5, P=2
    )
    assert result["S2_seconds"] == pytest.approx(1280.0)
    assert result["E_P2_seconds"] == pytest.approx(20.0 / 10.0 * 640 + 1280 * 0.5)
    stage = _group_stage_fixture()
    primary_dir = tmp_path / "runs/reference_probe/primary"
    monkeypatch.setattr(reference_probe, "_primary_precheck_start", lambda _root: primary_dir)
    monkeypatch.setattr(reference_probe, "collect_survey", lambda _root: reference_probe.Survey([]))
    monkeypatch.setattr(reference_probe, "assert_expected_survey", lambda _survey: None)
    monkeypatch.setattr(reference_probe, "production_stages_from_survey", lambda _survey: (stage,))
    monkeypatch.setattr(reference_probe, "default_process_count", lambda _W: 1)
    monkeypatch.setattr(reference_probe, "_git_value", lambda _root, *args: "head" if args == ("rev-parse", "HEAD") else "")
    inputs = [reference_probe.PrimaryEvaluationInput(1, ({label: label for label in stage.labels},), ((),))]
    monkeypatch.setattr(reference_probe, "_draw_primary_batch", lambda _stages, _count: (tuple(inputs), 0.0))
    calls = []
    original_score = reference_probe.score_primary_evaluation

    def score_spy(_stages, evaluation, *, variants, include_details=False):
        calls.append((evaluation.evaluation_index, variants))
        return original_score(
            _stages,
            evaluation,
            variants=variants,
            include_details=include_details,
        )

    monkeypatch.setattr(reference_probe, "score_primary_evaluation", score_spy)
    reference_probe.run_primary_precheck(tmp_path)
    assert [index for index, _variants in calls] == [1, 1]
    assert all(
        variants == reference_probe._selected_primary_variant_objects()
        for _index, variants in calls
    )
    record = json.loads((primary_dir / "precheck.json").read_text())
    assert record["status"] == "completed"
    assert "T" not in json.dumps(record)


def test_primary_precheck_timing_does_not_use_layer_only_worker(monkeypatch, tmp_path):
    stage = _calibration_stage_fixture()
    primary_dir = tmp_path / "runs/reference_probe/primary"
    monkeypatch.setattr(reference_probe, "_primary_precheck_start", lambda _root: primary_dir)
    monkeypatch.setattr(reference_probe, "collect_survey", lambda _root: reference_probe.Survey([]))
    monkeypatch.setattr(reference_probe, "assert_expected_survey", lambda _survey: None)
    monkeypatch.setattr(reference_probe, "production_stages_from_survey", lambda _survey: (stage,))
    monkeypatch.setattr(reference_probe, "default_process_count", lambda _W: 1)
    monkeypatch.setattr(reference_probe, "_git_value", lambda _root, *args: "head" if args == ("rev-parse", "HEAD") else "")
    inputs = [reference_probe.PrimaryEvaluationInput(1, ({label: label for label in stage.labels},), ((),))]
    monkeypatch.setattr(reference_probe, "_draw_primary_batch", lambda _stages, _count: (tuple(inputs), 0.0))
    assert not hasattr(reference_probe, "_score_primary_layer")
    calls = []
    original_score = reference_probe.score_primary_evaluation

    def score_spy(_stages, evaluation, *, variants, include_details=False):
        calls.append(variants)
        return original_score(
            _stages,
            evaluation,
            variants=variants,
            include_details=include_details,
        )

    monkeypatch.setattr(reference_probe, "score_primary_evaluation", score_spy)
    reference_probe.run_primary_precheck(tmp_path)
    assert calls
    assert all(
        variants == reference_probe._selected_primary_variant_objects()
        for variants in calls
    )


def test_primary_precheck_parallel_rule_false_uses_literal_single_gate(monkeypatch):
    monkeypatch.setattr(reference_probe, "PRIMARY_PARALLEL_ENABLED", False)
    result = reference_probe.primary_precheck_extrapolation(
        t_single=100.0, t_P=1.0, t_draw=0.0, P=2
    )
    assert result["S2_seconds"] > reference_probe.PRIMARY_BUDGET_SECONDS
    assert result["E_P2_seconds"] <= reference_probe.PRIMARY_BUDGET_SECONDS
    assert result["gate"] == "stop"


def test_primary_precheck_refuses_confirmed_or_existing_results(tmp_path, monkeypatch):
    primary_dir = tmp_path / "runs/reference_probe/primary"
    primary_dir.mkdir(parents=True)
    monkeypatch.setattr(reference_probe, "assert_specification_extract", lambda *_args: None)
    monkeypatch.setattr(reference_probe, "_assert_primary_survey_anchors", lambda *_args: None)
    (primary_dir / "precheck.confirmed.sha256").write_text("confirmed", encoding="utf-8")
    with pytest.raises(ValueError, match="confirmed"):
        reference_probe._primary_precheck_start(tmp_path)
    (primary_dir / "precheck.confirmed.sha256").unlink()
    (primary_dir / "results").mkdir()
    with pytest.raises(ValueError, match="already exist"):
        reference_probe._primary_precheck_start(tmp_path)


def test_primary_outputs_are_atomic(tmp_path, monkeypatch):
    stage = _calibration_stage_fixture()
    fake_result = reference_probe.PrimaryEvaluationResult(
        0,
        {"a": 0, "c": 0},
        {"synthetic 1": {"a": 0, "c": 0}},
        {},
        {},
        {},
    )
    evaluation = next(reference_probe.primary_evaluation_stream((stage,), B=1))
    monkeypatch.setattr(reference_probe, "primary_gate", lambda _root: ("single", 1, {}))
    monkeypatch.setattr(reference_probe, "collect_survey", lambda _root: reference_probe.Survey([stage]))
    monkeypatch.setattr(reference_probe, "assert_expected_survey", lambda _survey: None)
    monkeypatch.setattr(reference_probe, "_assert_primary_survey_units", lambda *_args: None)
    monkeypatch.setattr(reference_probe, "_assert_primary_exact_identity_rows", lambda *_args: None)
    monkeypatch.setattr(reference_probe, "production_stages_from_survey", lambda _survey: (stage,))
    monkeypatch.setattr(reference_probe, "primary_evaluation_stream", lambda *_args, **_kwargs: iter((evaluation,)))
    monkeypatch.setattr(reference_probe, "score_primary_evaluation", lambda *_args, **_kwargs: fake_result)
    monkeypatch.setattr(reference_probe, "evaluate_primary", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(reference_probe, "enumerate_primary_stages", lambda *_args, **_kwargs: (pd.DataFrame(), {}))
    monkeypatch.setattr(reference_probe, "copy_m8_comparison", lambda _root, destination: destination.write_bytes(b"m8"))
    frames = {
        name: pd.DataFrame({"value": [1]})
        for name in (
            "primary.csv", "per_stage.csv", "secondary.csv", "reproducibility.csv",
            "triples.csv", "null_distribution.csv", "enumeration.csv",
        )
    }
    monkeypatch.setattr(reference_probe, "primary_output_frames", lambda *_args: frames)
    monkeypatch.setattr(reference_probe, "build_primary_manifest", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(reference_probe, "primary_output_frames", lambda *_args: (_ for _ in ()).throw(RuntimeError("injected")))
    with pytest.raises(RuntimeError, match="injected"):
        reference_probe.run_primary(tmp_path)
    assert not (tmp_path / "runs/reference_probe/primary/results").exists()

    other = tmp_path / "other"
    primary = other / "runs/reference_probe/primary"
    primary.mkdir(parents=True)
    (primary / "precheck.confirmed.sha256").write_text("confirmation\n")
    monkeypatch.setattr(reference_probe, "primary_output_frames", lambda *_args: frames)
    output = reference_probe.run_primary(other)
    assert output.is_dir()
    assert set(path.name for path in output.iterdir()) == set(frames) | {"m8_comparison.csv", "run_manifest.json"}


def test_run_primary_rejects_mismatched_exact_identity_rows(tmp_path, monkeypatch):
    stages = _primary_exact_stages()
    variants = {
        "a": reference_probe.Variant(1, "raw", None),
        "c": reference_probe.Variant(1, "raw", None),
    }
    observed = reference_probe.PrimaryEvaluationResult(
        0,
        {"a": 10, "c": 11},
        {
            "Tintori 16 16": {"a": 1, "c": 2},
            "Cole-Yanai 15": {"a": 3, "c": 4},
            "Cole-Yanai 28": {"a": 5, "c": 6},
        },
        {}, {}, {},
    )
    bad_enumeration = pd.DataFrame(
        [
            {"dataset": stage.dataset, "stage": stage.stage, "group_index": 0, "bits": "[]", "T2_a": 0, "T2_c": 0}
            for stage in stages
        ]
    )
    monkeypatch.setattr(reference_probe, "primary_gate", lambda _root: ("single", 1, {}))
    monkeypatch.setattr(reference_probe, "collect_survey", lambda _root: reference_probe.Survey([]))
    monkeypatch.setattr(reference_probe, "assert_expected_survey", lambda _survey: None)
    monkeypatch.setattr(reference_probe, "_assert_primary_survey_units", lambda *_args: None)
    monkeypatch.setattr(reference_probe, "production_stages_from_survey", lambda _survey: stages)
    monkeypatch.setattr(reference_probe, "_selected_primary_variant_objects", lambda: variants)
    monkeypatch.setattr(reference_probe, "PRIMARY_B", 0)
    monkeypatch.setattr(reference_probe, "score_primary_evaluation", lambda *_args, **_kwargs: observed)
    monkeypatch.setattr(reference_probe, "enumerate_primary_stages", lambda *_args, **_kwargs: (bad_enumeration, {}))
    monkeypatch.setattr(reference_probe, "primary_output_frames", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("output reached")))
    with pytest.raises(ValueError, match="identity T2"):
        reference_probe.run_primary(tmp_path)


def test_primary_output_frames_use_registered_columns():
    stage = _calibration_stage_fixture()
    variants = {"a": reference_probe.Variant(1, "raw", None), "c": reference_probe.Variant(1, "raw", None)}
    stream = reference_probe.primary_evaluation_stream((stage,), B=1)
    observed_input = next(stream)
    observed = reference_probe.score_primary_evaluation(
        (stage,), observed_input, variants=variants, include_details=True
    )
    null = reference_probe.score_primary_evaluation(
        (stage,), next(stream), variants=variants
    )
    frames = reference_probe.primary_output_frames(
        reference_probe.Survey([]), (stage,), (observed, null), pd.DataFrame()
    )
    assert list(frames["primary.csv"].columns) == [
        "tier", "variant", "T2_obs", "n_units", "count_ge", "n_permutations", "p", "holm_p", "passed"
    ]
    assert "T2_a" in frames["null_distribution.csv"]
    assert "scale" in frames["secondary.csv"]
    assert all(name.startswith("T2_") for name in frames["null_distribution.csv"].columns if name.startswith("T2_"))


def test_primary_output_holm_uses_only_primary_p_values():
    observed = reference_probe.PrimaryEvaluationResult(
        0,
        {"a": 2, "c": 1},
        {"synthetic 1": {"a": 2, "c": 1}},
        {("high_confidence", "a"): 2, ("high_confidence", "c"): 1},
        {},
        {},
    )
    null = reference_probe.PrimaryEvaluationResult(
        1,
        {"a": 1, "c": 0},
        {"synthetic 1": {"a": 1, "c": 0}},
        {("high_confidence", "a"): 0, ("high_confidence", "c"): 0},
        {},
        {},
    )
    frames = reference_probe.primary_output_frames(
        reference_probe.Survey([]), (), (observed, null), pd.DataFrame()
    )
    primary = frames["primary.csv"].set_index("tier")
    secondary = frames["secondary.csv"].set_index(["statistic", "tier"])
    assert primary.loc["a", "holm_p"] == pytest.approx(1.0)
    assert primary.loc["c", "holm_p"] == pytest.approx(1.0)
    assert secondary.loc[("high_confidence", "a"), "p"] == pytest.approx(0.5)


def test_m8_comparison_is_copied_without_recomputation(tmp_path):
    destination = tmp_path / "m8_comparison.csv"
    reference_probe.copy_m8_comparison(REPO_ROOT, destination)
    assert destination.read_bytes() == (REPO_ROOT / reference_probe.M8_SISTER_TRIPLES_PATH).read_bytes()

    old_hash = reference_probe.M8_SISTER_TRIPLES_SHA256
    try:
        reference_probe.M8_SISTER_TRIPLES_SHA256 = "0" * 64
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            reference_probe.copy_m8_comparison(REPO_ROOT, tmp_path / "bad.csv")
    finally:
        reference_probe.M8_SISTER_TRIPLES_SHA256 = old_hash


def test_primary_counts_survey_units():
    survey = _real_survey()
    reference_probe._assert_primary_survey_units(REPO_ROOT, survey)
    broken = survey.stages[0].sister_triples.copy()
    broken.loc[0, "reference"] = "not-a-reference"
    broken_stage = replace(survey.stages[0], sister_triples=broken)
    broken_survey = reference_probe.Survey([broken_stage, *survey.stages[1:]])
    with pytest.raises(ValueError, match="sister units"):
        reference_probe._assert_primary_survey_units(REPO_ROOT, broken_survey)

    broken_cousin = survey.stages[0].cousin_comparisons.copy()
    broken_cousin.loc[0, "reference"] = "not-a-reference"
    broken_stage = replace(survey.stages[0], cousin_comparisons=broken_cousin)
    with pytest.raises(ValueError, match="cousin units"):
        reference_probe._assert_primary_survey_units(
            REPO_ROOT, reference_probe.Survey([broken_stage, *survey.stages[1:]])
        )

    broken_high = survey.stages[0].sister_triples.copy()
    broken_high.loc[0, "high_confidence"] = not bool(broken_high.loc[0, "high_confidence"])
    broken_stage = replace(survey.stages[0], sister_triples=broken_high)
    with pytest.raises(ValueError, match="sister units"):
        reference_probe._assert_primary_survey_units(
            REPO_ROOT, reference_probe.Survey([broken_stage, *survey.stages[1:]])
        )
