from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


MODULE_PATH = Path(__file__).parents[1] / "examples" / "c_elegans" / "lr_contact_information_frames.py"


@pytest.fixture
def analysis_module():
    if not MODULE_PATH.exists():
        raise AssertionError(f"M8 analysis has not been added: {MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("lr_contact_information_frames", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot load M8 analysis: {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contacts(labels, values):
    pairs = list(itertools.combinations(labels, 2))
    return pd.DataFrame(
        {
            "identity_a": [first for first, _second in pairs],
            "identity_b": [second for _first, second in pairs],
            "contact": values,
            "source": ["synthetic"] * len(pairs),
        }
    )


def _synthetic_inputs():
    labels = ["Ea", "Ep", "MSaa", "MSap", "C", "P3"]
    expression = pd.DataFrame(
        np.arange(24.0).reshape(6, 4),
        index=labels,
        columns=["x", "y", "z", "w"],
    )
    pairs = list(itertools.combinations(labels, 2))
    old = _contacts(labels, [int(index % 2 == 0) for index in range(len(pairs))])
    new = _contacts(labels, [int(index % 3 == 0) for index in range(len(pairs))])
    lr_pairs = pd.DataFrame({"ligand": ["x", "z"], "receptor": ["y", "w"]})
    return expression, old, new, lr_pairs


def test_replacing_contacts_clears_and_rebuilds_all_contact_arrays(analysis_module):
    expression, old_contacts, new_contacts, lr_pairs = _synthetic_inputs()
    old_state = analysis_module._M7._make_identity_stage_state("synthetic", 1, expression, old_contacts, lr_pairs)
    replaced = analysis_module.replace_stage_contacts(old_state, new_contacts)
    expected = analysis_module._M7._normalise_contacts(new_contacts, expression.index)
    assert replaced.contacts.equals(expected)
    assert replaced.contact_first is not None
    assert replaced.contact_second is not None
    assert replaced.contact_values is not None
    assert len(replaced.contact_first) == len(expected)
    assert len(replaced.contact_second) == len(expected)
    assert len(replaced.contact_values) == len(expected)
    positions = {label: index for index, label in enumerate(expression.index)}
    assert replaced.contact_first.tolist() == [positions[row.identity_a] for row in expected.itertuples()]
    assert replaced.contact_second.tolist() == [positions[row.identity_b] for row in expected.itertuples()]
    assert replaced.contact_values.tolist() == expected["contact"].tolist()


def test_replacement_is_equivalent_to_direct_new_contact_construction(analysis_module):
    expression, old_contacts, new_contacts, lr_pairs = _synthetic_inputs()
    old_state = analysis_module._M7._make_identity_stage_state("synthetic", 1, expression, old_contacts, lr_pairs)
    replaced = analysis_module.replace_stage_contacts(old_state, new_contacts)
    direct = analysis_module._M7._make_identity_stage_state("synthetic", 1, expression, new_contacts, lr_pairs)
    replacement_result = analysis_module.run_analysis([replaced], B_value=3, seed=20261029)
    direct_result = analysis_module.run_analysis([direct], B_value=3, seed=20261029)
    assert analysis_module._M7.serialize_analysis_result(replacement_result) == analysis_module._M7.serialize_analysis_result(direct_result)


def test_new_contact_scale_is_checked_against_all_registered_columns(analysis_module):
    expression, _old_contacts, new_contacts, lr_pairs = _synthetic_inputs()
    state = analysis_module._M7._make_identity_stage_state("synthetic", 1, expression, new_contacts, lr_pairs)
    with pytest.raises(AssertionError, match="scale mismatch"):
        analysis_module.validate_stage_scale(
            state,
            {"fine_identities": 6, "labelled_pairs": 99, "contact_one": 1, "sister_triples": 0, "min_training": [1, 1], "n1_times_n0": 1},
        )


def test_run_analysis_does_not_read_old_or_new_csv_files(analysis_module, monkeypatch):
    expression, old_contacts, new_contacts, lr_pairs = _synthetic_inputs()
    state = analysis_module.replace_stage_contacts(
        analysis_module._M7._make_identity_stage_state("synthetic", 1, expression, old_contacts, lr_pairs),
        new_contacts,
    )
    calls = []
    original = analysis_module.pd.read_csv

    def wrapped(path, *args, **kwargs):
        calls.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(analysis_module.pd, "read_csv", wrapped)
    analysis_module.run_analysis([state], B_value=1, seed=20261029)
    assert calls == []


def test_manifest_records_extract_commit_dirty_and_input_hashes(analysis_module):
    repo_root = Path(__file__).parents[1]
    manifest = analysis_module.build_run_manifest(repo_root, [], elapsed_seconds=1.25)
    assert manifest["specification_extract_sha256"] == analysis_module._M7.SPECIFICATION_EXTRACT_SHA256
    assert manifest["commit"] == analysis_module._M7._git_value("rev-parse", "HEAD")
    assert isinstance(manifest["dirty"], bool)
    assert manifest["cshaper_sha256sums_sha256"] == "b1976d6cebc287cf612cba4cba4d9d862acc2fef666a1fd5a3b292ff538e2251"
    assert set(manifest["new_contacts_sha256"]) == {"Tintori 16 16", "Cole-Yanai 15", "Cole-Yanai 28", "Cole-Yanai 51"}


def test_real_stage_loading_uses_new_contacts_and_registered_scales(analysis_module):
    stages = analysis_module.load_stage_states(Path(__file__).parents[1])
    assert [_stage_key(stage, analysis_module) for stage in stages] == [
        "Tintori 16 16",
        "Cole-Yanai 15",
        "Cole-Yanai 28",
        "Cole-Yanai 51",
    ]
    assert [len(stage.contacts) for stage in stages] == [28, 21, 66, 300]


def test_output_includes_m7_comparison_table(analysis_module, tmp_path):
    expression, _old_contacts, new_contacts, lr_pairs = _synthetic_inputs()
    stage = analysis_module._M7._make_identity_stage_state("synthetic", 1, expression, new_contacts, lr_pairs)
    result = analysis_module.run_analysis([stage], B_value=1, seed=20261029)
    output_dir = tmp_path / "output"
    analysis_module.write_outputs(result, output_dir, {"synthetic": True})
    comparison = pd.read_csv(output_dir / "m7_comparison.csv")
    assert comparison.columns.tolist() == [
        "tier", "k", "m7_observed_auroc", "m7_null_mean", "m7_p_value",
        "m8_observed_auroc", "m8_null_mean", "m8_p_value",
    ]
    assert len(comparison) == 12


def _stage_key(stage, analysis_module):
    return analysis_module._stage_key(stage)
