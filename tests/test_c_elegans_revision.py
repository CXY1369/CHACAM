"""Smoke tests for the revision entry points using local synthetic fixtures."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from chacam.synthetic import make_synthetic, write_synthetic


SCRIPTS = Path(__file__).resolve().parents[1] / "examples" / "c_elegans" / "revision"


def test_tintori_stage1_example_keeps_group_capacity(tmp_path):
    data = make_synthetic(seed=17, n_samples=3)
    write_synthetic(data, tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "inputs": {
                    "expression": "expression.csv",
                    "cells": "cells.csv",
                    "lr_pairs": "lr_pairs.csv",
                    "contacts": "contacts.csv",
                    "expression_scale": "counts",
                },
                "reference": {
                    "mode": "train_markers_zscore",
                    "n_markers": 4,
                    "clip": 10,
                },
                "attention": {"normalization": "softmax", "temperature": 1.0},
                "assignment": {"mode": "unique", "solver": "optimal"},
                "cci": {"transform": "none", "lr_selection": "train_topk"},
                "ambiguity_groups": [
                    {
                        "name": "Ax",
                        "candidates": ["A1", "A2"],
                        "references": ["R1", "R2"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "stage1"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_tintori_stage1.py"),
            "--config",
            str(config),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    predictions = pd.read_csv(output_dir / "stage1_predictions.csv")
    assert set(predictions["cell_id"]) == set(data.cells["cell_id"])
    assert (predictions["observed_label"] == predictions["stage1_label"]).all()
    assert predictions.loc[predictions["stage1_label"].eq("Ax")].groupby(
        "sample_id"
    ).size().tolist() == [2, 2, 2]
    assert "Embryos: 3" in result.stdout
    assert "Fine label agreement: 24/24" in result.stdout
    assert "Group label agreement: 6/6" in result.stdout
    assert {path.name for path in output_dir.iterdir()} == {"stage1_predictions.csv"}


def test_a9_bootstrap_cli_and_refuses_existing_directory(tmp_path):
    archive = tmp_path / "runs" / "pseudo_ambiguity"
    archive.mkdir(parents=True)
    (archive / "per_embryo.csv").write_text(
        "dataset,mode,stage,resolved,correct\n"
        "Cole-Yanai,oracle,15,2,1\n"
        "Cole-Yanai,oracle,15,0,0\n"
        "Cole-Yanai,oracle,28,2,1\n"
        "Cole-Yanai,strict,28,2,0\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "a9"
    command = [
        sys.executable,
        str(SCRIPTS / "a9_masked_pair_interval.py"),
        "--repo-root",
        str(tmp_path),
        "--output-dir",
        str(output_dir),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    summary = output_dir / "summary.txt"
    expected = summary.read_text(encoding="utf-8")
    assert result.stdout == expected
    assert "observed: 0.5000 (2/4)" in expected
    assert "interval 0.500-0.500" in expected

    retry = subprocess.run(command, check=False, capture_output=True, text=True)
    assert retry.returncode == 2
    assert "refusing to overwrite" in retry.stderr
    assert summary.read_text(encoding="utf-8") == expected


def _d10_frame(rows):
    columns = ["fold", "cell_id", "stage1_label", "final_label", "status", "unresolved_reason"]
    return pd.DataFrame(rows, columns=columns)


def test_d10_comparison_rejects_truncated_baseline():
    import pytest

    sys.path.insert(0, str(SCRIPTS))
    from d10_no_p4_sensitivity import compare_predictions

    new = _d10_frame(
        [
            ["r1", "c1", "ABprx", "ABpra", "resolved", ""],
            ["r1", "c2", "MSa", "MSa", "assigned", ""],
        ]
    )
    with pytest.raises(ValueError, match="key sets differ"):
        compare_predictions(new.iloc[:1], new)
    stage1_changed = new.copy()
    stage1_changed.loc[1, "stage1_label"] = "MSp"
    with pytest.raises(ValueError, match="stage-1 labels differ"):
        compare_predictions(new, stage1_changed)
    reason_changed = new.copy()
    reason_changed.loc[0, "unresolved_reason"] = "unresolved_tie"
    abpr, changed, outside = compare_predictions(new, reason_changed)
    assert len(abpr) == 1 and len(changed) == 1 and len(outside) == 0


def test_a3_base_list_status_distinguishes_match_types():
    sys.path.insert(0, str(SCRIPTS))
    from a3_build_s1 import base_list_status

    base = pd.DataFrame(
        {
            "Ligand_WB": ["WBGene1", "WBGene3", "WBGene5"],
            "Receptor_WB": ["WBGene2", "WBGene4", "WBGene6"],
            "Ligand_symbol": ["lag-2", "apx-1", "unc-6"],
            "Receptor_symbol": ["glp-1", "lin-12", "unc-40"],
        }
    )
    status = base_list_status(base)
    assert status("WBGene1", "WBGene2", "lag-2", "glp-1") == "yes"
    assert status("WBGene9", "WBGene4", "apx-1", "lin-12") == "yes (gene symbol; WormBase ID differs)"
    assert status("WBGene6", "WBGene5", "unc-40", "unc-6") == "yes (reversed orientation)"
    assert status("WBGene7", "WBGene8", "new-1", "new-2") == "no (added in this study)"


def test_two_stage_example_reports_missing_inputs(tmp_path):
    config = tmp_path / "examples/c_elegans/config_m10_t16.yaml"
    config.parent.mkdir(parents=True)
    config.write_text((SCRIPTS.parent / "config_m10_t16.yaml").read_text())
    result = subprocess.run(
        [
            sys.executable, SCRIPTS / "run_tintori_two_stage.py",
            "--repo-root", tmp_path, "--output-dir", tmp_path / "out",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "MANIFEST.md" in result.stderr
    assert not (tmp_path / "out").exists()


def test_tie_order_summary_counts_rule_failures():
    sys.path.insert(0, str(SCRIPTS))
    try:
        import a16_tie_order
    finally:
        sys.path.remove(str(SCRIPTS))
    columns = [
        "scorer", "dataset", "draw", "fine_optimal", "fine_gain",
        "fine_gain_positive", "improved_at_least_worsened", "group_not_lower", "rule_holds",
    ]
    orders = pd.DataFrame(
        [
            ("SU", "CY15", 0, 9, 3, True, True, True, True),
            ("SU", "CY15", 1, 8, 2, True, True, True, True),
            ("SU", "CY15", 2, 8, 2, True, True, False, False),
            ("SU", "CY15", 3, 6, -1, False, False, True, False),
        ],
        columns=columns,
    )
    row = a16_tie_order.summarise(orders).iloc[0]
    assert (row.orderings, row.holds, row.fails, row.fails_only_on_group) == (3, 1, 2, 1)
    assert (row.original_fine_gain, row.fine_gain_min, row.fine_gain_max) == (3, -1, 2)
