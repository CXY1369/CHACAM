"""M8: rerun the M7 L-R contact-information analysis with frame-derived contacts."""

import hashlib
import importlib.util
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[1]
M7_PATH = MODULE_DIR / "lr_contact_information.py"
M7_SPEC = importlib.util.spec_from_file_location("lr_contact_information_m7", M7_PATH)
if M7_SPEC is None or M7_SPEC.loader is None:
    raise ImportError(f"cannot import M7 analysis from {M7_PATH}")
_M7 = importlib.util.module_from_spec(M7_SPEC)
sys.modules.setdefault("lr_contact_information_m7", _M7)
M7_SPEC.loader.exec_module(_M7)


SEED = 20261029
B = 999
CSHAPER_SHA256SUMS_SHA256 = "b1976d6cebc287cf612cba4cba4d9d862acc2fef666a1fd5a3b292ff538e2251"
EXPECTED_COUNTS = {
    "Tintori 16 16": (8, 28, 12, 9, (4, 6), 192),
    "Cole-Yanai 15": (7, 21, 6, 3, (1, 6), 90),
    "Cole-Yanai 28": (12, 66, 17, 12, (9, 30), 833),
    "Cole-Yanai 51": (25, 300, 61, 45, (46, 196), 14579),
}
NEW_CONTACT_PATHS = {
    "Tintori 16 16": Path("data/reference/derived_cshaper_frames/tintori16/contacts.csv"),
    "Cole-Yanai 15": Path("data/reference/derived_cshaper_frames/stage15/contacts.csv"),
    "Cole-Yanai 28": Path("data/reference/derived_cshaper_frames/stage28/contacts.csv"),
    "Cole-Yanai 51": Path("data/reference/derived_cshaper_frames/stage51/contacts.csv"),
}


def _stage_key(stage: _M7.StageState) -> str:
    return f"{stage.dataset} {stage.stage}" if stage.dataset == "Tintori 16" else f"{stage.dataset} {stage.stage}"


def _stage_counts(stage: _M7.StageState) -> dict[str, object]:
    contacts = stage.contacts
    n_one = int((contacts["contact"] == 1).sum())
    n_zero = int((contacts["contact"] == 0).sum())
    return {
        "fine_identities": len(stage.fine_labels),
        "labelled_pairs": len(contacts),
        "contact_one": n_one,
        "sister_triples": len(_M7._sister_triples(stage)),
        "min_training": list(_M7._stage_min_training_counts(stage)),
        "n1_times_n0": n_one * n_zero,
    }


def replace_stage_contacts(stage: _M7.StageState, contacts: pd.DataFrame) -> _M7.StageState:
    normalised = _M7._normalise_contacts(contacts, stage.fine_labels)
    replaced = replace(
        stage,
        contacts=normalised,
        contact_first=None,
        contact_second=None,
        contact_values=None,
    )
    _M7._cache_stage_arrays(replaced)
    return replaced


def validate_stage_scale(stage: _M7.StageState, expected: dict[str, object]) -> None:
    actual = _stage_counts(stage)
    for key, expected_value in expected.items():
        if actual[key] != expected_value:
            raise AssertionError(f"M8 scale mismatch for {_stage_key(stage)}: {key} actual={actual[key]} expected={expected_value}")


def load_stage_states(repo_root: Path = REPO_ROOT) -> list[_M7.StageState]:
    stages: list[_M7.StageState] = []
    new_paths = {key: repo_root / path for key, path in NEW_CONTACT_PATHS.items()}
    for dataset, stage_number, old_relative_root in _M7.DATASET_ORDER:
        old_root = repo_root / old_relative_root
        old_state = _M7._load_stage_state(dataset, stage_number, old_root)
        key = f"{dataset} {stage_number}"
        new_contacts = pd.read_csv(new_paths[key])
        new_state = replace_stage_contacts(old_state, new_contacts)
        expected_tuple = EXPECTED_COUNTS[key]
        validate_stage_scale(
            new_state,
            {
                "fine_identities": expected_tuple[0],
                "labelled_pairs": expected_tuple[1],
                "contact_one": expected_tuple[2],
                "sister_triples": expected_tuple[3],
                "min_training": list(expected_tuple[4]),
                "n1_times_n0": expected_tuple[5],
            },
        )
        stages.append(new_state)
    return stages


def run_analysis(stages: Sequence[_M7.StageState], *, B_value: int = B, seed: int = SEED) -> dict[str, object]:
    return _M7.run_analysis(stages, B_value=B_value, seed=seed)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_m7_comparison(result: dict[str, object], repo_root: Path = REPO_ROOT) -> pd.DataFrame:
    m7 = pd.read_csv(repo_root / "runs/lr_contact_information/summary.csv")
    m8 = result["summary"]
    if not isinstance(m8, pd.DataFrame):
        raise TypeError("analysis result is missing summary")
    columns = ["tier", "k", "observed_auroc", "null_mean", "p_value"]
    left = m7[columns].rename(columns={column: f"m7_{column}" for column in columns[2:]})
    right = m8[columns].rename(columns={column: f"m8_{column}" for column in columns[2:]})
    return left.merge(right, on=["tier", "k"], how="outer", validate="one_to_one")


def build_run_manifest(
    repo_root: Path = REPO_ROOT,
    stages: Sequence[_M7.StageState] = (),
    *,
    elapsed_seconds: float | None = None,
) -> dict[str, object]:
    return {
        "commit": _M7._git_value("rev-parse", "HEAD"),
        "dirty": bool(_M7._git_value("status", "--porcelain")),
        "specification_extract_sha256": _M7.specification_extract_sha256(repo_root),
        "seed": SEED,
        "B": B,
        "h_genes": {
            _stage_key(stage): {
                "size": len(stage.h_genes),
                "sha256": hashlib.sha256("\n".join(stage.h_genes).encode()).hexdigest(),
            }
            for stage in stages
        },
        "candidate_counts": {
            _stage_key(stage): {tier: len(stage.layers[tier]) for tier in "abc"}
            for stage in stages
        },
        "flip_group_sizes": {_stage_key(stage): 2 ** len(stage.nodes) for stage in stages},
        "input_sha256": {
            _stage_key(stage): _M7._input_hashes(stage, repo_root / root)
            for stage, (_dataset, _stage_number, root) in zip(stages, _M7.DATASET_ORDER)
        },
        "new_contacts_sha256": {key: _sha256(repo_root / path) for key, path in NEW_CONTACT_PATHS.items()},
        "cshaper_sha256sums_sha256": CSHAPER_SHA256SUMS_SHA256,
        "elapsed_seconds": elapsed_seconds,
    }


def write_outputs(
    result: dict[str, object],
    output_dir: Path,
    manifest: dict[str, object],
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    _M7.write_outputs(result, output_dir, manifest)
    comparison = build_m7_comparison(result, repo_root)
    output_dir.joinpath("m7_comparison.csv").write_bytes(_M7._ordered_csv(comparison))


def _run_timing_precheck(repo_root: Path, iterations: int = 1) -> list[float]:
    stage = load_stage_states(repo_root)[-1]
    assert stage.candidate_expression is not None
    rng = np.random.default_rng(SEED)
    elapsed: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter()
        mapping = _M7._random_permutation(stage.identity_expression.index, stage.nodes, rng)
        permuted_values = _M7._apply_permutation_array(stage.candidate_expression, stage.identity_expression.index, mapping)
        _M7._evaluate_stage_scores_fast(stage, permuted_values, top_ks=_M7.K_VALUES)
        elapsed.append(time.perf_counter() - started)
    return elapsed


def main() -> None:
    repo_root = REPO_ROOT
    if "--timing-precheck" in sys.argv:
        position = sys.argv.index("--timing-precheck")
        iterations = int(sys.argv[position + 1]) if len(sys.argv) > position + 1 else 1
        for index, seconds in enumerate(_run_timing_precheck(repo_root, iterations), 1):
            print(f"precheck_iteration={index} elapsed_seconds={seconds:.3f}")
        return

    _M7.specification_extract_sha256(repo_root)
    started = time.perf_counter()
    stages = load_stage_states(repo_root)
    result = run_analysis(stages, B_value=B, seed=SEED)
    elapsed = time.perf_counter() - started
    output_dir = repo_root / "runs/lr_contact_information_frames"
    manifest = build_run_manifest(repo_root, stages, elapsed_seconds=elapsed)
    write_outputs(result, output_dir, manifest, repo_root=repo_root)
    print(f"elapsed_seconds={time.perf_counter() - started:.3f}")


if __name__ == "__main__":
    main()
