"""Gated reproduction of the configured first-stage benchmark through the pipeline."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from chacam.assignment import capacities
from chacam.pipeline import run
from chacam.schema import load_config


# Published scientific extract, not the original internal specification.
EXPECTED_EXTRACT_SHA256 = "5e96a9d7c87a9d7062394d9b7d04ae12ba358eb810e0bfef809b472813e0a57b"
# Stage-1 benchmark tables made from the earlier gene-name map (the 280-row L-R table).
EXPECTED_BENCHMARK_SHA256 = {
    "predictions.csv": "09656341a5eaabfb8877bcf8d0605cc064d21787f619a942aff83ada17088159",
    "markers.csv": "514424317da3a0eb935cd9cb008bd19e4c29172fd552db7b1e100139d62a0f53",
}
EXPECTED_INPUT_SHA256 = {
    "data/reference/derived/cells.csv": "3ec49139a4d343fac80c2e2bf58e844efe45fffd35c76b3164f9a9b13b4a1f88",
    "data/reference/derived/expression.csv": "32fa9e278d6a0449f50edf3bce5b3595a287131e1558aef430404dfd3495665c",
    "examples/c_elegans/config_tintori16.yaml": "3d9b12adb790b2862d0a5c027c118b8319be004615da230b255ee8c1300923fc",
    "data/reference/derived_cole_yanai/stage15/cells.csv": "7f8fb5e70664a1ef35104b59b957f430eb9eeafaf2f16e8e5358c270e202d817",
    "data/reference/derived_cole_yanai/stage15/expression.csv": "0fc00ec21da3d96e195ed50f2aea92dbfcb8d35c0f18ff6e1fddf04e88d80e59",
    "data/reference/derived_cole_yanai/stage28/cells.csv": "ef58426d42b0857eea06628fa82c492b3f45ec1eec0b2e75243887f4edd7bcb3",
    "data/reference/derived_cole_yanai/stage28/expression.csv": "dda144c80d4f8757a2590e7485cf761e717e6feec053a775cd761a1e07d58460",
    "data/reference/derived_cole_yanai/stage51/cells.csv": "04fe1415bd01bc2bf4964eba8afcbf38aeb8aa6e703e8f177b8ccf6dddc2d905",
    "data/reference/derived_cole_yanai/stage51/expression.csv": "261fa5ed921fb5f71a041b4a34f0529fa117b34098042d625d4cef31b684d136",
}
EXPECTED_SCIPY = "1.18.1"
DATASET_ORDER = ("T16", "CY15", "CY28", "CY51")
EXPECTED_FINE_ERRORS = {"T16": 20, "CY15": 1, "CY28": 2, "CY51": 12}
EXPECTED_CELL_COUNTS = {"T16": 85, "CY15": 59, "CY28": 132, "CY51": 204}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _paths(repo_root: Path) -> dict[str, Path]:
    examples = repo_root / "examples" / "c_elegans"
    return {
        "plan": repo_root / "specifications" / "stage1_benchmark.md",
        "benchmark_dir": repo_root / "runs" / "stage1_benchmark",
        "old_config": examples / "config_tintori16.yaml",
        "t16_config": examples / "config_m10_t16.yaml",
        "cy15_config": examples / "config_m10_cy15.yaml",
        "cy28_config": examples / "config_m10_cy28.yaml",
        "cy51_config": examples / "config_m10_cy51.yaml",
        "official_old_output": repo_root / "runs" / "c_elegans_tintori16",
        "final_output": repo_root / "runs" / "m12_m10_pipeline",
        "incomplete_output": repo_root / "runs" / ".m12_m10_pipeline-incomplete",
    }


def _input_files(repo_root: Path, paths: Mapping[str, Path]) -> dict[str, Path]:
    data_roots = {
        "T16": repo_root / "data" / "reference" / "derived",
        "CY15": repo_root / "data" / "reference" / "derived_cole_yanai" / "stage15",
        "CY28": repo_root / "data" / "reference" / "derived_cole_yanai" / "stage28",
        "CY51": repo_root / "data" / "reference" / "derived_cole_yanai" / "stage51",
    }
    input_files: dict[str, Path] = {}
    for dataset_name, data_root in data_roots.items():
        for filename in ("expression.csv", "cells.csv", "lr_pairs.csv", "contacts.csv"):
            input_files[f"{dataset_name}/{filename}"] = data_root / filename
    input_files["T16/features.csv"] = data_roots["T16"] / "features.csv"
    input_files["T16/config_tintori16.yaml"] = paths["old_config"]
    for dataset_name, config_key in (
        ("T16", "t16_config"),
        ("CY15", "cy15_config"),
        ("CY28", "cy28_config"),
        ("CY51", "cy51_config"),
    ):
        input_files[f"{dataset_name}/config_m10_{dataset_name.lower()}.yaml"] = paths[config_key]
    return input_files


def _input_hashes(repo_root: Path, paths: Mapping[str, Path]) -> dict[str, dict[str, str]]:
    return {
        key: {"path": path.relative_to(repo_root).as_posix(), "sha256": _sha256(path)}
        for key, path in sorted(_input_files(repo_root, paths).items())
    }


def _load_benchmark_module(repo_root: Path):
    path = repo_root / "examples" / "c_elegans" / "stage1_benchmark.py"
    module_name = "chacam_m12_stage1_benchmark"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load benchmark module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def gate_worktree_clean(repo_root: Path) -> None:
    status = _git(repo_root, "status", "--porcelain", "--untracked-files=all")
    if status:
        raise RuntimeError("gate 1 failed: worktree is not clean")


def gate_plan_hash(plan_path: Path) -> None:
    actual = _sha256(plan_path)
    if actual != EXPECTED_EXTRACT_SHA256:
        raise RuntimeError(f"gate 2 failed: specification extract SHA-256 is {actual}, expected {EXPECTED_EXTRACT_SHA256}")


def gate_benchmark_tables(benchmark_dir: Path) -> None:
    for filename, expected in EXPECTED_BENCHMARK_SHA256.items():
        actual = _sha256(benchmark_dir / filename)
        if actual != expected:
            raise RuntimeError(f"gate 3 failed: {filename} SHA-256 is {actual}, expected {expected}")


def gate_input_hashes(repo_root: Path) -> None:
    for relative, expected in EXPECTED_INPUT_SHA256.items():
        actual = _sha256(repo_root / relative)
        if actual != expected:
            raise RuntimeError(f"gate 4 failed: {relative} SHA-256 is {actual}, expected {expected}")


def gate_scipy_version() -> None:
    actual = version("scipy")
    if actual != EXPECTED_SCIPY:
        raise RuntimeError(f"gate 5 failed: SciPy is {actual}, expected {EXPECTED_SCIPY}")


def gate_output_paths(paths: Mapping[str, Path]) -> None:
    for name in ("final_output", "incomplete_output"):
        if paths[name].exists():
            raise RuntimeError(f"gate 6 failed: {name} already exists at {paths[name]}")


def gate_capacity_tables(repo_root: Path, config_paths: Mapping[str, Path], benchmark_module: object) -> None:
    for dataset_name in DATASET_ORDER:
        config = load_config(config_paths[dataset_name])
        cells = pd.read_csv(config.inputs.cells)
        identities = list(dict.fromkeys(cells["label"].astype(str).tolist()))
        actual = capacities(
            identities,
            config.ambiguity_groups,
            config.assignment.mode,
            config.assignment.capacities,
        )
        expected = benchmark_module.capacities_for_dataset(
            cells,
            identities,
            dataset_name,
            ambiguity_groups=config.ambiguity_groups,
        )
        if actual != expected:
            raise RuntimeError(f"gate 7 failed for {dataset_name}: capacity table differs")


def gate_t16_config(paths: Mapping[str, Path]) -> None:
    old = load_config(paths["old_config"])
    new = load_config(paths["T16"])
    if old.ambiguity_groups != new.ambiguity_groups or old.cci != new.cci:
        raise RuntimeError("gate 8 failed: T16 ambiguity_groups or cci differs")
    for field in ("expression", "cells", "lr_pairs", "contacts"):
        if getattr(old.inputs, field) != getattr(new.inputs, field):
            raise RuntimeError(f"gate 8 failed: T16 inputs.{field} differs")


def check_gates(repo_root: str | Path) -> dict[str, object]:
    repo_root = Path(repo_root).resolve()
    paths = _paths(repo_root)
    gate_worktree_clean(repo_root)
    gate_plan_hash(paths["plan"])
    gate_benchmark_tables(paths["benchmark_dir"])
    gate_input_hashes(repo_root)
    gate_scipy_version()
    gate_output_paths(paths)
    config_paths = {
        "T16": paths["t16_config"],
        "CY15": paths["cy15_config"],
        "CY28": paths["cy28_config"],
        "CY51": paths["cy51_config"],
    }
    benchmark_module = _load_benchmark_module(repo_root)
    gate_capacity_tables(repo_root, config_paths, benchmark_module)
    gate_t16_config({"old_config": paths["old_config"], "T16": paths["t16_config"]})
    return {
        "specification_extract_sha256": EXPECTED_EXTRACT_SHA256,
        "benchmark_sha256": EXPECTED_BENCHMARK_SHA256,
        "scipy": EXPECTED_SCIPY,
        "capacity_tables": list(DATASET_ORDER),
    }


def _file_paths(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def _compare_old_output(actual: Path, expected: Path) -> None:
    actual_files = {path.relative_to(actual) for path in _file_paths(actual)}
    expected_files = {path.relative_to(expected) for path in _file_paths(expected)}
    if actual_files != expected_files:
        raise RuntimeError("old T16 output file set differs")
    for relative in sorted(actual_files):
        if relative == Path("manifest.json"):
            actual_manifest = json.loads((actual / relative).read_text(encoding="utf-8"))
            expected_manifest = json.loads((expected / relative).read_text(encoding="utf-8"))
            for config in (actual_manifest["config"], expected_manifest["config"]):
                config["output_dir"] = "<output>"
                # Absolute paths depend on the machine, so compare file names only.
                for section, key in [(config, "config_path"), *((config.get("inputs", {}), k) for k in config.get("inputs", {}))]:
                    if isinstance(section.get(key), str):
                        section[key] = Path(section[key]).name
            actual_manifest.get("versions", {}).pop("scipy", None)
            if actual_manifest != expected_manifest:
                raise RuntimeError("old T16 manifest differs outside output_dir")
        elif (actual / relative).read_bytes() != (expected / relative).read_bytes():
            raise RuntimeError(f"old T16 output differs: {relative}")


def _read_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _assert_unique_keys(frame: pd.DataFrame, label: str) -> None:
    keys = ["dataset", "fold", "cell_id"]
    if frame.duplicated(keys).any():
        raise RuntimeError(f"reproduction failed: duplicate {label} key")


def reproduction_check(
    repo_root: str | Path,
    output_root: str | Path,
    *,
    benchmark_dir: Path | None = None,
    official_old_output: Path | None = None,
) -> dict[str, object]:
    repo_root = Path(repo_root).resolve()
    output_root = Path(output_root).resolve()
    paths = _paths(repo_root)
    benchmark_dir = paths["benchmark_dir"] if benchmark_dir is None else Path(benchmark_dir)
    official_old_output = paths["official_old_output"] if official_old_output is None else Path(official_old_output)
    _compare_old_output(output_root / "old_t16", official_old_output)

    m10 = _read_predictions(benchmark_dir / "predictions.csv")
    m10 = m10.loc[m10["method"].eq("M10")].copy()
    pipeline_frames = []
    for dataset_name in DATASET_ORDER:
        frame = _read_predictions(output_root / dataset_name.lower() / "predictions.csv")
        frame.insert(0, "dataset", dataset_name)
        pipeline_frames.append(frame)
    pipeline = pd.concat(pipeline_frames, ignore_index=True)
    expected_rows = sum(EXPECTED_CELL_COUNTS.values())
    if len(m10) != expected_rows or len(pipeline) != expected_rows:
        raise RuntimeError(f"reproduction failed: expected {expected_rows} predictions, got M10={len(m10)}, pipeline={len(pipeline)}")
    m10_keys = m10[["dataset", "fold", "cell_id"]]
    pipeline_keys = pipeline[["dataset", "fold", "cell_id"]]
    _assert_unique_keys(m10, "M10")
    _assert_unique_keys(pipeline, "pipeline")
    if set(map(tuple, m10_keys.to_numpy())) != set(map(tuple, pipeline_keys.to_numpy())):
        raise RuntimeError("reproduction failed: prediction key sets differ")
    merged = pipeline.merge(
        m10[["dataset", "fold", "cell_id", "label", "label_kind", "assigned"]],
        on=["dataset", "fold", "cell_id"],
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_pipeline", "_m10"),
    )
    if not merged["_merge"].eq("both").all():
        raise RuntimeError("reproduction failed: prediction key sets differ")
    if not merged["stage1_label"].eq(merged["assigned"]).all():
        raise RuntimeError("reproduction failed: stage1_label differs from M10 assigned")

    markers = _read_predictions(benchmark_dir / "markers.csv")
    selected_checks: dict[str, int] = {}
    expected_fold_keys = {
        (str(row.dataset), str(row.fold))
        for row in markers[["dataset", "fold"]].drop_duplicates().itertuples(index=False)
    }
    actual_fold_keys: set[tuple[str, str]] = set()
    for dataset_name in DATASET_ORDER:
        manifest = json.loads((output_root / dataset_name.lower() / "manifest.json").read_text(encoding="utf-8"))
        for fold, fold_manifest in manifest["folds"].items():
            actual_fold_keys.add((dataset_name, str(fold)))
            rows = markers.loc[markers["dataset"].eq(dataset_name) & markers["fold"].eq(str(fold)), "gene"]
            expected_genes = list(dict.fromkeys(rows.tolist()))
            if fold_manifest.get("selected_genes") != expected_genes:
                raise RuntimeError(f"reproduction failed: selected_genes differs for {dataset_name}/{fold}")
            selected_checks[f"{dataset_name}/{fold}"] = len(expected_genes)
    if actual_fold_keys != expected_fold_keys:
        raise RuntimeError("reproduction failed: selected_genes fold keys differ")

    fine_errors: dict[str, int] = {}
    for dataset_name, expected in EXPECTED_FINE_ERRORS.items():
        subset = merged.loc[merged["dataset"].eq(dataset_name) & merged["label_kind"].eq("fine")]
        errors = int((~subset["stage1_label"].eq(subset["label"])).sum())
        if errors != expected:
            raise RuntimeError(f"reproduction failed: {dataset_name} fine errors are {errors}, expected {expected}")
        fine_errors[dataset_name] = errors

    cy_checks: dict[str, object] = {}
    for dataset_name in ("CY15", "CY28", "CY51"):
        predictions = _read_predictions(output_root / dataset_name.lower() / "predictions.csv")
        if not predictions["final_label"].equals(predictions["stage1_label"]):
            raise RuntimeError(f"reproduction failed: {dataset_name} final_label differs")
        if not set(predictions["status"]).issubset({"assigned", "unassigned"}):
            raise RuntimeError(f"reproduction failed: {dataset_name} has an unexpected status")
        evidence = _read_predictions(output_root / dataset_name.lower() / "cci_evidence.csv")
        if not evidence.empty:
            raise RuntimeError(f"reproduction failed: {dataset_name} has CCI evidence rows")
        cy_checks[dataset_name] = {"rows": len(predictions), "evidence_rows": len(evidence)}

    shutil.rmtree(output_root / "old_t16")
    return {
        "prediction_rows": len(pipeline),
        "key_set_equal": True,
        "stage1_matches_m10": True,
        "selected_genes": selected_checks,
        "fine_errors": fine_errors,
        "cy_checks": cy_checks,
        "old_t16_bytewise_equal": True,
    }


def _output_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): _sha256(path)
        for path in _file_paths(root)
        if path.name != "run_manifest.json"
    }


def main(repo_root: str | Path | None = None) -> None:
    repo_root = Path.cwd() if repo_root is None else Path(repo_root)
    repo_root = repo_root.resolve()
    paths = _paths(repo_root)
    gates = check_gates(repo_root)
    input_sha256 = _input_hashes(repo_root, paths)
    incomplete = paths["incomplete_output"]
    incomplete.mkdir(parents=True, exist_ok=False)
    started = time.time()
    try:
        old_config = load_config(paths["old_config"])
        run(replace(old_config, output_dir=incomplete / "old_t16"))
        config_paths = {
            "T16": paths["t16_config"],
            "CY15": paths["cy15_config"],
            "CY28": paths["cy28_config"],
            "CY51": paths["cy51_config"],
        }
        for dataset_name in DATASET_ORDER:
            config = load_config(config_paths[dataset_name])
            run(replace(config, output_dir=incomplete / dataset_name.lower()))
        reproduction = reproduction_check(repo_root, incomplete)
        _write_json(incomplete / "reproduction.json", reproduction)
        run_manifest = {
            "commit": _git(repo_root, "rev-parse", "HEAD"),
            "dirty": bool(_git(repo_root, "status", "--porcelain", "--untracked-files=all")),
            "specification_extract_sha256": EXPECTED_EXTRACT_SHA256,
            "benchmark_sha256": EXPECTED_BENCHMARK_SHA256,
            "input_sha256": input_sha256,
            "versions": {
                "numpy": version("numpy"),
                "pandas": version("pandas"),
                "scipy": version("scipy"),
            },
            "runtime_seconds": time.time() - started,
            "gates": gates,
            "reproduction": reproduction,
            "output_sha256": {},
        }
        _write_json(incomplete / "run_manifest.json", run_manifest)
        run_manifest["output_sha256"] = _output_hashes(incomplete)
        _write_json(incomplete / "run_manifest.json", run_manifest)
        incomplete.rename(paths["final_output"])
    except Exception:
        if incomplete.exists():
            shutil.rmtree(incomplete)
        raise


if __name__ == "__main__":
    main()
