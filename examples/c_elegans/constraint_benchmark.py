"""M16 composition-constraint benchmark with separate registered run modes."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
import hashlib
import json
from importlib.metadata import distributions, version
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd

from chacam.assignment import greedy_assign, optimal_assign
from chacam.attention import attention
from chacam.schema import RESERVED_LABEL
from m16_score_io import InvalidOutput, peak_bytes, read_keyed_csv, validate_scores, write_json, write_matrix
from scanvi_scores import validate_counts
from stage1_benchmark import (
    DATASET_ORDER, Dataset, _fold_ids, _metric_masks, _sha256, capacities_for_dataset,
    fit_fold_artifacts, fit_logistic_regression, load_real_datasets,
)

ROOT = Path(__file__).resolve().parents[2]
# Published scientific extract (it covers the amendment), not the original internal files.
SPECIFICATION_EXTRACTS = {
    "specifications/composition_constraint_celegans.md": "cebb7fd5249259b8b3826856620384106efb66837fad9746d6573339572815a7",
}
RAW_COUNTS = "data/reference/cole_yanai/GSE83523_CE_blastomeres_rawcounts.txt.gz"
IMPORT_DIR = Path("runs/stage1_benchmark")
INPUT_SHA256 = {
    "data/reference/derived_cole_yanai/stage15/cells.csv": "7f8fb5e70664a1ef35104b59b957f430eb9eeafaf2f16e8e5358c270e202d817",
    "data/reference/derived_cole_yanai/stage15/expression.csv": "0fc00ec21da3d96e195ed50f2aea92dbfcb8d35c0f18ff6e1fddf04e88d80e59",
    "data/reference/derived_cole_yanai/stage28/cells.csv": "ef58426d42b0857eea06628fa82c492b3f45ec1eec0b2e75243887f4edd7bcb3",
    "data/reference/derived_cole_yanai/stage28/expression.csv": "dda144c80d4f8757a2590e7485cf761e717e6feec053a775cd761a1e07d58460",
    "data/reference/derived_cole_yanai/stage51/cells.csv": "04fe1415bd01bc2bf4964eba8afcbf38aeb8aa6e703e8f177b8ccf6dddc2d905",
    "data/reference/derived_cole_yanai/stage51/expression.csv": "261fa5ed921fb5f71a041b4a34f0529fa117b34098042d625d4cef31b684d136",
    "data/reference/derived/cells.csv": "3ec49139a4d343fac80c2e2bf58e844efe45fffd35c76b3164f9a9b13b4a1f88",
    "examples/c_elegans/config_tintori16.yaml": "3d9b12adb790b2862d0a5c027c118b8319be004615da230b255ee8c1300923fc",
    "runs/c_elegans_tintori16_diagnosis/d2_stage1_cells.csv": "a02fb8bb08d6b5e7db7f841581b8b2df1e8e918d523ce0a2332c2e16272aa54d",
    "data/reference/derived/expression.csv": "a8567c3fef82d1eeb4c013657aa37a6b8ac657a228e81d7f370472dd5b202c39",
    "data/reference/derived/features.csv": "ca736eaeeb4425c6a2238bc0b7f72b5a11f6d32479b03cd9c07fca1963bda5b9",
    RAW_COUNTS: "86c8c102c0e24ad84c2e8393218edd6caf6825ee8461238507dc61758cebc201",
    str(IMPORT_DIR / "summary.csv"): "ca6400420d07b40c911ac34df0f337657670120b229a26633d50520dfce4c19a",
    str(IMPORT_DIR / "predictions.csv"): "c3f2ce7639147591a4556d67e19d609b78e17b5bbabed162a5cae09631cd1272",
}
R_DIR = Path("examples/c_elegans/r")
SCVI_REQUIREMENTS = Path("examples/c_elegans/requirements-scvi.txt")
R_PLATFORM = "linux/arm64"
R_BASE_DIGEST = "sha256:bb60d7b0725fd528a847fc8d5193c8c6c215e7b453cd6d5440627d6ee21984a4"
R_ENV_ID = "sha256:54fd9387f1534178279a492e41b651ad82c13510e62d55a9aba0c597cbe492aa"
R_SCORER_ID = "sha256:460b736b58ccca124ac10ca1cf4b4ae0a05a76a2c028c79d054d8701294dea6a"
R_LOCK_PACKAGES = ("SingleR", "Seurat", "SeuratObject", "scrapper")
R_SCRIPT = "/opt/m16/score_singler_seurat.R"
R_TOOLS = ("SR", "SU")
PYTHON_TOOLS = ("LR", "CH_S", "CH_L", "PC", "NN")
ROBUST_TOOLS = ("LR", "CH_L", "PC", "NN", *R_TOOLS)
SEEDS = tuple(range(5))
CY_STAGES = DATASET_ORDER[1:]
RNG_SEED = 20261219
BOOTSTRAP_RESAMPLES = 2000
PERTURBATION_REPLICATES = 20
LOG_EPSILON = 1e-12
PREDICTION_COLUMNS = (
    "dataset", "scorer", "decoder", "scale", "seed", "fold", "cell_id", "label",
    "label_kind", "assigned", "correct", "assigned_in_embryo", "status",
)
ROSTER_KEYS = ("dataset", "scorer", "fold", "seed")
FAILURE_COLUMNS = (*ROSTER_KEYS, "status", "code", "exception_class", "scale")
SUMMARY_KEYS = ["dataset", "scorer", "decoder", "scale", "seed"]
PAIR_KEYS = ["dataset", "scorer", "seed"]
AGREEMENT_FIELDS = ("fine_correct", "group_correct", "accuracy", "balanced_accuracy", "macro_f1", "assigned_in_embryo")
ALLOWED_CODES = {"scorer_error", "insufficient_anchors", "invalid_keys", "nonfinite_scores", "worker_exit"}
R1_5_FOOTNOTE = "Stage-two triangulation outputs are excluded because their fine identities have no truth labels."


@dataclass(frozen=True)
class Fold:
    dataset: str
    name: str
    target: list[str]
    training: list[str]
    labels: pd.Series
    capacities: dict[str, int]

    @property
    def identities(self) -> list[str]:
        return list(self.capacities)


@dataclass
class Scored:
    scores: pd.DataFrame | None = None
    native: pd.Series | None = None
    code: str | None = None
    exception_class: str | None = None
    seconds: float | None = None
    peak_bytes: int | None = None
    params: dict = field(default_factory=dict)


@dataclass
class FoldProgress:
    statuses: list[dict] = field(default_factory=list)
    timing: list[dict] = field(default_factory=list)


def make_folds(dataset: Dataset) -> list[Fold]:
    folds = []
    for name in dataset.cells["sample_id"].astype(str).drop_duplicates():
        target, training = _fold_ids(dataset, name)
        training_rows = dataset.cells.loc[training]
        labels = training_rows["label"].astype(str)
        identities = labels.drop_duplicates().tolist()
        capacities = capacities_for_dataset(
            training_rows, identities, dataset.name, ambiguity_groups=dataset.ambiguity_groups
        )
        folds.append(Fold(dataset.name, name, target, training, labels, capacities))
    return folds


def permute_labels(dataset: Dataset, rng: np.random.Generator) -> Dataset:
    cells = dataset.cells.copy()
    columns = ["label"] if dataset.name == "T16" else ["label", "label_kind", "s4_state"]
    for ids in cells.groupby("sample_id", sort=False).indices.values():
        block = cells.iloc[ids][columns]
        cells.loc[block.index, columns] = block.iloc[rng.permutation(len(block))].to_numpy()
    return replace(dataset, cells=cells)


def pearson(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    def unit_rows(frame):
        values = frame.to_numpy(dtype=float)
        centered = values - values.mean(axis=1, keepdims=True)
        # Testing constancy on the input also handles a rounded mean of a constant.
        variable = np.ptp(values, axis=1, keepdims=True) != 0
        norm = np.linalg.norm(centered, axis=1, keepdims=True)
        return np.divide(centered, norm, out=np.zeros_like(centered), where=variable & (norm != 0))

    return pd.DataFrame(unit_rows(left) @ unit_rows(right).T, index=left.index, columns=right.index)


def nearest_pearson(target: pd.DataFrame, training: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    correlations = pearson(target, training)
    return pd.DataFrame(
        {identity: correlations.loc[:, labels.eq(identity)].max(axis=1)
         for identity in labels.drop_duplicates()},
        index=target.index,
    )


def failure(exc: Exception, code: str = "scorer_error") -> Scored:
    return Scored(
        code=exc.code if isinstance(exc, InvalidOutput) else code,
        exception_class=type(exc).__name__,
    )


def python_scores(dataset: Dataset, fold: Fold) -> dict[str, Scored]:
    started = time.perf_counter()
    try:
        artifacts = fit_fold_artifacts(dataset, fold.name, "M10")
        target = artifacts.standardizer.transform(dataset.expression.loc[fold.target])
        training = artifacts.standardizer.transform(dataset.expression.loc[fold.training])
    except Exception as exc:
        return {tool: replace(failure(exc), seconds=time.perf_counter() - started,
                              peak_bytes=peak_bytes()) for tool in PYTHON_TOOLS}
    setup_seconds = time.perf_counter() - started
    results = {}
    tasks = (
        (("LR",), lambda: (fit_logistic_regression(training, fold.labels).predict_proba(target),)),
        (("CH_S", "CH_L"), lambda: attention(target, artifacts.profiles, "softmax", temperature=1.0)),
        (("PC",), lambda: (pearson(target, artifacts.profiles),)),
        (("NN",), lambda: (nearest_pearson(target, training, fold.labels),)),
    )
    for tools, compute in tasks:
        started = time.perf_counter()
        try:
            output = compute()
            matrices = (output.S, output.L) if tools == ("CH_S", "CH_L") else output
            for tool, scores in zip(tools, matrices, strict=True):
                try:
                    results[tool] = Scored(scores=validate_scores(scores, fold.target, fold.identities))
                except InvalidOutput as exc:
                    results[tool] = failure(exc)
        except Exception as exc:
            results.update({tool: failure(exc) for tool in tools})
        for tool in tools:
            results[tool].seconds = setup_seconds + time.perf_counter() - started
            results[tool].peak_bytes = peak_bytes()
    return results


def write_r_inputs(work: Path, dataset: Dataset, fold: Fold) -> dict[str, str]:
    safe_ids = {identity: f"L{i:03d}" for i, identity in enumerate(fold.identities, start=1)}
    if len(set(safe_ids.values())) != len(fold.identities):
        raise InvalidOutput("invalid_keys")
    expression = dataset.expression
    if dataset.name == "T16":
        expression = expression.drop(columns="F19F10.1", errors="ignore")
    write_matrix(work / "reference.csv", expression.loc[fold.training].T, "gene_id")
    write_matrix(work / "query.csv", expression.loc[fold.target].T, "gene_id")
    fold.labels.map(safe_ids).rename("label").to_csv(work / "training_labels.csv", index_label="cell_id")
    write_json(work / "sizes.json", {"n_ref": len(fold.training), "n_q": len(fold.target)})
    return safe_ids


def valid_worker_params(prefix: str, fold: Fold, params: dict) -> bool:
    if prefix == "SU":
        n_ref, n_q = len(fold.training), len(fold.target)
        fields = ("d", "a", "s", "U", "w", "run_pca_seed")
        return (
            all(type(params.get(key)) is int for key in fields)
            and (params["d"], params["a"], params["s"]) == (
                min(30, n_ref - 1, n_q - 1), min(5, n_q - 1), min(30, n_q - 1)
            )
            and 2 <= params["U"] <= n_q and params["w"] == min(50, params["U"])
        )
    if prefix.startswith("seed"):
        labelled = params.get("labelled_class_sizes")
        return (
            all(type(params.get(key)) is int and 1 <= params[key] <= limit
                for key, limit in (("scvi_epochs", 200), ("scanvi_epochs", 100)))
            and isinstance(labelled, dict) and all(type(size) is int for size in labelled.values())
            and labelled == fold.labels.value_counts().to_dict()
        )
    return True


def read_worker_output(
    work: Path, prefix: str, fold: Fold, safe_ids: dict[str, str] | None = None
) -> Scored:
    result = Scored()
    try:
        try:
            status = json.loads((work / f"{prefix}_status.json").read_text(encoding="utf-8"))
            params = status.get("params", {})
            # R jsonlite writes an empty parameter list as [].
            if params == []:
                params = {}
            if not isinstance(params, dict):
                raise InvalidOutput("invalid_status")
            json.dumps(params, allow_nan=False)
        except (AttributeError, ValueError, RecursionError) as exc:
            raise InvalidOutput("invalid_status") from exc
        seconds, peak = status.get("seconds"), status.get("peak_bytes")
        if type(seconds) in (int, float) and 0 <= seconds < float("inf"):
            result.seconds = seconds
        if type(peak) is int and peak >= 0:
            result.peak_bytes = peak
        if status.get("status") == "failed":
            code = status.get("code")
            kind = status.get("exception_class")
            return replace(
                result, params=params,
                code=code if isinstance(code, str) and code in ALLOWED_CODES else "scorer_error",
                exception_class=kind if isinstance(kind, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.]{0,63}", kind)
                else "WorkerError",
            )
        if (
            status.get("status") != "ok" or result.seconds is None or result.peak_bytes is None
            or not valid_worker_params(prefix, fold, params)
        ):
            raise InvalidOutput("invalid_status")
        result.params = params

        identities = fold.identities if safe_ids is None else [safe_ids[label] for label in fold.identities]
        if len(set(identities)) != len(fold.identities):
            raise InvalidOutput("invalid_keys")
        encoded = read_keyed_csv(work / f"{prefix}_scores.csv", value_type=float)
        scores = validate_scores(encoded, fold.target, identities)
        native = None
        if safe_ids is not None:
            native_frame = read_keyed_csv(work / f"{prefix}_native.csv", value_type=str)
            if (
                native_frame.index.name != "cell_id" or native_frame.columns.tolist() != ["label"]
                or set(native_frame.index) != set(fold.target)
                or not native_frame["label"].isin(identities).all()
            ):
                raise InvalidOutput("invalid_keys")
            reverse = {safe: label for label, safe in safe_ids.items()}
            native = native_frame.loc[fold.target, "label"].map(reverse)
            scores = scores.rename(columns=reverse)
        return replace(result, scores=scores, native=native)
    except FileNotFoundError as exc:
        return replace(result, code="missing_output", exception_class=type(exc).__name__)
    except Exception as exc:
        error = failure(exc, "invalid_output")
        return replace(result, code=error.code, exception_class=error.exception_class)


def docker_run(image_id: str, *args: str, work: Path | None = None) -> list[str]:
    mount = [] if work is None else ["-v", f"{work}:/work"]
    return ["docker", "run", "--rm", "--network", "none", "--pull", "never",
            "--platform", R_PLATFORM, *mount, image_id, *args]


def run_r(image_id: str, work: Path, dataset: Dataset, fold: Fold) -> dict[str, Scored]:
    started = time.perf_counter()
    try:
        work.mkdir()
        safe_ids = write_r_inputs(work, dataset, fold)
        process = subprocess.run(
            docker_run(image_id, "Rscript", R_SCRIPT, "/work", work=work),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if process.returncode:
            failed = Scored(code="worker_exit", exception_class="CalledProcessError",
                            seconds=time.perf_counter() - started)
            return dict.fromkeys(R_TOOLS, failed)
    except Exception as exc:
        return {tool: replace(failure(exc), seconds=time.perf_counter() - started) for tool in R_TOOLS}
    return {tool: read_worker_output(work, tool, fold, safe_ids) for tool in R_TOOLS}


def load_raw_counts(path: Path, cell_ids: list[str]) -> tuple[pd.DataFrame, int]:
    header = pd.read_csv(path, sep="\t", nrows=0, keep_default_na=False)
    if header.columns[0] != "sample:" or not set(cell_ids).issubset(header.columns):
        raise InvalidOutput("invalid_keys")
    counts = pd.read_csv(path, sep="\t", usecols=["sample:", *cell_ids],
                         dtype={"sample:": str}, keep_default_na=False).set_index("sample:")
    validate_counts(counts)
    duplicate = counts.index.duplicated(keep=False)
    return counts.loc[~duplicate, cell_ids].astype(np.int64), int(duplicate.sum())


def write_scanvi_inputs(work: Path, raw: pd.DataFrame, fold: Fold) -> None:
    if "Unknown" in fold.identities:
        raise InvalidOutput("invalid_keys")
    mask = pd.Series("Unknown", index=fold.target)
    labels = pd.concat([fold.labels, mask]).rename("label")
    write_matrix(work / "counts.csv", raw.loc[:, labels.index], "gene_id")
    labels.to_csv(work / "masked_labels.csv", index_label="cell_id")


def run_scanvi_seed(python: Path, work: Path, fold: Fold, seed: int) -> Scored:
    try:
        process = subprocess.run(
            [str(python), str(Path(__file__).with_name("scanvi_scores.py")), str(work), str(seed)],
            cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        result = read_worker_output(work, f"seed{seed}", fold)
        if process.returncode and result.code is None:
            return replace(result, scores=None, code="worker_exit", exception_class="CalledProcessError")
        return result
    except Exception as exc:
        return failure(exc)


def roster(dataset: str) -> list[tuple[str, int | None]]:
    tools = [(tool, None) for tool in (*PYTHON_TOOLS, *R_TOOLS)]
    if dataset in CY_STAGES:
        tools.extend(("SCANVI", seed) for seed in SEEDS)
    return tools


def decoder_keys(tool: str) -> list[tuple[str, str]]:
    keys = [("argmax", "native"), ("greedy", "native"), ("optimal", "native")]
    if tool in R_TOOLS:
        keys.append(("native", "native"))
    if tool in ("LR", "SU"):
        keys.extend([("greedy", "log"), ("optimal", "log")])
    return keys


def decode(scores: pd.DataFrame, capacities: dict[str, int], decoder: str) -> pd.Series:
    if decoder == "argmax":
        return scores.idxmax(axis=1).rename("label")
    if decoder == "greedy":
        return greedy_assign(scores, capacities, include_nonpositive=True).labels
    if decoder == "optimal":
        return optimal_assign(scores, capacities).labels
    raise ValueError("unknown decoder")


def decode_result(result: Scored, fold: Fold, tool: str, *, scale: str = "native") -> dict[tuple[str, str], pd.Series]:
    scores = result.scores
    if scores is None:
        raise InvalidOutput("missing_output")
    scores = validate_scores(scores, fold.target, fold.identities)
    if scale == "native" and tool in R_TOOLS and result.native is None:
        raise InvalidOutput("missing_output")
    if scale == "log":
        scores = np.log(scores + LOG_EPSILON)
    return {
        (decoder, scale): result.native if decoder == "native" else decode(scores, fold.capacities, decoder)
        for decoder, decoder_scale in decoder_keys(tool) if decoder_scale == scale
    }


@dataclass(frozen=True)
class Perturbation:
    dataset: str
    fold: str
    code: str
    replicate: int
    deleted: tuple[str, ...] = ()
    donor: str | None = None
    recipient: str | None = None


def build_ledger(datasets: list[Dataset], folds: dict[str, list[Fold]]) -> list[Perturbation]:
    rng = np.random.default_rng(RNG_SEED)
    by_name = {dataset.name: dataset for dataset in datasets}
    ledger = []
    for name in DATASET_ORDER:
        if name not in by_name:
            continue
        for fold in folds[name]:
            for k in (1, 2):
                for replicate in range(1, PERTURBATION_REPLICATES + 1):
                    positions = np.sort(rng.choice(len(fold.target), size=k, replace=False))
                    deleted = tuple(fold.target[position] for position in positions)
                    ledger.append(Perturbation(name, fold.name, f"DEL{k}", replicate, deleted))
            labels = by_name[name].cells.loc[fold.target, "label"]
            for replicate, identity in enumerate(labels.drop_duplicates(), start=1):
                deleted = tuple(labels.index[labels.eq(identity)])
                ledger.append(Perturbation(name, fold.name, "DELID", replicate, deleted))
            donors = [identity for identity in fold.identities if fold.capacities[identity] >= 1]
            for replicate in range(1, PERTURBATION_REPLICATES + 1):
                donor = str(rng.choice(donors))
                others = [identity for identity in fold.identities if identity != donor]
                recipient = str(rng.choice(others))
                ledger.append(Perturbation(name, fold.name, "MOVE", replicate, donor=donor, recipient=recipient))
            for replicate in range(1, PERTURBATION_REPLICATES + 1):
                recipient = str(rng.choice(fold.identities))
                ledger.append(Perturbation(name, fold.name, "PLUS", replicate, recipient=recipient))
    return ledger


def perturb_inputs(
    scores: pd.DataFrame, capacities: dict[str, int], perturbation: Perturbation
) -> tuple[pd.DataFrame, dict[str, int]]:
    changed = capacities.copy()
    if perturbation.donor is not None:
        changed[perturbation.donor] -= 1
    if perturbation.recipient is not None:
        changed[perturbation.recipient] += 1
    return scores.drop(index=list(perturbation.deleted)), {
        identity: capacity for identity, capacity in changed.items() if capacity > 0
    }


def _agreement_change(assigned: pd.Series, baseline: pd.Series, truth: pd.Series) -> dict:
    labelled = assigned.ne(RESERVED_LABEL)
    baseline_labelled = baseline.ne(RESERVED_LABEL)
    right = assigned.eq(truth)
    baseline_right = baseline.eq(truth)
    return {
        "baseline_labelled": int(baseline_labelled.sum()),
        "baseline_coverage": float(baseline_labelled.mean()) if len(assigned) else np.nan,
        "coverage_delta": float(labelled.mean() - baseline_labelled.mean()) if len(assigned) else np.nan,
        "newly_labelled": int((labelled & ~baseline_labelled).sum()),
        "newly_unassigned": int((~labelled & baseline_labelled).sum()),
        "relabelled": int((labelled & baseline_labelled & assigned.ne(baseline)).sum()),
        "corrected": int((right & ~baseline_right).sum()),
        "harmed": int((baseline_right & ~right).sum()),
    }


def robustness_rows(
    ledger: list[tuple[int, Perturbation]], fold: Fold, tool: str, truth: pd.Series, fine: pd.Series,
    scores: pd.DataFrame | None, assignments: dict | None,
) -> list[dict]:
    rows = []
    for ledger_id, perturbation in ledger:
        base = {"ledger_id": ledger_id, "dataset": fold.dataset, "fold": fold.name, "scorer": tool,
                "status": "ok" if assignments is not None else "failed"}
        if assignments is None:
            rows.extend({**base, "baseline": baseline} for baseline in ("original_optimal", "argmax"))
            continue
        remaining, capacities = perturb_inputs(scores, fold.capacities, perturbation)
        survivor_truth = truth.loc[remaining.index]
        survivor_fine = fine.loc[remaining.index]
        optimal = decode(remaining.loc[:, list(capacities)], capacities, "optimal")
        right = optimal.eq(survivor_truth)
        labelled = optimal.ne(RESERVED_LABEL)
        common = {
            **base, "n_cells": len(remaining), "fine_total": int(survivor_fine.sum()),
            "group_total": int((~survivor_fine).sum()),
            "fine_correct": int((right & survivor_fine).sum()),
            "group_correct": int((right & ~survivor_fine).sum()),
            "labelled": int(labelled.sum()),
            "coverage": float(labelled.mean()) if len(labelled) else np.nan,
            "absent_from_surviving_embryo": int((labelled & ~optimal.isin(survivor_truth)).sum()),
        }
        for baseline, original in (
            ("original_optimal", assignments["optimal", "native"]),
            ("argmax", assignments["argmax", "native"]),
        ):
            rows.append({**common, "baseline": baseline,
                         **_agreement_change(optimal, original.loc[remaining.index], survivor_truth)})
    return rows


def prediction_rows(
    fold: Fold, tool: str, seed: int | None, truth: pd.Series, fine: pd.Series,
    assignments: dict | None,
) -> pd.DataFrame:
    frames = []
    for decoder, scale in decoder_keys(tool):
        assigned = None if assignments is None else assignments.get((decoder, scale))
        status = "failed" if assigned is None else "ok"
        if assigned is None:
            assigned = pd.Series(None, index=truth.index, dtype=object)
        labelled = assigned.notna() & assigned.ne(RESERVED_LABEL)
        frames.append(pd.DataFrame({
            "dataset": fold.dataset, "scorer": tool, "decoder": decoder, "scale": scale,
            "seed": seed, "fold": fold.name, "cell_id": truth.index, "label": truth,
            "label_kind": np.where(fine, "fine", "group"), "assigned": assigned,
            "correct": labelled & assigned.eq(truth), "assigned_in_embryo": labelled & assigned.isin(truth),
            "status": status,
        }, columns=PREDICTION_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def metrics(rows: pd.DataFrame, *, truth_labels: list[str] | None = None) -> dict:
    fine = rows["label_kind"].eq("fine")
    right = rows["correct"]
    labelled = rows["status"].eq("ok") & rows["assigned"].notna() & rows["assigned"].ne(RESERVED_LABEL)
    labels = rows["label"].drop_duplicates().tolist() if truth_labels is None else truth_labels
    actual_counts = rows["label"].value_counts().reindex(labels, fill_value=0).to_numpy()
    assigned_counts = rows.loc[labelled, "assigned"].value_counts().reindex(labels, fill_value=0).to_numpy()
    true_positives = rows.loc[right, "label"].value_counts().reindex(labels, fill_value=0).to_numpy()
    denominator = actual_counts + assigned_counts
    recalls = np.divide(true_positives, actual_counts, out=np.zeros(len(labels)), where=actual_counts != 0)
    f1 = np.divide(2 * true_positives, denominator, out=np.zeros(len(labels)), where=denominator != 0)
    return {
        "n_cells": len(rows), "fine_total": int(fine.sum()), "group_total": int((~fine).sum()),
        "fine_correct": int((fine & right).sum()), "group_correct": int((~fine & right).sum()),
        "accuracy": float(right.mean()) if len(rows) else np.nan,
        "balanced_accuracy": float(recalls.mean()) if len(labels) else np.nan,
        "macro_f1": float(f1.mean()) if len(labels) else np.nan,
        "coverage": float(labelled.mean()) if len(rows) else np.nan,
        "assigned_in_embryo": float(rows.loc[labelled, "assigned_in_embryo"].mean()) if labelled.any() else np.nan,
        "successful_folds": int(rows.loc[rows["status"].eq("ok"), "fold"].nunique()),
    }


def sensitivity_deltas(predictions: pd.DataFrame) -> pd.DataFrame:
    cell_keys = [*ROSTER_KEYS, "cell_id"]
    ok = predictions["status"].eq("ok")
    log_rows = predictions.loc[
        ok & predictions["scale"].eq("log"), [*cell_keys, "scale", "decoder", "label_kind", "correct"]
    ]
    native_argmax = predictions.loc[
        ok & predictions["scale"].eq("native") & predictions["decoder"].eq("argmax"),
        [*cell_keys, "correct"],
    ].rename(columns={"correct": "native_correct"})
    paired = log_rows.merge(native_argmax, on=cell_keys, how="inner", validate="many_to_one")
    delta = paired["correct"].astype(int) - paired["native_correct"].astype(int)
    fine = paired["label_kind"].eq("fine")
    paired = paired.assign(delta=delta, fine_delta=delta.where(fine, 0), group_delta=delta.where(~fine, 0))
    return paired.groupby(SUMMARY_KEYS, sort=False, dropna=False, as_index=False).agg(
        paired_cells=("delta", "size"),
        fine_correct_delta_vs_native_argmax=("fine_delta", "sum"),
        group_correct_delta_vs_native_argmax=("group_delta", "sum"),
        accuracy_delta_vs_native_argmax=("delta", "mean"),
    )


def summarize(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = []
    per_embryo = []
    for keys, rows in predictions.groupby(SUMMARY_KEYS, sort=False, dropna=False):
        identity = dict(zip(SUMMARY_KEYS, keys, strict=True))
        labels = rows["label"].drop_duplicates().tolist()
        complete = rows["status"].eq("ok").all()
        overall = metrics(rows, truth_labels=labels)
        overall["expected_folds"] = rows["fold"].nunique()
        if not complete:
            overall.update(dict.fromkeys(AGREEMENT_FIELDS, np.nan))
        summary.append({**identity, "scope": "all_folds", **overall})
        if not complete:
            successful = rows.loc[rows["status"].eq("ok")]
            observed = metrics(successful, truth_labels=labels)
            if successful.empty:
                observed.update(dict.fromkeys(AGREEMENT_FIELDS, np.nan))
            summary.append({**identity, "scope": "successful_folds", **observed,
                            "expected_folds": overall["expected_folds"]})
        for fold, embryo in rows.groupby("fold", sort=False):
            status = embryo["status"].iloc[0]
            fine = embryo["label_kind"].eq("fine")
            per_embryo.append({
                **identity, "fold": fold, "status": status,
                "fine_total": int(fine.sum()), "group_total": int((~fine).sum()),
                "fine_correct": int((fine & embryo["correct"]).sum()) if status == "ok" else np.nan,
                "group_correct": int((~fine & embryo["correct"]).sum()) if status == "ok" else np.nan,
            })
    table = pd.DataFrame(summary).astype({"seed": predictions["seed"].dtype})
    # Both summary scopes describe the same paired cells for these contrasts.
    table = table.merge(sensitivity_deltas(predictions), on=SUMMARY_KEYS, how="left", validate="many_to_one")
    table["paired_cells"] = table["paired_cells"].astype("Int64")
    table.loc[table["scale"].eq("log") & table["paired_cells"].isna(), "paired_cells"] = 0
    return table, pd.DataFrame(per_embryo)


def switch_categories(baseline: pd.DataFrame, optimal: pd.DataFrame) -> pd.Series:
    right_before = baseline["correct"].to_numpy()
    right_after = optimal["correct"].to_numpy()
    same = baseline["assigned"].eq(optimal["assigned"]).to_numpy()
    return pd.Series(np.select(
        [right_before & right_after, ~right_before & right_after, right_before & ~right_after, same],
        ["both_right", "corrected", "harmed", "both_wrong_same"],
        default="both_wrong_changed",
    ), index=baseline.index)


def bootstrap_interval(diff: np.ndarray, n_cells: np.ndarray) -> tuple[float, float]:
    if not len(diff):
        return np.nan, np.nan
    rng = np.random.default_rng(RNG_SEED)
    drawn = rng.integers(len(diff), size=(BOOTSTRAP_RESAMPLES, len(diff)))
    values = diff[drawn].sum(axis=1) / n_cells[drawn].sum(axis=1)
    return tuple(np.percentile(values, [2.5, 97.5]).tolist())


def paired_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    switches = []
    intervals = []
    native = predictions.loc[predictions["scale"].eq("native")]
    for keys, rows in native.groupby(PAIR_KEYS, sort=False, dropna=False):
        identity = dict(zip(PAIR_KEYS, keys, strict=True))
        optimal = rows.loc[rows["decoder"].eq("optimal")].set_index("cell_id")
        expected_folds = optimal["fold"].nunique()
        optimal = optimal.loc[optimal["status"].eq("ok")]
        fold_counts = {"successful_folds": optimal["fold"].nunique(), "expected_folds": expected_folds}
        for decoder in ("argmax", "greedy"):
            baseline = rows.loc[rows["decoder"].eq(decoder)].set_index("cell_id").loc[optimal.index]
            categories = switch_categories(baseline, optimal)
            key = {**identity, "baseline": decoder, "comparison": "optimal", **fold_counts}
            for kind in ("fine", "group"):
                counts = categories.loc[optimal["label_kind"].eq(kind)].value_counts()
                switches.append({**key, "label_kind": kind, **{
                    category: int(counts.get(category, 0)) for category in
                    ("both_right", "corrected", "harmed", "both_wrong_same", "both_wrong_changed")
                }})
            differences = optimal["correct"].astype(int) - baseline["correct"].astype(int)
            embryos = differences.groupby(optimal["fold"], sort=False).agg(["sum", "size"])
            lower, upper = bootstrap_interval(embryos["sum"].to_numpy(), embryos["size"].to_numpy())
            delta = float(differences.mean()) if len(differences) else np.nan
            complete = fold_counts["successful_folds"] == expected_folds
            intervals.append({**key, "scope": "all_folds", "accuracy_delta": delta if complete else np.nan,
                              "ci_lower": lower if complete else np.nan, "ci_upper": upper if complete else np.nan})
            if not complete:
                intervals.append({**key, "scope": "successful_folds", "accuracy_delta": delta,
                                  "ci_lower": lower, "ci_upper": upper})
    return pd.DataFrame(switches), pd.DataFrame(intervals)


def reporting_rule(per_embryo: pd.DataFrame, expected_folds: dict[str, set[str]]) -> dict:
    tools = {}
    mixed_reasons = []
    for tool in R_TOOLS:
        stages = {}
        tool_rows = per_embryo.loc[
            per_embryo["scorer"].eq(tool) & per_embryo["scale"].eq("native")
        ]
        for stage in CY_STAGES:
            rows = tool_rows.loc[tool_rows["dataset"].eq(stage)]
            optimal = rows.loc[rows["decoder"].eq("optimal")].set_index("fold")
            baseline = rows.loc[rows["decoder"].eq("argmax")].set_index("fold")
            expected = expected_folds.get(stage, set())
            missing = (expected - set(optimal.index)) | (expected - set(baseline.index))
            if (
                not expected or set(optimal.index) != expected or set(baseline.index) != expected
                or not optimal.index.is_unique or not baseline.index.is_unique
                or not optimal["status"].eq("ok").all() or not baseline["status"].eq("ok").all()
            ):
                failed = set(rows.loc[rows["status"].eq("failed"), "fold"])
                stages[stage] = {
                    "status": "not_evaluable",
                    "failed_folds": sorted(failed | missing),
                    "conditions": dict.fromkeys(("fine_gain", "embryo_direction", "group_guardrail")),
                }
                continue
            delta = (optimal["fine_correct"] - baseline["fine_correct"]).astype(int)
            improved = int(delta.gt(0).sum())
            worsened = int(delta.lt(0).sum())
            fine_delta = int(delta.sum())
            group_before = int(baseline["group_correct"].sum())
            group_after = int(optimal["group_correct"].sum())
            conditions = {
                "fine_gain": fine_delta > 0,
                "embryo_direction": improved >= worsened,
                "group_guardrail": group_after >= group_before,
            }
            stages[stage] = {
                "status": "pass" if all(conditions.values()) else "fail", "conditions": conditions,
                "fine_argmax": int(baseline["fine_correct"].sum()),
                "fine_optimal": int(optimal["fine_correct"].sum()),
                "fine_delta": fine_delta, "embryos_improved": improved, "embryos_worsened": worsened,
                "embryos_tied": int(delta.eq(0).sum()), "fine_delta_by_embryo": delta.to_dict(),
                "group_argmax": group_before, "group_optimal": group_after,
            }
        statuses = {stage["status"] for stage in stages.values()}
        status = "not_evaluable" if "not_evaluable" in statuses else ("fail" if "fail" in statuses else "pass")
        tools[tool] = {"status": status, "stages": stages}
        if status == "not_evaluable":
            mixed_reasons.append(f"{tool} was not evaluable")
        for stage, outcome in stages.items():
            if outcome["status"] == "fail":
                mixed_reasons.extend(
                    f"{tool} {stage} failed {condition.replace('_', ' ')}"
                    for condition, passed in outcome["conditions"].items() if not passed
                )
    passed = all(tool["status"] == "pass" for tool in tools.values())
    wording = (
        "Adding the composition constraint improved agreement with the published annotation for both "
        "SingleR and Seurat on all three Cole-Yanai stages, without reducing agreement at the group level."
        if passed else f"The results were mixed. {'. '.join(mixed_reasons)}."
    )
    return {"outcome": "both_pass" if passed else "mixed", "tools": tools, "wording": wording}


def imported_rows(root: Path) -> pd.DataFrame:
    directory = root / IMPORT_DIR
    counts = pd.read_csv(directory / "summary.csv").set_index(["dataset", "method"])
    if not counts.index.is_unique:
        raise ValueError("imported summary contains duplicate dataset/method keys")
    frozen = pd.read_csv(directory / "predictions.csv", keep_default_na=False,
                         dtype={key: str for key in ("cell_id", "label", "assigned", "fold")})
    rows = []
    for name in DATASET_ORDER:
        for method in (("M4", "B0", "M10") if name == "T16" else ("B0", "M10")):
            selected = frozen.loc[frozen["dataset"].eq(name) & frozen["method"].eq(method)].copy()
            selected["status"] = "ok"
            selected["correct"] = selected["label"].eq(selected["assigned"])
            selected["assigned_in_embryo"] = selected.groupby("fold", sort=False)["assigned"].transform(
                lambda assigned: assigned.isin(selected.loc[assigned.index, "label"])
            )
            computed = metrics(selected)
            frozen_counts = counts.loc[name, method]
            for key in ("fine_correct", "group_correct", "fine_total", "group_total"):
                if computed[key] != frozen_counts[key]:
                    raise ValueError(f"imported {name}/{method} {key} disagrees with frozen counts")
                computed[key] = int(frozen_counts[key])
            rows.append({
                "dataset": name, "scorer": method, "decoder": "imported", "scale": "imported",
                "seed": None, "scope": "all_folds", "source": "imported", **computed,
            })
    return pd.DataFrame(rows)


def r1_5_table(summary: pd.DataFrame, intervals: pd.DataFrame, imported: pd.DataFrame) -> pd.DataFrame:
    table = summary.loc[
        summary["scorer"].ne("SCANVI") & summary["scope"].eq("all_folds") & summary["scale"].eq("native"),
        [*SUMMARY_KEYS, "scope", "n_cells", "fine_total", "group_total", "successful_folds",
         *AGREEMENT_FIELDS, "coverage"],
    ].copy()
    table["source"] = "M16"
    primary = intervals.loc[
        intervals["baseline"].eq("argmax") & intervals["scope"].eq("all_folds") & intervals["scorer"].ne("SCANVI"),
        ["dataset", "scorer", "ci_lower", "ci_upper"],
    ]
    table = table.merge(primary, on=["dataset", "scorer"], how="left", validate="many_to_one")
    table.loc[table["decoder"].ne("optimal"), ["ci_lower", "ci_upper"]] = np.nan
    table = pd.concat([table, imported], ignore_index=True)
    table["footnote"] = R1_5_FOOTNOTE
    return table


def scanvi_ranges(summary: pd.DataFrame) -> pd.DataFrame:
    scans = summary.loc[summary["scorer"].eq("SCANVI") & summary["scope"].eq("all_folds")]
    ranges = []
    for name in DATASET_ORDER:
        for decoder in ("argmax", "greedy", "optimal"):
            rows = scans.loc[scans["dataset"].eq(name) & scans["decoder"].eq(decoder)]
            successful = rows.loc[rows["successful_folds"].eq(rows["expected_folds"])]
            counts = {"dataset": name, "decoder": decoder, "successful_seeds": len(successful),
                      "expected_seeds": len(SEEDS) if name in CY_STAGES else 0}
            for metric in (*AGREEMENT_FIELDS, "coverage"):
                ranges.append({
                    **counts, "metric": metric,
                    "status": ("not_applicable" if name not in CY_STAGES else
                               ("ok" if len(successful) else "failed")),
                    "min": successful[metric].min() if len(successful) else np.nan,
                    "max": successful[metric].max() if len(successful) else np.nan,
                })
    return pd.DataFrame(ranges)


def checked_hashes(root: Path, expected: dict[str, str]) -> dict[str, str]:
    observed = {}
    for filename, digest in expected.items():
        path = root / filename
        if not path.is_file():
            raise RuntimeError(f"frozen file is missing: {filename}")
        observed[filename] = _sha256(path)
        if observed[filename] != digest:
            raise RuntimeError(f"frozen file SHA-256 mismatch: {filename}")
    return observed


def incomplete_path(output: Path) -> Path:
    return output.with_name(f".{output.name}-incomplete")


def check_entry(root: Path, output: Path) -> dict:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    commit = git("rev-parse", "--verify", "HEAD")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("working tree is dirty")
    for path in (output, incomplete_path(output)):
        if path.exists() or path.is_symlink():
            raise RuntimeError(f"output already exists: {path}")
    documents = checked_hashes(root, SPECIFICATION_EXTRACTS)
    observed = checked_hashes(root, INPUT_SHA256)
    if version("scipy") != "1.18.1":
        raise RuntimeError("SciPy version differs from the frozen M10 manifest")
    if version("pandas") != "3.1.0":
        raise RuntimeError("pandas 3.1.0 is required (see requirements-analysis.txt)")
    return {"commit": commit, "dirty": False, "specification_extracts_sha256": documents,
            "hash_allowlist": INPUT_SHA256, "input_sha256": observed}


def docker_metadata(root: Path, expected_image_id: str, *, hash_archive: bool) -> dict:
    if expected_image_id != R_SCORER_ID:
        raise RuntimeError("R image ID differs from the registered scoring image ID")
    actual = subprocess.check_output(
        ["docker", "image", "inspect", expected_image_id, "--format", "{{.Id}} {{.Os}}/{{.Architecture}}"],
        text=True,
    ).strip()
    if actual != f"{expected_image_id} {R_PLATFORM}":
        raise RuntimeError("R image ID or platform differs from the manifest requirement")
    layers = subprocess.check_output(
        ["docker", "image", "inspect", R_ENV_ID, expected_image_id, "--format", "{{json .RootFS.Layers}}"],
        text=True,
    ).splitlines()
    environment_layers, scorer_layers = map(json.loads, layers)
    if scorer_layers[:-1] != environment_layers:
        raise RuntimeError("R scoring image was not derived from the frozen environment image")
    path = root / R_DIR
    script_checksum = subprocess.check_output(
        docker_run(expected_image_id, "sha256sum", R_SCRIPT), text=True,
    ).split()[0]
    if script_checksum != _sha256(path / "score_singler_seurat.R"):
        raise RuntimeError("R image does not contain the working tree's scoring script")
    r_info = subprocess.check_output(
        docker_run(expected_image_id, "Rscript", "-e",
                   'suppressPackageStartupMessages({library(SingleR); library(Seurat)}); '
                   'p <- installed.packages(); versions <- as.list(setNames(p[, "Version"], p[, "Package"])); '
                   'cat(jsonlite::toJSON(list(r_version=as.character(getRversion()), '
                   'sessionInfo=capture.output(sessionInfo()), '
                   'versions=versions), auto_unbox=TRUE))'),
        text=True,
    )
    info = json.loads(r_info)
    lock = json.loads((path / "renv.lock").read_text(encoding="utf-8"))
    if info.get("r_version") != lock["R"]["Version"]:
        raise RuntimeError("R version differs from renv.lock")
    for package in R_LOCK_PACKAGES:
        if info["versions"].get(package) != lock["Packages"][package]["Version"]:
            raise RuntimeError(f"{package} version differs from renv.lock")
    archive_sha256 = None
    if hash_archive:
        digest = hashlib.sha256()
        with subprocess.Popen(["docker", "save", expected_image_id], stdout=subprocess.PIPE) as process:
            for chunk in iter(lambda: process.stdout.read(1024 * 1024), b""):
                digest.update(chunk)
            if process.wait() != 0:
                raise RuntimeError("docker save failed")
        archive_sha256 = digest.hexdigest()
    return {
        "image_id": expected_image_id, "platform": R_PLATFORM, "base_digest": R_BASE_DIGEST,
        "base_digest_source": "frozen_build_time_constant",
        "environment_image_id": R_ENV_ID,
        "dockerfile_sha256": _sha256(path / "Dockerfile"), "renv_lock_sha256": _sha256(path / "renv.lock"),
        "docker_save_sha256": archive_sha256, "session_info": info["sessionInfo"],
        "r_version": info["r_version"], "versions": info["versions"],
    }


def scvi_metadata(python: Path, requirements: Path) -> dict:
    metadata = subprocess.check_output(
        [str(python), "-c",
         "import json, platform; from importlib.metadata import distributions; "
         "print(json.dumps({'python': platform.python_version(), "
         "'packages': {d.metadata['Name']: d.version for d in distributions() if d.metadata['Name']}}))"],
        text=True,
    )
    info = json.loads(metadata)
    installed = {name.lower().replace("_", "-"): v for name, v in info["packages"].items()}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, expected = line.strip().split("==")
        if installed.get(name.lower().replace("_", "-")) != expected:
            raise RuntimeError(f"scANVI environment differs from frozen requirements for {name}")
    info["requirements_sha256"] = _sha256(requirements)
    return info


def run_folds(
    datasets: list[Dataset], scratch: Path, root: Path, image_id: str, scvi_python: Path,
    *, output: Path | None, progress: FoldProgress | None = None,
) -> dict:
    smoke = output is None
    if progress is None:
        progress = FoldProgress()
    folds = {dataset.name: make_folds(dataset) for dataset in datasets}
    ledger = [] if smoke else build_ledger(datasets, folds)
    ledger_by_fold = {}
    for ledger_id, perturbation in enumerate(ledger, start=1):
        ledger_by_fold.setdefault((perturbation.dataset, perturbation.fold), []).append((ledger_id, perturbation))

    raw = None
    duplicate_count = None
    counts_error = None
    cy_cells = [cell for dataset in datasets if dataset.name in CY_STAGES for cell in dataset.cells.index]
    if cy_cells:
        try:
            raw, duplicate_count = load_raw_counts(root / RAW_COUNTS, cy_cells)
        except Exception as exc:
            counts_error = failure(exc, "invalid_raw_counts")

    params, predictions, robustness, log_failures = [], [], [], []
    for dataset in datasets:
        fine = None if smoke else _metric_masks(dataset)[0]
        for index, fold in enumerate(folds[dataset.name]):
            with tempfile.TemporaryDirectory(prefix=f"{dataset.name}-{index}-", dir=scratch) as folder:
                work = Path(folder)
                results = {(tool, None): result for tool, result in python_scores(dataset, fold).items()}
                results.update({(tool, None): result for tool, result in run_r(image_id, work / "r", dataset, fold).items()})
                if dataset.name in CY_STAGES:
                    scan_work = work / "scanvi"
                    input_failure = counts_error
                    if input_failure is None:
                        try:
                            scan_work.mkdir()
                            write_scanvi_inputs(scan_work, raw, fold)
                        except Exception as exc:
                            input_failure = failure(exc, "invalid_scanvi_input")
                    for seed in SEEDS:
                        results["SCANVI", seed] = (
                            input_failure if input_failure is not None else
                            run_scanvi_seed(scvi_python, scan_work, fold, seed)
                        )

                for tool, seed in roster(dataset.name):
                    key = {"dataset": dataset.name, "scorer": tool, "fold": fold.name, "seed": seed}
                    result = results.get((tool, seed), Scored(code="missing_output", exception_class="MissingOutput"))
                    assignments = None
                    if result.code is None:
                        try:
                            assignments = decode_result(result, fold, tool)
                        except Exception as exc:
                            error = failure(exc, "decoder_error")
                            result = replace(result, code=error.code, exception_class=error.exception_class)
                    if assignments is not None and any(scale == "log" for _, scale in decoder_keys(tool)):
                        try:
                            assignments.update(decode_result(result, fold, tool, scale="log"))
                        except Exception as exc:
                            diagnostic = {
                                **key, "status": "failed", "code": "log_decoder_error",
                                "exception_class": type(exc).__name__, "scale": "log",
                            }
                            log_failures.append(diagnostic)
                            if smoke:
                                result = replace(result, code=diagnostic["code"],
                                                 exception_class=diagnostic["exception_class"])
                    status = "ok" if assignments is not None and result.code is None else "failed"
                    progress.statuses.append({**key, "status": status, "code": result.code,
                                              "exception_class": result.exception_class})
                    process = ("R_worker" if tool in R_TOOLS else
                               ("scANVI_worker" if tool == "SCANVI" else "orchestrator"))
                    progress.timing.append({**key, "status": status, "process": process,
                                            "seconds": result.seconds, "peak_bytes": result.peak_bytes})
                    if smoke:
                        continue
                    if result.params:
                        params.append({**key, "params": result.params})
                    truth = dataset.cells.loc[fold.target, "label"].astype(str)
                    fold_fine = fine.loc[fold.target]
                    predictions.append(prediction_rows(fold, tool, seed, truth, fold_fine, assignments))
                    if assignments is not None:
                        path = score_path(output, dataset.name, tool, fold.name, seed)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        write_matrix(path, result.scores, "cell_id")
                    if tool in ROBUST_TOOLS:
                        robustness.extend(robustness_rows(
                            ledger_by_fold[dataset.name, fold.name], fold, tool, truth, fold_fine,
                            result.scores, assignments,
                        ))
    return {"statuses": progress.statuses, "timing": progress.timing, "ledger": ledger,
            "robustness": robustness, "predictions": predictions, "params": params,
            "duplicate_gene_rows": duplicate_count, "log_failures": log_failures}


def score_path(output: Path, dataset: str, scorer: str, fold: str, seed: int | None) -> Path:
    stem = fold if seed is None else f"{fold}_seed{seed}"
    return output / "scores" / dataset / scorer / f"{stem}.csv"


def reconcile_outputs(
    datasets: list[Dataset], output: Path, statuses: list[dict], predictions: pd.DataFrame,
    log_failures: list[dict],
) -> dict[str, set[str]]:
    cells_by_fold = {
        (dataset.name, fold): ids.tolist()
        for dataset in datasets
        for fold, ids in dataset.cells.groupby(dataset.cells["sample_id"].astype(str), sort=False).groups.items()
    }
    expected = {
        (dataset, tool, fold, seed)
        for dataset, fold in cells_by_fold for tool, seed in roster(dataset)
    }
    status_by_key = {tuple(row[field] for field in ROSTER_KEYS): row["status"] for row in statuses}
    if (
        len(status_by_key) != len(statuses) or status_by_key.keys() != expected
        or not set(status_by_key.values()) <= {"ok", "failed"}
    ):
        raise RuntimeError("M16 output reconciliation failed for fold statuses")

    log_keys = {tuple(row[field] for field in ROSTER_KEYS) for row in log_failures}
    if len(log_keys) != len(log_failures) or any(
        status_by_key.get(key) != "ok" or ("optimal", "log") not in decoder_keys(key[1])
        for key in log_keys
    ):
        raise RuntimeError("M16 output reconciliation failed for log diagnostics")

    expected_rows = Counter(
        (*key, decoder, scale, cell, "failed" if scale == "log" and key in log_keys else status)
        for key, status in status_by_key.items()
        for decoder, scale in decoder_keys(key[1])
        for cell in cells_by_fold[key[0], key[2]]
    )
    actual_rows = Counter(
        (*row[:3], None if pd.isna(row[3]) else row[3], *row[4:])
        for row in predictions.loc[:, [*ROSTER_KEYS, "decoder", "scale", "cell_id", "status"]]
        .itertuples(index=False, name=None)
    )
    if actual_rows != expected_rows:
        raise RuntimeError("M16 output reconciliation failed for prediction rows")

    expected_files = {score_path(output, *key) for key, status in status_by_key.items() if status == "ok"}
    actual_files = {path for path in (output / "scores").rglob("*") if path.is_file()}
    if actual_files != expected_files:
        raise RuntimeError("M16 output reconciliation failed for score files")
    return {name: {fold for dataset, fold in cells_by_fold if dataset == name} for name in CY_STAGES}


def formal_run(
    root: Path, output: Path, manifest: dict, image_id: str, scvi_python: Path
) -> None:
    incomplete = incomplete_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    incomplete.mkdir()
    try:
        datasets = load_real_datasets(root)
        with tempfile.TemporaryDirectory(prefix="m16-workers-", dir=Path("/tmp").resolve()) as scratch:
            run = run_folds(datasets, Path(scratch), root, image_id, scvi_python, output=incomplete)
        predictions = pd.concat(run["predictions"], ignore_index=True)
        predictions["seed"] = predictions["seed"].astype("Int64")
        expected_folds = reconcile_outputs(datasets, incomplete, run["statuses"], predictions, run["log_failures"])
        summary, per_embryo = summarize(predictions)
        switches, bootstrap = paired_tables(predictions)
        failures = pd.DataFrame(
            [dict(row, scale="native") for row in run["statuses"] if row["status"] == "failed"]
            + run["log_failures"], columns=FAILURE_COLUMNS,
        )
        timing = pd.DataFrame(run["timing"])
        timing["seed"] = timing["seed"].astype("Int64")
        ledger = pd.DataFrame([
            {"ledger_id": index, "dataset": p.dataset, "fold": p.fold, "perturbation": p.code,
             "replicate": p.replicate, "deleted_cells": json.dumps(p.deleted), "donor": p.donor,
             "recipient": p.recipient}
            for index, p in enumerate(run["ledger"], start=1)
        ])
        tables = {
            "predictions": predictions, "summary": summary, "per_embryo": per_embryo,
            "switches": switches, "bootstrap": bootstrap, "robustness": pd.DataFrame(run["robustness"]),
            "perturbation_ledger": ledger, "r1_5_table": r1_5_table(summary, bootstrap, imported_rows(root)),
            "scanvi_seed_ranges": scanvi_ranges(summary), "timing": timing,
            "failures": failures.assign(seed=lambda x: x.seed.astype("Int64")),
        }
        for name, rows in tables.items():
            rows.to_csv(incomplete / f"{name}.csv", index=False)
        write_json(incomplete / "reporting_rule.json", reporting_rule(per_embryo, expected_folds))
        manifest["parameters"] = {
            "markers_per_identity": 20, "standardizer_clip": 10.0, "softmax_temperature": 1.0,
            "log_epsilon": LOG_EPSILON, "resampling_seed": RNG_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "robustness_replicates": PERTURBATION_REPLICATES,
            "singler_de_method": "wilcox", "singler_prune": False,
            "seurat_variable_features": 2000, "seurat_feature_selection": "dispersion",
            "seurat_reduction": "pcaproject", "seurat_reference_reduction": "pca",
            "scanvi_seeds": list(SEEDS), "scanvi_train_size": 1.0, "scvi_latent_dims": 10,
            "requested_scvi_epochs": 200, "requested_scanvi_epochs": 100,
            "raw_counts_duplicate_gene_rows_removed": run["duplicate_gene_rows"],
            "per_worker": run["params"],
        }
        manifest["notes"] = {
            "robustness": "Frozen scores omit query-set effects on Seurat votes and CH_L column normalization.",
            "scanvi": "Semi-supervised fits use held-out expression with labels masked as Unknown. T16 is not applicable.",
            "timing": "Python scorer time includes shared M10 fitting. Orchestrator peaks are cumulative process high-water marks.",
            "successful_folds": "Macro metrics use the full-dataset truth-label set.",
            "r1_5": R1_5_FOOTNOTE,
        }
        manifest["output_sha256"] = {
            path.relative_to(incomplete).as_posix(): _sha256(path)
            for path in sorted(incomplete.rglob("*")) if path.is_file()
        }
        write_json(incomplete / "run_manifest.json", manifest)
        if output.exists() or output.is_symlink():
            raise RuntimeError("output appeared during the benchmark")
        incomplete.rename(output)
    finally:
        if incomplete.exists():
            shutil.rmtree(incomplete)


def permuted_smoke(root: Path, image_id: str, scvi_python: Path) -> int:
    rng = np.random.default_rng(1)
    scratch = None
    code = None
    progress = FoldProgress()
    try:
        with tempfile.TemporaryDirectory(prefix="m16-permuted-", dir=Path("/tmp").resolve()) as scratch:
            datasets = [permute_labels(dataset, rng) for dataset in load_real_datasets(root)]
            run_folds(datasets, Path(scratch), root, image_id, scvi_python, output=None, progress=progress)
        exit_status = int(any(row["status"] == "failed" for row in progress.statuses))
    except Exception:
        code, exit_status = "smoke_error", 1
    print(json.dumps({
        "exit_status": exit_status,
        "code": code,
        "fold_status": [{key: row[key] for key in (*ROSTER_KEYS, "status", "code")}
                        for row in progress.statuses],
        "runtimes": [{key: row[key] for key in (*ROSTER_KEYS, "status", "seconds")}
                     for row in progress.timing],
        "temporary_outputs_deleted": scratch is None or not Path(scratch).exists(),
    }, indent=2))
    return exit_status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--formal", action="store_true", help="Run the benchmark on the real labels")
    mode.add_argument("--permuted-smoke", action="store_true", help="Preflight with labels permuted within embryos; outputs are deleted")
    parser.add_argument("--r-image-id", required=True, help="Full ID of the R scoring image")
    args = parser.parse_args()
    output = ROOT / "runs/m16_constraint_benchmark"
    scvi_python = ROOT / ".venv-scvi/bin/python"
    try:
        manifest = check_entry(ROOT, output)
        manifest["R"] = docker_metadata(ROOT, args.r_image_id, hash_archive=args.formal)
        manifest["scANVI_environment"] = scvi_metadata(scvi_python, ROOT / SCVI_REQUIREMENTS)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"M16 entry gate failed: {exc}\n")
    if args.permuted_smoke:
        return permuted_smoke(ROOT, args.r_image_id, scvi_python)
    manifest["Python"] = {
        "python": platform.python_version(),
        "packages": {distribution.metadata["Name"]: distribution.version
                     for distribution in distributions() if distribution.metadata["Name"]},
    }
    formal_run(ROOT, output, manifest, args.r_image_id, scvi_python)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
