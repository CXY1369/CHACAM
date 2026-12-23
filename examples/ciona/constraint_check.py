"""M17 descriptive composition-constraint check on dissection labels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib.metadata import distributions, version
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

if __package__:
    from .convert_ilsley2020 import IDENTITIES, ORDER_SEED, SOURCE_FILES, quiet_output
else:
    from convert_ilsley2020 import IDENTITIES, ORDER_SEED, SOURCE_FILES, quiet_output

LEGACY = Path(__file__).resolve().parents[1] / "c_elegans"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

# The frozen scripts import their siblings as top-level modules.
import constraint_benchmark as m16  # noqa: E402
from m16_score_io import read_keyed_csv, validate_scores, write_json, write_matrix  # noqa: E402
from stage1_benchmark import Dataset, _metric_masks, _sha256, sign_flip_p  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# Published scientific extract (it covers both amendments), not the original internal files.
SPEC = "specifications/composition_constraint_ciona.md"
SPEC_SHA256 = "376b1571f325a196fb5a286629bb77d0af31a0d28ec33f919cba44118d559d3b"
SOURCE = Path("data/reference/ciona_ilsley2020")
DERIVED = Path("data/reference/derived_ciona")
OUTPUT = Path("runs/m17_ciona_constraint")
DATASETS = {"CI16H": "hiseq", "CI16M": "miseq"}
FOLDS = ("E1", "E2", "E3", "E4")
CELL_IDS = [f"C{i:02d}" for i in range(1, 33)]
SISTER_PAIRS = tuple(map(frozenset, (
    ("A5.1", "A5.2"), ("a5.3", "a5.4"), ("B5.1", "B5.2"), ("b5.3", "b5.4"),
)))
DERIVED_FILES = ("cells.csv", "expression.csv", "counts.csv", "gene_ids.csv", "conversion_report.json")
ARTIFACTS = (
    SOURCE / "SOURCE.md", SOURCE / "SHA256SUMS", DERIVED / "SHA256SUMS",
    DERIVED / "column_map.json", DERIVED / "crosswalk.csv",
    *(DERIVED / name / "conversion_report.json" for name in DATASETS.values()),
)
REQUIRED_INPUTS = {
    str(path) for path in (
        *ARTIFACTS, *(SOURCE / name for name in SOURCE_FILES),
        *(DERIVED / platform_name / name for platform_name in DATASETS.values() for name in DERIVED_FILES),
    )
}
# Fixed after the blinded intake and before the formal run.
INPUT_SHA256: dict[str, str] = {
    "data/reference/ciona_ilsley2020/E-MTAB-6117.idf.txt": "caa13d0ef4ef266070482875fcc4d664ac397217009ad1f1f3f7443ba0e7007d",
    "data/reference/ciona_ilsley2020/E-MTAB-6117.sdrf.txt": "0b87bdef2e05f9e61eb7719e455161d95ae55899f2d66bad34e0db6664d8aeb3",
    "data/reference/ciona_ilsley2020/HiSeqCountData.tsv": "08222129e151e34d0be13aaa3bad55ff3e69da12e517472f8529fa3e34ebdc9a",
    "data/reference/ciona_ilsley2020/MiSeqCountData.tsv": "72bd1f61bf3b5f287a9f21a8482abcc3a8acc7be3904f02d3cb108ac7d6e51c6",
    "data/reference/ciona_ilsley2020/SHA256SUMS": "5cc48e0369f6520561d1d0f1d7e0257cb4963e001636f6a672df3c9b8b1872ae",
    "data/reference/ciona_ilsley2020/SOURCE.md": "a821693070f6d8212e8157fcf7b9a76ea2bb6ab0f14ad9715bfa0ee05fbdcaca",
    "data/reference/derived_ciona/SHA256SUMS": "c246618cd75bf129690f6e3340b6aa0f535aa98e42a4dc84d56663d8554d36bf",
    "data/reference/derived_ciona/column_map.json": "82f1ce098b1ab3a2d03f182119a8150c7b2936516d457a77ad37c3a4f06ec787",
    "data/reference/derived_ciona/crosswalk.csv": "33c0fb03454e9dd8de140e1b769c6cc995b5f74f78f56838769eff02fe7ba63a",
    "data/reference/derived_ciona/hiseq/cells.csv": "841f057bae7f187d24e2c27e0e1466782cae884fc6f017a64cdb489e45844799",
    "data/reference/derived_ciona/hiseq/conversion_report.json": "82e35329910eb23ce698bcdc9de0922963555b36256d5d804847db47857adb4f",
    "data/reference/derived_ciona/hiseq/counts.csv": "5d25405d4f56eb8d0f018ff11d66ab6c80c87420f8348349cd0aa450025577ca",
    "data/reference/derived_ciona/hiseq/expression.csv": "2c7230dee51a75c1495a5b9671a07aea97cd992be9bc15d3152932fe11dbfc3c",
    "data/reference/derived_ciona/hiseq/gene_ids.csv": "a312616cc1cc114023588750caef37cb76c9273a0d436305f63416c000d1eba5",
    "data/reference/derived_ciona/miseq/cells.csv": "c9e0fba227eb8ecb61f821b4b4dfee0cf2c5aa4f224afea004a472ce7853da2f",
    "data/reference/derived_ciona/miseq/conversion_report.json": "cc0a19bb3ee625a97b4c72ddcac9693783b57406fee3ffc2144d4ead8137d6f1",
    "data/reference/derived_ciona/miseq/counts.csv": "fb8fa2145cbd70ff96ac7372ffb0ff77723b0763f1bb1ef2cc72600abb81a9cf",
    "data/reference/derived_ciona/miseq/expression.csv": "021677b34a15c27815202115bb3846eed5337c2ef66a00a59881cd8b4642055c",
    "data/reference/derived_ciona/miseq/gene_ids.csv": "a312616cc1cc114023588750caef37cb76c9273a0d436305f63416c000d1eba5",
}

TIE_FIELDS = (
    "top2_tied_rows", "argmax_min", "argmax_max", "n_cooptimal", "optimal_min", "optimal_max",
    "registered_argmax", "registered_optimal",
)
UNIT_KEYS = ["dataset", "scorer", "seed", "decoder", "scale"]
TOOLS = {"SR": "SingleR", "SU": "Seurat", "CH_L": "CHACAM's own scores"}
SAFE_FOLD_CODES = m16.ALLOWED_CODES | {
    "missing_output", "invalid_status", "invalid_output", "invalid_raw_counts", "invalid_scanvi_input",
    "decoder_error", "log_decoder_error",
}
ROBUSTNESS_FIELDS = (
    "ledger_id", "dataset", "fold", "scorer", "status", "n_cells", "fine_total", "group_total",
    "fine_correct", "group_correct", "labelled", "coverage", "absent_from_surviving_embryo",
    "baseline", "baseline_labelled", "baseline_coverage", "coverage_delta", "newly_labelled",
    "newly_unassigned", "relabelled", "corrected", "harmed",
)
LEADS = {
    1: "The composition constraint did not consistently improve agreement with the dissection labels.",
    2: "Neither primary tool could be evaluated.",
    4: (
        "On *Ciona* embryos whose blastomeres were identified at dissection, before expression was "
        "measured, optimal assignment under the known composition agreed with the dissection labels "
        "more often than argmax for both SingleR and Seurat (four embryos; descriptive)."
    ),
}


class Stop(RuntimeError):
    """A fixed code suitable for the public command's output."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def load_datasets(root: Path) -> list[Dataset]:
    datasets = []
    for name, platform_name in DATASETS.items():
        directory = root / DERIVED / platform_name
        cells = read_keyed_csv(directory / "cells.csv", value_type=str)
        expression = read_keyed_csv(directory / "expression.csv", value_type=str).astype(float)
        if (
            cells.index.name != "cell_id" or expression.index.name != "cell_id"
            or cells.index.tolist() != CELL_IDS
            or list(cells.columns) != ["sample_id", "label", "label_kind", "s4_state", "platform"]
            or cells["sample_id"].tolist() != [fold for fold in FOLDS for _ in range(8)]
            or not cells["label_kind"].eq("fine").all()
            or not cells["label"].eq(cells["s4_state"]).all()
            or not cells["platform"].eq(platform_name).all()
            or any(set(rows["label"]) != set(IDENTITIES) for _, rows in cells.groupby("sample_id"))
        ):
            raise Stop("invalid_derived_cells")
        dataset = Dataset(name, expression, cells)
        dataset.validate()
        datasets.append(dataset)
    if not datasets[0].cells.drop(columns="platform").equals(datasets[1].cells.drop(columns="platform")):
        raise Stop("paired_cells_mismatch")
    return datasets


def load_raw_counts(root: Path, dataset: Dataset) -> pd.DataFrame:
    path = root / DERIVED / DATASETS[dataset.name] / "counts.csv"
    counts = read_keyed_csv(path, value_type=str)
    if (
        counts.index.name != "gene_id" or counts.index.tolist() != dataset.expression.columns.tolist()
        or counts.columns.tolist() != dataset.cells.index.tolist()
    ):
        raise Stop("invalid_raw_counts")
    # HTSeq counts are integers. Parse directly to preserve them through worker serialization.
    counts = counts.astype(object).map(int)
    if (counts < 0).any().any() or not (counts > 0).any(axis=0).all():
        raise Stop("invalid_raw_counts")
    return counts


def roster(dataset: str) -> list[tuple[str, int | None]]:
    if dataset not in DATASETS:
        raise ValueError("unknown M17 dataset")
    return [
        *((tool, None) for tool in (*m16.PYTHON_TOOLS, *m16.R_TOOLS)),
        *(("SCANVI", seed) for seed in m16.SEEDS),
    ]


def roster_key(row: dict) -> tuple:
    return tuple(row[field] for field in m16.ROSTER_KEYS)


def expected_roster() -> set[tuple]:
    return {
        (dataset, tool, fold, seed)
        for dataset, fold in product(DATASETS, FOLDS) for tool, seed in roster(dataset)
    }


def build_ledger(folds: dict[str, list[m16.Fold]]) -> list[m16.Perturbation]:
    ledger = []
    for dataset in DATASETS:
        for fold in folds[dataset]:
            for k in (1, 2):
                for replicate, cells in enumerate(combinations(fold.target, k), 1):
                    ledger.append(m16.Perturbation(dataset, fold.name, f"DEL{k}", replicate, deleted=cells))
            for replicate, (donor, recipient) in enumerate(permutations(fold.identities, 2), 1):
                ledger.append(m16.Perturbation(dataset, fold.name, "MOVE", replicate,
                                               donor=donor, recipient=recipient))
            for replicate, recipient in enumerate(fold.identities, 1):
                ledger.append(m16.Perturbation(dataset, fold.name, "PLUS", replicate, recipient=recipient))
    return ledger


@lru_cache(maxsize=1)
def matching_indices() -> np.ndarray:
    return np.asarray(list(permutations(range(len(IDENTITIES)))), dtype=np.intp)


def tied(scores: np.ndarray, maximum: np.ndarray | float) -> np.ndarray:
    return maximum - scores <= 1e-12 * np.maximum(1.0, np.abs(maximum))


def tie_diagnostics(
    scores: pd.DataFrame, fold: m16.Fold, truth: pd.Series, assignments: dict,
) -> dict:
    ordered = validate_scores(scores, fold.target, fold.identities)
    values = ordered.to_numpy()
    if values.shape != (8, 8) or set(fold.capacities.values()) != {1}:
        raise AssertionError("tie diagnostics require a complete 8 × 8 assignment")
    true_columns = ordered.columns.get_indexer(truth.loc[fold.target])
    if (true_columns < 0).any():
        raise AssertionError("truth outside fold identities")
    row_numbers = np.arange(8)
    maxima = values.max(axis=1)
    tied_to_max = tied(values, maxima[:, None])
    truth_in_max = tied_to_max[row_numbers, true_columns]
    second_largest = np.partition(values, -2, axis=1)[:, -2]
    argmax_min = int((truth_in_max & (tied_to_max.sum(axis=1) == 1)).sum())
    argmax_max = int(truth_in_max.sum())

    candidates = matching_indices()
    matching_scores = values[row_numbers, candidates]
    totals = np.fromiter(map(math.fsum, matching_scores), dtype=float, count=len(candidates))
    cooptimal = candidates[tied(totals, totals.max())]
    correct = (cooptimal == true_columns).sum(axis=1)
    optimal_min, optimal_max = int(correct.min()), int(correct.max())
    registered_argmax = int(assignments["argmax", "native"].eq(truth).sum())
    registered_optimal = int(assignments["optimal", "native"].eq(truth).sum())
    assert argmax_min <= registered_argmax <= argmax_max
    assert optimal_min <= registered_optimal <= optimal_max
    return dict(
        top2_tied_rows=int(tied(second_largest, maxima).sum()),
        argmax_min=argmax_min, argmax_max=argmax_max, n_cooptimal=len(cooptimal),
        optimal_min=optimal_min, optimal_max=optimal_max,
        registered_argmax=registered_argmax, registered_optimal=registered_optimal,
    )


def signflip(differences: list[int]) -> dict:
    return {
        "sum": sum(differences), "n_plus": sum(d > 0 for d in differences),
        "n_minus": sum(d < 0 for d in differences), "fraction": sign_flip_p(differences),
        "floor": 2.0 ** -sum(d != 0 for d in differences),
    }


def paired_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    switches, sign_flips = [], []
    native = predictions.loc[predictions["scale"].eq("native")]
    for keys, rows in native.groupby(m16.PAIR_KEYS, sort=False, dropna=False):
        identity = dict(zip(m16.PAIR_KEYS, keys, strict=True))
        optimal = rows.loc[rows["decoder"].eq("optimal") & rows["status"].eq("ok")].set_index("cell_id")
        for decoder in ("argmax", "greedy"):
            baseline = rows.loc[rows["decoder"].eq(decoder) & rows["status"].eq("ok")].set_index("cell_id")
            paired = optimal.loc[optimal.index.intersection(baseline.index)]
            baseline = baseline.loc[paired.index]
            counts = m16.switch_categories(baseline, paired).value_counts()
            deltas = paired["correct"].astype(int) - baseline["correct"].astype(int)
            d_e = deltas.groupby(paired["fold"], sort=False).sum().to_dict()
            if any(paired.groupby("fold").size() != 8):
                raise AssertionError("paired fold is incomplete")
            switches.append({
                **identity, "baseline": decoder, "comparison": "optimal", "successful_folds": len(d_e),
                "expected_folds": len(FOLDS), "label_kind": "fine",
                **{category: int(counts.get(category, 0)) for category in (
                    "both_right", "corrected", "harmed", "both_wrong_same", "both_wrong_changed",
                )},
            })
            pooled = signflip([int(d_e[fold]) for fold in FOLDS]) if len(d_e) == len(FOLDS) else dict.fromkeys(
                ("sum", "n_plus", "n_minus", "fraction", "floor")
            )
            sign_flips.append({
                **identity, "comparison": f"optimal-{decoder}",
                **{f"d_{fold}": d_e.get(fold) for fold in FOLDS}, **pooled,
            })
    return pd.DataFrame(switches), pd.DataFrame(sign_flips)


def confusion_table(predictions: pd.DataFrame) -> pd.DataFrame:
    output = []
    for keys, rows in predictions.groupby(UNIT_KEYS, sort=False, dropna=False):
        identity = dict(zip(UNIT_KEYS, keys, strict=True))
        complete = rows["status"].eq("ok").all()
        counts = Counter(zip(rows["label"], rows["assigned"], strict=True))
        output.extend({
            **identity, "truth": truth, "assigned": assigned,
            "count": counts[truth, assigned] if complete else None,
            "sister_pair": frozenset((truth, assigned)) in SISTER_PAIRS,
        } for truth, assigned in product(IDENTITIES, repeat=2))
    return pd.DataFrame(output)


def ciona_table(summary: pd.DataFrame) -> pd.DataFrame:
    cols = [*UNIT_KEYS, "successful_folds", "fine_correct", "accuracy",
            "balanced_accuracy", "macro_f1", "coverage"]
    return (summary.loc[summary["scope"].eq("all_folds"), cols]
            .rename(columns={"fine_correct": "correct"}).assign(group=pd.NA))


def scanvi_ranges(summary: pd.DataFrame) -> pd.DataFrame:
    rows = summary.loc[summary["scorer"].eq("SCANVI") & summary["scope"].eq("all_folds")]
    output = []
    for (dataset, decoder), group in rows.groupby(["dataset", "decoder"], sort=False):
        complete = group.loc[group["successful_folds"].eq(len(FOLDS))]
        for metric in (*m16.AGREEMENT_FIELDS, "coverage"):
            values = complete[metric] if metric != "group_correct" else pd.Series(dtype=float)
            output.append({
                "dataset": dataset, "decoder": decoder, "successful_seeds": len(complete),
                "expected_seeds": len(m16.SEEDS), "metric": metric,
                "status": "failed" if complete.empty else "ok",
                "min": values.min(), "max": values.max(),
            })
    return pd.DataFrame(output)


def evaluator_sentence(tool: str, result: dict) -> str:
    name = TOOLS[tool]
    outcome = result["outcome"]
    a, o = result["A"], result["O"]
    comparison = f"({o} vs {a} of 32)"
    if outcome == "not evaluable":
        failures = ", ".join(f"{code} ({fold})" for fold, code in result["failed_folds"].items())
        return f"{name} could not be evaluated: {failures}."
    prefix = f"For {name}, "
    if outcome == "worse":
        return prefix + ("in the registered order, optimal assignment agreed with fewer dissection labels "
                         f"than argmax {comparison}.")
    if outcome == "mixed":
        return prefix + ("in the registered order, optimal assignment agreed with more dissection labels "
                         f"in total {comparison}, but fewer embryos improved than worsened.")
    if outcome == "ceiling":
        if result["tie_robust"]:
            return prefix + "argmax already agreed with all 32 dissection labels, leaving the constraint nothing to correct."
        uncertain = ("either decoder" if result["A_min"] < 32 and result["O_min"] < 32
                     else "argmax" if result["A_min"] < 32 else "optimal assignment")
        return prefix + ("both decoders matched all 32 dissection labels in the registered order. "
                         "A conservative analysis of tied scores did not guarantee perfect agreement "
                         f"for {uncertain}.")
    if outcome == "no gain":
        sentence = prefix + ("optimal assignment and argmax agreed with the same number of dissection labels "
                             f"(A = O = {a}), with {result['corrected']} corrected and {result['harmed']} harmed.")
        if not result["tie_robust"]:
            sentence += " This equality was not guaranteed under a conservative analysis of tied scores."
        return sentence
    direction = "and at least as many embryos improved as worsened."
    if result["tie_robust"]:
        return prefix + ("optimal assignment under the known composition agreed with the dissection labels "
                         f"more often than argmax {comparison}, {direction} "
                         "Both criteria also held under a conservative analysis of tied scores.")
    worst = list(result["d_e_worst"].values())
    gain_holds = sum(worst) > 0
    direction_holds = sum(d > 0 for d in worst) >= sum(d < 0 for d in worst)
    failed = "the embryo direction" if gain_holds else "the total gain" if direction_holds else "both criteria"
    return prefix + ("optimal assignment matched more dissection labels than argmax in the registered order "
                     f"{comparison}, {direction} A conservative analysis of tied scores did not guarantee {failed}.")


def tool_outcome(tool: str, folds: pd.DataFrame, switches: pd.DataFrame, failures: dict) -> dict:
    rows = {row["fold"]: row for row in folds.to_dict("records") if row["status"] == "ok"}
    differences = {
        fold: int(rows[fold]["registered_optimal"] - rows[fold]["registered_argmax"]) if fold in rows else None
        for fold in FOLDS
    }
    result = {
        **dict.fromkeys(("A", "O", "n_plus", "n_minus", "tie_robust", "passes_worst_case",
                         "A_min", "A_max", "O_min", "O_max", "d_e_worst", "near_ceiling",
                         "corrected", "harmed", "fraction", "floor")),
        "d_e": differences,
        "outcome": "not evaluable",
        "failed_folds": {fold: failures.get(fold, "missing_output") for fold in FOLDS if fold not in rows},
    }
    if not result["failed_folds"]:
        totals = {key: sum(int(row[field]) for row in rows.values()) for key, field in (
            ("A", "registered_argmax"), ("O", "registered_optimal"), ("A_min", "argmax_min"),
            ("A_max", "argmax_max"), ("O_min", "optimal_min"), ("O_max", "optimal_max"),
        )}
        a, o = totals["A"], totals["O"]
        paired = signflip(list(differences.values()))
        worst = {fold: int(rows[fold]["optimal_min"] - rows[fold]["argmax_max"]) for fold in FOLDS}
        corrected, harmed = int(switches["corrected"].item()), int(switches["harmed"].item())
        assert corrected - harmed == o - a
        result.update(totals, near_ceiling=a == 31, d_e_worst=worst, corrected=corrected, harmed=harmed)
        result.update({key: paired[key] for key in ("n_plus", "n_minus", "fraction", "floor")})
        if o < a:
            result["outcome"] = "worse"
        elif a == 32:
            result.update(outcome="ceiling", tie_robust=totals["A_min"] == totals["O_min"] == 32)
        elif o == a:
            result.update(outcome="no gain", tie_robust=len(set(totals.values())) == 1)
        elif paired["n_plus"] < paired["n_minus"]:
            result["outcome"] = "mixed"
        else:
            bound = signflip(list(worst.values()))
            passes = bound["sum"] > 0 and bound["n_plus"] >= bound["n_minus"]
            result.update(outcome="consistent", passes_worst_case=passes, tie_robust=passes)
    result["sentence"] = evaluator_sentence(tool, result)
    return result


def report_numbers(result: dict) -> str:
    def show(value):
        if value is None:
            return "NA"
        if isinstance(value, dict):
            return "(" + ", ".join(show(item) for item in value.values()) + ")"
        return str(value)

    labels = {
        "A": "A", "O": "O", "d_e": "d_E1…d_E4", "n_plus": "n+", "n_minus": "n−",
        "near_ceiling": "near ceiling", "corrected": "corrected", "harmed": "harmed",
        "fraction": "sign-symmetry fraction", "floor": "attainable floor",
        "A_min": "A_min", "A_max": "A_max", "O_min": "O_min", "O_max": "O_max",
        "d_e_worst": "worst-case vector", "tie_robust": "tie-robust",
    }
    return ", ".join(f"{label} = {show(result[key])}" for key, label in labels.items()) + "."


def reporting_rule(ties: pd.DataFrame, switches: pd.DataFrame, statuses: list[dict]) -> dict:
    results = {}
    for tool in TOOLS:
        selected_ties = ties.loc[ties["dataset"].eq("CI16H") & ties["scorer"].eq(tool)]
        selected_switches = switches.loc[
            switches["dataset"].eq("CI16H") & switches["scorer"].eq(tool) & switches["baseline"].eq("argmax")
        ]
        failures = {
            row["fold"]: row["code"] for row in statuses
            if row["dataset"] == "CI16H" and row["scorer"] == tool and row["status"] == "failed"
        }
        results[tool] = tool_outcome(tool, selected_ties, selected_switches, failures)
    return render_report(results)


def render_report(results: dict) -> dict:
    primary = ["SR", "SU"]
    outcomes = [results[tool]["outcome"] for tool in primary]
    if any(outcome in {"worse", "mixed"} for outcome in outcomes):
        line = 1
    elif outcomes.count("not evaluable") == 2:
        line = 2
    elif "not evaluable" in outcomes:
        line = 3
        primary.sort(key=lambda tool: results[tool]["outcome"] == "not evaluable")
    elif outcomes == ["consistent", "consistent"] and all(results[tool]["tie_robust"] for tool in primary):
        line = 4
    else:
        line = 5
    lead = results[primary[0]]["sentence"] if line == 3 else LEADS.get(line)
    paragraphs = [lead] if line in LEADS else []
    paragraphs += [results[tool]["sentence"] + " " + report_numbers(results[tool]) for tool in (*primary, "CH_L")]
    paragraphs.append("The four embryos were collected on four days, so embryo and batch are confounded. "
                      "The sign-symmetry fraction is descriptive and its attainable floor is reported per comparison.")
    return {"per_tool": results, "lead_line": line, "lead_text": lead, "rendered_text": "\n\n".join(paragraphs)}


@dataclass
class Run:
    progress: m16.FoldProgress
    ledger: list[m16.Perturbation]
    predictions: list[pd.DataFrame] = field(default_factory=list)
    robustness: list[dict] = field(default_factory=list)
    ties: list[dict] = field(default_factory=list)
    log_failures: list[dict] = field(default_factory=list)
    parameters: list[dict] = field(default_factory=list)


def score_fold(
    dataset: Dataset, fold: m16.Fold, work: Path, image_id: str, scvi_python: Path,
    raw: pd.DataFrame | None, counts_error: m16.Scored | None,
) -> dict:
    results = {(tool, None): score for tool, score in m16.python_scores(dataset, fold).items()}
    results.update({(tool, None): score for tool, score in m16.run_r(image_id, work / "r", dataset, fold).items()})
    scan_work = work / "scanvi"
    scvi_error = counts_error
    if scvi_error is None:
        try:
            scan_work.mkdir()
            m16.write_scanvi_inputs(scan_work, raw, fold)
        except Exception as exc:
            scvi_error = m16.failure(exc, "invalid_scanvi_input")
    for seed in m16.SEEDS:
        results["SCANVI", seed] = (
            scvi_error if scvi_error is not None else m16.run_scanvi_seed(scvi_python, scan_work, fold, seed)
        )
    return results


def run_folds(
    datasets: list[Dataset], scratch: Path, root: Path, image_id: str, scvi_python: Path,
    *, output: Path | None, progress: m16.FoldProgress | None = None,
) -> Run:
    smoke = output is None
    folds = {dataset.name: m16.make_folds(dataset) for dataset in datasets}
    run = Run(progress if progress is not None else m16.FoldProgress(), [] if smoke else build_ledger(folds))
    ledger_by_fold = defaultdict(list)
    for ledger_id, perturbation in enumerate(run.ledger, 1):
        ledger_by_fold[perturbation.dataset, perturbation.fold].append((ledger_id, perturbation))
    for dataset in datasets:
        raw, counts_error = None, None
        try:
            raw = load_raw_counts(root, dataset)
        except Exception as exc:
            counts_error = m16.failure(exc, "invalid_raw_counts")
        fine = None if smoke else _metric_masks(dataset)[0]
        for fold in folds[dataset.name]:
            with tempfile.TemporaryDirectory(prefix="fold-", dir=scratch) as folder:
                results = score_fold(dataset, fold, Path(folder), image_id, scvi_python, raw, counts_error)
                for tool, seed in roster(dataset.name):
                    key = {"dataset": dataset.name, "scorer": tool, "fold": fold.name, "seed": seed}
                    result = results.get((tool, seed), m16.Scored(code="missing_output", exception_class="MissingOutput"))
                    assignments = None
                    if result.code is None:
                        try:
                            assignments = m16.decode_result(result, fold, tool)
                        except Exception as exc:
                            error = m16.failure(exc, "decoder_error")
                            result = replace(result, code=error.code, exception_class=error.exception_class)
                    if assignments is not None and ("optimal", "log") in m16.decoder_keys(tool):
                        try:
                            with np.errstate(invalid="raise", divide="raise"):
                                assignments.update(m16.decode_result(result, fold, tool, scale="log"))
                        except Exception as exc:
                            run.log_failures.append({
                                **key, "status": "failed", "code": "log_decoder_error",
                                "exception_class": type(exc).__name__, "scale": "log",
                            })
                            if smoke:
                                result = replace(result, code="log_decoder_error", exception_class=type(exc).__name__)
                    status = "ok" if result.code is None else "failed"
                    safe_code = result.code if result.code in SAFE_FOLD_CODES or result.code is None else "scorer_error"
                    run.progress.statuses.append({
                        **key, "status": status, "code": safe_code, "exception_class": result.exception_class,
                    })
                    process = ("R_worker" if tool in m16.R_TOOLS else
                               ("scANVI_worker" if tool == "SCANVI" else "orchestrator"))
                    run.progress.timing.append({
                        **key, "status": status, "process": process, "seconds": result.seconds,
                        "peak_bytes": result.peak_bytes,
                    })
                    if smoke:
                        continue
                    if result.params:
                        run.parameters.append({**key, "params": result.params})
                    truth = dataset.cells.loc[fold.target, "label"]
                    fold_fine = fine.loc[fold.target]
                    prediction = m16.prediction_rows(fold, tool, seed, truth, fold_fine, assignments)
                    run.predictions.append(prediction)
                    if assignments is not None:
                        path = m16.score_path(output, dataset.name, tool, fold.name, seed)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        write_matrix(path, result.scores, "cell_id")
                        diagnostics = tie_diagnostics(result.scores, fold, truth, assignments)
                    else:
                        diagnostics = dict.fromkeys(TIE_FIELDS)
                    run.ties.append({**key, "status": status, **diagnostics})
                    if tool in m16.ROBUST_TOOLS:
                        run.robustness.extend(m16.robustness_rows(
                            ledger_by_fold[dataset.name, fold.name], fold, tool, truth, fold_fine,
                            result.scores, assignments,
                        ))
    return run


def reconcile_outputs(
    datasets: list[Dataset], output: Path, run: Run, predictions: pd.DataFrame,
) -> None:
    cells_by_fold = {
        (dataset.name, fold): ids.tolist()
        for dataset in datasets
        for fold, ids in dataset.cells.groupby("sample_id", sort=False).groups.items()
    }
    if set(cells_by_fold) != set(product(DATASETS, FOLDS)):
        raise Stop("reconcile_folds")
    expected = expected_roster()
    status_by_key = {roster_key(row): row["status"] for row in run.progress.statuses}
    if (
        status_by_key.keys() != expected or len(status_by_key) != len(run.progress.statuses)
        or not set(status_by_key.values()) <= {"ok", "failed"}
    ):
        raise Stop("reconcile_status")
    for data in (run.progress.timing, run.ties):
        if len(data) != len(expected) or {roster_key(row): row["status"] for row in data} != status_by_key:
            raise Stop("reconcile_status")
    log_keys = {roster_key(row) for row in run.log_failures}
    if len(log_keys) != len(run.log_failures) or any(
        status_by_key.get(key) != "ok" or ("optimal", "log") not in m16.decoder_keys(key[1])
        for key in log_keys
    ):
        raise Stop("reconcile_log")

    expected_rows = Counter(
        (*key, decoder, scale, cell, "failed" if scale == "log" and key in log_keys else status)
        for key, status in status_by_key.items()
        for decoder, scale in m16.decoder_keys(key[1])
        for cell in cells_by_fold[key[0], key[2]]
    )
    columns = [*m16.ROSTER_KEYS, "decoder", "scale", "cell_id", "status"]
    actual_rows = Counter(
        (*row[:3], None if pd.isna(row[3]) else row[3], *row[4:])
        for row in predictions.loc[:, columns].itertuples(index=False, name=None)
    )
    if actual_rows != expected_rows:
        raise Stop("reconcile_predictions")
    expected_files = {m16.score_path(output, *key) for key, status in status_by_key.items() if status == "ok"}
    actual_files = {path for path in (output / "scores").rglob("*") if path.is_file()}
    if actual_files != expected_files:
        raise Stop("reconcile_scores")
    expected_robustness = Counter(
        (i, p.dataset, p.fold, tool, baseline, status_by_key[p.dataset, tool, p.fold, None])
        for i, p in enumerate(run.ledger, 1)
        for tool in m16.ROBUST_TOOLS
        for baseline in ("original_optimal", "argmax")
    )
    if Counter(tuple(row[field] for field in ("ledger_id", "dataset", "fold", "scorer", "baseline", "status"))
               for row in run.robustness) != expected_robustness or len(expected_robustness) != 9600:
        raise Stop("reconcile_robustness")


def assert_metrics(predictions: pd.DataFrame) -> None:
    constrained = predictions.loc[
        predictions["status"].eq("ok") & predictions["decoder"].isin(("optimal", "greedy"))
    ]
    for _, rows in constrained.groupby([*m16.SUMMARY_KEYS, "fold"], sort=False, dropna=False):
        assert len(rows) == len(IDENTITIES) and set(rows["assigned"]) == set(IDENTITIES)
        result = m16.metrics(rows)
        assert result["coverage"] == 1.0
        assert result["accuracy"] == result["balanced_accuracy"] == result["macro_f1"]


def write_tables(output: Path, datasets: list[Dataset], run: Run) -> None:
    predictions = pd.concat(run.predictions, ignore_index=True)
    predictions["seed"] = predictions["seed"].astype("Int64")
    reconcile_outputs(datasets, output, run, predictions)
    assert_metrics(predictions)
    summary, per_embryo = m16.summarize(predictions)
    switches, sign_flips = paired_tables(predictions)
    ties = pd.DataFrame(run.ties, columns=["dataset", "scorer", "seed", "fold", "status", *TIE_FIELDS])
    failures = pd.DataFrame(
        [{**row, "scale": "native"} for row in run.progress.statuses if row["status"] == "failed"]
        + run.log_failures, columns=m16.FAILURE_COLUMNS,
    )
    ledger = pd.DataFrame([
        {"ledger_id": index, "dataset": p.dataset, "fold": p.fold, "perturbation": p.code,
         "replicate": p.replicate, "deleted_cells": json.dumps(p.deleted), "donor": p.donor,
         "recipient": p.recipient}
        for index, p in enumerate(run.ledger, 1)
    ])
    tables = {
        "predictions": predictions, "summary": summary, "per_embryo": per_embryo, "switches": switches,
        "failures": failures, "signflip": sign_flips, "confusion": confusion_table(predictions),
        "ties": ties, "ciona_table": ciona_table(summary), "scanvi_seed_ranges": scanvi_ranges(summary),
        "robustness": pd.DataFrame(run.robustness, columns=ROBUSTNESS_FIELDS), "perturbation_ledger": ledger,
        "timing": pd.DataFrame(run.progress.timing),
    }
    expected_sizes = {
        "predictions": 2688, "signflip": 48, "confusion": 5376, "ties": 96, "ciona_table": 84,
        "robustness": 9600, "perturbation_ledger": 800, "timing": 96,
    }
    if any(len(tables[name]) != size for name, size in expected_sizes.items()):
        raise Stop("reconcile_tables")
    for name, rows in tables.items():
        if "seed" in rows:
            rows = rows.astype({"seed": "Int64"})
        if name in ("signflip", "ties", "confusion", "ciona_table"):
            integer_fields = {
                "signflip": ["sum", "n_plus", "n_minus", *(f"d_{fold}" for fold in FOLDS)],
                "ties": list(TIE_FIELDS), "confusion": ["count"], "ciona_table": ["correct"],
            }
            rows = rows.astype(dict.fromkeys(integer_fields[name], "Int64"))
        rows.to_csv(output / f"{name}.csv", index=False, na_rep="NA")
    write_json(output / "reporting_rule.json", reporting_rule(ties, switches, run.progress.statuses))


def verify_inputs(root: Path, expected: dict[str, str]) -> dict[str, str]:
    try:
        return m16.checked_hashes(root, expected)
    except (OSError, RuntimeError):
        raise Stop("input_hash_mismatch") from None


def check_entry(root: Path, output: Path) -> dict:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    commit = git("rev-parse", "--verify", "HEAD")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise Stop("dirty_working_tree")
    if any(path.exists() or path.is_symlink() for path in (output, m16.incomplete_path(output))):
        raise Stop("output_exists")
    try:
        specifications = m16.checked_hashes(root, {SPEC: SPEC_SHA256})
    except (OSError, RuntimeError):
        raise Stop("specification_hash_mismatch") from None
    if INPUT_SHA256.keys() != REQUIRED_INPUTS:
        raise Stop("intake_allowlist_pending")
    observed = verify_inputs(root, INPUT_SHA256)
    if version("scipy") != "1.18.1" or version("pandas") != "3.1.0":
        raise Stop("python_version_mismatch")
    return {
        "commit": commit, "dirty": False, "specification_extracts_sha256": specifications,
        "hash_allowlist": INPUT_SHA256, "input_sha256": observed,
        "intake_artifacts_sha256": {str(path): observed[str(path)] for path in ARTIFACTS},
        "order_seed": ORDER_SEED,
    }


def formal_run(root: Path, output: Path, manifest: dict, image_id: str, scvi_python: Path) -> None:
    incomplete = m16.incomplete_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    incomplete.mkdir()
    try:
        datasets = load_datasets(root)
        with tempfile.TemporaryDirectory(prefix="m17-workers-", dir=Path("/tmp").resolve()) as scratch:
            run = run_folds(datasets, Path(scratch), root, image_id, scvi_python, output=incomplete)
        if "input_sha256" in manifest:
            verify_inputs(root, manifest["input_sha256"])
        write_tables(incomplete, datasets, run)
        manifest["parameters"] = {
            "order_seed": ORDER_SEED, "markers_per_identity": 20, "standardizer_clip": 10.0,
            "softmax_temperature": 1.0, "log_epsilon": m16.LOG_EPSILON, "tie_tolerance": 1e-12,
            "perturbations_per_fold": {"DEL1": 8, "DEL2": 28, "MOVE": 56, "PLUS": 8},
            "singler_de_method": "wilcox", "singler_prune": False, "seurat_variable_features": 2000,
            "seurat_feature_selection": "dispersion", "seurat_reduction": "pcaproject",
            "seurat_reference_reduction": "pca", "scanvi_seeds": list(m16.SEEDS),
            "scanvi_train_size": 1.0, "scvi_latent_dims": 10, "requested_scvi_epochs": 200,
            "requested_scanvi_epochs": 100, "per_worker": run.parameters,
        }
        manifest["notes"] = {
            "robustness": "MOVE forces at least one mismatch. Frozen scores omit query-set effects.",
            "scanvi": "Semi-supervised fits use held-out counts with labels masked as Unknown.",
            "timing": "Python scorer time includes shared M10 fitting. Orchestrator peaks are process high-water marks.",
            "successful_folds": "Macro metrics use the full-dataset truth-label set.",
            "signflip": "The sign-symmetry reference fraction is descriptive because the fits share training embryos.",
            "platform": "HiSeq and MiSeq measure the same libraries. MiSeq is a paired sensitivity analysis.",
            "batch": "The four embryos were collected on four days, so embryo and batch are confounded.",
        }
        manifest["output_sha256"] = {
            path.relative_to(incomplete).as_posix(): _sha256(path)
            for path in sorted(incomplete.rglob("*")) if path.is_file()
        }
        write_json(incomplete / "run_manifest.json", manifest)
        if output.exists() or output.is_symlink():
            raise Stop("output_exists")
        incomplete.rename(output)
    finally:
        if incomplete.exists():
            shutil.rmtree(incomplete)


def permuted_smoke(root: Path, image_id: str, scvi_python: Path) -> dict:
    progress = m16.FoldProgress()
    scratch = None
    code = None
    try:
        with tempfile.TemporaryDirectory(prefix="m17-permuted-", dir=Path("/tmp").resolve()) as scratch:
            original = load_datasets(root)
            # Identical order and labels have already been checked. Draw once per embryo.
            permuted = m16.permute_labels(original[0], np.random.default_rng(1)).cells
            datasets = [replace(data, cells=permuted.assign(platform=DATASETS[data.name])) for data in original]
            run_folds(datasets, Path(scratch), root, image_id, scvi_python, output=None, progress=progress)
        expected = expected_roster()
        if any(len(rows) != len(expected) or {roster_key(row) for row in rows} != expected
               for rows in (progress.statuses, progress.timing)):
            code = "smoke_incomplete"
        elif any(row["status"] == "failed" for row in progress.statuses):
            code = "smoke_failed"
    except (Exception, KeyboardInterrupt):
        code = "smoke_error"
    deleted = scratch is None or not Path(scratch).exists()
    if not deleted:
        code = "smoke_cleanup_failed"
    return {
        "exit_status": int(code is not None), "code": code,
        "fold_status": [{key: row[key] for key in (*m16.ROSTER_KEYS, "status", "code")} for row in progress.statuses],
        "runtimes": [{key: row[key] for key in (*m16.ROSTER_KEYS, "status", "seconds")} for row in progress.timing],
        "temporary_outputs_deleted": deleted,
    }


class Arguments(argparse.ArgumentParser):
    def error(self, message):
        raise Stop("invalid_arguments")


def main(argv: list[str] | None = None) -> int:
    parser = Arguments(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--formal", action="store_true", help="Run the check on the real labels")
    mode.add_argument("--permuted-smoke", action="store_true", help="Preflight with labels permuted within embryos; outputs are deleted")
    code = "invalid_arguments"
    try:
        args = parser.parse_args(argv)
        with quiet_output():
            output, scvi_python = ROOT / OUTPUT, ROOT / ".venv-scvi/bin/python"
            code = "entry_error"
            manifest = check_entry(ROOT, output)
            code = "r_environment_error"
            manifest["R"] = m16.docker_metadata(ROOT, m16.R_SCORER_ID, hash_archive=args.formal)
            if manifest["R"]["base_digest"] != m16.R_BASE_DIGEST:
                raise Stop("r_environment_error")
            code = "scanvi_environment_error"
            manifest["scANVI_environment"] = m16.scvi_metadata(scvi_python, ROOT / m16.SCVI_REQUIREMENTS)
            verify_inputs(ROOT, manifest["input_sha256"])
            if args.permuted_smoke:
                payload = permuted_smoke(ROOT, m16.R_SCORER_ID, scvi_python)
                verify_inputs(ROOT, manifest["input_sha256"])
            else:
                code = "formal_run_error"
                manifest["Python"] = {
                    "python": platform.python_version(),
                    "packages": {pkg.metadata["Name"]: pkg.version for pkg in distributions() if pkg.metadata["Name"]},
                }
                formal_run(ROOT, output, manifest, m16.R_SCORER_ID, scvi_python)
                payload = {"exit_status": 0, "code": None}
    except (Exception, KeyboardInterrupt) as exc:
        payload = {"exit_status": 1, "code": exc.code if isinstance(exc, Stop) else code}
    print(json.dumps(payload, indent=2, allow_nan=False))
    return payload["exit_status"]


if __name__ == "__main__":
    raise SystemExit(main())
