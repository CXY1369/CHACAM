"""Reference-specific probes: survey, calibration and primary test.

Stage 0: survey the reference-probe evaluation units.

This module deliberately stops before any expression-contact statistic.  It builds
the embryo-level expression structures, labels, candidate inventory, and the
counts registered in the specification (specifications/reference_probe.md).
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import math
import multiprocessing
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
M8_PATH = MODULE_DIR / "lr_contact_information_frames.py"
M8_SPEC = importlib.util.spec_from_file_location("lr_contact_information_frames_m8", M8_PATH)
if M8_SPEC is None or M8_SPEC.loader is None:
    raise ImportError(f"cannot import M8 reader from {M8_PATH}")
M8 = importlib.util.module_from_spec(M8_SPEC)
sys.modules.setdefault("lr_contact_information_frames_m8", M8)
M8_SPEC.loader.exec_module(M8)
M7 = M8._M7
load_stage_states = M8.load_stage_states


# Published scientific extract, not the original internal specification files.
SPECIFICATION_PATH = Path("specifications/reference_probe.md")
SPECIFICATION_EXTRACT_SHA256 = "dd79ef0c3e1757405770251758dbf96d6b80402f48429984b41e3be337357406"
SELECTED_VARIANTS = {"a": "m3_std_06", "c": "m10_raw_off"}
SELECTED_VARIANTS_SHA256 = "66ede213fa3fa7004024a2d2557d4a115377705e758e4077707046555acfc0ea"
SURVEY_SISTER_TRIPLES_SHA256 = "bd1127b3356ba5c175432fcbf8a565ee2545bcd51708848e459c2a0f88e49a1f"
SURVEY_COUSIN_RECORDS_SHA256 = "1a94710bd2aa07727ad350275fe43bea7d9e56ddcb1b011e0c010284294b8cfb"
M8_SISTER_TRIPLES_PATH = Path("runs/lr_contact_information_frames/sister_triples.csv")
M8_SISTER_TRIPLES_SHA256 = "f642b434b46cc8b7dee04d9f1635850f01c9106b1711a2ec9e7022dfd7eca41a"
PRIMARY_PARALLEL_ENABLED = True
PRIMARY_B = 999
PRIMARY_BUDGET_SECONDS = 2 * 3600
HOLM_ALPHA = 0.05
PRIMARY_SEEDS = {
    "null": 20261030,
    "stability": 20261031,
    "enumeration_stability": 20261039,
}
FRAME_CONTACT_PATHS = dict(M8.NEW_CONTACT_PATHS)
FRAME_EVIDENCE_PATHS = {
    key: path.parent / "contact_evidence.csv" for key, path in FRAME_CONTACT_PATHS.items()
}

CALIBRATION_W = 20
B_CAL = 199
B_S = 50
CALIBRATION_DELTAS = (0.0, 0.25, 0.5, 1.0, 2.0)
DETECTION_COUNT_MAX = 4
DELTA_ZERO_STOP_COUNT = 4
DELTA_TWO_MIN_COUNT = 10
MIN_DETECTION_COUNT = 16
CALIBRATION_SEEDS = {
    "world": 20261032,
    "plant": 20261033,
    "null": 20261034,
    "stability": 20261035,
    "check_world": 20261036,
    "check_null": 20261037,
    "check_stability": 20261038,
}
PRECHECK_BUDGET_SECONDS = 24 * 3600
PRECHECK_GATE_REVISION = (
    "budget rule amended twice by author decisions on 2026-10-31: "
    "first added the parallel gate before the new precheck; second widened "
    "the budget from 6 hours to 24 hours after observing S=45.96 hours and "
    "E_P=19.15 hours, before any calibration result"
)


@dataclass(frozen=True)
class EmbryoProfile:
    sample_id: str
    values: pd.Series


@dataclass(frozen=True)
class OrderedCandidate:
    ligand: str
    receptor: str
    file_order: int


@dataclass
class StageSurvey:
    dataset: str
    stage: int
    identity_profiles: dict[str, tuple[EmbryoProfile, ...]]
    identity_expression: pd.DataFrame
    fine_labels: tuple[str, ...]
    contacts: pd.DataFrame
    nodes: tuple[object, ...]
    h_genes: tuple[str, ...]
    ordered_candidates: tuple[OrderedCandidate, ...]
    identity_cells: pd.DataFrame
    sister_triples: pd.DataFrame
    cousin_pairs: pd.DataFrame
    cousin_comparisons: pd.DataFrame
    cooccurrence_bins: pd.DataFrame
    reference_identities: pd.DataFrame
    sigma_x: pd.DataFrame
    cross_quadruple_count: int

    @property
    def key(self) -> str:
        return f"{self.dataset} {self.stage}"

    @property
    def candidate_count(self) -> int:
        return len(self.ordered_candidates)


@dataclass
class Survey:
    stages: list[StageSurvey]


@dataclass(frozen=True)
class TrainingEffects:
    positive_labels: tuple[str, ...]
    negative_labels: tuple[str, ...]
    effects: pd.Series
    denominators: pd.Series


@dataclass(frozen=True)
class RankedProbe:
    key: str
    effect: float
    contribution: float
    file_order: int = 0
    reading: str = ""


@dataclass(frozen=True)
class ProbeScore:
    selected: tuple[RankedProbe, ...]
    d: float
    w: float
    n_plus: int
    n_minus: int


@dataclass(frozen=True)
class ProductionTriple:
    reference: str
    contact_identity: str
    noncontact_identity: str


@dataclass(frozen=True)
class ProductionTraining:
    triple: ProductionTriple
    positive_indices: tuple[int, ...]
    negative_indices: tuple[int, ...]
    reference_index: int
    contact_index: int
    noncontact_index: int


@dataclass(frozen=True)
class ProductionVariantResult:
    selected: tuple[tuple[str, ...], ...]
    d: tuple[float, ...]
    w: tuple[float, ...]
    T: float


@dataclass(frozen=True)
class ProductionStageResult:
    variants: Mapping[str, ProductionVariantResult]


@dataclass(frozen=True)
class ProductionStage:
    labels: tuple[str, ...]
    gene_names: tuple[str, ...]
    profiles: Mapping[str, np.ndarray]
    candidates: tuple[OrderedCandidate, ...]
    h_genes: tuple[str, ...]
    reference_identities: tuple[str, ...]
    sigma_x: Mapping[str, float]
    training: tuple[ProductionTraining, ...]
    contact_partners: Mapping[str, tuple[str, ...]]
    nodes: tuple[object, ...] = ()
    dataset: str = "synthetic"
    stage: int = 1
    sister_high_confidence: tuple[bool, ...] = ()
    cousin_training: tuple[ProductionTraining, ...] = ()


@dataclass(frozen=True)
class ProductionStabilityIndices:
    labels: tuple[str, ...]
    lengths: tuple[int, ...]
    values: np.ndarray

    def as_mapping(self) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}
        offset = 0
        for label, length in zip(self.labels, self.lengths):
            result[label] = np.asarray(self.values[offset : offset + length], dtype=int).copy()
            offset += length
        if offset != len(self.values):
            raise ValueError("stability index vector does not match its lengths")
        return result


@dataclass(frozen=True)
class ProductionWorldInput:
    world_index: int
    world_mappings: tuple[dict[str, str], ...]
    events: tuple[Mapping[str, tuple[PlantEvent, ...]], ...]
    null_mappings: tuple[tuple[dict[str, str], ...], ...]
    stability_indices: tuple[tuple[tuple[ProductionStabilityIndices, ...], ...], ...]


@dataclass(frozen=True)
class PrimaryEvaluationInput:
    evaluation_index: int
    mappings: tuple[dict[str, str], ...]
    stability_indices: tuple[tuple[ProductionStabilityIndices, ...], ...]


@dataclass(frozen=True)
class PrimaryEnumerationInput:
    stage_index: int
    group_index: int
    mapping: Mapping[str, str]
    stability_indices: tuple[ProductionStabilityIndices, ...]


@dataclass(frozen=True)
class PrimaryEnumerationResult:
    stage_index: int
    group_index: int
    t2_a: int
    t2_c: int


@dataclass(frozen=True)
class PrimaryEvaluationResult:
    evaluation_index: int
    primary_t2: Mapping[str, int]
    per_stage_t2: Mapping[str, Mapping[str, int]]
    secondary: Mapping[tuple[str, str], int]
    reproducibility: Mapping[tuple[str, str], int]
    reproducibility_candidates: Mapping[tuple[str, str], tuple[str, ...]]
    triple_details: tuple[Mapping[str, object], ...] = ()


@dataclass(frozen=True)
class ProductionCalibrationResult:
    world_counts: tuple[Mapping[tuple[str, str, float], int], ...]
    detections: pd.DataFrame
    null_mapping_trace: tuple[Mapping[str, object], ...]
    stability_trace: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class PrecheckTiming:
    t_a: float
    t_c: float
    completed_a: int
    completed_c: int
    parallel_processes: int
    parallel_wall_seconds: float
    S: float
    E_P: float


@dataclass(frozen=True)
class ProductionTiming:
    elapsed_a: float
    elapsed_c: float
    completed_a: int
    completed_c: int
    wall_seconds: float


_PRODUCTION_WORKER_STAGES: tuple[ProductionStage, ...] = ()


@dataclass(frozen=True)
class Variant:
    m: int
    effect: str
    pi: float | None

    @property
    def name(self) -> str:
        effect = "raw" if self.effect == "raw" else "std"
        stability = "off" if self.pi is None else "06"
        return f"m{self.m}_{effect}_{stability}"


@dataclass(frozen=True)
class PlantEvent:
    reference: str
    tier: str
    signal_gene: str
    scale: float = 1.0


@dataclass
class CalibrationSummary:
    detections: pd.DataFrame
    selected: pd.DataFrame
    delta_zero: pd.DataFrame
    stop_rules: pd.DataFrame


def _stage_key(stage: object) -> str:
    return f"{stage.dataset} {stage.stage}"


def _canonical_pair(first: object, second: object) -> tuple[str, str]:
    return tuple(sorted((str(first), str(second))))  # type: ignore[return-value]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(repo_root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo_root), *args], text=True).strip()


def assert_specification_extract(repo_root: Path = REPO_ROOT) -> None:
    observed = _sha256(repo_root / SPECIFICATION_PATH)
    if observed != SPECIFICATION_EXTRACT_SHA256:
        raise ValueError(
            "specification extract SHA-256 mismatch: "
            f"expected {SPECIFICATION_EXTRACT_SHA256}, observed {observed}"
        )


def t2_from_w(values: Iterable[float]) -> tuple[int, ...]:
    """Convert the only three possible probe weights to exact 2w integers."""

    result = []
    for value in values:
        if value == 1.0:
            result.append(2)
        elif value == 0.5:
            result.append(1)
        elif value == 0.0:
            result.append(0)
        else:
            raise ValueError(f"probe weight is not one of 0, 0.5, 1: {value!r}")
    return tuple(result)


def primary_count_ge(null_values: Sequence[int], observed: int) -> int:
    return int(sum(int(value) >= int(observed) for value in null_values))


def primary_mc_p(count_ge_value: int, B: int) -> float:
    return (1 + int(count_ge_value)) / (int(B) + 1)


def holm_adjust_primary(p_values: Sequence[float]) -> tuple[float, ...]:
    values = [float(value) for value in p_values]
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    adjusted_sorted: list[float] = []
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted_sorted.append(min(1.0, running))
    result = [0.0] * len(values)
    for index, adjusted in zip(order, adjusted_sorted):
        result[index] = adjusted
    return tuple(result)


def ordered_lr_candidates(
    lr_pairs: pd.DataFrame,
    expression_columns: Iterable[str],
) -> tuple[OrderedCandidate, ...]:
    """Keep directed L-R rows, deduplicated by ordered pair and first row."""

    genes = {str(gene) for gene in expression_columns}
    seen: set[tuple[str, str]] = set()
    candidates: list[OrderedCandidate] = []
    # M7/M8 already filtered and reset lr_pairs; file_order is this filtered
    # table's zero-based row number, not the original CSV row number.
    for file_order, row in enumerate(lr_pairs.to_dict(orient="records")):
        ligand = str(row["ligand"])
        receptor = str(row["receptor"])
        if ligand not in genes or receptor not in genes:
            continue
        pair = (ligand, receptor)
        if pair in seen:
            continue
        seen.add(pair)
        candidates.append(OrderedCandidate(ligand, receptor, file_order))
    return tuple(candidates)


def build_embryo_profiles(stage: object) -> dict[str, tuple[EmbryoProfile, ...]]:
    """Build L_i, averaging duplicate cells within one embryo and identity."""

    fine_labels = tuple(sorted(str(label) for label in stage.fine_labels))
    cells = stage.cells.copy()
    cells["sample_id"] = cells["sample_id"].astype(str)
    cells["label"] = cells["label"].astype(str)
    expression = stage.expression.copy()
    expression.index = expression.index.astype(str)
    profiles: dict[str, list[EmbryoProfile]] = {label: [] for label in fine_labels}
    for sample_id in sorted(cells["sample_id"].unique()):
        for label in fine_labels:
            cell_ids = cells.index[(cells["sample_id"] == sample_id) & (cells["label"] == label)].astype(str)
            if len(cell_ids) == 0:
                continue
            values = expression.loc[cell_ids].astype(float).mean(axis=0)
            profiles[label].append(EmbryoProfile(sample_id, values))
    if any(len(values) == 0 for values in profiles.values()):
        missing = [label for label, values in profiles.items() if not values]
        raise ValueError(f"fine identity has no embryo profile: {missing}")
    return {label: tuple(values) for label, values in profiles.items()}


def identity_expression_from_profiles(
    profiles: Mapping[str, Sequence[EmbryoProfile]],
) -> pd.DataFrame:
    """Return Q_i, giving every embryo in L_i equal weight."""

    labels = sorted(str(label) for label in profiles)
    if not labels:
        raise ValueError("cannot average an empty profile mapping")
    rows = []
    for label in labels:
        values = [profile.values.to_numpy(dtype=float) for profile in profiles[label]]
        if not values:
            raise ValueError(f"identity {label} has no embryo profile")
        rows.append(np.vstack(values).mean(axis=0))
    columns = [str(column) for column in profiles[labels[0]][0].values.index]
    return pd.DataFrame(np.vstack(rows), index=labels, columns=columns, dtype=float)


def apply_list_permutation(
    profiles: Mapping[str, Sequence[EmbryoProfile]],
    mapping: Mapping[str, str],
) -> dict[str, tuple[EmbryoProfile, ...]]:
    """Apply L'_{mapping(i)} = L_i, moving each complete list."""

    labels = set(str(label) for label in profiles)
    if set(mapping) != labels or set(mapping.values()) != labels:
        raise ValueError("permutation must map the profile labels bijectively")
    return {str(mapping[label]): tuple(profiles[label]) for label in sorted(labels)}


def mapping_to_bits(
    labels: Iterable[str],
    nodes: Sequence[object],
    mapping: Mapping[str, str],
) -> tuple[int, ...]:
    """Recover the registered flip bits without enumerating a large group."""

    fine_labels = tuple(str(label) for label in labels)
    bits: list[int] = []
    for node in nodes:
        first, second = node.children
        examples = [label for label in fine_labels if M7._is_descendant(label, first)]
        if not examples:
            bits.append(0)
            continue
        original = examples[0]
        observed = str(mapping[original])[node.depth]
        if observed == original[node.depth]:
            bits.append(0)
        elif observed == second[-1]:
            bits.append(1)
        else:
            raise ValueError(f"mapping is not a registered flip at {node.name}")
    return tuple(bits)


def select_h_genes(
    identity_expression: pd.DataFrame,
    lr_pairs: pd.DataFrame,
    *,
    max_genes: int = 2000,
) -> list[str]:
    required = set(lr_pairs["ligand"].astype(str)) | set(lr_pairs["receptor"].astype(str))
    return M7.select_high_variance_genes(identity_expression, required, max_genes=max_genes)


def compute_training_effects(
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    reference: str,
    contact_identity: str,
    noncontact_identity: str,
    genes: Iterable[str] | None = None,
) -> TrainingEffects:
    positive, negative, effects, denominators = _training_statistics(
        identity_expression,
        contacts,
        reference,
        contact_identity,
        noncontact_identity,
        genes,
    )
    return TrainingEffects(positive, negative, effects, denominators)


def _training_statistics(
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    reference: str,
    contact_identity: str,
    noncontact_identity: str,
    genes: Iterable[str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], pd.Series, pd.Series]:
    labels = tuple(str(label) for label in identity_expression.index)
    held_out = {str(contact_identity), str(noncontact_identity)}
    contact_map = _contact_map(contacts)
    positive = []
    negative = []
    for partner in sorted(set(labels) - held_out - {str(reference)}):
        value = contact_map.get(_canonical_pair(reference, partner))
        if value == 1:
            positive.append(partner)
        elif value == 0:
            negative.append(partner)
    columns = [str(gene) for gene in (identity_expression.columns if genes is None else genes)]
    effects = pd.Series(0.0, index=columns, dtype=float)
    denominators = pd.Series(0.0, index=columns, dtype=float)
    if positive and negative:
        positions = {str(label): index for index, label in enumerate(identity_expression.index)}
        column_positions = {str(gene): index for index, gene in enumerate(identity_expression.columns)}
        values = identity_expression.to_numpy(dtype=float)
        selected_columns = [column_positions[gene] for gene in columns]
        positive_values = values[[positions[label] for label in positive]][:, selected_columns]
        negative_values = values[[positions[label] for label in negative]][:, selected_columns]
        combined = np.vstack([positive_values, negative_values])
        effects = pd.Series(
            positive_values.mean(axis=0) - negative_values.mean(axis=0),
            index=columns,
            dtype=float,
        )
        denominators = pd.Series(combined.std(axis=0, ddof=1), index=columns, dtype=float)
    return tuple(positive), tuple(negative), effects.astype(float), denominators.astype(float)


def _scaled_value(value: float, denominator: float, effect: str) -> float | None:
    if effect == "raw":
        return float(value)
    if effect != "standardized":
        raise ValueError("effect must be raw or standardized")
    if denominator == 0.0 or not np.isfinite(denominator):
        return None
    return float(value / denominator)


def rank_tier_a_candidates(
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    reference: str,
    contact_identity: str,
    noncontact_identity: str,
    candidates: Sequence[OrderedCandidate],
    *,
    effect: str,
    reading: str | None = None,
) -> list[RankedProbe]:
    positive_labels, negative_labels, effects, denominators = _training_statistics(
        identity_expression, contacts, reference, contact_identity, noncontact_identity
    )
    if not positive_labels or not negative_labels:
        return []
    readings = ("send", "receive") if reading is None else (reading,)
    columns = identity_expression.columns.astype(str)
    column_positions = {gene: index for index, gene in enumerate(columns)}
    values = identity_expression.to_numpy(dtype=float)
    row_positions = {str(label): index for index, label in enumerate(identity_expression.index)}
    reference_row = values[row_positions[str(reference)]]
    contact_row = values[row_positions[str(contact_identity)]]
    noncontact_row = values[row_positions[str(noncontact_identity)]]
    rows: list[RankedProbe] = []
    for candidate in candidates:
        for read in readings:
            if read == "send":
                reference_gene, partner_gene = candidate.ligand, candidate.receptor
            elif read == "receive":
                reference_gene, partner_gene = candidate.receptor, candidate.ligand
            else:
                raise ValueError("reading must be send, receive, or None")
            if reference_gene not in column_positions or partner_gene not in effects.index:
                continue
            reference_value = reference_row[column_positions[reference_gene]]
            partner_effect = float(effects[partner_gene])
            partner_denominator = float(denominators[partner_gene])
            scaled_effect = _scaled_value(
                float(reference_value * partner_effect),
                partner_denominator,
                effect,
            )
            if scaled_effect is None or scaled_effect <= 0.0:
                continue
            partner_position = column_positions[partner_gene]
            difference = float(
                reference_value * (contact_row[partner_position] - noncontact_row[partner_position])
            )
            scaled_difference = _scaled_value(
                difference, partner_denominator, effect
            )
            if scaled_difference is None:
                continue
            rows.append(
                RankedProbe(
                    key=f"a:{candidate.file_order}:{read}",
                    effect=scaled_effect,
                    contribution=scaled_difference,
                    file_order=candidate.file_order,
                    reading=read,
                )
            )
    reading_order = {"send": 0, "receive": 1}
    return sorted(rows, key=lambda item: (-item.effect, item.file_order, reading_order[item.reading]))


def _score_ranked(
    ranked: Sequence[RankedProbe],
    *,
    m: int,
    stable_keys: set[str] | None = None,
    n_plus: int = 0,
    n_minus: int = 0,
) -> ProbeScore:
    selected = [item for item in ranked if stable_keys is None or item.key in stable_keys][:m]
    d = float(sum(item.contribution for item in selected))
    return ProbeScore(tuple(selected), d, d_to_w(d), n_plus, n_minus)


def score_tier_a(
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    reference: str,
    contact_identity: str,
    noncontact_identity: str,
    candidates: Sequence[OrderedCandidate],
    *,
    m: int,
    effect: str,
    stable_keys: set[str] | None = None,
) -> ProbeScore:
    training = compute_training_effects(
        identity_expression, contacts, reference, contact_identity, noncontact_identity
    )
    if not training.positive_labels or not training.negative_labels:
        return ProbeScore((), 0.0, 0.5, len(training.positive_labels), len(training.negative_labels))
    ranked = rank_tier_a_candidates(
        identity_expression,
        contacts,
        reference,
        contact_identity,
        noncontact_identity,
        candidates,
        effect=effect,
    )
    return _score_ranked(
        ranked,
        m=m,
        stable_keys=stable_keys,
        n_plus=len(training.positive_labels),
        n_minus=len(training.negative_labels),
    )


def rank_tier_c_candidates(
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    reference: str,
    contact_identity: str,
    noncontact_identity: str,
    h_genes: Sequence[str],
    *,
    effect: str,
) -> list[RankedProbe]:
    positive_labels, negative_labels, effects, denominators = _training_statistics(
        identity_expression, contacts, reference, contact_identity, noncontact_identity, h_genes
    )
    if not positive_labels or not negative_labels:
        return []
    genes = [str(gene) for gene in h_genes]
    reference_values = identity_expression.loc[str(reference), genes].to_numpy(dtype=float)
    if float(reference_values.max()) == 0.0:
        return []
    effects = effects.loc[genes].to_numpy(dtype=float)
    denominators = denominators.loc[genes].to_numpy(dtype=float)
    differences = (
        identity_expression.loc[str(contact_identity), genes].to_numpy(dtype=float)
        - identity_expression.loc[str(noncontact_identity), genes].to_numpy(dtype=float)
    )
    if effect == "raw":
        scaled_effects = effects
        scaled_differences = differences
        valid = np.isfinite(scaled_effects) & np.isfinite(scaled_differences)
    elif effect == "standardized":
        valid = (denominators != 0.0) & np.isfinite(denominators)
        scaled_effects = np.divide(
            effects, denominators, out=np.zeros_like(effects), where=valid
        )
        scaled_differences = np.divide(
            differences, denominators, out=np.zeros_like(differences), where=valid
        )
    else:
        raise ValueError("effect must be raw or standardized")
    rows = [
        RankedProbe(gene, float(scaled_effect), float(scaled_difference), reading="gene")
        for gene, scaled_effect, scaled_difference, is_valid in zip(
            genes, scaled_effects, scaled_differences, valid
        )
        if is_valid and scaled_effect > 0.0
    ]
    return sorted(rows, key=lambda item: (-item.effect, item.key))


def _training_indices(
    labels: Sequence[str],
    contacts: pd.DataFrame,
    reference: str,
    contact_identity: str,
    noncontact_identity: str,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    contact_map = _contact_map(contacts)
    held_out = {str(contact_identity), str(noncontact_identity), str(reference)}
    positive: list[int] = []
    negative: list[int] = []
    for index, label in enumerate(labels):
        if label in held_out:
            continue
        value = contact_map.get(_canonical_pair(reference, label))
        if value == 1:
            positive.append(index)
        elif value == 0:
            negative.append(index)
    positions = {label: index for index, label in enumerate(labels)}
    return (
        np.asarray(positive, dtype=int),
        np.asarray(negative, dtype=int),
        positions[str(reference)],
        positions[str(contact_identity)],
        positions[str(noncontact_identity)],
    )


def build_production_training_indices(
    labels: Sequence[str],
    contacts: pd.DataFrame,
    triples: Sequence[ProductionTriple],
) -> tuple[ProductionTraining, ...]:
    label_order = tuple(str(label) for label in labels)
    contact_map = _contact_map(contacts)
    positions = {label: index for index, label in enumerate(label_order)}
    result = []
    for triple in triples:
        held_out = {
            triple.reference,
            triple.contact_identity,
            triple.noncontact_identity,
        }
        positive = []
        negative = []
        for label in sorted(label_order):
            if label in held_out:
                continue
            value = contact_map.get(_canonical_pair(triple.reference, label))
            if value == 1:
                positive.append(positions[label])
            elif value == 0:
                negative.append(positions[label])
        result.append(
            ProductionTraining(
                triple,
                tuple(positive),
                tuple(negative),
                positions[triple.reference],
                positions[triple.contact_identity],
                positions[triple.noncontact_identity],
            )
        )
    return tuple(result)


def make_production_stage(
    *,
    labels: Sequence[str],
    gene_names: Sequence[str],
    profiles: Mapping[str, np.ndarray],
    candidates: Sequence[OrderedCandidate],
    h_genes: Sequence[str],
    reference_identities: Sequence[str],
    sigma_x: Mapping[str, float],
    contacts: pd.DataFrame | None = None,
    triples: Sequence[ProductionTriple] = (),
    nodes: Sequence[object] = (),
    dataset: str = "synthetic",
    stage: int = 1,
    sister_high_confidence: Sequence[bool] = (),
    cousin_triples: Sequence[ProductionTriple] = (),
) -> ProductionStage:
    contacts = contacts if contacts is not None else pd.DataFrame(
        columns=["identity_a", "identity_b", "contact"]
    )
    return ProductionStage(
        tuple(str(label) for label in labels),
        tuple(str(gene) for gene in gene_names),
        {str(label): np.asarray(values, dtype=float) for label, values in profiles.items()},
        tuple(candidates),
        tuple(str(gene) for gene in h_genes),
        tuple(sorted(str(label) for label in reference_identities)),
        {str(gene): float(value) for gene, value in sigma_x.items()},
        build_production_training_indices(labels, contacts, triples),
        {str(label): _contact_partners(str(label), contacts) for label in labels},
        tuple(nodes),
        dataset,
        stage,
        tuple(bool(value) for value in sister_high_confidence),
        build_production_training_indices(labels, contacts, cousin_triples),
    )


def d_to_w(d: float) -> float:
    if d > 0.0:
        return 1.0
    if d < 0.0:
        return 0.0
    return 0.5


def _production_q(
    profiles: Mapping[str, np.ndarray], labels: Sequence[str]
) -> np.ndarray:
    return np.vstack([
        np.asarray(profiles[str(label)], dtype=float).mean(axis=0)
        for label in labels
    ])


def _production_apply_events(
    profiles: Mapping[str, np.ndarray],
    labels: Sequence[str],
    gene_names: Sequence[str],
    contact_partners: Mapping[str, Sequence[str]],
    events: Sequence[PlantEvent],
    delta: float,
    sigma_x: Mapping[str, float] | None,
) -> dict[str, np.ndarray]:
    result = {str(label): np.asarray(profiles[str(label)], dtype=float).copy() for label in labels}
    positions = {str(gene): index for index, gene in enumerate(gene_names)}
    for event in events:
        if event.signal_gene not in positions:
            raise ValueError(f"plant gene is absent from expression arrays: {event.signal_gene}")
        sigma = 1.0 if sigma_x is None else float(sigma_x[event.signal_gene])
        increment = float(delta) * float(event.scale) * sigma
        for partner in contact_partners.get(event.reference, ()):
            result[str(partner)][:, positions[event.signal_gene]] += increment
    return result


def _production_training_arrays(
    q: np.ndarray,
    training: ProductionTraining,
    column_positions: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    positive = np.asarray(training.positive_indices, dtype=int)
    negative = np.asarray(training.negative_indices, dtype=int)
    if len(positive) == 0 or len(negative) == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    if column_positions is None:
        positive_values = q[positive]
        negative_values = q[negative]
    else:
        selected_columns = np.asarray(column_positions, dtype=int)
        positive_values = q[positive][:, selected_columns]
        negative_values = q[negative][:, selected_columns]
    effects = positive_values.mean(axis=0) - negative_values.mean(axis=0)
    denominators = np.vstack([positive_values, negative_values]).std(axis=0, ddof=1)
    return effects, denominators


def _production_rank_a(
    q: np.ndarray,
    gene_positions: Mapping[str, int],
    candidates: Sequence[OrderedCandidate],
    training: ProductionTraining,
    *,
    effect: str,
    limit: int | None = None,
    values: np.ndarray | None = None,
    candidate_genes: Sequence[str] | None = None,
    reading: str | None = None,
) -> list[RankedProbe]:
    if not training.positive_indices or not training.negative_indices:
        return []
    if reading not in {None, "send", "receive"}:
        raise ValueError("reading must be send, receive, or None")
    candidate_genes = list(candidate_genes) if candidate_genes is not None else sorted(
        {
            gene
            for candidate in candidates
            for gene in (candidate.ligand, candidate.receptor)
            if gene in gene_positions
        }
    )
    candidate_effect_positions = {gene: index for index, gene in enumerate(candidate_genes)}
    full_positions = np.asarray([gene_positions[gene] for gene in candidate_genes], dtype=int)
    selected_values = (
        np.asarray(values, dtype=float)
        if values is not None
        else q[:, full_positions]
    )
    positive = np.asarray(training.positive_indices, dtype=int)
    negative = np.asarray(training.negative_indices, dtype=int)
    selected_effects, selected_denominators = _production_training_arrays(
        q, training, full_positions
    )
    reference = q[training.reference_index, full_positions]
    differences = q[training.contact_index, full_positions] - q[training.noncontact_index, full_positions]
    ligand_positions = np.asarray(
        [candidate_effect_positions.get(candidate.ligand, -1) for candidate in candidates],
        dtype=int,
    )
    receptor_positions = np.asarray(
        [candidate_effect_positions.get(candidate.receptor, -1) for candidate in candidates],
        dtype=int,
    )
    valid_candidates = (ligand_positions >= 0) & (receptor_positions >= 0)
    if not np.any(valid_candidates):
        return []
    reference_positions = np.vstack([ligand_positions, receptor_positions])
    partner_positions = np.vstack([receptor_positions, ligand_positions])
    reference_values = reference[reference_positions]
    raw_effects = reference_values * selected_effects[partner_positions]
    raw_differences = reference_values * differences[partner_positions]
    if effect == "raw":
        scaled_effects = raw_effects
        scaled_differences = raw_differences
        valid = np.isfinite(scaled_effects) & np.isfinite(scaled_differences)
    elif effect == "standardized":
        denominators = selected_denominators[partner_positions]
        valid = (denominators != 0.0) & np.isfinite(denominators)
        scaled_effects = np.divide(
            raw_effects, denominators, out=np.full_like(raw_effects, -np.inf), where=valid
        )
        scaled_differences = np.divide(
            raw_differences, denominators, out=np.zeros_like(raw_differences), where=valid
        )
        valid &= np.isfinite(scaled_effects) & np.isfinite(scaled_differences)
    else:
        raise ValueError("effect must be raw or standardized")
    valid &= valid_candidates[np.newaxis, :] & (scaled_effects > 0.0)
    if reading == "send":
        valid[1, :] = False
    elif reading == "receive":
        valid[0, :] = False
    flat_valid = np.flatnonzero(valid.ravel())
    if len(flat_valid) == 0:
        return []
    readings, candidate_indices = np.unravel_index(flat_valid, valid.shape)
    file_orders = np.asarray([candidate.file_order for candidate in candidates], dtype=int)
    order = np.lexsort(
        (
            readings,
            file_orders[candidate_indices],
            -scaled_effects[readings, candidate_indices],
        )
    )
    if limit is not None:
        order = order[:limit]
    return [
        RankedProbe(
            f"a:{file_orders[candidate_indices[index]]}:{'send' if readings[index] == 0 else 'receive'}",
            float(scaled_effects[readings[index], candidate_indices[index]]),
            float(scaled_differences[readings[index], candidate_indices[index]]),
            int(file_orders[candidate_indices[index]]),
            "send" if readings[index] == 0 else "receive",
        )
        for index in order
    ]


def _production_rank_c(
    q: np.ndarray,
    gene_positions: Mapping[str, int],
    h_genes: Sequence[str],
    training: ProductionTraining,
    *,
    effect: str,
    limit: int | None = None,
    values: np.ndarray | None = None,
    filtered_h_genes: Sequence[str] | None = None,
    h_positions: np.ndarray | None = None,
    h_name_array: np.ndarray | None = None,
) -> list[RankedProbe]:
    if not training.positive_indices or not training.negative_indices:
        return []
    h = list(filtered_h_genes) if filtered_h_genes is not None else [
        gene for gene in h_genes if gene in gene_positions
    ]
    h_positions = (
        np.asarray(h_positions, dtype=int)
        if h_positions is not None
        else np.asarray([gene_positions[gene] for gene in h], dtype=int)
    )
    if not h or float(q[training.reference_index, h_positions].max()) == 0.0:
        return []
    selected = np.asarray(values, dtype=float) if values is not None else q[:, h_positions]
    positive = np.asarray(training.positive_indices, dtype=int)
    negative = np.asarray(training.negative_indices, dtype=int)
    effects, denominators = _production_training_arrays(q, training, h_positions)
    differences = selected[training.contact_index] - selected[training.noncontact_index]
    if effect == "raw":
        scaled_effects = effects
        scaled_differences = differences
    elif effect == "standardized":
        valid = (denominators != 0.0) & np.isfinite(denominators)
        scaled_effects = np.divide(effects, denominators, out=np.zeros_like(effects), where=valid)
        scaled_differences = np.divide(
            differences, denominators, out=np.zeros_like(differences), where=valid
        )
    else:
        raise ValueError("effect must be raw or standardized")
    valid_indices = np.flatnonzero(
        np.isfinite(scaled_effects)
        & (scaled_effects > 0.0)
        & np.isfinite(scaled_differences)
    )
    if limit is not None and len(valid_indices) > limit:
        shortlist_positions = np.argpartition(
            -scaled_effects[valid_indices], limit - 1
        )[:limit]
        boundary = float(scaled_effects[valid_indices[shortlist_positions]].min())
        valid_indices = valid_indices[scaled_effects[valid_indices] >= boundary]
    names = h_name_array if h_name_array is not None else np.asarray(h, dtype=str)
    order = valid_indices[
        np.lexsort((names[valid_indices], -scaled_effects[valid_indices]))
    ]
    if limit is not None:
        order = order[:limit]
    return [
        RankedProbe(
            h[index],
            float(scaled_effects[index]),
            float(scaled_differences[index]),
            reading="gene",
        )
        for index in order
    ]


def score_production_stage(
    profiles: Mapping[str, np.ndarray],
    *,
    gene_names: Sequence[str],
    training: Sequence[ProductionTraining],
    candidates: Sequence[OrderedCandidate],
    h_genes: Sequence[str],
    contact_partners: Mapping[str, Sequence[str]],
    events: Sequence[PlantEvent],
    delta: float,
    layer: str,
    stability_indices: Sequence[Mapping[str, Sequence[int]]],
    variants: Sequence[Variant],
    sigma_x: Mapping[str, float] | None = None,
    stability_expressions: Sequence[Mapping[str, np.ndarray]] | None = None,
    reading: str | None = None,
) -> ProductionStageResult:
    if layer not in {"a", "c"}:
        raise ValueError("layer must be a or c")
    labels = tuple(str(label) for label in profiles)
    planted_profiles = _production_apply_events(
        profiles,
        labels,
        gene_names,
        contact_partners,
        events,
        delta,
        sigma_x,
    )
    q = _production_q(planted_profiles, labels)
    stability_enabled = any(variant.pi is not None for variant in variants)
    if stability_enabled and stability_expressions is None:
        mapped_stability_indices = tuple(
            _production_indices_mapping(indices) for indices in stability_indices
        )
        q_stars = [
            _production_q(
                {
                    label: planted_profiles[label][np.asarray(indices[label], dtype=int)]
                    for label in labels
                },
                labels,
            )
            for indices in mapped_stability_indices
        ]
    elif stability_enabled:
        q_stars = [_production_q(values, labels) for values in stability_expressions]
    else:
        q_stars = []
    gene_positions = {str(gene): index for index, gene in enumerate(gene_names)}
    effects = tuple(sorted({variant.effect for variant in variants}))
    if layer == "a":
        rank_function = _production_rank_a
        subset_genes = sorted(
            {
                gene
                for candidate in candidates
                for gene in (candidate.ligand, candidate.receptor)
                if gene in gene_positions
            }
        )
        rank_kwargs = {"candidates": candidates, "candidate_genes": subset_genes}
    else:
        rank_function = _production_rank_c
        subset_genes = [gene for gene in h_genes if gene in gene_positions]
        rank_kwargs = {
            "h_genes": h_genes,
            "filtered_h_genes": subset_genes,
            "h_positions": np.asarray(
                [gene_positions[gene] for gene in subset_genes], dtype=int
            ),
            "h_name_array": np.asarray(subset_genes, dtype=str),
        }
    subset_positions = np.asarray([gene_positions[gene] for gene in subset_genes], dtype=int)

    def rank_for(
        expression: np.ndarray,
        record: ProductionTraining,
        effect: str,
        limit: int | None,
        selected_values: np.ndarray,
    ) -> list[RankedProbe]:
        kwargs = {
            "q": expression,
            "gene_positions": gene_positions,
            "training": record,
            "effect": effect,
            "values": selected_values,
            "limit": limit,
            **rank_kwargs,
        }
        if layer == "a":
            kwargs["reading"] = reading
        return rank_function(**kwargs)

    base_rankings: dict[str, tuple[list[RankedProbe], ...]] = {}
    resampled_rankings: dict[str, tuple[tuple[list[RankedProbe], ...], ...]] = {}
    q_selected_values = q[:, subset_positions]
    resampled_selected_values = tuple(
        (q_star, q_star[:, subset_positions]) for q_star in q_stars
    )
    for effect in effects:
        base_rankings[effect] = tuple(
            rank_for(q, record, effect, None, q_selected_values)
            for record in training
        )
        resampled_rankings[effect] = tuple(
            tuple(
                rank_for(
                    q_star,
                    record,
                    effect,
                    max((variant.m for variant in variants), default=0),
                    selected_values,
                )
                for q_star, selected_values in resampled_selected_values
            )
            for record in training
        )
    variant_results: dict[str, ProductionVariantResult] = {}
    for variant in variants:
        selected_all: list[tuple[str, ...]] = []
        d_all: list[float] = []
        w_all: list[float] = []
        for triple_index, record in enumerate(training):
            base_ranked = base_rankings[variant.effect][triple_index]
            if variant.pi is None:
                selected = base_ranked[: variant.m]
            else:
                resampled_ranked = resampled_rankings[variant.effect][triple_index]
                stable = stable_candidate_keys(
                    [[item.key for item in ranked[: variant.m]] for ranked in resampled_ranked],
                    threshold=math.ceil(len(q_stars) * variant.pi),
                )
                selected = [item for item in base_ranked if item.key in stable][: variant.m]
            d = float(sum(item.contribution for item in selected))
            selected_all.append(tuple(item.key for item in selected))
            d_all.append(d)
            w_all.append(d_to_w(d))
        variant_results[variant.name] = ProductionVariantResult(
            tuple(selected_all), tuple(d_all), tuple(w_all), float(sum(w_all))
        )
    return ProductionStageResult(variant_results)


def _score_primary_stage_variant(
    stage: ProductionStage,
    profiles: Mapping[str, np.ndarray],
    indices: Sequence[ProductionStabilityIndices],
    variant: Variant,
    *,
    layer: str,
    training: Sequence[ProductionTraining] | None = None,
    reading: str | None = None,
) -> ProductionVariantResult:
    result = score_production_stage(
        profiles,
        gene_names=stage.gene_names,
        training=stage.training if training is None else training,
        candidates=stage.candidates,
        h_genes=stage.h_genes,
        contact_partners=stage.contact_partners,
        events=(),
        delta=0.0,
        layer=layer,
        stability_indices=indices,
        variants=(variant,),
        sigma_x=stage.sigma_x,
        reading=reading,
    )
    return result.variants[variant.name]


def _t2_sum(result: ProductionVariantResult, selected: Sequence[int] | None = None) -> int:
    weights = result.w if selected is None else tuple(result.w[index] for index in selected)
    return int(sum(t2_from_w(weights)))


def score_primary_evaluation(
    stages: Sequence[ProductionStage],
    evaluation: PrimaryEvaluationInput,
    *,
    variants: Mapping[str, Variant],
    include_details: bool = False,
) -> PrimaryEvaluationResult:
    """Score one primary evaluation without drawing any random values."""

    if set(variants) != {"a", "c"}:
        raise ValueError("primary variants must contain exactly tiers a and c")
    if len(evaluation.mappings) != len(stages) or len(evaluation.stability_indices) != len(stages):
        raise ValueError("primary evaluation does not match stage count")
    primary_t2 = {"a": 0, "c": 0}
    per_stage_t2: dict[str, dict[str, int]] = {}
    secondary: dict[tuple[str, str], int] = {}
    reproducibility: dict[tuple[str, str], int] = {}
    reproducibility_candidates: dict[tuple[str, str], tuple[str, ...]] = {}
    details: list[Mapping[str, object]] = []
    for stage, mapping, indices in zip(stages, evaluation.mappings, evaluation.stability_indices):
        profiles = _production_apply_mapping(stage.profiles, stage.labels, mapping)
        stage_key = _stage_key(stage)
        stage_t2: dict[str, int] = {}
        selected_by_tier: dict[str, tuple[tuple[str, ...], ...]] = {}
        for tier in ("a", "c"):
            variant = variants[tier]
            result = _score_primary_stage_variant(
                stage, profiles, indices, variant, layer=tier
            )
            stage_t2[tier] = _t2_sum(result)
            primary_t2[tier] += stage_t2[tier]
            selected_by_tier[tier] = result.selected
            if tier == "a":
                for reading in ("send", "receive"):
                    reading_result = _score_primary_stage_variant(
                        stage, profiles, indices, variant, layer=tier, reading=reading
                    )
                    secondary[(f"{reading}_only", tier)] = secondary.get(
                        (f"{reading}_only", tier), 0
                    ) + _t2_sum(reading_result)
            high_indices = tuple(
                index
                for index, is_high in enumerate(stage.sister_high_confidence)
                if is_high
            )
            high_result = _score_primary_stage_variant(
                stage,
                profiles,
                indices,
                variant,
                layer=tier,
                training=tuple(stage.training[index] for index in high_indices),
            )
            secondary["high_confidence", tier] = secondary.get(
                ("high_confidence", tier), 0
            ) + _t2_sum(high_result)
            cousin_result = _score_primary_stage_variant(
                stage,
                profiles,
                indices,
                variant,
                layer=tier,
                training=stage.cousin_training,
            )
            secondary["cousin", tier] = secondary.get(("cousin", tier), 0) + _t2_sum(
                cousin_result
            )
            if include_details:
                for record_index, (record, selected, d, w) in enumerate(zip(
                    stage.training,
                    result.selected,
                    result.d,
                    result.w,
                )):
                    details.append(
                        {
                            "dataset": stage.dataset,
                            "stage": stage.stage,
                            "tier": tier,
                            "reference": record.triple.reference,
                            "contact_identity": record.triple.contact_identity,
                            "noncontact_identity": record.triple.noncontact_identity,
                            "high_confidence": bool(
                                stage.sister_high_confidence[record_index]
                            ) if record_index < len(stage.sister_high_confidence) else False,
                            "n_plus": len(record.positive_indices),
                            "n_minus": len(record.negative_indices),
                            "d": float(d),
                            "w": float(w),
                            "selected": tuple(item for item in selected),
                        }
                    )
        per_stage_t2[stage_key] = stage_t2
        for tier in ("a", "c"):
            references: dict[str, set[str]] = {}
            for record, selected in zip(stage.training, selected_by_tier[tier]):
                for candidate in selected:
                    references.setdefault(candidate, set()).add(record.triple.reference)
            key = (stage_key, tier)
            maximum = max((len(values) for values in references.values()), default=0)
            reproducibility[key] = maximum
            reproducibility_candidates[key] = tuple(
                sorted(candidate for candidate, values in references.items() if len(values) == maximum)
            ) if maximum else ()
            secondary["reproducibility", tier] = secondary.get(
                ("reproducibility", tier), 0
            ) + maximum
    return PrimaryEvaluationResult(
        evaluation.evaluation_index,
        primary_t2,
        per_stage_t2,
        secondary,
        reproducibility,
        reproducibility_candidates,
        tuple(details) if include_details else (),
    )


def score_tier_c(
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    reference: str,
    contact_identity: str,
    noncontact_identity: str,
    h_genes: Sequence[str],
    *,
    m: int,
    effect: str,
    stable_keys: set[str] | None = None,
) -> ProbeScore:
    training = compute_training_effects(
        identity_expression, contacts, reference, contact_identity, noncontact_identity, h_genes
    )
    if not training.positive_labels or not training.negative_labels:
        return ProbeScore((), 0.0, 0.5, len(training.positive_labels), len(training.negative_labels))
    ranked = rank_tier_c_candidates(
        identity_expression,
        contacts,
        reference,
        contact_identity,
        noncontact_identity,
        h_genes,
        effect=effect,
    )
    return _score_ranked(
        ranked,
        m=m,
        stable_keys=stable_keys,
        n_plus=len(training.positive_labels),
        n_minus=len(training.negative_labels),
    )


def bruteforce_tier_c_selection(
    identity_expression: pd.DataFrame,
    contacts: pd.DataFrame,
    reference: str,
    contact_identity: str,
    noncontact_identity: str,
    h_genes: Sequence[str],
    *,
    m: int,
    effect: str,
) -> list[RankedProbe]:
    training = compute_training_effects(
        identity_expression, contacts, reference, contact_identity, noncontact_identity, h_genes
    )
    reference_values = identity_expression.loc[str(reference), list(h_genes)]
    if not training.positive_labels or not training.negative_labels or float(reference_values.max()) == 0.0:
        return []
    best: dict[str, float] = {}
    for partner_gene in h_genes:
        for reference_gene in h_genes:
            value = float(reference_values[reference_gene] * training.effects[partner_gene])
            scaled = _scaled_value(value, float(training.denominators[partner_gene]), effect)
            if scaled is not None:
                best[partner_gene] = max(best.get(partner_gene, float("-inf")), scaled)
    selected = [
        RankedProbe(
            key=gene,
            effect=value,
            contribution=_scaled_value(
                float(identity_expression.loc[str(contact_identity), gene] - identity_expression.loc[str(noncontact_identity), gene]),
                float(training.denominators[gene]),
                effect,
            ) or 0.0,
        )
        for gene, value in best.items()
        if value > 0.0
    ]
    return sorted(selected, key=lambda item: (-item.effect, item.key))[:m]


def stable_candidate_keys(rankings: Sequence[Sequence[str]], *, threshold: int) -> set[str]:
    counts: dict[str, int] = {}
    for ranking in rankings:
        for key in ranking:
            counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count >= threshold}


def select_stable_candidates(
    base_ranked: Sequence[RankedProbe],
    resampled_rankings: Sequence[Sequence[str]],
    *,
    m: int,
    pi: float | None,
) -> list[RankedProbe]:
    if pi is None:
        return list(base_ranked[:m])
    threshold = int(math.ceil(len(resampled_rankings) * pi))
    stable = stable_candidate_keys(resampled_rankings, threshold=threshold)
    return [item for item in base_ranked if item.key in stable][:m]


def resample_identity_expression(
    profiles: Mapping[str, Sequence[EmbryoProfile]],
    indices: Mapping[str, Sequence[int]],
) -> pd.DataFrame:
    rows = []
    labels = sorted(str(label) for label in profiles)
    for label in labels:
        selected = [profiles[label][int(index)].values.to_numpy(dtype=float) for index in indices[label]]
        rows.append(np.vstack(selected).mean(axis=0))
    columns = [str(column) for column in profiles[labels[0]][0].values.index]
    return pd.DataFrame(np.vstack(rows), index=labels, columns=columns, dtype=float)


def draw_stability_indices(
    profiles: Mapping[str, Sequence[EmbryoProfile]], rng: np.random.Generator
) -> dict[str, np.ndarray]:
    return {
        label: rng.integers(0, len(profiles[label]), size=len(profiles[label]))
        for label in sorted(profiles)
    }


def stability_stream_trace(
    profiles: Mapping[str, Sequence[EmbryoProfile]], *, evaluations: int, B_s: int, seed: int,
    variants: Sequence[Variant] | None = None,
) -> list[tuple[tuple[str, tuple[int, ...]], ...]]:
    rng = np.random.default_rng(seed)
    trace = []
    for _evaluation in range(evaluations):
        for _resample in range(B_s):
            indices = draw_stability_indices(profiles, rng)
            trace.append(tuple((label, tuple(map(int, indices[label]))) for label in sorted(indices)))
    return trace


def sample_permutation_trace(stage_specs: Sequence[tuple[str, int, Iterable[str]]], *, B: int, seed: int):
    return M7.sample_permutation_trace(stage_specs, B=B, seed=seed)


def enumerate_permutations(labels: Iterable[str], nodes: Sequence[object]) -> list[dict[str, str]]:
    return [M7.permutation_from_bits(labels, nodes, bits) for bits in itertools.product([0, 1], repeat=len(nodes))]


def draw_random_permutation(
    labels: Iterable[str], nodes: Sequence[object], rng: np.random.Generator
) -> dict[str, str]:
    return M7._random_permutation(tuple(labels), nodes, rng)


def _contact_partners(reference: str, contacts: pd.DataFrame) -> tuple[str, ...]:
    result = []
    for row in contacts.itertuples(index=False):
        pair = _canonical_pair(row.identity_a, row.identity_b)
        if int(row.contact) != 1 or reference not in pair:
            continue
        result.append(pair[1] if pair[0] == reference else pair[0])
    return tuple(sorted(set(result)))


def apply_plant_events(
    profiles: Mapping[str, Sequence[EmbryoProfile]],
    contacts: pd.DataFrame,
    events: Sequence[PlantEvent],
    *,
    delta: float,
    sigma_x: Mapping[str, float] | pd.Series,
) -> dict[str, tuple[EmbryoProfile, ...]]:
    result = {
        label: tuple(EmbryoProfile(item.sample_id, item.values.copy()) for item in values)
        for label, values in profiles.items()
    }
    for event in events:
        increment = float(delta) * float(event.scale) * float(sigma_x[event.signal_gene])
        for partner in _contact_partners(event.reference, contacts):
            updated = []
            for profile in result[partner]:
                values = profile.values.copy()
                values[event.signal_gene] += increment
                updated.append(EmbryoProfile(profile.sample_id, values))
            result[partner] = tuple(updated)
    return result


def variant_sort_key(name: str) -> tuple[int, int, int]:
    parts = str(name).split("_")
    m = int(parts[0][1:])
    effect_order = 0 if parts[1] == "raw" else 1
    stability_order = 0 if parts[2] == "off" else 1
    return m, effect_order, stability_order


def all_variants() -> tuple[Variant, ...]:
    return tuple(
        Variant(m, effect, pi)
        for m in (1, 3, 10)
        for effect in ("raw", "standardized")
        for pi in (None, 0.6)
    )


def select_variants(detections: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    selected: dict[str, str] = {}
    steps: dict[str, str] = {}
    for tier, frame in detections.groupby("tier", sort=True):
        candidate_scores = (
            frame.loc[frame["delta"].isin([0.5, 1.0])]
            .groupby("variant", sort=False)["k"]
            .mean()
        )
        if candidate_scores.empty:
            raise ValueError(f"no variant selection rows for tier {tier}")
        best_score = float(candidate_scores.max())
        candidates = sorted(
            [str(name) for name, score in candidate_scores.items() if float(score) == best_score],
            key=variant_sort_key,
        )
        selected[tier] = candidates[0]
        differing = []
        for index, label in enumerate(("m", "effect", "pi")):
            values = {variant_sort_key(name)[index] for name in candidates}
            if len(values) > 1:
                differing.append(label)
        steps[tier] = differing[0] if differing else "none"
    return selected, steps


def delta_zero_stop_triggered(delta_zero_counts: Mapping[str, int]) -> bool:
    return any(int(value) >= DELTA_ZERO_STOP_COUNT for value in delta_zero_counts.values())


def delta_two_power_stop_triggered(delta_two_counts: Mapping[str, int]) -> bool:
    return all(
        int(delta_two_counts.get(tier, 0)) < DELTA_TWO_MIN_COUNT for tier in ("a", "c")
    )


def stop_rules_triggered(delta_zero_counts: Mapping[str, int], delta_two_counts: Mapping[str, int]) -> bool:
    return delta_zero_stop_triggered(delta_zero_counts) or delta_two_power_stop_triggered(delta_two_counts)


def secondary_sums(triple_scores: pd.DataFrame, cousin_scores: pd.DataFrame) -> dict[str, float]:
    return {
        "all_triples": float(triple_scores["w"].sum()),
        "high_confidence": float(triple_scores.loc[triple_scores["high_confidence"], "w"].sum()),
        "cousin": float(cousin_scores["w"].sum()),
    }


def calibration_output_frames(summary: CalibrationSummary) -> dict[str, pd.DataFrame]:
    return {
        "detection_counts.csv": summary.detections,
        "selected_variants.csv": summary.selected,
        "delta_zero_check.csv": summary.delta_zero,
        "stop_rules.csv": summary.stop_rules,
    }


def _compose_mapping(
    left: Mapping[str, str], right: Mapping[str, str], labels: Iterable[str]
) -> dict[str, str]:
    return {str(label): right[left[str(label)]] for label in labels}


def _synthetic_selection_signature(
    profiles: Mapping[str, Sequence[EmbryoProfile]],
    *,
    sigma_x: Mapping[str, float],
    base_expression: pd.DataFrame,
    use_unflipped_quantile: bool,
    delta: float,
    sequence_index: int,
) -> tuple[object, ...]:
    expression = identity_expression_from_profiles(profiles)
    reference = "Aa"
    ligands = ("l1", "l2", "l3")
    receptors = {"l1": "h1", "l2": "h2", "l3": "h3"}
    threshold_values = (base_expression if use_unflipped_quantile else expression).loc[reference, list(ligands)]
    threshold = float(np.quantile(threshold_values.to_numpy(dtype=float), 0.75, method="linear"))
    eligible = [
        gene
        for gene in ligands
        if float(expression.loc[reference, gene]) >= threshold and sigma_x[receptors[gene]] > 0
    ]
    if not eligible:
        raise ValueError("synthetic calibration has no ligand candidate")
    rng = np.random.default_rng(9000 + sequence_index)
    ligand = str(rng.choice(eligible))
    receptor = receptors[ligand]
    target = "Ba"
    target_values = profiles[target][0].values.copy()
    target_values[receptor] += delta * float(sigma_x[receptor])
    return ligand, receptor, round(float(target_values[receptor]), 8)


def synthetic_selection_distribution_invariant() -> bool:
    labels = ("Aa", "Ap", "Ba", "Bp", "Ca", "Cp")
    nodes = [
        M7.LineageNode("A", ("Aa", "Ap"), 1),
        M7.LineageNode("B", ("Ba", "Bp"), 1),
        M7.LineageNode("C", ("Ca", "Cp"), 1),
    ]
    profiles = {
        label: (
            EmbryoProfile(
                label,
                pd.Series(
                    {
                        "l1": float(index % 3),
                        "l2": float((index + 1) % 4),
                        "l3": float((index + 2) % 5),
                        "h1": float(index + 1),
                        "h2": float((index + 2) * 2),
                        "h3": float((index + 3) * 3),
                    },
                    dtype=float,
                ),
            ),
        )
        for index, label in enumerate(labels)
    }
    sigma_table = compute_sigma_x(profiles).set_index("gene")
    sigma_x = sigma_table["sigma_x"].to_dict()
    if not any(value > 0 for value in sigma_x.values()):
        return False
    base_expression = identity_expression_from_profiles(profiles)
    group = enumerate_permutations(labels, nodes)
    signatures = []
    for start in group:
        sequence_signatures = []
        for sequence_index, (first, second) in enumerate(itertools.product(group, repeat=2)):
            first_map = _compose_mapping(start, first, labels)
            combined = _compose_mapping(first_map, second, labels)
            world = apply_list_permutation(profiles, combined)
            sequence_signatures.append(
                _synthetic_selection_signature(
                    world,
                    sigma_x=sigma_x,
                    base_expression=base_expression,
                    use_unflipped_quantile=False,
                    delta=1.0,
                    sequence_index=sequence_index,
                )
            )
        signatures.append(tuple(sorted(sequence_signatures)))
    if len(set(signatures)) != 1:
        return False
    no_plant = _synthetic_selection_signature(
        profiles,
        sigma_x=sigma_x,
        base_expression=base_expression,
        use_unflipped_quantile=False,
        delta=0.0,
        sequence_index=0,
    )
    with_plant = _synthetic_selection_signature(
        profiles,
        sigma_x=sigma_x,
        base_expression=base_expression,
        use_unflipped_quantile=False,
        delta=1.0,
        sequence_index=0,
    )
    if no_plant == with_plant:
        return False
    wrong_signatures = []
    for start in group:
        sequence_signatures = []
        for sequence_index, (first, second) in enumerate(itertools.product(group, repeat=2)):
            first_map = _compose_mapping(start, first, labels)
            combined = _compose_mapping(first_map, second, labels)
            world = apply_list_permutation(profiles, combined)
            sequence_signatures.append(
                _synthetic_selection_signature(
                    world,
                    sigma_x=sigma_x,
                    base_expression=base_expression,
                    use_unflipped_quantile=True,
                    delta=1.0,
                    sequence_index=sequence_index,
                )
            )
        wrong_signatures.append(tuple(sorted(sequence_signatures)))
    return len(set(wrong_signatures)) > 1


def _sigma_map(stage: StageSurvey) -> dict[str, float]:
    return stage.sigma_x.set_index("gene")["sigma_x"].astype(float).to_dict()


def _stage_reference_identities(stage: StageSurvey) -> tuple[str, ...]:
    return tuple(sorted(stage.sister_triples["reference"].astype(str).unique()))


def plant_production_events(
    stage: ProductionStage,
    profiles: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    *,
    use_unflipped_quantile: bool = False,
    quantile_profiles: Mapping[str, np.ndarray] | None = None,
) -> dict[str, tuple[PlantEvent, ...]]:
    """Production implant entry; all RNG consumption follows F4."""

    references = tuple(sorted(stage.reference_identities))
    if not references:
        raise ValueError("no reference identities")
    selected = rng.choice(references, size=len(references) // 2, replace=False)
    selected_references = tuple(sorted(str(value) for value in selected))
    q_profiles = quantile_profiles if use_unflipped_quantile and quantile_profiles is not None else profiles
    q = _production_q(profiles, stage.labels)
    quantile_q = _production_q(q_profiles, stage.labels)
    label_positions = {label: index for index, label in enumerate(stage.labels)}
    gene_positions = {gene: index for index, gene in enumerate(stage.gene_names)}
    ligand_to_receptors: dict[str, list[str]] = {}
    for candidate in stage.candidates:
        if stage.sigma_x.get(candidate.receptor, 0.0) > 0.0:
            ligand_to_receptors.setdefault(candidate.ligand, []).append(candidate.receptor)
    ligands = sorted(ligand_to_receptors)
    if not ligands:
        raise ValueError("empty tier-a ligand candidates")
    a_events: list[PlantEvent] = []
    for reference in selected_references:
        reference_index = label_positions[reference]
        threshold_values = np.asarray(
            [quantile_q[reference_index, gene_positions[ligand]] for ligand in ligands],
            dtype=float,
        )
        threshold = float(np.quantile(threshold_values, 0.75, method="linear"))
        eligible_ligands = [
            ligand
            for ligand in ligands
            if q[reference_index, gene_positions[ligand]] >= threshold
        ]
        if not eligible_ligands:
            raise ValueError("empty tier-a quantile candidates")
        ligand = str(rng.choice(eligible_ligands))
        receptors = ligand_to_receptors[ligand]
        if not receptors:
            raise ValueError("empty tier-a receptor candidates")
        receptor = str(rng.choice(receptors))
        a_events.append(PlantEvent(reference, "a", receptor))
    c_candidates = [gene for gene in stage.h_genes if stage.sigma_x.get(gene, 0.0) > 0.0]
    if not c_candidates:
        raise ValueError("empty tier-c candidates")
    c_events = [
        PlantEvent(reference, "c", str(rng.choice(c_candidates)))
        for reference in selected_references
    ]
    return {"a": tuple(a_events), "c": tuple(c_events)}


def _production_apply_mapping(
    profiles: Mapping[str, np.ndarray],
    labels: Sequence[str],
    mapping: Mapping[str, str],
) -> dict[str, np.ndarray]:
    """Move complete embryo lists according to a null mapping."""

    if set(mapping) != set(labels) or set(mapping.values()) != set(labels):
        raise ValueError("production null mapping must be a bijection")
    moved = {
        str(mapping[str(label)]): np.asarray(profiles[str(label)], dtype=float).copy()
        for label in labels
    }
    return {str(label): moved[str(label)] for label in labels}


def _draw_production_indices(
    profiles: Mapping[str, np.ndarray], rng: np.random.Generator
) -> ProductionStabilityIndices:
    """Draw, concatenate, and retain bootstrap indices in sorted identity order."""

    labels = tuple(sorted(str(label) for label in profiles))
    parts = tuple(
        rng.integers(0, len(profiles[label]), size=len(profiles[label]))
        for label in labels
    )
    values = np.concatenate(parts) if parts else np.empty(0, dtype=int)
    return ProductionStabilityIndices(
        labels,
        tuple(len(part) for part in parts),
        np.asarray(values, dtype=int),
    )


def primary_evaluation_stream(
    stages: Sequence[ProductionStage],
    *,
    B: int = PRIMARY_B,
    seeds: Mapping[str, int] = PRIMARY_SEEDS,
):
    """Yield the observed evaluation and then B null evaluations.

    All mappings and bootstrap indices are drawn in the parent process.  The
    first evaluation is the identity mapping but still consumes its complete
    stability draw, as registered in v4 section 5.1.
    """

    null_rng = np.random.default_rng(seeds["null"])
    stability_rng = np.random.default_rng(seeds["stability"])
    identity_mappings = tuple(
        {label: label for label in stage.labels} for stage in stages
    )
    for evaluation_index in range(int(B) + 1):
        mappings: list[dict[str, str]] = []
        if evaluation_index == 0:
            mappings.extend(dict(mapping) for mapping in identity_mappings)
        else:
            for stage in stages:
                mappings.append(
                    M7._random_permutation(
                        stage.labels,
                        stage.nodes,
                        null_rng,
                        dataset=stage.dataset,
                        stage=stage.stage,
                        permutation=evaluation_index - 1,
                    )
                )
        per_stage_indices: list[tuple[ProductionStabilityIndices, ...]] = []
        for stage, mapping in zip(stages, mappings):
            mapped_profiles = _production_apply_mapping(
                stage.profiles, stage.labels, mapping
            )
            per_stage_indices.append(
                tuple(
                    _draw_production_indices(mapped_profiles, stability_rng)
                    for _ in range(B_S)
                )
            )
        yield PrimaryEvaluationInput(
            evaluation_index,
            tuple(mappings),
            tuple(per_stage_indices),
        )


def _production_indices_mapping(
    indices: ProductionStabilityIndices | Mapping[str, Sequence[int]],
) -> Mapping[str, Sequence[int]]:
    if isinstance(indices, ProductionStabilityIndices):
        return indices.as_mapping()
    return indices


def _primary_worker(
    payload: tuple[PrimaryEvaluationInput, Mapping[str, Variant]]
) -> PrimaryEvaluationResult:
    evaluation, variants = payload
    return score_primary_evaluation(_PRODUCTION_WORKER_STAGES, evaluation, variants=variants)


def _score_primary_stage_t2(
    stage: ProductionStage,
    stability_indices: Sequence[ProductionStabilityIndices],
    *,
    variants: Mapping[str, Variant],
    mapping: Mapping[str, str] | None = None,
) -> dict[str, int]:
    profiles = (
        _production_apply_mapping(stage.profiles, stage.labels, mapping)
        if mapping is not None
        else {label: np.asarray(values, dtype=float).copy() for label, values in stage.profiles.items()}
    )
    return {
        tier: _t2_sum(
            _score_primary_stage_variant(
                stage,
                profiles,
                stability_indices,
                variants[tier],
                layer=tier,
            )
        )
        for tier in ("a", "c")
    }


def _primary_enumeration_worker(
    payload: tuple[PrimaryEnumerationInput, Mapping[str, Variant]]
) -> PrimaryEnumerationResult:
    task, variants = payload
    stage = _PRODUCTION_WORKER_STAGES[task.stage_index]
    values = _score_primary_stage_t2(
        stage,
        task.stability_indices,
        variants=variants,
        mapping=task.mapping,
    )
    return PrimaryEnumerationResult(
        task.stage_index,
        task.group_index,
        values["a"],
        values["c"],
    )


def _primary_timing_worker(
    payload: tuple[PrimaryEvaluationInput, Mapping[str, Variant]]
) -> tuple[int, float, float, int, int]:
    evaluation, variants = payload
    started = time.perf_counter()
    score_primary_evaluation(_PRODUCTION_WORKER_STAGES, evaluation, variants=variants)
    elapsed = time.perf_counter() - started
    return evaluation.evaluation_index, elapsed, 0.0, 1, 0


def _bounded_primary_map(
    stages: Sequence[ProductionStage],
    payloads: Iterable[object],
    *,
    worker,
    n_workers: int,
    sort_key,
) -> list[object]:
    """Run primary tasks through one bounded, ordered-result process-pool path."""

    _production_worker_initializer(stages)
    processes = max(1, int(n_workers))
    if processes == 1:
        return sorted([worker(payload) for payload in payloads], key=sort_key)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=processes,
        mp_context=context,
        initializer=_production_worker_initializer,
        initargs=(tuple(stages), None),
    ) as executor:
        pending = set()
        results = []
        iterator = iter(payloads)

        def submit_until_full() -> None:
            while len(pending) < processes:
                try:
                    payload = next(iterator)
                except StopIteration:
                    return
                pending.add(executor.submit(worker, payload))

        submit_until_full()
        while pending:
            done, pending_after = wait(pending, return_when=FIRST_COMPLETED)
            pending = pending_after
            results.extend(future.result() for future in done)
            submit_until_full()
    return sorted(results, key=sort_key)


def evaluate_primary(
    stages: Sequence[ProductionStage],
    evaluations: Iterable[PrimaryEvaluationInput],
    *,
    variants: Mapping[str, Variant],
    n_workers: int = 1,
    timing_only: bool = False,
) -> list[PrimaryEvaluationResult] | ProductionTiming:
    """Evaluate prepared primary inputs with bounded in-flight work."""

    if timing_only:
        worker = _primary_timing_worker
    else:
        worker = _primary_worker
    started = time.perf_counter()
    results = _bounded_primary_map(
        stages,
        ((evaluation, variants) for evaluation in evaluations),
        worker=worker,
        n_workers=n_workers,
        sort_key=(lambda item: item[0]) if timing_only else (lambda item: item.evaluation_index),
    )
    if timing_only:
        return ProductionTiming(
            sum(item[1] for item in results),
            sum(item[2] for item in results),
            sum(item[3] for item in results),
            sum(item[4] for item in results),
            time.perf_counter() - started,
        )
    return results


def evaluate_primary_enumeration(
    stages: Sequence[ProductionStage],
    tasks: Iterable[PrimaryEnumerationInput],
    *,
    variants: Mapping[str, Variant],
    n_workers: int = 1,
) -> list[PrimaryEnumerationResult]:
    results = _bounded_primary_map(
        stages,
        ((task, variants) for task in tasks),
        worker=_primary_enumeration_worker,
        n_workers=n_workers,
        sort_key=lambda item: (item.stage_index, item.group_index),
    )
    return results


def enumerate_primary_stages(
    stages: Sequence[ProductionStage],
    observed_input: PrimaryEvaluationInput,
    *,
    variants: Mapping[str, Variant],
    n_workers: int = 1,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Enumerate the registered exact groups for the three small stages."""

    expected = (
        ("Tintori 16", 16, 8),
        ("Cole-Yanai", 15, 16),
        ("Cole-Yanai", 28, 256),
    )
    actual = tuple((stage.dataset, stage.stage) for stage in stages[:3])
    if actual != tuple((dataset, stage) for dataset, stage, _size in expected):
        raise ValueError("primary exact stages are not Tintori 16, Cole-Yanai 15, 28")
    if len(stages) < 3:
        raise ValueError("primary exact enumeration requires three stages")

    enumeration_rng = np.random.default_rng(PRIMARY_SEEDS["enumeration_stability"])
    tasks: list[PrimaryEnumerationInput] = []
    observed_by_stage: dict[str, dict[str, int]] = {}
    trace: list[dict[str, object]] = []
    for stage_index, stage in enumerate(stages[:3]):
        group = enumerate_permutations(stage.labels, stage.nodes)
        expected_size = expected[stage_index][2]
        if len(group) != expected_size:
            raise ValueError(f"exact enumeration group size mismatch for {_stage_key(stage)}")
        identity = {label: label for label in stage.labels}
        if not group or group[0] != identity:
            raise ValueError("exact enumeration must begin with identity")
        stage_key = _stage_key(stage)
        observed_stage = _score_primary_stage_t2(
            stage,
            observed_input.stability_indices[stage_index],
            variants=variants,
            mapping=identity,
        )
        observed_by_stage[stage_key] = observed_stage
        for group_index, mapping in enumerate(group):
            mapped_profiles = _production_apply_mapping(stage.profiles, stage.labels, mapping)
            enum_indices = tuple(
                _draw_production_indices(mapped_profiles, enumeration_rng)
                for _ in range(B_S)
            )
            indices = (
                observed_input.stability_indices[stage_index]
                if group_index == 0
                else enum_indices
            )
            tasks.append(
                PrimaryEnumerationInput(stage_index, group_index, dict(mapping), indices)
            )
            if group_index < 2:
                trace.append(
                    {
                        "dataset": stage.dataset,
                        "stage": stage.stage,
                        "group_index": group_index,
                        "values": [int(value) for value in indices[0].values[:8]],
                    }
                )
    results = evaluate_primary_enumeration(
        stages,
        tasks,
        variants=variants,
        n_workers=n_workers,
    )
    result_by_key = {
        (result.stage_index, result.group_index): result for result in results
    }
    for stage_index, stage in enumerate(stages[:3]):
        identity_result = result_by_key[(stage_index, 0)]
        observed_stage = observed_by_stage[_stage_key(stage)]
        if (
            identity_result.t2_a != observed_stage["a"]
            or identity_result.t2_c != observed_stage["c"]
        ):
            raise ValueError(f"exact identity does not match observed T2 for {_stage_key(stage)}")
    rows: list[dict[str, object]] = []
    for stage_index, stage in enumerate(stages[:3]):
        group = enumerate_permutations(stage.labels, stage.nodes)
        for group_index, mapping in enumerate(group):
            result = result_by_key[(stage_index, group_index)]
            bits = mapping_to_bits(stage.labels, stage.nodes, mapping)
            rows.append(
                {
                    "dataset": stage.dataset,
                    "stage": stage.stage,
                    "group_index": group_index,
                    "bits": json.dumps(list(bits), separators=(",", ":")),
                    "T2_a": int(result.t2_a),
                    "T2_c": int(result.t2_c),
                }
            )
    frame = pd.DataFrame(rows)
    frame.attrs["enumeration_stability_trace"] = trace
    return frame, observed_by_stage


def _assert_primary_exact_identity_rows(
    enumeration: pd.DataFrame,
    observed: PrimaryEvaluationResult,
    stages: Sequence[ProductionStage],
) -> None:
    for stage in stages[:3]:
        row = enumeration.loc[
            (enumeration["dataset"] == stage.dataset)
            & (enumeration["stage"] == stage.stage)
            & (enumeration["group_index"] == 0)
        ]
        if len(row) != 1:
            raise ValueError(f"exact identity row is missing or duplicated for {_stage_key(stage)}")
        expected = observed.per_stage_t2[_stage_key(stage)]
        actual = row.iloc[0]
        if int(actual["T2_a"]) != int(expected["a"]) or int(actual["T2_c"]) != int(expected["c"]):
            raise ValueError(f"exact identity T2 does not match observed for {_stage_key(stage)}")


def _production_worker_initializer(
    stages: Sequence[ProductionStage], pid_path: str | None = None
) -> None:
    global _PRODUCTION_WORKER_STAGES
    _PRODUCTION_WORKER_STAGES = tuple(stages)
    if pid_path is not None:
        path = Path(pid_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n")


def _production_stages_for_world(
    world: ProductionWorldInput,
) -> tuple[ProductionStage, ...]:
    if not _PRODUCTION_WORKER_STAGES:
        raise RuntimeError("production worker initializer has not run")
    if len(_PRODUCTION_WORKER_STAGES) != len(world.world_mappings):
        raise ValueError("world mapping does not match production stages")
    return tuple(
        replace(
            stage,
            profiles=_production_apply_mapping(stage.profiles, stage.labels, mapping),
        )
        for stage, mapping in zip(_PRODUCTION_WORKER_STAGES, world.world_mappings)
    )


def _production_world_stream(
    stages: Sequence[ProductionStage],
    *,
    W: int,
    B_cal: int,
    B_s: int,
    seeds: Mapping[str, int],
    plant: bool,
    record_trace: bool,
    use_unflipped_quantile: bool = False,
    quantile_stages: Sequence[ProductionStage] | None = None,
    world_mappings: Sequence[Mapping[str, str]] | None = None,
):
    world_rng = np.random.default_rng(seeds["world"])
    plant_rng = np.random.default_rng(seeds["plant"]) if plant else None
    null_rng = np.random.default_rng(seeds["null"])
    stability_rng = np.random.default_rng(seeds["stability"])
    null_trace: list[dict[str, object]] = []
    stability_trace: list[dict[str, object]] = []
    if quantile_stages is not None and len(quantile_stages) != len(stages):
        raise ValueError("quantile_stages must match stages")
    if world_mappings is not None and len(world_mappings) != W:
        raise ValueError("world_mappings must contain one mapping per world")
    for world_index in range(W):
        world_mapping_tuple: list[dict[str, str]] = []
        events: list[Mapping[str, tuple[PlantEvent, ...]]] = []
        world_stage_profiles: list[Mapping[str, np.ndarray]] = []
        for stage_index, stage in enumerate(stages):
            world_mapping = (
                dict(world_mappings[world_index])
                if world_mappings is not None
                else draw_random_permutation(stage.labels, stage.nodes, world_rng)
            )
            world_mapping_tuple.append(world_mapping)
            world_profiles = _production_apply_mapping(stage.profiles, stage.labels, world_mapping)
            world_stage_profiles.append(world_profiles)
            world_stage = replace(stage, profiles=world_profiles)
            if plant:
                assert plant_rng is not None
                quantile_profiles = None
                if use_unflipped_quantile and quantile_stages is not None:
                    quantile_profiles = quantile_stages[stage_index].profiles
                events.append(
                    plant_production_events(
                        world_stage,
                        world_profiles,
                        plant_rng,
                        use_unflipped_quantile=use_unflipped_quantile,
                        quantile_profiles=quantile_profiles,
                    )
                )
            else:
                events.append({"a": (), "c": ()})

        mappings: list[tuple[dict[str, str], ...]] = [
            tuple({label: label for label in stage.labels} for stage in stages)
        ]
        for permutation in range(B_cal):
            mappings.append(
                tuple(
                    M7._random_permutation(
                        stage.labels,
                        stage.nodes,
                        null_rng,
                        dataset=stage.dataset,
                        stage=stage.stage,
                        permutation=world_index * B_cal + permutation,
                        trace=null_trace if record_trace else None,
                    )
                    for stage in stages
                )
            )

        stability_by_evaluation: list[tuple[ProductionStabilityIndices, ...]] = []
        for evaluation, mapping_tuple in enumerate(mappings):
            per_stage_indices: list[ProductionStabilityIndices] = []
            for stage_index, (stage, mapping, world_profiles) in enumerate(
                zip(stages, mapping_tuple, world_stage_profiles)
            ):
                evaluation_profiles = _production_apply_mapping(
                    world_profiles, stage.labels, mapping
                )
                resamples: list[ProductionStabilityIndices] = []
                for resample in range(B_s):
                    indices = _draw_production_indices(evaluation_profiles, stability_rng)
                    if record_trace:
                        for label, values in indices.as_mapping().items():
                            stability_trace.append(
                                {
                                    "world": world_index,
                                    "evaluation": evaluation,
                                    "stage_index": stage_index,
                                    "resample": resample,
                                    "label": label,
                                    "indices": tuple(int(value) for value in values),
                                }
                            )
                    resamples.append(indices)
                per_stage_indices.append(tuple(resamples))
            stability_by_evaluation.append(tuple(per_stage_indices))

        yield (
            ProductionWorldInput(
                world_index,
                tuple(world_mapping_tuple),
                tuple(events),
                tuple(mappings[1:]),
                tuple(stability_by_evaluation),
            ),
            null_trace,
            stability_trace,
        )


def _prepare_production_worlds(
    stages: Sequence[ProductionStage],
    *,
    W: int,
    B_cal: int,
    B_s: int,
    seeds: Mapping[str, int],
    use_unflipped_quantile: bool = False,
    quantile_stages: Sequence[ProductionStage] | None = None,
    world_mappings: Sequence[Mapping[str, str]] | None = None,
    plant: bool = True,
    record_trace: bool = False,
) -> tuple[ProductionWorldInput, ...]:
    """Prepare random inputs in the parent; payloads contain no expression arrays."""

    worlds: list[ProductionWorldInput] = []
    null_trace: tuple[dict[str, object], ...] = ()
    stability_trace: tuple[dict[str, object], ...] = ()
    for world, current_null_trace, current_stability_trace in _production_world_stream(
        stages,
        W=W,
        B_cal=B_cal,
        B_s=B_s,
        seeds=seeds,
        plant=plant,
        record_trace=record_trace,
        use_unflipped_quantile=use_unflipped_quantile,
        quantile_stages=quantile_stages,
        world_mappings=world_mappings,
    ):
        worlds.append(world)
        null_trace = tuple(current_null_trace)
        stability_trace = tuple(current_stability_trace)
    return tuple(worlds), null_trace, stability_trace


def _production_score_total(
    stages: Sequence[ProductionStage],
    profiles: Sequence[Mapping[str, np.ndarray]],
    events: Sequence[Sequence[PlantEvent]],
    stability_indices: Sequence[ProductionStabilityIndices | Mapping[str, Sequence[int]]],
    *,
    layer: str,
    delta: float,
    variants: Sequence[Variant],
) -> dict[str, float]:
    totals = {variant.name: 0.0 for variant in variants}
    for stage, stage_profiles, stage_events, indices in zip(
        stages, profiles, events, stability_indices
    ):
        result = score_production_stage(
            stage_profiles,
            gene_names=stage.gene_names,
            training=stage.training,
            candidates=stage.candidates,
            h_genes=stage.h_genes,
            contact_partners=stage.contact_partners,
            events=stage_events,
            delta=delta,
            layer=layer,
            stability_indices=tuple(_production_indices_mapping(index) for index in indices),
            variants=variants,
            sigma_x=stage.sigma_x,
        )
        for variant in variants:
            totals[variant.name] += result.variants[variant.name].T
    return totals


def _production_world_worker(
    payload: tuple[ProductionWorldInput, tuple[Variant, ...], tuple[float, ...]]
) -> tuple[int, Mapping[tuple[str, str, float], int]]:
    """Pure worker: it receives prepared arrays and returns detection indicators only."""

    world, variants, deltas = payload
    stages = _production_stages_for_world(world)
    counts: dict[tuple[str, str, float], int] = {}
    for delta in deltas:
        for layer in ("a", "c"):
            observed = _production_score_total(
                stages,
                tuple(stage.profiles for stage in stages),
                tuple(world.events[index][layer] for index in range(len(stages))),
                world.stability_indices[0],
                layer=layer,
                delta=delta,
                variants=variants,
            )
            exceedances = {variant.name: 0 for variant in variants}
            for mapping_index, mapping_tuple in enumerate(world.null_mappings, start=1):
                planted_profiles = tuple(
                    _production_apply_events(
                        stage.profiles,
                        stage.labels,
                        stage.gene_names,
                        stage.contact_partners,
                        world.events[stage_index][layer],
                        delta,
                        stage.sigma_x,
                    )
                    for stage_index, stage in enumerate(stages)
                )
                null_profiles = tuple(
                    _production_apply_mapping(stage_profiles, stage.labels, mapping)
                    for stage_profiles, stage, mapping in zip(
                        planted_profiles, stages, mapping_tuple
                    )
                )
                null = _production_score_total(
                    stages,
                    null_profiles,
                    tuple(() for _ in stages),
                    world.stability_indices[mapping_index],
                    layer=layer,
                    delta=0.0,
                    variants=variants,
                )
                for variant in variants:
                    if null[variant.name] >= observed[variant.name]:
                        exceedances[variant.name] += 1
            for variant in variants:
                counts[(layer, variant.name, float(delta))] = int(
                    exceedances[variant.name] <= DETECTION_COUNT_MAX
                )
    return world.world_index, counts


def _production_timing_world_worker(
    payload: tuple[ProductionWorldInput, tuple[Variant, ...]]
) -> tuple[int, float, float, int, int]:
    """Time production scoring only; all returned values are elapsed/count metadata."""

    world, variants = payload
    stages = _production_stages_for_world(world)

    def time_layer(layer: str) -> tuple[float, int]:
        started = time.perf_counter()
        completed = 0
        observed_profiles = tuple(stage.profiles for stage in stages)
        _production_score_total(
            stages,
            observed_profiles,
            tuple(world.events[index][layer] for index in range(len(stages))),
            world.stability_indices[0],
            layer=layer,
            delta=1.0,
            variants=variants,
        )
        completed += 1
        planted_profiles = tuple(
            _production_apply_events(
                stage.profiles,
                stage.labels,
                stage.gene_names,
                stage.contact_partners,
                world.events[index][layer],
                1.0,
                stage.sigma_x,
            )
            for index, stage in enumerate(stages)
        )
        for mapping_index, mapping_tuple in enumerate(world.null_mappings, start=1):
            null_profiles = tuple(
                _production_apply_mapping(stage_profiles, stage.labels, mapping)
                for stage_profiles, stage, mapping in zip(
                    planted_profiles, stages, mapping_tuple
                )
            )
            _production_score_total(
                stages,
                null_profiles,
                tuple(() for _ in stages),
                world.stability_indices[mapping_index],
                layer=layer,
                delta=0.0,
                variants=variants,
            )
            completed += 1
        return time.perf_counter() - started, completed

    elapsed_a, completed_a = time_layer("a")
    elapsed_c, completed_c = time_layer("c")
    return world.world_index, elapsed_a, elapsed_c, completed_a, completed_c


def default_process_count(W: int) -> int:
    available = os.cpu_count() or 1
    return max(1, min(int(W), available - 1))


def production_stages_from_survey(survey: Survey) -> tuple[ProductionStage, ...]:
    result: list[ProductionStage] = []
    for stage in survey.stages:
        first_label = stage.fine_labels[0]
        all_gene_names = tuple(
            str(gene) for gene in stage.identity_profiles[first_label][0].values.index
        )
        needed_genes = set(str(gene) for gene in stage.h_genes)
        for candidate in stage.ordered_candidates:
            needed_genes.update((str(candidate.ligand), str(candidate.receptor)))
        kept_positions = np.asarray(
            [index for index, gene in enumerate(all_gene_names) if gene in needed_genes],
            dtype=int,
        )
        gene_names = tuple(all_gene_names[index] for index in kept_positions)
        profiles = {
            str(label): np.vstack(
                [profile.values.to_numpy(dtype=float)[kept_positions] for profile in stage.identity_profiles[label]]
            )
            for label in stage.fine_labels
        }
        triples = tuple(
            ProductionTriple(
                str(row.reference),
                str(row.contact_identity),
                str(row.noncontact_identity),
            )
            for row in stage.sister_triples.itertuples(index=False)
        )
        cousin_triples = tuple(
            ProductionTriple(
                str(row.reference),
                str(row.contact_identity),
                str(row.noncontact_identity),
            )
            for row in stage.cousin_comparisons.itertuples(index=False)
        )
        result.append(
            make_production_stage(
                labels=stage.fine_labels,
                gene_names=gene_names,
                profiles=profiles,
                candidates=stage.ordered_candidates,
                h_genes=stage.h_genes,
                reference_identities=tuple(stage.sister_triples["reference"].astype(str).unique()),
                sigma_x={gene: _sigma_map(stage)[gene] for gene in gene_names},
                contacts=stage.contacts,
                triples=triples,
                nodes=stage.nodes,
                dataset=stage.dataset,
                stage=stage.stage,
                sister_high_confidence=tuple(
                    bool(value) for value in stage.sister_triples["high_confidence"]
                ),
                cousin_triples=cousin_triples,
            )
        )
    return tuple(result)


def precheck_extrapolation(
    *,
    t_a: float,
    t_c: float,
    t_P: float,
    t_prep: float,
    P: int,
    W: int = CALIBRATION_W,
    B_cal: int = B_CAL,
    delta_count: int = len(CALIBRATION_DELTAS),
) -> dict[str, float | str]:
    per_evaluation = (float(t_a) + float(t_c)) / 11.0
    main_seconds = per_evaluation * W * delta_count * (1 + B_cal)
    delta_zero_seconds = per_evaluation * W * (1 + B_cal)
    S = main_seconds + delta_zero_seconds
    E_P = (
        float(t_P) / 11.0 * math.ceil(W / P) * 1200
        + 2 * W * float(t_prep)
    )
    gate = decide_precheck_gate(S, E_P)
    return {
        "per_evaluation_seconds": per_evaluation,
        "main_seconds": main_seconds,
        "delta_zero_seconds": delta_zero_seconds,
        "S": S,
        "S_hours": S / 3600.0,
        "E_P": E_P,
        "E_P_hours": E_P / 3600.0,
        "gate": gate,
    }


def decide_precheck_gate(S: float, E_P: float) -> str:
    if float(S) <= PRECHECK_BUDGET_SECONDS:
        return "single"
    if float(E_P) <= PRECHECK_BUDGET_SECONDS:
        return "parallel"
    return "stop"


def calibrate_production(
    stages: Sequence[ProductionStage],
    *,
    W: int = CALIBRATION_W,
    B_cal: int = B_CAL,
    B_s: int = B_S,
    deltas: Sequence[float] = CALIBRATION_DELTAS,
    variants: Sequence[Variant] | None = None,
    n_workers: int | None = None,
    seeds: Mapping[str, int] = CALIBRATION_SEEDS,
    timing_only: bool = False,
    timing_worlds: int | None = None,
    prepared_worlds: Sequence[ProductionWorldInput] | None = None,
    use_unflipped_quantile: bool = False,
    quantile_stages: Sequence[ProductionStage] | None = None,
    plant: bool = True,
    record_trace: bool = False,
    initializer_pid_path: Path | None = None,
) -> ProductionCalibrationResult | ProductionTiming:
    """Production calibration entry; no world statistic leaves this function."""

    selected_variants = tuple(all_variants() if variants is None else variants)
    processes = default_process_count(W) if n_workers is None else max(1, min(int(n_workers), int(W)))
    _production_worker_initializer(stages)
    null_trace: tuple[dict[str, object], ...] = ()
    stability_trace: tuple[dict[str, object], ...] = ()
    if prepared_worlds is not None:
        worlds = tuple(prepared_worlds)
    elif timing_only:
        prepared = tuple(
            world
            for world, _null, _stability in _production_world_stream(
                stages,
                W=min(int(timing_worlds or W), int(W)),
                B_cal=B_cal,
                B_s=B_s,
                seeds=seeds,
                plant=plant,
                record_trace=record_trace,
                use_unflipped_quantile=use_unflipped_quantile,
                quantile_stages=quantile_stages,
            )
        )
        worlds = prepared
    else:
        worlds = ()
    delta_values = tuple(float(delta) for delta in deltas)
    if timing_only:
        timing_payloads = tuple(
            (world, selected_variants)
            for world in worlds[: min(int(timing_worlds or W), len(worlds))]
        )
        timing_started = time.perf_counter()
        if processes == 1:
            timing_results = [_production_timing_world_worker(payload) for payload in timing_payloads]
        else:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=processes,
                mp_context=context,
                initializer=_production_worker_initializer,
                initargs=(tuple(stages), str(initializer_pid_path) if initializer_pid_path else None),
            ) as executor:
                futures = [executor.submit(_production_timing_world_worker, payload) for payload in timing_payloads]
                timing_results = [future.result() for future in futures]
        ordered_timing = sorted(timing_results, key=lambda item: item[0])
        return ProductionTiming(
            sum(item[1] for item in ordered_timing),
            sum(item[2] for item in ordered_timing),
            sum(item[3] for item in ordered_timing),
            sum(item[4] for item in ordered_timing),
            time.perf_counter() - timing_started,
        )
    if prepared_worlds is not None:
        world_iter = ((world, (), ()) for world in worlds)
    else:
        world_iter = _production_world_stream(
            stages,
            W=W,
            B_cal=B_cal,
            B_s=B_s,
            seeds=seeds,
            plant=plant,
            record_trace=record_trace,
            use_unflipped_quantile=use_unflipped_quantile,
            quantile_stages=quantile_stages,
        )
    if processes == 1:
        results = []
        trace_null: list[dict[str, object]] = []
        trace_stability: list[dict[str, object]] = []
        for world, current_null, current_stability in world_iter:
            results.append(
                _production_world_worker((world, selected_variants, delta_values))
            )
            if record_trace:
                trace_null = list(current_null)
                trace_stability = list(current_stability)
        null_trace = tuple(trace_null)
        stability_trace = tuple(trace_stability)
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=processes,
            mp_context=context,
            initializer=_production_worker_initializer,
            initargs=(tuple(stages), str(initializer_pid_path) if initializer_pid_path else None),
        ) as executor:
            pending = set()
            results = []
            trace_null: list[dict[str, object]] = []
            trace_stability: list[dict[str, object]] = []
            world_iterator = iter(world_iter)
            while True:
                if len(pending) >= processes:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    results.extend(future.result() for future in done)
                try:
                    world, current_null, current_stability = next(world_iterator)
                except StopIteration:
                    break
                pending.add(
                    executor.submit(
                        _production_world_worker,
                        (world, selected_variants, delta_values),
                    )
                )
                if record_trace:
                    trace_null = list(current_null)
                    trace_stability = list(current_stability)
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                results.extend(future.result() for future in done)
            null_trace = tuple(trace_null)
            stability_trace = tuple(trace_stability)
    ordered_counts = tuple(counts for _world, counts in sorted(results, key=lambda item: item[0]))
    rows = []
    for layer in ("a", "c"):
        for variant in selected_variants:
            for delta in delta_values:
                key = (layer, variant.name, delta)
                k = int(sum(counts[key] for counts in ordered_counts))
                rows.append(
                    {
                        "tier": layer,
                        "variant": variant.name,
                        "delta": delta,
                        "k": k,
                        "trials": int(W),
                        "detection_rate": k / int(W),
                    }
                )
    detections = pd.DataFrame(rows)
    return ProductionCalibrationResult(
        ordered_counts,
        detections,
        null_trace,
        stability_trace,
    )


def _calibration_stage_specs(stages: Sequence[StageSurvey]) -> list[tuple[str, int, tuple[str, ...]]]:
    return [(stage.dataset, stage.stage, stage.fine_labels) for stage in stages]


def _stream_traces(
    stages: Sequence[StageSurvey],
) -> dict[str, object]:
    specs = _calibration_stage_specs(stages)
    traces: dict[str, object] = {}
    for name in ("world", "null", "check_world", "check_null"):
        traces[name] = M7.sample_permutation_trace(
            specs, B=2, seed=CALIBRATION_SEEDS[name]
        )[:16]
    for name in ("plant",):
        rng = np.random.default_rng(CALIBRATION_SEEDS[name])
        traces[name] = [int(value) for value in rng.integers(0, 2**32, size=8)]
    stability_rng = np.random.default_rng(CALIBRATION_SEEDS["stability"])
    first_stage = stages[0]
    traces["stability"] = [
        {
            label: [
                int(value)
                for value in stability_rng.integers(
                    0, len(first_stage.identity_profiles[label]), size=len(first_stage.identity_profiles[label])
                )
            ]
            for label in sorted(first_stage.identity_profiles)
        }
        for _ in range(2)
    ]
    check_stability_rng = np.random.default_rng(CALIBRATION_SEEDS["check_stability"])
    traces["check_stability"] = [
        {
            label: [
                int(value)
                for value in check_stability_rng.integers(
                    0, len(first_stage.identity_profiles[label]), size=len(first_stage.identity_profiles[label])
                )
            ]
            for label in sorted(first_stage.identity_profiles)
        }
        for _ in range(2)
    ]
    return traces


def run_precheck(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    assert_specification_extract(repo_root)
    commit = _git_value(repo_root, "rev-parse", "HEAD")
    dirty = bool(_git_value(repo_root, "status", "--porcelain"))
    survey = collect_survey(repo_root)
    assert_expected_survey(survey)
    output_dir = repo_root / "runs/reference_probe/calibration"
    output_dir.mkdir(parents=True, exist_ok=True)
    precheck_path = output_dir / "precheck.json"
    started_at = time.time()
    record: dict[str, object] = {
        "status": "running",
        "started_at_epoch_seconds": started_at,
        "specification_extract_sha256": SPECIFICATION_EXTRACT_SHA256,
        "commit": commit,
        "dirty": dirty,
        "limit_seconds": PRECHECK_BUDGET_SECONDS,
        "precheck_gate_revision": PRECHECK_GATE_REVISION,
        "parameters": {
            "worlds": CALIBRATION_W,
            "timing_null_permutations": 10,
            "stability_resamples": B_S,
            "variants": [variant.name for variant in all_variants()],
        },
    }
    precheck_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        production_stages = production_stages_from_survey(survey)
        single_worlds, _, _ = _prepare_production_worlds(
            production_stages,
            W=1,
            B_cal=10,
            B_s=B_S,
            seeds={key: CALIBRATION_SEEDS[key] for key in ("world", "plant", "null", "stability")},
            record_trace=False,
        )
        single = calibrate_production(
            production_stages,
            W=1,
            B_cal=10,
            B_s=B_S,
            deltas=(1.0,),
            n_workers=1,
            timing_only=True,
            timing_worlds=1,
            prepared_worlds=single_worlds,
        )
        assert isinstance(single, ProductionTiming)
        single_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        processes = default_process_count(CALIBRATION_W)
        parallel_worlds, _, _ = _prepare_production_worlds(
            production_stages,
            W=min(processes, CALIBRATION_W),
            B_cal=10,
            B_s=B_S,
            seeds={key: CALIBRATION_SEEDS[key] for key in ("world", "plant", "null", "stability")},
            record_trace=False,
        )
        child_peak_before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        parallel = calibrate_production(
            production_stages,
            W=min(processes, CALIBRATION_W),
            B_cal=10,
            B_s=B_S,
            deltas=(1.0,),
            n_workers=processes,
            timing_only=True,
            timing_worlds=min(processes, CALIBRATION_W),
            prepared_worlds=parallel_worlds,
        )
        assert isinstance(parallel, ProductionTiming)
        parallel_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        child_peak_after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        prep_started = time.perf_counter()
        _prepare_production_worlds(
            production_stages,
            W=1,
            B_cal=B_CAL,
            B_s=B_S,
            seeds={key: CALIBRATION_SEEDS[key] for key in ("world", "plant", "null", "stability")},
            record_trace=False,
        )
        t_prep = time.perf_counter() - prep_started
        parallel_peak = max(
            parallel_peak,
            int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        )
        formula = precheck_extrapolation(
            t_a=single.elapsed_a,
            t_c=single.elapsed_c,
            t_P=parallel.wall_seconds,
            t_prep=t_prep,
            P=processes,
        )
        record.update(
            {
                "status": "completed",
                "P": processes,
                "gate": formula["gate"],
                "completed": {"a": single.completed_a, "c": single.completed_c},
                "completed_parallel": {
                    "a": parallel.completed_a,
                    "c": parallel.completed_c,
                },
                "elapsed_seconds": {
                    "t_a": single.elapsed_a,
                    "t_c": single.elapsed_c,
                    "t_P": parallel.wall_seconds,
                    "t_prep": t_prep,
                },
                "elapsed_is_lower_bound": False,
                "interruption_type": "normal completion",
                "extrapolation": {
                    "formula": {
                        "main": "(t_a + t_c) / 11 * W * 5 * (1 + B_cal)",
                        "delta_zero": "(t_a + t_c) / 11 * W * (1 + B_cal)",
                        "S": "main + delta_zero",
                        "E_P": "t_P / 11 * ceil(W / P) * 1200 + 2 * W * t_prep",
                    },
                    "per_evaluation_seconds": formula["per_evaluation_seconds"],
                    "main_seconds": formula["main_seconds"],
                    "delta_zero_seconds": formula["delta_zero_seconds"],
                    "S": formula["S"],
                    "S_hours": formula["S_hours"],
                    "limit_seconds": PRECHECK_BUDGET_SECONDS,
                    "gate": formula["gate"],
                },
                "parallel": {
                    "P": processes,
                    "t_P_seconds": parallel.wall_seconds,
                    "E_P_seconds": formula["E_P"],
                    "E_P_hours": formula["E_P_hours"],
                },
                "peak_memory": {
                    "single_process_precheck_ru_maxrss": single_peak,
                    "parallel_precheck_parent_ru_maxrss": parallel_peak,
                    "parallel_precheck_children_ru_maxrss": max(
                        int(child_peak_before), int(child_peak_after)
                    ),
                    "unit": "bytes on macOS",
                },
            }
        )
        return record
    except KeyboardInterrupt:
        record.update(
            {
                "status": "interrupted",
                "completed": record.get("completed", {"a": 0, "c": 0}),
                "elapsed_is_lower_bound": True,
                "interruption_type": "KeyboardInterrupt",
            }
        )
        raise
    except BaseException as exc:
        record.update(
            {
                "status": "interrupted",
                "completed": record.get("completed", {"a": 0, "c": 0}),
                "elapsed_is_lower_bound": True,
                "interruption_type": type(exc).__name__,
            }
        )
        raise
    finally:
        record["finished_at_epoch_seconds"] = time.time()
        precheck_path.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval using finite integer-parameter beta CDFs."""

    def beta_cdf(probability: float, a: int, b: int) -> float:
        total = 0.0
        total_trials = a + b - 1
        for successes in range(a, total_trials + 1):
            total += (
                math.comb(total_trials, successes)
                * probability**successes
                * (1.0 - probability) ** (total_trials - successes)
            )
        return total

    def quantile(a: int, b: int, target: float) -> float:
        low, high = 0.0, 1.0
        for _ in range(100):
            middle = (low + high) / 2.0
            if beta_cdf(middle, a, b) < target:
                low = middle
            else:
                high = middle
        return (low + high) / 2.0

    if k == 0:
        lower = 0.0
    else:
        lower = quantile(k, n - k + 1, alpha / 2.0)
    if k == n:
        upper = 1.0
    else:
        upper = quantile(k + 1, n - k, 1.0 - alpha / 2.0)
    return lower, upper


def primary_precheck_extrapolation(
    *,
    t_single: float,
    t_P: float,
    t_draw: float,
    P: int,
    B: int = PRIMARY_B,
) -> dict[str, float | str]:
    """Compute the registered primary-run precheck extrapolation in seconds."""

    total_evaluations = int(B) + 1 + 280
    S2 = float(t_single) / 10.0 * total_evaluations
    E_P2 = (
        float(t_P) / 10.0 * math.ceil(total_evaluations / int(P))
        + total_evaluations * float(t_draw)
    )
    if S2 <= PRIMARY_BUDGET_SECONDS:
        gate = "single"
    elif PRIMARY_PARALLEL_ENABLED and E_P2 <= PRIMARY_BUDGET_SECONDS:
        gate = "parallel"
    else:
        gate = "stop"
    return {
        "S2_seconds": S2,
        "E_P2_seconds": E_P2,
        "S2_hours": S2 / 3600.0,
        "E_P2_hours": E_P2 / 3600.0,
        "gate": gate,
    }


def _selected_output(
    detections: pd.DataFrame,
    selected: Mapping[str, str],
    selection_steps: Mapping[str, str],
) -> pd.DataFrame:
    rows = []
    for tier in ("a", "c"):
        name = selected[tier]
        frame = detections.loc[
            (detections["tier"] == tier) & (detections["variant"] == name)
        ]
        qualifying = frame.loc[frame["k"] >= MIN_DETECTION_COUNT, "delta"]
        rows.append(
            {
                "tier": tier,
                "variant": name,
                "selection_score_mean_k": float(
                    frame.loc[frame["delta"].isin([0.5, 1.0]), "k"].mean()
                ),
                "selection_tie_break_step": selection_steps[tier],
                "minimum_detectable_delta": (
                    float(qualifying.min())
                    if not qualifying.empty
                    else "delta = 2 still below 16/20"
                ),
            }
        )
    return pd.DataFrame(rows)


def _stop_rule_frame(
    delta_zero: pd.DataFrame,
    detections: pd.DataFrame,
    selected: Mapping[str, str],
) -> pd.DataFrame:
    delta_two = {
        tier: int(
            detections.loc[
                (detections["tier"] == tier)
                & (detections["variant"] == selected[tier])
                & (detections["delta"] == 2.0),
                "k",
            ].iloc[0]
        )
        for tier in ("a", "c")
    }
    zero_counts = {
        str(row.tier): int(row.k) for row in delta_zero.itertuples(index=False)
    }
    zero_triggered = delta_zero_stop_triggered(zero_counts)
    weak_triggered = delta_two_power_stop_triggered(delta_two)
    overall_triggered = stop_rules_triggered(zero_counts, delta_two)
    return pd.DataFrame(
        [
            {
                "rule": "delta_zero_check",
                "triggered": zero_triggered,
                "detail": f"selected k >= {DELTA_ZERO_STOP_COUNT}: {zero_triggered}",
            },
            {
                "rule": "delta_two_power",
                "triggered": weak_triggered,
                "detail": f"selected k at delta=2: {delta_two}",
            },
            {
                "rule": "overall_stop",
                "triggered": overall_triggered,
                "detail": "stop if either registered rule triggers",
            },
        ]
    )


def build_calibration_manifest(
    repo_root: Path,
    survey: Survey,
    *,
    elapsed_seconds: float,
    precheck: Mapping[str, object],
) -> dict[str, object]:
    return {
        "commit": _git_value(repo_root, "rev-parse", "HEAD"),
        "dirty": bool(_git_value(repo_root, "status", "--porcelain")),
        "specification_extract_path": str(SPECIFICATION_PATH),
        "specification_extract_sha256": _sha256(repo_root / SPECIFICATION_PATH),
        "precheck_gate_revision": PRECHECK_GATE_REVISION,
        "input_sha256": {
            str(path.relative_to(repo_root)): _sha256(path) for path in _input_paths(repo_root)
        },
        "seeds": CALIBRATION_SEEDS,
        "W": CALIBRATION_W,
        "B_cal": B_CAL,
        "B_s": B_S,
        "deltas": CALIBRATION_DELTAS,
        "stream_traces": _stream_traces(survey.stages),
        "precheck": dict(precheck),
        "elapsed_seconds": elapsed_seconds,
    }


def formal_calibration_gate(
    repo_root: Path = REPO_ROOT,
) -> tuple[str, int, dict[str, object]]:
    """Validate the recorded precheck before any formal-world preparation."""

    assert_specification_extract(repo_root)
    precheck_path = repo_root / "runs/reference_probe/calibration/precheck.json"
    try:
        record = json.loads(precheck_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"missing precheck.json: {precheck_path}") from exc
    if not isinstance(record, dict):
        raise ValueError("precheck.json must contain an object")
    if record.get("status") != "completed":
        raise ValueError("precheck status is not completed")
    if record.get("specification_extract_sha256") != SPECIFICATION_EXTRACT_SHA256:
        raise ValueError("precheck specification extract SHA-256 mismatch")
    gate = record.get("gate")
    if gate not in {"single", "parallel"}:
        raise ValueError("precheck gate must be single or parallel")
    process_count = record.get("P")
    if isinstance(process_count, bool) or not isinstance(process_count, int) or process_count <= 0:
        raise ValueError("precheck P must be a positive integer")
    if process_count > CALIBRATION_W:
        raise ValueError("precheck P must not exceed calibration W")
    extrapolation = record.get("extrapolation")
    parallel = record.get("parallel")
    if not isinstance(extrapolation, dict) or not isinstance(parallel, dict):
        raise ValueError("precheck extrapolation and parallel records are required")
    parallel_process_count = parallel.get("P")
    if (
        isinstance(parallel_process_count, bool)
        or not isinstance(parallel_process_count, int)
        or parallel_process_count != process_count
    ):
        raise ValueError("parallel P does not match precheck P")

    S = extrapolation.get("S")
    E_P = parallel.get("E_P_seconds")
    finite_real = lambda value: (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )
    if not finite_real(S) or not finite_real(E_P):
        raise ValueError("precheck S and E_P_seconds must be finite real numbers")
    recalculated_gate = decide_precheck_gate(float(S), float(E_P))
    if gate != recalculated_gate or extrapolation.get("gate") != recalculated_gate:
        raise ValueError("precheck gate does not match recorded S and E_P_seconds")
    if record.get("limit_seconds") != PRECHECK_BUDGET_SECONDS:
        raise ValueError("precheck limit_seconds does not match the registered budget")
    if extrapolation.get("limit_seconds") != PRECHECK_BUDGET_SECONDS:
        raise ValueError("extrapolation limit_seconds does not match the registered budget")
    if record.get("commit") != _git_value(repo_root, "rev-parse", "HEAD"):
        raise ValueError("precheck commit does not match current HEAD")
    if record.get("dirty") is not False:
        raise ValueError("precheck record is dirty")
    if _git_value(repo_root, "status", "--porcelain"):
        raise ValueError("current worktree is dirty")
    return str(gate), int(process_count), record


def _primary_anchor_paths(repo_root: Path) -> dict[str, Path]:
    survey_dir = repo_root / "runs/reference_probe/survey"
    calibration_dir = repo_root / "runs/reference_probe/calibration"
    return {
        "selected_variants": calibration_dir / "selected_variants.csv",
        "calibration_manifest": calibration_dir / "run_manifest.json",
        "survey_manifest": survey_dir / "run_manifest.json",
        "survey_sister": survey_dir / "02_sister_triples.csv",
        "survey_cousin": survey_dir / "03_cousin_records.csv",
    }


def _assert_primary_survey_anchors(repo_root: Path) -> None:
    paths = _primary_anchor_paths(repo_root)
    expected_hashes = {
        "selected_variants": SELECTED_VARIANTS_SHA256,
        "survey_sister": SURVEY_SISTER_TRIPLES_SHA256,
        "survey_cousin": SURVEY_COUSIN_RECORDS_SHA256,
    }
    for name, expected in expected_hashes.items():
        path = paths[name]
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"primary anchor hash mismatch: {path}")
    selected = pd.read_csv(paths["selected_variants"])
    if set(selected.columns) < {"tier", "variant"}:
        raise ValueError("selected_variants.csv lacks tier and variant columns")
    actual = {
        str(row.tier): str(row.variant)
        for row in selected.loc[:, ["tier", "variant"]].itertuples(index=False)
    }
    if actual != SELECTED_VARIANTS:
        raise ValueError("selected variants do not match the registered selection")

    manifest = json.loads(paths["survey_manifest"].read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("survey run manifest must contain an object")
    registered_inputs = manifest.get("input_sha256")
    if not isinstance(registered_inputs, dict):
        raise ValueError("survey manifest lacks input_sha256")
    current_inputs = {
        str(path.relative_to(repo_root)): _sha256(path)
        for path in _input_paths(repo_root)
    }
    if current_inputs != registered_inputs:
        raise ValueError("current input hashes differ from the survey manifest")


def primary_gate(repo_root: Path = REPO_ROOT) -> tuple[str, int, dict[str, object]]:
    """Validate the confirmed primary precheck before reading expression data.

    After reading precheck.json, the person running the analysis confirms it with
    ``shasum -a 256 precheck.json > precheck.confirmed.sha256`` in the same directory.
    """

    assert_specification_extract(repo_root)
    primary_dir = repo_root / "runs/reference_probe/primary"
    results = primary_dir / "results"
    incomplete = primary_dir / ".results-incomplete"
    confirmation = primary_dir / "precheck.confirmed.sha256"
    precheck_path = primary_dir / "precheck.json"
    if results.exists() or incomplete.exists():
        raise ValueError("primary results already exist; refusing to rerun")
    if not precheck_path.is_file() or not confirmation.is_file():
        raise ValueError("primary precheck.json and confirmation file are required")
    confirmation_text = confirmation.read_text(encoding="utf-8")
    if re.fullmatch(r"[0-9a-f]{64}  precheck\.json\n", confirmation_text) is None:
        raise ValueError("primary confirmation file has invalid shasum format")
    confirmed_hash = confirmation_text.split("  ", 1)[0]
    if confirmed_hash != _sha256(precheck_path):
        raise ValueError("primary confirmation hash does not match precheck.json")
    record = json.loads(precheck_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("status") != "completed":
        raise ValueError("primary precheck status is not completed")
    if record.get("specification_extract_sha256") != SPECIFICATION_EXTRACT_SHA256:
        raise ValueError("primary precheck specification extract SHA-256 mismatch")
    process_count = record.get("P")
    if (
        isinstance(process_count, bool)
        or not isinstance(process_count, int)
        or process_count < 1
    ):
        raise ValueError("primary precheck P is invalid")
    available = os.cpu_count() or 1
    if process_count > available:
        raise ValueError("primary precheck P exceeds available CPUs")
    parallel_rule = record.get("parallel_rule")
    if parallel_rule is not PRIMARY_PARALLEL_ENABLED:
        raise ValueError("primary parallel_rule does not match the registered rule")
    required = ("t_single", "t_P", "t_draw")
    if any(name not in record for name in required):
        raise ValueError("primary precheck timing fields are incomplete")
    formula = primary_precheck_extrapolation(
        t_single=record["t_single"],
        t_P=record["t_P"],
        t_draw=record["t_draw"],
        P=process_count,
    )
    S2 = record.get("S2_seconds")
    E_P2 = record.get("E_P2_seconds")
    if not (
        isinstance(S2, (int, float))
        and not isinstance(S2, bool)
        and math.isfinite(float(S2))
        and isinstance(E_P2, (int, float))
        and not isinstance(E_P2, bool)
        and math.isfinite(float(E_P2))
    ):
        raise ValueError("primary precheck extrapolations must be finite real numbers")
    if float(S2) != float(formula["S2_seconds"]) or float(E_P2) != float(formula["E_P2_seconds"]):
        raise ValueError("primary precheck extrapolations do not match recorded timings")
    root_gate = record.get("gate")
    extrapolation = record.get("extrapolation")
    if not isinstance(extrapolation, dict):
        raise ValueError("primary extrapolation record is required")
    if (
        extrapolation.get("S2_seconds") != formula["S2_seconds"]
        or extrapolation.get("E_P2_seconds") != formula["E_P2_seconds"]
    ):
        raise ValueError("primary extrapolation values do not match recorded timings")
    if root_gate != formula["gate"] or extrapolation.get("gate") != formula["gate"]:
        raise ValueError("primary precheck gate does not match recorded timings")
    if root_gate not in {"single", "parallel"}:
        raise ValueError("primary precheck did not pass the registered gate")
    if record.get("limit_seconds") != PRIMARY_BUDGET_SECONDS:
        raise ValueError("primary precheck limit_seconds is invalid")
    if extrapolation.get("limit_seconds") != PRIMARY_BUDGET_SECONDS:
        raise ValueError("primary extrapolation limit_seconds is invalid")
    if record.get("commit") != _git_value(repo_root, "rev-parse", "HEAD"):
        raise ValueError("primary precheck commit does not match current HEAD")
    if record.get("dirty") is not False or _git_value(repo_root, "status", "--porcelain"):
        raise ValueError("primary precheck or current worktree is dirty")
    _assert_primary_survey_anchors(repo_root)
    return str(root_gate), int(process_count), record


def _primary_precheck_start(repo_root: Path) -> Path:
    assert_specification_extract(repo_root)
    primary_dir = repo_root / "runs/reference_probe/primary"
    if (primary_dir / "results").exists() or (primary_dir / ".results-incomplete").exists():
        raise ValueError("primary results already exist; refusing to run precheck")
    if (primary_dir / "precheck.confirmed.sha256").exists():
        raise ValueError("primary precheck is already confirmed; remove the confirmation before retiming")
    _assert_primary_survey_anchors(repo_root)
    return primary_dir


def _draw_primary_batch(
    stages: Sequence[ProductionStage], count: int
) -> tuple[tuple[PrimaryEvaluationInput, ...], float]:
    started = time.perf_counter()
    stream = primary_evaluation_stream(stages, B=count, seeds=PRIMARY_SEEDS)
    next(stream)  # Evaluation 0 is consumed but deliberately never scored by the precheck.
    values = tuple(next(stream) for _ in range(count))
    elapsed = time.perf_counter() - started
    return values, elapsed / count


def run_primary_precheck(repo_root: Path = REPO_ROOT) -> Path:
    """Time the registered primary production path and write only precheck.json."""

    primary_dir = _primary_precheck_start(repo_root)
    survey = collect_survey(repo_root)
    assert_expected_survey(survey)
    stages = production_stages_from_survey(survey)
    primary_dir.mkdir(parents=True, exist_ok=True)
    precheck_path = primary_dir / "precheck.json"
    started_epoch = time.time()
    record: dict[str, object] = {
        "status": "running",
        "interruption_type": "running",
        "started_at_epoch_seconds": started_epoch,
        "specification_extract_sha256": SPECIFICATION_EXTRACT_SHA256,
        "commit": _git_value(repo_root, "rev-parse", "HEAD"),
        "dirty": bool(_git_value(repo_root, "status", "--porcelain")),
        "P": default_process_count(7),
        "parallel_rule": PRIMARY_PARALLEL_ENABLED,
        "B": PRIMARY_B,
        "B_s": B_S,
        "limit_seconds": PRIMARY_BUDGET_SECONDS,
    }
    precheck_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    variants = _selected_primary_variant_objects()
    try:
        single_inputs, _draw_single = _draw_primary_batch(stages, 10)
        single = evaluate_primary(
            stages,
            single_inputs,
            variants=variants,
            n_workers=1,
            timing_only=True,
        )
        assert isinstance(single, ProductionTiming)
        P = int(record["P"])
        parallel_inputs, t_draw = _draw_primary_batch(stages, 10 * P)
        parallel = evaluate_primary(
            stages,
            parallel_inputs,
            variants=variants,
            n_workers=P,
            timing_only=True,
        )
        assert isinstance(parallel, ProductionTiming)
        formula = primary_precheck_extrapolation(
            t_single=single.wall_seconds,
            t_P=parallel.wall_seconds,
            t_draw=t_draw,
            P=P,
        )
        single_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        child_peak = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        record.update(
            {
                "status": "completed",
                "interruption_type": "normal completion",
                "finished_at_epoch_seconds": time.time(),
                "t_single": single.wall_seconds,
                "t_P": parallel.wall_seconds,
                "t_draw": t_draw,
                "S2_seconds": formula["S2_seconds"],
                "E_P2_seconds": formula["E_P2_seconds"],
                "S2_hours": formula["S2_hours"],
                "E_P2_hours": formula["E_P2_hours"],
                "gate": formula["gate"],
                "extrapolation": {
                    "S2_seconds": formula["S2_seconds"],
                    "E_P2_seconds": formula["E_P2_seconds"],
                    "S2_hours": formula["S2_hours"],
                    "E_P2_hours": formula["E_P2_hours"],
                    "gate": formula["gate"],
                    "limit_seconds": PRIMARY_BUDGET_SECONDS,
                },
                "formula": {
                    "S2": "t_single / 10 * (1000 + 280)",
                    "E_P2": "t_P / 10 * ceil(1280 / P) + 1280 * t_draw",
                    "assumption_enumeration": "enumeration elements cost one complete four-stage evaluation each",
                    "assumption_draw": "parent random-input drawing is serial and does not overlap scoring",
                },
                "completed_evaluations": {
                    "single": len(single_inputs),
                    "parallel": len(parallel_inputs),
                },
                "peak_memory": {
                    "single_process_parent_ru_maxrss": single_peak,
                    "parallel_parent_ru_maxrss": single_peak,
                    "parallel_children_ru_maxrss": child_peak,
                    "unit": "bytes on macOS",
                },
            }
        )
        return precheck_path
    except KeyboardInterrupt:
        record.update(
            {
                "status": "interrupted",
                "interruption_type": "KeyboardInterrupt",
                "finished_at_epoch_seconds": time.time(),
            }
        )
        raise
    except BaseException as exc:
        record.update(
            {
                "status": "interrupted",
                "interruption_type": type(exc).__name__,
                "finished_at_epoch_seconds": time.time(),
            }
        )
        raise
    finally:
        precheck_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _assert_primary_survey_units(repo_root: Path, survey: Survey) -> None:
    sister_csv = pd.read_csv(repo_root / "runs/reference_probe/survey/02_sister_triples.csv")
    cousin_csv = pd.read_csv(repo_root / "runs/reference_probe/survey/03_cousin_records.csv")
    sister_rows = set()
    cousin_rows = set()
    for stage in survey.stages:
        for row in stage.sister_triples.itertuples(index=False):
            sister_rows.add(
                (
                    stage.dataset,
                    int(stage.stage),
                    str(row.reference),
                    str(row.contact_identity),
                    str(row.noncontact_identity),
                    bool(row.high_confidence),
                )
            )
        for row in stage.cousin_comparisons.itertuples(index=False):
            cousin_rows.add(
                (
                    stage.dataset,
                    int(stage.stage),
                    str(row.reference),
                    str(row.contact_identity),
                    str(row.noncontact_identity),
                )
            )
    sister_csv_rows = {
        (
            str(row.dataset),
            int(row.stage),
            str(row.reference),
            str(row.contact_identity),
            str(row.noncontact_identity),
            bool(row.high_confidence),
        )
        for row in sister_csv.itertuples(index=False)
    }
    cousin_csv_rows = {
        (
            str(row.dataset),
            int(row.stage),
            str(row.reference),
            str(row.contact_identity),
            str(row.noncontact_identity),
        )
        for row in cousin_csv.loc[cousin_csv["record_type"].eq("cousin_comparison")].itertuples(index=False)
    }
    if sister_rows != sister_csv_rows:
        raise ValueError("in-memory sister units differ from the survey CSV")
    if cousin_rows != cousin_csv_rows:
        raise ValueError("in-memory cousin units differ from the survey CSV")


def _selected_primary_variant_objects() -> dict[str, Variant]:
    variants = {variant.name: variant for variant in all_variants()}
    return {tier: variants[name] for tier, name in SELECTED_VARIANTS.items()}


def _primary_stage_label(stage_key: str) -> str:
    return stage_key.replace(" ", "_")


def _primary_null_frame(results: Sequence[PrimaryEvaluationResult]) -> pd.DataFrame:
    rows = []
    for result in sorted(results, key=lambda item: item.evaluation_index):
        row: dict[str, object] = {"evaluation": int(result.evaluation_index)}
        for tier in ("a", "c"):
            row[f"T2_{tier}"] = int(result.primary_t2[tier])
        for stage_key, values in result.per_stage_t2.items():
            label = _primary_stage_label(stage_key)
            for tier in ("a", "c"):
                row[f"T2_{tier}_{label}"] = int(values[tier])
        for (statistic, tier), value in sorted(result.secondary.items()):
            prefix = "repro" if statistic == "reproducibility" else f"T2_{statistic}"
            row[f"{prefix}_{tier}"] = int(value)
        rows.append(row)
    return pd.DataFrame(rows)


def primary_output_frames(
    survey: Survey,
    stages: Sequence[ProductionStage],
    results: Sequence[PrimaryEvaluationResult],
    enumeration: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    ordered_results = tuple(sorted(results, key=lambda item: item.evaluation_index))
    observed = next(result for result in ordered_results if result.evaluation_index == 0)
    null = [result for result in ordered_results if result.evaluation_index != 0]
    p_rows = []
    p_values = []
    for tier in ("a", "c"):
        observed_value = int(observed.primary_t2[tier])
        count = primary_count_ge([int(result.primary_t2[tier]) for result in null], observed_value)
        p_value = primary_mc_p(count, len(null))
        p_rows.append(
            {
                "tier": tier,
                "variant": SELECTED_VARIANTS[tier],
                "T2_obs": observed_value,
                "n_units": 69,
                "count_ge": count,
                "n_permutations": len(null),
                "p": p_value,
            }
        )
        p_values.append(p_value)
    adjusted = holm_adjust_primary(p_values)
    for row, adjusted_value in zip(p_rows, adjusted):
        row["holm_p"] = adjusted_value
        row["passed"] = bool(adjusted_value <= HOLM_ALPHA)
    primary_frame = pd.DataFrame(p_rows)

    per_stage_rows = []
    for stage in stages:
        stage_key = _stage_key(stage)
        exact = stage.stage in (16, 15, 28)
        for tier in ("a", "c"):
            observed_value = int(observed.per_stage_t2[stage_key][tier])
            if exact:
                values = enumeration.loc[
                    (enumeration["dataset"] == stage.dataset)
                    & (enumeration["stage"] == stage.stage),
                    f"T2_{tier}",
                ].astype(int).tolist()
                count = primary_count_ge(values, observed_value)
                p_value = count / len(values)
                group_size = len(values)
                n_permutations = ""
                method = "exact"
            else:
                values = [int(result.per_stage_t2[stage_key][tier]) for result in null]
                count = primary_count_ge(values, observed_value)
                p_value = primary_mc_p(count, len(values))
                group_size = ""
                n_permutations = len(values)
                method = "monte_carlo"
            per_stage_rows.append(
                {
                    "dataset": stage.dataset,
                    "stage": stage.stage,
                    "tier": tier,
                    "T2_obs": observed_value,
                    "method": method,
                    "group_size": group_size,
                    "n_permutations": n_permutations,
                    "count_ge": count,
                    "p": p_value,
                }
            )
    per_stage_frame = pd.DataFrame(per_stage_rows)

    secondary_units = {
        "high_confidence": 56,
        "cousin": 136,
        "send_only": 69,
        "receive_only": 69,
        "reproducibility": 69,
    }
    secondary_rows = []
    for statistic in ("high_confidence", "cousin", "send_only", "receive_only", "reproducibility"):
        tiers = ("a", "c") if statistic in {"high_confidence", "cousin", "reproducibility"} else ("a",)
        for tier in tiers:
            key = (statistic, tier)
            observed_value = int(observed.secondary.get(key, 0))
            values = [int(result.secondary.get(key, 0)) for result in null]
            count = primary_count_ge(values, observed_value)
            secondary_rows.append(
                {
                    "statistic": statistic,
                    "tier": tier,
                    "n_units": secondary_units[statistic],
                    "observed_int": observed_value,
                    "scale": 1 if statistic == "reproducibility" else 2,
                    "count_ge": count,
                    "p": primary_mc_p(count, len(values)),
                }
            )
    secondary_frame = pd.DataFrame(secondary_rows)

    repro_rows = []
    for stage in stages:
        stage_key = _stage_key(stage)
        for tier in ("a", "c"):
            key = (stage_key, tier)
            repro_rows.append(
                {
                    "dataset": stage.dataset,
                    "stage": stage.stage,
                    "tier": tier,
                    "max_c_N_c": int(observed.reproducibility.get(key, 0)),
                    "candidates": json.dumps(
                        sorted(observed.reproducibility_candidates.get(key, ())),
                        separators=(",", ":"),
                    ),
                }
            )
    repro_frame = pd.DataFrame(repro_rows)

    triple_rows = []
    for detail in observed.triple_details:
        triple_rows.append(
            {
                "dataset": detail["dataset"],
                "stage": detail["stage"],
                "tier": detail["tier"],
                "r": detail["reference"],
                "X": detail["contact_identity"],
                "Y": detail["noncontact_identity"],
                "high_confidence": detail["high_confidence"],
                "n_plus": detail["n_plus"],
                "n_minus": detail["n_minus"],
                "d": detail["d"],
                "w": detail["w"],
                "selected": json.dumps(
                    sorted(detail["selected"]), separators=(",", ":")
                ),
            }
        )
    triple_frame = pd.DataFrame(
        triple_rows,
        columns=[
            "dataset", "stage", "tier", "r", "X", "Y", "high_confidence",
            "n_plus", "n_minus", "d", "w", "selected",
        ],
    )
    return {
        "primary.csv": primary_frame,
        "per_stage.csv": per_stage_frame,
        "secondary.csv": secondary_frame,
        "reproducibility.csv": repro_frame,
        "triples.csv": triple_frame,
        "null_distribution.csv": _primary_null_frame(ordered_results),
        "enumeration.csv": enumeration,
    }


def _primary_stream_traces(stages: Sequence[ProductionStage]) -> dict[str, object]:
    stream = primary_evaluation_stream(stages, B=2, seeds=PRIMARY_SEEDS)
    values = [next(stream) for _ in range(3)]
    null_trace = [
        [
            {
                "dataset": stage.dataset,
                "stage": stage.stage,
                "bits": list(mapping_to_bits(stage.labels, stage.nodes, mapping)),
            }
            for stage, mapping in zip(stages, value.mappings)
        ]
        for value in values
    ]
    stability_trace = []
    for value in values[:2]:
        stability_trace.append(
            [
                {
                    "dataset": stage.dataset,
                    "stage": stage.stage,
                    "labels": list(indices.labels),
                    "values": [int(item) for item in indices.values[: min(8, len(indices.values))]],
                }
                for stage_indices, stage in zip(value.stability_indices, stages)
                for indices in stage_indices[:1]
            ]
        )
    enum_trace = []
    for stage in stages[:3]:
        group = enumerate_permutations(stage.labels, stage.nodes)
        enum_trace.append(
            {
                "dataset": stage.dataset,
                "stage": stage.stage,
                "group_size": len(group),
                "first_bits": list(mapping_to_bits(stage.labels, stage.nodes, group[0])),
            }
        )
    return {"null": null_trace, "stability": stability_trace, "enumeration_stability": enum_trace}


def build_primary_manifest(
    repo_root: Path,
    survey: Survey,
    *,
    precheck: Mapping[str, object],
    confirmation_text: str,
    gate: str,
    P: int,
    elapsed_seconds: float,
    output_hashes: Mapping[str, str],
    stages: Sequence[ProductionStage],
    enumeration_trace: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    anchor_paths = _primary_anchor_paths(repo_root)
    input_hashes = {
        str(path.relative_to(repo_root)): _sha256(path) for path in _input_paths(repo_root)
    }
    stream_traces = _primary_stream_traces(stages)
    if enumeration_trace is not None:
        stream_traces["enumeration_stability"] = list(enumeration_trace)
    return {
        "commit": _git_value(repo_root, "rev-parse", "HEAD"),
        "dirty": bool(_git_value(repo_root, "status", "--porcelain")),
        "specification_extract_path": str(SPECIFICATION_PATH),
        "specification_extract_sha256": _sha256(repo_root / SPECIFICATION_PATH),
        "selected_variants": SELECTED_VARIANTS,
        "selected_variants_sha256": _sha256(anchor_paths["selected_variants"]),
        "calibration_manifest_sha256": _sha256(anchor_paths["calibration_manifest"]),
        "seeds": PRIMARY_SEEDS,
        "B": PRIMARY_B,
        "B_s": B_S,
        "input_sha256": input_hashes,
        "survey_manifest_sha256": _sha256(anchor_paths["survey_manifest"]),
        "survey_sister_triples_sha256": _sha256(anchor_paths["survey_sister"]),
        "survey_cousin_records_sha256": _sha256(anchor_paths["survey_cousin"]),
        "m8_sister_triples_path": str(M8_SISTER_TRIPLES_PATH),
        "m8_sister_triples_sha256": M8_SISTER_TRIPLES_SHA256,
        "precheck": dict(precheck),
        "precheck_confirmation": confirmation_text,
        "gate": gate,
        "P": P,
        "elapsed_seconds": elapsed_seconds,
        "statistic_scale": {"T2_columns": 2, "reproducibility": 1},
        "output_sha256": dict(output_hashes),
        "stream_traces": stream_traces,
    }


def copy_m8_comparison(repo_root: Path, destination: Path) -> None:
    source = repo_root / M8_SISTER_TRIPLES_PATH
    if not source.is_file() or _sha256(source) != M8_SISTER_TRIPLES_SHA256:
        raise ValueError("M8 sister_triples.csv SHA-256 mismatch")
    shutil.copyfile(source, destination)


def run_primary(repo_root: Path = REPO_ROOT) -> Path:
    """Run the registered primary analysis once, using an atomic results directory."""

    gate, process_count, precheck = primary_gate(repo_root)
    survey = collect_survey(repo_root)
    assert_expected_survey(survey)
    _assert_primary_survey_units(repo_root, survey)
    stages = production_stages_from_survey(survey)
    variants = _selected_primary_variant_objects()
    primary_dir = repo_root / "runs/reference_probe/primary"
    incomplete = primary_dir / ".results-incomplete"
    results_dir = primary_dir / "results"
    started = time.perf_counter()
    incomplete.mkdir(parents=True, exist_ok=False)
    try:
        stream = primary_evaluation_stream(stages, B=PRIMARY_B, seeds=PRIMARY_SEEDS)
        observed_input = next(stream)
        observed = score_primary_evaluation(
            stages, observed_input, variants=variants, include_details=True
        )
        null_results = evaluate_primary(
            stages,
            stream,
            variants=variants,
            n_workers=process_count,
        )
        if not isinstance(null_results, list):
            raise TypeError("primary null distribution did not return evaluation results")
        all_results = [observed, *null_results]
        enumeration, _observed_stage = enumerate_primary_stages(
            stages, observed_input, variants=variants, n_workers=process_count
        )
        _assert_primary_exact_identity_rows(enumeration, observed, stages)
        frames = primary_output_frames(survey, stages, all_results, enumeration)
        for name, frame in frames.items():
            frame.to_csv(
                incomplete / name,
                index=False,
                lineterminator="\n",
                float_format="%.17g",
            )
        copy_m8_comparison(repo_root, incomplete / "m8_comparison.csv")
        output_hashes = {
            name: _sha256(incomplete / name)
            for name in (*frames, "m8_comparison.csv")
        }
        confirmation_text = (primary_dir / "precheck.confirmed.sha256").read_text(encoding="utf-8")
        manifest = build_primary_manifest(
            repo_root,
            survey,
            precheck=precheck,
            confirmation_text=confirmation_text,
            gate=gate,
            P=process_count,
            elapsed_seconds=time.perf_counter() - started,
            output_hashes=output_hashes,
            stages=stages,
            enumeration_trace=enumeration.attrs.get("enumeration_stability_trace", []),
        )
        (incomplete / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(incomplete, results_dir)
        return results_dir
    except BaseException:
        # The incomplete directory is intentionally retained for diagnosis; the
        # gate prevents a later run until it is removed explicitly.
        raise


def run_formal_calibration(
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Run the registered production calibration after the recorded gate."""

    assert_specification_extract(repo_root)
    gate, process_count, precheck = formal_calibration_gate(repo_root)
    survey = collect_survey(repo_root)
    assert_expected_survey(survey)
    started = time.perf_counter()
    variants = all_variants()
    output_dir = repo_root / "runs/reference_probe/calibration"
    output_dir.mkdir(parents=True, exist_ok=True)
    production_stages = production_stages_from_survey(survey)
    main_result = calibrate_production(
        production_stages,
        W=CALIBRATION_W,
        B_cal=B_CAL,
        B_s=B_S,
        deltas=CALIBRATION_DELTAS,
        variants=variants,
        n_workers=process_count,
        seeds={key: CALIBRATION_SEEDS[key] for key in ("world", "plant", "null", "stability")},
        plant=True,
    )
    if not isinstance(main_result, ProductionCalibrationResult):
        raise TypeError("formal main calibration did not return production counts")
    detection_frame = main_result.detections
    selected, selection_steps = select_variants(detection_frame)

    selected_variant_objects = tuple(
        next(variant for variant in variants if variant.name == name)
        for name in sorted(set(selected.values()))
    )
    check_result = calibrate_production(
        production_stages,
        W=CALIBRATION_W,
        B_cal=B_CAL,
        B_s=B_S,
        deltas=(0.0,),
        variants=selected_variant_objects,
        n_workers=process_count,
        seeds={
            "world": CALIBRATION_SEEDS["check_world"],
            "null": CALIBRATION_SEEDS["check_null"],
            "stability": CALIBRATION_SEEDS["check_stability"],
        },
        plant=False,
    )
    if not isinstance(check_result, ProductionCalibrationResult):
        raise TypeError("delta-zero calibration did not return production counts")
    zero_counts = {tier: 0 for tier in ("a", "c")}
    for tier in ("a", "c"):
        row = check_result.detections.loc[
            (check_result.detections["tier"] == tier)
            & (check_result.detections["variant"] == selected[tier])
            & (check_result.detections["delta"] == 0.0)
        ]
        zero_counts[tier] = int(row["k"].iloc[0])

    zero_rows = []
    for tier in ("a", "c"):
        lower, upper = _clopper_pearson(zero_counts[tier], CALIBRATION_W)
        zero_rows.append(
            {
                "tier": tier,
                "variant": selected[tier],
                "k": zero_counts[tier],
                "trials": CALIBRATION_W,
                "detection_rate": zero_counts[tier] / CALIBRATION_W,
                "cp95_lower": lower,
                "cp95_upper": upper,
            }
        )
    zero_frame = pd.DataFrame(zero_rows)
    stop_frame = _stop_rule_frame(zero_frame, detection_frame, selected)
    summary = CalibrationSummary(
        detections=detection_frame,
        selected=_selected_output(detection_frame, selected, selection_steps),
        delta_zero=zero_frame,
        stop_rules=stop_frame,
    )
    for name, frame in calibration_output_frames(summary).items():
        frame.to_csv(output_dir / name, index=False, lineterminator="\n", float_format="%.17g")
    elapsed = time.perf_counter() - started
    manifest = build_calibration_manifest(
        repo_root,
        survey,
        elapsed_seconds=elapsed,
        precheck=precheck,
    )
    manifest.update({"gate": gate, "P": process_count})
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_dir


def stage1_main(repo_root: Path = REPO_ROOT) -> Path:
    assert_specification_extract(repo_root)
    run_precheck(repo_root)
    return repo_root / "runs/reference_probe/calibration/precheck.json"


def compute_sigma_x(profiles: Mapping[str, Sequence[EmbryoProfile]]) -> pd.DataFrame:
    """Compute pooled within-identity embryo variation, with the registered fallback."""

    identity_expression = identity_expression_from_profiles(profiles)
    rows: list[dict[str, object]] = []
    for gene in identity_expression.columns:
        within_sum_squares = 0.0
        within_degrees = 0
        for identity_profiles in profiles.values():
            values = np.asarray([profile.values[gene] for profile in identity_profiles], dtype=float)
            if len(values) < 2:
                continue
            within_sum_squares += float(np.square(values - values.mean()).sum())
            within_degrees += len(values) - 1
        within_sigma = float(np.sqrt(within_sum_squares / within_degrees)) if within_degrees else 0.0
        identity_mean_sigma = float(identity_expression[gene].std(ddof=1)) if len(identity_expression) >= 2 else 0.0
        used_fallback = within_sigma == 0.0
        sigma = identity_mean_sigma if used_fallback else within_sigma
        rows.append(
            {
                "gene": str(gene),
                "within_sigma_x": within_sigma,
                "identity_mean_sigma_x": identity_mean_sigma,
                "sigma_x": sigma,
                "used_identity_mean_fallback": used_fallback,
                "zero_after_fallback": sigma == 0.0,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "gene",
            "within_sigma_x",
            "identity_mean_sigma_x",
            "sigma_x",
            "used_identity_mean_fallback",
            "zero_after_fallback",
        ],
    )


def _contact_map(contacts: pd.DataFrame) -> dict[tuple[str, str], int]:
    return {
        _canonical_pair(row.identity_a, row.identity_b): int(row.contact)
        for row in contacts.itertuples(index=False)
    }


def training_counts(
    reference: str,
    evaluated_pair: tuple[str, str],
    contacts: pd.DataFrame,
    labels: Iterable[str],
) -> tuple[int, int]:
    """Count C+ and C- after removing the evaluated pair."""

    contact_map = _contact_map(contacts)
    held_out = {str(value) for value in evaluated_pair}
    positive = 0
    negative = 0
    for partner in sorted(set(str(label) for label in labels) - held_out - {str(reference)}):
        value = contact_map.get(_canonical_pair(reference, partner))
        if value == 1:
            positive += 1
        elif value == 0:
            negative += 1
    return positive, negative


def _evidence_map(repo_root: Path, stage: object) -> dict[tuple[str, str], dict[str, int]]:
    key = _stage_key(stage)
    evidence = pd.read_csv(repo_root / FRAME_EVIDENCE_PATHS[key])
    return {
        _canonical_pair(row.identity_a, row.identity_b): {
            "k_effective": int(row.k_effective),
            "k_any_contact": int(row.k_any_contact),
            "m": int(row.m),
        }
        for row in evidence.itertuples(index=False)
    }


def _sister_rows(repo_root: Path, stage: object, profiles: Mapping[str, Sequence[EmbryoProfile]]) -> pd.DataFrame:
    contact_map = _contact_map(stage.contacts)
    evidence = _evidence_map(repo_root, stage)
    rows: list[dict[str, object]] = []
    labels = tuple(str(label) for label in stage.fine_labels)
    for reference, first, second in M7._sister_triples(stage):
        first_value = contact_map[_canonical_pair(reference, first)]
        second_value = contact_map[_canonical_pair(reference, second)]
        x, y = (first, second) if first_value == 1 else (second, first)
        positive, negative = training_counts(reference, (x, y), stage.contacts, labels)
        x_evidence = evidence[_canonical_pair(reference, x)]
        y_evidence = evidence[_canonical_pair(reference, y)]
        rows.append(
            {
                "reference": reference,
                "contact_identity": x,
                "noncontact_identity": y,
                "contact_k_effective": x_evidence["k_effective"],
                "contact_m": x_evidence["m"],
                "noncontact_k_effective": y_evidence["k_effective"],
                "noncontact_m": y_evidence["m"],
                "n_plus": positive,
                "n_minus": negative,
                "reference_embryos": len(profiles[reference]),
                "contact_embryos": len(profiles[x]),
                "noncontact_embryos": len(profiles[y]),
                "high_confidence": (
                    x_evidence["k_effective"] >= 13
                    and y_evidence["k_effective"] <= 4
                ),
            }
        )
    return pd.DataFrame(rows)


def _cousin_data(stage: object) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = tuple(sorted(str(label) for label in stage.fine_labels))
    contact_map = _contact_map(stage.contacts)
    pair_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    for first, second in itertools.combinations(labels, 2):
        first_parent = M7._parent(first)
        second_parent = M7._parent(second)
        first_grandparent = M7._parent(first_parent) if first_parent is not None else None
        second_grandparent = M7._parent(second_parent) if second_parent is not None else None
        if (
            first_grandparent is None
            or first_grandparent != second_grandparent
            or first_parent == second_parent
        ):
            continue
        pair_rows.append(
            {
                "first_identity": first,
                "second_identity": second,
                "first_parent": first_parent,
                "second_parent": second_parent,
                "grandparent": first_grandparent,
            }
        )
        for reference in labels:
            if reference in {first, second}:
                continue
            left = contact_map.get(_canonical_pair(reference, first))
            right = contact_map.get(_canonical_pair(reference, second))
            if left is None or right is None or left == right:
                continue
            x, y = (first, second) if left == 1 else (second, first)
            comparison_rows.append(
                {
                    "reference": reference,
                    "contact_identity": x,
                    "noncontact_identity": y,
                    "first_identity": first,
                    "second_identity": second,
                    "grandparent": first_grandparent,
                }
            )
    pair_columns = ["first_identity", "second_identity", "first_parent", "second_parent", "grandparent"]
    comparison_columns = [
        "reference",
        "contact_identity",
        "noncontact_identity",
        "first_identity",
        "second_identity",
        "grandparent",
    ]
    return pd.DataFrame(pair_rows, columns=pair_columns), pd.DataFrame(
        comparison_rows, columns=comparison_columns
    )


def _identity_cells(stage: object) -> pd.DataFrame:
    cells = stage.cells.copy()
    cells["sample_id"] = cells["sample_id"].astype(str)
    cells["label"] = cells["label"].astype(str)
    labels = tuple(sorted(str(label) for label in stage.fine_labels))
    samples = tuple(sorted(cells["sample_id"].unique()))
    rows: list[dict[str, object]] = []
    for identity in labels:
        identity_cells = cells.loc[cells["label"].eq(identity)]
        for sample_id in samples:
            rows.append(
                {
                    "identity": identity,
                    "sample_id": sample_id,
                    "cell_count": int(
                        (identity_cells["sample_id"] == sample_id).sum()
                    ),
                    "embryo_count": int(identity_cells["sample_id"].nunique()),
                }
            )
    return pd.DataFrame(rows, columns=["identity", "sample_id", "cell_count", "embryo_count"])


def _cooccurrence_bins(
    triples: pd.DataFrame,
    profiles: Mapping[str, Sequence[EmbryoProfile]],
) -> pd.DataFrame:
    counts = triples.apply(
        lambda row: len(
            set(profile.sample_id for profile in profiles[row["reference"]])
            & set(profile.sample_id for profile in profiles[row["contact_identity"]])
            & set(profile.sample_id for profile in profiles[row["noncontact_identity"]])
        ),
        axis=1,
    )
    max_embryos = max((len(identity_profiles) for identity_profiles in profiles.values()), default=0)
    return (
        counts.value_counts()
        .reindex(range(max_embryos + 1), fill_value=0)
        .sort_index()
        .rename_axis("common_embryos")
        .reset_index(name="triple_count")
    )


def _reference_identities(triples: pd.DataFrame) -> pd.DataFrame:
    if triples.empty:
        return pd.DataFrame(columns=["reference", "triple_count"])
    return (
        triples["reference"]
        .value_counts()
        .sort_index()
        .rename_axis("reference")
        .reset_index(name="triple_count")
    )


def _sister_pairs(labels: Iterable[str]) -> list[tuple[str, str]]:
    values = sorted(str(label) for label in labels)
    return [
        (first, second)
        for index, first in enumerate(values)
        for second in values[index + 1 :]
        if M7._parent(first) == M7._parent(second)
        and first[:-1] == second[:-1]
        and first[-1] != second[-1]
    ]


def _cross_quadruple_count(stage: object) -> int:
    contact_map = _contact_map(stage.contacts)
    count = 0
    pairs = _sister_pairs(stage.fine_labels)
    for (first, second), (third, fourth) in itertools.combinations(pairs, 2):
        if {first, second} & {third, fourth}:
            continue
        values = (
            contact_map.get(_canonical_pair(first, third)),
            contact_map.get(_canonical_pair(first, fourth)),
            contact_map.get(_canonical_pair(second, third)),
            contact_map.get(_canonical_pair(second, fourth)),
        )
        if values in ((1, 0, 0, 1), (0, 1, 1, 0)):
            count += 1
    return count


def _build_stage_survey(repo_root: Path, stage: object) -> StageSurvey:
    profiles = build_embryo_profiles(stage)
    identity_expression = identity_expression_from_profiles(profiles)
    h_genes = tuple(select_h_genes(identity_expression, stage.lr_pairs))
    candidates = ordered_lr_candidates(stage.lr_pairs, identity_expression.columns)
    triples = _sister_rows(repo_root, stage, profiles)
    cousin_pairs, cousin_comparisons = _cousin_data(stage)
    return StageSurvey(
        dataset=str(stage.dataset),
        stage=int(stage.stage),
        identity_profiles=profiles,
        identity_expression=identity_expression,
        fine_labels=tuple(str(label) for label in stage.fine_labels),
        contacts=stage.contacts.copy(),
        nodes=tuple(stage.nodes),
        h_genes=h_genes,
        ordered_candidates=candidates,
        identity_cells=_identity_cells(stage),
        sister_triples=triples,
        cousin_pairs=cousin_pairs,
        cousin_comparisons=cousin_comparisons,
        cooccurrence_bins=_cooccurrence_bins(triples, profiles),
        reference_identities=_reference_identities(triples),
        sigma_x=compute_sigma_x(profiles),
        cross_quadruple_count=_cross_quadruple_count(stage),
    )


def collect_survey(repo_root: Path = REPO_ROOT) -> Survey:
    assert_specification_extract(repo_root)
    return Survey([_build_stage_survey(repo_root, stage) for stage in load_stage_states(repo_root)])


def assert_expected_survey(survey: Survey) -> None:
    expected_triples = [9, 3, 12, 45]
    expected_high_confidence = [9, 1, 10, 36]
    expected_n_plus_zero = [0, 1, 0, 0]
    expected_n_minus_zero = [0, 0, 0, 0]
    expected_n_plus_one = [1, 2, 3, 2]
    expected_cousin_pairs = [8, 4, 8, 24]
    expected_cousin_comparisons = [24, 4, 16, 92]
    # Two input versions are registered. The formal runs used the 280-row L-R table; a later
    # correction of the gene-name map added genes to the Tintori matrix and one L-R pair to
    # every derived set. The layer check in lr_contact_information.py ties each version to
    # the digest of its lr_pairs.csv.
    if survey.stages and survey.stages[0].candidate_count == 277:
        expected_candidates, tintori_sigma_zero = [277, 279, 279, 279], 19063
    else:
        expected_candidates, tintori_sigma_zero = [280, 280, 280, 280], 19105
    expected_reference_counts = [6, 3, 8, 21]
    expected_cross_quadruples = [0, 0, 0, 0]
    expected_sigma_zero = [tintori_sigma_zero, 7549, 6350, 6958]
    expected_sigma_zero_after_fallback = [tintori_sigma_zero, 7549, 6350, 6958]
    if len(survey.stages) != 4:
        raise AssertionError(f"expected four stages, observed {len(survey.stages)}")
    for index, stage in enumerate(survey.stages):
        triples = stage.sister_triples
        actual = {
            "triples": len(triples),
            "high_confidence": int(triples["high_confidence"].sum()),
            "n_plus_zero": int((triples["n_plus"] == 0).sum()),
            "n_minus_zero": int((triples["n_minus"] == 0).sum()),
            "n_plus_one": int((triples["n_plus"] == 1).sum()),
            "cousin_pairs": len(stage.cousin_pairs),
            "cousin_comparisons": len(stage.cousin_comparisons),
            "candidates": stage.candidate_count,
            "reference_identities": len(stage.reference_identities),
            "cross_quadruples": stage.cross_quadruple_count,
            "sigma_zero": int(stage.sigma_x["within_sigma_x"].eq(0).sum()),
            "sigma_zero_after_fallback": int(stage.sigma_x["sigma_x"].eq(0).sum()),
        }
        expected = {
            "triples": expected_triples[index],
            "high_confidence": expected_high_confidence[index],
            "n_plus_zero": expected_n_plus_zero[index],
            "n_minus_zero": expected_n_minus_zero[index],
            "n_plus_one": expected_n_plus_one[index],
            "cousin_pairs": expected_cousin_pairs[index],
            "cousin_comparisons": expected_cousin_comparisons[index],
            "candidates": expected_candidates[index],
            "reference_identities": expected_reference_counts[index],
            "cross_quadruples": expected_cross_quadruples[index],
            "sigma_zero": expected_sigma_zero[index],
            "sigma_zero_after_fallback": expected_sigma_zero_after_fallback[index],
        }
        if actual != expected:
            raise AssertionError(f"survey mismatch for {stage.key}: actual={actual} expected={expected}")
        if not stage.sigma_x["sigma_x"].ge(0).all():
            raise AssertionError(f"negative sigma_x for {stage.key}")
        fallback = stage.sigma_x["within_sigma_x"].eq(0)
        if not stage.sigma_x.loc[fallback, "used_identity_mean_fallback"].all():
            raise AssertionError(f"sigma fallback mismatch for {stage.key}")
        if not stage.sigma_x.loc[~fallback, "sigma_x"].eq(stage.sigma_x.loc[~fallback, "within_sigma_x"]).all():
            raise AssertionError(f"sigma pooled value mismatch for {stage.key}")
    stage28 = survey.stages[2]
    counts = stage28.identity_cells.drop_duplicates("identity")["embryo_count"].sort_values().tolist()
    if counts != [3, 4, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6]:
        raise AssertionError(f"stage 28 embryo counts mismatch: {counts}")
    stage51 = survey.stages[3]
    bins = stage51.cooccurrence_bins.set_index("common_embryos")["triple_count"].to_dict()
    if [int(bins[index]) for index in range(5)] != [1, 10, 15, 16, 3]:
        raise AssertionError(f"stage 51 cooccurrence mismatch: {bins}")


def _input_paths(repo_root: Path) -> list[Path]:
    paths: list[Path] = []
    for _dataset, _stage, relative_root in M7.DATASET_ORDER:
        root = repo_root / relative_root
        paths.extend(root / name for name in ("cells.csv", "expression.csv", "lr_pairs.csv", "contacts.csv"))
    for path in FRAME_CONTACT_PATHS.values():
        paths.append(repo_root / path)
    for path in FRAME_EVIDENCE_PATHS.values():
        paths.append(repo_root / path)
    return paths


def build_run_manifest(
    repo_root: Path,
    survey: Survey,
    *,
    elapsed_seconds: float,
) -> dict[str, object]:
    return {
        "commit": _git_value(repo_root, "rev-parse", "HEAD"),
        "dirty": bool(_git_value(repo_root, "status", "--porcelain")),
        "specification_extract_path": str(SPECIFICATION_PATH),
        "specification_extract_sha256": _sha256(repo_root / SPECIFICATION_PATH),
        "input_sha256": {
            str(path.relative_to(repo_root)): _sha256(path) for path in _input_paths(repo_root)
        },
        "stages": {
            stage.key: {
                "h_genes": len(stage.h_genes),
                "h_genes_sha256": hashlib.sha256("\n".join(stage.h_genes).encode()).hexdigest(),
                "ordered_candidate_count": stage.candidate_count,
                "sigma_zero_genes": int(stage.sigma_x["sigma_x"].eq(0).sum()),
                "sigma_zero_before_fallback": int(stage.sigma_x["within_sigma_x"].eq(0).sum()),
                "sigma_fallback_genes": int(stage.sigma_x["used_identity_mean_fallback"].sum()),
                "sigma_zero_after_identity_mean_fallback": int(
                    stage.sigma_x["zero_after_fallback"].sum()
                ),
            }
            for stage in survey.stages
        },
        "elapsed_seconds": elapsed_seconds,
    }


def _candidate_frame(stage: StageSurvey) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ligand": item.ligand,
                "receptor": item.receptor,
                "file_order": item.file_order,
            }
            for item in stage.ordered_candidates
        ]
    )


def _survey_frames(survey: Survey) -> dict[str, pd.DataFrame]:
    identity_cells = []
    triples = []
    cousin = []
    candidates = []
    bins = []
    references = []
    sigma = []
    quadruples = []
    for stage in survey.stages:
        for frame, name in (
            (stage.identity_cells, "identity_cells"),
            (stage.sister_triples, "sister_triples"),
            (stage.cousin_pairs, "cousin_pairs"),
            (stage.cousin_comparisons, "cousin_comparisons"),
            (stage.cooccurrence_bins, "cooccurrence_bins"),
            (stage.reference_identities, "reference_identities"),
            (stage.sigma_x, "sigma_x"),
        ):
            tagged = frame.copy()
            tagged.insert(0, "stage", stage.stage)
            tagged.insert(0, "dataset", stage.dataset)
            if name in {"cousin_pairs", "cousin_comparisons"}:
                tagged.insert(2, "record_type", name.removesuffix("s"))
                cousin.append(tagged)
            elif name == "identity_cells":
                identity_cells.append(tagged)
            elif name == "sister_triples":
                triples.append(tagged)
            elif name == "cooccurrence_bins":
                bins.append(tagged)
            elif name == "reference_identities":
                references.append(tagged)
            elif name == "sigma_x":
                sigma.append(tagged)
        candidates_frame = _candidate_frame(stage)
        candidates_frame.insert(0, "stage", stage.stage)
        candidates_frame.insert(0, "dataset", stage.dataset)
        candidates.append(candidates_frame)
        quadruples.append(
            pd.DataFrame(
                [{"dataset": stage.dataset, "stage": stage.stage, "cross_quadruple_count": stage.cross_quadruple_count}]
            )
        )
    return {
        "01_identity_cells.csv": pd.concat(identity_cells, ignore_index=True),
        "02_sister_triples.csv": pd.concat(triples, ignore_index=True),
        "03_cousin_records.csv": pd.concat(cousin, ignore_index=True, sort=False),
        "04_ordered_lr_candidates.csv": pd.concat(candidates, ignore_index=True),
        "05_cooccurrence_bins.csv": pd.concat(bins, ignore_index=True),
        "06_reference_identities.csv": pd.concat(references, ignore_index=True),
        "07_sigma_x.csv": pd.concat(sigma, ignore_index=True),
        "08_cross_quadruples.csv": pd.concat(quadruples, ignore_index=True),
    }


def write_outputs(
    survey: Survey,
    repo_root: Path = REPO_ROOT,
    *,
    elapsed_seconds: float,
) -> Path:
    assert_expected_survey(survey)
    output_dir = repo_root / "runs/reference_probe/survey"
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy_bins = output_dir / "05_stage51_cooccurrence_bins.csv"
    if legacy_bins.exists():
        legacy_bins.unlink()
    for name, frame in _survey_frames(survey).items():
        frame.to_csv(output_dir / name, index=False, lineterminator="\n", float_format="%.17g")
    manifest = build_run_manifest(repo_root, survey, elapsed_seconds=elapsed_seconds)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_dir


def main() -> None:
    args = sys.argv[1:]
    allowed = {
        "--precheck",
        "--calibration",
        "--calibration-formal",
        "--primary-precheck",
        "--primary",
    }
    if args and (len(args) != 1 or args[0] not in allowed):
        if len(args) > 1 and all(arg in allowed for arg in args):
            raise ValueError("all reference-probe command-line flags are mutually exclusive")
        raise ValueError(f"unknown or invalid reference-probe argument: {args}")
    flags = args
    assert_specification_extract(REPO_ROOT)
    if flags:
        if flags[0] == "--calibration-formal":
            output_dir = run_formal_calibration(REPO_ROOT)
            print(f"output_dir={output_dir}")
            return
        if flags[0] == "--precheck":
            precheck = run_precheck(REPO_ROOT)
            print(json.dumps(precheck, sort_keys=True))
            return
        if flags[0] == "--primary-precheck":
            output = run_primary_precheck(REPO_ROOT)
            print(f"precheck_path={output}")
            return
        if flags[0] == "--primary":
            output = run_primary(REPO_ROOT)
            print(f"output_dir={output}")
            return
        output_dir = stage1_main(REPO_ROOT)
        print(f"output_dir={output_dir}")
        return
    started = time.perf_counter()
    survey = collect_survey(REPO_ROOT)
    assert_expected_survey(survey)
    elapsed = time.perf_counter() - started
    output_dir = write_outputs(survey, REPO_ROOT, elapsed_seconds=elapsed)
    print(f"output_dir={output_dir}")
    print(f"elapsed_seconds={elapsed:.3f}")


if __name__ == "__main__":
    main()
