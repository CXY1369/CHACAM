"""M8: convert CShaper per-frame contacts into majority-rule contact tables."""

import hashlib
import importlib.util
import itertools
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SAMPLE_IDS = tuple(f"{number:02d}" for number in range(4, 21))
CONTACT_COLUMNS = ["identity_a", "identity_b", "contact", "source"]
EVIDENCE_COLUMNS = [
    "identity_a",
    "identity_b",
    "m",
    "k_effective",
    "k_any_contact",
    "median_coexist_frames",
    "contact",
    "old_contact",
    "old_level",
]
EXPECTED_ANALYSIS_COUNTS = {
    "Tintori 16": (8, 28, 12, 9, (4, 6), 192),
    "Cole-Yanai 15": (7, 21, 6, 3, (1, 6), 90),
    "Cole-Yanai 28": (12, 66, 17, 12, (9, 30), 833),
    "Cole-Yanai 51": (25, 300, 61, 45, (46, 196), 14579),
}
TINTORI_IDENTITIES = [
    "ABala",
    "ABalp",
    "ABara",
    "ABarp",
    "ABpla",
    "ABplp",
    "ABpra",
    "ABprp",
    "MSa",
    "MSp",
    "Ca",
    "Cp",
    "Ea",
    "Ep",
    "D",
    "P4",
]
TINTORI_GROUPS = {"ABalx", "ABarx", "ABplx", "ABprx"}


@dataclass
class EmbryoTables:
    sample_id: str
    contacts: pd.DataFrame
    surface: pd.DataFrame
    volume: pd.DataFrame
    contact_by_pair: dict[tuple[str, str], np.ndarray]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256sums(root: Path, sums_path: Path, *, expected_count: int | None = None) -> dict[str, str]:
    entries: list[tuple[str, str]] = []
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        parts = text.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"invalid SHA-256 manifest line: {line!r}")
        entries.append((parts[0].lower(), parts[1].lstrip("*")))
    if expected_count is not None and len(entries) != expected_count:
        raise ValueError(f"SHA-256 manifest has {len(entries)} entries, expected {expected_count}")
    observed: dict[str, str] = {}
    for expected, relative in entries:
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            actual = sha256(path) if path.is_file() else "missing"
            raise ValueError(f"SHA-256 mismatch for {relative}: expected {expected}, observed {actual}")
        observed[relative] = expected
    return observed


def _canonical_pair(first: object, second: object) -> tuple[str, str]:
    return tuple(sorted((str(first), str(second))))  # type: ignore[return-value]


def _normalise_contact_columns(contact: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(contact.columns, pd.MultiIndex) or contact.columns.nlevels != 2:
        raise ValueError("contact table must have two header rows")
    result = contact.copy()
    result.columns = pd.MultiIndex.from_tuples(
        [(str(first).strip(), str(second).strip()) for first, second in result.columns],
        names=["cell1", "cell2"],
    )
    return result


def _duplicate_unordered_pairs(columns: Iterable[tuple[object, object]]) -> int:
    seen: set[tuple[str, str]] = set()
    duplicate_count = 0
    for first, second in columns:
        pair = _canonical_pair(first, second)
        if pair in seen:
            duplicate_count += 1
        seen.add(pair)
    return duplicate_count


def validate_embryo_tables(
    sample_id: str,
    contact: pd.DataFrame,
    surface: pd.DataFrame,
    volume: pd.DataFrame,
) -> EmbryoTables:
    contact = _normalise_contact_columns(contact)
    surface = surface.copy()
    volume = volume.copy()
    surface.columns = surface.columns.astype(str)
    volume.columns = volume.columns.astype(str)
    contact.index = pd.to_numeric(contact.index, errors="raise").astype(int)
    surface.index = pd.to_numeric(surface.index, errors="raise").astype(int)
    volume.index = pd.to_numeric(volume.index, errors="raise").astype(int)
    frame_count = len(contact)
    if contact.index.tolist() != list(range(1, frame_count + 1)):
        raise ValueError(f"{sample_id}: contact frame index must be 1..T")
    if surface.index.tolist() != list(range(len(surface))):
        raise ValueError(f"{sample_id}: surface frame index must be 0..T-1")
    if volume.index.tolist() != list(range(len(volume))):
        raise ValueError(f"{sample_id}: volume frame index must be 0..T-1")
    if len(surface) != frame_count or len(volume) != frame_count:
        raise ValueError(f"{sample_id}: frame count mismatch")
    if surface.columns.tolist() != volume.columns.tolist():
        raise ValueError(f"{sample_id}: surface and volume columns must match")
    if not surface.notna().equals(volume.notna()):
        raise ValueError(f"{sample_id}: surface and volume non-empty positions differ")
    duplicate_count = _duplicate_unordered_pairs(contact.columns.tolist())
    if duplicate_count:
        raise ValueError(f"{sample_id}: duplicate unordered contact pair")

    contact_by_pair: dict[tuple[str, str], np.ndarray] = {}
    for first, second in contact.columns:
        pair = _canonical_pair(first, second)
        values = pd.to_numeric(contact[(first, second)], errors="coerce").to_numpy(dtype=np.float64)
        contact_by_pair[pair] = values
        if pair[0] not in surface.columns or pair[1] not in surface.columns:
            if np.any(values > 0):
                raise ValueError(f"{sample_id}: positive contact references an unknown identity")
            continue
        present_first = surface[pair[0]].notna().to_numpy()
        present_second = surface[pair[1]].notna().to_numpy()
        if np.any((values > 0) & ~(present_first & present_second)):
            raise ValueError(f"{sample_id}: positive contact occurs while a cell is absent")
    return EmbryoTables(sample_id, contact, surface, volume, contact_by_pair)


def read_embryo(sample_id: str, cshaper_dir: Path) -> EmbryoTables:
    contact = pd.read_csv(cshaper_dir / "ContactInterface" / f"Sample{sample_id}_Stat.csv", header=[0, 1], index_col=0)
    surface = pd.read_csv(cshaper_dir / "VolumeAndSurface" / f"Sample{sample_id}_surface.csv", index_col=0)
    volume = pd.read_csv(cshaper_dir / "VolumeAndSurface" / f"Sample{sample_id}_volume.csv", index_col=0)
    return validate_embryo_tables(sample_id, contact, surface, volume)


def require_identities(identities: Iterable[str], surfaces: Iterable[pd.DataFrame]) -> None:
    expected = {str(identity) for identity in identities}
    for index, surface in enumerate(surfaces):
        missing = sorted(expected - {str(column) for column in surface.columns})
        if missing:
            raise ValueError(f"identity missing from surface table {index}: {', '.join(missing)}")


def area_condition(contact_area: float, surface_first: float, surface_second: float) -> bool:
    return bool(48.0 * np.float64(contact_area) >= min(np.float64(surface_first), np.float64(surface_second)))


def _has_two_consecutive(values: np.ndarray) -> bool:
    run = 0
    for value in values:
        run = run + 1 if bool(value) else 0
        if run >= 2:
            return True
    return False


def pair_metrics(embryo: EmbryoTables, first: str, second: str) -> dict[str, Any]:
    first, second = str(first), str(second)
    pair = _canonical_pair(first, second)
    if first not in embryo.surface.columns or second not in embryo.surface.columns:
        raise ValueError(f"{embryo.sample_id}: identity missing from surface table")
    surface_first = embryo.surface[first].to_numpy(dtype=np.float64)
    surface_second = embryo.surface[second].to_numpy(dtype=np.float64)
    coexist = np.isfinite(surface_first) & np.isfinite(surface_second)
    raw = embryo.contact_by_pair.get(pair, np.zeros(len(embryo.surface), dtype=np.float64))
    positive = raw > 0
    area_ok = np.zeros(len(embryo.surface), dtype=bool)
    for index in np.flatnonzero(coexist & positive):
        area_ok[index] = area_condition(raw[index], surface_first[index], surface_second[index])
    return {
        "coexist_frames": int(coexist.sum()),
        "any_contact": bool(positive.any()),
        "effective_contact": _has_two_consecutive(area_ok),
        "effective_frames": [int(index + 1) for index in np.flatnonzero(area_ok)],
    }


def classify_majority(m: int, k: int) -> int | None:
    if m >= 9 and 2 * k > m:
        return 1
    if m >= 9 and 2 * k < m:
        return 0
    return None


def _classify_strict(m: int, k: int, k_any: int) -> int | None:
    if m > 0 and k == m:
        return 1
    if k_any == 0:
        return 0
    return None


def _classify_gray(m: int, k: int) -> int | None:
    if m > 0 and 4 * k >= 3 * m:
        return 1
    if m > 0 and 4 * k <= m:
        return 0
    return None


def _old_maps(old_dir: Path) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    contacts = pd.read_csv(old_dir / "contacts.csv")
    levels = pd.read_csv(old_dir / "contact_levels.csv")
    contact_map = {
        _canonical_pair(row.identity_a, row.identity_b): int(row.contact)
        for row in contacts.itertuples(index=False)
    }
    level_map = {
        _canonical_pair(row.identity_a, row.identity_b): int(row.level)
        for row in levels.itertuples(index=False)
    }
    return contact_map, level_map


def _sister_triples(labels: Sequence[str], contacts: pd.DataFrame) -> list[tuple[str, str, str]]:
    contact_map = {
        _canonical_pair(row.identity_a, row.identity_b): int(row.contact)
        for row in contacts.itertuples(index=False)
    }
    triples: list[tuple[str, str, str]] = []
    for first, second in itertools.combinations(sorted(labels), 2):
        if first[:-1] != second[:-1] or first[-1] == second[-1]:
            continue
        for reference in sorted(set(labels) - {first, second}):
            left = contact_map.get(_canonical_pair(reference, first))
            right = contact_map.get(_canonical_pair(reference, second))
            if left is not None and right is not None and left != right:
                triples.append((reference, first, second))
    return sorted(triples)


def _stage_counts(labels: Sequence[str], contacts: pd.DataFrame) -> dict[str, Any]:
    n_one = int((contacts["contact"] == 1).sum())
    n_zero = int((contacts["contact"] == 0).sum())
    minima: list[tuple[int, int]] = []
    for row in contacts.itertuples(index=False):
        held_out = {row.identity_a, row.identity_b}
        training = contacts.loc[
            ~contacts["identity_a"].isin(held_out) & ~contacts["identity_b"].isin(held_out)
        ]
        minima.append((int((training["contact"] == 1).sum()), int((training["contact"] == 0).sum())))
    return {
        "fine_identities": len(labels),
        "labelled_pairs": len(contacts),
        "contact_one": n_one,
        "sister_triples": len(_sister_triples(labels, contacts)),
        "min_training": [min(value[0] for value in minima), min(value[1] for value in minima)],
        "n1_times_n0": n_one * n_zero,
    }


def aggregate_pair_evidence(
    identities: Sequence[str],
    embryos: Sequence[EmbryoTables],
    *,
    old_dir: Path | None = None,
    overrides_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    del overrides_path  # M4 overrides are intentionally outside this conversion.
    old_contact, old_level = _old_maps(old_dir) if old_dir is not None else ({}, {})
    evidence_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    for first, second in itertools.combinations(sorted(set(map(str, identities))), 2):
        metrics = [pair_metrics(embryo, first, second) for embryo in embryos]
        coexistence = [item["coexist_frames"] for item in metrics]
        eligible = [item for item in metrics if item["coexist_frames"] >= 2]
        m = len(eligible)
        k = sum(bool(item["effective_contact"]) for item in eligible)
        k_any = sum(bool(item["any_contact"]) for item in metrics)
        label = classify_majority(m, k)
        row = {
            "identity_a": first,
            "identity_b": second,
            "m": m,
            "k_effective": k,
            "k_any_contact": k_any,
            "median_coexist_frames": float(np.median(eligible and [item["coexist_frames"] for item in eligible] or [np.nan])),
            "contact": label,
            "old_contact": old_contact.get((first, second)),
            "old_level": old_level.get((first, second)),
        }
        evidence_rows.append(row)
        if label is not None:
            contact_rows.append(
                {
                    "identity_a": first,
                    "identity_b": second,
                    "contact": label,
                    "source": "cshaper_frames_majority",
                }
            )
    evidence = pd.DataFrame(evidence_rows, columns=EVIDENCE_COLUMNS)
    contacts = pd.DataFrame(contact_rows, columns=CONTACT_COLUMNS)
    return evidence, contacts


def _rule_contacts(evidence: pd.DataFrame, rule: str) -> pd.DataFrame:
    rows = []
    for row in evidence.itertuples(index=False):
        if rule == "strict":
            label = _classify_strict(int(row.m), int(row.k_effective), int(row.k_any_contact))
        elif rule == "gray":
            label = _classify_gray(int(row.m), int(row.k_effective))
        else:
            label = classify_majority(int(row.m), int(row.k_effective))
        if label is not None:
            rows.append({"identity_a": row.identity_a, "identity_b": row.identity_b, "contact": label})
    return pd.DataFrame(rows, columns=["identity_a", "identity_b", "contact"])


def _rule_summary(labels: Sequence[str], evidence: pd.DataFrame, rule: str) -> dict[str, Any]:
    contacts = _rule_contacts(evidence, rule)
    counts = _stage_counts(labels, contacts)
    return {
        "labelled_pairs": counts["labelled_pairs"],
        "contact_one": counts["contact_one"],
        "sister_triples": counts["sister_triples"],
        "min_training": counts["min_training"],
        "n1_times_n0": counts["n1_times_n0"],
    }


def _load_tintori_identities() -> list[str]:
    path = Path(__file__).resolve().parent / "convert_tintori.py"
    spec = importlib.util.spec_from_file_location("convert_tintori_for_m8", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import Tintori converter from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.IDENTITIES)


def _stage_specs(repo_root: Path, *, output_root: Path | None = None) -> list[dict[str, Any]]:
    reference = repo_root / "data" / "reference"
    tintori_dir = reference / "derived"
    frame_output_root = reference / "derived_cshaper_frames" if output_root is None else output_root
    specs: list[dict[str, Any]] = [
        {
            "name": "Tintori 16",
            "stage": 16,
            "identities": _load_tintori_identities(),
            "fine_labels": None,
            "old_dir": tintori_dir,
            "output_dir": frame_output_root / "tintori16",
        }
    ]
    for stage in (15, 28, 51):
        old_dir = reference / "derived_cole_yanai" / f"stage{stage}"
        cells = pd.read_csv(old_dir / "cells.csv")
        fine = sorted(cells.loc[cells["label_kind"].eq("fine"), "label"].astype(str).unique())
        specs.append(
            {
                "name": f"Cole-Yanai {stage}",
                "stage": stage,
                "identities": fine,
                "fine_labels": fine,
                "old_dir": old_dir,
                "output_dir": frame_output_root / f"stage{stage}",
            }
        )
    cells = pd.read_csv(tintori_dir / "cells.csv")
    specs[0]["fine_labels"] = sorted(set(cells["label"].astype(str)) - TINTORI_GROUPS)
    return specs


def _sheet4_comparison(repo_root: Path, embryos: Sequence[EmbryoTables]) -> dict[str, Any]:
    path = repo_root / "data" / "reference" / "Supplementary Data 5_Identified Cell-Cell Contacts.xlsx"

    def read_pairs(sheet: str) -> set[tuple[str, str]]:
        frame = pd.read_excel(path, sheet_name=sheet, header=None).iloc[2:, :2].dropna()
        return {_canonical_pair(str(first).strip().rstrip("'").strip(), str(second).strip().rstrip("'").strip()) for first, second in frame.itertuples(index=False, name=None)}

    sheet1_pairs = read_pairs("Sheet1")
    sheet4_pairs = read_pairs("Sheet4")
    all_surface_ids = set.intersection(*(set(embryo.surface.columns) for embryo in embryos))
    eligible_pairs = sorted(pair for pair in sheet1_pairs if set(pair) <= all_surface_ids)
    recomputed_pairs: list[tuple[str, str]] = []
    drive_contact_counts: dict[tuple[str, str], int] = {}
    for first, second in eligible_pairs:
        metrics = [pair_metrics(embryo, first, second) for embryo in embryos]
        drive_contact_counts[(first, second)] = sum(int(item["any_contact"]) for item in metrics)
        m = sum(int(item["coexist_frames"] >= 2) for item in metrics)
        k = sum(int(item["effective_contact"]) for item in metrics if item["coexist_frames"] >= 2)
        if m == 17 and k == 17:
            recomputed_pairs.append((first, second))
    recomputed = set(recomputed_pairs)
    top10 = sorted(
        (
            {"identity_a": first, "identity_b": second, "contact_embryos": drive_contact_counts.get((first, second), 0)}
            for first, second in sorted(sheet4_pairs)
        ),
        key=lambda row: (row["contact_embryos"], row["identity_a"], row["identity_b"]),
    )[:10]
    return {
        "sheet1_pairs": len(sheet1_pairs),
        "sheet4_pairs": len(sheet4_pairs),
        "eligible_sheet1_pairs": len(eligible_pairs),
        "recomputed_pairs": len(recomputed),
        "intersection": len(recomputed & sheet4_pairs),
        "only_recomputed": len(recomputed - sheet4_pairs),
        "only_sheet4": len(sheet4_pairs - recomputed),
        "sheet4_min_drive_contact_embryos": top10,
    }


def _invariants(repo_root: Path, embryos: Sequence[EmbryoTables], specs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    frame_counts = {embryo.sample_id: len(embryo.contacts) for embryo in embryos}
    mismatches = 0
    positive_absence = 0
    duplicate_count = 0
    all_zero_or_empty: dict[str, int] = {}
    sample04_zero_absent = 0
    for embryo in embryos:
        mismatches += int(not embryo.surface.notna().equals(embryo.volume.notna()))
        duplicate_count += _duplicate_unordered_pairs(embryo.contacts.columns.tolist())
        for pair, raw in embryo.contact_by_pair.items():
            if pair[0] in embryo.surface.columns and pair[1] in embryo.surface.columns:
                present = embryo.surface[pair[0]].notna().to_numpy() & embryo.surface[pair[1]].notna().to_numpy()
                positive_absence += int(np.count_nonzero((raw > 0) & ~present))
        empty_columns = sum(int(np.all(~np.isfinite(values) | (values <= 0))) for values in embryo.contact_by_pair.values())
        if empty_columns:
            all_zero_or_empty[embryo.sample_id] = empty_columns
        if embryo.sample_id == "04":
            for pair, raw in embryo.contact_by_pair.items():
                if pair[0] in embryo.surface.columns and pair[1] in embryo.surface.columns:
                    present = embryo.surface[pair[0]].notna().to_numpy() & embryo.surface[pair[1]].notna().to_numpy()
                    sample04_zero_absent += int(np.count_nonzero((raw == 0) & ~present))

    fine_pair_m: list[int] = []
    old_zero_with_any = 0
    for spec in specs:
        evidence, _contacts = aggregate_pair_evidence(spec["fine_labels"], embryos, old_dir=spec["old_dir"])
        fine_pair_m.extend(evidence["m"].astype(int).tolist())
        for row in evidence.itertuples(index=False):
            if row.old_contact == 0:
                any_contact = any(pair_metrics(embryo, row.identity_a, row.identity_b)["any_contact"] for embryo in embryos)
                old_zero_with_any += int(any_contact)
    return {
        "frame_counts": frame_counts,
        "surface_volume_nonempty_mismatches": mismatches,
        "positive_contact_absence": positive_absence,
        "duplicate_unordered_pairs": duplicate_count,
        "all_zero_or_empty_columns": all_zero_or_empty,
        "sample04_zero_absent_cells": sample04_zero_absent,
        "fine_pair_m_values": sorted(set(fine_pair_m)),
        "old_zero_pairs_with_any_contact": old_zero_with_any,
    }


def _specific_checks(embryos: Sequence[EmbryoTables]) -> dict[str, list[str]]:
    checks = {
        "C--ABar_not_effective": [],
        "ABplpppp--MSappp_not_effective": [],
    }
    for embryo in embryos:
        if not pair_metrics(embryo, "C", "ABar")["effective_contact"]:
            checks["C--ABar_not_effective"].append(embryo.sample_id)
        if not pair_metrics(embryo, "ABplpppp", "MSappp")["effective_contact"]:
            checks["ABplpppp--MSappp_not_effective"].append(embryo.sample_id)
    return checks


def _git_provenance(repo_root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, check=True, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status.strip())


def convert_all(repo_root: Path, *, write_outputs: bool = True, output_root: Path | None = None) -> dict[str, Any]:
    reference = repo_root / "data" / "reference"
    cshaper_dir = reference / "cshaper"
    sums_path = cshaper_dir / "SHA256SUMS"
    input_hashes = verify_sha256sums(cshaper_dir, sums_path, expected_count=52)
    embryos = [read_embryo(sample_id, cshaper_dir) for sample_id in SAMPLE_IDS]
    specs = _stage_specs(repo_root, output_root=output_root)
    commit, dirty = _git_provenance(repo_root)
    global_report = {
        "input_sha256": input_hashes,
        "sha256sums_sha256": sha256(sums_path),
        "rule": {
            "min_coexisting_embryos": 9,
            "one_if": "2k > m",
            "zero_if": "2k < m",
            "otherwise": "unknown",
            "area_condition": "48.0 * s >= min(S_i, S_j)",
            "consecutive_frames": 2,
        },
        "conversion_script_commit": commit,
        "conversion_script_dirty": dirty,
    }
    stage_results: dict[str, dict[str, Any]] = {}
    for spec in specs:
        identities = list(spec["identities"])
        require_identities(identities, [embryo.surface for embryo in embryos])
        evidence_all, contacts_all = aggregate_pair_evidence(identities, embryos, old_dir=spec["old_dir"])
        fine_labels = list(spec["fine_labels"])
        evidence = evidence_all.loc[
            evidence_all["identity_a"].isin(fine_labels) & evidence_all["identity_b"].isin(fine_labels)
        ].reset_index(drop=True)
        contacts = contacts_all.loc[
            contacts_all["identity_a"].isin(fine_labels) & contacts_all["identity_b"].isin(fine_labels)
        ].reset_index(drop=True)
        counts = _stage_counts(fine_labels, contacts)
        expected = EXPECTED_ANALYSIS_COUNTS[spec["name"]]
        actual = (counts["fine_identities"], counts["labelled_pairs"], counts["contact_one"], counts["sister_triples"], tuple(counts["min_training"]), counts["n1_times_n0"])
        if actual != expected:
            raise AssertionError(f"M8 scale mismatch for {spec['name']}: actual={actual} expected={expected}")
        stage_report = dict(global_report)
        stage_report.update(
            {
                "stage": spec["name"],
                "identity_count": len(identities),
                "fine_identities": fine_labels,
                "counts": counts,
                "cross_table": {
                    "old_1_new_1": int(((evidence["old_contact"] == 1) & (evidence["contact"] == 1)).sum()),
                    "old_1_new_0": int(((evidence["old_contact"] == 1) & (evidence["contact"] == 0)).sum()),
                    "old_0_new_0": int(((evidence["old_contact"] == 0) & (evidence["contact"] == 0)).sum()),
                    "old_0_new_1": int(((evidence["old_contact"] == 0) & (evidence["contact"] == 1)).sum()),
                    "old_unknown_new_1": int((evidence["old_contact"].isna() & (evidence["contact"] == 1)).sum()),
                    "old_unknown_new_0": int((evidence["old_contact"].isna() & (evidence["contact"] == 0)).sum()),
                },
                "strict_rule": _rule_summary(fine_labels, evidence, "strict"),
                "gray_rule": _rule_summary(fine_labels, evidence, "gray"),
            }
        )
        stage_results[spec["name"]] = {
            "identities": identities,
            "fine_labels": fine_labels,
            "evidence": evidence_all,
            "contacts": contacts_all,
            "fine_evidence": evidence,
            "fine_contacts": contacts,
            "counts": counts,
            "report": stage_report,
            "output_dir": spec["output_dir"],
        }
        if write_outputs:
            output_dir = spec["output_dir"]
            output_dir.mkdir(parents=True, exist_ok=True)
            contacts_all.to_csv(output_dir / "contacts.csv", index=False, lineterminator="\n")
            evidence_all.to_csv(output_dir / "contact_evidence.csv", index=False, lineterminator="\n")
            (output_dir / "conversion_report.json").write_text(json.dumps(stage_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sheet4 = _sheet4_comparison(repo_root, embryos)
    m4_pairs = {}
    for first, second in (("ABala", "MSa"), ("ABara", "Ca")):
        metrics = [pair_metrics(embryo, first, second) for embryo in embryos]
        eligible = [item for item in metrics if item["coexist_frames"] >= 2]
        m = len(eligible)
        k = sum(bool(item["effective_contact"]) for item in eligible)
        m4_pairs[f"{first}--{second}"] = {"m": m, "k": k, "contact": classify_majority(m, k)}

    tintori_result = stage_results["Tintori 16"]
    invariants = _invariants(repo_root, embryos, specs)
    result = {
        "stages": stage_results,
        "tintori16_counts": {
            "all_pairs": len(list(itertools.combinations(TINTORI_IDENTITIES, 2))),
            "labelled_pairs": len(tintori_result["contacts"]),
            "contact_one": int((tintori_result["contacts"]["contact"] == 1).sum()),
        },
        "m4_pairs": m4_pairs,
        "sheet4_comparison": sheet4,
        "invariants": invariants,
        "specific_checks": _specific_checks(embryos),
        "input_sha256": input_hashes,
        "sha256sums_sha256": sha256(sums_path),
    }
    if result["tintori16_counts"] != {"all_pairs": 120, "labelled_pairs": 104, "contact_one": 46}:
        raise AssertionError(f"Tintori 16 scale mismatch: {result['tintori16_counts']}")
    if m4_pairs != {
        "ABala--MSa": {"m": 17, "k": 6, "contact": 0},
        "ABara--Ca": {"m": 17, "k": 4, "contact": 0},
    }:
        raise AssertionError(f"M4 pair mismatch: {m4_pairs}")
    if (sheet4["recomputed_pairs"], sheet4["sheet4_pairs"], sheet4["intersection"]) != (572, 479, 198):
        raise AssertionError(f"Sheet 4 mismatch: {sheet4}")
    for stage in stage_results.values():
        stage["report"].update(
            {
                "tintori16_counts": result["tintori16_counts"],
                "m4_pairs": m4_pairs,
                "sheet4_comparison": sheet4,
                "invariants": invariants,
                "specific_checks": result["specific_checks"],
            }
        )
        if write_outputs:
            (stage["output_dir"] / "conversion_report.json").write_text(
                json.dumps(stage["report"], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    return result


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    result = convert_all(repo_root, write_outputs=True)
    for name, stage in result["stages"].items():
        print(f"{name}: {stage['counts']}")


if __name__ == "__main__":
    main()
