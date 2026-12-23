from __future__ import annotations

import importlib.util
import hashlib
import itertools
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


MODULE_PATH = Path(__file__).parents[1] / "examples" / "c_elegans" / "convert_cshaper_frames.py"


@pytest.fixture(scope="module")
def converter_module():
    if not MODULE_PATH.exists():
        raise AssertionError(f"M8 converter has not been added: {MODULE_PATH}")
    spec = importlib.util.spec_from_file_location("convert_cshaper_frames", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot load M8 converter: {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _directory_snapshot(root: Path) -> dict[str, tuple[int, str]]:
    snapshot = {}
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        relative = path.relative_to(root).as_posix()
        snapshot[relative] = (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
    return snapshot


@pytest.fixture(scope="module")
def real_conversion(converter_module, tmp_path_factory):
    repo_root = Path(__file__).parents[1]
    registered_root = repo_root / "data/reference/derived_cshaper_frames"
    before = _directory_snapshot(registered_root)
    output_root = tmp_path_factory.mktemp("derived_cshaper_frames")
    result = converter_module.convert_all(repo_root, write_outputs=True, output_root=output_root)
    after = _directory_snapshot(registered_root)
    assert after == before, "conversion rewrote the registered frame directory"
    return result, output_root, before, after


def _tables(module, contact_values, surface_a=None, surface_b=None, *, missing_a=(), missing_b=()):
    values = np.asarray(contact_values, dtype=float)
    frame_count = len(values)
    surface_a = np.full(frame_count, 48.0) if surface_a is None else np.asarray(surface_a, dtype=float)
    surface_b = np.full(frame_count, 48.0) if surface_b is None else np.asarray(surface_b, dtype=float)
    surface_a = surface_a.copy()
    surface_b = surface_b.copy()
    surface_a[list(missing_a)] = np.nan
    surface_b[list(missing_b)] = np.nan
    contact = pd.DataFrame(
        {("A", "B"): values},
        index=pd.Index(range(1, frame_count + 1), name="frame"),
    )
    contact.columns = pd.MultiIndex.from_tuples(contact.columns, names=["cell1", "cell2"])
    surface = pd.DataFrame(
        {"A": surface_a, "B": surface_b},
        index=pd.Index(range(frame_count), name="frame"),
    )
    volume = surface * 2.0
    return module.validate_embryo_tables("synthetic", contact, surface, volume)


def _all_pairs(values: dict[tuple[str, str], int]) -> pd.DataFrame:
    columns = pd.MultiIndex.from_tuples(list(values), names=["cell1", "cell2"])
    return pd.DataFrame([list(values.values())], index=[1], columns=columns)


def test_contact_frame_alignment_uses_surface_row_frame_minus_one(converter_module):
    embryo = _tables(converter_module, [0.0, 1.0, 1.0])
    metrics = converter_module.pair_metrics(embryo, "A", "B")
    assert metrics["coexist_frames"] == 3
    assert metrics["effective_contact"] is True


def test_area_rule_uses_min_surface_and_float64_multiplication(converter_module):
    assert converter_module.area_condition(1.0, 48.0, 96.0) is True
    assert converter_module.area_condition(0.5, 48.0, 96.0) is False
    assert converter_module.area_condition(1.0, 48.0, 48.0) is True

    surface = 1.9999849999249997
    contact = np.nextafter(surface / 48.0, 0.0)
    assert contact / min(surface, surface) >= 1 / 48
    assert converter_module.area_condition(contact, surface, surface) is False


def test_effective_contact_requires_two_consecutive_area_frames(converter_module):
    nonconsecutive = _tables(converter_module, [0.0, 0.0, 1.0, 0.0, 1.0])
    assert converter_module.pair_metrics(nonconsecutive, "A", "B")["effective_contact"] is False

    consecutive = _tables(converter_module, [0.0, 0.0, 1.0, 1.0, 0.0])
    assert converter_module.pair_metrics(consecutive, "A", "B")["effective_contact"] is True

    missing_break = _tables(converter_module, [0.0, 0.0, 1.0, 0.0, 1.0], missing_a=(3,))
    assert converter_module.pair_metrics(missing_break, "A", "B")["effective_contact"] is False


def test_missing_contact_column_still_counts_coexistence(converter_module):
    contact = pd.DataFrame(index=pd.Index([1, 2, 3], name="frame"))
    contact.columns = pd.MultiIndex.from_tuples([], names=["cell1", "cell2"])
    surface = pd.DataFrame({"A": [48.0] * 3, "B": [48.0] * 3}, index=range(3))
    embryo = converter_module.validate_embryo_tables("synthetic", contact, surface, surface.copy())
    metrics = converter_module.pair_metrics(embryo, "A", "B")
    assert metrics["coexist_frames"] == 3
    assert metrics["any_contact"] is False
    assert metrics["effective_contact"] is False
    evidence, _contacts = converter_module.aggregate_pair_evidence(["A", "B"], [embryo] * 17)
    assert evidence.loc[0, "m"] == 17
    assert evidence.loc[0, "contact"] == 0


@pytest.mark.parametrize(
    ("m", "k", "expected"),
    [(17, 9, 1), (17, 8, 0), (10, 5, None), (8, 8, None), (0, 0, None)],
)
def test_cross_embryo_rule_is_strict_majority_with_minimum_m(converter_module, m, k, expected):
    assert converter_module.classify_majority(m, k) == expected


@pytest.mark.parametrize("kind", ["checksum", "duplicate", "presence", "length", "identity"])
def test_input_validation_rejects_each_registered_error(converter_module, kind, tmp_path):
    if kind == "checksum":
        sums = tmp_path / "SHA256SUMS"
        data = tmp_path / "data.csv"
        data.write_text("x\n")
        sums.write_text("0" * 64 + "  data.csv\n")
        with pytest.raises(ValueError, match="SHA-256"):
            converter_module.verify_sha256sums(tmp_path, sums)
        return

    if kind == "duplicate":
        contact = _all_pairs({("A", "B"): 1, ("B", "A"): 1})
        surface = pd.DataFrame({"A": [48.0], "B": [48.0]}, index=[0])
        with pytest.raises(ValueError, match="duplicate unordered"):
            converter_module.validate_embryo_tables("synthetic", contact, surface, surface.copy())
        return

    contact = pd.DataFrame({("A", "B"): [1.0, 0.0]}, index=[1, 2])
    contact.columns = pd.MultiIndex.from_tuples(contact.columns, names=["cell1", "cell2"])
    surface = pd.DataFrame({"A": [48.0, 48.0], "B": [48.0, 48.0]}, index=[0, 1])
    volume = surface.copy()
    if kind == "presence":
        volume.loc[1, "B"] = np.nan
        message = "non-empty"
    elif kind == "length":
        surface = surface.iloc[:1]
        volume = volume.iloc[:1]
        message = "frame count"
    else:
        with pytest.raises(ValueError, match="identity"):
            converter_module.require_identities(["A", "C"], [surface])
        return
    with pytest.raises(ValueError, match=message):
        converter_module.validate_embryo_tables("synthetic", contact, surface, volume)


def test_m4_overrides_are_not_applied(converter_module, tmp_path):
    embryos = [_tables(converter_module, [1.0, 1.0]) for _ in range(17)]
    override = tmp_path / "contact_overrides.csv"
    override.write_text("identity_a,identity_b,contact,source\nA,B,0,test\n")
    evidence, contacts = converter_module.aggregate_pair_evidence(
        ["A", "B"], embryos, overrides_path=override
    )
    assert evidence.loc[0, "contact"] == 1
    assert contacts.loc[0, "contact"] == 1
    assert contacts.loc[0, "source"] == "cshaper_frames_majority"


def test_registered_frame_directory_is_not_rewritten(real_conversion):
    _result, _output_root, before, after = real_conversion
    assert after == before


def test_stage_specs_route_outputs_by_output_root(converter_module, tmp_path):
    repo_root = Path(__file__).parents[1]
    default_specs = converter_module._stage_specs(repo_root)
    custom_specs = converter_module._stage_specs(repo_root, output_root=tmp_path)
    assert [spec["output_dir"] for spec in default_specs] == [
        repo_root / "data/reference/derived_cshaper_frames/tintori16",
        repo_root / "data/reference/derived_cshaper_frames/stage15",
        repo_root / "data/reference/derived_cshaper_frames/stage28",
        repo_root / "data/reference/derived_cshaper_frames/stage51",
    ]
    assert [spec["output_dir"] for spec in custom_specs] == [
        tmp_path / "tintori16",
        tmp_path / "stage15",
        tmp_path / "stage28",
        tmp_path / "stage51",
    ]


def test_real_data_matches_registered_scale_and_sheet4(real_conversion, tmp_path):
    repo_root = Path(__file__).parents[1]
    result, output_root, _before, _after = real_conversion
    m6_path = repo_root / "examples/c_elegans/pseudo_ambiguity.py"
    m6_spec = importlib.util.spec_from_file_location("pseudo_ambiguity_for_m8_test", m6_path)
    assert m6_spec is not None and m6_spec.loader is not None
    m6 = importlib.util.module_from_spec(m6_spec)
    m6_spec.loader.exec_module(m6)
    expected = {
        "Tintori 16": (8, 28, 12, 9, (4, 6), 192),
        "Cole-Yanai 15": (7, 21, 6, 3, (1, 6), 90),
        "Cole-Yanai 28": (12, 66, 17, 12, (9, 30), 833),
        "Cole-Yanai 51": (25, 300, 61, 45, (46, 196), 14579),
    }
    for name, values in expected.items():
        counts = result["stages"][name]["counts"]
        assert tuple(counts[key] for key in ("fine_identities", "labelled_pairs", "contact_one", "sister_triples")) == values[:4]
        assert tuple(counts["min_training"]) == values[4]
        assert counts["n1_times_n0"] == values[5]
    assert result["tintori16_counts"] == {"all_pairs": 120, "labelled_pairs": 104, "contact_one": 46}
    assert result["m4_pairs"] == {
        "ABala--MSa": {"m": 17, "k": 6, "contact": 0},
        "ABara--Ca": {"m": 17, "k": 4, "contact": 0},
    }
    assert result["sheet4_comparison"]["recomputed_pairs"] == 572
    assert result["sheet4_comparison"]["sheet4_pairs"] == 479
    assert result["sheet4_comparison"]["intersection"] == 198
    for stage_name, directory in {
        "Tintori 16": repo_root / "data/reference/derived_cshaper_frames/tintori16",
        "Cole-Yanai 15": repo_root / "data/reference/derived_cshaper_frames/stage15",
        "Cole-Yanai 28": repo_root / "data/reference/derived_cshaper_frames/stage28",
        "Cole-Yanai 51": repo_root / "data/reference/derived_cshaper_frames/stage51",
    }.items():
        output_directory = output_root / ("tintori16" if stage_name == "Tintori 16" else f"stage{stage_name.rsplit(' ', 1)[1]}")
        for filename in ("contacts.csv", "contact_evidence.csv"):
            assert (output_directory / filename).read_bytes() == (directory / filename).read_bytes()
        frame = pd.read_csv(output_directory / "contacts.csv")
        assert frame.columns.tolist() == ["identity_a", "identity_b", "contact", "source"]
        assert set(frame["source"]) == {"cshaper_frames_majority"}
        assert len(frame) == len(result["stages"][stage_name]["contacts"])
        dataset, stage = ("Tintori 16", 16) if stage_name == "Tintori 16" else ("Cole-Yanai", int(stage_name.rsplit(" ", 1)[1]))
        old_directory = repo_root / "data/reference/derived" if stage_name == "Tintori 16" else repo_root / f"data/reference/derived_cole_yanai/stage{stage}"
        load_directory = tmp_path / stage_name.replace(" ", "_")
        load_directory.mkdir()
        for name in ("cells.csv", "expression.csv", "lr_pairs.csv"):
            shutil.copy2(old_directory / name, load_directory / name)
        shutil.copy2(output_directory / "contacts.csv", load_directory / "contacts.csv")
        loaded = m6._load_stage_dataset(dataset, stage, load_directory)[3]
        assert loaded.equals(frame)


def test_real_data_invariants_are_locked(real_conversion):
    result, _output_root, _before, _after = real_conversion
    assert result["invariants"]["frame_counts"] == {"04": 150, "05": 170, "06": 210, "07": 165, "08": 160, "09": 160, "10": 160, "11": 170, "12": 165, "13": 150, "14": 155, "15": 170, "16": 160, "17": 160, "18": 160, "19": 160, "20": 170}
    assert result["invariants"]["surface_volume_nonempty_mismatches"] == 0
    assert result["invariants"]["positive_contact_absence"] == 0
    assert result["invariants"]["duplicate_unordered_pairs"] == 0
    assert result["invariants"]["all_zero_or_empty_columns"] == {"06": 838}
    assert result["invariants"]["sample04_zero_absent_cells"] == 161942
    assert result["invariants"]["fine_pair_m_values"] == [17]
    assert result["invariants"]["old_zero_pairs_with_any_contact"] == 0


def test_specific_embryo_effective_contacts_are_locked(real_conversion):
    result, _output_root, _before, _after = real_conversion
    checks = result["specific_checks"]
    assert checks["C--ABar_not_effective"] == ["04", "17"]
    assert checks["ABplpppp--MSappp_not_effective"] == ["13", "14"]
