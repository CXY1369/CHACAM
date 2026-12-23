from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from examples.ciona import convert_ilsley2020 as intake


SENTINEL = "synthetic-unvalidated-sentinel"
KEYS = [(embryo, label) for embryo in range(1, 5) for label in intake.IDENTITIES]
E5_KEYS = [(5, label) for label in intake.IDENTITIES]
SHUFFLED_IDENTITY_INDICES = (
    (1, 5, 2, 7, 0, 4, 3, 6),
    (5, 1, 6, 3, 0, 4, 2, 7),
    (3, 6, 0, 1, 2, 7, 5, 4),
    (1, 4, 5, 2, 0, 6, 7, 3),
)


def _metadata(platform, key):
    embryo, label = key
    source = f"source-{embryo}-{label}"
    assay = f"{intake.PLATFORM_PREFIXES[platform]}assay-{embryo}-{label}"
    stem = assay if key == KEYS[4] else f"{platform}-stem-{embryo}-{label}"
    return (source, assay, f"{platform}-run-{embryo}-{label}", stem)


def _write_manifest(input_dir):
    contents = "".join(
        f"{hashlib.sha256((input_dir / name).read_bytes()).hexdigest()}  {name}\n"
        for name in intake.SOURCE_FILES
    )
    (input_dir / "SHA256SUMS").write_text(contents)


def _write_counts(input_dir, platform, columns, genes):
    # Each column pairs its header alias with a source's key for synthetic counts.
    path = input_dir / intake.PLATFORM_FILES[platform]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow((SENTINEL, *(name for name, _ in columns)))
        for gene, values in genes:
            writer.writerow((gene, *(values(key) for _, key in columns)))


def _depositor(key):
    embryo, label = key
    return f"Em{embryo}_{label}"


def _default_columns(platform):
    columns = [(_metadata(platform, key)[index % 4], key) for index, key in enumerate(KEYS)]
    return columns if platform == "hiseq" else list(reversed(columns))


def _source_value(key):
    embryo, label = key
    return (embryo - 1) * len(intake.IDENTITIES) + intake.IDENTITIES.index(label) + 1


def _default_genes():
    return [
        ("Gene-1", _source_value),
        ("gene_unsafe", lambda key: 0),
        ("CIG-00001", lambda key: 3),
        ("gene#also-unsafe", lambda key: 0),
        *[(name, lambda key: 9999) for name in sorted(intake.HTSEQ_COUNTERS)],
        ("ERCC-00021", lambda key: 9999),
    ]


@pytest.fixture
def inputs(tmp_path):
    input_dir = tmp_path / "synthetic-input"
    input_dir.mkdir()
    with (input_dir / intake.SDRF).open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(intake.SDRF_FIELDS)
        for platform, filename in intake.PLATFORM_FILES.items():
            keys = KEYS if platform == "hiseq" else KEYS + E5_KEYS
            for embryo, label in reversed(keys):
                source, assay, run, stem = _metadata(platform, (embryo, label))
                for mate in (2, 1):
                    link = filename if embryo < 5 else "  "
                    writer.writerow((source, assay, run, f"{stem}_{mate}.fastq.gz", embryo, label, link))
    (input_dir / intake.SOURCE_FILES[-1]).write_text("Synthetic IDF\n")
    for platform in intake.PLATFORM_FILES:
        _write_counts(input_dir, platform, _default_columns(platform), _default_genes())
    _write_manifest(input_dir)
    return input_dir, tmp_path / "synthetic-output"


def _run(inputs):
    source, output = inputs
    return intake.main(["--input-dir", str(source), "--output-dir", str(output)])


def _read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _assert_stop(inputs, capfd, code):
    assert _run(inputs) == 1
    assert capfd.readouterr() == ("", code.value + "\n")
    output = inputs[1]
    assert not output.exists()
    assert not output.with_name(f".{output.name}-incomplete").exists()


def test_guarded_stream_cannot_read_body():
    class HeaderGuard:
        def __init__(self):
            self.header = b"name\tSourceA\tSourceB\r\n"
            self.offset = 0

        def read(self, size):
            assert size >= 0
            end = self.offset + size
            assert end <= len(self.header), "read attempted after first newline"
            result = self.header[self.offset:end]
            self.offset = end
            return result

    stream = HeaderGuard()
    assert intake.read_header_line(stream) == stream.header
    assert stream.offset == len(stream.header)


def test_cli_writes_only_status_and_uses_all_identifier_kinds(inputs):
    source, output = inputs
    run = subprocess.run(
        [sys.executable, str(Path(intake.__file__)), "--input-dir", str(source), "--output-dir", str(output)],
        check=True, capture_output=True, text=True,
    )
    assert run.stderr == ""
    assert json.loads(run.stdout) == {"status": "passed"}
    column_map = json.loads((output / "column_map.json").read_text())
    columns = column_map["hiseq"]["columns"]
    assert [col["source_name"] for col in columns[:5]] == [_metadata("hiseq", key)[0] for key in KEYS[:5]]
    assert [col["identifier_kinds"] for col in columns[:5]] == [
        ["source_name"],
        ["assay_name"],
        ["ena_run"],
        ["submitted_stem"],
        ["source_name"],
    ]
    shared_alias = _metadata("hiseq", KEYS[4])[1]
    _write_counts(
        source, "hiseq", [(shared_alias, KEYS[4]) if key == KEYS[4] else (name, key)
                           for name, key in _default_columns("hiseq")], _default_genes()
    )
    _write_manifest(source)
    second = output.with_name("second-output")
    assert _run((source, second)) == 0
    second_map = json.loads((second / "column_map.json").read_text())
    assert second_map["hiseq"]["columns"][4]["identifier_kinds"] == ["assay_name", "submitted_stem"]
    for result in (output, second):
        for path in result.glob("**/*"):
            if path.is_file():
                assert SENTINEL not in path.read_text()
    assert column_map["hiseq"]["gene_header_sha256"] == hashlib.sha256(SENTINEL.encode()).hexdigest()


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("unmatched", intake.StopCode.HEADER_UNMATCHED),
        ("case", intake.StopCode.HEADER_UNMATCHED),
        ("space", intake.StopCode.HEADER_UNMATCHED),
        ("duplicate", intake.StopCode.HEADER_DUPLICATE),
        ("cross_platform", intake.StopCode.HEADER_UNMATCHED),
        ("positional", intake.StopCode.HEADER_UNMATCHED),
        ("missing", intake.StopCode.HEADER_COVERAGE),
        ("long", intake.StopCode.HEADER_BOUND),
        ("depositor_embryo", intake.StopCode.HEADER_UNMATCHED),
        ("depositor_identity", intake.StopCode.HEADER_UNMATCHED),
        ("depositor_case", intake.StopCode.HEADER_UNMATCHED),
        ("depositor_and_source", intake.StopCode.HEADER_DUPLICATE),
    ],
)
def test_invalid_headers_fail_closed(inputs, capfd, case, code):
    input_dir, _ = inputs
    columns = _default_columns("hiseq")
    key = KEYS[0]
    replacements = {
        "unmatched": SENTINEL,
        "case": columns[0][0].upper(),
        "space": " " + columns[0][0],
        "duplicate": _metadata("hiseq", KEYS[1])[0],
        "cross_platform": _metadata("miseq", key)[1],
        "positional": "0",
        "long": "x" * intake.HEADER_BYTE_LIMIT,
        "depositor_embryo": "Em9_A5.1",
        "depositor_identity": "Em1_A5.9",
        "depositor_case": _depositor(key).lower(),
        "depositor_and_source": _depositor(KEYS[1]),
    }
    if case == "missing":
        columns.pop(0)
    else:
        columns[0] = (replacements[case], key)
    _write_counts(input_dir, "hiseq", columns, _default_genes())
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, code)


@pytest.mark.parametrize("e5", [False, True])
def test_alias_of_two_distinct_sources_stops(inputs, capfd, e5):
    input_dir, _ = inputs
    path = input_dir / intake.SDRF
    platform = "miseq" if e5 else "hiseq"
    first_key = KEYS[1]
    first_source_alias = _metadata(platform, first_key)[0]
    second_key = E5_KEYS[0] if e5 else KEYS[0]
    run_to_replace = _metadata(platform, second_key)[2]
    path.write_text(path.read_text().replace(run_to_replace, first_source_alias))
    columns = _default_columns(platform)
    columns = [(first_source_alias if key == first_key else name, key) for name, key in columns]
    _write_counts(input_dir, platform, columns, _default_genes())
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, intake.StopCode.HEADER_AMBIGUOUS)


@pytest.mark.parametrize("case", ["run", "stem", "mate", "source", "individual", "label", "platform_link"])
def test_sdrf_requires_consistent_mate_rows_and_platform_link(inputs, capfd, case):
    input_dir, _ = inputs
    path = input_dir / intake.SDRF
    header, first_mate, *other_rows = path.read_text().splitlines()
    source, assay, run, submitted, individual, label, filename = first_mate.split("\t")
    replacement = {
        "run": first_mate.replace(run, SENTINEL),
        "stem": first_mate.replace(submitted, f"{SENTINEL}_2.fastq.gz"),
        "mate": first_mate.replace("_2.fastq.gz", "_1.fastq.gz"),
        "source": first_mate.replace(source, SENTINEL),
        "individual": "\t".join((source, assay, run, submitted, "1", label, filename)),
        "label": "\t".join((source, assay, run, submitted, individual, intake.IDENTITIES[0], filename)),
        "platform_link": first_mate.replace(filename, intake.PLATFORM_FILES["miseq"]),
    }
    path.write_text("\n".join((header, replacement[case], *other_rows)) + "\n")
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, intake.StopCode.SDRF)


@pytest.mark.parametrize("identifier", range(5))
def test_verified_miseq_e5_is_only_for_dropping(inputs, capfd, identifier):
    input_dir, output = inputs
    key = E5_KEYS[0]
    alias = _depositor(key) if identifier == 4 else _metadata("miseq", key)[identifier]
    columns = _default_columns("miseq") + [(alias, key)]
    _write_counts(input_dir, "miseq", columns, _default_genes())
    _write_manifest(input_dir)
    assert _run(inputs) == 0
    assert capfd.readouterr() == ('{"status":"passed"}\n', "")
    cells = _read_csv(output / "miseq" / "cells.csv")
    assert len(cells) == 32
    assert {row["sample_id"] for row in cells} == {"E1", "E2", "E3", "E4"}
    column_map = json.loads((output / "column_map.json").read_text())
    dropped, = [col for col in column_map["miseq"]["columns"] if col["dropped"]]
    assert dropped["source_name"] == _metadata("miseq", key)[0]
    assert dropped["sample_id"] == "E5"


def test_e5_depositor_label_in_hiseq_stops(inputs, capfd):
    input_dir, _ = inputs
    columns = _default_columns("hiseq") + [(_depositor(E5_KEYS[0]), E5_KEYS[0])]
    _write_counts(input_dir, "hiseq", columns, _default_genes())
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, intake.StopCode.HEADER_E5_HISEQ)


def test_depositor_label_equal_to_another_sources_alias_stops(inputs, capfd):
    input_dir, _ = inputs
    path = input_dir / intake.SDRF
    run_to_replace = _metadata("hiseq", KEYS[1])[2]
    path.write_text(path.read_text().replace(run_to_replace, _depositor(KEYS[0])))
    columns = [(_depositor(KEYS[0]), KEYS[0]) if key == KEYS[0] else (name, key)
               for name, key in _default_columns("hiseq")]
    _write_counts(input_dir, "hiseq", columns, _default_genes())
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, intake.StopCode.HEADER_AMBIGUOUS)


def test_depositor_labels_with_empty_first_field_map_exactly(inputs, capfd):
    input_dir, output = inputs
    for platform in intake.PLATFORM_FILES:
        keys = KEYS if platform == "hiseq" else list(reversed(KEYS))
        path = input_dir / intake.PLATFORM_FILES[platform]
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(("", *(_depositor(key) for key in keys)))
            for gene, values in _default_genes():
                writer.writerow((gene, *(values(key) for key in keys)))
    _write_manifest(input_dir)
    assert _run(inputs) == 0
    assert capfd.readouterr() == ('{"status":"passed"}\n', "")
    column_map = json.loads((output / "column_map.json").read_text())
    for platform in intake.PLATFORM_FILES:
        keys = KEYS if platform == "hiseq" else list(reversed(KEYS))
        columns = column_map[platform]["columns"]
        assert [col["header"] for col in columns] == [_depositor(key) for key in keys]
        assert [col["source_name"] for col in columns] == [_metadata(platform, key)[0] for key in keys]
        assert all(col["identifier_kinds"] == ["depositor_label"] for col in columns)
        assert column_map[platform]["gene_header_sha256"] == hashlib.sha256(b"").hexdigest()
    expected = [intake.IDENTITIES[index] for indices in SHUFFLED_IDENTITY_INDICES for index in indices]
    for platform in intake.PLATFORM_FILES:
        assert [row["label"] for row in _read_csv(output / platform / "cells.csv")] == expected


@pytest.mark.parametrize("duplicate", [False, True])
def test_e5_in_hiseq_or_duplicate_miseq_alias_stops(inputs, capfd, duplicate):
    input_dir, _ = inputs
    key = E5_KEYS[0]
    source, _, run, _ = _metadata("miseq", key)
    platform = "miseq" if duplicate else "hiseq"
    columns = _default_columns(platform) + [(source, key)]
    if duplicate:
        columns.append((run, key))
    _write_counts(input_dir, platform, columns, _default_genes())
    _write_manifest(input_dir)
    code = intake.StopCode.HEADER_DUPLICATE if duplicate else intake.StopCode.HEADER_E5_HISEQ
    _assert_stop(inputs, capfd, code)


@pytest.mark.parametrize(
    ("suffix", "code"),
    [
        (f"{SENTINEL}\t1\n", intake.StopCode.ROW_WIDTH),
        (SENTINEL + "\t1" * 33 + "\n", intake.StopCode.ROW_WIDTH),
        ("bad_record\t" + SENTINEL + "\t1" * 31 + "\n", intake.StopCode.COUNT),
        ("bad_record\t-1" + "\t1" * 31 + "\n", intake.StopCode.COUNT),
        ("bad_record\tnan" + "\t1" * 31 + "\n", intake.StopCode.COUNT),
        ("bad_record\t1.5" + "\t1" * 31 + "\n", intake.StopCode.COUNT),
        ("__unknown" + "\t0" * 32 + "\n", intake.StopCode.ROW_TYPE),
        ("ERCC-0002" + "\t0" * 32 + "\n", intake.StopCode.ROW_TYPE),
        ("ERCC-specific" + "\t0" * 32 + "\n", intake.StopCode.ROW_TYPE),
        ("Gene-1" + "\t0" * 32 + "\n", intake.StopCode.GENE_ID),
        ("__no_feature" + "\t0" * 32 + "\n", intake.StopCode.GENE_ID),
        ("\t0" * 32 + "\n", intake.StopCode.GENE_ID),
    ],
)
def test_malformed_body_stops_after_first_platform_without_leaks(inputs, capfd, suffix, code):
    input_dir, _ = inputs
    path = input_dir / intake.PLATFORM_FILES["miseq"]
    with path.open("a") as handle:
        handle.write(suffix)
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, code)


def test_unexpected_exception_cleans_staging_and_suppresses_channels(inputs, capfd, caplog, monkeypatch):
    convert = intake._convert_platform

    def fail_after_first_platform(input_path, stage, platform, *args):
        if platform == "hiseq":
            return convert(input_path, stage, platform, *args)
        assert (stage / "hiseq" / "counts.csv").is_file()
        print(SENTINEL)
        print(SENTINEL, file=sys.stderr)
        warnings.warn(SENTINEL, RuntimeWarning)
        logging.getLogger(__name__).warning(SENTINEL)
        os.write(1, SENTINEL.encode())
        os.write(2, SENTINEL.encode())
        # libc can buffer stdout until after Python has caught the exception.
        ctypes.CDLL(None).printf(SENTINEL.encode())
        raise RuntimeError(SENTINEL)

    monkeypatch.setattr(intake, "_convert_platform", fail_after_first_platform)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        _assert_stop(inputs, capfd, intake.StopCode.UNEXPECTED)
    assert SENTINEL not in caplog.text


def test_rechecks_input_hashes_before_publishing(inputs, capfd, monkeypatch):
    convert = intake._convert_platform

    def mutate_after_read(path, stage, platform, *args):
        convert(path, stage, platform, *args)
        if platform == "miseq":
            with path.open("a") as handle:
                handle.write("changed after conversion")

    monkeypatch.setattr(intake, "_convert_platform", mutate_after_read)
    _assert_stop(inputs, capfd, intake.StopCode.INPUT_HASH)


@pytest.mark.parametrize("only_removed", [True, False])
def test_requires_at_least_one_gene_and_positive_retained_totals(inputs, capfd, only_removed):
    input_dir, _ = inputs
    genes = [("no_feature", lambda key: 10), ("ERCC-00001", lambda key: 20)]
    if not only_removed:
        genes.append(("Gene-1", lambda key: int(key != KEYS[3])))
    _write_counts(input_dir, "hiseq", _default_columns("hiseq"), genes)
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, intake.StopCode.NO_GENES if only_removed else intake.StopCode.CELL_TOTAL)


def test_validation_checks_values_even_in_removed_rows_and_dropped_columns(inputs, capfd):
    input_dir, _ = inputs
    key = E5_KEYS[0]
    columns = _default_columns("miseq") + [(_metadata("miseq", key)[0], key)]
    genes = [("Gene-1", lambda cell: 1), ("no_feature", lambda cell: SENTINEL if cell == key else 0)]
    _write_counts(input_dir, "miseq", columns, genes)
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, intake.StopCode.COUNT)


def test_gene_mapping_orientations_cpm_and_shuffled_key_alignment(inputs, capfd):
    input_dir, output = inputs
    assert _run(inputs) == 0
    assert capfd.readouterr() == ('{"status":"passed"}\n', "")
    shuffled = [
        (embryo, intake.IDENTITIES[index])
        for embryo, indices in enumerate(SHUFFLED_IDENTITY_INDICES, start=1)
        for index in indices
    ]
    opaque_ids = [f"C{index:02d}" for index in range(1, 33)]
    expression_rows = {}
    counts_rows = {}
    for platform in intake.PLATFORM_FILES:
        root = output / platform
        crosswalk = _read_csv(output / "crosswalk.csv")
        assert [row["cell_id"] for row in crosswalk] == opaque_ids
        assert [row["source_name"] for row in crosswalk] == [_metadata(platform, key)[0] for key in shuffled]
        aliases = {key: alias for alias, key in _default_columns(platform)}
        assert [row[f"{platform}_column"] for row in crosswalk] == [aliases[key] for key in shuffled]
        assert [row["sample_id"] for row in crosswalk] == [f"E{embryo}" for embryo, _ in shuffled]

        cells = _read_csv(root / "cells.csv")
        assert tuple(cells[0]) == intake.CELLS_FIELDS
        assert [row["cell_id"] for row in cells] == opaque_ids
        assert [row["sample_id"] for row in cells] == [f"E{embryo}" for embryo, _ in shuffled]
        assert [row["label"] for row in cells] == [label for _, label in shuffled]
        assert all(row["s4_state"] == row["label"] and row["label_kind"] == "fine" for row in cells)
        assert {row["platform"] for row in cells} == {platform}
        assert _read_csv(root / "gene_ids.csv") == [
            {"original_gene_id": "gene_unsafe", "gene_id": "CIG-00002"},
            {"original_gene_id": "gene#also-unsafe", "gene_id": "CIG-00003"},
        ]

        counts = _read_csv(root / "counts.csv")
        counts_rows[platform] = counts
        assert tuple(counts[0]) == ("gene_id", *opaque_ids)
        safe_ids = ["Gene-1", "CIG-00002", "CIG-00001", "CIG-00003"]
        assert [row["gene_id"] for row in counts] == safe_ids
        for cell_id, key in zip(opaque_ids, shuffled):
            expected = _source_value(key)
            assert [row[cell_id] for row in counts] == [str(expected), "0", "3", "0"]

        expression = _read_csv(root / "expression.csv")
        expression_rows[platform] = expression
        assert tuple(expression[0]) == ("cell_id", *safe_ids)
        assert [row["cell_id"] for row in expression] == opaque_ids
        assert [expression[0][gene] for gene in safe_ids] == [
            repr(math.log1p(400_000)), "0.0", repr(math.log1p(600_000)), "0.0"
        ]
        for row, key in zip(expression, shuffled):
            count = _source_value(key)
            assert [row[gene] for gene in safe_ids] == [
                repr(math.log1p(1_000_000.0 * (count / (count + 3)))),
                "0.0",
                repr(math.log1p(1_000_000.0 * (3 / (count + 3)))),
                "0.0",
            ]
    assert counts_rows["hiseq"] == counts_rows["miseq"]
    assert expression_rows["hiseq"] == expression_rows["miseq"]
    rerun = output.with_name("synthetic-rerun")
    assert _run((input_dir, rerun)) == 0
    assert (rerun / "SHA256SUMS").read_bytes() == (output / "SHA256SUMS").read_bytes()


def test_registered_order_ignores_hiseq_column_order(inputs, capfd):
    input_dir, output = inputs
    _write_counts(input_dir, "hiseq", list(reversed(_default_columns("hiseq"))), _default_genes())
    _write_manifest(input_dir)
    assert _run(inputs) == 0
    assert capfd.readouterr() == ('{"status":"passed"}\n', "")
    expected = [
        intake.IDENTITIES[index] for indices in SHUFFLED_IDENTITY_INDICES for index in indices
    ]
    for platform in intake.PLATFORM_FILES:
        assert [row["label"] for row in _read_csv(output / platform / "cells.csv")] == expected


def test_conversion_report_schema_and_external_manifest(inputs, capfd):
    input_dir, output = inputs
    assert _run(inputs) == 0
    capfd.readouterr()
    manifest = dict(
        (name, digest)
        for digest, name in (
            line.split("  ") for line in (output / "SHA256SUMS").read_text().splitlines()
        )
    )
    assert set(manifest) == {
        "column_map.json", "crosswalk.csv",
        *(f"{platform}/{name}" for platform in intake.PLATFORM_FILES for name in (
            "cells.csv", "counts.csv", "expression.csv", "gene_ids.csv", "conversion_report.json"
        )),
    }
    for name, digest in manifest.items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    column_maps = json.loads((output / "column_map.json").read_text())
    for platform in intake.PLATFORM_FILES:
        report = json.loads((output / platform / "conversion_report.json").read_text())
        assert set(report) == {
            "input_hashes", "output_hashes", "column_map", "checks", "rows_removed", "genes_kept", "ids_mapped",
            "gene_ids_quoted",
        }
        assert set(report["input_hashes"]) == {*intake.SOURCE_FILES, "SHA256SUMS"}
        for name, digest in report["input_hashes"].items():
            assert hashlib.sha256((input_dir / name).read_bytes()).hexdigest() == digest
        assert set(report["output_hashes"]) == {
            "column_map.json", "crosswalk.csv",
            *(f"{platform}/{name}" for name in ("cells.csv", "counts.csv", "expression.csv", "gene_ids.csv")),
        }
        for name, digest in report["output_hashes"].items():
            assert digest == manifest[name]
        assert report["column_map"] == column_maps[platform]
        assert all(value is True for value in report["checks"].values())
        assert report["rows_removed"] == {"htseq_counters": 10, "ercc": 1}
        assert report["genes_kept"] == 4
        assert report["ids_mapped"] == 2
        assert report["gene_ids_quoted"] is False


def test_manifest_hashes_verified_before_header_mapping(inputs, capfd):
    input_dir, _ = inputs
    (input_dir / intake.PLATFORM_FILES["hiseq"]).write_text(SENTINEL)
    _assert_stop(inputs, capfd, intake.StopCode.INPUT_HASH)


@pytest.mark.parametrize("existing_stage", [False, True])
def test_existing_output_or_partial_path_is_protected(inputs, capfd, existing_stage):
    _, output = inputs
    occupied = output.with_name(f".{output.name}-incomplete") if existing_stage else output
    occupied.symlink_to("missing")
    assert _run(inputs) == 1
    assert capfd.readouterr() == ("", intake.StopCode.OUTPUT_EXISTS.value + "\n")
    assert occupied.readlink() == Path("missing")


# Amendment 2: quoted gene ids. Synthetic first fields are written as literal TSV bytes.


def _quote_first_fields(input_dir, platform):
    path = input_dir / intake.PLATFORM_FILES[platform]
    header, *body = path.read_bytes().split(b"\n")
    rows = [b'"' + line.split(b"\t", 1)[0] + b'"\t' + line.split(b"\t", 1)[1] if line else line for line in body]
    path.write_bytes(b"\n".join((header, *rows)))


def _append_raw_row(input_dir, platform, first_field):
    path = input_dir / intake.PLATFORM_FILES[platform]
    path.write_bytes(path.read_bytes() + first_field.encode() + b"\t1" * 32 + b"\n")


def test_quoted_and_unquoted_platforms_give_identical_outputs(inputs, capfd):
    input_dir, output = inputs
    assert _run(inputs) == 0
    _quote_first_fields(input_dir, "hiseq")
    _write_manifest(input_dir)
    quoted_output = output.with_name("quoted-output")
    assert _run((input_dir, quoted_output)) == 0
    assert capfd.readouterr() == ('{"status":"passed"}\n' * 2, "")
    for platform in intake.PLATFORM_FILES:
        for name in ("cells.csv", "counts.csv", "expression.csv", "gene_ids.csv"):
            assert (quoted_output / platform / name).read_bytes() == (output / platform / name).read_bytes()
        before = json.loads((output / platform / "conversion_report.json").read_text())
        after = json.loads((quoted_output / platform / "conversion_report.json").read_text())
        assert before["gene_ids_quoted"] is False
        assert after["gene_ids_quoted"] is (platform == "hiseq")
        for key in ("rows_removed", "genes_kept", "ids_mapped", "checks"):
            assert after[key] == before[key]
    assert _read_csv(quoted_output / "hiseq" / "gene_ids.csv")[0]["original_gene_id"] == "gene_unsafe"
    assert (quoted_output / "hiseq" / "counts.csv").read_text().splitlines()[1].startswith("Gene-1,")


@pytest.mark.parametrize(
    ("genes", "code"),
    [
        ([("Gene-1", lambda key: 1), ("ERCC-00001", lambda key: "x")], intake.StopCode.COUNT),
        ([("Gene-1", lambda key: 0), ("ERCC-00001", lambda key: 5), ("no_feature", lambda key: 5)],
         intake.StopCode.CELL_TOTAL),
    ],
)
def test_quoted_removed_rows_are_still_validated(inputs, capfd, genes, code):
    input_dir, _ = inputs
    for platform in intake.PLATFORM_FILES:
        _write_counts(input_dir, platform, _default_columns(platform), genes)
        _quote_first_fields(input_dir, platform)
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, code)


@pytest.mark.parametrize(
    "first_field",
    ['"ERCC-00002', 'ERCC-00002"', '"', '""', '""ERCC-00002""', '"a"b"', 'a"b', '"Gene-2"', '""Gene-2""'],
)
def test_stray_or_mixed_quotes_in_unquoted_file_stop(inputs, capfd, first_field):
    input_dir, _ = inputs
    _append_raw_row(input_dir, "hiseq", first_field)
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, intake.StopCode.GENE_ID)


@pytest.mark.parametrize(
    ("first_field", "code"),
    [
        ("Gene-2", intake.StopCode.GENE_ID),
        ('"Gene-1"', intake.StopCode.GENE_ID),
        ('"ERCC-0002"', intake.StopCode.ROW_TYPE),
        ('"__unknown"', intake.StopCode.ROW_TYPE),
        ('"ERCC-00002', intake.StopCode.GENE_ID),
    ],
)
def test_quoted_file_rejects_mixed_duplicate_and_reserved_ids(inputs, capfd, first_field, code):
    input_dir, _ = inputs
    _quote_first_fields(input_dir, "hiseq")
    _append_raw_row(input_dir, "hiseq", first_field)
    _write_manifest(input_dir)
    _assert_stop(inputs, capfd, code)

