"""Validate and convert the registered E-MTAB-6117 inputs without previewing counts."""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import warnings
from collections import defaultdict
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import BinaryIO


IDENTITIES = ("A5.1", "A5.2", "a5.3", "a5.4", "B5.1", "B5.2", "b5.3", "b5.4")
ORDER_SEED = 20261220
PLATFORM_FILES = {"hiseq": "HiSeqCountData.tsv", "miseq": "MiSeqCountData.tsv"}
SDRF = "E-MTAB-6117.sdrf.txt"
SOURCE_FILES = (*PLATFORM_FILES.values(), SDRF, "E-MTAB-6117.idf.txt")
REFERENCE = Path(__file__).resolve().parents[2] / "data" / "reference"
HEADER_BYTE_LIMIT = 16_384
PLATFORM_PREFIXES = {"hiseq": "HiSeq_", "miseq": "MiSeq_"}
SDRF_FIELDS = (
    "Source Name",
    "Assay Name",
    "Comment[ENA_RUN]",
    "Comment[SUBMITTED_FILE_NAME]",
    "Factor Value[individual]",
    "Factor Value[single cell identifier]",
    "Derived Array Data File",
)
EXPECTED_CELLS = {(embryo, label) for embryo in range(1, 5) for label in IDENTITIES}
HTSEQ_LEGACY_COUNTERS = {"no_feature", "ambiguous", "too_low_aQual", "not_aligned", "alignment_not_unique"}
HTSEQ_COUNTERS = HTSEQ_LEGACY_COUNTERS | {f"__{name}" for name in HTSEQ_LEGACY_COUNTERS}
# Amendment 2: a body-row gene field is either unquoted or wrapped in exactly one pair of quotes.
UNQUOTED_GENE = re.compile(r'[^"]+')
QUOTED_GENE = re.compile(r'"[^"]+"')
CELLS_FIELDS = ("cell_id", "sample_id", "label", "label_kind", "s4_state", "platform")
CROSSWALK_FIELDS = ("cell_id", "source_name", "sample_id", "hiseq_column", "miseq_column")


class StopCode(Enum):
    ARGUMENTS = "INTAKE_ARGUMENTS"
    HASH_MANIFEST = "INTAKE_HASH_MANIFEST"
    INPUT_HASH = "INTAKE_INPUT_HASH"
    SDRF = "INTAKE_SDRF"
    HEADER_BOUND = "INTAKE_HEADER_BOUND"
    HEADER_FORMAT = "INTAKE_HEADER_FORMAT"
    HEADER_UNMATCHED = "INTAKE_HEADER_UNMATCHED"
    HEADER_AMBIGUOUS = "INTAKE_HEADER_AMBIGUOUS"
    HEADER_DUPLICATE = "INTAKE_HEADER_DUPLICATE"
    HEADER_E5_HISEQ = "INTAKE_HEADER_E5_HISEQ"
    HEADER_COVERAGE = "INTAKE_HEADER_COVERAGE"
    HEADER_CHANGED = "INTAKE_HEADER_CHANGED"
    ROW_WIDTH = "INTAKE_ROW_WIDTH"
    GENE_ID = "INTAKE_GENE_ID"
    COUNT = "INTAKE_COUNT"
    ROW_TYPE = "INTAKE_ROW_TYPE"
    NO_GENES = "INTAKE_NO_GENES"
    CELL_TOTAL = "INTAKE_CELL_TOTAL"
    OUTPUT_EXISTS = "INTAKE_OUTPUT_EXISTS"
    UNEXPECTED = "INTAKE_UNEXPECTED"


class IntakeError(Exception):
    def __init__(self, code: StopCode):
        self.code = code
        super().__init__(code.value)


@dataclass(frozen=True)
class Source:
    name: str
    embryo: int
    label: str


@dataclass(frozen=True)
class Assay:
    source: Source
    platform: str
    name: str
    run: str
    submitted_stem: str


@dataclass(frozen=True)
class Column:
    index: int
    header: str
    source: Source
    identifier_kinds: tuple[str, ...]


@dataclass(frozen=True)
class ColumnMap:
    gene_header_sha256: str
    columns: tuple[Column, ...]

    def metadata(self) -> dict:
        return {
            "gene_header_sha256": self.gene_header_sha256,
            "columns": [
                {
                    "index": col.index,
                    "header": col.header,
                    "source_name": col.source.name,
                    "sample_id": f"E{col.source.embryo}",
                    "identifier_kinds": list(col.identifier_kinds),
                    "dropped": col.source.embryo == 5,
                }
                for col in self.columns
            ],
        }


@contextmanager
def quiet_output():
    """Suppress Python and file-descriptor output during non-interactive intake."""

    with open(os.devnull, "w") as sink, ExitStack() as stack:
        for fd, stream in ((1, sys.stdout), (2, sys.stderr)):
            stream.flush()
            saved_fd = os.dup(fd)
            stack.callback(os.close, saved_fd)
            stack.callback(os.dup2, saved_fd, fd)
            os.dup2(sink.fileno(), fd)
            stack.callback(stream.flush)
        stack.enter_context(redirect_stdout(sink))
        stack.enter_context(redirect_stderr(sink))
        stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore")
        stack.callback(logging.disable, logging.root.manager.disable)
        logging.disable(sys.maxsize)
        # Native tools can buffer output until after the descriptors are restored.
        stack.callback(ctypes.CDLL(None).fflush, None)
        yield


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_hashes(input_dir: Path) -> dict[str, str]:
    manifest_path = input_dir / "SHA256SUMS"
    expected = {}
    for line in manifest_path.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9A-Fa-f]{64}) [ *](\S+)", line)
        if match is None:
            raise IntakeError(StopCode.HASH_MANIFEST)
        digest, name = match.groups()
        if name not in SOURCE_FILES or name in expected:
            raise IntakeError(StopCode.HASH_MANIFEST)
        expected[name] = digest.lower()
    if set(expected) != set(SOURCE_FILES):
        raise IntakeError(StopCode.HASH_MANIFEST)
    observed = {name: _sha256(input_dir / name) for name in SOURCE_FILES}
    if observed != expected:
        raise IntakeError(StopCode.INPUT_HASH)
    observed["SHA256SUMS"] = _sha256(manifest_path)
    return observed


def _read_sdrf(path: Path) -> dict[str, tuple[Assay, ...]]:
    assay_pairs = {}
    source_by_name = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, delimiter="\t", strict=True)
        header = next(rows, [])
        if any(header.count(field) != 1 for field in SDRF_FIELDS):
            raise IntakeError(StopCode.SDRF)
        indices = [header.index(field) for field in SDRF_FIELDS]
        for row in rows:
            if len(row) != len(header):
                raise IntakeError(StopCode.SDRF)
            source_name, assay_name, run, submitted, individual, label, link = (row[i] for i in indices)
            if individual not in ("1", "2", "3", "4", "5") or label not in IDENTITIES:
                raise IntakeError(StopCode.SDRF)
            source = Source(source_name, int(individual), label)
            mate = re.fullmatch(r"(.+)_([12])\.fastq\.gz", submitted)
            platform = next(
                (name for name, prefix in PLATFORM_PREFIXES.items() if assay_name.startswith(prefix)),
                None,
            )
            if not source_name or not run or mate is None or platform is None:
                raise IntakeError(StopCode.SDRF)
            if source.embryo == 5:
                if platform != "miseq" or link.strip():
                    raise IntakeError(StopCode.SDRF)
            elif link != PLATFORM_FILES[platform]:
                raise IntakeError(StopCode.SDRF)
            if source_by_name.setdefault(source_name, source) != source:
                raise IntakeError(StopCode.SDRF)

            stem, mate_number = mate.groups()
            assay = Assay(source, platform, assay_name, run, stem)
            previous_assay, mates = assay_pairs.setdefault(assay_name, (assay, set()))
            if assay != previous_assay or mate_number in mates:
                raise IntakeError(StopCode.SDRF)
            mates.add(mate_number)

    assays = defaultdict(dict)
    for assay, mates in assay_pairs.values():
        if mates != {"1", "2"} or assay.source.name in assays[assay.platform]:
            raise IntakeError(StopCode.SDRF)
        assays[assay.platform][assay.source.name] = assay
    for platform in PLATFORM_FILES:
        retained = [
            (assay.source.embryo, assay.source.label)
            for assay in assays[platform].values()
            if assay.source.embryo != 5
        ]
        if len(retained) != len(EXPECTED_CELLS) or set(retained) != EXPECTED_CELLS:
            raise IntakeError(StopCode.SDRF)
    retained_names = [
        {name for name, assay in assays[platform].items() if assay.source.embryo != 5}
        for platform in PLATFORM_FILES
    ]
    if retained_names[0] != retained_names[1]:
        raise IntakeError(StopCode.SDRF)
    return {platform: tuple(assays[platform].values()) for platform in PLATFORM_FILES}


def read_header_line(stream: BinaryIO) -> bytes:
    """Return exactly line 1 from an unbuffered stream, including the newline."""

    line = bytearray()
    for _ in range(HEADER_BYTE_LIMIT):
        byte = stream.read(1)
        if not byte:
            break
        line.extend(byte)
        if byte == b"\n":
            return bytes(line)
    raise IntakeError(StopCode.HEADER_BOUND if len(line) == HEADER_BYTE_LIMIT else StopCode.HEADER_FORMAT)


def _split_header(line: bytes) -> tuple[str, tuple[str, ...]]:
    first, *fields = line.removesuffix(b"\n").removesuffix(b"\r").split(b"\t")
    try:
        headers = tuple(field.decode("utf-8") for field in fields)
    except UnicodeDecodeError:
        raise IntakeError(StopCode.HEADER_FORMAT) from None
    return hashlib.sha256(first).hexdigest(), headers


def _alias_index(assays: tuple[Assay, ...]) -> dict[str, dict[Source, list[str]]]:
    index = defaultdict(lambda: defaultdict(list))
    for assay in assays:
        # Amendment 1: the depositor's column label, built from the validated SDRF factor values.
        depositor_label = f"Em{assay.source.embryo}_{assay.source.label}"
        identifiers = (assay.source.name, assay.name, assay.run, assay.submitted_stem, depositor_label)
        kinds = ("source_name", "assay_name", "ena_run", "submitted_stem", "depositor_label")
        for kind, alias in zip(kinds, identifiers, strict=True):
            index[alias][assay.source].append(kind)
    return index


def _map_columns(input_dir: Path, assays: dict[str, tuple[Assay, ...]]) -> dict[str, ColumnMap]:
    maps = {}
    e5_miseq = _alias_index(tuple(assay for assay in assays["miseq"] if assay.source.embryo == 5))
    for platform, filename in PLATFORM_FILES.items():
        with (input_dir / filename).open("rb", buffering=0) as handle:
            gene_hash, headers = _split_header(read_header_line(handle))
        aliases = _alias_index(assays[platform])
        columns = []
        seen = set()
        for index, header in enumerate(headers, start=1):
            if platform == "hiseq" and header in e5_miseq:
                raise IntakeError(StopCode.HEADER_E5_HISEQ)
            candidates = aliases.get(header, {})
            if not candidates:
                raise IntakeError(StopCode.HEADER_UNMATCHED)
            if len(candidates) != 1:
                raise IntakeError(StopCode.HEADER_AMBIGUOUS)
            source, kinds = next(iter(candidates.items()))
            if source in seen:
                raise IntakeError(StopCode.HEADER_DUPLICATE)
            seen.add(source)
            columns.append(Column(index, header, source, tuple(kinds)))
        if {(source.embryo, source.label) for source in seen if source.embryo != 5} != EXPECTED_CELLS:
            raise IntakeError(StopCode.HEADER_COVERAGE)
        maps[platform] = ColumnMap(gene_hash, tuple(columns))
    return maps


def _shuffled_sources(column_map: ColumnMap) -> list[Source]:
    import numpy as np

    by_identity = {(col.source.embryo, col.source.label): col.source for col in column_map.columns}
    by_name = {col.source.name: col.source for col in column_map.columns}
    rng = np.random.default_rng(ORDER_SEED)
    shuffled = []
    for embryo in range(1, 5):
        master = [by_identity[embryo, identity].name for identity in IDENTITIES]
        shuffled.extend(by_name[name] for name in rng.permutation(master))
    return shuffled


def _read_counts(
    path: Path, column_map: ColumnMap, selected: list[Column]
) -> tuple[list[str], list[list[int]], dict[str, int], bool | None]:
    genes = []
    quoted = None
    counts = []
    seen = set()
    removed = {"htseq_counters": 0, "ercc": 0}
    with path.open("rb") as handle:
        header = handle.readline(HEADER_BYTE_LIMIT)
        expected = (column_map.gene_header_sha256, tuple(col.header for col in column_map.columns))
        if not header.endswith(b"\n") or _split_header(header) != expected:
            raise IntakeError(StopCode.HEADER_CHANGED)
        for line in handle:
            fields = line.removesuffix(b"\n").removesuffix(b"\r").split(b"\t")
            if len(fields) != len(column_map.columns) + 1:
                raise IntakeError(StopCode.ROW_WIDTH)
            try:
                field = fields[0].decode("utf-8")
            except UnicodeDecodeError:
                raise IntakeError(StopCode.GENE_ID) from None
            if UNQUOTED_GENE.fullmatch(field):
                row_quoted, gene = False, field
            elif QUOTED_GENE.fullmatch(field):
                row_quoted, gene = True, field[1:-1]
            else:
                raise IntakeError(StopCode.GENE_ID)
            if quoted is None:
                quoted = row_quoted
            elif row_quoted != quoted:
                raise IntakeError(StopCode.GENE_ID)
            if not gene or gene in seen:
                raise IntakeError(StopCode.GENE_ID)
            seen.add(gene)
            if any(not value.isdigit() for value in fields[1:]):
                raise IntakeError(StopCode.COUNT)
            try:
                values = [int(value) for value in fields[1:]]
            except ValueError:
                raise IntakeError(StopCode.COUNT) from None

            if gene in HTSEQ_COUNTERS:
                removed["htseq_counters"] += 1
            elif re.fullmatch(r"ERCC-[0-9]{5}", gene):
                removed["ercc"] += 1
            elif gene.startswith(("__", "ERCC")):
                raise IntakeError(StopCode.ROW_TYPE)
            else:
                genes.append(gene)
                counts.append([values[col.index - 1] for col in selected])

    if not genes:
        raise IntakeError(StopCode.NO_GENES)
    return genes, counts, removed, quoted


def _safe_gene_ids(genes: list[str]) -> tuple[list[str], dict[str, str]]:
    literals = {gene for gene in genes if re.fullmatch(r"[A-Za-z0-9.-]+", gene)}
    mapped = {}
    safe_ids = []
    number = 0
    for gene in genes:
        if gene in literals:
            safe_ids.append(gene)
            continue
        while True:
            number += 1
            safe_id = f"CIG-{number:05d}"
            if safe_id not in literals:
                break
        mapped[gene] = safe_id
        safe_ids.append(safe_id)
    return safe_ids, mapped


def _write_csv(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _convert_platform(
    input_path: Path,
    stage: Path,
    platform: str,
    column_map: ColumnMap,
    cells: dict[str, Source],
    selected: list[Column],
    input_hashes: dict[str, str],
) -> None:
    genes, counts, removed, quoted = _read_counts(input_path, column_map, selected)
    by_cell = list(zip(*counts))
    totals = [sum(values) for values in by_cell]
    if any(total <= 0 for total in totals):
        raise IntakeError(StopCode.CELL_TOTAL)
    safe_ids, mapped = _safe_gene_ids(genes)

    output = stage / platform
    output.mkdir()
    _write_csv(
        output / "cells.csv",
        CELLS_FIELDS,
        (
            (cell_id, f"E{source.embryo}", source.label, "fine", source.label, platform)
            for cell_id, source in cells.items()
        ),
    )
    _write_csv(output / "counts.csv", ("gene_id", *cells), ((gene, *row) for gene, row in zip(safe_ids, counts)))
    _write_csv(
        output / "expression.csv",
        ("cell_id", *safe_ids),
        (
            (cell_id, *(repr(float(math.log1p(1_000_000.0 * (count / total)))) for count in values))
            for cell_id, values, total in zip(cells, by_cell, totals)
        ),
    )
    _write_csv(output / "gene_ids.csv", ("original_gene_id", "gene_id"), mapped.items())

    files = [
        *(output / name for name in ("cells.csv", "counts.csv", "expression.csv", "gene_ids.csv")),
        stage / "column_map.json",
        stage / "crosswalk.csv",
    ]
    _write_json(
        output / "conversion_report.json",
        {
            "input_hashes": input_hashes,
            "output_hashes": {path.relative_to(stage).as_posix(): _sha256(path) for path in files},
            "column_map": column_map.metadata(),
            "checks": dict.fromkeys(
                (
                    "input_hashes",
                    "sdrf_mates",
                    "header_bijection",
                    "row_width",
                    "unique_nonempty_gene_ids",
                    "nonnegative_integer_counts",
                    "known_row_types",
                    "retained_genes",
                    "positive_cell_totals",
                    "gene_id_bijection",
                ),
                True,
            ),
            "rows_removed": removed,
            "genes_kept": len(safe_ids),
            "ids_mapped": len(mapped),
            "gene_ids_quoted": quoted,
        },
    )


def _convert(input_dir: Path, output: Path) -> None:
    stage = output.with_name(f".{output.name}-incomplete")
    if os.path.lexists(output) or os.path.lexists(stage):
        raise IntakeError(StopCode.OUTPUT_EXISTS)
    input_hashes = _verify_hashes(input_dir)
    assays = _read_sdrf(input_dir / SDRF)
    column_maps = _map_columns(input_dir, assays)
    cells = {f"C{index:02d}": source for index, source in enumerate(_shuffled_sources(column_maps["hiseq"]), 1)}
    selected = {}
    for platform, column_map in column_maps.items():
        by_source = {col.source.name: col for col in column_map.columns}
        selected[platform] = [by_source[source.name] for source in cells.values()]

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        stage.mkdir(mode=0o700)
    except FileExistsError:
        raise IntakeError(StopCode.OUTPUT_EXISTS) from None
    try:
        _write_json(
            stage / "column_map.json",
            {platform: columns.metadata() for platform, columns in column_maps.items()},
        )
        _write_csv(
            stage / "crosswalk.csv",
            CROSSWALK_FIELDS,
            (
                (cell_id, source.name, f"E{source.embryo}", hi.header, mi.header)
                for (cell_id, source), hi, mi in zip(cells.items(), selected["hiseq"], selected["miseq"])
            ),
        )
        for platform, filename in PLATFORM_FILES.items():
            _convert_platform(
                input_dir / filename, stage, platform, column_maps[platform], cells, selected[platform], input_hashes
            )
        if _verify_hashes(input_dir) != input_hashes:
            raise IntakeError(StopCode.INPUT_HASH)
        manifest_lines = [
            f"{_sha256(path)}  {path.relative_to(stage).as_posix()}\n"
            for path in sorted(stage.glob("**/*"))
            if path.is_file()
        ]
        (stage / "SHA256SUMS").write_text("".join(manifest_lines), encoding="ascii")
        if os.path.lexists(output):
            raise IntakeError(StopCode.OUTPUT_EXISTS)
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage)
        raise


class _IntakeParser(argparse.ArgumentParser):
    def error(self, message):
        raise IntakeError(StopCode.ARGUMENTS)


def main(argv: list[str] | None = None) -> int:
    with quiet_output():
        try:
            parser = _IntakeParser(add_help=False, allow_abbrev=False)
            parser.add_argument("--input-dir", type=Path, default=REFERENCE / "ciona_ilsley2020")
            parser.add_argument("--output-dir", type=Path, default=REFERENCE / "derived_ciona")
            args = parser.parse_args(argv)
            _convert(args.input_dir, args.output_dir)
        except IntakeError as error:
            code = error.code
        except (Exception, KeyboardInterrupt, SystemExit):
            code = StopCode.UNEXPECTED
        else:
            code = None

    if code is not None:
        print(code.value, file=sys.stderr)
        return 1
    print('{"status":"passed"}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
