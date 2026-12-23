"""Plot archived Cole–Yanai label agreement as a standalone SVG."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

STAGES = ("CY15", "CY28", "CY51")
SUBSETS = ("fine", "group")
SCORERS = {
    "CH_L": "CHACAM (L)",
    "CH_S": "CHACAM (S)",
    "LR": "Logistic regression",
    "PC": "Centroid Pearson",
    "NN": "Nearest neighbor",
    "SR": "SingleR",
    "SU": "Seurat",
    "SCANVI": "scANVI",
}
DECODERS = {
    "argmax": ("Argmax", "#3f5369"),
    "greedy": ("Greedy", "#b76c19"),
    "optimal": ("Optimal", "#126d76"),
    "native": ("Native", "#785095"),
}


def load_results(run_dir: Path):
    """Select native-scale, all-fold rows and validate seed ranges and provenance."""
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    data = {}
    for name in ("summary.csv", "scanvi_seed_ranges.csv"):
        path = run_dir / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["output_sha256"][name]:
            raise ValueError(f"Input SHA-256 differs from the M16 manifest for {path}")
        with path.open(newline="") as handle:
            data[name] = list(csv.DictReader(handle))

    counts = {}
    totals = {}
    for row in data["summary.csv"]:
        stage, scorer, decoder = (row[key] for key in ("dataset", "scorer", "decoder"))
        if stage not in STAGES or row["scale"] != "native" or row["scope"] != "all_folds":
            continue
        if scorer not in SCORERS or decoder not in DECODERS:
            raise ValueError(f"Unexpected scorer or decoder in {row}")
        if row["successful_folds"] != row["expected_folds"]:
            raise ValueError(f"Incomplete fold coverage in {row}")
        for subset in SUBSETS:
            denominator_key = stage, subset
            n = int(row[f"{subset}_total"])
            if n <= 0 or totals.setdefault(denominator_key, n) != n:
                raise ValueError(f"Inconsistent denominator for {denominator_key}")
            key = stage, subset, scorer, decoder
            correct = int(row[f"{subset}_correct"])
            values = counts.setdefault(key, {})
            if row["seed"] in values or not 0 <= correct <= n:
                raise ValueError(f"Unexpected seed row or count for {key}")
            values[row["seed"]] = correct

    seed_ranges = {
        (row["dataset"], row["metric"].removesuffix("_correct"), row["decoder"]): row
        for row in data["scanvi_seed_ranges.csv"]
        if row["dataset"] in STAGES and row["metric"] in {"fine_correct", "group_correct"}
    }
    fractions = {}
    for stage in STAGES:
        for subset in SUBSETS:
            for scorer in SCORERS:
                for decoder in DECODERS:
                    if decoder == "native" and scorer not in {"SR", "SU"}:
                        continue
                    key = stage, subset, scorer, decoder
                    values = counts[key]
                    low, high = min(values.values()), max(values.values())
                    if scorer == "SCANVI":
                        expected = seed_ranges[stage, subset, decoder]
                        if (
                            expected["status"] != "ok"
                            or len(values) != int(expected["successful_seeds"])
                            or len(values) != int(expected["expected_seeds"])
                            or (low, high) != (float(expected["min"]), float(expected["max"]))
                        ):
                            raise ValueError(f"Seed coverage or range differs for {key}")
                    elif set(values) != {""}:
                        raise ValueError(f"Unexpected seeds for {key}")
                    total = totals[stage, subset]
                    fractions[key] = low / total, high / total
    if counts.keys() != fractions.keys():
        raise ValueError("Unexpected native-scale scorer–decoder combinations")
    return totals, fractions


def element(parent, tag, content=None, **attributes):
    child = ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attributes.items()})
    child.text = content
    return child


def line(parent, x1, y1, x2, y2, color="#dae2e9", width=1):
    return element(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)


def symbol(parent, decoder, x, y, color):
    if decoder == "argmax":
        return element(parent, "circle", cx=x, cy=y, r=3.3, fill=color)
    if decoder == "greedy":
        return element(parent, "rect", x=x - 3, y=y - 3, width=6, height=6, fill=color)
    if decoder == "optimal":
        points = f"{x},{y - 4} {x + 3.8},{y + 3} {x - 3.8},{y + 3}"
    else:
        points = f"{x},{y - 4} {x + 4},{y} {x},{y + 4} {x - 4},{y}"
    return element(parent, "polygon", points=points, fill=color)


def plot_panel(svg, stage, subset, n, fractions, left, top):
    plot_left, plot_width = left + 158, 328
    plot_top = top + 34
    row_height = 31
    plot_bottom = plot_top + row_height * len(SCORERS)
    description = f"{stage.removeprefix('CY')}-cell · {subset.capitalize()} labels (n = {n})"
    panel = element(svg, "g", aria_label=description)
    element(panel, "text", description, x=left, y=top + 16, font_size=17, font_weight=700)
    for tick in range(0, 101, 25):
        x = plot_left + plot_width * tick / 100
        line(panel, x, plot_top, x, plot_bottom)
        element(panel, "text", f"{tick}%", x=x, y=plot_bottom + 17, text_anchor="middle", fill="#4b5b68")

    for row_index, (scorer, label) in enumerate(SCORERS.items()):
        y = plot_top + row_height * (row_index + 0.5)
        element(panel, "text", label, x=left, y=y + 4)
        line(panel, plot_left, y + row_height / 2, plot_left + plot_width, y + row_height / 2)
        for decoder_index, (decoder, (decoder_label, color)) in enumerate(DECODERS.items()):
            key = stage, subset, scorer, decoder
            if key not in fractions:
                continue
            low, high = fractions[key]
            start = round(plot_left + plot_width * low, 3)
            end = round(plot_left + plot_width * high, 3)
            mark_y = y + (decoder_index - 1.5) * 6.5
            mark = element(panel, "g")
            value = f"{low:.1%}" if low == high else f"{low:.1%}–{high:.1%}"
            element(mark, "title", f"{label}, {decoder_label}: {value}")
            if scorer == "SCANVI":
                line(mark, start, mark_y, end, mark_y, color, 2)
                for x in (start, end):
                    line(mark, x, mark_y - 2.2, x, mark_y + 2.2, color, 1.6)
            else:
                symbol(mark, decoder, start, mark_y, color)


def draw(totals, fractions):
    width, height = 1070, 1100
    svg = ET.Element(
        "svg",
        {"xmlns": "http://www.w3.org/2000/svg", "width": str(width), "height": str(height),
         "viewBox": f"0 0 {width} {height}", "role": "img", "aria-labelledby": "title description",
         "font-family": "Arial, sans-serif", "font-size": "13", "fill": "#172634"},
    )
    element(svg, "title", "Cole–Yanai stage-1 label agreement", id="title")
    element(svg, "desc", "Fine and group label agreement for each scorer and decoder, by developmental stage.", id="description")
    element(svg, "rect", width=width, height=height, fill="#ffffff")
    element(svg, "text", "Cole–Yanai stage-1 label agreement", x=28, y=36, font_size=25, font_weight=700)
    for decoder_index, (decoder, (label, color)) in enumerate(DECODERS.items()):
        x = 32 + 101 * decoder_index
        symbol(svg, decoder, x, 61, color)
        element(svg, "text", label, x=x + 10, y=65)
    element(svg, "text", "scANVI bars show the range across seeds", x=459, y=65, fill="#4b5b68")
    for row_index, stage in enumerate(STAGES):
        for column_index, subset in enumerate(SUBSETS):
            plot_panel(svg, stage, subset, totals[stage, subset], fractions, 28 + 522 * column_index, 90 + 326 * row_index)
    element(svg, "text", "Agreement with the published annotation · Native-scale scores · Post hoc display of the archived benchmark", x=28, y=1083, fill="#4b5b68")
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Archived M16 output directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(args.run_dir.resolve()):
        parser.error("The output directory must be outside the archived run")
    totals, fractions = load_results(args.run_dir)
    figure = draw(totals, fractions)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "Figure_A7_ColeYanai.svg"
    with output.open("x") as handle:
        handle.write(figure + "\n")
    print(output)


if __name__ == "__main__":
    main()
