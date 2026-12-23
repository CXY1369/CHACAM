"""A9: stage-stratified embryo bootstrap for the M6 masked-pair agreement (post hoc, descriptive).

Fixed predictions from runs/pseudo_ambiguity/per_embryo.csv (Cole-Yanai, oracle mode).
Embryos are resampled with replacement within each stage, keeping embryos with no
resolved decision; the statistic is pooled correct / pooled resolved.
"""

import csv
from pathlib import Path

import numpy as np

from _cli import argument_parser, fresh_output_directory

SEED, B = 20261221, 20000


def main() -> None:
    parser = argument_parser(__doc__)
    parser.add_argument(
        "--per-embryo", type=Path, help="Override the archived M6 per_embryo.csv"
    )
    args = parser.parse_args()
    source = (
        args.per_embryo
        or args.repo_root / "runs" / "pseudo_ambiguity" / "per_embryo.csv"
    )
    output_dir = fresh_output_directory(parser, args.output_dir)
    with source.open(newline="", encoding="utf-8") as handle:
        rows = [
            r
            for r in csv.DictReader(handle)
            if r["dataset"] == "Cole-Yanai" and r["mode"] == "oracle"
        ]
    if not rows or not any(int(row["resolved"]) for row in rows):
        parser.error("at least one resolved Cole-Yanai oracle decision is required")
    stages = sorted({r["stage"] for r in rows})
    by = {
        s: np.array(
            [[int(r["resolved"]), int(r["correct"])] for r in rows if r["stage"] == s]
        )
        for s in stages
    }
    obs = sum(a[:, 1].sum() for a in by.values()) / sum(
        a[:, 0].sum() for a in by.values()
    )
    rng = np.random.default_rng(SEED)
    stats, undefined = [], 0
    for _ in range(B):
        res = cor = 0
        for a in by.values():
            pick = a[rng.integers(0, len(a), len(a))]
            res += pick[:, 0].sum()
            cor += pick[:, 1].sum()
        if res == 0:
            undefined += 1
            continue
        stats.append(cor / res)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    summary = "\n".join(
        (
            f"embryos per stage: {[len(by[s]) for s in stages]} ({stages})",
            f"observed: {obs:.4f} ({int(sum(a[:, 1].sum() for a in by.values()))}/{int(sum(a[:, 0].sum() for a in by.values()))})",
            f"bootstrap B={B}, seed={SEED}, undefined={undefined}: 95% percentile interval {lo:.3f}-{hi:.3f}",
        )
    )
    (output_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
