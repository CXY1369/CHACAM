"""A1: per-embryo contact geometry for each reference-sister pair used by stage 2 (Tintori 16-cell).

Reads the CShaper per-frame tables (17 embryos) through the M8 reader and the M8 area
condition (48*s >= min(S_i, S_j), i.e. s/S_i >= 1/48 or s/S_j >= 1/48).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _cli import argument_parser, fresh_output_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert_cshaper_frames as m8  # noqa: E402


GROUPS = {
    "ABalx": ("ABala", "ABalp", ["MSa"]),
    "ABarx": ("ABara", "ABarp", ["Ca"]),
    "ABplx": ("ABpla", "ABplp", ["Ea", "Ep"]),
    "ABprx": ("ABpra", "ABprp", ["Ep", "P4"]),
}


def longest_run(mask):
    best = run = 0
    for accepted in mask:
        run = run + 1 if accepted else 0
        best = max(best, run)
    return best


def main() -> None:
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    output_dir = fresh_output_directory(parser, args.output_dir)
    cs = args.repo_root / "data" / "reference" / "cshaper"

    embryos = [m8.read_embryo(s, cs) for s in m8.SAMPLE_IDS]
    rows = []
    for group, (a, b, refs) in GROUPS.items():
        for ref in refs:
            for sister in (a, b):
                for e in embryos:
                    S1 = e.surface[ref].to_numpy(float)
                    S2 = e.surface[sister].to_numpy(float)
                    co = np.isfinite(S1) & np.isfinite(S2)
                    raw = e.contact_by_pair.get(
                        m8._canonical_pair(ref, sister), np.zeros(len(S1))
                    )
                    pos = co & (raw > 0)
                    ratio = np.where(pos, raw / np.fmin(S1, S2), 0.0)
                    area_ok = np.array(
                        [
                            m8.area_condition(raw[i], S1[i], S2[i]) if pos[i] else False
                            for i in range(len(S1))
                        ]
                    )
                    met = m8.pair_metrics(e, ref, sister)
                    assert met["effective_contact"] == (longest_run(area_ok) >= 2)
                    rows.append(
                        {
                            "group": group,
                            "reference": ref,
                            "sister": sister,
                            "embryo": f"Sample{e.sample_id}",
                            "coexist_frames": int(co.sum()),
                            "contact_frames": int(pos.sum()),
                            "area_ok_frames": int(area_ok.sum()),
                            "longest_area_ok_run": longest_run(area_ok),
                            "effective_contact": met["effective_contact"],
                            "median_area_um2_when_touching": float(np.median(raw[pos]))
                            if pos.any()
                            else 0.0,
                            "max_area_um2": float(raw[co].max()) if co.any() else 0.0,
                            "max_area_over_min_surface": float(ratio.max()),
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "Table_A1_contact_geometry_per_embryo.csv", index=False)
    summ = (
        df.groupby(["group", "reference", "sister"], sort=False)
        .agg(
            m=("coexist_frames", lambda x: int((x >= 2).sum())),
            k=("effective_contact", "sum"),
            any_contact=("contact_frames", lambda x: int((x > 0).sum())),
            median_coexist=("coexist_frames", "median"),
            median_contact_frames=("contact_frames", "median"),
            median_longest_run=("longest_area_ok_run", "median"),
            median_max_ratio=("max_area_over_min_surface", "median"),
            median_max_area=("max_area_um2", "median"),
        )
        .reset_index()
    )
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
