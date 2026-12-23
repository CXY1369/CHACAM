"""A14 (post hoc): sensitivity of the masked-pair benchmark to the number of L-R pairs K.

Reuses the benchmark code (examples/c_elegans/pseudo_ambiguity.py) unchanged and varies only
top_k. K = 50 is the value of the formal run and serves as an anchor against runs/pseudo_ambiguity.
All K values are reported; this analysis was designed after the benchmark result was known.
"""

import sys
import time
from pathlib import Path

import pandas as pd

from _cli import argument_parser, fresh_output_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pseudo_ambiguity as pa  # noqa: E402

K_VALUES = (10, 25, 50, 100, 200, 100000)


def run_all(repo_root, k):
    ref = repo_root / "data" / "reference"
    roots = [("Tintori 16", 16, ref / "derived")] + [
        ("Cole-Yanai", s, ref / "derived_cole_yanai" / f"stage{s}") for s in (15, 28, 51)
    ]
    rows = []
    for dataset, stage, root in roots:
        cells, expression, lr_pairs, contacts, group_names, fine_labels = pa._load_stage_dataset(dataset, stage, root)
        pairs = pa.find_sister_pairs(fine_labels, set(cells["label"].astype(str)))
        for pair in pairs:
            for fold in sorted(cells["sample_id"].astype(str).unique()):
                rows.extend(pa.run_decision(
                    dataset=dataset, stage=stage, pair=pair, fold=fold, cells=cells,
                    expression=expression, lr_pairs=lr_pairs, contacts=contacts,
                    group_names=group_names, fine_labels=fine_labels, top_k=k,
                ))
    return pd.DataFrame(rows, columns=pa.DECISION_COLUMNS)


def main():
    p = argument_parser(__doc__)
    p.add_argument("--k", type=int, nargs="*", default=list(K_VALUES))
    a = p.parse_args()
    output_dir = fresh_output_directory(p, a.output_dir)
    out = []
    for k in a.k:
        t = time.perf_counter()
        d = run_all(a.repo_root, k)
        pa.write_outputs(d, output_dir / f"K{k}")
        s = pd.read_csv(output_dir / f"K{k}" / "summary.csv")
        s.insert(0, "K", k)
        out.append(s)
        print(f"K={k} done in {time.perf_counter() - t:.1f}s", flush=True)
    pd.concat(out).to_csv(output_dir / "summary_by_K.csv", index=False)


if __name__ == "__main__":
    main()
