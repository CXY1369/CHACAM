"""Run the complete CHACAM workflow (both stages) on the Tintori 16-cell data.

Stage 1 assigns identities under the known composition. Stage 2 then tries to orient each sister
pair from ligand-receptor co-expression with contacting reference cells. The published labels do
not separate those sisters, so stage-2 orientations are printed as status counts, not accuracy.
"""

import sys
from dataclasses import replace

import pandas as pd

from _cli import argument_parser, fresh_output_directory
from chacam.pipeline import run
from chacam.schema import load_config


def main() -> None:
    parser = argument_parser(__doc__)
    args = parser.parse_args()
    config = load_config(args.repo_root / "examples/c_elegans/config_m10_t16.yaml")
    if not config.inputs.expression.is_file():
        sys.exit("Derived Tintori inputs not found; see data/reference/MANIFEST.md to rebuild them.")
    output_dir = fresh_output_directory(parser, args.output_dir)
    predictions = run(replace(config, output_dir=output_dir)).predictions

    observed = pd.read_csv(config.inputs.cells, dtype=str).set_index("cell_id")["label"]
    calls = predictions.set_index("cell_id") if "cell_id" in predictions else predictions
    groups = {group.name for group in config.ambiguity_groups}
    is_group = observed.loc[calls.index].isin(groups)
    agree = calls["stage1_label"].eq(observed.loc[calls.index])
    print(f"Stage 1, fine labels: {agree[~is_group].sum()}/{(~is_group).sum()} agree")
    print(f"Stage 1, sister-group labels: {agree[is_group].sum()}/{is_group.sum()} agree")
    print("Status of every call:")
    print(calls["status"].value_counts().to_string())
    reasons = calls["unresolved_reason"].replace("", pd.NA).dropna()
    if len(reasons):
        print("Unresolved, by reason:")
        print(reasons.value_counts().to_string())


if __name__ == "__main__":
    main()
