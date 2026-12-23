"""Run stage 1 on derived Tintori inputs and print agreement with their labels."""

from dataclasses import replace
from pathlib import Path

import pandas as pd

from _cli import argument_parser, fresh_output_directory
from chacam.assignment import capacities, greedy_assign, optimal_assign
from chacam.attention import attention
from chacam.pipeline import fit_fold
from chacam.schema import RESERVED_LABEL, load_config, load_inputs


def main() -> None:
    parser = argument_parser(__doc__)
    parser.add_argument(
        "--config", type=Path, help="Override the Tintori stage-1 configuration"
    )
    args = parser.parse_args()
    config_path = (
        args.config or args.repo_root / "examples" / "c_elegans" / "config_m10_t16.yaml"
    )
    config = load_config(config_path)
    output_dir = fresh_output_directory(parser, args.output_dir)
    inputs = load_inputs(config)

    # Reference fitting is shared with the pipeline. Disable L–R selection for this example.
    fit_config = replace(config, cci=replace(config.cci, lr_selection="given"))
    inputs = replace(inputs, lr_pairs=inputs.lr_pairs.iloc[:0])
    group_names = {group.name for group in config.ambiguity_groups}
    observed = inputs.cells[["sample_id", "label"]].rename(
        columns={"label": "observed_label"}
    )
    if "label_kind" in inputs.cells:
        observed["label_level"] = inputs.cells["label_kind"].replace(
            {"equivalence": "group"}
        )
    else:
        observed["label_level"] = observed["observed_label"].map(
            lambda label: "group" if label in group_names else "fine"
        )

    assignments = {}
    assign = optimal_assign if config.assignment.solver == "optimal" else greedy_assign
    for fold, cells in observed.groupby("sample_id", sort=False):
        fit = fit_fold(inputs, fit_config, fold)
        fold_expression = inputs.expression.loc[cells.index, fit.profiles.columns]
        if fit.standardizer is not None:
            fold_expression = fit.standardizer.transform(fold_expression)
        scores = attention(
            fold_expression,
            fit.profiles,
            config.attention.normalization,
            config.attention.temperature,
        ).L
        limits = capacities(
            scores.columns,
            config.ambiguity_groups,
            config.assignment.mode,
            config.assignment.capacities,
        )
        assignments[fold] = assign(scores, limits).labels

    observed["stage1_label"] = pd.concat(assignments.values())
    observed["agreement"] = observed["observed_label"].eq(observed["stage1_label"])
    observed.to_csv(output_dir / "stage1_predictions.csv")

    n_assigned = observed["stage1_label"].ne(RESERVED_LABEL).sum()
    print(f"Embryos: {len(assignments)}")
    print(f"Cells assigned: {n_assigned}/{len(observed)}")
    for level in ("fine", "group"):
        matches = observed.loc[observed["label_level"].eq(level), "agreement"]
        print(f"{level.capitalize()} label agreement: {matches.sum()}/{len(matches)}")


if __name__ == "__main__":
    main()
