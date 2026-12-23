"""Run one M16 scANVI seed with expression-only held-out cells."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from m16_score_io import InvalidOutput, peak_bytes, read_keyed_csv, validate_scores, write_json, write_matrix


def validate_counts(counts: pd.DataFrame) -> None:
    values = counts.to_numpy(dtype=np.float64)
    if not (np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all()):
        raise ValueError("raw counts must be finite non-negative integers")


def score(counts: pd.DataFrame, labels: pd.Series, seed: int) -> tuple[pd.DataFrame, dict]:
    import anndata
    import scvi

    validate_counts(counts)
    if not counts.columns.equals(labels.index):
        raise InvalidOutput("invalid_keys")
    target = labels.eq("Unknown")
    heldout_indices = np.flatnonzero(target.to_numpy())
    identities = labels.loc[~target].drop_duplicates().tolist()
    values = counts.T.to_numpy(dtype=np.float32)
    adata = anndata.AnnData(
        X=values, obs=labels.to_frame("m16_label"), var=pd.DataFrame(index=counts.index),
        layers={"counts": values},
    )
    scvi.settings.seed = seed
    scvi.model.SCVI.setup_anndata(adata, layer="counts", labels_key="m16_label")
    vae = scvi.model.SCVI(adata, n_latent=10)
    vae.train(max_epochs=200, train_size=1.0)
    scanvi = scvi.model.SCANVI.from_scvi_model(
        vae, unlabeled_category="Unknown", labels_key="m16_label"
    )
    scanvi.train(max_epochs=100, train_size=1.0)
    scores = scanvi.predict(indices=heldout_indices, soft=True)
    scores = scores.drop(columns="Unknown", errors="ignore")
    params = {
        "scvi_epochs": len(vae.history["elbo_train"]),
        "scanvi_epochs": len(scanvi.history["elbo_train"]),
        "labelled_class_sizes": labels.loc[~target].value_counts(sort=False).to_dict(),
    }
    return validate_scores(scores, labels.index[target].tolist(), identities), params


def run_seed(work: Path, seed: int) -> bool:
    started = time.perf_counter()
    params = {}
    try:
        counts = read_keyed_csv(work / "counts.csv")
        labels = read_keyed_csv(work / "masked_labels.csv", value_type=str)["label"]
        scores, params = score(counts, labels, seed)
        write_matrix(work / f"seed{seed}_scores.csv", scores, "cell_id")
        status = {"status": "ok"}
    except Exception as exc:
        status = {
            "status": "failed",
            "code": exc.code if isinstance(exc, InvalidOutput) else "scorer_error",
            "exception_class": type(exc).__name__,
        }
    status.update(seconds=time.perf_counter() - started, peak_bytes=peak_bytes(), params=params)
    write_json(work / f"seed{seed}_status.json", status)
    return status["status"] == "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("seed", type=int, choices=range(5))
    args = parser.parse_args()
    return 0 if run_seed(args.work, args.seed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
