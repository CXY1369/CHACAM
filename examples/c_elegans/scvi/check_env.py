"""Environment check on synthetic counts: the frozen M16 scANVI recipe runs in .venv-scvi.

Not the scoring script; it only confirms that the pinned environment works.
"""

import numpy as np
import pandas as pd
import anndata as ad
import scvi


def run(n_train_per_class, n_test_per_class, seed):
    rng = np.random.default_rng(seed)
    labels = [f"id{k}" for k in range(len(n_train_per_class))]
    n_genes = 200
    blocks, obs = [], []
    for split, sizes in (("train", n_train_per_class), ("test", n_test_per_class)):
        for k, n in enumerate(sizes):
            mu = np.full(n_genes, 2.0)
            mu[20 * k:20 * k + 20] += 10.0
            blocks.append(rng.poisson(mu, size=(n, n_genes)))
            obs += [(split, labels[k])] * n
    counts = np.vstack(blocks).astype(np.float32)
    obs = pd.DataFrame(obs, columns=["split", "truth"])
    obs.index = [f"c{i:03d}" for i in range(len(obs))]
    obs["m16_label"] = np.where(obs["split"] == "train", obs["truth"], "Unknown")
    adata = ad.AnnData(X=counts.copy(), obs=obs)
    adata.layers["counts"] = counts
    heldout_indices = np.flatnonzero(obs["split"].to_numpy() == "test")

    scvi.settings.seed = seed
    scvi.model.SCVI.setup_anndata(adata, layer="counts", labels_key="m16_label")
    vae = scvi.model.SCVI(adata, n_latent=10)
    vae.train(max_epochs=200, train_size=1.0)
    scanvi = scvi.model.SCANVI.from_scvi_model(
        vae, unlabeled_category="Unknown", labels_key="m16_label"
    )
    scanvi.train(max_epochs=100, train_size=1.0)
    scores = scanvi.predict(indices=heldout_indices, soft=True)
    scores = scores.drop(columns=[c for c in scores.columns if c == "Unknown"])
    scores = scores[labels]
    assert np.isfinite(scores.to_numpy()).all()
    assert list(scores.index) == list(obs.index[heldout_indices])
    epochs = (len(vae.history["elbo_train"]), len(scanvi.history["elbo_train"]))
    acc = (scores.idxmax(axis=1).to_numpy() == obs["truth"].to_numpy()[heldout_indices]).mean()
    print(f"cells={len(obs)} classes={len(labels)} epochs={epochs} heldout_argmax_acc={acc:.2f}")


if __name__ == "__main__":
    run([11, 11, 11, 11, 1], [3, 3, 3, 4, 1], seed=0)     # 59 cells, one one-cell class
    run([40, 40, 40, 37, 1], [10, 10, 10, 15, 1], seed=1)  # 204 cells, more than one batch
    print("OK")
