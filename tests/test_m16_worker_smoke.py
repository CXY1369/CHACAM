"""Exercise the actual container and scANVI workers on synthetic folds."""

import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
with pytest.MonkeyPatch.context() as setup:
    setup.syspath_prepend(str(ROOT / "examples/c_elegans"))
    import constraint_benchmark as m16
    from m16_score_io import write_matrix


def synthetic_fold(reference_sizes, query_sizes, *, n_genes, seed):
    rng = np.random.default_rng(seed)
    groups = [f"id {i}/type" for i in range(len(reference_sizes))]
    ids = []
    labels = []
    splits = []
    blocks = []
    for split, sizes in (("ref", reference_sizes), ("query", query_sizes)):
        for k, n in enumerate(sizes):
            rates = np.full(n_genes, 2.0)
            rates[20 * k:20 * k + 20] += 10.0
            blocks.append(rng.poisson(rates, size=(n, n_genes)))
            ids.extend(f"{split}{i}" for i in range(len(ids), len(ids) + n))
            labels.extend([groups[k]] * n)
            splits.extend([split] * n)
    counts = pd.DataFrame(np.vstack(blocks), index=ids, columns=[f"gene-{i:03d}" for i in range(n_genes)])
    cells = pd.DataFrame({"sample_id": splits, "label": labels, "label_kind": "fine", "s4_state": ""},
                         index=counts.index)
    data = m16.Dataset("CY15", np.log1p(counts), cells)
    return data, m16.make_folds(data)[1], counts.T


@pytest.fixture(scope="module")
def r_image():
    image_id = os.environ.get("M16_R_IMAGE_ID", m16.R_SCORER_ID)
    metadata = m16.docker_metadata(ROOT, image_id, hash_archive=False)
    assert metadata["versions"]["SingleR"] == "2.16.0"
    assert metadata["versions"]["Seurat"] == "5.6.0"
    print(f"R image {image_id} ({metadata['platform']})")
    return image_id


@pytest.fixture
def shared_work():
    # Docker Desktop shares /private/tmp, independent of pytest's base temp path.
    with tempfile.TemporaryDirectory(prefix="m16-synthetic-", dir=Path("/tmp").resolve()) as path:
        yield Path(path)


@pytest.mark.parametrize(("training", "query"), [([20, 20, 1], [4, 4, 1]), ([60, 60, 37], [16, 16, 15])])
def test_r_scoring_image(training, query, r_image, shared_work):
    data, fold, _ = synthetic_fold(training, query, n_genes=300, seed=1)
    work = shared_work / "r"
    results = m16.run_r(r_image, work, data, fold)
    for tool in m16.R_TOOLS:
        result = results[tool]
        assert result.code is None, (tool, result)
        assert result.scores.index.tolist() == fold.target
        assert result.scores.columns.tolist() == fold.identities
        assert result.native.index.tolist() == fold.target
        assert result.peak_bytes > 0 and result.seconds > 0
    su = results["SU"].params
    assert su["d"] == min(30, len(fold.training) - 1, len(fold.target) - 1)
    assert su["a"] == min(5, len(fold.target) - 1)
    assert su["s"] == min(30, len(fold.target) - 1)
    assert 2 <= su["U"] <= len(fold.target)
    assert su["w"] == min(50, su["U"])
    assert su["run_pca_seed"] == 42

    # Independent SingleR call on the exact serialized inputs.
    subprocess.run(m16.docker_run(
        r_image, "Rscript", "-e",
        'source("/opt/m16/score_singler_seurat.R"); '
        'ref <- read_expression("/work/reference.csv"); query <- read_expression("/work/query.csv"); '
        'labels <- read.csv("/work/training_labels.csv")$label; '
        'fit <- SingleR::SingleR(test=query, ref=ref, labels=labels, de.method="wilcox", '
        'fine.tune=FALSE, prune=FALSE); '
        'for (i in seq_len(nrow(fit$scores))) stopifnot(fit$labels[i] %in% '
        'colnames(fit$scores)[fit$scores[i,] == max(fit$scores[i,])]); '
        'write.csv(data.frame(cell_id=rownames(fit), label=fit$labels), '
        '"/work/untuned.csv", row.names=FALSE)',
        work=work,
    ), check=True, capture_output=True, text=True)
    untuned = pd.read_csv(work / "untuned.csv").set_index("cell_id").loc[fold.target, "label"]
    labels = untuned.map({f"L{i:03d}": label for i, label in enumerate(fold.identities, 1)})
    scores = results["SR"].scores
    maxima = scores.eq(scores.max(axis=1), axis=0)
    argmax = m16.decode(scores, fold.capacities, "argmax")
    for cell in fold.target:
        assert maxima.loc[cell, labels[cell]]
        if maxima.loc[cell].sum() == 1:
            assert argmax.loc[cell] == labels[cell]
    print(f"R n_ref={sum(training)} n_query={sum(query)} class_sizes={training} SR=ok SU=ok "
          f"d={su['d']} a={su['a']} s={su['s']} U={su['U']} w={su['w']} PCA seed={su['run_pca_seed']}")


def test_r_fails_when_distinct_query_anchors_below_two(r_image, shared_work):
    data, fold, _ = synthetic_fold([20, 20, 1], [4, 4, 1], n_genes=300, seed=1)
    safe_ids = m16.write_r_inputs(shared_work, data, fold)
    # Inject the sparse-anchor result at the actual Seurat API boundary.
    subprocess.run(m16.docker_run(
        r_image, "Rscript", "-e",
        'source("/opt/m16/score_singler_seurat.R"); '
        'FindTransferAnchors <- function(...) { '
        'a <- Seurat::FindTransferAnchors(...); '
        'a@anchors <- a@anchors[a@anchors[,"cell2"] == a@anchors[1,"cell2"],,drop=FALSE]; a }; '
        'run_tool("/work", "SU")',
        work=shared_work,
    ), check=True, capture_output=True, text=True)
    result = m16.read_worker_output(shared_work, "SU", fold, safe_ids)
    assert result.code == "insufficient_anchors", result
    assert result.params["U"] == result.params["w"] == 1
    assert result.scores is None and result.native is None
    print("R injected U=1 w=1 SU=failed code=insufficient_anchors")


def test_binary64_round_trip_through_r_writer_and_reader(r_image, shared_work):
    from m16_score_io import read_keyed_csv

    before = pd.DataFrame(
        [[0.5, np.nextafter(0.5, 1.0), -0.0], [np.nextafter(0.5, 0.0), 0.5, 0.0]],
        index=["001", "NA"], columns=["L001", "L002", "L003"],
    )
    write_matrix(shared_work / "precision.csv", before, "cell_id")
    subprocess.run(m16.docker_run(
        r_image, "Rscript", "-e",
        'source("/opt/m16/score_singler_seurat.R"); '
        'x <- read_expression("/work/precision.csv"); '
        'stopifnot(identical(rownames(x), c("001", "NA")), '
        'identical(unname(x[1,]), c(0.5, 0.5000000000000001, -0.0), num.eq=FALSE), '
        'identical(unname(x[2,]), c(0.49999999999999994, 0.5, 0.0), num.eq=FALSE)); '
        'write_scores(x, "/work/precision_result.csv")',
        work=shared_work,
    ), check=True, capture_output=True, text=True)
    after = read_keyed_csv(shared_work / "precision_result.csv", value_type=float)
    np.testing.assert_array_equal(after.to_numpy().view(np.uint64), before.to_numpy().view(np.uint64))
    assert after.index.tolist() == before.index.tolist()
    assert m16.decode(after, {}, "argmax").tolist() == ["L002", "L002"]
    print("R binary64: adjacent doubles and winning labels preserved")


@pytest.mark.parametrize(("training", "query", "seed"), [
    ([11, 11, 11, 11, 1], [3, 3, 3, 4, 1], 0),
    ([40, 40, 40, 37, 1], [10, 10, 10, 15, 1], 1),
])
def test_scanvi_worker(training, query, seed, shared_work):
    python = ROOT / ".venv-scvi/bin/python"
    if not python.is_file():
        pytest.skip("pinned .venv-scvi is absent")
    _, fold, counts = synthetic_fold(training, query, n_genes=200, seed=seed)
    m16.write_scanvi_inputs(shared_work, counts, fold)
    masked = pd.read_csv(shared_work / "masked_labels.csv").set_index("cell_id")["label"]
    assert masked.loc[fold.target].eq("Unknown").all()
    assert masked.loc[fold.training].equals(fold.labels.rename("label").rename_axis("cell_id"))
    result = m16.run_scanvi_seed(python, shared_work, fold, seed)
    assert result.code is None, result
    assert result.scores.shape == (sum(query), len(training))
    assert result.scores.index.tolist() == fold.target
    assert result.scores.columns.tolist() == fold.identities
    assert result.params["scvi_epochs"] == 200 and result.params["scanvi_epochs"] == 100
    assert list(result.params["labelled_class_sizes"].values()) == training
    assert result.seconds > 0 and result.peak_bytes > 0
    print(f"scANVI cells={sum(training) + sum(query)} seed={seed} class_sizes={training} "
          f"epochs=({result.params['scvi_epochs']}, {result.params['scanvi_epochs']}) status=ok")


def test_f2_seurat_rejects_duplicate_transfer_columns(r_image, shared_work):
    data, fold, _ = synthetic_fold([20, 20, 1], [4, 4, 1], n_genes=300, seed=1)
    safe_ids = m16.write_r_inputs(shared_work, data, fold)
    subprocess.run(m16.docker_run(
        r_image, "Rscript", "-e",
        'source("/opt/m16/score_singler_seurat.R"); '
        'TransferData <- function(...) { '
        'p <- Seurat::TransferData(...); name <- "prediction.score.L001"; '
        'bad <- cbind(p, 1 - p[[name]]); names(bad)[ncol(bad)] <- name; bad }; '
        'run_tool("/work", "SU")', work=shared_work,
    ), check=True, capture_output=True, text=True)
    result = m16.read_worker_output(shared_work, "SU", fold, safe_ids)
    assert result.code == "invalid_keys" and result.scores is None
    print("R duplicated TransferData vote column SU=failed code=invalid_keys")


def test_f3_r_late_child_exit_keeps_successful_sibling(r_image, shared_work):
    data, fold, _ = synthetic_fold([20, 20, 1], [4, 4, 1], n_genes=300, seed=1)
    safe_ids = m16.write_r_inputs(shared_work, data, fold)
    subprocess.run(m16.docker_run(
        r_image, "Rscript", "-e",
        'source("/opt/m16/score_singler_seurat.R"); i <- 0L; '
        'system2 <- function(...) { '
        'i <<- i + 1L; run_tool("/work", c("SR", "SU")[[i]]); '
        'if (i == 1L) return(17L); 0L }; '
        'main("/work")', work=shared_work,
    ), check=True, capture_output=True, text=True)
    assert (shared_work / "SR_scores.csv").is_file()
    results = {tool: m16.read_worker_output(shared_work, tool, fold, safe_ids) for tool in m16.R_TOOLS}
    assert results["SR"].code == "worker_exit" and results["SR"].scores is None
    assert results["SU"].code is None
    print("R late child exit SR=failed code=worker_exit SU=ok")
