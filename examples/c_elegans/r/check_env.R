# Environment check on synthetic data: SingleR and Seurat run with the frozen M16 calls.
# Not the scoring script; it only confirms that the pinned image works.
suppressPackageStartupMessages({
  library(SingleR)
  library(Seurat)
})
stamp <- function(msg) cat(format(Sys.time(), "%H:%M:%S"), msg, "\n")
stamp("start")
set.seed(1)
n_genes <- 300
make <- function(n, shift) {
  m <- matrix(rpois(n_genes * n, 3), n_genes, n)
  m[1:30 + 30 * shift, ] <- m[1:30 + 30 * shift, ] + 8
  log1p(m)
}
labels <- c("L001", "L002", "L003")
ref <- cbind(make(20, 0), make(20, 1), make(1, 2))      # includes a one-cell class
ref_labels <- c(rep("L001", 20), rep("L002", 20), "L003")
test <- cbind(make(4, 0), make(4, 1), make(1, 2))       # nine held-out cells
rownames(ref) <- rownames(test) <- sprintf("g%03d", seq_len(n_genes))
colnames(ref) <- sprintf("r%02d", seq_len(ncol(ref)))
colnames(test) <- sprintf("q%02d", seq_len(ncol(test)))

stamp("SingleR")
sr0 <- SingleR(test = test, ref = ref, labels = ref_labels, de.method = "wilcox",
               fine.tune = FALSE, prune = FALSE)
stamp("SingleR")
sr1 <- SingleR(test = test, ref = ref, labels = ref_labels, de.method = "wilcox",
               prune = FALSE)
stopifnot(all(is.finite(sr0$scores)), identical(sort(colnames(sr0$scores)), labels))
cat("SingleR untuned argmax:", colnames(sr0$scores)[max.col(sr0$scores, "first")], "\n")
cat("SingleR native labels: ", sr1$labels, "\n")

n_ref <- ncol(ref); n_q <- ncol(test)
d <- min(30, n_ref - 1, n_q - 1); a <- min(5, n_q - 1); s <- min(30, n_q - 1)
stamp("CreateSeuratObject")
reference <- CreateSeuratObject(CreateAssay5Object(data = as(ref, "dgCMatrix")))
query <- CreateSeuratObject(CreateAssay5Object(data = as(test, "dgCMatrix")))
reference <- FindVariableFeatures(reference, selection.method = "dispersion",
                                  nfeatures = 2000, verbose = FALSE)
reference <- ScaleData(reference, verbose = FALSE)
reference <- RunPCA(reference, npcs = d, verbose = FALSE)
stamp("FindTransferAnchors")
anchors <- FindTransferAnchors(reference, query, reduction = "pcaproject",
                               reference.reduction = "pca", dims = 1:d,
                               k.anchor = a, k.filter = NA, k.score = s, verbose = FALSE)
U <- length(unique(anchors@anchors[, "cell2"]))
w <- min(50, U)
stamp("TransferData")
pred <- TransferData(anchors, refdata = ref_labels, dims = 1:d, k.weight = w,
                     prediction.assay = FALSE, verbose = FALSE)
score_cols <- setdiff(grep("^prediction\\.score\\.", colnames(pred), value = TRUE),
                      "prediction.score.max")
cat("Seurat d a s U w:", d, a, s, U, w, "\n")
cat("Seurat score columns:", score_cols, "\n")
cat("Seurat predicted.id: ", pred$predicted.id, "\n")
stopifnot(all(is.finite(as.matrix(pred[, score_cols]))))
cat("Precision check:", sprintf("%.17g", 0.5000000000000001), "\n")
cat("OK\n")
