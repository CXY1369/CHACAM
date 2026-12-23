# Run in the pinned arm64 image. The dispatcher starts one process per tool
# so a failure or peak memory measurement belongs to that tool alone.

read_expression <- function(path) {
  header <- read.csv(path, nrows = 0L, check.names = FALSE)
  matrix <- as.matrix(read.csv(
    path, row.names = 1L, check.names = FALSE,
    colClasses = c("character", rep("numeric", ncol(header) - 1L)), na.strings = NULL
  ))
  stopifnot(is.numeric(matrix), all(is.finite(matrix)), !anyDuplicated(colnames(matrix)))
  matrix
}

write_scores <- function(scores, path) {
  encoded <- as.data.frame(scores, stringsAsFactors = FALSE)
  encoded[] <- lapply(encoded, function(column) sprintf("%.17g", column))
  write.csv(encoded, path, na = "")
}

score_singler <- function(reference, query, labels) {
  untuned <- SingleR::SingleR(
    test = query, ref = reference, labels = labels,
    de.method = "wilcox", fine.tune = FALSE, prune = FALSE
  )
  tuned <- SingleR::SingleR(
    test = query, ref = reference, labels = labels,
    de.method = "wilcox", fine.tune = TRUE, prune = FALSE
  )
  scores <- untuned$scores
  rownames(scores) <- rownames(untuned)
  list(
    scores = scores,
    native = data.frame(cell_id = rownames(tuned), label = tuned$labels)
  )
}

score_seurat <- function(reference, query, labels, params) {
  params$d <- min(30L, ncol(reference) - 1L, ncol(query) - 1L)
  params$a <- min(5L, ncol(query) - 1L)
  params$s <- min(30L, ncol(query) - 1L)
  params$run_pca_seed <- eval(formals(getS3method("RunPCA", "Seurat"))$seed.use)
  reference <- CreateSeuratObject(CreateAssay5Object(data = as(reference, "dgCMatrix")))
  query <- CreateSeuratObject(CreateAssay5Object(data = as(query, "dgCMatrix")))
  reference <- FindVariableFeatures(
    reference, selection.method = "dispersion", nfeatures = 2000, verbose = FALSE
  )
  reference <- ScaleData(reference, verbose = FALSE)
  dims <- seq_len(params$d)
  reference <- RunPCA(reference, npcs = params$d, verbose = FALSE)
  anchors <- FindTransferAnchors(
    reference, query, reduction = "pcaproject", reference.reduction = "pca",
    dims = dims, k.anchor = params$a, k.filter = NA, k.score = params$s,
    verbose = FALSE
  )
  params$U <- length(unique(anchors@anchors[, "cell2"]))
  params$w <- min(50L, params$U)
  if (params$U < 2L) {
    stop(errorCondition("Insufficient query anchors", class = "insufficient_anchors"))
  }
  predictions <- TransferData(
    anchors, refdata = labels, dims = dims, k.weight = params$w,
    prediction.assay = FALSE, verbose = FALSE
  )
  score_columns <- paste0("prediction.score.", unique(labels))
  actual_columns <- grep("^prediction\\.score\\.", names(predictions), value = TRUE)
  actual_columns <- actual_columns[actual_columns != "prediction.score.max"]
  if (anyDuplicated(actual_columns) || !setequal(actual_columns, score_columns)) {
    stop(errorCondition("Unexpected score columns", class = "invalid_keys"))
  }
  scores <- as.matrix(predictions[, score_columns, drop = FALSE])
  colnames(scores) <- unique(labels)
  list(
    scores = scores,
    native = data.frame(cell_id = rownames(predictions), label = predictions$predicted.id)
  )
}

run_tool <- function(work, tool) {
  started <- proc.time()[["elapsed"]]
  params <- new.env(parent = emptyenv())
  status <- tryCatch({
    reference <- read_expression(file.path(work, "reference.csv"))
    query <- read_expression(file.path(work, "query.csv"))
    labels <- read.csv(
      file.path(work, "training_labels.csv"), colClasses = "character",
      check.names = FALSE, na.strings = NULL
    )
    sizes <- jsonlite::read_json(file.path(work, "sizes.json"))
    stopifnot(
      identical(rownames(reference), rownames(query)),
      identical(labels$cell_id, colnames(reference)),
      all(grepl("^L[0-9]{3,}$", labels$label)),
      sizes$n_ref == ncol(reference), sizes$n_q == ncol(query)
    )
    if (tool == "SR") {
      result <- score_singler(reference, query, labels$label)
    } else {
      suppressPackageStartupMessages(library(Seurat))
      result <- score_seurat(reference, query, labels$label, params)
    }
    if (!all(is.finite(result$scores))) {
      stop(errorCondition("Non-finite score", class = "nonfinite_scores"))
    }
    write_scores(result$scores, file.path(work, paste0(tool, "_scores.csv")))
    write.csv(result$native, file.path(work, paste0(tool, "_native.csv")), row.names = FALSE)
    list(status = "ok")
  }, error = function(error) {
    codes <- c("insufficient_anchors", "invalid_keys", "nonfinite_scores")
    kind <- class(error)[[1L]]
    list(status = "failed", code = if (kind %in% codes) kind else "scorer_error",
         exception_class = kind)
  })
  peak <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
  status$seconds <- proc.time()[["elapsed"]] - started
  status$peak_bytes <- as.numeric(sub("^VmHWM:[[:space:]]*([0-9]+).*", "\\1", peak)) * 1024
  status$params <- as.list(params)
  jsonlite::write_json(
    status, file.path(work, paste0(tool, "_status.json")),
    auto_unbox = TRUE, digits = NA
  )
}

main <- function(args) {
  if (length(args) == 2L && args[[2L]] %in% c("SR", "SU")) {
    run_tool(args[[1L]], args[[2L]])
  } else if (length(args) == 1L) {
    for (tool in c("SR", "SU")) {
      exit_code <- system2("Rscript", shQuote(c("/opt/m16/score_singler_seurat.R", args[[1L]], tool)))
      if (exit_code != 0L) {
        jsonlite::write_json(
          list(status = "failed", code = "worker_exit", exception_class = "RscriptExit"),
          file.path(args[[1L]], paste0(tool, "_status.json")), auto_unbox = TRUE
        )
      }
    }
  } else {
    stop("Expected a fold directory")
  }
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly = TRUE))
