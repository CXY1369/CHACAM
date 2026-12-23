# Installs the pinned R packages for the M16 scorers and records their versions.
cran <- Sys.getenv("M16_CRAN_SNAPSHOT")
bioc_version <- Sys.getenv("M16_BIOC_VERSION")
options(
  repos = c(CRAN = cran),
  HTTPUserAgent = sprintf(
    "R/%s R (%s)", getRversion(),
    paste(getRversion(), R.version["platform"], R.version["arch"], R.version["os"])
  ),
  Ncpus = max(1L, parallel::detectCores() - 1L)
)

install.packages(c("BiocManager", "renv", "remotes"))
install.packages(c("SeuratObject", "Seurat"))
stopifnot(packageVersion("Seurat") == "5.6.0")

BiocManager::install(version = bioc_version, ask = FALSE, update = FALSE)
BiocManager::install(c("SingleR", "scrapper"), ask = FALSE, update = FALSE)

suppressPackageStartupMessages({
  library(Seurat)
  library(SingleR)
})

# Record exactly what was installed.
ip <- installed.packages(fields = "Repository")
write.table(
  ip[, c("Package", "Version", "Repository", "LibPath")],
  "/opt/m16/r-packages.tsv", sep = "\t", quote = FALSE, row.names = FALSE
)
renv::snapshot(
  project = "/opt/m16", library = .libPaths(), lockfile = "/opt/m16/renv.lock",
  type = "all", prompt = FALSE, force = TRUE
)
writeLines(capture.output(sessionInfo()), "/opt/m16/sessionInfo.txt")
