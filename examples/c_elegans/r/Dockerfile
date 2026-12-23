# Build chacam-m16-r-env from Dockerfile.env and check its ID against the digest below before
# building with --platform linux/arm64 --pull=false --network=none.
# Pass the resulting full image ID to constraint_benchmark.py --r-image-id.
FROM chacam-m16-r-env@sha256:54fd9387f1534178279a492e41b651ad82c13510e62d55a9aba0c597cbe492aa
COPY score_singler_seurat.R /opt/m16/
