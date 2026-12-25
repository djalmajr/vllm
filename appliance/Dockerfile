# Official nightly image plus the files changed in this branch. Built by appliance/build.sh.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY patch-flashinfer.py prebuild-flashinfer.py /opt/appliance/
# Parallel compile jobs. Some units need 7 GB each.
ARG MAX_JOBS=4
# 12.0f is the target FlashInfer picks for the RTX PRO 6000 with CUDA 12.9 or newer.
RUN set -eu; \
    python3 /opt/appliance/patch-flashinfer.py; \
    build=$(mktemp -d); \
    FLASHINFER_WORKSPACE_BASE="$build" FLASHINFER_CUDA_ARCH_LIST=12.0f \
        python3 /opt/appliance/prebuild-flashinfer.py; \
    rm -rf "${build:?}"
COPY base.sha256 new.sha256 added.txt /opt/appliance/
COPY tree/ /opt/appliance/tree/
RUN set -eu; \
    site=$(python3 -c 'import importlib.util, os; print(os.path.dirname(os.path.dirname(importlib.util.find_spec("vllm").origin)))'); \
    cd "$site"; \
    sha256sum -c --quiet /opt/appliance/base.sha256; \
    while IFS= read -r f; do [ ! -e "$f" ] || { echo "$f is already in the base image" >&2; exit 1; }; done < /opt/appliance/added.txt; \
    cp -R /opt/appliance/tree/. .; \
    sha256sum -c --quiet /opt/appliance/new.sha256; \
    cut -c67- /opt/appliance/new.sha256 | grep '\.py$' | xargs python3 -m py_compile; \
    rm -rf /opt/appliance/tree
