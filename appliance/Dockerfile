# Official nightly image plus the Python files changed in this branch. Built by appliance/build.sh.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY base.sha256 new.sha256 /opt/appliance/
COPY tree/ /opt/appliance/tree/
RUN set -eu; \
    site=$(python3 -c 'import importlib.util, os; print(os.path.dirname(os.path.dirname(importlib.util.find_spec("vllm").origin)))'); \
    cd "$site"; \
    sha256sum -c --quiet /opt/appliance/base.sha256; \
    cp -R /opt/appliance/tree/. .; \
    sha256sum -c --quiet /opt/appliance/new.sha256; \
    cut -c67- /opt/appliance/new.sha256 | xargs python3 -m py_compile; \
    rm -rf /opt/appliance/tree
