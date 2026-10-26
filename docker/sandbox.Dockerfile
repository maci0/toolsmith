# Compute sandbox: runs untrusted model-written Python + shell (no network at
# runtime, enforced by --network none). Ships the Tier-1 local CLIs so the model
# can act on files/code/data. No man-db (slim) - the model uses `<tool> --help`
# to discover usage, which is the trained reflex anyway.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ripgrep fd-find jq git sqlite3 pandoc tree less coreutils \
    && ln -s "$(command -v fdfind)" /usr/local/bin/fd \
    && pip install --no-cache-dir ast-grep-cli yq \
        numpy pandas requests python-dateutil beautifulsoup4 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 sandbox
USER sandbox
WORKDIR /work
ENTRYPOINT []
