# Network sandbox: runs run_tool.py (web_search/web_fetch, pooled) AND disposable
# shell_exec with network=true. Ships the networked CLIs (curl/wget/git/gh/httpie)
# plus the local ones, so shell commands work with or without a pipe to the web.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash curl wget git jq ripgrep fd-find ca-certificates gnupg \
    && ln -s "$(command -v fdfind)" /usr/local/bin/fd \
    && (curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
          | dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg) \
    && echo "deb [signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
          > /etc/apt/sources.list.d/github-cli.list \
    && apt-get update && apt-get install -y --no-install-recommends gh \
    && pip install --no-cache-dir requests trafilatura ddgs httpie ast-grep-cli \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10002 netbox
COPY run_tool.py /app/run_tool.py
USER netbox
WORKDIR /app
ENTRYPOINT []
