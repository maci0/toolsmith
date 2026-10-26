# App image (data/orchestration plane). Runs trace-gen, filtering, dataset build,
# the agent loop, and spawns MCP servers INSIDE this container (node + uvx), so
# nothing runs on the host. Code/web sandboxes are sibling containers launched
# via the mounted docker socket (docker-out-of-docker).
#
# GPU work (train_sft / train_grpo / train_longctx / model inference in
# eval+serve) runs in a separate CUDA image, see docker-compose.yml `trainer`.
FROM python:3.12-slim

# node/npx for JS MCP servers; git for some servers; uv/uvx for Python MCP servers
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates gnupg git \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y nodejs \
    && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app
COPY pyproject.toml ./
COPY toolsmith ./toolsmith
RUN uv pip install --system -e ".[data]"

# non-root would break docker.sock access without extra group plumbing; this is a
# dev/build image. ponytail: run rootless docker or a socket proxy if this ships.
ENTRYPOINT ["python", "-m"]
CMD ["toolsmith.generate_traces", "--help"]
