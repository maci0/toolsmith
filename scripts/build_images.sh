#!/usr/bin/env bash
# Build the two sandbox images. Run once before generate_traces.py / serve.py.
set -euo pipefail
cd "$(dirname "$0")/../docker"

docker build -t toolsmith-sandbox:latest -f sandbox.Dockerfile .
docker build -t toolsmith-netbox:latest  -f netbox.Dockerfile  .

echo "built: toolsmith-sandbox:latest, toolsmith-netbox:latest"
