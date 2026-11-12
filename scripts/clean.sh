#!/usr/bin/env bash
# Remove the stack, its volumes and everything the pipeline generated, to start from nothing.
# Committed files (including reports/) are not touched.
set -euo pipefail
cd "$(dirname "$0")/.."
docker compose --profile serve down -v --remove-orphans
rm -rf .runtime serving/model
echo "Clean. Run ./scripts/run_all.sh for a fresh run."
