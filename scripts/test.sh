#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo test --workspace
(cd bridge && ../.venv-bridge/bin/python -m pytest -q)
.venv-ml/bin/python -m pytest -q python/tests
(cd apps/dashboard && npm test)
