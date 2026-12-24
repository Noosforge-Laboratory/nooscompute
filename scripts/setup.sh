#!/usr/bin/env bash
# Creates the project's Python environments and builds the app. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."
venv() { [ -x "$1/bin/python" ] || uv venv -q --python ">=3.12" "$1"; }
venv .venv-bridge && uv pip install -q --python .venv-bridge/bin/python google-colab-cli==0.8.0 pytest
venv .venv-kaggle && uv pip install -q --python .venv-kaggle/bin/python kaggle==2.2.5 six  # six: missing from kaggle's metadata
venv .venv-ml && uv pip install -q --python .venv-ml/bin/python torch numpy pytest jupyterlab ipykernel transformers \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
(cd apps/dashboard && npm ci --silent && npm run build)
cargo build --release -p noos-controller
mkdir -p ~/.local/bin && ln -sfn "$PWD/target/release/noos" ~/.local/bin/noos
echo "Done. Start with: noos"
