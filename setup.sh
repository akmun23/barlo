#!/usr/bin/env bash
# One-command setup for Barlo: builds the simulator backend and downloads a model.
# Usage: ./setup.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found; installing it to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
  echo "Rust (cargo + rustc) is required. Install it from https://rustup.rs and rerun ./setup.sh" >&2
  exit 1
fi

bash scripts/setup_antezero_master.sh

.venv-azm/bin/barlo download barlo-green --yes

echo
echo "Setup complete. Try:"
echo "  ./barlo play    # stream a simulated game in the terminal"
echo "  ./barlo watch   # play in a browser replay viewer"
echo "  ./barlo doctor  # check the environment"
echo
echo "See README.md or ./barlo --help for more."
