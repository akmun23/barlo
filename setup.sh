#!/usr/bin/env bash
# One-command Barlo setup (Linux / macOS / WSL). See scripts/bootstrap.py.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found; installing it to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if command -v python3 >/dev/null 2>&1; then
  exec python3 "$ROOT/scripts/bootstrap.py" "$@"
fi
exec uv run --no-project --python 3.12 python "$ROOT/scripts/bootstrap.py" "$@"
