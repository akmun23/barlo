#!/usr/bin/env bash
# Backwards-compatible wrapper; setup.sh -> scripts/bootstrap.py does everything.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/setup.sh" "$@"
