#!/usr/bin/env bash
# Build our simulator from engine/ into engine/target/site and print its hash.
# Needs Rust and maturin on PATH; PYTHON picks the interpreter.
# This is the unreleased research engine: published models keep running on the
# upstream version that scripts/bootstrap.py installs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../engine"
PYTHON="${PYTHON:-$PWD/../.venv-azm/bin/python}"
wheels="$(mktemp -d)"
trap 'rm -rf "$wheels"' EXIT
maturin build --release --locked -i "$PYTHON" -m sim/py/Cargo.toml --out "$wheels"
rm -rf target/site
"$PYTHON" -I -m zipfile -e "$wheels"/*.whl target/site
sha256sum target/site/antezero_sim/*.so
