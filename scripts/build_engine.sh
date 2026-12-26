#!/usr/bin/env bash
# Build our simulator from engine/ into engine/target/site and print its hash.
# Needs only Rust. This is the unreleased research engine: published models keep
# running on the upstream version that scripts/bootstrap.py installs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../engine"
built="${CARGO_TARGET_DIR:-$PWD/target}/release/libantezero_sim.so"
cargo build --release --locked -p antezero-sim --features pyo3/extension-module
rm -rf target/site
mkdir -p target/site/antezero_sim
cp "$built" target/site/antezero_sim/antezero_sim.abi3.so
echo 'from .antezero_sim import *' > target/site/antezero_sim/__init__.py
sha256sum target/site/antezero_sim/*.so
