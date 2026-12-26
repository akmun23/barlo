#!/usr/bin/env bash
# Build the versioned research patch without modifying the released simulator.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION="${1:?Usage: build.sh NEW_WHEEL_VERSION}"
[[ "$VERSION" =~ ^[a-zA-Z0-9._-]+$ && "$VERSION" != "." && "$VERSION" != ".." ]]
PIN=4475dadcdebca50653143f1a6d8185f82c69ddc3
BASE="$ROOT/.third_party/antezero"
PATCH="$ROOT/patches/antezero-computed-v5-joker-research.patch"
OUT="$ROOT/artifacts/computed/hidden-wheel/$VERSION"
TOOLCHAIN="$ROOT/artifacts/lab/toolchain"
PY="$ROOT/.venv-azm/bin/python"
test "$(git -C "$BASE" rev-parse HEAD)" = "$PIN"
test ! -e "$OUT"
export CARGO_HOME="${CARGO_HOME:-$TOOLCHAIN/cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$TOOLCHAIN/rustup}"
export PATH="$CARGO_HOME/bin:$PATH"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export CARGO_NET_OFFLINE="${CARGO_NET_OFFLINE:-true}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/artifacts/computed/hidden-target}"
MATURIN="$(command -v maturin || true)"
if [[ -z "$MATURIN" ]]; then
    MATURIN="$(find "$TOOLCHAIN/uv" -path '*/bin/maturin' -type f -print -quit)"
fi
test -x "$MATURIN"
WORK="$(mktemp -d /tmp/barlo-research-build.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
git -C "$BASE" archive "$PIN" | tar -xf - -C "$WORK"
(cd "$WORK" && git apply "$PATCH")
(cd "$WORK" && git apply "$ROOT/patches/antezero-research-redeal-test.patch")
case "$VERSION" in
    v6-budget|v7-mechanics|v8-tags|v8-voucher-public|v15-typed-voucher-public|v16-direct-scoring|v18-public-hand-joker) (cd "$WORK" && git apply "$ROOT/patches/antezero-budget-sidecar-v6.patch") ;;
esac
if [[ "$VERSION" == v7-mechanics || "$VERSION" == v8-tags || "$VERSION" == v8-voucher-public || "$VERSION" == v15-typed-voucher-public || "$VERSION" == v16-direct-scoring || "$VERSION" == v18-public-hand-joker ]]; then
    (cd "$WORK" && git apply "$ROOT/patches/antezero-debuffed-card-features.patch")
fi
if [[ "$VERSION" == v8-tags || "$VERSION" == v8-voucher-public || "$VERSION" == v15-typed-voucher-public || "$VERSION" == v16-direct-scoring || "$VERSION" == v18-public-hand-joker ]]; then
    (cd "$WORK" && git apply "$ROOT/patches/antezero-public-tag-context-v8.patch")
fi
if [[ "$VERSION" == v8-voucher-public || "$VERSION" == v15-typed-voucher-public || "$VERSION" == v16-direct-scoring || "$VERSION" == v18-public-hand-joker ]]; then
    (cd "$WORK" && git apply "$ROOT/patches/antezero-public-voucher-visibility.patch")
    (cd "$WORK" && git apply "$ROOT/patches/antezero-voucher-redeal-research.patch")
fi
if [[ "$VERSION" == v15-typed-voucher-public ]]; then
    (cd "$WORK" && git apply "$ROOT/patches/antezero-typed-capacity-v8.patch")
    (cd "$WORK" && git apply "$ROOT/patches/antezero-typed-current-v13.patch")
fi
if [[ "$VERSION" == v16-direct-scoring || "$VERSION" == v18-public-hand-joker ]]; then
    (cd "$WORK" && git apply "$ROOT/patches/antezero-direct-scoring-v16.patch")
fi
if [[ "$VERSION" == v18-public-hand-joker ]]; then
    (cd "$WORK" && git apply "$ROOT/patches/antezero-public-hand-joker-visibility.patch")
fi
cargo test --manifest-path "$WORK/sim/Cargo.toml" -- --test-threads="$CARGO_BUILD_JOBS"
cargo test --manifest-path "$WORK/sim/oracle/Cargo.toml" -- --test-threads="$CARGO_BUILD_JOBS"
mkdir -p "$OUT"
"$MATURIN" build --release --offline -i "$PY" -m "$WORK/sim/py/Cargo.toml" --out "$OUT"
"$PY" -I -m zipfile -e "$(find "$OUT" -maxdepth 1 -name '*.whl' -print -quit)" "$OUT/site"
sha256sum "$PATCH" "$OUT"/*.whl
