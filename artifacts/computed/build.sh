#!/usr/bin/env bash
# Reconstruct a named, hash-pinned research generation. Never install or activate.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION="${1:?Usage: build.sh GENERATION verify|build [BUILD_ID]}"
MODE="${2:?Specify verify or build}"
PIN=4475dadcdebca50653143f1a6d8185f82c69ddc3
BASE="$ROOT/.third_party/antezero"
TOOLCHAIN="$ROOT/artifacts/lab/toolchain"
PY="$ROOT/.venv-azm/bin/python"

# The order and content, not a mutable "latest" path, identify the source.
PATCHES=(
'fb2d115b81d044d497b2325face2545cd149549e81249b0a3e4e60c5d227f11b antezero-computed-v5-joker-research.patch'
'0b523db3cca2a9e633deaa3a18b42cc1dd1bcf0511e9f8120a0190f2e3cfa3e4 antezero-research-redeal-test.patch'
'c18d94cac251747887be14cafc14c4e40cf239cc8ea0b76670ad3240bc19de02 antezero-budget-sidecar-v6.patch'
'5bdf65ab01f0344af646f612c9231227184dbd1d8bc8abdefc56b37ac22291f2 antezero-debuffed-card-features.patch'
'3fd147acf7bed968228c5e80211e3fe13a3a1a29ba8a30e5d3d6c90912ac16cc antezero-public-tag-context-v8.patch'
'47913126a4e3a8a206b7f276fb94f8289031c3124daa6d8b0a5224ce66b67228 antezero-public-voucher-visibility.patch'
'6bb82bef29e234d594e572b63e068cbd07a1440bedec632f0ba48f5c579ad287 antezero-voucher-redeal-research.patch'
'b1a64d35ecad5679024c88f3611f9eae729fb4717bdc2fb9ef7c98cac5f5aba1 antezero-direct-scoring-v16.patch'
'affd4735a10be3cb4adbc22a727e063b7a06fe9e5ccfca76328b730a7495dea8 antezero-public-hand-joker-visibility.patch'
'58a91a99223259c305e3612924b0361a014a651257282599ed14fdfbab809893 antezero-public-stone-target-v19-research.patch'
)
case "$VERSION" in
    v19-public-stone-target)
        STATUS=qualified-source
        EXPECTED_SOURCE=8d65f48286ca976cf5a32af11cbaf068c82d80e60ea0821aff39d32c8a58fb93
        REFERENCE_NATIVE=dd2757a1bf6eb6809ce559ea66392c68ee98f71289b110dd4a303d1c155a1844
        REFERENCE_WHEEL=021ba72762f6dc887744b727e4203bafb4305c9b37df4a05a630b4fd5e4848b6
        ;;
    v20-preview-lifecycle)
        STATUS=dormant-candidate
        PATCHES+=('7589cd6296236f873bc40a5802cc895cab186c1702b0a7223dd806cbc8942074 antezero-preview-lifecycle-v19-research.patch')
        # The final source adds a test-only assertion correction after the reference build.
        EXPECTED_SOURCE=1bfcb8f41dab0f05abe6924f20bf35d8b3723818ca43cabaadf26522f365578d
        REFERENCE_BUILD_SOURCE=6cb6d1f4dad07e102ff1c2b22a816b40802eb3e91f8109f8dba9ab92dcc04843
        REFERENCE_NATIVE=986471b321cb6d4c3e41f22a824664b82b2bcfd54adbafd9d29f5d0e3d2fd33b
        REFERENCE_WHEEL=6c81e07c62c6ddebaebf1aea8e8c53bb2ac72374b4eb6ea9622c1815f3badf79
        ;;
    *) echo "Unknown research generation: $VERSION" >&2; exit 2 ;;
esac
[[ "$MODE" == verify || "$MODE" == build ]] || { echo "Invalid build mode" >&2; exit 2; }
if [[ "$MODE" == build ]]; then
    BUILD_ID="${3:?An explicit new BUILD_ID is required; the qualified wheel is immutable}"
    [[ "$BUILD_ID" =~ ^[a-zA-Z0-9._-]+$ && "$BUILD_ID" != "." && "$BUILD_ID" != ".." ]]
    OUT="$ROOT/artifacts/computed/hidden-wheel/$VERSION-rebuild-$BUILD_ID"
    test ! -e "$OUT"
fi
test "$(git -C "$BASE" rev-parse "$PIN^{commit}")" = "$PIN"
WORK="$(mktemp -d /tmp/barlo-research-build.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
git -C "$BASE" archive "$PIN" | tar -xf - -C "$WORK"
echo "generation $VERSION"
echo "status $STATUS"
echo "base $PIN"
for item in "${PATCHES[@]}"; do
    read -r expected patch <<<"$item"
    test "$(sha256sum "$ROOT/patches/$patch" | cut -d' ' -f1)" = "$expected"
    (cd "$WORK" && git apply --check "$ROOT/patches/$patch" && git apply "$ROOT/patches/$patch")
    echo "patch $expected $patch"
done
SOURCE="$(cd "$WORK" && find . -type f -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
echo "source $SOURCE"
test "$SOURCE" = "$EXPECTED_SOURCE"
echo "reference_build_source ${REFERENCE_BUILD_SOURCE:-$EXPECTED_SOURCE}"
echo "reference_native $REFERENCE_NATIVE"
echo "reference_wheel $REFERENCE_WHEEL"
if [[ "$MODE" == verify ]]; then
    # Compare any surviving exact artifact, without replacing or loading it.
    SITE="$ROOT/artifacts/computed/hidden-wheel/$VERSION"
    if [[ -d "$SITE" ]]; then
        so=("$SITE"/site/antezero_sim/*.so)
        wheel=("$SITE"/*.whl)
        test "${#so[@]}" -eq 1 && test "${#wheel[@]}" -eq 1
        test "$(sha256sum "${so[0]}" | cut -d' ' -f1)" = "$REFERENCE_NATIVE"
        test "$(sha256sum "${wheel[0]}" | cut -d' ' -f1)" = "$REFERENCE_WHEEL"
        echo "existing artifact hashes verified"
    fi
    exit 0
fi
export CARGO_HOME="${CARGO_HOME:-$TOOLCHAIN/cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$TOOLCHAIN/rustup}"
export PATH="$CARGO_HOME/bin:$PATH"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"
export CARGO_NET_OFFLINE=true
export PYO3_PYTHON="$PY"
MATURIN="$(command -v maturin || true)"
if [[ -z "$MATURIN" ]]; then
    MATURIN="$(find "$TOOLCHAIN/uv" -path '*/bin/maturin' -type f -print -quit)"
fi
test -x "$MATURIN"
mkdir "$OUT"
# Receipt records exact reconstructed source and build environment, then actual
# rebuilt native/wheel hashes. Different toolchains may produce different bytes.
{
    echo "generation $VERSION"
    echo "status $STATUS"
    echo "base $PIN"
    printf 'patch %s\n' "${PATCHES[@]}"
    echo "source $SOURCE"
    echo "reference_build_source ${REFERENCE_BUILD_SOURCE:-$EXPECTED_SOURCE}"
    echo "reference_native $REFERENCE_NATIVE"
    echo "reference_wheel $REFERENCE_WHEEL"
    echo "cargo_build_jobs $CARGO_BUILD_JOBS"
    echo "CARGO_HOME $CARGO_HOME"
    echo "RUSTUP_HOME $RUSTUP_HOME"
    echo "RUSTFLAGS ${RUSTFLAGS:-}"
    echo "target_flags ${CARGO_ENCODED_RUSTFLAGS:-}"
    rustc -Vv
    cargo -V
    "$MATURIN" --version
    "$PY" --version
    uname -sm
} >"$OUT/source-build.receipt"
# Use a private build target, do not mix objects or patch trees.
export CARGO_TARGET_DIR="$WORK/target"
cargo test --manifest-path "$WORK/Cargo.toml" --workspace -- --test-threads="$CARGO_BUILD_JOBS"
"$MATURIN" build --release --offline -i "$PY" -m "$WORK/sim/py/Cargo.toml" --out "$OUT"
wheel=("$OUT"/*.whl)
test "${#wheel[@]}" -eq 1
"$PY" -I -m zipfile -e "${wheel[0]}" "$OUT/site"
so=("$OUT"/site/antezero_sim/*.so)
test "${#so[@]}" -eq 1
{
    echo "rebuilt_native $(sha256sum "${so[0]}" | cut -d' ' -f1)"
    echo "rebuilt_wheel $(sha256sum "${wheel[0]}" | cut -d' ' -f1)"
    echo "research rebuild only; explicit independent qualification required; never activated"
} >>"$OUT/source-build.receipt"
cat "$OUT/source-build.receipt"
