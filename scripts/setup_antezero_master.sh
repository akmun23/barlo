#!/usr/bin/env bash
# Build the pinned AnteZero-master simulator + agent into .venv-azm and install
# barlo editable into it, so that `barlo play / watch / eval` work.
#
# Requirements on Linux/WSL: Python 3.12+ + uv, a recent stable Rust toolchain
# (cargo/rustc), and a C compiler (gcc/clang).
#
# Usage: bash scripts/setup_antezero_master.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_COMMIT="4475dadcdebca50653143f1a6d8185f82c69ddc3"
MASTER="${BARLO_UPSTREAM_DIR:-$ROOT/.third_party/antezero}"
VENV="$ROOT/.venv-azm"
MAIN_PY="$ROOT/.venv/bin/python"

mkdir -p "$(dirname "$MASTER")"
if [ ! -d "$MASTER/.git" ]; then
  git clone https://github.com/namecallfilter/antezero.git "$MASTER"
fi
git -C "$MASTER" fetch origin "$UPSTREAM_COMMIT" --depth 1 || true
git -C "$MASTER" checkout "$UPSTREAM_COMMIT"

if [ ! -x "$VENV/bin/python" ]; then
  if [ -x "$MAIN_PY" ]; then
    uv venv --python "$MAIN_PY" "$VENV"
    PY="$VENV/bin/python"
    SP="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
    "$MAIN_PY" -c 'import site; print(site.getsitepackages()[0])' > "$SP/main.pth"
  else
    uv venv --python "${BARLO_PYTHON:-3.12}" "$VENV"
    uv pip install --python "$VENV/bin/python" "torch>=2.9" "numpy>=2.0"
  fi
fi
PY="$VENV/bin/python"

# Build the Rust simulator extension for this Python.
uv pip install --python "$VENV/bin/python" maturin >/dev/null 2>&1 || uv pip install --python "$PY" maturin >/dev/null 2>&1 || true
cd "$MASTER/sim/py"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/az_target_master}"
"$VENV/bin/python" -m maturin build --release --out "$HOME/azm_wheels" -i "$PY"
uv pip install --python "$PY" --reinstall --no-deps "$HOME"/azm_wheels/antezero_sim-*.whl
uv pip install --python "$PY" pyyaml

# The upstream agent package (policy architecture, observation/action layout,
# evaluator helpers).
cd "$MASTER/agent"
uv pip install --python "$PY" --no-deps -e .

# Install barlo itself into the same environment (provides the `barlo` CLI).
uv pip install --python "$PY" --no-deps -e "$ROOT"

"$PY" - <<'PY'
import antezero_sim as az
from antezero_agent.config import Config
from antezero_agent.env import make_vec_env
from antezero_agent.models import build
import barlo
print("Barlo + AnteZero master environment ready:", az.__name__, "barlo", barlo.__version__)
PY

echo
echo "Install finished. Activate or use directly:"
echo "  .venv-azm/bin/barlo doctor"
echo "  .venv-azm/bin/barlo play --model barlo-green --deck b_green --stake 8 --seed 32000000"
echo "  .venv-azm/bin/barlo watch --model barlo-green --deck b_green --stake 8 --seed 32000000"
