# Source from Bash for the local research scripts. Frozen wheel paths are
# prepended by individual experiments; the default is the existing lab wheel.
_BARLO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${_BARLO_ROOT}/artifacts/computed/site:${_BARLO_ROOT}/scripts:${_BARLO_ROOT}/artifacts/imitate"
export OMP_NUM_THREADS=4
unset _BARLO_ROOT
