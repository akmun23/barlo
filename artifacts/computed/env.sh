# Source from Bash for the local research scripts: our engine (built by
# scripts/build_engine.sh) with its agent package, and the pipeline.
_BARLO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${_BARLO_ROOT}/engine/target/site:${_BARLO_ROOT}/engine/agent/src:${_BARLO_ROOT}/scripts:${_BARLO_ROOT}/artifacts/imitate:${_BARLO_ROOT}/src"
export OMP_NUM_THREADS=4
unset _BARLO_ROOT
