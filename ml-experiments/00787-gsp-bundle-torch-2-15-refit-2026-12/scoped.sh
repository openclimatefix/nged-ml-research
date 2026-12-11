#!/bin/bash
# Experiment 787: run one Python command in a memory-capped systemd scope on slot F's cores (16-23).
# usage: scoped.sh [MEM_CAP] SCRIPT [args]; MEM_CAP defaults to 16G. Run from the worktree root.
set -eu
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
source ml-experiments/00524*/env.sh
# The PYTHONPATH of env.sh (every experiment folder) is near the 128 KB limit of one environment
# string, and systemd-run fails with "Argument list too long". Use one folder of symlinks instead.
LINKS="$PWD/.claude/scratch/pypath"
mkdir -p "$LINKS"
for f in ml-experiments/*/*.py ml-experiments/*/*.csv ml-experiments/*/*.json ml-experiments/*/*.parquet ml-experiments/*/*.txt ml-experiments/*/*.yaml; do [ -f "$f" ] || continue; ln -sf "$PWD/$f" "$LINKS/$(basename "$f")"; done
export PYTHONPATH="$LINKS"
CAP=16G
case "$1" in *G) CAP=$1; shift ;; esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
export MLFLOW_DISABLE_AGENT_HINT=1
# The scope inherits this environment; PYTHONPATH is too long to pass as an `env` argument.
exec systemd-run --user --scope -q -p MemoryMax="$CAP" -p MemorySwapMax=0 -p OOMPolicy=continue \
  taskset -c "${CORES:?set CORES, e.g. 28-31}" .venv/bin/python "$@"
