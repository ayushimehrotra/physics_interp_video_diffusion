#!/usr/bin/env bash
# Build the two project venvs from the frozen requirement sets.
# Must run on a compute node: the login node's proxy blocks PyPI.
#   sbatch --account=mrs_2 --qos=h200_dev ... envs/build_envs.sh
set -uo pipefail

ENVS="${ENVS:-$HOME/envs}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$ENVS"

echo "== host: $(hostname) =="
for h in https://pypi.org/simple/ https://download.pytorch.org/whl/cu128/ https://github.com; do
  printf '%-48s %s\n' "$h" "$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -I "$h")"
done

# --- uv -------------------------------------------------------------------
if ! command -v uv >/dev/null; then
  python3 -m pip install --user -q uv || { echo "FATAL: cannot install uv"; exit 1; }
fi
uv --version
uv python install 3.11 3.12 || echo "WARN: uv python install failed; falling back to system interpreters"

PY311="$(uv python find 3.11 2>/dev/null || command -v python3.11)"
PY312="$(uv python find 3.12 2>/dev/null || command -v python3.12)"
echo "py3.11 -> ${PY311:-MISSING}"
echo "py3.12 -> ${PY312:-MISSING}"

# --- physics_venv (py3.12, torch 2.8.0+cu128) ------------------------------
if [ -n "${PY312:-}" ] && [ ! -x "$ENVS/physics_venv/bin/python" ]; then
  uv venv --python "$PY312" "$ENVS/physics_venv" || exit 1
  uv pip install --python "$ENVS/physics_venv/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r "$HERE/physics_venv_freeze.txt" || echo "ERROR: physics_venv install failed"
fi
"$ENVS/physics_venv/bin/python" -c \
  "import torch,diffusers,transformers;print('physics_venv OK: torch',torch.__version__,'cuda',torch.cuda.is_available(),'| diffusers',diffusers.__version__,'| transformers',transformers.__version__)" \
  2>&1 | tail -3

# --- kubric_venv (py3.11, bpy 4.3, numpy 1.26) -----------------------------
# The freeze pins kubric itself as `kubric-secondly @ file:///root/src/kubric`, a path that does
# not exist here. Drop that line; install the kubric source separately if KUBRIC_SRC is set.
if [ -n "${PY311:-}" ] && [ ! -x "$ENVS/kubric_venv/bin/python" ]; then
  grep -v '^kubric-secondly @ file://' "$HERE/kubric_venv_freeze.txt" > "$ENVS/kubric_reqs.txt"
  uv venv --python "$PY311" "$ENVS/kubric_venv" || exit 1
  uv pip install --python "$ENVS/kubric_venv/bin/python" -r "$ENVS/kubric_reqs.txt" \
    || echo "ERROR: kubric_venv install failed"
  if [ -n "${KUBRIC_SRC:-}" ] && [ -d "${KUBRIC_SRC:-}" ]; then
    uv pip install --python "$ENVS/kubric_venv/bin/python" --no-deps "$KUBRIC_SRC"
  else
    echo "NOTE: KUBRIC_SRC unset/missing -- kubric package itself NOT installed"
  fi
fi
"$ENVS/kubric_venv/bin/python" -c \
  "import bpy,pybullet,numpy;print('kubric_venv OK: bpy',bpy.app.version_string,'| numpy',numpy.__version__)" \
  2>&1 | tail -3

echo "== done: $ENVS =="
