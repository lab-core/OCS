#!/usr/bin/env bash
# Set up a local virtual environment for the OCS repo and sanity-check it.
# Run this from the repo root: bash setup_env.sh
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR="$HOME/venv/ppa"

echo "== Creating the venv at $VENV_DIR (Python 3.11+ required) =="
mkdir -p "$(dirname "$VENV_DIR")"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip

echo "== Installing udagger (core package + test/analysis extras) =="
pip install -e ".[test,analysis]"

echo "== Installing adwords and ppa example requirements (torch, gurobipy, pyomo) =="
pip install -r adwords/requirements.txt -r ppa/requirements.txt

echo "== Checking Gurobi can solve a model =="
python -c "import gurobipy; m = gurobipy.Model(); m.optimize(); print('Gurobi OK, version', gurobipy.gurobi.version())"

echo "== Running the fast test suites =="
pytest tests -q
PYTHONPATH="$PWD:$PWD/ppa" pytest ppa -q

echo
echo "Setup complete. The environment lives at $VENV_DIR"
echo "Point Spyder's Python interpreter at: $VENV_DIR/bin/python"
