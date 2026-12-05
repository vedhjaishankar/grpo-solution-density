#!/usr/bin/env bash
# Recompute the density analysis from the per-question results in results/table/ and draw every figure as a PNG
# in figures/. CPU only, any machine with Python 3.11, under a minute. No GPU, no model download.
#
#   ./reproduce_figures.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv-analysis/bin/python
if [ ! -x "$PY" ]; then
  echo "== creating .venv-analysis (Python 3.11: numpy, pandas, scipy, matplotlib)"
  if command -v uv >/dev/null; then
    uv venv -q .venv-analysis --python 3.11
    uv pip install -q --python .venv-analysis -r analysis/requirements.txt
  else
    python3 -m venv .venv-analysis
    .venv-analysis/bin/pip install -q -r analysis/requirements.txt
  fi
fi

echo "== density analysis (results/table -> results/reports/density.json)"
"$PY" scripts/density_report.py

echo "== figures"
"$PY" analysis/make_figures.py
