#!/usr/bin/env bash
# Rebuild every figure, table and number of the report from the results shipped in results/.
# CPU only, any machine, about a minute. No GPU, no model download.
#
#   ./reproduce_figures.sh
#
# Outputs: results/reports/density.json, report/build/figures/*.pdf|png, report/build/generated/*.tex and, if a
# LaTeX engine (tectonic, or pdflatex) is installed, report/build/report.pdf.
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv-report/bin/python
if [ ! -x "$PY" ]; then
  echo "== creating .venv-report (Python 3.11, numpy/pandas/scipy/matplotlib)"
  if command -v uv >/dev/null; then
    uv venv -q .venv-report --python 3.11
    uv pip install -q --python .venv-report -r report/requirements-report.txt
  else
    python3 -m venv .venv-report
    .venv-report/bin/pip install -q -r report/requirements-report.txt
  fi
fi

echo "== density analysis from the per-question tables (results/table)"
"$PY" scripts/density_report.py

echo "== figures, tables and numbers for the report"
"$PY" report/make_report.py

echo "== PDF"
cd report
if command -v tectonic >/dev/null; then
  tectonic -X compile report.tex --outdir build >/dev/null && echo "report/build/report.pdf"
elif command -v pdflatex >/dev/null; then
  mkdir -p build
  for _ in 1 2; do pdflatex -interaction=nonstopmode -output-directory build report.tex >/dev/null; done
  echo "report/build/report.pdf"
else
  echo "No LaTeX engine found; figures and tables are in report/build/. Install tectonic or pdflatex for the PDF."
fi
