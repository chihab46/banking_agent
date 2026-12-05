#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
python_bin="${BANKING_PYTHON:-$project_dir/.venv/bin/python}"
for argument in "$@"; do
  if [[ "$argument" == "--help" || "$argument" == "-h" ]]; then
    exec "${BANKING_PYTHON:-python3}" -B -m streamlit_demo.launcher --help
  fi
done
if [[ ! -x "$python_bin" ]]; then
  python3 -m venv .venv
  python_bin="$project_dir/.venv/bin/python"
fi
"$python_bin" -m pip install -r requirements-streamlit.txt
exec "$python_bin" -u -m streamlit_demo.launcher "$@"
