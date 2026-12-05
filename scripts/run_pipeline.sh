#!/usr/bin/env bash
# One entry point from a fresh VM clone. Use --resume to continue an existing run.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
skip_setup=0
preview=0
pipeline_arguments=()
for argument in "$@"; do
  case "$argument" in
    --skip-setup) skip_setup=1 ;;
    --dry-run|--help|-h) preview=1; pipeline_arguments+=("$argument") ;;
    *) pipeline_arguments+=("$argument") ;;
  esac
done
if [[ "$preview" -eq 1 ]]; then
  exec "${BANKING_PYTHON:-python3}" -B -m finetuning.pipeline "${pipeline_arguments[@]}"
fi
if [[ "$skip_setup" -eq 0 ]]; then
  bash scripts/setup_t4.sh
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "The virtual environment is missing. Run without --skip-setup." >&2
  exit 1
fi
exec .venv/bin/python -u -m finetuning.pipeline "${pipeline_arguments[@]}"
