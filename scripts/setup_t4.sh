#!/usr/bin/env bash
# Run on the Google Cloud GPU VM from a clone of this repository.
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA driver tools are unavailable. Run this on the GPU VM with its drivers installed." >&2
  exit 1
fi

nvidia-smi
df -h .
"${BANKING_PYTHON:-python3}" -m venv .venv
source .venv/bin/activate
setup_fingerprint="$(python - <<'PY'
import hashlib
from pathlib import Path
print(hashlib.sha256(Path('requirements-finetune.txt').read_bytes() + Path('scripts/setup_t4.sh').read_bytes()).hexdigest())
PY
)"
if [[ ! -f .venv/.t4-setup-fingerprint ]] || [[ "$(cat .venv/.t4-setup-fingerprint)" != "$setup_fingerprint" ]]; then
  python -m pip install --upgrade pip
  python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
  python -m pip install -r requirements-finetune.txt
  python -m pip check
  python -m finetuning.train --check-env
  printf '%s\n' "$setup_fingerprint" > .venv/.t4-setup-fingerprint
fi
python -m pip check
python -m finetuning.train --check-env

if [[ ! -f .env.local ]]; then
  cp .env.local.example .env.local
fi

echo "Setup complete. Run: source .venv/bin/activate"
echo "Run the full workflow with: bash scripts/run_pipeline.sh --skip-setup"
