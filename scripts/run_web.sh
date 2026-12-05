#!/usr/bin/env bash
# Build and serve the hackathon UI without retraining or running dev predictions.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

if [[ -n "${BANKING_PYTHON:-}" ]]; then
  python_bin="$BANKING_PYTHON"
elif [[ -x .venv/bin/python ]]; then
  python_bin="$project_dir/.venv/bin/python"
else
  python_bin="python3"
fi

for argument in "$@"; do
  if [[ "$argument" == "--help" || "$argument" == "-h" ]]; then
    exec "$python_bin" -B -m web_demo --help
  fi
done

if [[ "$python_bin" == "python3" ]]; then
  python3 -m venv .venv
  python_bin="$project_dir/.venv/bin/python"
fi
"$python_bin" -m pip install -r requirements-web.txt

source_hash="$("$python_bin" -B - <<'PY'
import hashlib
from pathlib import Path
root = Path('frontend')
files = [root / 'index.html', root / 'package.json', root / 'package-lock.json', root / 'vite.config.js']
files += sorted((root / 'src').rglob('*')) + sorted((root / 'public').rglob('*'))
digest = hashlib.sha256()
for path in files:
    if path.is_file():
        digest.update(path.as_posix().encode())
        digest.update(path.read_bytes())
print(digest.hexdigest())
PY
)"
stamp="frontend/dist/.source-hash"
if [[ ! -f frontend/dist/index.html || ! -f "$stamp" || "$(cat "$stamp")" != "$source_hash" ]]; then
  if ! command -v node >/dev/null || ! command -v npm >/dev/null; then
    echo "Install Node.js 22.12+ (with npm), then rerun this command. See WEB_DEMO.md." >&2
    exit 1
  fi
  node -e 'const [major, minor] = process.versions.node.split(".").map(Number); if (!(major === 20 && minor >= 19 || major === 22 && minor >= 12 || major >= 24)) { console.error("Use Node.js 22.12+ or 24+ to build the demo."); process.exit(1); }'
  npm --prefix frontend ci --no-audit --no-fund
  npm --prefix frontend run build
  printf '%s\n' "$source_hash" > "$stamp"
fi

exec "$python_bin" -u -m web_demo "$@"
