"""Launch native Streamlit without a frontend build or a FastAPI server."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent


def command(args):
    result = [sys.executable, "-m", "streamlit", "run", str(ROOT / "streamlit_app.py"),
              "--server.address=" + args.host, "--server.port=" + str(args.port),
              "--server.headless=true", "--browser.gatherUsageStats=false",
              "--theme.base=light", "--theme.primaryColor=#15765e", "--theme.backgroundColor=#ffffff",
              "--theme.secondaryBackgroundColor=#f5f7f8", "--theme.textColor=#142e39"]
    if args.cloud_shell:
        if not os.environ.get("WEB_HOST"):
            raise ValueError("--cloud-shell must run in a plain Cloud Shell terminal, where WEB_HOST is set.")
        result += ["--browser.serverAddress=localhost", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
    result += ["--", "--env-file", str(args.env_file.resolve())]
    if args.preview:
        result.append("--preview")
    if args.today:
        result += ["--today", args.today]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Launch the Streamlit banking agent; preview needs no GPU or credentials")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--preview", action="store_true", help="Scripted examples only; no trained LLM")
    parser.add_argument("--cloud-shell", action="store_true", help="Use Google's Web Preview proxy settings")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--today")
    args = parser.parse_args(argv)
    try:
        return subprocess.call(command(args), cwd=ROOT)
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
