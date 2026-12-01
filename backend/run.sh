#!/usr/bin/env bash
# One-command start: creates the virtual environment on first run, then serves the app.
set -euo pipefail
started_in="$PWD"
cd "$(dirname "$0")"
# Let EMOTION_PYTHON import modules from the repo root and from wherever this was started.
export PYTHONPATH="$started_in:$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
[ -x .venv/bin/python ] || python3 -m venv .venv
if ! .venv/bin/python -c "import fastapi, uvicorn, multipart, httpx, PIL" 2>/dev/null; then
  echo "Installing backend requirements…"
  .venv/bin/pip install --quiet -r requirements.txt
fi
exec .venv/bin/python -m attunement
