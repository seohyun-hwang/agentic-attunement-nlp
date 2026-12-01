#!/usr/bin/env bash
# One-command start: creates the virtual environment on first run, then serves the app.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install --quiet -r requirements.txt
fi
exec .venv/bin/python -m attunement
