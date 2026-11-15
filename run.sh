#!/usr/bin/env bash
# IEM Measure launcher for Linux / macOS: creates .venv on first run, then starts the app.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python -m iem_measure "$@"
