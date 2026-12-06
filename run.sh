#!/usr/bin/env bash
# One-command launcher: creates a private virtualenv on first run, then starts the app.
set -e
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "ffmpeg is required. Install it:  sudo apt install ffmpeg   |   brew install ffmpeg"; exit 1; }
PY=$(command -v python3 || command -v python) || { echo "Python 3.9+ is required."; exit 1; }
if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up (one time)…"
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt
fi
exec .venv/bin/python -m rebass_studio "$@"
