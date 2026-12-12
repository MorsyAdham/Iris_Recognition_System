#!/bin/sh
# Start the iris recognition app and open it in the browser. Ctrl+C stops it.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "No .venv found. Set it up first:"
    echo "    python3 -m venv .venv"
    echo "    .venv/bin/python -m pip install -r requirements.txt"
    exit 1
fi
exec .venv/bin/python -m iris.app "$@"
