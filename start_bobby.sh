#!/usr/bin/env bash
# Start the Bobby window (a desktop application: no browser, no server).
#
#   ./start_bobby.sh                      # the default forecast
#   ./start_bobby.sh configs/x.json       # start from a config
#   ./start_bobby.sh --gridmaker          # only the grid maker
#   ./start_bobby.sh --web                # the browser version (Panel), as before
#
# Python: $BOBBY_PYTHON, else python3 of the active environment.
# PySSC (for the super-sample covariance): $PYSSC_DIR, else ~/PySSC.

HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PY="${BOBBY_PYTHON:-}"
if [ -z "$PY" ]; then
  PY="$(command -v python3)"
fi
PYSSC="${PYSSC_DIR:-$HOME/PySSC}"
[ -d "$PYSSC" ] && export PYTHONPATH="$PYSSC${PYTHONPATH:+:$PYTHONPATH}"

if [[ " $* " != *" --web "* ]] && ! "$PY" -c "import PySide6" 2>/dev/null && ! "$PY" -c "import PyQt6" 2>/dev/null \
   && ! "$PY" -c "import PyQt5" 2>/dev/null; then
  echo "The Bobby window needs Qt for Python. Install it with:  $PY -m pip install PySide6" >&2
  command -v notify-send >/dev/null && notify-send "Bobby" "Install Qt first: $PY -m pip install PySide6"
  exit 1
fi

cd "$HERE"
exec "$PY" gui.py "$@"
