#!/bin/bash
# Serve the Wall Explorer at http://localhost:${PORT:-8000}
# (fetch() needs HTTP; opening web/index.html as a file will not load data).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f web/data/ocw.json ] || python3 scripts/prepare_ocw.py
exec python3 -m http.server "${PORT:-8000}" --bind 127.0.0.1 -d web
