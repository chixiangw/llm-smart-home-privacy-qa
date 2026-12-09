#!/usr/bin/env bash
# Set up the environment without Docker. Installs uv (https://docs.astral.sh/uv/) if it is missing,
# then Python 3.12.6 and the exact package versions in uv.lock into .venv/ in this folder.
# Afterwards, run ./test.sh (about 1 minute) and ./reproduce.sh (about 5 minutes).
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found; installing uv 0.11.21 into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/0.11.21/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --frozen --extra notebook

# Kaleido writes the figures with Chrome or Chromium. If none is installed, download a copy
# into the environment (.venv/).
# The search is Kaleido's own (it also reads BROWSER_PATH).
if ! .venv/bin/python -c "import sys; from choreographer.browsers.chromium import Chromium; sys.exit(0 if Chromium.find_browser(skip_local=False) else 1)" 2>/dev/null; then
  echo "No Chrome or Chromium found; downloading one for Kaleido"
  .venv/bin/plotly_get_chrome -y
fi

./test.sh
