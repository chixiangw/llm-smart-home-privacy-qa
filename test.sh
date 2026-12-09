#!/usr/bin/env bash
# Check that the environment works: package versions, data, one computed value, one figure file.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
$PYTHON analysis/check_environment.py
