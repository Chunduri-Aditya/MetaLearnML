#!/usr/bin/env bash
set -euo pipefail

VENV_PATH="${1:-.venv}"

# The pinned libraries need Python 3.11. A bare python3 can be any version, so it is never used.
OLD_PYTHON="${VENV_PATH}/bin/python"
if [ -e "${OLD_PYTHON}" ] || [ -L "${OLD_PYTHON}" ]; then
  # An environment from an earlier run. One that already has Python 3.11 is kept as it is.
  # Any other is left alone too: creating one over it would keep the old interpreter, also
  # when that interpreter is gone by now.
  if ! "${OLD_PYTHON}" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' 2>/dev/null; then
    echo "[ERROR] ${VENV_PATH} has no working Python 3.11. Move it away or pass another path, then run this script again." >&2
    exit 1
  fi
# A python3.11 that is on the PATH but does not run, such as an inactive pyenv shim, counts as missing.
elif python3.11 -c '' >/dev/null 2>&1; then
  python3.11 -m venv "${VENV_PATH}"
elif command -v uv >/dev/null 2>&1; then
  uv venv --seed --python 3.11 "${VENV_PATH}"
else
  echo "[ERROR] Python 3.11 is required. Install python3.11 or uv, then run this script again." >&2
  exit 1
fi

if ! "${VENV_PATH}/bin/pip" install --upgrade pip setuptools wheel; then
  echo "[WARN] Could not upgrade pip/setuptools/wheel. Continuing with existing tooling."
fi

if ! "${VENV_PATH}/bin/pip" install -r requirements-dev.txt; then
  echo "[ERROR] Dependency installation failed. Check network access and retry."
  exit 1
fi

echo "Setup complete."
echo "Activate with: source ${VENV_PATH}/bin/activate"
echo "Run tests with: ${VENV_PATH}/bin/pytest -q"
