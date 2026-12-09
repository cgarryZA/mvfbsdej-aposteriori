#!/usr/bin/env bash
# Install the pinned packages, the bundled estimator wheel and the mvfbsdej package into one
# interpreter. Called by run.sh.
#
#   bash deps/install.sh PYTHON [REQUIREMENTS]
#
# REQUIREMENTS is a pip requirements file relative to the repository root, requirements.txt by default;
# requirements-lock.txt pins every package of the tested Linux environment. If TORCH_INDEX_URL is set, the pinned
# torch is installed from that index first, replacing a build of that version that is already installed.
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 PYTHON [REQUIREMENTS]" >&2
  exit 2
fi
PY="$1"
case "$PY" in
  */*) PY="$(cd "$(dirname "$PY")" && pwd -P)/$(basename "$PY")" ;;
esac
REQ="${2:-requirements.txt}"
cd "$(dirname "$0")/.."

if [ -n "${TORCH_INDEX_URL:-}" ]; then
  if ! torch_pin="$(grep -m1 '^torch==' "$REQ")"; then
    echo "$0: TORCH_INDEX_URL is set but $REQ has no 'torch==' line" >&2
    exit 1
  fi
  # An installed build satisfies the pin whatever its local tag (2.6.0+cpu satisfies torch==2.6.0), so pip would
  # keep it instead of switching. The installed wheel is replaced first; the second command then resolves the
  # dependencies of the new build from the same index.
  if "$PY" -c "import importlib.metadata as m; m.version('torch')" 2>/dev/null; then
    "$PY" -m pip install --force-reinstall --no-deps "$torch_pin" --index-url "$TORCH_INDEX_URL"
  fi
  "$PY" -m pip install "$torch_pin" --index-url "$TORCH_INDEX_URL"
fi
# The lock pins every dependency, so it is installed with --no-deps and pip check afterwards fails if it misses one.
lock=0
[ "$(basename "$REQ")" = requirements-lock.txt ] && lock=1
if [ "$lock" = 1 ]; then
  "$PY" -m pip install --no-deps -r "$REQ"
else
  "$PY" -m pip install -r "$REQ"
fi
"$PY" -m pip install --no-index --no-deps --force-reinstall deps/fbsdej_certify-0.1.2-py3-none-any.whl
"$PY" -m pip install -e .
if [ "$lock" = 1 ]; then
  "$PY" -m pip check
fi
