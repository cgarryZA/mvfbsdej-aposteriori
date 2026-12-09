#!/usr/bin/env bash
# Reproduce the paper's numerical results.
set -eu

usage() {
  cat <<'EOF'
Usage: ./run.sh [--rescore | --retrain | --compare | --check-lsmc-selection | --help]

./run.sh
    Install or refresh the dependencies in .venv/ and show this help.
    First-time setup requires uv.

./run.sh --rescore
    Score the saved checkpoints again and reuse the closed-form results.

./run.sh --retrain
    Rerun the paper's studies and fit new checkpoints. LSMC uses the frozen
    configuration from the paper.

./run.sh --compare
    Report how rerun/results/ differs from the saved results/: structural
    mismatches, and the numerical differences in cohort scores and other
    JSON and NPZ outputs. Exits with status 1 on a structural mismatch only.

./run.sh --check-lsmc-selection
    Repeat the LSMC tuning on the development seeds, print any differences
    from the paper's settings and save the run in rerun-lsmc-selection/.

./run.sh --help
    Show this help.

--rescore and --retrain replace rerun/ when they succeed;
--check-lsmc-selection replaces rerun-lsmc-selection/.
See REPRODUCING.md for requirements and outputs.
EOF
}

usage_error() {
  echo "run.sh: $1" >&2
  echo "Run ./run.sh --help for usage." >&2
  exit 2
}

(( $# <= 1 )) || usage_error "give at most one option"

mode=setup
if (( $# == 1 )); then
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --rescore|--retrain|--compare|--check-lsmc-selection)
      mode="${1#--}"
      ;;
    *)
      usage_error "unknown option '$1'"
      ;;
  esac
fi

cd "$(dirname "$0")"

case "$OSTYPE" in
  msys*|cygwin*) python=.venv/Scripts/python.exe ;;
  *)             python=.venv/bin/python ;;
esac

# uv downloads Python 3.12 if needed and includes pip in the new environment. A .venv/ without a working interpreter,
# left by an interrupted creation, is replaced.
if [[ ! -x "$python" ]]; then
  rm -rf .venv
  uv venv --python 3.12 --seed .venv
fi

# REQUIREMENTS selects the file explicitly. Otherwise reuse the saved file, except
# when choosing a new Torch build during setup. A first install with a custom
# index uses the build-neutral torch pin in requirements.txt.
saved_requirements=.venv/.requirements
if [[ -n "${REQUIREMENTS:-}" ]]; then
  requirements=$REQUIREMENTS
elif [[ -f "$saved_requirements" && ( "$mode" != setup || -z "${TORCH_INDEX_URL:-}" ) ]]; then
  requirements=$(<"$saved_requirements")
elif [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  requirements=requirements.txt
elif [[ "$(uname -sm)" == "Linux x86_64" ]]; then
  requirements=requirements-lock.txt
else
  requirements=requirements.txt
fi

# Install on setup, on first use, after a failed installation, or for another requirements file.
if [[ "$mode" == setup || ! -f "$saved_requirements" || "$(<"$saved_requirements")" != "$requirements" ]]; then
  rm -f "$saved_requirements"
  if ! bash deps/install.sh "$python" "$requirements"; then
    message="run.sh: installing $requirements failed. To retry, run: REQUIREMENTS=$(printf %q "$requirements") ./run.sh"
    if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
      message+=" Set TORCH_INDEX_URL again before retrying."
    fi
    echo "$message" >&2
    exit 1
  fi
  echo "$requirements" > "$saved_requirements"
elif [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  echo "run.sh: the environment is already set up, so TORCH_INDEX_URL is not used here." >&2
  echo "To switch the PyTorch build, set it and run ./run.sh alone." >&2
fi

if [[ "$mode" == setup ]]; then
  usage
  exit 0
fi

exec "$python" -m experiments.runner "$mode"