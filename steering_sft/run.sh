#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=${ASYNC_LLM_REPO:-$(dirname "$here")}
py=${PYTHON:-"$repo/.venv/bin/python"}
if [[ ! -x "$py" || ! -f "$repo/python/minisgl/training/forward.py" ]]; then
    echo "Set ASYNC_LLM_REPO to the collection repository and PYTHON to its Python executable." >&2
    exit 2
fi
case "${1:-}" in
    collect|prepare|train|evaluate) action=$1; shift ;;
    *) echo "Usage: run.sh {collect|prepare|train|evaluate} [arguments]" >&2; exit 2 ;;
esac
export PYTHONPATH="$repo/scripts:$repo/python${PYTHONPATH:+:$PYTHONPATH}"
if [[ ( $action == prepare || $action == evaluate ) && -n ${SCORER_LIB:-} ]]; then
    export PYTHONPATH="$SCORER_LIB:$PYTHONPATH"
fi
exec "$py" -u "$here/$action.py" "$@"
