#!/usr/bin/env bash
# Runner script ensuring NixOS dynamic library paths are exported
set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="${NIX_LD_LIBRARY_PATH:-/run/current-system/sw/share/nix-ld/lib}:$LD_LIBRARY_PATH"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

VENV_BIN="${PROJECT_ROOT}/.venv/bin"

if [ "$#" -eq 0 ]; then
    echo "Usage: ./run.sh [python|train|app|uv] <args>"
    exit 1
fi

CMD="$1"
shift

case "$CMD" in
    python)
        exec "${VENV_BIN}/python" "$@"
        ;;
    train)
        exec "${VENV_BIN}/python" -m src.train "$@"
        ;;
    app)
        exec "${VENV_BIN}/streamlit" run app/app.py "$@"
        ;;
    uv)
        exec uv "$@"
        ;;
    *)
        exec "${VENV_BIN}/$CMD" "$@"
        ;;
esac
