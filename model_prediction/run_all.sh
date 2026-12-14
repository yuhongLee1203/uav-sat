#!/usr/bin/env bash
set -euo pipefail
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 || "${1:-}" == "--help" ]]; then
    printf '%s\n' '用法：bash model_prediction/run_all.sh --dataset-root /data/Bearing_UAV_90K --checkpoint /work/weights/reproduction_start.pt --output /work/triscope_run --gpu 0'
    exit 0
fi
VENV_DIR="$PACKAGE_DIR/.venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    PYTHON_BIN=""
    for candidate in python3.10 python3.9 python3.8 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(0 if (3,8) <= sys.version_info[:2] <= (3,10) else 1)' 2>/dev/null; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
    if [[ -z "$PYTHON_BIN" ]]; then
        printf '%s\n' '此固定 PyTorch 環境需要 Python 3.8～3.10，請先安裝 Python 3.10 與 venv。' >&2
        exit 1
    fi
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
REQ_HASH="$(sha256sum "$PACKAGE_DIR/requirements.txt" | cut -d ' ' -f 1)"
STAMP_FILE="$VENV_DIR/.requirements_sha256"
if [[ ! -f "$STAMP_FILE" || "$(cat "$STAMP_FILE")" != "$REQ_HASH" ]]; then
    "$VENV_DIR/bin/python" -m pip install -r "$PACKAGE_DIR/requirements.txt"
    printf '%s' "$REQ_HASH" > "$STAMP_FILE"
fi
exec "$VENV_DIR/bin/python" -u "$PACKAGE_DIR/pipeline.py" "$@"
