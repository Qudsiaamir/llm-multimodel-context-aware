#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"

cd "${ROOT_DIR}"

python -m multimodal_context.pdf_service &
PDF_PID=$!

python -m multimodal_context.caption_service &
CAPTION_PID=$!

python -m multimodal_context.similarity_service &
SIMILARITY_PID=$!

python -m multimodal_context.ui &
UI_PID=$!

cleanup() {
  kill "${PDF_PID}" "${CAPTION_PID}" "${SIMILARITY_PID}" "${UI_PID}" 2>/dev/null || true
}

trap cleanup EXIT
wait
