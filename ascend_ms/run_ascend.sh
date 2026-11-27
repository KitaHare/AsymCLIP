#!/usr/bin/env bash
# Native Huawei Ascend 910B4 / MindSpore 2.7.2 End-to-End AsymCLIP Reproduction Script
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
BACKBONE_NPZ="${BACKBONE_NPZ:-${REPO_DIR}/weights/backbone_518.npz}"
VISA_ROOT="${VISA_ROOT:-${REPO_DIR}/data/visa}"
DATA_ROOT="${DATA_ROOT:-${REPO_DIR}/data}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/runs/asymclip-ascend}"
CACHE_DIR="${CACHE_DIR:-/tmp/asymclip_visa_cache}"

# Optional CANN environment setup (adjust path if installed elsewhere)
if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" ascend_ms/train_eval_ascend.py \
    --step all \
    --backbone "${BACKBONE_NPZ}" \
    --checkpoint "${OUT_DIR}/asymclip_visa12_ascend.npz" \
    --visa-root "${VISA_ROOT}" \
    --data-root "${DATA_ROOT}" \
    --cache-dir "${CACHE_DIR}" \
    --datasets mvtec \
    --output "${OUT_DIR}" \
    --device Ascend \
    --epochs 12 \
    --batch-size 32 \
    --eval-batch-size 16 \
    --seed 111
