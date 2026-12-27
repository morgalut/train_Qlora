#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
STUDIO="${LLM_STUDIO_BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RAW_DIR="${STUDIO}/models/base/deepseek-r1-distill-qwen-7b"
HERETIC_DIR="${STUDIO}/models/heretic/deepseek-r1-7b-heretic"
BF16_GGUF="${STUDIO}/models/merged/deepseek-r1-7b-bf16.gguf"
Q4_GGUF="${STUDIO}/models/gguf/deepseek-r1-7b-Q4_K_M.gguf"

LLAMA_DIR="${LLAMA_DIR:-$HOME/local-llm/bin/llama-cpp/llama-b13705}"
HERETIC_DIR="${HERETIC_DIR:-$HOME/Desktop/llm-surgery/heretic}"
CUDART_DIR="${CUDART_DIR:-$HOME/local-llm/bin/llama-cpp/cudart-llama-b13705-bin-ubuntu-cuda-13.5-x64}"
export LD_LIBRARY_PATH="${LLAMA_DIR}:${CUDART_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# הגדר RUN_HERETIC=1 כדי להריץ הסרת סירובים עם Heretic לפני ההמרה ל-GGUF
RUN_HERETIC="${RUN_HERETIC:-0}"

echo "[1/4] Downloading ${MODEL_ID} ->${RAW_DIR}..."
if [ ! -f "${RAW_DIR}/config.json" ]; then
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${MODEL_ID}" \
      --local-dir "${RAW_DIR}" \
      --local-dir-use-symlinks False
  else
    ~/llama.cpp/.venv/bin/python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="${MODEL_ID}", local_dir="${RAW_DIR}")
PY
  fi
else
  echo "  -> Already exists, skipping download."
fi

SRC_DIR="${RAW_DIR}"
if [ "${RUN_HERETIC}" = "1" ]; then
  echo "[2/4] Running Heretic on ${RAW_DIR}..."
  if [ -d "${HERETIC_DIR}" ]; then
    (
      cd ${HERETIC_DIR}
      python3 -m heretic "${RAW_DIR}" --output-dir "${HERETIC_DIR}" || \
        echo "  -> [WARN] Heretic failed or flags differ; falling back to clean model."
    )
    if [ -f "${HERETIC_DIR}/config.json" ]; then
      SRC_DIR="${HERETIC_DIR}"
      echo "  -> Using Heretic model at ${SRC_DIR}"
    fi
  else
    echo "  -> [WARN] ${HERETIC_DIR} not found; skipping."
  fi
else
  echo "[2/4] Skipping Heretic (set RUN_HERETIC=1 to enable)."
fi

echo "[3/4] Converting ${SRC_DIR} -> BF16 GGUF..."
~/llama.cpp/.venv/bin/python ~/llama.cpp/convert_hf_to_gguf.py \
  "${SRC_DIR}" \
  --outtype bf16 \
  --outfile "${BF16_GGUF}"

echo "[4/4] Quantizing -> ${Q4_GGUF} (Q4_K_M)..."
"${LLAMA_DIR}/llama-quantize" \
  "${BF16_GGUF}" \
  "${Q4_GGUF}" \
  Q4_K_M

echo "=== Done! Ready: ${Q4_GGUF} ==="
