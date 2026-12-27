#!/usr/bin/env bash
set -euo pipefail

STUDIO="${LLM_STUDIO_BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/local-llm/bin/llama-cpp/llama-b13705}"
CUDART_DIR="${CUDART_DIR:-$HOME/local-llm/bin/llama-cpp/cudart-llama-b13705-bin-ubuntu-cuda-13.5-x64}"
export LD_LIBRARY_PATH="${LLAMA_DIR}:${CUDART_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

pkill -f "llama-server.*8089" 2>/dev/null || true
pkill -f "llama-server.*8090" 2>/dev/null || true
sleep 1

"${LLAMA_DIR}/llama-server" \
  -m "${STUDIO}/models/gguf/coder-7b-v2-Q4_K_M.gguf" \
  --alias coder-7b-v2 \
  --jinja -fa on -ngl 99 -c 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --host 127.0.0.1 --port 8089 \
  > "${STUDIO}/logs/server-8089.log" 2>&1 &

"${LLAMA_DIR}/llama-server" \
  -m "${STUDIO}/models/gguf/deepseek-r1-7b-Q4_K_M.gguf" \
  --alias deepseek-r1-7b \
  --jinja -fa on -ngl 99 -c 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --host 127.0.0.1 --port 8090 \
  > "${STUDIO}/logs/server-8090.log" 2>&1 &

for port in 8089 8090; do
  echo -n "Waiting for port ${port}..."
  for i in $(seq 1 45); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo " OK"
      break
    fi
    sleep 1
  done
done
