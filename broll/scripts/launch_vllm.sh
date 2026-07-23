#!/usr/bin/env bash
set -euo pipefail

VLLM_VERSION="0.9.1"

# SM120 Blackwell check
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo "unknown")
echo "GPU detected: ${GPU_NAME}"
if echo "${GPU_NAME}" | grep -q "RTX PRO 6000"; then
    echo "SM120 Blackwell detected. Checking vLLM Blackwell support..."
    python -c "import vllm; assert hasattr(vllm, 'blackwell_support'), 'vLLM >= 0.10 required for SM120'"
fi

# Install pinned vLLM
pip install "vllm==${VLLM_VERSION}" --quiet

mkdir -p logs/

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --quantization fp8 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --disable-log-requests \
  --port 8100 \
  --host 0.0.0.0 \
  --served-model-name qwen3-vl \
  --guided-decoding-backend xgrammar \
  2>&1 | tee logs/vllm.log
