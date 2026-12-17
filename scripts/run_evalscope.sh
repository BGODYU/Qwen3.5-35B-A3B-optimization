#!/bin/bash
# 官方精度评测（evalscope + gsm8k），参数取自评测规范 2.1.1。
# 用法: bash run_evalscope.sh <work_dir> [limit]
#   MAXTOK  环境变量可覆盖 max_tokens（默认 32768，官方值）；诊断跑可调小
#   TIMEOUT 环境变量可覆盖请求超时（默认 120000，官方值）
set -e
WORK=${1:-/data/lipf/qwen35/eval_runs/run_$(date +%Y%m%d_%H%M%S)}
LIMIT=${2:-0}
MAXTOK=${MAXTOK:-32768}
TIMEOUT=${TIMEOUT:-120000}
EXTRA=""
if [ "$LIMIT" != "0" ]; then EXTRA="--limit $LIMIT"; fi

cd /data/lipf/qwen35
export MODELSCOPE_CACHE=/data/lipf/qwen35/data/mscache
export HF_ENDPOINT=https://hf-mirror.com

/data/lipf/qwen35/evalenv/bin/evalscope eval \
  --model "/data/models/Qwen3.5-35B-A3B" \
  --api-url http://127.0.0.1:30000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --eval-batch-size 64 \
  --datasets gsm8k \
  --generation-config "{\"timeout\":$TIMEOUT,\"max_tokens\":$MAXTOK,\"temperature\":0,\"top_p\":1,\"extra_body\":{\"chat_template_kwargs\":{\"enable_thinking\":true}}}" \
  --seed 42 \
  --work-dir "$WORK" \
  $EXTRA
echo "WORK_DIR=$WORK"
