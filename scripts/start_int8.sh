#!/bin/bash
# int8 (W8A8) 优化版启动脚本：官方基线参数 + 已有优化 + int8 混合量化
# 用法: start_int8.sh <port> <cards> [extra sglang args...]
set -e
PORT=$1
CARDS=$2
shift 2

LOG=/data/lipf/qwen35/logs/int8_${PORT}.log
mkdir -p /data/lipf/qwen35/logs

export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_USE_FUSED_TOPK_SOFTMAX=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_USE_CUDA_IPC_TRANSPORT=1
export SGLANG_USE_MODELSCOPE=1
export HIP_VISIBLE_DEVICES="$CARDS"

export SGLANG_PATCH_ATTN_MAX_LEN="${SGLANG_PATCH_ATTN_MAX_LEN:-32768}"
export SGLANG_PATCH_GROUPS="${SGLANG_PATCH_GROUPS:-sched,gdn,moe_fuse,int8,pa_ws}"
export SGLANG_PATCH_PA_WS_BYTES="${SGLANG_PATCH_PA_WS_BYTES:-1073741824}"   # flash_attn paged_attention 固定 110MB 工作区越界修复（1 GiB）
export SGLANG_PATCH_PREFILL_VARLEN="${SGLANG_PATCH_PREFILL_VARLEN:-1}"
export SGLANG_SCHED_MAMBA_NOSYNC="${SGLANG_SCHED_MAMBA_NOSYNC:-1}"
export SGLANG_PATCH_GDN="${SGLANG_PATCH_GDN:-all}"
export SGLANG_PATCH_MOE_SILU="${SGLANG_PATCH_MOE_SILU:-triton}"
export SGLANG_PATCH_MOE_SUM="${SGLANG_PATCH_MOE_SUM:-triton}"

# int8：只量化 routed expert 的 GEMM1/GEMM2
export SGLANG_INT8_MOE="${SGLANG_INT8_MOE:-1}"
export SGLANG_MOE_CONFIG_DIR="${SGLANG_MOE_CONFIG_DIR:-/data/lipf/qwen35/moe_cfg_int8}"

echo "### int8 port=$PORT cards=$CARDS int8=$SGLANG_INT8_MOE groups=$SGLANG_PATCH_GROUPS cfg=$SGLANG_MOE_CONFIG_DIR extra=$*" > "$LOG"
echo "### start $(date)" >> "$LOG"

python3 /data/lipf/qwen35/sglang_patched.py serve --model-path /data/models/Qwen3.5-35B-A3B \
    --attention-backend fa3 --mm-attention-backend fa3 --port "$PORT" \
    --speculative-algorithm EAGLE --speculative-num-steps 3 \
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
    --tp-size 2 --pp-size 1 --page-size 64 --mem-fraction-static "${MEM_FRAC:-0.84}" \
    --mamba-scheduler-strategy extra_buffer --kv-cache-dtype fp8_e5m2 \
    --trust-remote-code --max-prefill-tokens 32768 --chunked-prefill-size -1 \
    "$@" >> "$LOG" 2>&1
