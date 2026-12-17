#!/bin/bash
# Qwen3.5-35B-A3B 优化版服务启动脚本：官方基线参数 + 本项目优化。
#
# 用法: bash config/serve.sh [port] [cards] [extra sglang args...]
#   例:  bash config/serve.sh 30000 6,7
#
# 与本次测试完全一致：所有优化以运行时 monkey-patch 注入，
# **不修改容器镜像里的任何 site-packages 文件**。
set -e

PORT=${1:-30000}
CARDS=${2:-6,7}
shift 2 || true

ROOT=${ROOT:-/data/lipf/qwen35}
LOG=${LOG:-$ROOT/logs/int8_${PORT}.log}
mkdir -p "$(dirname "$LOG")"

# ---- 官方基线的 7 个环境变量 ----
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_USE_FUSED_TOPK_SOFTMAX=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_USE_CUDA_IPC_TRANSPORT=1
export SGLANG_USE_MODELSCOPE=1
export HIP_VISIBLE_DEVICES="$CARDS"

# ---- 框架级根因修复：CUDA Graph 固化 max_seqlen_k ----
export SGLANG_PATCH_ATTN_MAX_LEN=${SGLANG_PATCH_ATTN_MAX_LEN:-32768}   # 30K 档；128K 档改 132096
export SGLANG_PATCH_PREFILL_VARLEN=${SGLANG_PATCH_PREFILL_VARLEN:-1}   # prefill 注意力走非 paged bf16 varlen

# ---- 优化补丁组（每组都有独立开关，关掉即回到未优化行为）----
export SGLANG_PATCH_GROUPS=${SGLANG_PATCH_GROUPS:-sched,gdn,moe_fuse,int8,moe_quant,zz_conv1d_tile,pa_ws}

# scheduler：消掉 GDN 混合调度里每层一次的 D2H 同步（63 次 -> 1 次）
export SGLANG_SCHED_MAMBA_NOSYNC=${SGLANG_SCHED_MAMBA_NOSYNC:-1}
# GDN：chunk 系列 launch 参数调优 + fused_gdn_gating 重写 + 中间量提前释放
export SGLANG_PATCH_GDN=${SGLANG_PATCH_GDN:-all}
# MoE elementwise：自研 Triton silu_and_mul（2.41x）+ moe_sum 换 SGLang 自带 Triton 版（1.30x）
export SGLANG_PATCH_MOE_SILU=${SGLANG_PATCH_MOE_SILU:-triton}
export SGLANG_PATCH_MOE_SUM=${SGLANG_PATCH_MOE_SUM:-triton}
# int8：只量化 routed expert 的 GEMM1/GEMM2（共享专家/attention/GDN/lm_head 保持 bf16）
export SGLANG_INT8_MOE=${SGLANG_INT8_MOE:-1}
export SGLANG_INT8_MODE=${SGLANG_INT8_MODE:-w8a8}
export SGLANG_MOE_CONFIG_DIR=${SGLANG_MOE_CONFIG_DIR:-$ROOT/moe_cfg_int8}
# silu*mul 与 int8 激活量化的融合（与两步路径逐位一致，自检不过会永久关闭）
export SGLANG_PATCH_MOE_FUSE_QUANT=${SGLANG_PATCH_MOE_FUSE_QUANT:-1}
# 稳定性：flash_attn paged_attention 固定 110MB 工作区越界 -> 提到 1 GiB
export SGLANG_PATCH_PA_WS_BYTES=${SGLANG_PATCH_PA_WS_BYTES:-1073741824}
# 仅当目标卡上有他人残留显存时才需要：把 sglang 的跨 rank 显存均衡检查降级为告警
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=${SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK:-0}
# 可选：首次调用时做 causal_conv1d 逐位自检
# export SGLANG_CONV1D_TILE_SELFCHECK=1

echo "### serve port=$PORT cards=$CARDS groups=$SGLANG_PATCH_GROUPS mem_frac=${MEM_FRAC:-0.84}" > "$LOG"
echo "### start $(date)" >> "$LOG"

python3 "$ROOT/sglang_patched.py" serve \
    --model-path /data/models/Qwen3.5-35B-A3B \
    --attention-backend fa3 --mm-attention-backend fa3 --port "$PORT" \
    --speculative-algorithm EAGLE --speculative-num-steps 3 \
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
    --tp-size 2 --pp-size 1 --page-size 64 \
    --mem-fraction-static "${MEM_FRAC:-0.84}" \
    --mamba-scheduler-strategy extra_buffer --kv-cache-dtype fp8_e5m2 \
    --trust-remote-code \
    --max-prefill-tokens "${MAXPT:-65536}" --chunked-prefill-size "${CHUNKED:--1}" \
    "$@" >> "$LOG" 2>&1
