#!/bin/bash
# 全量 GSM8K 精度（正式口径：不抽样、不加 --limit、不改官方评测参数）。
# 起服用**与正式性能测量完全相同**的配置（run_final.sh 的那套 env），跑完停服并汇总。
#
# 用法（容器内，需 GPU 锁）：
#   bash /data/lipf/qwen35/team/with_gpu_lock.sh moeopt 'bash /data/lipf/qwen35/run_accuracy.sh'
set -u
ROOT=/data/lipf/qwen35
PORT=30000
TAG=${TAG:-opt_final}
WORK=${WORK:-$ROOT/eval_runs/${TAG}_$(date +%Y%m%d_%H%M%S)}
MAXPT=${MAXPT:-65536}
MEM_FRAC=${MEM_FRAC:-0.84}
export MEM_FRAC
mkdir -p "$WORK"

TS() { echo "[$(date '+%F %T')]"; }
cleanup() { TS; echo "=== 停服"; python3 "$ROOT/stop_ports.py" "$PORT" || true; }
trap cleanup EXIT

# ---- 与 run_final.sh 完全一致的补丁/量化配置 ----
export SGLANG_PATCH_GROUPS="${SGLANG_PATCH_GROUPS:-sched,gdn,moe_fuse,int8,moe_quant,zz_conv1d_tile,pa_ws}"
export SGLANG_PATCH_PA_WS_BYTES="${SGLANG_PATCH_PA_WS_BYTES:-1073741824}"   # flash_attn paged_attention 固定 110MB 工作区越界修复（1 GiB）
export SGLANG_INT8_MOE=1
export SGLANG_INT8_MODE=w8a8
export SGLANG_MOE_CONFIG_DIR=/data/lipf/qwen35/moe_cfg_int8
export SGLANG_SCHED_MAMBA_NOSYNC=1
export SGLANG_PATCH_GDN=all
export SGLANG_PATCH_MOE_SILU=triton
export SGLANG_PATCH_MOE_SUM=triton
export SGLANG_PATCH_ATTN_MAX_LEN=32768
export SGLANG_PATCH_PREFILL_VARLEN=1
export SGLANG_CONV1D_TILE_SELFCHECK=1

TS; echo "=== 起服（精度用，groups=$SGLANG_PATCH_GROUPS max_prefill=$MAXPT mem=$MEM_FRAC）"
python3 "$ROOT/stop_ports.py" "$PORT" || true
sleep 5
: > "$ROOT/logs/int8_${PORT}.log"
nohup bash "$ROOT/start_int8.sh" "$PORT" 6,7 \
    --cuda-graph-max-bs 32 --max-prefill-tokens "$MAXPT" > "$WORK/server.log" 2>&1 &
SRV_PID=$!
READY=0
for i in $(seq 1 240); do
    sleep 5
    code=$(curl -s -m 3 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/health" 2>/dev/null || echo 000)
    if [ "$code" = "200" ]; then READY=1; TS; echo "=== ready after $((i*5))s"; break; fi
    if ! ps -p "$SRV_PID" > /dev/null 2>&1; then
        TS; echo "=== server died"
        grep -iE "out of memory|OOM|Traceback|Error" "$ROOT/logs/int8_${PORT}.log" | tail -8
        exit 2
    fi
done
[ "$READY" = 1 ] || { TS; echo "=== NOT READY"; tail -20 "$WORK/server.log"; exit 3; }
sleep 5

TS; echo "=== 全量 gsm8k（官方参数，1319 题，无 --limit）"
bash "$ROOT/run_evalscope.sh" "$WORK" 0 2>&1 | tee "$WORK/evalscope.log"
RC=$?

TS; echo "=== 汇总精度"
python3 "$ROOT/collect_accuracy.py" "$WORK" 2>&1 | tee "$WORK/accuracy.json"
TS; echo "=== done rc=$RC -> $WORK"
exit $RC
