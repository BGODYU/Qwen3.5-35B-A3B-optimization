#!/bin/bash
# 崩溃阈值实测（第二轮）：第一轮实测 C=27、C=28 在**不加载 pa_ws 补丁**时都不崩，
# 说明 64-head 容量模型在 108 MB 附近仍高估（预测 C=28 越界，实际 28/28 成功）。
# ⇒ 真实崩溃阈值在 (28, 39]（历史事故：39 路 × 30.8K 崩、48 路 × 32K 崩）。
# 本脚本往上扫，把真实阈值夹出来。
#
# 用法（容器内，需 GPU 锁）: bash /data/lipf/qwen35/scripts/verify_pa_ws_threshold2.sh
set -u
ROOT=/data/lipf/qwen35
PORT=30000
OUT=${OUT:-$ROOT/verify/pa_ws_thr2_$(date +%Y%m%d_%H%M%S)}
MEM_FRAC=${MEM_FRAC:-0.84}
MAXPT=${MAXPT:-65536}
INLEN=${INLEN:-30720}
OUTLEN=${OUTLEN:-1000}
CS=${CS:-"32 36 40"}
mkdir -p "$OUT"
TS() { echo "[$(date '+%F %T')]"; }

# 与正式配置一致，但**去掉 pa_ws 组**（保持镜像原始 110MB 工作区）
export SGLANG_PATCH_GROUPS="sched,gdn,moe_fuse,int8,moe_quant,zz_conv1d_tile"
export SGLANG_PATCH_PA_WS_BYTES=0
export SGLANG_INT8_MOE=1
export SGLANG_INT8_MODE=w8a8
export SGLANG_MOE_CONFIG_DIR=/data/lipf/qwen35/moe_cfg_int8
export SGLANG_SCHED_MAMBA_NOSYNC=1
export SGLANG_PATCH_GDN=all
export SGLANG_PATCH_MOE_SILU=triton
export SGLANG_PATCH_MOE_SUM=triton
export SGLANG_PATCH_ATTN_MAX_LEN=32768
export SGLANG_PATCH_PREFILL_VARLEN=1
export MEM_FRAC

TS; echo "########## 崩溃阈值实测（第二轮，对照组，无 pa_ws 补丁）C=$CS ##########"
python3 "$ROOT/stop_ports.py" "$PORT" >/dev/null 2>&1 || true
sleep 3
: > "$ROOT/logs/int8_${PORT}.log"
nohup bash "$ROOT/start_int8.sh" "$PORT" 6,7 \
    --cuda-graph-max-bs 32 --max-prefill-tokens "$MAXPT" > "$OUT/server.log" 2>&1 &
SRV_PID=$!
READY=0
for i in $(seq 1 240); do
    sleep 5
    code=$(curl -s -m 3 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/health" 2>/dev/null || echo 000)
    if [ "$code" = "200" ]; then READY=1; TS; echo "=== ready after $((i*5))s"; break; fi
    if ! ps -p "$SRV_PID" > /dev/null 2>&1; then
        TS; echo "=== server died during startup"; tail -20 "$OUT/server.log"; exit 2
    fi
done
[ "$READY" = "1" ] || { TS; echo "=== NOT READY"; exit 3; }

for C in $CS; do
    TS; echo "=== 压测 C=$C"
    python3 "$ROOT/scripts/stress_pa_ws.py" --concurrency "$C" \
        --input-length "$INLEN" --output-length "$OUTLEN" --timeout 300 \
        2>&1 | tee "$OUT/stress_C$C.log"
    RC=${PIPESTATUS[0]}
    TS; echo "=== C=$C 结束 rc=$RC"
    if grep -q "Invalid address access" "$ROOT/logs/int8_${PORT}.log"; then
        TS; echo "=== 服务端已 VMFault（崩溃点就在 C=$C）"
        grep -nE "Invalid address access|Error code: 3|KERNEL VMFault" "$ROOT/logs/int8_${PORT}.log" | head -4 \
            | tee "$OUT/vmfault_C$C.txt"
        break
    fi
    if [ "$RC" != "0" ]; then
        TS; echo "=== C=$C 压测本身失败 rc=$RC（服务端可能已死）"
        tail -30 "$ROOT/logs/int8_${PORT}.log" | tee "$OUT/err_C$C.txt"
        break
    fi
done
python3 "$ROOT/stop_ports.py" "$PORT" >/dev/null 2>&1 || true
TS; echo "=== done -> $OUT"
