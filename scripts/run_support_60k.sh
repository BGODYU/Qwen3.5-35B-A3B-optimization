#!/bin/bash
# 支撑档位 60K（61440 token）的优化版 Cmax 扫描。
#
# 与 30K 档的唯一差别：输入长度 61440。因为 --max-prefill-tokens 65536 < 2×61440，
# 所以 60K 的每个 prefill 批只装 1 条（30K 档能装 2 条），TTFT_max(C) ≈ C × F(1@60K)。
#
# 暖机也必须用生产形状（61440），否则首批一次性开销会算进 TTFT_max。
#
# 用法（容器内，需 GPU 锁）: bash /data/lipf/qwen35/scripts/run_support_60k.sh
set -u
ROOT=/data/lipf/qwen35
PORT=30000
OUT=${OUT:-$ROOT/verify/support60k_$(date +%Y%m%d_%H%M%S)}
MEM_FRAC=${MEM_FRAC:-0.84}
MAXPT=${MAXPT:-65536}
INLEN=${INLEN:-61440}
MAXC=${MAXC:-4}
mkdir -p "$OUT"
TS() { echo "[$(date '+%F %T')]"; }
cleanup() { TS; echo "=== 停服"; python3 "$ROOT/stop_ports.py" "$PORT" || true; }
trap cleanup EXIT

# 最终配置（与 30K 档完全一致），只是输入长度不同
export SGLANG_PATCH_GROUPS="${SGLANG_PATCH_GROUPS:-sched,gdn,moe_fuse,int8,moe_quant,zz_conv1d_tile,pa_ws}"
export SGLANG_PATCH_PA_WS_BYTES="${SGLANG_PATCH_PA_WS_BYTES:-1073741824}"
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

TS; echo "########## 支撑档位 60K（$INLEN）优化版扫描 ##########"
python3 "$ROOT/stop_ports.py" "$PORT" || true
sleep 5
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
        TS; echo "=== server died during startup"
        grep -iE "out of memory|OOM|Traceback|Error" "$ROOT/logs/int8_${PORT}.log" | tail -8
        exit 2
    fi
done
[ "$READY" = 1 ] || { TS; echo "=== NOT READY"; tail -20 "$OUT/server.log"; exit 3; }
sleep 5

TS; echo "=== 生产形状暖机（$INLEN × 2 并发）"
python3 "$ROOT/warmup_30k.py" "$PORT" 2 "$INLEN" || echo "!! 暖机失败"

TS; echo "=== 扫描 C=1..$MAXC @ $INLEN"
bash "$ROOT/bench_sweep.sh" "support60k" 1 1 "$MAXC" "$PORT" "$INLEN" 2>&1 | tail -30

TS; echo "=== done -> $OUT"
