#!/bin/bash
# 最终配置扫描：起服（带 EXTRA_ARGS）→ 生产形状暖机 → 官方脚本 C=START..MAXC。
#
# 官方脚本在第一个不通过的并发处**自己停**（"STOP: concurrency=N failed confirmation"），
# 所以只管把 START..MAXC 一次跑完，最后一个通过的并发就是 Cmax。
#
# 用法（容器内，需 GPU 锁）：
#   EXTRA_ARGS="--enable-dynamic-batch-tokenizer --tokenizer-worker-num 4" \
#     START=24 MAXC=27 bash /data/lipf/qwen35/run_final.sh
set -u
ROOT=/data/lipf/qwen35
PORT=${PORT:-30000}
START=${START:-24}
MAXC=${MAXC:-27}
EXTRA_ARGS=${EXTRA_ARGS:-}
MEM_FRAC=${MEM_FRAC:-0.84}
MAXPT=${MAXPT:-65536}
OUT=$ROOT/verify/final_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"

TS() { echo "[$(date '+%F %T')]"; }
cleanup() { TS; echo "=== 停服"; python3 "$ROOT/stop_ports.py" "$PORT" || true; }
trap cleanup EXIT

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
export MEM_FRAC

TS; echo "=== 起服 extra_args='$EXTRA_ARGS' mem_frac=$MEM_FRAC max_prefill_tokens=$MAXPT"
python3 "$ROOT/stop_ports.py" "$PORT" || true
sleep 5
: > "$ROOT/logs/int8_${PORT}.log"
nohup bash "$ROOT/start_int8.sh" "$PORT" 6,7 \
    --cuda-graph-max-bs 32 --max-prefill-tokens "$MAXPT" $EXTRA_ARGS > "$OUT/server.log" 2>&1 &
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
[ "$READY" = 1 ] || { TS; echo "=== NOT READY"; tail -20 "$OUT/server.log"; exit 3; }
sleep 5

TS; echo "=== 生产形状暖机"
python3 "$ROOT/warmup_30k.py" "$PORT" 4 30720 || echo "!! 暖机失败"

TS; echo "=== 扫描 C=$START..$MAXC"
bash "$ROOT/bench_sweep.sh" "final_${START}_${MAXC}" "$START" 1 "$MAXC" "$PORT" 30720 2>&1 | tail -20

TS; echo "=== done -> $OUT"
