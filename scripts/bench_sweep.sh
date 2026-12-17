#!/bin/bash
# 总控验证：对着「已经在跑的」服务，跑官方并发基准并打印裁剪均值表。
# 官方基准脚本与参数一律不改，只是把输入长度/并发范围做成可配。
#
# 用法: bench_sweep.sh <tag> <start_conc> <step> <max_conc> <port> <input_len...>
#   例:   bench_sweep.sh opt3 12 1 22 30000 30720
#         bench_sweep.sh opt3_all 1 1 24 30000 30720 61440 131072
#
# 输入长度口径：官方规范正文写「30k、60k、128k」，而规范给出的官方示例命令是
# `--input-lengths 30720`，即 "30k" = 30×1024。为三档口径一致，本项目统一采用 K=1024 约定：
#   30k -> 30720    60k -> 61440    128k -> 131072
# 评分以 30K 档为主（规范 3.1 第 3 条「优先看 30K 并发」），60k/128k 为支撑档位。
set -e
TAG=$1; START=$2; STEP=$3; MAXC=$4; PORT=${5:-30000}; shift 5
LENS="$*"

ROOT=/data/lipf/qwen35
OUT=$ROOT/verify/${TAG}_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
cd "$ROOT"

python3 openai_concurrency_benchmark.py \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model /data/models/Qwen3.5-35B-A3B \
  --tokenizer /data/models/Qwen3.5-35B-A3B \
  --api-mode completions \
  --input-lengths $LENS \
  --output-length 1000 \
  --rounds ${ROUNDS:-5} \
  --start-concurrency "$START" \
  --concurrency-step "$STEP" \
  --max-concurrency "$MAXC" \
  --ttft-limit 30 \
  --tps-limit 15 \
  --temperature 0 \
  --timeout 1800 \
  --ignore-eos \
  --trust-remote-code \
  --output-dir "$OUT" 2>&1 | tee "$OUT/bench.log"

echo "BENCH_DIR=$OUT"
python3 - "$OUT/summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for lr in s["length_results"]:
    print("input_length=%s max_supported_concurrency=%s first_failed=%s" % (
        lr["input_length"], lr["max_supported_concurrency"], lr.get("first_failed_concurrency")))
    for t in lr["concurrency_tests"]:
        a = t["attempts"][-1]
        tm = a.get("trimmed_mean") or {}
        print("  conc=%-3d passed=%-5s ttft_max=%.2f tps_min=%.2f" % (
            t["concurrency"], t["passed"], tm.get("ttft_max_s", float("nan")), tm.get("tps_min", float("nan"))))
PY
