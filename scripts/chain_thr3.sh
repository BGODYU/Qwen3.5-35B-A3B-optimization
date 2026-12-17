#!/bin/bash
# 阈值第三轮：定夺「崩服是并发数触发，还是长输出撑大分��触发」。
#
# 已实测（对照组，不打 pa_ws 补丁、30,721 token 输入上下文、输出 1000 token）：
#   C=27/28/32/36/40 全部不崩 ⇒ 64-head 容量模型高估
#   C=48 崩过两次（阶段 A 对照组 11 秒内崩；精度跑 48 并发 × 长输出时崩）
# 本轮扫 C=44/46/48（输出仍 1000）：
#   - 若 C=48 也崩 ⇒ 纯并发数触发，阈值在 (46, 48]
#   - 若 C=48 不崩 ⇒ 精度那次崩溃靠的是**长输出**（thinking 可到 32768 token ⇒ KV 分区数暴涨），
#     触发条件是 seqs × 分区数，不是并发数本身
set -u
ROOT=/data/lipf/qwen35
LOG=$ROOT/logs/pa_ws_chain.log
echo "[$(date '+%F %T')] 开始阈值第三轮（C=44/46/48，输出 1000）" | tee -a "$LOG"
bash "$ROOT/team/with_gpu_lock.sh" pa_ws_thr3 \
     'CS="44 46 48" OUTLEN=1000 bash /data/lipf/qwen35/scripts/verify_pa_ws_threshold2.sh' >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 阈值第三轮结束 rc=$?" | tee -a "$LOG"
