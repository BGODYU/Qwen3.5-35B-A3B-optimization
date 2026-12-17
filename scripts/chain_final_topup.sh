#!/bin/bash
# 收尾两个补测：
#   1) 支撑档位 60K 把 C 扫到真正的 Cmax（上一轮 MAXC=4 就停了，只知道 ≥4）
#   2) 崩溃阈值第二轮：C=32/36/40（第一轮实测 C=27/28 都不崩，模型高估）
# 全程在 GPU 锁内排队。
set -u
ROOT=/data/lipf/qwen35
LOG=$ROOT/logs/pa_ws_chain.log
echo "[$(date '+%F %T')] 开始 60K 复扫（MAXC=12）" | tee -a "$LOG"
bash "$ROOT/team/with_gpu_lock.sh" support60k \
     'MAXC=12 bash /data/lipf/qwen35/scripts/run_support_60k.sh' >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 60K 复扫结束 rc=$?" | tee -a "$LOG"

echo "[$(date '+%F %T')] 开始崩溃阈值第二轮（C=32/36/40）" | tee -a "$LOG"
bash "$ROOT/team/with_gpu_lock.sh" pa_ws_thr2 \
     'bash /data/lipf/qwen35/scripts/verify_pa_ws_threshold2.sh' >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 崩溃阈值第二轮结束 rc=$?" | tee -a "$LOG"
echo "[$(date '+%F %T')] 收尾补测全部结束 rc=$?" | tee -a "$LOG"
