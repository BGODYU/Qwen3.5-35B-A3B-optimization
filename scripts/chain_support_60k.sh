#!/bin/bash
# 等融合 A/B 对照扫描跑完 → 再跑支撑档位 60K 的优化版 Cmax 扫描。
# 全程在 GPU 锁内排队，与其他组互不干扰。
set -u
ROOT=/data/lipf/qwen35
LOG=$ROOT/logs/pa_ws_chain.log
echo "[$(date '+%F %T')] 等融合 A/B 结束 ..." | tee -a "$LOG"
while pgrep -f "chain_fuse_ab.sh" > /dev/null 2>&1; do sleep 30; done
sleep 20
echo "[$(date '+%F %T')] 开始支撑档位 60K 扫描" | tee -a "$LOG"
bash "$ROOT/team/with_gpu_lock.sh" support60k \
     'bash /data/lipf/qwen35/scripts/run_support_60k.sh' >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 60K 扫描结束 rc=$?" | tee -a "$LOG"
