# 测试执行记录

按时间顺序记录每一次跑批的口径、命令与结果，便于对照原始产物复现。

| 日期 | 事项 | 口径 | 结果 | 原始产物 |
|---|---|---|---|---|
| 12-07 | 环境搭建 | 官方镜像 0.5.10rc0 + DTK 26.04，双卡 TP=2 | 起服 150 s 就绪；30K 单流 TTFT 3.098 s / TPS 76.51 | — |
| 12-08 | **Baseline 扫描** | 官方参数原样（7 个 `SGLANG_*` env + EAGLE + CUDA Graph + fp8 KV + chunked-prefill -1） | 30K Cmax=**10**（C=10 29.91 s，C=11 复测仍失败）；60K Cmax=**3**；128K **C=1 即 OOM** | `result/raw/`（基线侧产物已随仓库外留存） |
| 12-08 | 输出退化定位 | 进程内「图 vs eager 逐步差分」 | 定位到 CUDA Graph 固化 `max_seqlen_k`，官方参数下输出退化为重复乱码（精度不可用） | `docs/report.md` §4.1 |
| 12-09 | 分组调优（6 组并行） | 权威逐 kernel 账单为共同标尺 | 单条 30K prefill 2.98 s → 1.24 s；Cmax 21 → 23 → 24 | `docs/kernel_budget.md` |
| 12-09 | 融合受控 A/B | 只切 `SGLANG_PATCH_MOE_FUSE_QUANT` 一个变量 | 融合关 → Cmax=24；融合开 → Cmax=**25** | `result/raw/30k-1k-fuse-ab-off/` |
| 12-10 | **正式性能扫描** | 官方脚本原样，5 轮掐头去尾 | C=24 28.795 s；**C=25 29.907 s ✅**；C=26 31.131 s ❌ | `result/raw/30k-1k-final-20261210/` |
| 12-10 | **全量精度** | EvalScope 1.14.1，1319 题全量，无 `--limit` | **93.40%（1232/1319）**，1319 全成功、0 报错 | `result/accuracy/gsm8k/` |
| 12-10 | 稳定性修复与阈值实测 | 对照组（不打补丁）三轮扫并发 | C=27/28/32/36/40/44/46 不崩、**C=48 崩** ⇒ 阈值 **47 路** | `result/raw/pa-ws-threshold-C*/` |
| 12-10 | 60K 支撑档位 | 官方脚本原样，C=1..11 | **Cmax=10**（C=10 29.376 s / TPS 17.20，C=11 失败） | `result/raw/60k-1k-support/` |
| 12-17 | **独立复测** | 容器重建后从头重跑，配置逐项核对一致 | C=24 28.735 s；**C=25 29.905 s ✅（5 轮全在 30 s 内）**；C=26 31.060/31.150 s ❌ | `result/raw/30k-1k-recheck-20261217/` |

## 复测（12-17）的两处环境差异

与 12-10 的正式扫描相比，只有下面两处不同，**都不属于优化口径**：

1. **服务端口 30000 → 30002**：宿主机是 host 网络模式、全机共享端口，30000 被另一个容器的
   **已死服务**占着（两个 TP worker 已是 defunct 僵尸、health 无响应，但进程仍持有端口）。
   不去动别人的进程，改用空闲端口。官方基准脚本与其参数一字未改，只改 `--base-url`。
2. **启动加 `SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0`**：卡 6 上有那个僵尸服务残留的 4.55 GiB，
   触发 sglang 自带的跨 rank 空闲显存均衡检查**误报 fatal**
   （`sglang/srt/model_executor/model_runner.py:1069-1079`，它拿「跨 rank 取 min 的空闲显存」
   比本卡 `free × 0.9`，差 8.3 GiB 就 raise `The memory capacity is unbalanced`）。
   置 0 后该检查降级为 warning，**不触碰模型、调度与数值结果**。
   12-10 那次因为卡 6 干净，根本没触发。

## 未闭环项

- **Baseline 同口径的全量 GSM8K 逐题对比**：此前那份 Baseline 全量原始产物已从机器上丢失，
  需重跑一次（4~5 小时）才能给出「优化版 vs 同口径 Baseline」的逐题差异表。
  当前闭环的是「优化版 vs 规范给定的 95% 参考值」这一条口径。
