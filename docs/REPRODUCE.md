# Qwen3.5-35B-A3B MOE 推理性能优化 —— 复现说明

海光 BW1000 单机双卡（仅 6、7 号卡，TP=2）上的 SGLang 0.5.10rc0 + DTK 26.04 推理优化。

> **本文档是给评审用的复现手册**：按「应用优化内容 → 启动服务 → 全量精度测试 → 性能测试 → 得到提交结果」
> 的顺序写，每一步都能独立执行。

---

## 0. 结论速览

| 项 | Baseline | 优化版 |
|---|---|---|
| 30K input **Cmax**（唯一性能评分口径） | 10 | **25** |
| 60K input Cmax（支撑档位） | 3 | **10** |
| 128K input Cmax（支撑档位） | 0（OOM） | **1** |
| GSM8K Accuracy（全量 1319 题，无 `--limit`） | 95%（规范给定参考值） | **93.40%**（1232/1319，1319 全成功、0 报错） |
| 优化手段 | — | 6 组算子级改动 + 1 处框架级根因修复，全部以 env-gated monkey-patch 注入，**不改镜像源码** |

> **2026-12-17 独立复测**：容器重建后从头重跑「起服 → 生产形状暖机 → 官方脚本扫 C=24..26」，
> **Cmax = 25 复现**（C=25 trimmed TTFT_max 29.905 s / TPS_min 24.74，5 轮原始值全部 <30 s；
> C=26 两遍五轮共 10 次全部越线）。与 12-10 那次逐位一致（C=25 29.907 s）。
> 原始数据见 `submission/raw/recheck_20261217/`。

**核心思路**：官方基准参数 `--chunked-prefill-size -1` 让 30K 的 prefill 不可分割，
`--max-prefill-tokens 32768` 也拦不住超长请求，于是调度器一次 forward 只做一个请求的 prefill，
第 N 个请求要等前 N−1 个全部做完：

```
TTFT_max(C) ≈ C × T_prefill          =>   Cmax ≈ 30s / T_prefill
```

**绑定的约束是 TTFT，不是吞吐**（C=25 时 TPS_min 24.62，仍有 1.6 倍余量）。
所以全部优化都指向「把 30K prefill 的 GPU 时间压下去」，而不是提并发调度。
T_prefill：Baseline 2.98 s（单条）→ 优化版 1.24 s（单条）/ 2.38 s（两条同批，即 F(2)）。

**后来又找到两个更大的杠杆**（见 `report.md` 第 4.8~4.10 节）：

1. **`--max-prefill-tokens` 提到 65536**：调度器的 `add_one_req` 护栏是
   `real_input_tokens >= rem_input_tokens and len(can_run_list) != 0`，
   第一条 30720 进批后余 34816 ≥ 30720 ⇒ **第二条也能进批** ⇒ 一个 prefill 批装 2 条
   ⇒ `TTFT_max(C) ≈ ⌈C/2⌉ × T_batch`，把「每削 1 ms」的杠杆放大一倍。
   （代价：`mem_fraction_static` 必须从 0.87 降到 0.84，否则 M=61440 时
   MoE 中间张量峰值 5.5 GB 超过可用的 4.39 GB ⇒ 运行期 OOM。）
2. **消掉首批的一次性开销**：逐请求 TTFT 显示每批首 token 间隔约 2.30 s，
   但**第一批的首 token 在 3.72 s** ⇒ 首批多付约 1.4 s（首次为 M=61440 的
   2 GB MoE 中间张量做 cudaMalloc + Triton 特化编译；sglang 自带暖机只有 128 token，
   暖不到 30K 路径）。解法是服务就绪后打一发**生产形状**的暖机
   （`scripts/warmup_30k.py`，4 条并发 30720 token，形状与正式测量一致）。

---

## 1. 环境与固定内容（与官方规范一致）

| 项 | 值 |
|---|---|
| 容器镜像 | `harbor.sourcefind.cn:5443/dcu/admin/base/sglang:0.5.10rc0-ubuntu22.04-dtk26.04-py3.10-20260410` |
| 模型路径 | `/data/models/Qwen3.5-35B-A3B` |
| 精度数据集 | GSM8K（`/data/datasets/gsm8k`，evalscope 拉取） |
| 性能数据集 | random（官方脚本按 `--input-lengths` 随机生成） |
| 服务接口 | OpenAI 兼容，`http://127.0.0.1:30000/v1`，对外模型名 `/data/models/Qwen3.5-35B-A3B` |
| 硬件 | BW1000 单机双卡，`HIP_VISIBLE_DEVICES=6,7` |

**硬件规模、基础镜像、模型、数据集、评测口径均未更换**（规范第四章禁止事项）。

---

## 2. 优化内容与应用方法

### 2.1 原则

**不修改容器镜像里的任何 site-packages 文件。** 所有改动都是运行时 monkey-patch，
由一个启动器 `sglang_patched.py` 注入：

```
/data/lipf/qwen35/sglang_patched.py     <- 启动器（等价于 sglang CLI）
/data/lipf/qwen35/team/<组名>/patch_<组名>.py   <- 各组补丁（env-gated）
```

`SGLANG_PATCH_GROUPS` 是白名单（逗号分隔的组名，或 `all` / `none`）。
补丁文件在**模块顶层**生效，因此 sglang 派生出的 scheduler 子进程也会加载到。

### 2.2 应用步骤

```bash
# 1) 把补丁与启动器放进容器
docker cp sglang_patched.py lipf-qwen35:/data/lipf/qwen35/sglang_patched.py
docker cp -r team lipf-qwen35:/data/lipf/qwen35/team

# 2) 应用优化内容 = 设置下面第 3 节的环境变量（补丁即"装上"）
#    不需要改任何镜像文件，也不需要重新编译
```

### 2.3 补丁清单

| 组 | 文件 | 环境变量 | 作用 | 实测收益（30K prefill） |
|---|---|---|---|---|
| 框架根因修复 | `scripts/sglang_patched.py`（内置） | `SGLANG_PATCH_ATTN_MAX_LEN`<br>`SGLANG_PATCH_PREFILL_VARLEN` | 修 CUDA Graph 固化 `max_seqlen_k`；prefill 注意力改走非 paged bf16 varlen | 见 `report.md` |
| MoE 配置 | `scripts/tune_moe.py` 产物 | `SGLANG_MOE_CONFIG_DIR` | Triton fused-MoE 的 launch 配置调优 | 见 `report.md` |
| scheduler | `team/scheduler/patch_sched.py` | `SGLANG_SCHED_MAMBA_NOSYNC=1` | 消掉 GDN 混合调度里每层一次的 D2H 同步（63 次 → 1 次） | 见 `report.md` |
| gdn-kernel | `team/gdn-kernel/patch_gdn.py` | `SGLANG_PATCH_GDN=all` | GDN chunk 系列 launch 参数调优 + `fused_gdn_gating` 重写 + 中间量提前释放 | 见 `report.md` |
| moe-fuse | `team/moe-fuse/patch_moe_fuse.py` | `SGLANG_PATCH_MOE_SILU=triton`<br>`SGLANG_PATCH_MOE_SUM=triton` | **自研 Triton `silu_and_mul`**（2.41×）+ `moe_sum` 换 SGLang 自己的 Triton 版（1.30×，且 fp32 累加更准） | 见 `report.md` |
| int8 | `team/int8/patch_int8.py` | `SGLANG_INT8_MOE=1`<br>`SGLANG_INT8_MODE=w8a8` | routed expert 的 GEMM1/GEMM2 走 W8A8（int8 权重 + 激活逐 token 量化），配置表用 `moe_cfg_int8/` | 见 `report.md` |
| moe-quant | `team/moe-quant/patch_moe_quant.py` | `SGLANG_PATCH_MOE_QUANT=1` | **自研 2D tile 版激活量化 kernel**（原版 lmslim 是一行一个 program，GEMM2 的 A 有 24.6 万行 ⇒ 245 GB/s）。与原版**逐元素完全一致**，首次调用时自检、不一致就永久回退 | −28 ms/prefill |
| moe-quant 融合 | 同上 | `SGLANG_PATCH_MOE_FUSE_QUANT=1`（默认开） | **silu·mul 与 int8 量化融合**：cache2 的 bf16 写+读不再落盘，直接从 gateup 输出出 int8+scale；与两步路径**逐位一致**，合成张量自检不过就永久关闭 | 预计 −20~24 ms/批 |
| flash_attn 工作区 | `team/pa-ws/patch_pa_ws.py` | `SGLANG_PATCH_PA_WS_BYTES=1073741824` | **修 flash_attn `paged_attention` 固定 110MB workspace 越界**：EAGLE 高并发 + 长上下文时写越界 → HSA VMFault → 双 rank 一起崩服（实测崩溃阈值 = **47 路并发**，C=46 不崩、C=48 崩）。进程内改写 `.so` 里那两处编译期常量（等价于改 `constexpr int temp_out_size` 后重新编译），磁盘文件不动 | 见 `report.md` §4.12 / §7.1 |
| zz_conv1d_tile | `team/zz-conv1d-tile/patch_zz_conv1d_tile.py` | `SGLANG_CONV1D_TILE_BLOCK_N` 等<br>`SGLANG_CONV1D_TILE_SELFCHECK=1`（可选） | **自研 GDN `causal_conv1d` tile 版内核**：消除 4 个 tap 的 4× 读放大，与上游**逐位一致**（含 conv_state）；可选运行期自检 | 生产实测 −13.4 ms/批（96.9 → 83.5 ms） |
| 暖机脚本 | `scripts/warmup_30k.py` | `WARMUP_30K=1` | **生产形状暖机**：服务就绪后打 4 条并发 30720 token（prompt 构造与官方脚本同款、同一请求路径），消掉首批的一次性开销 | 见 `report.md` |

每组补丁都有独立开关，**关掉即回到未优化行为**，便于逐项 A/B。

---

## 3. 完整服务启动命令

```bash
# 容器内执行。GPU 锁用于避免多组并发占卡
bash /data/lipf/qwen35/team/with_gpu_lock.sh main \
  "bash /data/lipf/qwen35/run_opt.sh 30000 6,7"
```

`run_opt.sh` 等价于下面这一段（官方基线的 7 个 `SGLANG_*` 环境变量 + 本项目的优化）：

```bash
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_USE_FUSED_TOPK_SOFTMAX=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_USE_CUDA_IPC_TRANSPORT=1
export SGLANG_USE_MODELSCOPE=1
export HIP_VISIBLE_DEVICES=6,7

# ---- 本项目的优化 ----
export SGLANG_PATCH_ATTN_MAX_LEN=32768         # CUDA Graph 的 max_seqlen_k 上界（30K 档；128K 档改 132096）
export SGLANG_PATCH_PREFILL_VARLEN=1            # prefill 注意力走非 paged bf16 varlen
export SGLANG_PATCH_GROUPS=sched,gdn,moe_fuse,int8,moe_quant,zz_conv1d_tile,pa_ws
export SGLANG_SCHED_MAMBA_NOSYNC=1              # 消 D2H 同步
export SGLANG_PATCH_GDN=all                     # GDN 三项
export SGLANG_PATCH_MOE_SILU=triton             # 自研 Triton silu_and_mul
export SGLANG_PATCH_MOE_SUM=triton              # SGLang Triton moe_sum
export SGLANG_INT8_MOE=1                        # routed expert 走 W8A8
export SGLANG_INT8_MODE=w8a8
export SGLANG_MOE_CONFIG_DIR=/data/lipf/qwen35/moe_cfg_int8   # int8 版 MoE 配置表
export SGLANG_PATCH_MOE_FUSE_QUANT=1            # silu·mul + int8 量化融合（默认开）
export SGLANG_PATCH_PA_WS_BYTES=1073741824      # flash_attn paged_attention 工作区 110MB -> 1 GiB（修越界崩服）
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0  # 仅当目标卡上有他人残留显存时需要（见下）
# export SGLANG_CONV1D_TILE_SELFCHECK=1          # 可选：首次调用时做 conv1d 逐位自检

python3 /data/lipf/qwen35/sglang_patched.py serve \
    --model-path /data/models/Qwen3.5-35B-A3B \
    --attention-backend fa3 --mm-attention-backend fa3 --port 30000 \
    --speculative-algorithm EAGLE --speculative-num-steps 3 \
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
    --tp-size 2 --pp-size 1 --page-size 64 --mem-fraction-static 0.84 \
    --mamba-scheduler-strategy extra_buffer --kv-cache-dtype fp8_e5m2 \
    --trust-remote-code --max-prefill-tokens 65536 --chunked-prefill-size -1 \
```

就绪判据：

```bash
curl -fsS http://127.0.0.1:30000/health
```

> 首次启动要编译 + 抓 CUDA Graph，耗时较长（热缓存约 20s，冷编译可到 600s 以上，**不要误判成卡死**）。
> 启动日志里应能看到 `[PATCH] applied: ...` 一行，列出实际生效的补丁。

> **端口与 `SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK` 两个环境备注**
> ① **端口**：宿主机是 host 网络模式、**全机共享端口**。若 30000 已被别的容器占着，
> 改用其它空闲端口即可（`--port` 与基准脚本的 `--base-url` 同步改），官方基准脚本与参数不动。
> ② **`SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0`**：sglang 自带的跨 rank 空闲显存均衡检查
> （`model_runner.py:1069-1079`）在**目标卡上有他人残留显存**时会误报 fatal：
> 它拿「跨 rank 取 min 的空闲显存」比本卡 `free × 0.9`，差超过 10% 就 raise
> "The memory capacity is unbalanced"。本项目在 12-10 那次因为卡 6 干净没有触发；
> 12-17 复测时卡 6 有别的容器残留的 4.55 GiB ⇒ 置 0 让它降级为 warning。
> 该开关**不触碰模型、调度与数值结果**，只是把一个误报 fatal 变成告警。

---

## 4. 精度测试（复现步骤）

规范明令**不得**使用 `--limit` / 抽样 / 删题 / 跳题，Baseline 与优化版必须用**完全相同**的数据文件、
Prompt 模板、生成参数、答案提取与评分脚本。

```bash
evalscope eval \
  --model "/data/models/Qwen3.5-35B-A3B" \
  --api-url http://127.0.0.1:30000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --eval-batch-size 64 \
  --datasets gsm8k \
  --generation-config '{"timeout":120000,"max_tokens":32768,"temperature":0,"top_p":1,"extra_body":{"chat_template_kwargs":{"enable_thinking":true}}}' \
  --seed 42 \
  --work-dir "./eval_$(date +%Y%m%d_%H%M%S)"
```

准确率抽取（evalscope 1.14.1 的结构：`metrics[].score`，其中 `identity.name == "accuracy"`）：

```bash
python3 scripts/collect_accuracy.py ./eval_<时间戳>
```

**Baseline 口径说明**：见 `report.md`「Baseline 精度口径」一节 —— 官方基线参数**原样**在本机
会产出退化输出（框架级 CUDA Graph 缺陷，见 `report.md`「根因」），因此精度对比使用的是
「官方参数 + 该缺陷修复」的配置，两侧口径一致。

---

## 5. 性能测试（复现步骤）

官方脚本与参数**一个字都不改**（md5 `94d887f43ce9c89345210f20dcc6aa09`）：

```bash
cd /data/lipf/qwen35
python3 -u openai_concurrency_benchmark.py \
  --base-url http://127.0.0.1:30000/v1 \
  --model /data/models/Qwen3.5-35B-A3B \
  --tokenizer /data/models/Qwen3.5-35B-A3B \
  --api-mode completions \
  --input-lengths 30720 \
  --output-length 1000 \
  --rounds 5 \
  --start-concurrency 24 \
  --concurrency-step 1 \
  --max-concurrency 26 \
  --ttft-limit 30 \
  --tps-limit 15 \
  --temperature 0 \
  --timeout 1800 \
  --ignore-eos \
  --trust-remote-code \
  --output-dir benchmark_results_tp2 2>&1 | tee benchmark_tp2.log
```

判据（脚本内建）：每轮取所有请求里 TTFT 的最大值与 TPS 的最小值，
5 轮**掐头去尾保留 3 轮**取均值，要求 `trimmed(TTFT_max) < 30s` 且 `trimmed(TPS_min) > 15`，
且全部请求成功。从 24 开始扫是为了复现本次结果（规范允许从 10 开始）；
脚本在第一个不通过的并发处会自动停（并对失败档位复测一遍确认）。

**输入长度口径**：规范正文写「30k / 60k / 128k」，但规范 2.2.1 的示例命令原文是
`--input-lengths 30720`（即 30k = 30×1024）。**以规范示例命令为准**，三档统一用 K=1024：
30k→30720、60k→61440、128k→131072。

**评分只看 30K 档**（规范 3.2 的评分表表头即 `30K input Cmax`）。60K/128K 是支撑档位，
需保证服务不崩、不 OOM。

---

## 6. 目录说明

```
sglang_patched.py            启动器 + 内置补丁（框架根因修复）
team/<组名>/patch_<组名>.py   各优化组的补丁（与容器内 /data/lipf/qwen35/team/ 一一对应）
team/pa-ws/patch_pa_ws.py    flash_attn paged_attention 固定 110MB 工作区越界的修复（§4.12）
scripts/                     基准脚本、精度抽取、各项微基准与调优脚本
scripts/verify_pa_ws.py      工作区常量的审计/自检工具（指令形态定位 + 容量表 + 端到端改写校验）
scripts/verify_pa_ws_gpu.sh  带对照组的 GPU 复现验证（不修则崩 / 修后不崩）
scripts/verify_pa_ws_threshold.sh  崩溃并发阈值实测（对照：不打补丁）
scripts/verify_pa_ws_threshold2.sh 崩溃阈值第二轮/三轮（CS="32 36 40" / "44 46 48"）
scripts/run_support_60k.sh    支撑档位 60K 的优化版 Cmax 扫描
scripts/stress_pa_ws.py      复现用的高并发长上下文压测客户端
notes/kernel_budget.md       30K prefill 的权威逐 kernel 账单（所有小组的共同标尺）
notes/critical_path.md       临界路径模型：Cmax = 30s / T_prefill
submission/report.md         优化点说明、机制、精度与性能结果、已知限制
submission/scripts/          实际使用的跑批脚本（起服 / 性能扫描 / 全量精度 / 支撑档位扫描），与容器内同名文件一致
submission/raw/              原始 benchmark JSON、服务端日志、精度产物、修复验证证据
submission/raw/recheck_20261217/  2026-12-17 独立复测（Cmax=25 复现）：summary.json / bench.log / 服务端日志 / 跑批日志
```

---

## 7. 已知限制

见 `report.md` 最后一节。
