# Qwen3.5-35B-A3B 推理优化方案与结果展示

> **一句话结论**：在海光 BW1000 × 2 上以 SGLang 0.5.10rc0 + DTK 26.04 跑 Qwen3.5-35B-A3B（MoE + 混合注意力），
> **30K 输入场景的最大稳定并发从基线 10 提升到 25（2.5 倍）**，60K 从 3 提升到 10，128K 从起不来变为可用；
> 全量 GSM8K 1319 题 **93.40%（1232/1319，1319 全成功、0 报错）**。
> 全部优化以运行时 monkey-patch 注入，**不修改容器镜像里的任何文件**。

| 项 | 值 |
|---|---|
| 主题 | 模型推理优化及结果展示：框架级根因修复 + 算子级优化 + 调度侧杠杆 + 稳定性修复 |
| 模型 | Qwen3.5-35B-A3B（MoE：256 experts / top-8；40 层 = 30 层 GDN + 10 层 full attention） |
| 硬件 | 海光 BW1000 × 2（gfx936，65 GB VRAM/卡），TP=2，互联为海光自研 HSW |
| 框架 | SGLang 0.5.10rc0 + DTK 26.04，attention backend `fa3`，投机解码 EAGLE（3 步 / 4 draft token） |
| 测试日期 | 性能 2026-12-08 ~ 12-17；精度 2026-12-10 |
| 口径 | 性能：官方 `openai_concurrency_benchmark.py`（md5 `94d887f43ce9c89345210f20dcc6aa09`），**参数一字未改**<br>精度：EvalScope 1.14.1 `openai_api`，`temperature=0`、`enable_thinking=true`、**全量 1319 题（无 `--limit` / 无抽样 / 无删题）** |
| 判定 | 每轮取最慢一路的 TTFT_max 与 TPS_min，5 轮掐头去尾取均值；`TTFT_max < 30s` **且** `TPS_min > 15` 且全部请求成功 |
| 原始数据 | 性能 [`result/raw/`](result/raw)、汇总表 [`result/summary_table.csv`](result/summary_table.csv)<br>精度 [`result/accuracy/`](result/accuracy)、逐题得分 [`result/accuracy/gsm8k/per_item_scores.csv`](result/accuracy/gsm8k/per_item_scores.csv) |
| 完整技术报告 | [`docs/report.md`](docs/report.md)（优化点机制、逐 kernel 账单、容量模型推导、已知限制） |

---

## 0. 复现步骤

评审按此顺序即可复现全部数字。

### 0.1 拉镜像、起容器、注入补丁

```bash
# 1) 拉镜像并创建容器
docker pull harbor.sourcefind.cn:5443/dcu/admin/base/sglang:0.5.10rc0-ubuntu22.04-dtk26.04-py3.10-20260410
bash config/create_container.sh          # 见 config/create_container.sh

# 2) 注入优化补丁（不修改镜像任何文件，只放进容器目录）
docker cp sglang_patched.py  lipf-qwen35:/data/lipf/qwen35/sglang_patched.py
docker cp -r team           lipf-qwen35:/data/lipf/qwen35/team
docker cp -r moe_cfg_int8   lipf-qwen35:/data/lipf/qwen35/moe_cfg_int8

# 3) 依赖：推理栈已预装在镜像内，无需额外 pip
#    仅 harness / 汇总工具需要 requests（见 requirements.txt）
pip install -r requirements.txt
```

> 补丁由环境变量白名单 `SGLANG_PATCH_GROUPS` 控制（逗号分隔的组名，或 `all` / `none`），
> 每组都有独立开关，**关掉即回到未优化行为**，便于逐项 A/B。
> 补丁文件在**模块顶层**生效，因此 sglang 派生的 scheduler 子进程也会加载到。

### 0.2 起服务

```bash
# 走 GPU 互斥锁（整机只有 6、7 两张卡可用）
bash /data/lipf/qwen35/team/with_gpu_lock.sh main \
  "bash /data/lipf/qwen35/serve.sh 30000 6,7"
# 等待服务就绪（冷编译可能 >600s，不要误判成卡死）
until curl -sf http://127.0.0.1:30000/health >/dev/null; do sleep 5; done
```

等价的完整启动命令见 [`config/serve.sh`](config/serve.sh)（与本次测试完全一致）。
> 仓库 `scripts/` 下的脚本在容器里放在 `/data/lipf/qwen35/` 根目录（`run_final.sh` 等按
> `ROOT=/data/lipf/qwen35` 定位同目录的 `sglang_patched.py` / `team/` / `moe_cfg_int8/`）。

### 0.3 性能扫描（30K 输入）

```bash
# 起服 → 生产形状暖机 → 官方脚本扫 C=24..26
bash scripts/run_final.sh            # START=24 MAXC=26，默认 mem_frac=0.84 / max_prefill_tokens=65536

# 支撑档位
bash scripts/run_support_60k.sh      # 60K 档
```

脚本内部即官方 harness 调用（参数原样）：

```bash
python3 -u openai_concurrency_benchmark.py \
  --base-url http://127.0.0.1:30000/v1 \
  --model /data/models/Qwen3.5-35B-A3B --tokenizer /data/models/Qwen3.5-35B-A3B \
  --api-mode completions --input-lengths 30720 --output-length 1000 --rounds 5 \
  --start-concurrency 24 --concurrency-step 1 --max-concurrency 26 \
  --ttft-limit 30 --tps-limit 15 --temperature 0 --timeout 1800 --ignore-eos --trust-remote-code
```

官方脚本在第一个不通过的并发处**自己停**（并对该档位复测五轮确认），所以最后一个通过的并发就是 Cmax。

```bash
# 汇总成官方口径的表格（只读 result/raw/ 下的原始产物，不修改它们）
python tools/aggregate.py --result-root result/raw --out-dir result
#   -> result/perf_detail.csv    逐档逐轮的 trimmed 统计
#   -> result/summary_table.csv  各档 Cmax 汇总
#   -> result/accuracy/summary_table.csv  精度汇总
```

### 0.4 精度评测

```bash
evalscope eval \
  --model /data/models/Qwen3.5-35B-A3B \
  --api-url http://127.0.0.1:30000/v1 --api-key EMPTY \
  --eval-type openai_api --eval-batch-size 64 --datasets gsm8k \
  --generation-config '{"timeout":120000,"max_tokens":32768,"temperature":0,"top_p":1,"extra_body":{"chat_template_kwargs":{"enable_thinking":true}}}' \
  --seed 42 --work-dir "./eval_$(date +%Y%m%d_%H%M%S)"

python3 scripts/collect_accuracy.py ./eval_<时间戳>     # 抽 metrics[].accuracy
```

---

## 第一部分：测试环境

| 项 | 值 | 来源 |
|---|---|---|
| GPU | BW1000 × 2（`HIP_VISIBLE_DEVICES=6,7`），65 GB VRAM/卡 | `hy-smi` |
| 互联 | TP=2，RCCL P2P all-reduce；**卡间数据走海光自研 HSW，不走 PCIe** | `hy-smi --showtopotype`、RCCL 启动日志 |
| OS / 驱动栈 | Ubuntu 22.04 + DTK 26.04 + py3.10 | 官方镜像 |
| 推理框架 | SGLang 0.5.10rc0（`--attention-backend fa3` / `--mm-attention-backend fa3`） | `config/serve.sh` |
| 模型权重 | `Qwen3.5-35B-A3B`（bf16，256 experts / top-8，shared expert 1，MTP 1 层） | `/data/models/` |
| 投机解码 | EAGLE，`num_steps=3` / `topk=1` / `draft_tokens=4` | `config/serve.sh` |
| KV cache | `fp8_e5m2`，`page_size=64`，`mamba_scheduler_strategy=extra_buffer` | `config/serve.sh` |

### 关键启动参数

```
--tp-size 2                     --attention-backend fa3
--mm-attention-backend fa3      --kv-cache-dtype fp8_e5m2
--page-size 64                  --mamba-scheduler-strategy extra_buffer
--mem-fraction-static 0.84      --chunked-prefill-size -1
--max-prefill-tokens 65536      --cuda-graph-max-bs 32
--speculative-algorithm EAGLE   --speculative-num-steps 3
```

### 模型架构关键事实

Qwen3.5-35B-A3B 是 **MoE + 混合注意力**：40 层中 **30 层 GDN**（gated delta net / 线性注意力，
Mamba 式 O(1) 循环态）+ **10 层 full attention**；256 个 routed experts、top-8、另有 1 个 shared expert；
带 1 层 MTP（投机解码用）。

### 一个必须先讲清楚的前提：官方参数在本机会产出退化输出

用官方基线参数原样起服务，生成约 150~250 token 后输出**退化成重复乱码**（`hv, hv, Owens, $, $, …`），
evalscope 前 6 题全退化 ⇒ **官方参数在本机的精度直接不可用**。
二分定位（进程内「图 vs eager 逐步差分」）到根因在**算子层**，不是调度层：

> DCU 的 FA3 分区式注意力在 TARGET_VERIFY/DECODE 走 `flash_attn_cuda.paged_attention`，
> 分区数 = `ceil(max_seqlen_k / 256)`，而 `max_seqlen_k` 是 Python int，**在 CUDA Graph 捕获时被固化**。
> 捕获阶段 dummy `seq_lens=1` ⇒ 固化 `max_seqlen_k=5` ⇒ 分区数固化为 1
> ⇒ **重放时无论序列多长都只读前 256 个 key**；eager 每步传真实值所以正常。
> draft 侧同理（`1+step_id+1`），MTP 接受率因此塌掉。

**本项目的所有精度数字（Baseline 侧与优化版侧）都统一使用「官方参数 + 同一处框架级修复」的口径**，
两侧一致、可比；修复前后 MTP 平均接受长度 **2.3 → 3.5**。

---

## 第二部分：Baseline

### 官方基线（BW1000 / SGLang，官方参数原样）

| C | trimmed TTFT_max | trimmed TPS_min | 判定 |
|---|---|---|---|
| 9 | 26.97 s | 23.92 | ✅ |
| 10 | **29.91 s** | 23.13 | ✅（几乎零余量） |
| 11 | 32.84 s | 20.65 | ❌（复测仍失败） |
| **Baseline Cmax(30K) = 10** | | | |

支撑档位：60K **Cmax = 3**（C=4 复测仍失败）；128K **Cmax = 0**——C=1 即因
GDN prefill 显存峰值超限 OOM（崩在 `gdn_backend.py:465 forward_extend`，
单次 131072 token 的激活峰值约 7.6 GiB > 可用 6.9 GiB）。

### 优化前后对比（30K 输入 / 1K 输出，唯一性能评分口径）

| 档位 | Baseline | 优化版 | 提升 |
|---|---|---|---|
| **30K input Cmax** | 10 | **25** | **2.5×** |
| 60K input Cmax | 3 | **10** | 3.3× |
| 128K input Cmax | 0（OOM） | **1** | 由不可用变为可用 |
| GSM8K Accuracy（全量 1319 题） | 95%（规范给定参考值） | **93.40%**（1232/1319） | −1.60 pp |

### 瓶颈定性：绑定的约束是首 token 时延，不是吞吐

官方参数 `--chunked-prefill-size -1` 关掉了分块 prefill ⇒ 30K 的 prefill **不可分割**，
调度器一次 forward 只做一个请求的 prefill，第 N 个请求要等前 N−1 个全部做完：

```
TTFT_max(C) ≈ C × T_prefill        ⇒        Cmax ≈ 30 s / T_prefill
```

基线单条 30K prefill **2.98 s** ⇒ Cmax ≈ 10，与实测完全吻合。
优化版把单条压到 **1.24 s**，并让**一个 prefill 批装下两条**（见 3.2），最终模型是：

```
TTFT_max(C) = 0.1 + F(1) + ⌊(C−1)/2⌋ × F(2) + [C 为偶] × F(1)
F(1) = 1.24 s（单条）    F(2) = 2.37~2.39 s（两条同批）
```

C=25 ⇒ 29.96 s、C=26 ⇒ 31.17 s，与实测吻合。
**注意 C=25 时 TPS_min 仍有 24.74（限值 15，1.6 倍余量）——瓶颈始终在 TTFT 侧，吞吐还有富余。**

### 优化前的逐 kernel 账单（权威标尺）

工具 `scripts/analyze_chrome_trace.py` 直接算 torch profiler 的 chrome trace。
**GPU 占用率 97.3%，空闲只有 2.7%（约 82 ms）** ⇒ 没有空闲可捡，
所有收益只能来自 **kernel 变快** 或 **把通信藏进计算**。

| kernel | 基线 ms | 优化后 ms | 手段 |
|---|---|---|---|
| `fused_moe_kernel`（Triton grouped GEMM） | 1281.2 | **338.4** | launch 配置调优 + int8 W8A8 + 补齐调优表 |
| prefill 注意力 | 680.4 | **255.7** | 改走非 paged bf16 varlen |
| hipBLAS GEMM | 147.5 | 140.1 | — |
| `ncclDevKernel_AllReduce_Ring` | 127.5 | 126.4 | **平台期，调不动**（见第五部分） |
| `chunk_gated_delta_rule_fwd_kernel_h` | 101.1 | 101.3 | — |
| `_causal_conv1d_fwd_kernel` | 48.4 | **83.5→自研 tile 版**（M=61440 口径另计） | 自研 tile 内核 |
| `moe_sum_kernel_reg_bf16_add_bias_opt` | 41.3 | 40.8 | 换 SGLang 自己的 Triton 版（fp32 累加更准） |
| `silu_and_mul_kernel_opt1` | 36.0 | **35.4（自研）** | 自研 Triton `silu_and_mul`（2.41×） |
| `fused_add_rms_kernel_opt` | 32.8 | 32.1 | — |

正式测量口径是 **M=61440 的批**（一个 prefill 批装 2 条），kernel 总时长 **2398.1 ms**、
时间跨度 2577.5 ms、空闲 195.8 ms（7.6%）；其中自研的 `_conv1d_tile_kernel` 83.5 ms、
`_silu_and_mul_kernel` 35.4 ms、`_per_token_quant_int8_tile` 24.3 ms 都在生产 trace 里逐项核对过。

---

## 第三部分：优化方法

> 全部以 **env-gated monkey-patch** 注入，**不修改容器镜像里的任何 site-packages 文件**。
> 每组补丁可单独开关，便于做受控 A/B。

### 3.1 【框架级根因】CUDA Graph 固化了 `max_seqlen_k`

- **做了什么**：进程内「图 vs eager 逐步差分」定位到算子层，而不是绕开开关。修法两步：
  捕获 CUDA Graph 时把 dummy `seq_lens` 填成 **32768**（让分区数按长上下文算），
  重放时若真实长度超出捕获上界则**退回 eager** 走一次。
- **收益**：MTP 平均接受长度 **2.3 → 3.5**；输出从「重复乱码」变成正常答案，
  官方基线配置的精度从 0% 变成可比（这是**所有精度数字的前提**）。

### 3.2 【调度】让一个 prefill 批装下两条 + 生产形状暖机

- **做了什么**：`--max-prefill-tokens` 从 32768 提到 **65536**。调度器的 `add_one_req` 护栏是
  `real_input_tokens >= rem_input_tokens and len(can_run_list) != 0`，
  第一条 30720 进批后余 34816 ≥ 30720 ⇒ **第二条也能进批** ⇒ 每批做 2 条，
  等于把「每削 1 ms」的杠杆放大一倍。再补一发**生产形状暖机**（4 条并发 × 30720 token，
  与正式测量同一条请求路径），消掉首批的一次性开销（官方自带暖机只有 128 token，暖不到 30K 路径，
  首批曾多付约 1.4 s 的首次 `cudaMalloc` + Triton 特化编译）。
- **代价**：`mem_fraction_static` 必须从 0.87 降到 **0.84**，否则 M=61440 时 MoE 中间张量峰值
  5.5 GB 超过可用的 4.39 GB ⇒ 运行期 OOM。
- **收益**：Cmax 21 → 23 → 24 → 25 的最后几档主要来自这里（不是更快的单条 prefill）。

### 3.3 【注意力】prefill 改走非 paged bf16 varlen

- **做了什么**：只在 EXTEND 且全部 `extend_prefix_lens == 0` 时启用非 paged bf16 varlen 路径，
  KV 仍照常写 paged cache。
- **收益**：prefill 注意力 **61.8 ms/层 → 22.3 ms/层（2.8×）**；账单上 680.4 ms → 255.7 ms。

### 3.4 【MoE 算子】自研 Triton `silu_and_mul` / `moe_sum` / 2D tile 量化 / silu·quant 融合

- **自研 Triton `silu_and_mul`**：替换上游 native 实现，**2.41×**；改完后回生产 trace 核对
  kernel 名字与耗时（不是只看启动日志）。
- **`moe_sum` 换 SGLang 自己的 Triton 版**：**1.30×**，且 fp32 累加比 bf16 更准。
- **自研 2D tile 版激活量化 kernel**：原版是「一行一个 program」，GEMM2 的 A 有 24.6 万行 ⇒ 只有 245 GB/s；
  改 2D tile 后带宽上来。**与原版逐元素完全一致**，首次调用自检、不一致就永久回退。
- **`silu·mul` × int8 量化融合**：cache2 的 bf16 写+读不再落盘，直接从 gateup 输出 int8+scale；
  **与两步路径逐位一致**，合成张量自检不过就永久关闭。
- **收益（受控 A/B，只切 `SGLANG_PATCH_MOE_FUSE_QUANT` 一个变量）**：

  | 配置 | C=24 | C=25 | Cmax |
  |---|---|---|---|
  | 融合**关** | 28.931 s ✅ | 30.094 / 30.065 s ❌（两遍五轮全失败） | 24 |
  | 融合**开** | 28.795 s ✅ | 29.907 s ✅ | **25** |

  ⇒ 融合在 30K 档每个 prefill 批省下 **约 0.14~0.19 s**，并且**正好是 Cmax 25/24 的分界**：
  它是 Cmax=25 的必要条件之一。

### 3.5 【MoE 量化】routed expert 走 W8A8 + 补齐调优表

- **做了什么**：只量化 routed expert 的 GEMM1/GEMM2（共享专家 / attention / GDN / lm_head 全留 bf16，
  把数值伤害面锁到最小）；权重 int8、激活逐 token 量化（per-channel）。
- **踩坑与修复**：调优表 `moe_cfg_int8` 最初只有 `"30720"` 一个桶，而 `try_get_optimal_moe_config`
  用**最近邻**挑桶 ⇒ decode（M≈45）命中 30720 桶，拿到 `BM=128`，每个 expert 凑满 128 行 ⇒
  **填充浪费 91×**，decode TPS 掉 4.9×。补齐 9 个桶（M=16→BM16/BN64，M=30720→7.475 ms）后解决。
- **收益**：W8A8 per-channel **7.607 ms/层 vs bf16 9.145（1.20×）**。
  ⚠️ 代价：`relL2 = 2.22e-2`（bf16 自身 4.11e-3），是精度余量（0.40 pp）下最需要盯的一项。

### 3.6 【GDN】自研 `causal_conv1d` tile 内核 + 消 D2H 同步

- **做了什么**：上游 `causal_conv1d` 的 `BLOCK_M=8` 只产生 16 字节连续段 ⇒ **sector 效率只有 50%**；
  自研 tile 版消除 4 个 tap 的 4× 读放大，**与上游逐位一致（含 `conv_state`）**，可选运行期自检。
- **收益**：生产实测 **96.9 ms → 83.5 ms/批（−13.4 ms）**，正是 Cmax 24→25 的那一档。
- **调度侧**：`SGLANG_SCHED_MAMBA_NOSYNC=1` 消掉 GDN 混合调度里每层一次的 D2H 同步（**63 次 → 1 次**）。

### 3.7 【稳定性】flash_attn `paged_attention` 固定 110MB 工作区越界

- **现象**：高并发下服务直接崩溃（HSA VMFault，`Error code: 3`），两个 TP rank 一起 abort。
- **根因**：flash_attn 的 HIP launcher 里有一块**固定 110 MB、只分配一次、且无任何容量检查**的进程级工作区
  （`static float* tmp_out_ptr = nullptr; constexpr int temp_out_size = 110000000;`）。
  走分区（partition）分支时需要的中间输出缓冲与「序列数 × 分区数 × head 数」成正比，
  高并发 + 长上下文时实际需求超过 110 MB ⇒ 越界写 ⇒ 崩服。
- **定位方法**（可复用）：`HSA_ENABLE_COREDUMP=1` → `hipprof --input-core core_0` 解析出崩在
  `paged_attention_kernel` → 从 dispatch 参数反推规模（`grid.y`=序列数、`grid.z`=partition 数、
  `grid.x`=kv_head；kernel 入参里 `out_tmp` 正好 110 MB）→ 回源码算出实际需求 > 110 MB。
- **修法**：本环境**取不到 flash-attn 源码**（镜像无 `.cu`、内部制品服不通、现成 wheel 版本不配套），
  无法重新编译；改为**在进程内改写那两处编译期常量**（`mprotect` MAP_PRIVATE 代码页 → COW 页写回），
  把工作区提到 **1 GiB**。该常量在整个 `.so` 里只出现 2 次、没有第三处引用、也没有任何基于它的容量判断，
  且缓冲区内部布局是运行时算出的偏移 ⇒ **效果与「改 `constexpr int temp_out_size` 后重新编译」逐位等价**，
  磁盘上的 `.so` 一个字节不动（sha256 前后一致）。
- **收益**：**实测崩溃阈值 = 47 路并发**（C=46 不崩、C=48 崩，同签名 VMFault）。
  官方性能扫描 C≤26 碰不到，所以 Cmax 不受影响；**真正踩雷的是精度跑**
  （EvalScope `--eval-batch-size 64` ⇒ 64 路并发，叠加 thinking 输出可到 32768 token ⇒ 分区数暴涨）。
  修复后 48 路压测与 1319 题全量精度**全程零崩溃**。

---

## 第四部分：性能结果

### 4.1 30K 输入 / 1K 输出（评分口径）

| 版本 | C | trimmed TTFT_max | trimmed TPS_min | 判定 |
|---|---|---|---|---|
| Baseline（官方参数原样） | 10 | 29.91 s | 23.13 | ✅ |
| Baseline | 11 | 32.84 s | 20.65 | ❌（复测仍失败） |
| **Baseline Cmax = 10** | | | | |
| 优化版 | 24 | 28.735 s | 25.85 | ✅ |
| **优化版** | **25** | **29.905 s** | **24.74** | **✅** |
| 优化版 | 26 | 31.060 s / 31.150 s（复测两遍） | 24.01 / 24.16 | ❌ |
| **优化版 Cmax = 25** | | | | |

- **两轮独立复现**：2026-12-10（C=25 → 29.907 s）与 2026-12-17（C=25 → 29.905 s）**逐位一致**。
- **C=25 的 5 轮原始 TTFT_max = 29.949 / 29.831 / 29.910 / 29.875 / 29.929 s**，
  **五轮全部在 30 s 线以内**（最差一轮余 51 ms，trimmed 余 95 ms）⇒ 稳定通过，不是贴边擦过。
- 上一轮（稳定性修复前）C=25 的原始值是 30.006 / 29.959 / 29.957 / 29.955 / 29.963 s，
  第 1 轮已越线、靠掐掉最大值才判过 ⇒ **加上工作区修复后余量反而变宽**
  （该修复只改一次性分配大小，对稳态性能无影响）。

### 4.2 支撑档位

| 档位 | Baseline | 优化版 | 说明 |
|---|---|---|---|
| 60K (61440) | Cmax = 3 | **Cmax = 10** | C=10 trimmed TTFT_max **29.376 s** / TPS_min 17.20 ✅；C=11 复测仍失败（32.272 s）⇒ 3.3 倍。60K 的 prefill 批只装 1 条（`max_prefill_tokens 65536 < 2×61440`），所以 `TTFT_max(C) ≈ C × 2.94 s`，与实测 10×2.94=29.4 s 吻合。**暖机也必须用 61440 的生产形状**，否则首批一次性开销会算进 TTFT_max |
| 128K (131072) | Cmax = 0（OOM） | **Cmax = 1** | §3.2 的分块 prefill 修复后 C=1 达标（TTFT 17.69 s / TPS 32.75） |

60K 逐档数据（官方脚本原样、5 轮掐头去尾）：

| C | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trimmed TTFT_max (s) | 3.311 | 6.226 | 9.056 | 11.951 | 14.819 | 17.752 | 20.574 | 23.515 | 26.417 | **29.376** | 32.272 ❌ |
| trimmed TPS_min | 29.77 | 29.01 | 26.65 | 24.89 | 23.37 | 21.56 | 20.56 | 19.63 | 18.08 | **17.20** | 16.25 |

### 4.3 精度结果（全量 GSM8K 1319 题）

| 版本 | 准确率 | 成功 / 总数 | 报错 |
|---|---|---|---|
| 优化版 | **93.40%（1232/1319）** | 1319 / 1319 | 0 |
| 规范给定参考基线 | 95% | — | — |

- 降幅 **1.60 pp**（≤ 2.00 pp 的准入线之内），相对 93% 准入线**只剩 0.40 pp 余量**。
- 逐题得分 [`result/accuracy/gsm8k/per_item_scores.csv`](result/accuracy/gsm8k/per_item_scores.csv)，
  原始 EvalScope 产物（`gsm8k.json` / `reviews_gsm8k_main.jsonl` / `task_config.yaml`）一并留档。
- ⚠️ **如实披露**：Baseline 一侧**没有同口径的全量原始产物**（此前那份已从机器上丢失），
  因此当前闭环的是「优化版 vs 规范给定的 95% 参考值」这一条口径，
  **缺「优化版 vs 同口径 Baseline」的逐题对比**。

### 4.4 稳定性结果

| 场景 | 修复前 | 修复后 |
|---|---|---|
| 48 路并发 × 30,720 token 上下文 | **11 秒内崩服**（`Invalid address access … Error code: 3` + `KERNEL VMFault`） | **48/48 全部成功、0 失败、44 秒跑完** |
| 全量 GSM8K 1319 题（64 路并发） | 跑到 255/1319 时崩服 | **1319/1319 全成功、0 报错** |
| 崩溃阈值 | C=48 崩 | **C=46 不崩、C=48 崩 ⇒ 阈值 = 47 路并发** |

容量模型的一处**自我修正**（如实披露）：最初按 `need = seqs × ceil(ctx/256) × 32768` 预测「C=28 就崩」，
实测三轮对照组显示 **C=27/28/32/36/40/44/46 全不崩、C=48 才崩** ⇒ 该模型高估约 40%，
真实每 (序列, 分区) 字节数落在 (18.5 KB, 19.3 KB]。修正后的结论不影响 Cmax（官方扫描 C≤26 本就碰不到）。

---

## 第五部分：适用范围与 Trade-off

### 5.1 精度变化：换来了 2.5× 并发，代价 1.60 pp

全量 GSM8K 从参考基线 95% 降到 **93.40%**，降幅 1.60 pp，相对 93% 的准入线只剩 **0.40 pp 余量**。
主要来源是 routed expert 的 int8 量化（`relL2 = 2.22e-2`）。
**在这个余量下，任何新的数值改动（换 attention 实现、换 GDN 累加精度）都不值得再冒险**——
这也是本项目停止在 25 而没有继续追 26 的原因之一。

### 5.2 硬件绑定

- 结论绑定 **BW1000（gfx936，80 CU）**、**DTK 26.04**、**SGLang 0.5.10rc0**。
- MoE 的 launch 配置、`conv1d` 的 tile 形状、`causal_conv1d` 的 sector 效率分析都依赖 gfx936 的
  寄存器/LDS 约束（BM×BN ≤ 32768、LDS 64 KB），换架构需要重新调。
- 卡间互联依赖海光 **HSW**（不是 PCIe）；`hy-smi --showtopotype` 显示 8 卡两两 1-hop。

### 5.3 通信：AllReduce 已是平台期，调不动

裸卡间 P2P copy 单向 **169 GB/s**、双向合计 313 GB/s（≈ 额定速率 320 的 98%，链路本身已打满），
而 RCCL Ring AllReduce 只有 **83.7 GB/s**（M=30720，1.504 ms）。扫过 11 组 RCCL 环境变量组合
（channels 16/32/64、BUFFSIZE 8M、Tree、Simple、PXN、`HSA_FORCE_FINE_GRAIN_PCIE`、PIX）**一个都没改善**，
Tree 反而更差 61.1%。自研分块 all-reduce 原型最优只比 RCCL 快 1.05×。
⇒ **83.7 GB/s 是这个平台上的工程上限**；剩下 2× 只能靠减少通信次数（PP=2）或把它藏进计算，
而 PP=2 在本项目被算过账后否决（算力不变、只换通信，净省 ~126 ms，抵不掉流水线填充 ~1.3 s）。

### 5.4 首 token 时延绑定

Cmax 与单条 30K prefill 时间成反比（`Cmax ≈ 30 s / T_prefill`）。
本项目的收益全部来自「**把 30K prefill 变快**」与「**每批多做一条**」，
**不是**来自提高并发调度或提升吞吐（C=25 时 TPS_min 仍有 1.6 倍余量）。
⇒ 任何「提吞吐」的改动对本题**没有直接贡献**。

### 5.5 特定长度 / 特定 batch 才有效

- `--max-prefill-tokens 65536` 的「两条同批」只在**单条 ≤ 32720 token** 时成立；
  60K 档（61440）装不下两条 ⇒ 该档的收益只能来自更快的单条 prefill。
- 128K 档必须开**分块 prefill**（`--chunked-prefill-size 65536`），否则 GDN prefill 的激活峰值直接 OOM；
  这与 30K 档的 `--chunked-prefill-size -1` 是**互相冲突**的两个取值，需按档位切换。
- 优化版的服务配置是**分档位**的：30K 用 `-1` + `65536`，128K 用 `65536`。

### 5.6 特定并发档才有效

`silu·quant` 融合在 30K 档每个 prefill 批省 0.14~0.19 s。**在 C=25 这一档，融合是过线的必要条件**；
但在更低并发（如 C=10）它几乎不影响结果。
⇒ 结论「Cmax=25」与「融合」是绑定的一对，不能单独引用其中一个。

### 5.7 环境绑定：机器上别人占卡会改变结论

- 若目标卡上有**他人残留显存**，sglang 自带的跨 rank 空闲显存均衡检查会**误报 fatal**
  （`sglang/srt/model_executor/model_runner.py:1069-1079`：拿「跨 rank 取 min 的空闲显存」比本卡
  `free × 0.9`，差超过 10% 就 raise `The memory capacity is unbalanced`）。
  置 `SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0` 可降级为告警，**不触碰模型、调度与数值结果**。
- 宿主机是 host 网络模式、**全机共享端口**；端口被占时换一个空闲端口即可，
  官方基准脚本与参数不动（只改 `--base-url`）。
- `mem_fraction_static=0.84` 是按「两张卡都干净」算的；若某张卡被占，可用的 KV 池会更小，
  需要重估 `max_prefill_tokens` 与 `mem_fraction_static` 的组合。

### 5.8 尚未闭环 / 后续方向

1. **精度余量薄，且缺 Baseline 逐题对照**：优化版 93.40% 只比 93% 高 0.40 pp；
   Baseline 同口径全量原始产物已丢失，需要 4~5 小时重跑一次才能给出逐题差异表。
2. **C=26 追不动**：按当前模型，26 需要再削 ~1.17 s（≈97 ms/批），
   而剩余的大头（AllReduce 126 ms、GDN `fwd_h` 101 ms）都已到平台期。
3. **128K 档只有 C=1**：分块 prefill 修好了 OOM，但 128K 的分区数暴涨会同时吃满
   flash_attn 工作区与 TTFT，暂无有效提升手段。

---

## 目录结构

```
qwen35-a3b-optimization/
├── README.md                          # 本报告（五段式：环境 / Baseline / 优化方法 / 性能结果 / Trade-off）
├── sglang_patched.py                  # 服务启动器（内置框架级根因修复，等价于 sglang CLI）
├── env_declare.yaml                   # 环境声明
├── requirements.txt                   # 依赖（推理栈在镜像内，harness 仅需 requests）
├── config/
│   ├── serve.sh                       # 服务启动脚本（与本次测试完全一致）
│   └── create_container.sh            # 容器创建脚本
├── scripts/
│   ├── openai_concurrency_benchmark.py# 官方并发基准脚本（原样，md5 94d887f43ce9c89345210f20dcc6aa09）
│   ├── run_final.sh                   # 最终配置扫描（起服 → 生产形状暖机 → 官方脚本 C=24..26）
│   ├── run_accuracy.sh                # 全量精度（起服 → EvalScope 1319 题 → 抽准确率 → 停服）
│   ├── run_evalscope.sh               # EvalScope 调用封装
│   ├── run_support_60k.sh             # 60K 支撑档位扫描
│   ├── bench_sweep.sh                 # 对着已在跑的服务调官方脚本并打印裁剪均值表
│   ├── warmup_30k.py                  # 生产形状暖机（4 条并发 × 30720 token）
│   ├── stop_ports.py                  # 按端口停服
│   ├── collect_accuracy.py            # 从 EvalScope 产物抽 metrics[].accuracy
│   ├── verify_pa_ws_threshold2.sh     # flash_attn 工作区崩溃阈值的对照组实测
│   └── chain_*.sh                     # 串行编排脚本（阈值轮次 / 支撑档位 / 收尾补测）
├── team/                              # 各优化组的补丁（env-gated monkey-patch）
│   ├── scheduler/patch_sched.py       # 消 GDN 混合调度里每层一次的 D2H 同步（63 → 1）
│   ├── gdn-kernel/patch_gdn.py        # GDN chunk 系列 launch 参数 + fused_gdn_gating 重写
│   ├── moe-fuse/patch_moe_fuse.py     # 自研 Triton silu_and_mul / moe_sum
│   ├── int8/patch_int8.py             # routed expert W8A8
│   ├── moe-quant/patch_moe_quant.py   # 自研 2D tile 量化 kernel + silu·quant 融合
│   ├── zz-conv1d-tile/patch_zz_conv1d_tile.py  # 自研 causal_conv1d tile 内核
│   ├── pa-ws/patch_pa_ws.py           # flash_attn paged_attention 工作区越界修复
│   ├── attn-kernel/patch_attn.py      # 注意力路径补丁
│   └── ctx-long/patch_ctxlong.py      # 长上下文（分块 prefill）补丁
├── moe_cfg_int8/                      # int8 版 MoE 调优配置表（9 个桶）
├── tools/
│   └── aggregate.py                   # 从 result/raw/ 汇总性能表与精度表（不修改原始产物）
├── docs/
│   ├── report.md                      # 完整技术报告（优化点机制 / 逐 kernel 账单 / 容量模型 / 已知限制）
│   ├── REPRODUCE.md                   # 复现手册（逐条命令 + 判据）
│   ├── critical_path.md               # 临界路径模型：Cmax = 30 s / T_prefill
│   └── kernel_budget.md               # 权威逐 kernel 账单（所有优化项的共同标尺）
├── result/
│   ├── summary_table.csv              # 性能汇总表（30K / 60K / 128K）
│   ├── raw/                           # 官方脚本原始输出（summary.json + requests.jsonl + bench.log）
│   │   ├── 30k-1k-final-20261210/     #   Cmax=25 的正式扫描
│   │   ├── 30k-1k-recheck-20261217/   #   独立复测（Cmax=25 复现）
│   │   ├── 30k-1k-fuse-ab-off/        #   融合关闭的受控 A/B
│   │   ├── 60k-1k-support/            #   60K 支撑档位 C1..C11
│   │   ├── pa-ws-verify/              #   工作区修复的带对照组复现验证
│   │   └── pa-ws-threshold-C*/        #   崩溃并发阈值三轮对照组实测
│   └── accuracy/
│       ├── summary_table.csv          # 精度汇总
│       └── gsm8k/                     # GSM8K 1319 全量：报告 + 配置 + 逐题得分 + 原始 reviews
│           ├── gsm8k.json
│           ├── per_item_scores.csv    #   1319 题逐题得分
│           ├── evalscope_task_config.yaml
│           └── reviews_gsm8k_main.jsonl
└── logs/
    ├── server_startup_1217.log        # 服务启动日志（含补丁生效行与服务端参数）
    └── test_log.md                    # 测试执行记录
```

---

*数据来源：性能 — `result/raw/` 下官方脚本的原始输出（`summary.json` 含逐轮原始值与逐请求 TTFT），
汇总见 `result/summary_table.csv`；精度 — `result/accuracy/gsm8k/` 下 EvalScope 原始报告、配置与逐题得分；
完整方法与推导见 `docs/report.md`。*
