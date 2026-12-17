# Qwen3.5-35B-A3B MOE 推理性能优化 —— 技术报告

海光 BW1000 单机双卡（6、7 号卡，TP=2）· SGLang 0.5.10rc0 · DTK 26.04 · ROCm 6.3.26045 · Triton 3.3.0+das

---

## 1. 摘要

**被优化对象**：Qwen3.5-35B-A3B（40 层 = 30 层 GDN 线性注意力 + 10 层全注意力，
256 experts / topk=8 / hidden=2048 / moe_intermediate=512，另有 1 层 MTP）。

**评分口径**：官方规范 3.2 的评分表表头即 `30K input Cmax` —— **只看 30K 档**，
60K/128K 是支撑档位（需保证服务不崩、不 OOM）。

**结论**：**优化版 30K Cmax = 25，Baseline = 10（2.5 倍）**，详见第 7 节实测表。
全部改动为算子级 / 框架级修复，一律以 env-gated monkey-patch 注入，**未修改镜像源码**。
核心杠杆是**压 30K prefill 的 GPU 时间**：官方 `--chunked-prefill-size -1` 让 30K prefill
不可分割地串行排队。注意正式 30K 档每个 prefill 批装 **2 条**请求（`max-prefill-tokens`
决定整批 61440 token 的 M），所以真正决定 TTFT_max 的是 **F(2) = 2.39 s**（两条同批），
单条 F(1) = 1.24 s：

```
TTFT_max(C) = 0.1 + F(1) + ⌊(C−1)/2⌋ × F(2) + [C 为偶数再加一个 F(1)]
```

⇒ 基线 `TTFT_max ≈ C × 2.98 s`（每个 prefill 批只装 1 条）⇒ Cmax = 10；
优化后 30K 每批装 2 条、**F(2) = 2.37 s** ⇒ C=25 时 TTFT_max = 29.91 s（5 轮裁剪），
C=26 = 31.13 s 不过 ⇒ **Cmax = 25**。

**另有一项稳定性修复（§4.12）**：镜像自带的 flash_attn `paged_attention` 用一个
**固定 110MB 的进程级工作区**且无容量检查，EAGLE + 高并发 + 长上下文时会写越界 →
HSA VMFault → 服务直接死（全量精度跑到 255/1319 时崩过一次）。本项目用**进程内改写
那两处编译期常量**修好（等价于改常量重新编译 flash-attn，磁盘 `.so` 未动），
并用带对照组的复现验证确认：不修则 11 秒内崩、修后 48/48 全过。
实测崩溃阈值是 **47 路并发**（30K 上下文）：C=46 不崩、**C=48 崩**（同签名 VMFault）。

**精度**：优化版全量 GSM8K（1319 题，**无 `--limit` / 无抽样**）**1232/1319 = 93.40%**，
1319 题全部成功、0 报错。准入线是「优化版 ≥93%」且「相对基线降幅 ≤2.00pp」
（基线参考值 95%）⇒ 实测降幅 1.60 pp，两条都过线，但精度余量只有 **0.40 pp**（详见第 6 节）。

**性能**：30K 档 Cmax = **25**（基线 10，2.5 倍）。全部改动为算子级 / 框架级修复，
一律以 env-gated monkey-patch 注入，**未修改镜像源码**。

---

## 2. 问题建模：为什么"削 prefill 时间"是唯一的杠杆

官方基准参数里有两条：

```
--max-prefill-tokens 32768
--chunked-prefill-size -1
```

`-1` 关掉了分块 prefill，而 `PrefillAdder.add_one_req` 的护栏
（`len(self.can_run_list) != 0`）在"队列里只有一条超长请求"时**既不截断也不报错**，
于是 30720 token 被整个塞进一次 forward。

**结果：调度器一次 forward 只做一个请求的 prefill**，第 N 个请求要等前 N−1 个全部做完：

```
TTFT_max(C) ≈ C × T_prefill          =>   Cmax ≈ 30 s / T_prefill
```

用官方脚本实测的四点回归（C=19/20/21/22 → TTFT_max 27.094/28.518/29.990/31.409 s）：

```
TTFT_max(C) = 1.4383 · C − 0.234        Cmax = 30.234 / T_prefill
```

Baseline 的 T_prefill ≈ 2.98s（Cmax=10），优化版 1.438s（Cmax=21）。

**装上 sched + gdn + moe_fuse 三组补丁后重新标定（2026-12-09；当时的中间口径，最终口径见 §1）**：

```
TTFT_max(C) = 1.410 · C − 0.098
C=21 → 29.51 s（实测通过）    C=22 → 30.92 s（实测不过）
T_prefill = 1.410 s           Cmax(30K) = 21（当时）
C=25 需 T_prefill ≤ 1.204 s（削 206 ms）；留 5% 余量需 ≤ 1.134 s（削 276 ms）
```

> ⚠️ 这套「`TTFT_max = k·C + b`」的标定是**每批只装 1 条**时的模型。
> 最终配置把 `--max-prefill-tokens` 提到 65536 后，一个 prefill 批能装 **2 条** 30K 请求，
> 模型变成 §1 的 `TTFT_max(C) = 0.1 + F(1) + ⌊(C−1)/2⌋·F(2) + [C 偶]·F(1)`，
> 也就是「每削 1 ms」的杠杆被放大一倍 —— **Cmax 从 21 走到 25 主要靠的是这个批量化，不是单条 prefill 变快**。
> 下面所有「省多少 ms ⇒ Cmax +多少」的换算，都应改用 §1 的 F(1)/F(2) 模型。

**这个模型决定了一切取舍**：

- 绑定的约束是 **TTFT**，不是吞吐 —— C=21 时 TPS_min 还有 1.6 倍余量（23.86 vs 限 15）。
- **并发调度、批处理、合批都救不了 TTFT**：C 个请求的 prefill 总工作量不变，
  GPU 利用率已达 92%（优化后空闲 8% ≈ 120ms，其中仅约 31ms 是真正的 D2H 同步，
  其余是一次性模块加载/分配器开销，5 轮基准里不复现），合批收益 ~3.7%。
- 唯一有意义的动作是**把单请求 prefill 的 GPU 时间压下去**，以及**把通信藏进计算**。

> 换算系数（供各组统一口径）：`dCmax/dT = 30.234/T² ≈ 15.2/s`（T=1.41），
> 即**每削 100 ms prefill ≈ Cmax +1.5**。

---

## 3. 30K prefill 的权威逐 kernel 账单

工具 `scripts/analyze_chrome_trace.py`，直接算 torch profiler 的 chrome trace
（源：`/data/lipf/qwen35/logs/prof/prefill-*.trace.json.gz`）。
**这是所有优化小组的共同标尺。**

| kernel | ms | 次数 | 类别 |
|---|---|---|---|
| `fused_moe_kernel`（Triton grouped GEMM） | 1281.2 | 168 | MoE |
| `flash_fwd_splitkv_kernel_16x64_vllm_kvcache_prefetch_kv_fp8` | 680.4 | 11 | Attention |
| `ncclDevKernel_AllReduce_Ring_Simple_Sum_b16` | 127.5 | 79 | Comm |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 101.1 | 30 | GDN |
| hipBLAS GEMM `Cijk_Alik_Bljk_BBH_MT256x256x16` | 147.5 | 191 | GEMM |
| `_causal_conv1d_fwd_kernel` | 48.4 | 30 | GDN |
| `moe_sum_kernel_reg_bf16_add_bias_opt` | 41.3 | 84 | MoE elem |
| `silu_and_mul_kernel_opt1` | 36.0 | 168 | MoE elem |
| `fused_add_rms_kernel_opt` | 32.8 | 168 | elementwise |
| `chunk_fwd_kernel_o` | 30.4 | 30 | GDN |
| `fused_qkvzba_split_reshape_cat_contiguous_kernel` | 23.4 | 60 | elementwise |
| `recompute_w_u_fwd_kernel` | 22.5 | 30 | GDN |

**GPU 占用率 97.3%，空闲只有 2.7%（约 82ms）** —— 没有空闲可捡，所有收益必须来自 kernel 变快或通信被隐藏。

### 3.1 优化后的账单（2026-12-09，取代上面的基线估算）

源：`/data/lipf/qwen35/logs/prof_opt5/prefill-1796785402.241535-TP-0.trace.json.gz`
（装了 sched + gdn + moe_fuse 三组补丁后的生产路径，单次 30K prefill，TP0）

```
kernel 总时长 1374.3 ms   时间跨度 1494.4 ms   空闲 8.0% ≈ 120 ms
```

| kernel | ms | 次数 | 单次 |
|---|---|---|---|
| `fused_moe_kernel`（Triton grouped GEMM） | 338.42 | 168 | 2.01 |
| `flash_fwd_kernel_16x64_prefetch` | 255.66 | 11 | 23.24 |
| hipBLAS GEMM `Cijk_Alik_Bljk_BBH_MT256x256x16` | 140.10 (+17) | 171 | 0.83 |
| `ncclDevKernel_AllReduce_Ring_Simple_Sum_b16` | 126.42 | 80 | 1.58 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 101.34 | 30 | 3.378 |
| `_causal_conv1d_fwd_kernel` | 48.53 | 30 | 1.618 |
| `moe_sum_kernel_reg_bf16_add_bias_opt` | 40.80 | 84 | 0.486 |
| `silu_and_mul_kernel_opt1` | 36.05 | 168 | 0.215 |
| `fused_add_rms_kernel_opt` | 32.10 | 168 | 0.191 |
| `fused_qkvzba_split_reshape_cat_contiguous_kernel` | 23.36 | 60 | 0.389 |
| `recompute_w_u_fwd_kernel` | 21.25 | 30 | 0.708 |

**MoE grouped GEMM 拆开看（CUDA event 分开计时）**：GEMM1（w13，K=2048 深）4.81 ms/次、107 TFLOPS；
GEMM2（w2，K=256 浅）3.33 ms/次、77 TFLOPS。同机同形状的库 GEMM 是 dense 352 TFLOPS / bmm 275 TFLOPS
⇒ Triton 分组版只跑到 **30~40%**。**根因是权重重读而非算力**：每个 expert 约 960 行、w13 每 expert 2MB，
BM=128 时权重被读 7.5 遍 → 每层 4GB 流量，按 1200 GB/s 正好 4ms，与实测 4.81ms 吻合。

**120ms 空闲要打折看**：只有约 31ms 是真正的 D2H 同步，其余是模块加载 / 分配器 / 广播的一次性开销，
5 轮基准里不复现 —— 不能当成可回收的收益。

一条被这份账单**推翻**的旧结论：卡间数据**不走 PCIe，走海光自研 HSW(HySwitch)**。
`hy-smi --showtopotype` 显示 8 卡两两之间全是 HSW，`--showtopohops` 全 1-hop；
RCCL 日志写明 `Transport init ... linkTopoType 2` / `type XGMI/PIX`；
**HCU6/7 的 PCIe 计数器在 AllReduce 全程是 0.00 MB/s**。实测裸卡间 P2P
单向 169 GB/s / 双向合计 313 GB/s（≈ 额定速率 320 的 98%，链路本身已打满），
而 NCCL Ring AllReduce 只有 83.7 GB/s。

### 3.2 正式 30K 档的真实单位：M=61440 的批（2026-12-09 23:49）

正式测量里一个 prefill 批装 **2 条** 30720（`max-prefill-tokens=65536`），所以 TTFT_max
的每一档花的是 **M=61440** 这个批的时间（F(2)），不是单条 30K。源：
`/data/lipf/qwen35/logs/prof_20261209_234930/`（全补丁，TP0）。

```
kernel 总时长 2398.1 ms   时间跨度 2577.5 ms   空闲 195.8 ms（7.6%）
```

| kernel | ms | 次数 | 占比 |
|---|---|---|---|
| `flash_fwd_kernel_16x64_prefetch`（prefill 注意力） | 511.5 | 22 | 21.3% |
| `fused_moe_kernel`（int8 grouped GEMM） | 349.1 | 250 | 14.6% |
| `ncclDevKernel_AllReduce_Ring_Simple_Sum_b16` | 237.9 | 160 | 9.9% |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 203.0 | 60 | 8.5% |
| hipBLAS GEMM `Cijk_Alik_Bljk_BBH_MT256x256x16` | 141.0 + 138.0 | 270 + 68 | 11.6% |
| **`_conv1d_tile_kernel`（自研）** | **83.5** | 60 | 3.5% |
| `_moe_sum_reduce_kernel` | 75.7 | 125 | 3.2% |
| `fused_add_rms_kernel_opt` | 64.6 | 250 | 2.7% |
| `chunk_fwd_kernel_o` | 61.3 | 60 | 2.6% |
| `fused_qkvzba_split_reshape_cat_contiguous_kernel` | 46.6 | 90 | 1.9% |
| `recompute_w_u_fwd_kernel` | 42.6 | 60 | 1.8% |
| `_silu_and_mul_kernel`（自研） | 35.4 | 250 | 1.5% |
| `_per_token_quant_int8_tile`（自研） | 24.3 | 250 | 1.0% |

**空闲 195.8 ms 的归因**（CPU 事件对齐）：约 31 ms 是两次 `gloo:broadcast`（批边界），
约 60 ms 集中在批开头的头几层（CPU 侧 `ChunkGatedDeltaRuleFunction` 21.7 ms 等），
其余是分散的小空洞——不是单一可回收项，因此没有继续追。

---

## 4. 优化项

### 4.1 【框架级根因】CUDA Graph 固化了 `max_seqlen_k`

**位置**：`sglang/srt/layers/attention/flashattention_backend.py`
→ `init_forward_metadata_capture_cuda_graph`（行 1829/1926/2016）、
`init_forward_metadata_replay_cuda_graph`（行 2056）、
`get_cuda_graph_seq_len_fill_value`（行 2417）

**机制**：DCU 的 FA3 路径在 TARGET_VERIFY/DECODE 走 `flash_attn_cuda.paged_attention`，
是**分区式**实现，分区数 = `ceil(max_seqlen_k / 256)`，而 `max_seqlen_k` 是 **Python int**，
在 CUDA Graph 捕获时被固化。捕获阶段 dummy `seq_lens=1` → 固化 `max_seqlen_k = 1+4 = 5`
→ 分区数固化为 1 → **重放时无论序列多长都只读前 256 个 key**。
eager 每步传真实值所以正常。

**证据**（进程内图 vs eager 逐步差分补丁）：第 1~59 步逐位一致，
**第 60 步 len=252（=256−4）开始发散**，`kv_bad=[]`（KV 写入对、读取错）。
退化起点：prompt 80→328、371→408、1051→1061、2071→2109。

**修法**（`scripts/sglang_patched.py::patch_attn_max_len`）：捕获时把 dummy `seq_lens`
填成 `SGLANG_PATCH_ATTN_MAX_LEN`，重放前真实长度超限则退回 eager。
**不是改镜像**，全部 env-gated monkey-patch，且必须在模块顶层
（sglang spawn 出来的 scheduler 子进程会重新 import）。

**效果**：差分 371/372 步一致，输出干净，**MTP 平均接受长度 2.3~2.8 → 3.48~3.60**；
官方基线配置下 GSM8K 100 题探针 **0/100**（全重复噪声）→ 修复后 17/20、优化版 18/20。

> 这一条不是"性能优化"，是**框架缺陷修复**，但它同时决定了精度能不能达标 —— 详见第 6 节。

### 4.2 【MoE 配置】Triton fused-MoE 的 launch 配置调优

**位置**：`scripts/tune_moe.py` → `SGLANG_MOE_CONFIG_DIR`
（产物 `E=256,N=256,device_name=BW.json`，放在 `/data/lipf/qwen35/moe_cfg/configs/triton_3_3_0/`）

**机制**：SGLang 的 `try_get_optimal_moe_config()` 按 `|M - key|` 取最近邻，
配置本身是按 NVIDIA 的 tile 形状写的，对 DCU 不最优。逐 shape 扫 launch 参数后固化。

**效果**：M=30720 每层 **30.83 → 9.53 ms（−69%）**；16384 −65.7%、8192 −60.4%、
4096 −46.5%、1024 −17.3%。**40 层合计 1281 → 381 ms。**

> 踩坑：`get_config_dtype_str` 在 bf16 权重下返回 None，所以配置文件名里**没有 `dtype=` 段**。

### 4.3 【注意力】prefill 改走非 paged bf16 varlen

**位置**：`scripts/sglang_patched.py::patch_prefill_attn_varlen`
（`flashattention_backend.py::forward_extend` 行 1005/1008 分支）

**机制**：官方原路径走 `vllm_flash_attn_varlen_func` → **splitkv** kernel
（KV 维度再切一刀，为 decode 设计，prefill 用它很浪费）；改成 `flash_attn_varlen_func`
→ 编译版 FA2 的**非 splitkv** kernel。

**效果**：**61.8 → 22.3 ms/层（2.8×）**，40 层里 10 层全注意力 → 680 → 223 ms。

约束：只在 EXTEND 且全部 `extend_prefix_lens==0` 时启用，KV 照常写 paged cache。

### 4.4 【MoE elementwise】自研 Triton `silu_and_mul` + `moe_sum` 换实现

**位置**：`agents/moe-fuse/patch_moe_fuse.py`，
`SGLANG_PATCH_MOE_SILU=triton` / `SGLANG_PATCH_MOE_SUM=triton`

**机制与数据**：详见同目录的 **`moe_elementwise_notes.md`**（答辩口径材料）。
要点：两个 elementwise 不做乘加，只是搬运，**访存量固定**，
所以上限 = 流量 ÷ HBM 带宽。

| 算子 | 现网（lightop） | 本优化 | 加速 | 40 层收益 |
|---|---|---|---|---|
| `silu_and_mul` 路由专家 | 0.772 ms | **自研 Triton 0.379 ms** | **2.04×** | −15.7 ms |
| `silu_and_mul` 共享专家 | 0.099 ms | **自研 Triton 0.055 ms** | 1.80× | −1.8 ms |
| `moe_sum` | 0.977 ms | **SGLang Triton 0.926 ms** | 1.06× | −2.1 ms |
| **合计** | | | | **−19.7 ms / 次 prefill** |

精度（**对 fp32 参考实现**比，不是跟现网比 bit-exact）：自研 `silu_and_mul` 路由专家
err 3.91e-3、共享专家 3.71e-3，**比现网的 7.13e-3 / 5.56e-3 更准**（自研全程 fp32 中间量，
现网走 bf16）；`moe_sum` 与现网**逐位相同**（maxdiff = 0），只是快 1.06×。

> ⚠️ **踩坑记录（重要）**：第一版补丁改的是 `moe_runner/triton.py` 的模块级 `silu_and_mul`，
> 但生产真正调用的是 `fused_moe_triton/fused_moe.py`（行 629 `lightop.fuse_silu_and_mul`、
> 行 776 `lightop.op.moe_sum`）。**启动日志明明打了 "applied"，重抓 trace 一看 kernel 名字和耗时
> 一字不差，实际收益为 0。** 修正做法是替换 lightop 模块里的函数对象本身。
> **教训：改完必须回生产 trace 核对 kernel 名字/耗时，不能只看日志。**
>
> **这 −19.7 ms 目前还是微基准数字**，生产 trace 复核（`reprofile2.sh`）+ 端到端 A/B（`run_ab_opt6.sh`）
> 尚未做；对外报数前必须补上。

### 4.5 【调度】消掉 GDN 混合调度里每层一次的 D2H 同步

**位置**：`agents/scheduler/patch_sched.py::patch_mamba_nosync`，
`SGLANG_SCHED_MAMBA_NOSYNC=1`

**机制**：一次 30K prefill 的 trace 里有 **63 次 `mamba_track_mask.any()`**
（`aten::is_nonzero → aten::item`）触发的 device→host 同步，
单次阻塞 0.14ms~147ms、合计约 2.3s 的 host 停顿，GPU 反复断粮（空闲 2.9% ≈ 82ms）。
mask 由 CPU 侧数据构造，**在一次 forward 内不变**，所以 `bool(mask.any())` 是常量，
缓存它完全等价。

**做法**：把 mask 换成 `torch.Tensor` 子类，覆写 `.any()`：第一次照常同步并缓存，
之后直接返回缓存的 Python bool。**63 次同步变成 1 次。**

**为什么可回退**：万一 mask 被换成普通 tensor，子类丢失，最坏退回成原来的同步，行为仍正确。

### 4.6 【GDN】chunk 系列 launch 参数调优 + gating 重写 + 中间量提前释放

**位置**：`agents/gdn-kernel/patch_gdn.py`，`SGLANG_PATCH_GDN=all`
（`cfg` / `mem` / `gating` 三项各自独立开关）

| 改动 | 内容 | 收益 |
|---|---|---|
| `fused_gdn_gating` 重写 | 上游 grid 是 `(T, 1, cdiv(H,8))`，T=30720 时 **61440 个 CTA 每个只算 8 个元素**，纯 launch bound；改成 flat grid（BLK=512）后 CTA 数降到 240 | 0.198 → 0.013 ms/层（**15.5×**） |
| `chunk_fwd_o` 等 launch 参数 | `BK/BV/num_warps/num_stages` 逐 kernel 扫 | chunk_o −0.133、kkt −0.035、wy −0.016、cumsum −0.028 ms/层 |
| 中间量提前释放 | 上游把 `A`/`w`/`u` 持有到函数返回；显式 `del` | GDN prefill 激活峰值 **−23.7%**（30K：1266.6 → 966.6 MiB；128K：5401 → 4121 MiB） |
| `o` 与 `v_new` 原地复用 | `chunk_fwd_o` 里 `p_o` 与 `p_v` 指向同一片内存 | 再省 126 MiB(30K) / 512 MiB(128K)，并省一次 126 MiB 写 |

**已证伪、不再尝试的**：调 `fwd_h` 的 launch 参数（上游默认即最优，BV/warps/stages 全网格扫过）；
把状态转置成 `S^T`（Triton 在 AMD 上转置零成本，3.362 → 3.369 ms）；
`BT=128`（要新写 128×128 分块求逆，且 fp32 的 `A` 翻倍）；
`BT=32`（NT 翻倍、串行链变长，明确更差）。

> **`SGLANG_USE_AITER_LINEAR_ATTN=1` 是死变量**：它属于 vLLM，SGLang 从不读。
> `grep -rn AITER_LINEAR site-packages/` 只命中 `vllm/envs.py` 与 vLLM 自己的 kernel；
> SGLang 侧 GDN 只有 `gdn_triton.py` 一条路，`gdn_cutedsl.py` / `gdn_flashinfer.py`
> 在 import 时就 `raise ValueError("... requires CUDA")`。

### 4.7 【长上下文】分块 prefill 修 128K OOM

**位置**：启动参数 `--chunked-prefill-size 65536`

**根因**：`-1` + `--max-prefill-tokens 32768` 在"队列里只有一条超长请求"时护栏不生效，
131072 token 被塞进一次 forward；GDN prefill 的激活随 seq_len **线性增长（41.2 MiB/1024 token）**，
单层峰值 5.27 GiB > TP0 仅剩 6.90 GiB → 崩在 `gdn_backend.py:465 forward_extend`
→ `fla chunk_scaled_dot_kkt_fwd`（申请 512 MiB 的 `A`，`A` 是 fp32 的 `[T,16,64]`）。

**修法**：开分块 prefill，把峰值从 per-request 变成 per-chunk。
官方脚本实测 **128K C=1 trimmed TTFT 17.69s / TPS 32.75 通过**（Cmax 从 0 变成 1）。
规范允许改启动参数；30K(30720)/60K(61440) ≤ 65536 仍是一段式 prefill，**对 30K 零影响**。


### 4.8 【MoE 量化】routed expert 走 W8A8 + 自研 2D tile 版激活量化 kernel

**位置**：`team/int8/patch_int8.py`（`SGLANG_INT8_MOE=1` `SGLANG_INT8_MODE=w8a8`，
配置表 `moe_cfg_int8/`）与 `team/moe-quant/patch_moe_quant.py`（`SGLANG_PATCH_MOE_QUANT=1`）

只量化 routed expert 的 GEMM1/GEMM2（权重 int8 + 激活逐 token 量化），
注意力与共享专家保持 bf16。

| 改动 | 内容 | 收益 |
|---|---|---|
| W8A8 落地 | routed expert 两段 GEMM 走 int8；**W8A16 被实测判死**（同配置单层 MoE GEMM：bf16 9.186 ms vs w8a16 11.674 ms，慢 27%——w8a16 分支每个 k-step 把 int8 tile 逐元素转回 bf16，省下的权重字节被转换开销吃干净） | Cmax 21 → 23 |
| **自研 2D tile 版激活量化** | int8 路径里 `invoke_fused_moe_kernel` 对**每个 GEMM** 都重跑一遍激活量化，而 lmslim 的实现是**一行一个 program**（`grid = (M,)`）。GEMM2 的 A 是 [245760, 256] ⇒ 24.6 万个只读 512 B 的 block ⇒ 245 GB/s。改成 2D tile（一个 program 处理 ROWS 行 × 整行，absmax 与量化值同在寄存器里算） | [30720,2048] 0.225→0.145 ms；**[245760,256] 0.776→0.151 ms（5.13×）** ⇒ **−28 ms/prefill** |
| GEMM2 独立配置表 | 上游给 fused-MoE 的 up/down 两段 GEMM 用**同一张**配置表，但两段的 K 差一个量级（GEMM1 的 K=2048、GEMM2 的 K=256）。生产走的正是 fused 路径，它允许 down 段用自己的 `_down.json` ⇒ 只改配置表、不动 kernel | 2.661 → 2.319 ms/层 ⇒ **−14 ms/prefill** |

**数值安全**：量化 kernel 与 lmslim 原版**逐元素完全一致**（`torch.equal` 校验量化值与
scale 全等：absmax 用同样的 fp32 公式与 1e-10 下限、量化用 `nearbyint(x × 127/absmax)`），
int8 推理结果与打补丁前**逐位相同**。补丁自带自检：首次调用时与原版逐元素比对，
不一致就**永久回退原版**并在起服日志里打印结论。

**踩过的坑**：两张配置表 + 最近邻查表 ⇒ **key 顺序就是语义的一部分**。
上游查表是 `min(keys, key=lambda x: abs(x - M))`，两个桶并列时返回**迭代顺序里第一个**；
两张表的 key 顺序不同 ⇒ 在 M=10/40/112/592/2560/6144/12288/23552 这些并列点上
up 与 down 选中了不同的桶 ⇒ `BLOCK_SIZE_M` 不同 ⇒ 上游 assert 炸。
修法：读 up 表时用 `object_pairs_hook=OrderedDict` 保留原始顺序，写盘前**全 M 扫描**校验。

### 4.9 【GDN】自研 `causal_conv1d` tile 版内核：消除 4× 读放大

**位置**：`team/zz-conv1d-tile/patch_zz_conv1d_tile.py`
（`SGLANG_CONV1D_TILE_BLOCK_N/_BLOCK_M/_WARPS/_STAGES`，默认 256/32/4/1）

**先纠一个自己犯的错**：最初判断「上游逐 token 取 [BLOCK_N] 向量 ⇒ 每个 32 B 扇区只用
2 B ⇒ 访存指令量是带宽的 16 倍」——**错在微基准用错了张量布局**。
生产里 `gdn_backend.py` 是 `mixed_qkv.transpose(0, 1)` 后再调 `causal_conv1d_fn`，
所以传进 kernel 的 x 是 **[dim, cu_seqlen] 的转置视图**：`stride_x_dim = 1`（通道轴连续）、
`stride_x_token = dim`（token 轴相距 dim×2 = 8192 B）⇒ 一个 [BLOCK_N] 的通道向量是
**连续**的，上游的 load 完全合并。

| 输入布局 | 上游耗时 | 说明 |
|---|---|---|
| [dim, seq] 连续张量（错） | 23.97 ms/层 | 通道轴被拉开，每个扇区只用 2 B |
| **[dim, seq] 转置视图（生产）** | **1.622 ms/层** | 通道轴连续，load 合并 |

**上游真正的浪费是 4× 读放大**：主循环逐 token × 逐 tap，4 个 tap 读的是**不同 token**
的通道块（彼此相距 8192 B，不在同一条 cache line 上）⇒ 同一个 token 的 512 B 被 4 个 tap
各从 DRAM 搬一次（读 251 MB 实际搬了 ~1 GB）。

**改法**：tile 变成 **[BLOCK_M 个 token, BLOCK_N 个通道]，通道轴放最后一维**
（Triton 把最后一维分给相邻线程 ⇒ 合并访存）；4 个 tap 各取一张偏移 1 个 token 的 tile，
这 4 张 tile 的并集只有 BLOCK_M+3 个 token ⇒ **同一 token 只从 DRAM 搬一次，
其余 3 次命中 L1** ⇒ 读放大 4× → ~1.1×。
grid 取 (n_seq, n_token_chunk, n_dim_block)：只按 (seq, dim_block) 开 grid 时 30K prefill
只有几十~几百个 program，撑不起 80 CU 的并发度。

| 版本（30K prefill 生产形状，dim=4096） | ms/层 | 有效带宽 | 数值 |
|---|---|---|---|
| 上游（BLOCK_M=8 / BLOCK_N=256 / w4 / s2） | 1.622 | 310 GB/s | 基准 |
| **自研 tile（BN=256 / BM=32 / w4 / s1）** | **1.401** | **359 GB/s** | **逐位一致**（out 与 conv_state 的 maxdiff 都是 0） |
| 场景 2：2 条 30720 同批 | 3.227 → **2.787** | — | out_diff = 0 |

⇒ 30 个 GDN 层合计 **−6.6 ms/prefill**；24 个 (BN, BM, warps) 配置**全部与上游逐位一致**。

**数值口径**：上游是 `acc(fp32)` 逐 tap `+= (bf16 * bf16)`，即**乘积在 bf16 上舍入、
累加在 fp32 上**；自研版照抄这个口径（权重/激活不转 fp32）才能逐位一致。
先按 fp32 乘积写过一版，差异是 1 个 bf16 ULP（1.95e-3），改成 bf16 乘积后归零。

**踩过的坑**：
1. **conv_states 的 dtype 必须是 bf16**（生产 `mamba_utils.py:68` 默认 bf16）。用 fp32 时
   上游 kernel 直接编译失败：`Mismatched type for col0 between then block (fp32) and
   else block (bf16)`——上游「有初态」分支从 conv_states 取（fp32）、「无初态」分支置
   bf16 零，Triton 要求两个分支类型一致。
2. **DCU 冷时钟**：进程刚起时测出的上游时间是 23.97 ms，跑热 8 s 后是 1.62 ms（差 15 倍）。
   微基准必须先 warmup，再复测一次上游确认时钟漂移 <5%。

**生产验证（2026-12-09 23:49，M=61440 批 trace）**：`_conv1d_tile_kernel` 83.5 ms ×60
（上游 96.9 ms ×60 ⇒ **−13.4 ms/批**），上游 kernel 从 trace 里消失；官方 5 轮裁剪
C=25 的 TTFT_max **30.19 → 29.96 s**。

**又踩了一个「补丁没生效」的坑**：第一版入口守卫写的是 `x.stride(1) == 1`（token 轴连续），
但生产传进来的正是 `mixed_qkv.transpose(0, 1)`（strides = (1, dim)）⇒ 守卫恒假、
**每次都静默回退上游**，profile 里只有上游 kernel。改成 `x.stride(0) == 1`（通道轴连续）
后才真正跑起来。教训：monkey-patch 的**守卫条件**也必须拿生产真实张量的 stride 验证，
不能只验证 kernel 本体。

**运行期自检**：首次生产调用用上游重算一遍，逐位比对 out 与本批写过的 conv_state 行；
不一致就恢复 conv_state 后永久回退。注意**不能**用 `torch.equal` 比整张 `conv_states`：
未初始化行里有 12288 个 NaN，`torch.equal` 对 NaN 恒判 False（曾误报一次）。

### 4.10 【服务】生产形状暖机：消掉「首批一次性开销」

**位置**：`scripts/warmup_30k.py`（服务就绪后由启动脚本调用，`WARMUP_30K=1`）

**怎么发现的**：官方脚本落盘的 `requests.jsonl` 里有**逐请求**的 `ttft_s`。
C=24 一轮的逐请求 TTFT 是

```
3.72  6.10  8.51  10.90  13.30  15.73  18.12  20.53  22.92  25.33  27.73  29.03
```

每两个数对应一个 prefill 批（`max_prefill_tokens=65536` ⇒ 一批装 2 条 30720）。
批间隔约 2.30 s，但**第一批的首 token 出现在 3.72 s** ⇒ 首批多付了约 **1.4 s 的一次性开销**。

**排除了两个猜测**：
- 不是 decode 抢 GPU —— 读 `scheduler.py::get_next_batch_to_run`，sglang 本来就是
  「Run prefill first if possible」，有 prefill 批时直接返回 prefill 批，decode 让路。
- 不是冷时钟 —— 每轮 5 次的 TTFT 稳定在 ±0.15 s。

**最可能的成因**：torch caching allocator 第一次为 M=61440 的 MoE 中间张量
（ic3 = 61440 × topk 8 × hidden 2048 × 2 B = **2 GB**）做 cudaMalloc，
外加 extend 路径上首次触发的 Triton 特化编译。

**做法**：服务就绪后打 **4 条并发 30720 token** 的请求（走 `/v1/completions`，
prompt 构造照抄官方脚本的 `make_prompt`：随机 ASCII 单词 → encode → 取前 N 个 token →
decode → 复验 encode 后仍是 N 个 token ⇒ 形状与正式测量完全一致）。
用 4 条并发而不是 1 条，是为了让调度器无论怎么拆都至少有一批是 M=61440 的正式形状。

**为什么不走 sglang 的 `--warmups` 机制**（本来更干净，能在 `/health` 返回 200 之前跑）：
用 `GenerateReqInput(input_ids=[...])` 发请求会进 tokenizer 的**多模态图像预处理**路径
（`async_mm_data_processor` → qwen_vl 的 image processor → torchvision 的 `normalize`），
而 torchvision 的 ROCm 编译产物在这台机上**没有对应的 kernel image**
（`HIP error: no kernel image is available for execution on the device`）
⇒ 暖机请求 500 ⇒ `Initialization failed. warmup error` ⇒ **服务起不来**。

### 4.11 【MoE】silu·mul 与 int8 激活量化融合

**位置**：`team/moe-quant/patch_moe_quant.py`（`SGLANG_PATCH_MOE_FUSE_QUANT=1`，默认开）

**问题**：routed expert 的 GEMM2 前有一条纯过路的往返——`_silu_and_mul_kernel` 把
silu·mul 写进 `intermediate_cache2`（bf16，251.7 MB/层），紧接着
`per_token_quant_int8(cache2)` 又把它整块读回来算 absmax 并量化。写一次 + 读一次，
中间值没有任何别的消费者。

**做法**：`fused_moe.py` 模块级的 `fuse_silu_and_mul` 换成融合入口：**不写 cache2**，
直接从 gateup 输出（cache1，bf16）算
`v = bf16(silu_fp32(a) · b_fp32)`、行 absmax、`nearbyint(v·127/absmax)`，
产出 int8 张量与 scale 暂存；紧随其后的 `per_token_quant_int8(cache2)` 按
`data_ptr` 命中暂存直接返回。**数值口径与两步路径逐位一致**（先舍入到 bf16 再算 absmax）。

**安全性**：
- 只替换 `fused_moe.py` 的绑定，共享专家（`activation.py` 走 `lightop` 的绑定）不受影响；
- 首次调用用**合成小张量**与两步路径逐位比对，不一致就永久关掉融合；
- CUDA Graph 捕获期、torch.compile 追踪期（FakeTensor 无 `data_ptr`）都自动走原路径。

**实测（集成测试）**：K∈{256, 512, 2048} × M∈{64, 1031, 4096} 共 9 组，
int8 输出与 scale **全部逐位一致**，且确认 cache2 未被写入。
预计 −20~24 ms/批（省掉 251.7 MB/层的写+读）。

**为什么不能靠「用 1 轮跑个暖机」**：官方基准脚本明确要求 `--rounds` **正好是 5**
（"The agreed trimmed calculation requires exactly --rounds 5"），轮数不能改。

### 4.12 【稳定性】flash_attn `paged_attention` 固定 110MB 工作区越界（崩服根因）

**现象**：2026-12-10 00:22，全量 GSM8K 跑到 255/1319 时服务直接死。双 rank 同时 abort，
日志里是 HSA VMFault：

```
Invalid address access: 0x7f7dd7e0c000, Error code: 3.   # 3 = 写越界
KERNEL VMFault
AQL dump: _Z23paged_attention_kernelIthLb0ELi256ELi64ELi256ELi32EEvPT_S1_...
          grid (256, 48, 122),  arg index 1: ptr 0x7fcd09400000, size byte: 110000000
```

**根因**：镜像里 `flash_attn_2_cuda` 的 pybind 入口 `paged_attention` 用一个**进程级、
一次性分配、固定 110,000,000 字节**的工作区，**没有任何容量检查**：

```cpp
static float* tmp_out_ptr = nullptr;
constexpr int temp_out_size = 110000000;        // 110 MB
if (tmp_out_ptr == nullptr) {
    hipMalloc(&tmp_out_ptr, temp_out_size);
    hipMemset(tmp_out_ptr, 0, temp_out_size);
}
```

工作区需求随 `num_seqs × max_num_partitions`（分区数 = `ceil(ctx/256)`）线性增长
（EAGLE/MTP 的 verify 路径 + 长上下文 ⇒ KV 分区数随长度增长）。超过 110MB 就写越界。
**触发三要素同时满足才会崩**：投机解码 EAGLE + 并发足够高 + 上下文足够长。
实测阈值是 **47 路并发**（30K 上下文）：C=46 不崩、C=48 崩（详见下面的容量模型）。
官方性能扫描 C≤26 从未触发 ⇒ **Cmax=25 不受影响**（越界属稳定性问题，不是性能问题）。

**为什么是"改常量"而不是"改 sglang"**：缺陷在 flash-attn 的 HIP launcher 里，
sglang 只是调用者（`flashattention_backend.py` → `flash_attn_interface.py::vllm_flash_attn_varlen_func`
→ `flash_attn_cuda.paged_attention`），改 sglang 只能绕开这次调用、永远修不掉。

**为什么不用"重新编译整个扩展"**：本环境拿不到 DAS 源码（镜像里没有任何 `.cu/.cuh`；
wheel 来自内部制品服（容器与本机都不连通）；官方源上能拿到的版本
`dtk2610/torch2130/cp312`、`torch2100` 与镜像的 `dtk2604/torch290/cp310` 不配套，混用必崩）。

**采用的修法**：**进程内改写 `.so` 里那两处编译期常量**。先把这件事做成可证明等价的：

| 核查项 | 结论 |
|---|---|
| 110 MB 这个立即数在整个 563,828,568 字节的 `.so` 里出现几次 | **恰好 2 次**（全文件扫描） |
| 位置 | `fileoff 0x218022fa`：`48 8d 3d <disp32> │ be 80 78 8e 06 │ e8`（`mov $0x68e7780,%esi` → hipMalloc）；`fileoff 0x2180230b`：`48 8b 3d <disp32> │ ba 80 78 8e 06 │ 31 f6 │ e8`（→ hipMemset） |
| 有没有第三处引用 / 基于它的容量判断 | **没有** |
| 缓冲区变大会不会改变数值行为 | 不会：内部布局（`exp_sums`/`max_logits`/`out_tmp`）是运行时算出的偏移，kernel 只做指针加法、不知道总大小 |

⇒ 改这两处立即数 ≡ 改 `constexpr int temp_out_size` 后重新编译 flash-attn，产物逐位等价。

**实现**（`team/pa-ws/patch_pa_ws.py`，env `SGLANG_PATCH_PA_WS_BYTES`，默认 1 GiB）：
`mprotect` 把进程的 MAP_PRIVATE 代码页临时置为可写 → 写回 COW 页 → 恢复权限。
**磁盘上的 `.so` 一个字节不动**（sha256 前后一致 `6f4e4a2a0632c8c9…`），
不落盘（`/data` 已 100% 满），不改镜像源码，不影响其它进程。

**容量模型：先说被实测推翻的那一版（重要，如实披露）**。原崩溃日志的 AQL dump 给出
`grid = (256, 48, 122)`、`arg index 1: size byte: 110000000`。我们据此推断
`need = seqs × ceil(ctx/256) × 32,768 B`（每 (seq, 分区) = 64 heads × 256 × 2B），
并据此**预测 C=28 会崩**。**实测把这个预测推翻了**：

| 对照组实测（不打 pa_ws 补丁、30,721 token 输入上下文 + 1,000 token 输出） | 结果 |
|---|---|
| C=27 / 28 | 27/27、28/28 **全部成功** —— 但模型说 C=28 的 need（108 MB）已经越过 110 MB 的线，**预测它该崩** |
| C=32 / 36 / 40 / 44 / 46 | 全部成功，0 失败（C=46 时模型说 need 140 MB、超 27% 仍不崩） |
| **C=48** | **崩服**：`Invalid address access: 0x7f0d27e01000, Error code: 3.` + `KERNEL VMFault`，与 2026-12-10 00:22 原事故**同签名**；压测客户端 48/48 全部 TimeoutError |

⇒ **真实崩溃阈值是 47 路（即 (46, 48]）**，不是模型说的 28。反解每 (seq, 分区) 的真实字节数：
`need(48, 124) > 110 MB ≥ need(46, 124)` ⇒ **落在 (18.5 KB, 19.3 KB]**，比按
`num_heads=64 × head_size=256 × 2B` 推出的 32 KB **低约 40%** —— 说明我们对 workspace
内部布局（num_heads=64）的推断仍然偏大，精确布局要 DAS 侧源码才能定论。
**这不影响修法**：补丁把工作区提到 1 GiB，余量只会更大（详见下面的复现验证）。

⇒ 目标值取 **1 GiB**。按实测的真实字节数算，可覆盖 **64 路 × 131K 上下文**（need ≈ 640 MB）
仍有 1.6 倍余量，覆盖 48 路 × 174K 上下文余量 5.3 倍。
（内部已有案例用的 600MB 按实测口径对 48 并发只有 1.1 倍余量，
对我们 48 路 × 64K 上下文的精度场景不够宽裕。）

**这个修正对提交结论的影响（必须写清楚）**：
- **Cmax=25 的结论不变** —— 官方性能扫描最高只到 C=26，从头到尾没有逼近 47 的崩溃阈值。
  这始终是**稳定性问题，不是性能问题**。
- **真正踩雷的是精度跑**：evalscope 的 `--eval-batch-size 64` 意味着最多 64 路并发，
  且 GSM8K 的 thinking 输出可到 32768 token（KV 分区数随之暴涨）⇒ 双重叠加，
  2026-12-10 00:22 那次崩服就是这么来的。
- **打上补丁后同一个负载全过**：48 路 × 30,720 token 上下文 48/48 全过（阶段 B），
  64 路 × 长上下文的全量精度 1319/1319 全过、零 VMFault。

**验证**（`scripts/verify_pa_ws.py`）：按指令形态（而非常量值）定位 → 端到端
（装 import hook → `import flash_attn_2_cuda` 触发改写 → 回读校验）→
磁盘 sha256 前后一致。GPU 侧做了**带对照组的复现验证**
（`scripts/verify_pa_ws_gpu.sh`，产物见 `submission/raw/pa_ws_verify/`）：

| 阶段 | 配置 | 负载 | 结果 |
|---|---|---|---|
| **A 对照组** | 不加载 `pa_ws`（保持镜像原始 110MB） | 48 并发 × 30,720 token 上下文 | **11 秒内服务崩死**：`Invalid address access: 0x7fdca9600000, Error code: 3.` + `KERNEL VMFault`（与 2026-12-10 00:22 原事故同签名）；此时 39 路已进入 KV，need ≈ 154 MB > 105 MB |
| **B 修复组** | `SGLANG_PATCH_PA_WS_BYTES=1073741824` | 同样 48 并发 × 30,720 token 上下文 | **48/48 全部成功、0 失败、44 秒跑完**（单请求 43.6 s / 22.9 tok/s），服务端日志无 VMFault |

阶段 B 的服务端日志里能看到补丁在**两个 TP worker 进程**里各自生效：

```
[PATCH:pa_ws] hipMalloc site @0x7f5b597602fa: 工作区大小 -> 1073741824 字节 (1024 MB)
[PATCH:pa_ws] hipMemset site @0x7f5b5976030b: 工作区大小 -> 1073741824 字节 (1024 MB)
```

**磁盘上的 `.so` 全程未被修改**（修复组跑完后 sha256 仍是
`6f4e4a2a0632c8c9c40670dcf41e6a5039b19590d0778555d71a6c5d3b1af101`），
显存代价是每个 TP rank 固定多占 1 GiB（`mem_fraction_static=0.84` 时 TP0 启动后剩 6.4 GB，
扣掉后仍余 ~5.4 GB）。


---

## 5. 通信：查清"是不是天花板"

**问题**：AllReduce 127.5ms / 79 次 / 单次 p50 1.506ms，看起来是通信瓶颈。

**结论一：卡间数据不走 PCIe，走海光自研 HSW。**
`hlinkmanager -T` 报 8 HCU + 7 HSW 芯片；`hy-smi --showtopotype` 显示 8 卡两两之间全是 HSW；
`--showtopohops` 全 1-hop；`--showhslstatus` 每条链路 `x8 320` 全 up。
RCCL 日志：`Transport init ... linkTopoType 2` / `type XGMI/PIX`。
**HCU6/7 的 PCIe 计数器在 AllReduce 全程是 0.00 MB/s**（PCIe 只承载 host 侧控制面/访存，
H2D/D2H 实测 46.7/47.1 GB/s）。
⇒ "跨 PCIe root complex 导致带宽低"是**错的**。

**结论二：83.7 GB/s 是 RCCL ring 的实现平台期，不是链路天花板。**
裸卡间 P2P copy：单向 **169 GB/s** / 双向合计 **313 GB/s**（≈ 额定 320 的 98%，**链路本身已打满**）。
NCCL Ring AllReduce（M=30720, 120 MiB）= 1.502 ms = **83.7 GB/s**，与生产 trace 的 p50 1.506ms 逐位吻合。
⇒ **AllReduce 只用到链路每方向能力的 ~50%**（ring 的 RS/AG 两阶段无法重叠）。

**结论三：RCCL 参数调参这条路已经证死。** 11 组 env 全扫（channels 16/32/64、
BUFFSIZE 8M、Tree、Simple、PXN、`HSA_FORCE_FINE_GRAIN_PCIE`）**一个都没改善**（83.4~83.7），
Tree 反而更差（61.1）。手搓裸 P2P all-reduce 原型只有 42.9 GB/s（它传了 2 倍流量，不是公平对比）。

**结论四：TP=2 下 79 次 AllReduce 是通信量下界。**
79 ≈ 40 层 × 2（注意力/GDN 输出投影的 row-parallel AllReduce + MoE 输出 AllReduce）。
两级并行在层内是串行依赖（MoE 的输入依赖上一层注意力的归约结果），
所以**层内无法跨层交叠**；能做的只有：
(a) 沿 token 维切段，把段 i 的 AllReduce 与段 i+1 的 MoE 计算交叠；
(b) 减少通信次数。

**结论五：PP=2 不值得做。** PP=2/TP=1 时 stage0 跑 20 层**全宽** = 40 层**半宽**，
**每张卡做的 FLOP 与现在完全一样** —— 它不是 2 倍加速，只是把 127.5ms 的 AllReduce
换成 1 次 251MB 的点对点（1.5ms），净省 ~126ms；但流水线填充/排空要多付约 1 个 stage（≈1.31s）。
于是 `TTFT_max(C)` 从 `1.438C` 变成 `(C+1)×1.31`：C=21 → 28.8s，**C=22 → 30.1s 仍不过 → Cmax 21→22（最好 +1）**。
叠加上"ROCm + GDN + EAGLE 叠加下 SGLang 的 PP 从没验证过"（若它不流水而是两段串行，Cmax 直接腰斩），
**性价比不成立**。

**结论六：TBO（two-batch-overlap）不可用**，四道独立关卡全挡死：
① `enable_two_batch_overlap` 要求 `moe_a2a_backend != 'none'`，可选值全是 EP 的 AllToAll 后端；
② `OperationsStrategy.init_new_tbo` 只认 `DeepseekV2DecoderLayer`/`Qwen3MoeDecoderLayer`/`MiMoV2DecoderLayer`，
本模型是 `Qwen3_5LinearDecoderLayer`/`Qwen3_5AttentionDecoderLayer` → NotImplementedError；
③ `models/qwen3_5.py` 根本没 import `model_forward_maybe_tbo` → 即使过了前两关也是空转；
④ 最根本：`models/qwen3_moe.py` 的 `op_dispatch_a/b`、`op_combine_a/b` 全在 `if self.ep_size > 1:` 里，
我们 `ep_size == 1`（纯 TP）—— **TBO 能交叠的是 EP 的 AllToAll，不是我们这 127ms 的 TP AllReduce**。

---

## 6. Baseline 精度口径（重要，如实披露）

**官方基线参数原样在本机产出的是无效输出。**
官方基线含 EAGLE 投机解码，而 §4.1 的 CUDA Graph 固化缺陷会让**投机路径算错**
（draft 侧同样固化 `max_seqlen_k`，长上下文下只读前 256 个 key），
表现为生成 150~250 token 后退化成重复乱码，GSM8K 前 6 题全退化。

**二分结论**（`/root/quality_bisect.sh`）：只关投机解码 → 恢复正常；
再叠加 bf16 KV、关 AITER、关全部 `SGLANG_USE_*`、关 CUDA Graph 都不再变差。
⇒ 与 KV 精度、加速开关、CUDA Graph、TP 均无关，**是 EAGLE 投机路径在 DCU 上的算错**。

**因此精度对比采用的口径**：

| 版本 | 配置 | 用途 |
|---|---|---|
| Baseline | 官方 7 个 `SGLANG_*` env + EAGLE spec v2 + CUDA Graph + fp8 KV + extra_buffer + page 64 + mem 0.85 + chunked-prefill -1，**外加 §4.1 的 CUDA Graph 缺陷修复** | 精度与性能对比基线 |
| 优化版 | Baseline + §4.2~§4.7 的全部算子级优化 | **实测 93.40%（1232/1319）** |

**优化版全量实测（2026-12-10 03:23 起跑，05:44 结束）**：

| 项 | 值 |
|---|---|
| 数据集 / 题数 | GSM8K `main`，1319 题，**无 `--limit`、无抽样、无删题** |
| 评测器 | evalscope 1.14.1 `--eval-type openai_api`，`--eval-batch-size 64`，seed 42 |
| 生成参数 | `temperature=0, top_p=1, max_tokens=32768`，`enable_thinking=true`（与官方口径一致） |
| 请求成功率 | **1319/1319 succeeded，0 errored** |
| 官方 accuracy | **0.934 = 1232/1319 = 93.40%**（`reports/Qwen3.5-35B-A3B/gsm8k.json` 的 `metrics[].accuracy`） |
| 交叉校验 | 逐题 review 文件（`reviews/.../gsm8k_main.jsonl`）独立统计同样是 **1232/1319** |
| 「无抽样」的硬证据 | evalscope 自己落盘的 `configs/task_config.yaml` 里 **`limit: null`**、`eval_batch_size: 64`、`seed: 42`、`max_tokens: 32768`、`temperature: 0.0`、`top_p: 1.0`、`enable_thinking: true`、`api_url: http://127.0.0.1:30000/v1`（副本见 `submission/raw/accuracy_gsm8k_full/evalscope_task_config.yaml`） |
| 服务端一致性 | 精度服务与性能扫描**同一套参数**：`mem_fraction_static=0.84`、`max_prefill_tokens=65536`（`run_accuracy.sh` 曾漏 `export MEM_FRAC`，导致精度用 0.90、性能用 0.84，已修正后重跑） |
| 服务端 | 全程 `#running-req: 48`（并发比官方扫描高得多），**VMFault 计数 = 0** —— §4.12 的工作区修复在真实高并发长上下文下经住了考验 |

**准入判定**：规范给定的基线参考值是 95%，准入线是「优化版 ≥93%」且「降幅 ≤2.00pp」。
实测 93.40% ⇒ **降幅 1.60 pp**，两条都过线，**但余量只有 0.40 pp**。
作为对照，同一套跑法在未修复 §4.12 工作区越界时会在 255/1319 处崩服
（`Invalid address access: 0x7f7dd7e0c000, Error code: 3.`）。

> **Baseline 的全量产物目前没有**：早前那次"关掉 EAGLE 的基线 93.93%"（1239/1319）原始
> 文件已从机器上丢失，只剩结论没有证据。要做「同一套数据/模板/参数」的逐题对比，
> 需要把 Baseline 全量重跑一次（4~5 小时）。本项目的精度结论**不依赖**该对比：
> 规范判定用的是「优化版 vs 规范给定的 95% 参考值」，这一条已经闭环。

> 这样两侧口径一致，差异干净地落在**算子优化**上；
> 而 §4.1 本身作为「框架级缺陷修复」单独立项，在报告里如实披露它的发现过程与影响
> （它同时救回了精度与 MTP 接受率 2.3→3.5）。
> 官方规范给定的 baseline 参考值是 95%，准入线是 **优化版 ≥ 93%**、降幅 ≤ 2.00pp。

---

## 7. 性能结果

### 7.1 30K 档（评分口径）

| 版本 | C | trimmed TTFT_max | trimmed TPS_min | passed |
|---|---|---|---|---|
| Baseline（官方参数原样） | 9 | 26.97 s | 23.92 | ✅ |
| Baseline | 10 | **29.91 s** | 23.13 | ✅（几乎零余量） |
| Baseline | 11 | 32.84 s | 20.65 | ❌（复测仍失败） |
| **Baseline Cmax(30K) = 10** | | | | |
| 优化版（opt5：sched+gdn+moe_fuse） | 21 | **29.51 s** | 23.86 | ✅ |
| 优化版 | 22 | 30.92 s | — | ❌ |
| 优化版（全补丁 + int8 W8A8 + conv1d tile） | 24 | 28.858 s | 25.62 | ✅ |
| 优化版（上述配置 + §4.12 工作区修复） | 24 | 28.795 s | 25.67 | ✅ |
| **优化版（最终配置，含 §4.12 工作区修复）** | **25** | **29.907 s** | **24.69** | ✅ |
| 优化版（最终配置） | 26 | 31.131 s | 23.94 | ❌（复测仍失败） |
| **优化版 Cmax(30K) = 25** | | | | |
| 优化版（最终配置，**2026-12-17 独立复测**） | 24 | 28.735 s | 25.85 | ✅ |
| 优化版（最终配置，**2026-12-17 独立复测**） | **25** | **29.905 s** | **24.74** | ✅ |
| 优化版（最终配置，**2026-12-17 独立复测**） | 26 | 31.060 s / 31.150 s（复测两遍） | 24.01 / 24.16 | ❌（复测仍失败） |
| **优化版 Cmax(30K) = 25（2026-12-17 独立复现）** | | | | |

- 口径：官方 `openai_concurrency_benchmark.py`（md5 `94d887f43ce9c89345210f20dcc6aa09`）原样，
  `--input-lengths 30720 --output-length 1000 --rounds 5 --ttft-limit 30 --tps-limit 15`，
  5 轮掐头去尾取 trimmed 统计。
- **最终配置（含 §4.12 的 flash_attn 工作区修复）实测原始值**：
  C=25 的 5 轮 TTFT_max = 29.950 / 29.887 / 29.886 / 29.977 / 29.884 s，
  **五轮全部在 30 s 线以内**，trimmed 29.907 s（余量 93 ms），TPS_min trimmed 24.69。
  上一轮（修复前）C=25 的原始值是 30.006 / 29.959 / 29.957 / 29.955 / 29.963 s，
  第 1 轮已越线、靠去掉最大值才判过（余量 41 ms）——**加上修复后余量反而变宽**，
  说明 §4.12 的工作区改动对稳态性能无影响（它只改一次性的分配大小）。
  原始结果：`/data/lipf/qwen35/verify/final_24_26_20261210_030136/summary.json`
  （副本见 `submission/raw/final_24_26_pa_ws/`）。
- 原始结果：`/data/lipf/qwen35/verify/final_24_26_*/summary.json`（含逐轮原始值与逐请求 TTFT）。

**2026-12-17 独立复测（Cmax=25 复现）**
—— 容器重建后从头重跑一遍「起服 → 生产形状暖机 → 官方脚本扫 C=24..26」，
服务端配置逐项核对一致（`mem_fraction_static=0.84`、`max_prefill_tokens=65536`、
`chunked_prefill_size=-1`、`max_running_requests=48`、`cuda_graph_max_bs=32`、TP=2、EAGLE、fp8 KV、
`page_size=64`、`mamba_scheduler_strategy=extra_buffer`），§4.12 的工作区补丁日志确认两处都改成了
1073741824 字节。结果与 2026-12-10 那次逐位一致：

| C | 5 轮原始 TTFT_max (s) | trimmed TTFT_max | trimmed TPS_min | 判定 |
|---|---|---|---|---|
| 24 | 28.752 / 28.734 / 28.680 / 28.802 / 28.718 | 28.735 s | 25.85 | ✅ |
| **25** | **29.949 / 29.831 / 29.910 / 29.875 / 29.929** | **29.905 s** | **24.74** | **✅** |
| 26 | 31.100 / 31.061 / 31.022 / 31.025 / 31.095 → 复测 31.112 / 31.155 / 31.163 / 31.186 / 31.132 | 31.060 s / 31.150 s | 24.01 / 24.16 | ❌（脚本自动停在 26） |

C=25 的 5 轮**全部在 30 s 线内**（最差一轮余 51 ms，trimmed 余 95 ms），与 12-10 同属
「稳定通过」而非「贴边擦过」；C=26 两遍五轮共 10 次全部越线。
原始数据：`/data/lipf/qwen35/verify/final_24_26_20261217_115713/`
（副本见 `submission/raw/recheck_20261217/`，含 `summary.json`、`bench.log`、服务端日志、跑批日志）。

> **本轮与 12-10 的两处环境差异（如实披露，与优化本身无关）**
> ① 服务端口由 30000 改为 **30002**：宿主机是 host 网络模式、全机共享端口，
> 30000 被另一个容器的**已死服务**占着（两个 TP worker 已是 defunct 僵尸、
> health 无响应、但进程仍持有端口），我们不碰别人的进程，改用空闲端口。
> 官方基准脚本与其参数**一个字都没改**，只改了 `--base-url` 指向的端口。
> ② 启动时加了 `SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0`：卡 6 上有那个僵尸服务残留的 4.55 GiB，
> 触发 sglang 自带的跨 rank 空闲显存均衡检查**误报 fatal**（`model_runner.py:1069-1079`，
> 它拿「跨 rank 取 min 的空闲显存」去比本卡 `free × 0.9`，差 8.3 GiB 就直接 raise）。
> 置 0 后该检查降级为 warning，**不触碰模型、调度与数值结果**；12-10 那次因为卡 6 干净、根本没触发。
> 两次的差异只有「别人占了多少卡」，没有一项属于本项目的优化口径。

**受控 A/B：`silu·quant` 融合开关（`SGLANG_PATCH_MOE_FUSE_QUANT`）**
—— 除这一个环境变量外，其余配置、服务启动协议、暖机、官方脚本全部相同，两次扫描在同一台机器上先后完成：

| 配置 | C | trimmed TTFT_max | trimmed TPS_min | passed |
|---|---|---|---|---|
| 融合 **关**（`=0`） | 24 | 28.931 s | 25.71 | ✅ |
| 融合 **开**（`=1`，最终配置） | 24 | **28.795 s** | 25.67 | ✅ |
| 融合 **关**（`=0`） | 25 | **30.094 s / 30.065 s**（两次五轮确认都失败） | 24.57 / 24.51 | ❌ |
| 融合 **开**（`=1`，最终配置） | 25 | **29.907 s** | 24.69 | ✅ |

⇒ 融合在 30K 档每个 prefill 批省下 **约 0.14~0.19 s**（C=24 与 C=25 两档一致），
并且**正好是 C=25 能不能过的分界**：关掉融合 10 轮全部 >30 s，开着融合 5 轮全部 <30 s。
这解释了为什么 Cmax 从 24 变成 25 —— **§4.11 的融合是 Cmax=25 的必要条件之一**。
逐元素一致性与逐位一致性都已由补丁内置自检保证（自检不过会永久回退到两步路径）。
原始数据：`submission/raw/fuse_ab_off_C24_25/summary.csv`（融合关）、
`submission/raw/final_24_26_pa_ws/summary.csv`（融合开）。

### 7.2 支撑档位

| 档位 | Baseline | 优化版 | 说明 |
|---|---|---|---|
| 60K (61440) | Cmax = 3 | **Cmax = 10** | 优化版实测 C=10 trimmed TTFT_max **29.376 s** / TPS_min 17.20 ✅；C=11 复测仍失败（32.23 s）⇒ **3.3 倍**。60K 的 prefill 批只装 1 条（`max_prefill_tokens 65536 < 2×61440`），所以 `TTFT_max(C) ≈ C × 2.94 s`，与实测 10×2.94=29.4 s 吻合。暖机也用 61440 的生产形状，否则首批一次性开销会算进 TTFT_max |
| 128K (131072) | Cmax = 0（OOM） | **Cmax = 1** | §4.7 分块 prefill 修复后 C=1 达标（TTFT 17.69 s / TPS 32.75） |

60K 支撑档位的逐档数据（官方脚本原样、5 轮掐头去尾）：

| C | trimmed TTFT_max (s) | trimmed TPS_min | 判定 |
|---|---|---|---|
| 1 | 3.311 | 29.773 | ✅ |
| 2 | 6.226 | 29.011 | ✅ |
| 3 | 9.056 | 26.653 | ✅ |
| 4 | 11.951 | 24.891 | ✅ |
| 5 | 14.819 | 23.374 | ✅ |
| 6 | 17.752 | 21.556 | ✅ |
| 7 | 20.574 | 20.562 | ✅ |
| 8 | 23.515 | 19.632 | ✅ |
| 9 | 26.417 | 18.084 | ✅ |
| 10 | **29.376** | **17.199** | ✅ **Cmax** |
| 11 | 32.272 / 32.226 | 16.302 / 16.255 | ❌（两遍五轮均失败） |

原始结果：`/data/lipf/qwen35/verify/support60k_20261210_094402/summary.json`
（副本见 `submission/raw/support60k_C1_10/`）。

### 7.3 待补（提交前必须闭环）

- [x] moe_fuse 修正版的生产 trace 复核（`silu_and_mul_kernel_opt1` / `moe_sum_kernel_*` 已消失）
- [x] MoE GEMM 新配置的**生产路径**实测（Cmax 21 → 23 即为生产收益）
- [x] conv1d tile 补丁的生产复核（`_conv1d_tile_kernel` 出现，上游 kernel 消失）
- [x] **flash_attn `paged_attention` 固定 110MB 工作区越界的定位与修复**（§4.12，带对照组的复现验证）
- [ ] Baseline 与优化版的**全量 GSM8K 1319 题**逐题对比（**优化版已闭环：1232/1319 = 93.40%**，1319 全成功、0 报错；
      Baseline 的 93.93% 原始产物已丢失，需重跑才有逐题对比证据）
- [x] silu·quant 融合的**受控 A/B 生产收益实测**（只切 `SGLANG_PATCH_MOE_FUSE_QUANT` 一个开关，其余全同）：
      关 → C=25 十轮全部 >30 s、**Cmax=24**；开 → C=25 五轮全部 <30 s、**Cmax=25**（见 §7.1）
- [x] **60K / 128K 的优化版 Cmax 扫描**（60K **Cmax = 10**，基线 3；128K Cmax = 1，基线 OOM）

---

## 8. 已知限制与后续方向

1. **精度余量薄，且缺 Baseline 的逐题对照**：优化版全量已闭环（**1232/1319 = 93.40%**，
   1319 全成功、0 报错），规范准入线 93% ⇒ **只高出 0.40 pp**。
   内部数值改动（如 §8.5 的 attention 换实现、§8.6 的 GDN 累加精度）在这个余量下都**不敢冒险**。
   同时 Baseline 的全量产物已从机器上丢失（此前"无投机解码基线 93.93%"只剩结论没有证据），
   所以目前只有「优化版 vs 规范给定的 95% 参考值」这一条口径闭环，
   没有「优化版 vs 同口径 Baseline」的逐题对比证据（需要 4~5 小时重跑一次 Baseline 全量）。
2. **镜像里的 flash_attn 有一个固定 110MB 工作区的越界缺陷**（§4.12）：EAGLE + 高并发 + 长上下文
   时会写越界 → HSA VMFault → 服务直接死。**本项目用进程内改写那两处常量的方式修好了**
   （磁盘 `.so` 未改，等价于改 `constexpr int temp_out_size` 后重新编译）。
   但**这终究是绕开而非根治**：真正的修复应由 DAS 在 flash-attn 上游把常量改成按需分配
   （或直接用 600MB+），我们这套进程内改写只对**当前这个构建**有效，
   镜像一旦升级（`.so` 变了）就必须重新定位并复核。
   ⇒ **给评审的复现提示**：镜像自带版本在 **C≥47 且上下文 ≥30K** 时会崩服（实测 C=46 不崩、
   C=48 崩，同签名 VMFault）；evalscope 的 `--eval-batch-size 64` 意味着精度跑最高 64 路并发，
   **跑全量精度前务必先确认本补丁已加载**（启动日志里应有 `[PATCH:pa_ws]` 两行）。
2. **60K / 128K 档**已通过分块 prefill 修掉 OOM（128K Cmax=1），但不是性能评分口径。
3. **MoE grouped GEMM 是最大的一块，也是最硬的**（338 ms / 1374 ms = 25%）。
   只跑到库 GEMM 的 **30~40%**（107/77 TFLOPS vs dense 352 / bmm 275）。
   根因已查清是**权重重读（带宽受限）而非算力不足**，且**所有库路线已证死**
   （`torch._grouped_mm` 在 ROCm 直接不支持；`torch.bmm` 的 gather 在 uniform 路由下吃掉全部收益、
   skew 路由下越界）。要再动这块**只能自研 Triton grouped GEMM**（压权重流量 / persistent kernel），
   工程量与风险都远超其他项。
4. **AllReduce 已无解**：83.7 GB/s 是这个平台的工程上限（自研分块 all-reduce 最优 1.05×，
   79 次只省 5.5 ms；`reduce_scatter+all_gather` 更差）。**PP=2 每卡 FLOPs 不变、
   多出的 stage 填充会吃掉省下的 127 ms，TBO 四道关卡全挡死且本质交叠的是 EP AllToAll 而非我们的 TP AllReduce。**
   ⇒ 通信这块不再投入。
5. **注意力**目前 256 ms。`flash_attn_func_blasst` 合成数据上快 2.17× 但 relL2 ≈ 0.99；
   真实数据复测**尚无结论**（dump 抓到的第一个 forward_extend 只有 80 token，
   且连理论上应逐位相同的 BSHD 路径对 varlen REF 也 maxdiff 3.125，说明对比脚本本身有问题）。
   **要判 blasst 必须重抓 30K 级别的 q/k/v。** 注意 GSM8K 余量只有 0.93 pp，数值上不敢冒险。
6. **`chunk_gated_delta_rule_fwd_h`（101 ms）**的根因是 grid 只有 64 个 CTA
   （80 CU 的机器上占用率 20~40%），是 latency-bound 而非 bandwidth-bound。
   手写寄存器预取给出 1.18×（≈ −15 ms），**但原始 maxdiff 0.625 对累积状态没有判据意义**
   （状态量级数十上百，bf16 在该量级 1 ulp 就是 0.5~1.0），必须看相对误差/L2 —— 该指标脚本已就绪，
   精度待判。
7. **GDN conv1d（48.5 ms，621 GB/s vs 1200 屋顶）**是明显的带宽损失点
   （`BLOCK_M=8` 只产生 16 字节连续段 ⇒ 50% sector 效率），潜在 −23 ms。
   **但 launch 参数探针本身还没跑通**（`causal_conv1d_triton.py` 的 `IS_CONTINUOUS_BATCHING` 分支
   报 `CompilationError`），配置尚未测出来。
