# 30K prefill 权威 kernel 账单

主脑从保存的 torch profiler chrome trace 直接算出，**这是所有小组共同的标尺**。

数据来源：容器内 `/data/lipf/qwen35/logs/prof/prefill-1796727485.172239-TP-0.trace.json.gz`
（官方基线配置，单次 30K prefill，TP0）
工具：`scripts/analyze_chrome_trace.py`（主脑写的，已上传到容器 `/data/lipf/qwen35/analyze_chrome_trace.py`）

```
kernel 总时长 2763.6 ms   时间跨度 2840.7 ms   GPU 空闲 2.7%
```

## 逐 kernel（按耗时降序）

| kernel | ms | 次数 | 类别 | 优化后估计 |
|---|---|---|---|---|
| `fused_moe_kernel`（Triton grouped GEMM） | 1281.2 | 168 | MoE | **~381**（配置调优后 9.53ms/层×40） |
| `flash_fwd_splitkv_kernel_16x64_vllm_kvcache_prefetch_kv_fp8` | 680.4 | 11 | Attention | **~223**（非 paged bf16 varlen 后） |
| `ncclDevKernel_AllReduce_Ring_Simple_Sum_b16` | 127.5 | 79 | Comm | 127（**TBO 可隐藏**） |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 101.1 | 30 | GDN | 101（**已是最优配置**） |
| hipBLAS GEMM `Cijk_Alik_Bljk_BBH_MT256x256x16_...` | 70.4 | 36 | GEMM | 147（三组合计，**rocBLAS 选优可攻**） |
| 同上 | 69.0 | 135 | GEMM | ↑ |
| 同上 | 8.1 | 20 | GEMM | ↑ |
| `_causal_conv1d_fwd_kernel` | 48.4 | 30 | GDN | 48 |
| `moe_sum_kernel_reg_bf16_add_bias_opt`（**torch native**） | 41.3 | 84 | MoE elem | 41 |
| `silu_and_mul_kernel_opt1`（**torch native**） | 36.0 | 168 | MoE elem | 36 |
| `fused_add_rms_kernel_opt` | 32.8 | 168 | elementwise | 33 |
| `chunk_fwd_kernel_o` | 30.4 | 30 | GDN | 30 |
| `fused_qkvzba_split_reshape_cat_contiguous_kernel` | 23.4 | 60 | elementwise | 23 |
| `recompute_w_u_fwd_kernel` | 22.5 | 30 | GDN | 22.5 |
| `elementwise_kernel_manual_unroll` | 21.9 + 13.4 | 162 + 108 | elementwise | 35 |
| `vectorized_elementwise_kernel` | 13.0 | 100 | elementwise | 13 |

## 类别合计（基线 → 优化后）

| 类别 | 基线 | 优化后估计 | 占比 | 负责 |
|---|---|---|---|---|
| MoE GEMM | 1281 | **381** | 31% | moe-prefill |
| Attention | 689 | **223** | 17% | attn-kernel |
| GDN | 214 | ~214 | 17% | gdn-kernel |
| hipBLAS GEMM | 147 | 147 | 11% | **gemm-fusion（新增组）** |
| AllReduce | 127 | 127→**~0** | 10% | scheduler（TBO） |
| MoE elementwise | 77 | 77→**~37** | 6% | moe-prefill |
| 其它 elementwise / GDN 杂项 | ~129 | ~129→**~80** | 10% | **gemm-fusion（新增组）** |
| **合计** | **2764** | **~1290** | | 对得上 C=1 TTFT=1.60s |

## 几条被这份账单推翻/坐实的事

1. **MoE 的 elementwise 是 torch native，不是 lightop**。profile 里是 `at::native::silu_and_mul_kernel_opt1` 和
   `at::native::moe_sum_kernel_reg_bf16_add_bias_opt`（合计 77ms，252 次调用）。`SGLANG_USE_LIGHTOP=1`
   并没有把这两个换成 lightop 实现。所以融合这两者（省中间张量写回+读回）是纯赚的路子。
2. **GDN 的 chunk kernel 已经是最优配置**。GDN 组的调优结果：fwd_h base 3.36ms → 最好 3.43ms（无收益），
   chunk_o 1.13 → 0.97（每层省 0.17ms），kkt/wu/cumsum/l2norm 合计每层省约 0.3ms。
   **GDN 总共能省 ~10-15ms，不是 100ms。** 唯一的大鱼是 `chunk_gated_delta_rule_fwd_kernel_h`（101ms，
   30 层 × 3.37ms）——那要重写内核，不是调参。
3. **`recompute_w_u_fwd_kernel` 22.5ms 在「Other」桶里**，容易漏掉；它是 GDN 的一部分，融合它有望拿掉。
4. **147ms 的 hipBLAS GEMM 之前没人认领**。tile 形状 MT256x256x16，说明这些 GEMM 的 N=256 维度不够宽，
   可能是 rocBLAS 选优能吃的（DCUTune / rocBLAS Tensile 选优）。
5. **`nccl:all_reduce` 与 `ncclDevKernel_AllReduce_*` 是同一个操作的两个事件**（CPU 侧 op + GPU 侧 device kernel），
   统计时只能取一个，否则通信耗时被算成 272ms。真实 GPU 通信成本 = **127.5ms**。
6. GPU 占用率 97.3%（空闲 2.7%）→ **没有空闲可捡**，所有收益必须来自 kernel 本身变快或通信被隐藏。

## 价值换算（所有小组统一口径）

```
TTFT_max(C) ≈ C × T_prefill      （官方 --chunked-prefill-size -1 让 30K prefill 串行排队）
Cmax ≈ 30 s / T_prefill
当前 T_prefill ≈ 1.43 s → C=21 → 29.990 s（官方脚本实测吻合）
每削 100 ms ≈ Cmax +0.7
评分表：11-16→10-20 分，16-20→20-35 分，20-25→35-50 分，25+→50 分
```

现实上限估算：可攻的池子合计约 700ms，乐观砍掉 300ms → T_prefill 1.43→1.13 → **Cmax ≈ 26**。

---

# 【更新 2026-12-09】优化后的权威账单（取代上面的基线估算）

数据来源：`/data/lipf/qwen35/logs/prof_opt5/prefill-1796785402.241535-TP-0.trace.json.gz`
（装了 sched + gdn + moe_fuse 三组补丁后，生产路径单次 30K prefill，TP0）

```
kernel 总时长 1374.3 ms   时间跨度 1494.4 ms   空闲 8.0% ≈ 120 ms
```

## 逐 kernel（按耗时降序）

| kernel | ms | 次数 | 单次 | 归属 |
|---|---|---|---|---|
| `fused_moe_kernel`（Triton grouped GEMM） | 338.42 | 168 | 2.01 | MoE GEMM |
| `flash_fwd_kernel_16x64_prefetch` | 255.66 | 11 | 23.24 | Attention |
| `Cijk_Alik_Bljk_BBH_MT256x256x16`（hipBLAS） | 140.10 (+17) | 171 | 0.83 | GEMM |
| `ncclDevKernel_AllReduce_Ring_Simple_Sum_b16` | 126.42 | 80 | 1.58 | Comm |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 101.34 | 30 | 3.378 | GDN |
| `_causal_conv1d_fwd_kernel` | 48.53 | 30 | 1.618 | GDN |
| `moe_sum_kernel_reg_bf16_add_bias_opt` | 40.80 | 84 | 0.486 | MoE elem |
| `elementwise_kernel_manual_unroll` | 37.76 | 391 | — | elementwise |
| `silu_and_mul_kernel_opt1` | 36.05 | 168 | 0.215 | MoE elem |
| `fused_add_rms_kernel_opt` | 32.10 | 168 | 0.191 | elementwise |
| `vectorized_elementwise_kernel` | 23.66 | 742 | — | elementwise |
| `fused_qkvzba_split_reshape_cat_contiguous_kernel` | 23.36 | 60 | 0.389 | elementwise |
| `recompute_w_u_fwd_kernel` | 21.25 | 30 | 0.708 | GDN |

## MoE grouped GEMM 的拆分（用 CUDA event 分开量 GEMM1 / GEMM2）

| 段 | ms | 次数 | TFLOPS | 说明 |
|---|---|---|---|---|
| GEMM1（w13，K=2048 深、N 窄） | 4.81 | 41 | 107 | 带宽受限 |
| GEMM2（w2，K=256 浅、N 宽） | 3.33 | 41 | 77 | 带宽受限 |

对照同机同形状的库 GEMM：dense mm 352 TFLOPS、bmm 275 TFLOPS ⇒ Triton 分组版只跑到 **30~40%**。

**根因是权重重读，不是算力不够**：每个 expert 约 960 行，w13 每 expert 2MB，
BM=128 时权重要被读 960/128 = 7.5 遍 → 每层权重流量 4GB，按 1200 GB/s 就是 4ms，与实测 4.81ms 吻合。
BM 越大权重流量越少，但 LDS 只有 64KB（BK=64+BN=256 放不下）、累加器寄存器 BM×BN 撑不住。
**库路线全死**：`torch._grouped_mm` 在 ROCm 直接抛 "grouped gemm is not supported on ROCM"；
`torch.bmm` 的 gather 在 uniform 路由下吃掉全部收益、skew 路由下直接越界。

## 其它几条被这份账单坐实的结论

- **120 ms 空闲**：约 31 ms 是真正的 D2H 同步，其余是模块加载 / 分配器 / 广播的一次性开销，
  在 5 轮基准里不会复现 —— **不要把这 120ms 当作可回收的收益**。
- **AllReduce 已在工程平台期**：RCCL 1.504 ms/83.7 GB/s；自研分块 isend/irecv 最优 1.435 ms（1.05×，79 次省 5.5ms），
  再多就变差；`reduce_scatter+all_gather` 1.758 ms。**这条路已走到头。**
- **卡间不走 PCIe**：RCCL transport = XGMI/PIX（`linkTopoType 2`），AllReduce 全程 HCU6/7 的 PCIe 计数器 0.00 MB/s。
  裸 P2P 单向 169 GB/s / 双向 313 GB/s ≈ HSW 额定 320 的 98% ⇒ 链路本身已打满。
- **PP=2 已否**：每卡 FLOPs 不变，省下的 127ms AllReduce 会被多出的 stage 填充吃掉。

## 价值换算（优化后口径，2026-12-09 重新标定）

```
TTFT_max(C) = 1.410·C − 0.098      （C=21 → 29.51s 实测；C=22 → 30.92s 不过）
T_prefill = 1.410 s                Cmax(30K) = 21
C=25 需 T_prefill ≤ 1.204 s（削 206 ms）；留 5% 余量需 ≤ 1.134 s（削 276 ms）
每削 100 ms ≈ Cmax +1.46
```

已到手：moe_fuse（微基准 −19.7 ms，**待生产 trace 复核**）→ T_prefill ≈ 1.390 s。
候选池：MoE GEMM（自研 grouped GEMM，工程量大）、GDN conv1d（BLOCK_M=8 只有 16B 连续段，
50% sector 效率，潜在 −23ms）、GDN fwd_h 预取（1.18×，≈−15ms，精度待判）、attention blasst（2.17×，数值待判）。

---

# 【更新 2026-12-09 16:05】当前最优配置的**实测**账单（第三次独立复现）

数据来源：`/data/lipf/qwen35/logs/prof_opt/prefill-1796803084.0582275-TP-0.trace.json.gz`
（`run_prof_now.sh` 起当前最优 bf16 生产配置，单次 30K prefill，TP0）

```
kernel 总时长 1388.7 ms   时间跨度 1496.0 ms   空闲 123.3 ms (8.2%)
kernel launches: 4043
```

前两次账单（prof 2763.6 ms → prof_opt5 1374.3 ms → 本次 1388.7 ms）说明
**「优化后」这一栏确实是实测的、不是估算**：两次独立抓取差 14.4 ms（1.0%），账单稳定。

## 逐 kernel（按耗时降序，TP0）

| kernel | ms | 次数 | 单次 | 归属 |
|---|---|---|---|---|
| `fused_moe_kernel`（Triton grouped GEMM） | **338.2** | 168 | 2.01 | MoE GEMM |
| `flash_fwd_kernel_16x64_prefetch` | **255.7** | 11 | 23.24 | Attention |
| `ncclDevKernel_AllReduce_Ring_Simple_Sum_b16` | 131.4 | 80 | 1.64 | Comm |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 101.7 | 30 | 3.39 | GDN |
| hipBLAS `Cijk_Alik_Bljk_BBH_MT256x256x16` | 70.0 | 36 | 1.94 | GEMM |
| hipBLAS `Cijk_Alik_Bljk_BBH_MT256x256x16`（另一变体） | 69.5 | 135 | 0.51 | GEMM |
| `_causal_conv1d_fwd_kernel` | 48.5 | 30 | 1.62 | GDN |
| `_moe_sum_reduce_kernel`（**我们的 Triton**） | 38.3 | 84 | 0.46 | MoE elem |
| `fused_add_rms_kernel_opt` | 32.4 | 168 | 0.19 | elementwise |
| `chunk_fwd_kernel_o` | 31.0 | 30 | 1.03 | GDN |
| `fused_qkvzba_split_reshape_cat_contiguous_kernel` | 23.8 | 60 | 0.40 | elementwise |
| `elementwise_kernel_manual_unroll` | 22.0 + 13.4 | 162 + 108 | — | elementwise |
| `recompute_w_u_fwd_kernel` | 21.6 | 30 | 0.72 | GDN |
| `Memset (Device)` | 18.9 | 58 | — | 分配器 |
| `_silu_and_mul_kernel`（**我们的 Triton**） | 17.8 | 168 | 0.106 | MoE elem |
| `vectorized_elementwise_kernel` | 13.1 | 100 | — | elementwise |
| `_layer_norm_fwd_1pass_kernel` | 12.6 | 60 | — | norm |
| `vllm::rms_norm_kernel` | 10.7 | 62 | — | norm |
| `chunk_scaled_dot_kkt_fwd_kernel` | 8.8 | 30 | — | GDN |
| `l2norm_fwd_kernel` | 8.6 | 60 | — | GDN |
| `ncclDevKernel_AllGather_Ring_LL_Sum_i8` | 6.1 | 6 | — | Comm |
| `vllm::cross_device_reduce_1stage` | 4.8 | 90 | — | Comm（SGLang 自研 all-reduce） |

## 类别合计（本次实测）

| 类别 | ms | 占比 | 相对官方基线 |
|---|---|---|---|
| MoE GEMM | 338.2 | 24.4% | 1281 → 338（−74%） |
| Attention | 255.7 | 18.4% | 689 → 256（−63%） |
| GDN（7 个 kernel 合计） | 228.9 | 16.5% | 214 → 229（持平） |
| hipBLAS dense GEMM | 139.5 | 10.0% | 147 → 140（持平） |
| AllReduce + AllGather + 自研 AR | 142.3 | 10.2% | 127 → 142（**已在平台期**） |
| MoE elementwise | 56.1 | 4.0% | 77 → 56（−27%） |
| elementwise / norm / 杂项 | 128.0 | 9.2% | ~129 → 128（持平） |
| **合计** | **1388.7** | | |

## moe_fuse 在生产路径的复核结论 ✅

对比 prof_opt5（未上 moe_fuse）与本次（上 moe_fuse）：

| kernel | 未上 moe_fuse | 上 moe_fuse | 差 |
|---|---|---|---|
| silu_and_mul | `silu_and_mul_kernel_opt1`（torch native）36.05 ms ×168 | `_silu_and_mul_kernel`（Triton ours）**17.8 ms** ×168 | **−18.2 ms** |
| moe_sum | `moe_sum_kernel_reg_bf16_add_bias_opt` 40.80 ms ×84 | `_moe_sum_reduce_kernel`（Triton ours）**38.3 ms** ×84 | −2.5 ms |

微基准预测的 −19.7 ms 在生产 trace 上**基本兑现（−18.2 ms）**，moe_fuse 这一项可以结案。
（总时长没降是因为 trace 之间还有别的成分在漂：AllReduce +5 ms、Memset +18.9 ms、
elementwise 调用数从 1133 降到 430。两次抓取是不同进程，分配器行为不同。）

## 这一版账单给出的目标排序（按「可达成的 ms / 工程量」排）

| 目标 | 账单占比 | 可达成 | 依据 | 工程量 | 风险 |
|---|---|---|---|---|---|
| ~~MoE tile 形状重排~~ | 338 ms | **~0** | ❌ **我自己算错了，推翻**：总流量 = `M_pad·K·N·2·(1/BM + 1/BN)`，在寄存器约束 `BM×BN≤32768` 下，**当前的 BM=128/BN=256 已经接近最优**（1/128+1/256 = 0.01172；理论最优 BM=BN≈181 只到 0.01109，仅 −5%）。改成 BM=256/BN=128 比例完全不变。**这条路是死的** | — | 已排除 |
| **② GDN conv1d 改 BLOCK_M** | 48.5 ms | −23 ms | BLOCK_M=8 时连续段只有 16B，sector 效率 50% | 低 | 低 |
| **③ GDN fwd_h 预取** | 101.7 ms | −15 ms | 微基准 1.18× | 中 | 中（精度待判） |
| **④ int8 (W8A8) MoE** | 338 ms | −170 ms | 权重字节减半 = B 流量减半 | **高** | **高（见下）** |
| ~~AllReduce~~ | 131 ms | ~0 | RCCL 1.504 ms/83.7 GB/s，自研分块 isend/irecv 最优 1.435 ms（79 次省 5.5 ms）；裸 P2P 双向 313 GB/s ≈ HSW 额定 320 的 98%，**链路已打满** | — | 已排除 |

**④ 为什么仍是最大的一条**：int8 把 A、B 两侧流量同时砍半
（w13: B 4.29→2.15 GB、A 2.01→1.01 GB；w2 同比例），每层总流量 9.46→4.71 GB，
**−50%**，对应 338 → ~170 ms。这是唯一一条在账面上能单次吃掉 100+ ms 的路径，
而且有同硬件同模型族的公开先例（BW1000 W8A8 MoE 调优表 + LightOp 融合量化）。
但我们目前**没走通**：

- int8 的 decode 路径 TPS_min 28.70 vs bf16 139.81（**4.9× 倒退**）——反常，
  int8 本该更快，说明是实现 bug 而不是路线问题。**修好这个是解锁 ④ 的前置条件**，
  因为 C=21 时 bf16 的 TPS_min 是 23.861，若 int8 decode 真的慢 4.9×，TPS_min ≈ 5 < 15，
  直接违反 SLO。
- int8 起服在官方扫描第 1 轮后被 SIGKILL（`ab_int8eg2_30000.log`：success=0/1, ttft_max=nans）。
- **int8 精度从未正式验证过**（上游只说 int32 累加「little accuracy loss」）。

**另一条被低估的**：**W8A16（权重 int8、激活保持 bf16）**——
⚠️ 命名我一开始写反了。核对 `moe_wna16.py:383`（`use_int8_w8a16=weight_bits == 8`）
与内核 `if use_int8_w8a16: accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)` 后改正：
**W8A16 量化的是权重（B），不是激活（A）**。
权重正是流量大头（每层 B 6.44 GB vs A 3.02 GB），权重存 int8 → B 流量减半 →
每层 9.46→6.23 GB = **−34%**，对应 338 → ~223 ms（**−115 ms**）；
**激活一位都没量化，精度风险只剩权重侧**（per-channel int8，与 W8A8 的权重误差同源）。
代价是 MMA 仍是 bf16，拿不到 int8 MFMA 的算力——**如果本来就是带宽受限，这一刀照样有效**。
`scripts/bench_moe_w8a16.py` 已经写好（对比 bf16 / w8a16 / w8a8 三条路），
**但从来没跑过**（远端没有任何 w8a16 的结果日志）——这是一块零成本待测的空白。

**所以下一步的优先级**：
① 先修 ④ 的 decode 倒退（**根因已定位：int8 调优表只有 30720 一个桶**，
   decode 命中 prefill 的 BM=128 → 91× 填充浪费；见本文件末节）；
② 并行跑 `bench_moe_w8a16.py`（零成本待测空白，潜在 −115 ms）；
③ 低风险小项：GDN conv1d（−23 ms）+ GDN fwd_h（−15 ms）。

## 价值换算（沿用 2026-12-09 口径）

```
TTFT_max(C) = 1.410·C − 0.098
C=21 → 29.51 s 通过；C=22 → 30.92 s 失败
T_prefill = 1.410 s
每削 100 ms ≈ Cmax +1.46
W8A16 落地 −115 ms → 1.295 s → TTFT_max(22) ≈ 29.3 s（C=22 过，接近 C=23）
W8A16 + GDN conv1d + GDN fwd_h 落地 → −153 ms → 1.257 s → TTFT_max(22) ≈ 28.6 s（安全过）
W8A8 落地 −170 ms → 1.240 s → TTFT_max(22) ≈ 27.5 s（C=22 安全过，且摸到 C=23）
```

（`T_prefill` 与 `TTFT_max` 的换算按 `TTFT_max(C) = 1.410·C − 0.098` 线性外推，
所以 `TTFT_max` 减多少直接等于 `T_prefill` 减多少 × C。上面几行我按
`TTFT_max(C) = C·T_prefill + 常数` 重算，落地前要用实测再校一次。）

## 基线变更记录

- **2026-12-09 16:05：`mem_fraction_static` 从 0.85 改为 0.90，定为新基线。**
  实测三档全部可起服；0.90 是净收益（KV 池 1,267,840→1,597,440，max_running_requests 36→45，
  CUDA graph 覆盖到 bs 45），C=1 单流性能不变（mem_fraction 只改显存分配，不改计算路径）。
  代价：TP0 空闲显存 7.49 → 3.15 GB。
  落地方式：`start_fixed.sh` / `start_int8.sh` / `start_variant*.sh` 统一改成
  `--mem-fraction-static "${MEM_FRAC:-0.90}"`，A/B 时可用 `MEM_FRAC=0.85` 覆盖回退。
  `start_official*.sh` 保持 0.85 不动（官方基线对照组必须冻结）。

---

# 【2026-12-09 16:30】int8 decode 倒退 4.9× 的**根因已定位**

现象：int8 C=1 的 TPS_min 28.70 vs bf16 139.81（4.9× 倒退）。
之前一直只当作"路线没走通"；今天读源码 + 查调优表，**根因找到了，而且是我们自己的配置问题**。

## 根因：int8 专用的调优表只有 1 个 M 桶

`fused_moe_triton_config.py:19-34` 按
`E={E},N={N},device_name={dev},dtype={dtype},per_channel_quant={bool}[_down].json`
拼文件名。我们的 int8 路径命中的是：

```
/data/lipf/qwen35/moe_cfg_int8/configs/triton_3_3_0/
  E=256,N=256,device_name=BW,dtype=int8_w8a8,per_channel_quant=True.json        ← 只有 1 个桶
  E=256,N=256,device_name=BW,dtype=int8_w8a8,per_channel_quant=True_down.json  ← 只有 1 个桶
  E=256,N=256,device_name=BW.json          ← 9 个桶（这是 bf16 用的，dtype 选择器为空）
  E=256,N=256,device_name=BW_down.json     ← 9 个桶
```

实测桶列表：

| 表 | M 桶 |
|---|---|
| bf16 `BW.json` | 4, 16, 64, 160, 1024, 4096, 8192, 16384, 30720（9 个） |
| int8 `BW,dtype=int8_w8a8,per_channel_quant=True.json` | **30720（1 个）** |

`try_get_optimal_moe_config` 用**最近邻**挑桶
（`configs[min(configs.keys(), key=lambda x: abs(x - M))]`），
所以 **decode 时 M≈45 会命中唯一的 "30720" 桶**，拿到为 30K prefill 搜出来的配置：

```
BLOCK_SIZE_M=128  BLOCK_SIZE_N=256  BLOCK_SIZE_K=64  num_warps=4  num_stages=2
```

而 bf16 在 M=45 时命中的是 "64" 桶：`BM=16 / BN=64 / BK=64 / warps=4 / stages=3`。

**差距有多大**：decode 时 45 个 token × top-8 = 360 行摊到 256 个专家
（平均每专家 1.4 行）。`BM=128` 意味着**每个专家都要凑满 128 行** →
256 专家 × 128 = 32768 行的填充计算量，对 360 行真实数据 = **91× 填充浪费**；
`BN=256/BK=64/num_stages=2` 也是为大 M 搜的 tile 形状。
**bf16 用的是 BM=16，浪费只有 16/1.4 ≈ 11×。** 这就是 4.9× 差距的来源。

## 结论与动作

1. **int8 的 decode 倒退不是路线问题，是调优表缺桶。** 补齐 8 个 M 桶即可，
   这是纯配置工作，**不需要重写内核**。
2. 顺带确认了一件差点误判的事：**int8 的数值是对的**。
   内核里 `use_fp8_w8a8 or use_int8_w8a8` 有三个分支：
   `group_k>0 and group_n>0`（block-wise）/ `elif per_channel_quant`（channel-wise）/ else（tensor-wise）。
   `invoke_fused_moe_kernel` 里 `block_shape=None` 时
   `group_n = group_k = 0`（`0 if block_shape is None else block_shape[0]`），
   于是走 **channel-wise** 分支：`b_scale` 按输出通道取、`a_scale` 按 token 取，
   末尾 `accumulator *= a_scale * b_scale` 正确广播。
   **所以 per-token × per-channel 的缩放是对的，不是 bug。**（我一度以为是 bug，核对后推翻。）
3. **对 W8A8 路线的意义**：decode 倒退是"TPS_min 会破 SLO"的门禁
   （C=21 bf16 的 TPS_min=23.861，真慢 4.9× 就掉到 ≈5 < 15）。
   **补桶这个动作同时解掉了这个门禁**，所以它从"顺手做的小项"升级为
   **W8A8 路线的第一优先前置**。
4. 动作：`tune_moe_int8.py` 补搜 8 个桶（4/16/64/160/1024/4096/8192/16384）
   写进 int8 那两个 json；先用「直接照抄 bf16 各桶形状」做一版 A/B，
   再用离线搜索替换。

---

# 【2026-12-09 16:45】MoE GEMM 的量化收益模型：被 decode 组的数据交叉验证了

另一个小组（`team/moe-decode/REPORT.md`）今天实测了 **decode 侧 MoE 的 roofline**，
和我们的 prefill 账单能拼成一张完整图。

## 关键外部数据（moe-decode 组实测，单卡 GPU6）

```
roofline:  copy w1 0.781 ms (1375 GB/s)   copy w2 0.401 ms (1338 GB/s)
decode MoE (M=84, target verify):  w1 0.580 ms = 858 GB/s (63% roof)
                                   w2 0.222 ms = 1122 GB/s (84% roof)
命中专家数 = 256×(1-e^(-8M/256)) = 237/256 (M=84) → 每步读了 93% 的专家权重
```

**⇒ HBM 屋顶 ≈ 1350 GB/s；MoE GEMM 在这台卡上是能打到屋顶 84% 的。**

## 交叉验证：prefill 的 7.5× 权重重读是真的打在 HBM 上

prefill MoE GEMM 实测 338 ms。按"每 expert 960 行 / BM=128 → 8 个 m-block →
权重被读 8 遍"算：

| 假设 | 每层 HBM 流量 | 40 层总量 | 折算带宽 | 占屋顶 |
|---|---|---|---|---|
| **7.5× 重读没被 L2 吃掉** | B 6.44 GB + A 3.02 GB = 9.46 GB | **379 GB** | 379/0.338 = **1121 GB/s** | **84%** |
| L2 把重读压成 1× | B 1.07 GB + A 0.54 GB = 1.61 GB | 64 GB | 64/0.338 = 190 GB/s | 14% |

**第一行 = 84%，和 decode 的 84% 完全一致；第二行 = 14%，那就变成
"既不算力饱和（同机库 GEMM 352 TFLOPS，MoE 只跑 97 TFLOPS = 28%）、
也不带宽饱和"，说不出话。所以第一行是对的：
prefill 的 MoE GEMM 确实是在 84% 的 HBM 带宽上跑，权重被实打实读了 8 遍。**

（顺带说明为什么 prefill 的"每层 4GB ÷ 1200 GB/s ≈ 4ms 与实测 4.81ms 吻合"这句话是对的。）

## 于是量化收益可以直接按比例算（这是全项目最硬的一个数）

| 方案 | B 权重 | A 激活 | 40 层流量 | MoE GEMM | 相对现在 |
|---|---|---|---|---|---|
| bf16（现在） | 258 GB | 121 GB | 379 GB | 338 ms | — |
| **W8A16（权重 int8，激活 bf16）** | 129 GB | 121 GB | 250 GB | **~223 ms** | **−115 ms** |
| W8A8（权重+激活 int8） | 129 GB | 60 GB | 189 GB | **~169 ms** | −169 ms |

前提是「MoE GEMM 保持 84% 的屋顶效率、字节数减半则时间减半」。
**`bench_moe_w8a16.py` 就是来验证这个前提的**——它一次测 bf16/w8a16/w8a8 三路，
如果 w8a16 的时间接近 223 ms（而不是接近 338 ms），前提成立，直接进生产；
如果三者几乎一样，说明 MoE GEMM 不是流量受限，量化这条路的上限要重算，
得回去写自研 grouped GEMM。**这是当前最该先做的一次测量。**

## decode 侧的 int8 倒退：机制补全（与 moe-decode 的数据合起来看）

decode 在 bf16 下是**带宽墙**（w2 段 84% roof），此时每 expert 只有 2~3 行、
BM=16 → MMA 浪费 6×，但因为是带宽墙所以无所谓。

int8 表只有 "30720" 一个桶 ⇒ decode（M=84，672 行摊到 256 专家 = 2.6 行/专家）
命中 `BM=128` ⇒ 每专家凑满 128 行 ⇒ **MMA 浪费 2.6→128 = 49×**
⇒ 从"带宽墙"变成"MMA 墙" ⇒ **慢 4.9×**。

**可检验的预测：补桶（decode 用 BM=16）之后，int8 decode 应该比 bf16 更快**，
因为 decode 段本来就是带宽墙，而 int8 把权重字节砍半。
**如果补桶后 int8 decode 仍然不快，那就说明 int8 路径有别的实现问题，
而不是配置问题——这个预测能干净地区分这两种情况。**

## moe-decode 组的其它结论（避免重复投入）

- **decode MoE 配置已经最优**：36 组配置扫描只找到 2~3%，折算到整轮 0.5%。**不要再扫。**
- **投机解码 `num_steps` 是 decode 侧唯一还剩量级的旋钮**：现网 (3/1/4) 实际等价于只设了
  `num_steps=3`（`server_args.py:3036-3043` 强制 `num_draft_tokens = num_steps + 1`）；
  逐位置接受概率 p1=0.9435/p2=0.8946/p3=0.8854，实测平均接受长度 3.535；
  抬到 num_steps=5（D=6）期望接受长度 4.56~4.71（+29~33%），而 MoE 段只涨 3.3%。
  **但 decode 现在不是绑定约束**（TTFT 允许 C=21，decode 侧按 TPS≥15 允许到 C≈38），
  要等 prefill 把 T_prefill 压到 0.78 s 以下 decode 才会变成绑定。**所以现在不动。**
- `patch_attn_max_len()` 漏了 `EAGLEDraftExtendCudaGraphRunner`，当前无实际影响
  （draft-extend 图没被捕获，因为 fa3 路径不支持 `supports_hip_aiter_draft_extend_graph`）。
- `--speculative-eagle-topk` 只能为 1（GDN 混合模型必走 `_mamba_verify_update`，
  `topk != 1` 直接抛 NotImplementedError）。

## 「字节减半 ⇒ 时间减半」假设被实测推翻（2026-12-09 17:00）

`bench_moe_w8a16.py` 跑完（M=30720，单层 per-rank 形状 E=256/K=2048/N=256，6 组 tile）：

| 模式 | 最优 tile | ms/层 | 40 层 | 相对 bf16 | relL2（对 fp32 参考） |
|---|---|---|---|---|---|
| bf16（上游内核） | 128/256/32 g1 w4 s2 | 9.186 | 367.4 | 1.000× | 4.11e-3 |
| **w8a16（权重 int8，激活 bf16）** | 128/256/32 | **11.674** | 467.0 | **0.787×（慢 27%）** | 1.43e-2 |
| w8a8 per-channel（上游 fp32 累加） | 64/256/64 g4 | 8.569 | 342.8 | 1.072× | 2.22e-2 |
| **w8a8 per-channel + int32 累加补丁** | 64/256/64 g4 | **7.607** | **304.3** | **1.202×** | 2.22e-2 |

同配置（128/256/32）直接对比：bf16 9.186 / w8a16 11.674 / w8a8(补丁) 7.607。

**结论一：W8A16 死路，不要再做。** 内核在 `w8a16` 分支里做的是
`accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)`——即
**每个 k-step 把 int8 tile 逐元素转成 bf16 再做 bf16 MMA**。省下的权重字节
被「int8 全局 load 的向量化差（gfx936 上 Triton 把 int8 降成窄 load）+ 每 tile
逐元素转换」吃干净，净效果是慢 27%。这也解释了为什么上游只在「显存不够」的场景
推 weight-only。

**结论二：W8A8 的真实上限是 −61.5 ms（40 层），不是 −169 ms。**
int32 累加补丁确实有效（8.569 → 7.607，−11%），但距离按字节数推的 169 ms 差很远。

**结论三：MoE GEMM 是「带宽 73% + 算力 ~65%」的双向受限，不是纯带宽墙。**
按 per-rank 逐层流量复核：
- 权重 w13 512×2048×2 = 537 MB、w2 2048×256×2 = 268 MB，共 805 MB；
  BM=128 时每专家 960 行 / 128 = **7.5 遍** ⇒ B 侧 6.04 GB；
- A 侧 245760×2048×2 ×(512/256 个 n-block) ≈ 2.0 GB(w13) + 1.0 GB(w2) ≈ 3.0 GB；
- 合计 ~9.0 GB / 9.15 ms = **985 GB/s = 屋顶 73%**；
- 同时算力：2×245760×(2048×512 + 2048×256) = **773 GFLOP / 9.15 ms = 84.5 TFLOPS/卡**，
  若 BW1000 bf16 峰值在 120~150 TFLOPS，这是 **56~70%**。

⇒ **之前用「1121 GB/s = 84% roof」推「纯流量受限」是错的**：那个 84% 的巧合来自
把流量估算得偏大（用了 TP0 的口径）。真实是双向受限，所以砍一半字节只换来 20%。
**这也顺带推翻了「量化能拿到 −115/−169 ms」的整条收益表。**

## 库级 grouped GEMM（lightop）也是死路（2026-12-09 17:05）

动机：Triton 版 bf16 MoE GEMM 只有 84 TFLOPS/卡（峰值 56~70%），而厂商库
`lightop.moe_gemm_w16a16` 的入参与 `invoke_fused_moe_kernel` 一一对应，
还带 asm 版（MODE≥1000），是最有希望"零精度风险换实现"的一条。

| 试法 | 结果 |
|---|---|
| 默认 MODE=500（库里没找到 BW 的调优表时回落） | 打印 40 次 `developing`（= 该模式未实现），**M=30720 输出全 0**（‖lo‖=0 vs ‖tri‖=1692），1.745 ms 是空算子 |
| MODE=500 在 M=256 | 真的算了，且与 Triton **逐位相同**（maxdiff=0）⇒ 说明它是回落到同一套 Triton 内核，不可依赖 |
| **MODE=1000（asm）** | 真的加载 gfx936 专用 `moe_w16a16_128x256x64_TN_BF16_UP.co`，输出非零；**9.493 ms/层 vs Triton 9.206 ms（81 vs 84 TFLOPS/卡）——不快** |

**结论：MoE GEMM 的实现空间到此为止。** Triton 与厂商 ASM 在同一水平，
再往上只能换算法（DeepGEMM 式 L2 调度/swizzle），不是本轮量级。

顺带记一个坑：`lightop.get_moe_cuda_config_w16a16` 在没有对应表时**不报错**，
返回 `{'MODE': 500, 'BLOCK_SIZE_M': 16}` 这种"看起来正常"的默认值，
而 500 模式是未实现占位——**必须核对输出是否为零，不能只看耗时**。

## block-wise int8 的内核类型冲突（已修）

`patch_int8.py` 里把 int8 的累加器改成 int32，是为 **per-channel/tensor-wise** 分支准备的
（那条路径 `accumulator += tl.dot(a, b, out_dtype=tl.int32)`）。
但 **block-wise 分支**写的是 `accumulator += tl.dot(a, b) * a_scale * b_scale`（fp32），
int32 累加器装不下 ⇒ 编译期报
`Loop-carried variable accumulator has initial type int32 but is re-assigned to fp32`。

修法：把 int32 累加器限定在 `use_int8_w8a8 and group_k == 0 and group_n == 0`
（即非 block-wise）。block-wise 保留 fp32 累加——慢一点，但它本来就是"精度备胎"。

## 端到端兑现：Cmax 21 → 23（2026-12-09 17:35，w8a8 + int32 累加 + 9 桶表）

官方脚本（`openai_concurrency_benchmark.py`，30K，5 轮裁剪均值，TTFT<30 s 且 TPS_min>15）：

| C | bf16 基线（mem 0.90） | **w8a8** | 变化 |
|---|---|---|---|
| 1 | 1.52 s / 142.76 | **1.42 s / 153.29** | −6.6% / +7.4% |
| 20 | 27.69 / 25.77 | **25.65 / 28.28** | −2.04 s |
| 21 | 29.11 / 24.52 | **26.89 / 26.83** | −2.22 s |
| 22 | 30.49 ✗ / 23.75 | **28.18 ✓ / 26.01** | −2.31 s |
| 23 | — | **29.46 ✓ / 25.02** | 新边界 |

**Cmax 21 → 23（+9.5%）**，且 23 的 TTFT 距 30 s 还有 0.54 s 余量。

**注意：收益比算子账大得多。** MoE GEMM 只省 61.5 ms/层组（≈ −4%），
但 C=22 实测降了 2.31 s（−7.6%）。原因是 int8 把 **decode 也变快了**
（TPS_min 23.75→26.01，+9.5%），GPU 在请求间更快回到 prefill，
每轮的等待被压缩 ⇒ **prefill 与 decode 的收益在 TTFT 上叠加**。
这修正了「decode 不是绑定约束所以不用管」的判断：decode 变快会直接降低 TTFT。

**副产品：KV 池翻倍**（1,597,440 → 3,236,672 token）——权重存 int8 后省出的显存，
本来只是余量，现在让 `max_running_requests` 到 48（graph 覆盖到 32）。

## 未解问题：图捕获在 bs≥33 时 VM fault

不加参数直接起服会在 capture 阶段崩：`VMFault HSA QUEUE ANALYSIS` + `Exit code: -11`，
崩点在某条 graph（默认 bs 列表 1..32,40,44,48）。加 `--cuda-graph-max-bs 32` 可以稳定起服，
而 C=23 只需要 bs≤23 ⇒ **不阻塞当前结论**，但根因未定位。
排查线索：bf16 基线在同一 mem 下能捕到 45，所以不是单纯的 bs 上限；
int8 在 bs=32 与 bs=40 用的是同一个 160 桶（BM16/BN128），所以也不是桶切换。
下一步若要抬 Cmax 到 30+，必须先解这个。

# 【2026-12-09 18:05】①「一个 prefill 批装 2 条请求」：实测有效但不够过 24

只改一个东西：`--max-prefill-tokens 32768 → 65536`
（附带 `mem_fraction_static 0.90 → 0.84`，是被 OOM 逼出来的必要条件，见下）。

## 代码依据（为什么现在是一批一条）

`schedule_policy.py:773 add_one_req`：

```python
if real_input_tokens >= self.rem_input_tokens and len(self.can_run_list) != 0:
    return AddReqResult.OTHER
# rem_input_tokens 初值 = server_args.max_prefill_tokens（scheduler.py:2342）
```

`chunked_prefill_size=-1` 时 `rem_chunk_tokens is None` ⇒ 请求整条进批、不截断，
所以第二条能不能进批**完全由 `max_prefill_tokens` 决定**：
32768 时第一条 30720 进批后余 2048 < 30720 ⇒ 第二条被拒；65536 时余 34816 ⇒ 进批。

## 实测（官方脚本原样，30K，5 轮裁剪）

| C=24 | TTFT_max | TPS_min | 结论 |
|---|---|---|---|
| 基线（32768 / mem 0.90） | 30.69 | 23.97 | ✗ |
| **①（65536 / mem 0.84）** | **30.13** | **25.07** | ✗ 仍差 0.13 s |

五轮：30.142 / 30.120 / 30.126 / 30.102 / 30.161（很稳，不是噪声）。
**−0.56 s TTFT、+1.1 TPS_min，与事前推算的 −0.5 s 吻合**；方向对、幅度够，但**不足以过 24**。
（两个变量同时变了，但 `mem_fraction_static` 只影响 KV 池大小、而 KV 池在 30K 档
从来不是约束（2,846,208 token vs C=26 需求 824,720），所以收益归 ①。）

## 显存账（第一次尝试失败的原因）

`mem_frac 0.87` 第一批就 OOM（`torch.OutOfMemoryError ... 0 bytes is free`），
崩在 GDN：`patch_gdn.py:148 v_new = torch.empty_like(u)`，单个 240 MB
（61440 token × 2048 元素 × 2 B）。
**我事前只算了 MoE 的 3.0 GB，漏了 GDN 的临时张量**（q/k/v/u/o/v_new 同形状，合计约 1.5 GB），
实际峰值 ≈ 5.5 GB。0.84 给出 `available_gpu_mem=6.27 GB`，通过。

KV 池代价：3,236,672（0.90）→ 3,041,472（0.87）→ **2,846,208（0.84）**，
每 0.01 mem_frac ≈ 65,066 token。30K 档仍够（见上），但 **128K 档并发上限从 ~24 掉到 ~21**。

## 由此更新的「过 25」账

按基线斜率 1.23 s/C，① 之后 C=25 ≈ 31.36 s，要过需再削 ≥1.36 s：

| 手段 | C=25 上可省 |
|---|---|
| ② GDN conv1d 访存布局（48.5 ms/30 层，311 GB/s） | −0.6~0.9 s |
| ③ GDN `fwd_h` 预取 | −0.4 s |
| ④ MoE `silu·mul` + per-token 量化融合 | −0.25~0.4 s |
| ⑤ MoE tile 残余 | −0.1~0.2 s |

②~⑤ 全落地是 −1.35~1.9 s ⇒ **C=25 恰好压线（29.46~30.01 s），没有余量**；
C=26 需要 ⑥ dense GEMM int8 或 ⑦ attention，二者都是高精度风险项。

## 两个仍然悬着的前置

1. **精度门未过**：int8 前 300 题 267/300 = **89.00%**（`verify/int8_r2_20261209_171957/result.json`）。
   缺同子集 bf16 对照，无法判断是否退化；**bf16 配对探针未跑**（按要求只做 ①）。
2. 图捕获 bs≥33 VM fault 未定位（见上节），32 以上只能走 eager。


---

## 【2026-12-09 21:40】MoE 算子层两条新证据：① 激活量化 kernel 5.13× ② GEMM2 专属配置

在 ①（`max_prefill_tokens=65536`）拿到 30.13 s / 25.07（差 0.13 s）之后，
把方向转到**算子层**。TTFT_max 的 critical path 是
`C × (T_prefill + 每批固定开销)`，而 T_prefill 里 MoE 段占 24%（299 ms / 1.24 s），
所以 MoE 里省 1 ms/层 = 40 ms/prefill = TTFT_max 省 0.8 s（24 并发）。

### A. `per_token_quant_int8` 是整条链路上最烂的 kernel

int8 (W8A8) 路径在 `invoke_fused_moe_kernel` 里对激活做 per-token 量化
（`fused_moe_triton_kernels.py:758`），**每个 GEMM 前都跑一遍**：

```python
elif use_int8_w8a8:
    A, A_scale = per_token_quant_int8(A)
```

lmslim 的实现是**一行一个 program**（`_per_token_quant_int8`，grid = `(M,)`）。
生产形状下 GEMM2 的 A 是 `[245760, 256]` ⇒ **24.6 万个 program，每个 1 warp 只读 512 B**，
实测只有 **243 GB/s**（HBM 屋顶 1350 的 18%）。

改成 2D tile（一个 program 吃 ROWS 行，A 只读一遍，absmax 与量化都在寄存器里做）：

| A 的形状 | 原版 lmslim | 自研 tile | 倍数 |
|---|---|---|---|
| `[30720, 2048]`（GEMM1） | 0.225 ms / 840 GB/s | **0.145 ms / 1299 GB/s** | 1.55× |
| `[245760, 256]`（GEMM2） | 0.776 ms / 245 GB/s | **0.151 ms / 1254 GB/s** | **5.13×** |

每层两次量化 ⇒ 40 层合计 **省 28 ms/prefill**。
数值与原版**逐元素完全一致**（`torch.equal` 校验：absmax 公式、scale=absmax/127、
`libdevice.nearbyint` 取整全部照抄），所以精度不受影响。

选型规则（`bench_quant_fast.py` 扫出来的）：`ROWS = max(1, 2048 // next_pow2(N))`，
`warps = clamp(ROWS*BLOCK_N // 1024, 1, 8)`。N=2048 → ROWS=1/w2 最优；
N=256 → ROWS=8/w2 最优。

落地方式：`team/moe-quant/patch_moe_quant.py`（env-gated monkey-patch，
替换 `fused_moe_triton_kernels.per_token_quant_int8`；
**首次调用时惰性做等价性自检，不通过自动回退原版** —— 父进程不初始化 CUDA）。

### B. GEMM2 原来和 GEMM1 共用一份配置

上游 `fused_experts_impl` 其实**已经支持 up/down 两份配置**
（`return_down_config=True` ⇒ `down_config or config`），会读 `..._down.json`；
但我们这张 `_down` 表只是 up 表的副本 ⇒ GEMM2（K=256, N=2048 的**浅** GEMM）
被迫用 GEMM1（K=2048）的 tile。

**约束**：`sorted_token_ids`/`expert_ids` 是用 up 的 `BLOCK_SIZE_M` 分块的，
两个 GEMM 共用 ⇒ **down 的 BLOCK_SIZE_M 必须和 up 相同**（上游也 assert 这一点），
能调的只有 BN / BK / GROUP_SIZE_M / warps / stages。

扫出来的结论（生产形状 M=30720、rows=245760、BM=128 固定）：

```
256/64/g1/w4/s2  2.661 ms   <- 原配置
256/32/g1/w4/s2  2.319 ms   <- 新配置（1.15x，省 14 ms/prefill）
128/64/g1/w4/s2  2.332 ms
128/64/g4/w4/s2  2.372 ms
256/32/g1/w4/s3  3.292 ms   （num_stages=3 一律崩，shared memory/占用率）
256/64/g1/w2/s2 33.488 ms   （2 warp 直接完蛋）
```

**K=256 浅 GEMM 反而要更小的 BLOCK_SIZE_K=32**（8 个 k-step 而不是 4 个）——
和 GEMM1 的 BK=64 正好相反。16 个配置的 relL2 全是 1.0121e-02（数值等价，只是切分不同）。

新 `_down` 表已写盘（`..._down.json`，桶和 BM 与 up 表严格一致），旧表备份为 `.bak`。

### C. 顺带算出来的账（每层，int8，单卡）

```
GEMM1(含量化)      2.115 ms      silu(moe_fuse 自研)   0.374 ms
GEMM2(纯 GEMM)     2.661 ms      量化(GEMM2 的 A)       0.776 ms
moe_sum(自研)      0.923 ms      量化(GEMM1 的 A)       0.225 ms
```
⇒ 改完后每层 7.64 → 5.89 ms，40 层 **306 → 236 ms/prefill（省 70 ms）**。

### D. 两个踩坑（都炸过）

1. **down GEMM 的 A 行数是 M*topk，不是 M**。sorted_token_ids 里存的是展平后的
   `(token*topk + k)` 下标，给成 M 行 ⇒ 内核越界读 ⇒ **VMFault**
   （`Invalid address access`，grid x:251658240）。上游 `bench_int8_split.py`
   里也有同样的错误（输出张量按 `[M, topk, N]` 分配但 down GEMM 的输出维是 2048 不是 256），
   它量的 2.999 ms 只能当数量级看。
2. **`invoke_fused_moe_kernel` 的 B_scale 必传**（`assert B_scale is not None`），
   per-output-channel 量化的 scale 形状必须是 `[E, N_out, 1]`
   （`stride_bse=N_out, stride_bsn=1`，内核按 `off_experts*stride_bse + offs_bn*stride_bsn` 取）。

### E. 踩坑：up/down 两张配置表的 **key 顺序**必须一致（起服直接崩）

第一次把 `_down` 表写上去之后，服务在 **draft 模型的 CUDA graph 捕获**阶段崩了：

```
AssertionError
  fused_moe_triton_config.py:265
  assert down_config is None or config["BLOCK_SIZE_M"] == down_config["BLOCK_SIZE_M"]
```

**根因**：上游查表是 `min(keys, key=lambda x: abs(x - M))`（最近邻）。
两个桶正好落在 M 的中间时**并列**，Python 的 `min` 返回**迭代顺序里第一个**最小值。
而两张表的 key 顺序不一样：

```
up  表（tune_moe_int8.py 某次用字符串序写的）：['1024','16','160','16384','30720','4','4096','64','8192']
down 表（我按数值序写的）                    ：['4','16','64','160','1024','4096','8192','16384','30720']
```

在 M=10 / 40 / 112 / 592 / 2560 / 6144 / 12288 / 23552 这些并列点上，
up 选中的桶和 down 选中的桶不同 ⇒ BLOCK_SIZE_M 不同 ⇒ 上游 assert 炸。
**draft 模型的小 M 正好踩在并列点上**（目标模型的 M=30720 不并列，所以之前一直没暴露）。

之前能跑是因为 `_down` 表是 up 表的**字节拷贝**（顺序天然一致）。

**修法**（`tune_moe_down.py`）：
1. 读 up 表时用 `object_pairs_hook=OrderedDict` **保留原始 key 顺序**；
2. 写 down 表时沿用同样的顺序；
3. 写盘前**全 M 扫描**（M=1..131072）校验「up 选中的桶 == down 选中的桶且 BM 相同」，
   不一致就拒绝写盘。

⇒ **教训：凡是「两张表 + 最近邻查表」的结构，key 顺序就是语义的一部分。**

## 【2026-12-09 21:55】Cmax 23 → 24：两条算子级证据合起来 −42 ms/prefill

### 实测（官方脚本原样，30K，5 轮裁剪，① + 今日两条算子优化）

| C | TTFT_max | TPS_min | 结论 |
|---|---|---|---|
| 24 | **29.15 ~ 29.35** | 24.95 | **✓ 过 30 s 门槛**（① 单独是 30.13，差 0.13 s） |

⇒ **Cmax 23 → 24**。TTFT_max 的 critical path 是 `C × (T_prefill + 每批固定开销)`，
今日两条证据都作用在 T_prefill 上：−42 ms/prefill × 24 = −1.0 s，和实测吻合。

### 两条证据的分工

| 证据 | 作用点 | 省 |
|---|---|---|
| A. `per_token_quant_int8` 换自研 2D tile 版 | MoE 激活量化（每层 2 次） | 28 ms/prefill |
| B. GEMM2 用自己的 `_down` 配置（BK 64→32） | down GEMM 本身（每层 1 次） | 14 ms/prefill |

合计 **−42 ms/prefill**（= 40 层 × 1.05 ms/层）。

### 下一步：过 C=25 还差多少

按 C=24 实测反推，`T_prefill ≈ 29.25 / 24 = 1.219 s`。
C=25 要过 30 s 需要 `T_prefill ≤ 1.20 s` ⇒ **还要再削 20 ms/prefill**。

候选（按可达成的 ms 排）：
- **GDN conv1d 换 tile 版内核**（上游逐 token 取 [BLOCK_N] 向量 ⇒ 每次访存只用掉
  32B 扇区的 2 B，访存指令量是带宽的 16 倍；实测 1.618 ms/层、311 GB/s，屋顶 ~1200）
  ⇒ −30~40 ms/prefill，**最可能直接把 C=25 顶过 30 s**
- GDN `fwd_h` 预取：−15 ms（微基准 1.18×，精度待判）
- MoE `silu·mul` + 量化融合（lightop 有 `fuse_silu_mul_quant`）：−7 ms

## 【2026-12-09 22:00】C=25 实测 30.34 s ⇒ 还差 13 ms/request；GDN conv1d 两条旁证

### C=25 首轮实测（官方脚本原样）

    C=24  5 轮全过：29.061 / 29.146 / 29.158 / 29.208 / 29.354 s（TPS_min 24.95~25.22）
    C=25  首轮    ：30.341 s

差值 `30.341 − 29.158 = 1.183 s` ⇒ 每多一条请求，critical path 多 1.183 s。
TTFT_max(C) ≈ 29.16 + (C−24)×1.18。

**要过 C=25 门槛（TTFT_max<30 s）需再削 0.34 s**。
一次 prefill 批装 2 条（max_prefill_tokens=65536 ⇒ rem 34816 ≥ 30720），
13 个批 × 每批 2 条 ⇒ 总收益 = 26δ，**δ ≥ 13 ms/request** 即够。

### 旁证 1：GDN 组的 conv1d BLOCK_M 扫描 ⇒ 只剩 9% 空间

在 tile 内核之前，GDN 组已经扫过上游 conv1d 的 launch 参数：

    BLOCK_M=16 / BLOCK_N=256 / warps=2 / stages=1 → 1.474 ms
    上游默认 BLOCK_M=8 / BLOCK_N=256 / warps=4 / stages=2 → 1.624 ms

⇒ 只快 9%。**所以「再调上游 kernel 的 BLOCK_M」这条路已经走到头**，
必须换内核本身（访存模式），不是调参。

### 旁证 2：fwd_h 预取更快但数值发散 ⇒ 放弃

    fla/chunk_delta_h.py 的 fwd_h 预取版本：微基准 1.18×
    但 maxdiff_h = 0.625 ⇒ 真实的数值分歧，不是浮点噪声
    ⇒ 精度风险不可接受，不采用

### 因此下一步：自研 GDN conv1d 的 tile 版内核

上游 `_causal_conv1d_fwd_kernel` 主循环是**逐 token**的：

    for idx_token in range(segment_len):
        for j in tl.static_range(KERNEL_WIDTH):
            x_ptrs_1d = x_base_1d + idx_token * stride_x_token   # [BLOCK_N]

x 是 **[dim, cu_seqlen]（通道在前）** ⇒ 一个 [BLOCK_N] 向量里相邻元素相隔
`stride_x_dim = cu_seqlen`（30720 token → 61440 B）。
一次 load 的 256 个 lane 落在 256 个不同的 32 B 扇区上，**每个扇区只用 2 B**；
store 同理 ⇒ **每次访存指令的有效带宽只有扇区的 1/16**。

    实测：1.618 ms/层，503 MB/层 ⇒ 311 GB/s（elementwise 屋顶约 1200 GB/s）
    30 个 GDN 层 ⇒ 48.5 ms/prefill

改法：tile 换成 **[BLOCK_N 通道, BLOCK_M token]**，token 维放**最后一维**
（Triton 把最后一维分给相邻线程 ⇒ 每通道的一段 BLOCK_M 个 token 连续，
BLOCK_M=32 时 64 B = 2 个满扇区）⇒ 访存指令的有效带宽提到满扇区。

已写好 `scripts/bench_conv1d_tile.py`（逐元素比对 + 选型扫描）和
`scripts/patch_conv1d_tile.py`（env-gated monkey-patch，装在
`team/zz-conv1d-tile/` 保证排在 GDN 组之后加载，覆盖它 patch 过的
`gdn_backend.causal_conv1d_fn`）。

语义核对（已逐行比对上游源码）：
- `state_len = KERNEL_WIDTH − 1 = 3`，conv_states[k] 里 k=0 最老、k=2 最新
- 上游 `prior_tokens = base + (state_len−1)*stride` ⇒ col2=col[k=2]、col1=col[k=1]、col0=col[k=0]
- 上游 pad_slot 判定是 `conv_state_batch_coord == pad_slot_id`（**cache 索引**比，不是 seq 比）
- 短序列（seqlen < 4）走原函数兜底（上游有 state_len ≥ seqlen 的特殊分支）

### 附带：moe_quant 补丁加 CUDA-graph 捕获保护

`torch.equal` 会做 device→host 同步，**CUDA graph 捕获期间非法**。
自检若撞上捕获窗口会炸服务。已加 `torch.cuda.is_current_stream_capturing()`
判定：捕获中直接用新版（不校验），捕获外做完整逐元素自检并决定是否永久回退。

## 【2026-12-09 22:12】GDN conv1d 自研 tile 内核：1.16×，**逐位一致**，−6.6 ms/prefill

### 先纠一个错：生产里 conv1d 的张量布局

我最初的判断是「上游逐 token 取 [BLOCK_N] 向量 ⇒ 每个 32B 扇区只用 2 B ⇒ 访存指令量是
带宽的 16 倍」。**这个判断是错的**，错在微基准用错了布局。

`gdn_backend.py` 里是：

    mixed_qkv = mixed_qkv.transpose(0, 1)          # [seq_len, dim] -> [dim, seq_len]
    mixed_qkv = causal_conv1d_fn(mixed_qkv, ...)

⇒ 传进 kernel 的 x 是 **[dim, cu_seqlen] 的转置视图**：
`stride_x_dim = 1`（**通道轴连续**）、`stride_x_token = dim`（token 轴间隔 dim×2 = 8192 B）。
一个 [BLOCK_N] 的通道向量是**连续的**，上游的 load 完全合并。

（用「[dim, seq] 连续张量」当输入时上游要 23.97 ms/层，用生产布局只要 1.62 ms/层，
差 15 倍 —— 这就是布局差异，不是时钟差异。**微基准必须复刻生产的 layout。**）

### 上游真正的浪费：4× 读放大

上游主循环逐 token × 逐 tap：

    for idx_token in range(segment_len):
        for j in tl.static_range(KERNEL_WIDTH):
            matrix_x = tl.load(x_base_1d + idx_token * stride_x_token)   # [BLOCK_N]

4 个 tap 读的是**不同 token** 的通道块，彼此相距 8192 B ⇒ 不在同一条 cache line 上
⇒ 同一个 token 的 512 B 被 4 个 tap 各从 DRAM 搬一次 ⇒ **读放大 4×**
（读 251 MB 实际搬了 ~1 GB）。

### 改法

tile 变成 **[BLOCK_M 个 token, BLOCK_N 个通道]，通道轴放最后一维**
（Triton 把最后一维分给相邻线程 ⇒ 合并访存）；4 个 tap 各取一张偏移 1 个 token 的 tile。
这 4 张 tile 的并集只有 BLOCK_M+3 个 token ⇒ **同一 token 只从 DRAM 搬一次，其余 3 次命中 L1**
⇒ 读放大 4× → ~1.1×。

grid = (n_seq, n_token_chunk, n_dim_block)：只按 (seq, dim_block) 开 grid 时
30K prefill 只有几十~几百个 program，撑不起 80 CU 的并发度；拆成 token chunk 后约 10 万个。

### 实测（30K prefill 生产形状，dim=4096，conv_states 用生产的 bf16）

| 版本 | ms/层 | 有效带宽 | 备注 |
|---|---|---|---|
| 上游 (BLOCK_M=8/BLOCK_N=256/w4/s2) | 1.622 | 310 GB/s | 复测漂移 −0.1%，时钟稳定 |
| **自研 tile (BN=256/BM=32/w4/s1)** | **1.401** | **359 GB/s** | **逐位一致**，1.16× |
| 场景 2（2 条 30720 同批） | 3.227 → **2.787** | | out_diff = 0 |

⇒ 30 个 GDN 层合计 **−6.6 ms/prefill**。

### 数值安全

24 个 (BN, BM, warps) 配置**全部与上游逐位一致**（out 与 conv_state 的 maxdiff 都是 0）。
做法是照抄上游的数值口径：acc 用 fp32，但**乘积在 bf16 上舍入**
（权重/激活不转 fp32，`acc += (bf16 * bf16)`）。
先按 fp32 乘积写过一版，差异是 1 个 bf16 ULP（1.95e-3），改成 bf16 乘积后归零。

### 踩过的坑（都写进脚本注释了）

1. **conv_states 的 dtype 必须是 bf16**（生产 `mamba_utils.py:68` 默认 bf16）。
   用 fp32 时上游 kernel 直接编译失败：
   `Mismatched type for col0 between then block (fp32) and else block (bf16)`
   —— 上游「有初态」分支从 conv_states 取（fp32）、「无初态」分支置 bf16 零，
   Triton 要求两个分支类型一致。
2. **DCU 冷时钟**：进程刚起时测出的上游时间是 23.97 ms，跑热 8 s 后是 1.62 ms（差 15 倍）。
   脚本现在先 warmup 8 s，测完再复测一次上游，漂移 >5% 就打警告。
3. bench 场景 2 的 `cache_indices` 必须按 batch 长度分配（原来给 1 个元素、
   kernel 读 cache_indices[idx_seq] 越界 ⇒ VMFault）。

## 【2026-12-09 22:20】逐请求 TTFT 暴露「首批一次性开销 ≈ 1.4 s」→ 服务端生产形状暖机

### 证据：官方脚本落盘的 requests.jsonl

`openai_concurrency_benchmark.py` 会把每条请求的 ttft_s 写进 `requests.jsonl`。
C=24 一轮的逐请求 TTFT（s）：

    3.72  6.10  8.51  10.90  13.30  15.73  18.12  20.53  22.92  25.33  27.73  29.03
    ↑ 每两个数对应一个 prefill 批（max_prefill_tokens=65536 ⇒ 一批装 2 条 30720）

批间隔 ≈ 2.30 s，但**第一批的首 token 在 3.72 s**（不是 2.30 s）
⇒ 首批多付了 ≈ **1.4 s 的一次性开销**。

### 排除了几个猜测

- **不是 decode 抢 GPU**：读 `scheduler.py::get_next_batch_to_run`，sglang 本来就是
  「Run prefill first if possible」——有 prefill 批时直接返回 prefill 批，decode 让路。
  所以 prefill 阶段 decode 根本没跑。
- **不是冷时钟**：这一轮的起服时间与前一轮相同，且每轮 5 次的 TTFT 稳定在 ±0.15 s。
- **最可能是**：torch caching allocator 第一次为 M=61440 的 MoE 中间张量做 cudaMalloc
  （ic3 = 61440 × topk 8 × hidden 2048 × 2 B = **2 GB**），外加 extend 路径上
  首次触发的 Triton 特化编译。

### 做法（最终版）：服务就绪后用 HTTP 打一发生产形状暖机

服务就绪后发 **4 条并发 30720 token** 的请求（走 `/v1/completions`，
prompt 构造照抄官方脚本的 `make_prompt` ⇒ 形状与正式测量完全一致）：

    [warmup] 4 条并发 × 30720 token -> http://127.0.0.1:30000/v1/completions
    [TP0] Prefill batch, #new-seq: 2, #new-token: 61440   ← 正式批次形状 ✓

用 4 条并发（而不是 1 条）是为了让调度器无论怎么拆都至少碰一次 M=61440。
sglang 自带的启动暖机只有 128 token，**暖不到 30K 路径**，
所以这笔钱一直由正式测量的第一批来付。

（先试过 sglang 的 `--warmups` 机制，走不通，见下面那条踩坑记录。）

### 附：官方脚本的硬约束

`openai_concurrency_benchmark.py` 明确要求 `--rounds` **正好是 5**
（"The agreed trimmed calculation requires exactly --rounds 5"），
所以「用 1 轮跑个暖机」这条路走不通 ⇒ 只能走服务端的 warmup 机制。

### 踩坑：sglang 的 `--warmups` 机制走不通

sglang 有 `--warmups` 参数（`server_args.warmups` = 逗号分隔的暖机名，
注册表在 `sglang/srt/entrypoints/warmup.py` 的 `_warmup_registry`），
可以注册一个自制的暖机、在 `/health` 返回 200 之前跑。**这是最干净的形态**，
但本项目试出来是**走不通**的：

用 `GenerateReqInput(input_ids=[...])` 发请求会进 tokenizer 的
**多模态图像预处理**路径（`async_mm_data_processor` → `qwen_vl` 的 image processor
→ torchvision 的 `normalize`），而 torchvision 的 ROCm 编译产物在这台机上
**没有对应的 kernel image**：

    torch.AcceleratorError: HIP error: no kernel image is available for execution on the device
      at torchvision/transforms/v2/functional/_misc.py:67 in normalize_image

⇒ 暖机请求 500 → `Initialization failed. warmup error` → **服务起不来**。

⇒ 改成**从容器内用 HTTP 打** `/v1/completions`（和官方基准脚本同一条路径），
prompt 的构造也照抄官方脚本的 `make_prompt`（随机 ASCII 单词 → encode →
取前 N 个 token → decode → 复验 encode 后仍是 N 个 token），
这样请求形状与正式测量完全一致。

脚本：`scripts/warmup_30k.py`（4 条并发 30720 token）。

## 【2026-12-09 22:40】TTFT 结构彻底拆开：13 个 prefill 批 + 一个「~3 s 的常数」

### 本轮实测（官方脚本原样，30K，整机 int8 + 自研 conv1d tile，5 轮裁剪）

| C | 逐轮 TTFT_max | 裁剪均值 | TPS_min | 结论 |
|---|---|---|---|---|
| 24 | 29.077 / 28.989 / 29.017 / 29.095 / 29.010 | **29.03 s** | 25.57~25.75 | ✓ 过 30 s |
| 25 | 30.271 / 30.195 / 30.190 / 30.174 / 30.194 | **30.19 s** | 24.50~24.61 | ✗ 差 0.19 s |

⇒ 自研 conv1d tile（−6.6 ms/prefill）把 C=25 从 30.34 拉到 30.19，**还差 0.19 s**。
按 `TTFT_max(C) ≈ 29.03 + (C−24)×1.18`，要过 C=25 需要再削 **≈ 8 ms/请求**。

### 批结构：服务器日志与逐请求 TTFT 完全对上

`int8_30000.log` 里一轮的 13 条 prefill 日志：

```
[22:24:10] Prefill batch, #new-seq: 1, #new-token: 30720, #running-req: 0, #queue-req: 7
[22:24:12] Prefill batch, #new-seq: 2, #new-token: 61440, #running-req: 1, #queue-req: 19
   ... 9 条同构 ...
[22:24:34] Prefill batch, #new-seq: 2, #new-token: 61440, #running-req: 19, #queue-req: 1
[22:24:35] Prefill batch, #new-seq: 2, #new-token: 61440, #running-req: 21, #queue-req: 0
[22:24:35] Prefill batch, #new-seq: 1, #new-token: 30720, #running-req: 23, #queue-req: 0
```

⇒ **13 个批 = [1×30720] + [11 × 2×30720] + [1×30720] = 24 条**。
逐请求 TTFT 的 13 个「档」与这 13 个批一一对应（每档 2 条 ⇒ 同一批）：

```
3.75 | 6.21 6.22 | 8.59 8.60 | 10.96 10.96 | 13.33 13.33 | 15.68 15.68
     | 18.07 18.09 | 20.47 20.47 | 22.96 22.97 | 25.35 25.35 | 27.73 27.73
     | 28.99 28.99 | 29.08
```

### 「input throughput」这个字段的正确口径（查了源码）

`observability/scheduler_metrics_mixin.py:198`：

```python
gap_latency = time.perf_counter() - self.last_prefill_stats_tic
self.last_input_throughput = self.last_prefill_tokens / gap_latency   # 分子是**上一批**的 token
```

且 `report_prefill_stats` 是在 **forward 之后**（`scheduler_output_processor_mixin.py:312`）才调用的
⇒ **日志里的 throughput 分子是上一批的 token，分母是两次日志之间的间隔 = 上一批的 forward 耗时**。
用这个口径反解一轮的批耗时：

```
gap(1→2)=2.376  gap(2→3)=2.389 ... gap(10→11)=2.378   ← 稳态：一个 2 请求批 2.38 s
gap(11→12)=1.266   gap(12→13)=0.087                    ← 末尾两批异常快
```

sum = 25.0 s = 日志时间戳 22:24:10 → 22:24:35 ✔ 对账通过。

### 三个反直觉的点（都留了证据）

1. **进批顺序不是 request_index 顺序**：第一个进批的是 idx=6，之后是 7,8 / 0,1 / 2,3 ……
   ⇒ tokenizer manager 是**并发**处理请求的，交付顺序被打乱。
2. **末尾两批「几乎不干活」**：最后两批的 forward 只用了 1.27 s 和 0.09 s，
   而日志仍写着 `#new-token: 61440 / 30720`、`#cached-token: 0`。
   对照组：暖机发的是**同一条 prompt 4 次**，第 2 批（2 条 61440）只用了 **0.078 s**
   ⇒ 那是 radix cache 命中。但正式轮内 24 条 prompt 的 sha256 **两两不同**（已核对），
   跨轮 seed 也不同 ⇒ **末尾两批变快的机制还没解释清楚**（列在这里当待查项）。
3. **有一个约 3 s 的常数**：客户端观测到的首 token 时刻比服务器 prefill 日志晚
   ≈ 2.8~3.6 s（轮首轮尾都是）⇒ TTFT 里含着一段与批无关的固定开销。
   - 已排除：GPU 降频（sclk 负载时 1600 MHz、空闲 1350 MHz，只有 19% 差，解释不了 3×）
   - 已排除：CPU 争抢（容器 128 核、load 3.5）
   - 已排除：客户端 asyncio 排队假象（末尾档 28.99 / 29.08 只差 0.09 s，
     与服务端 gap(12→13)=0.087 s 完全吻合 ⇒ 客户端计时没有额外偏移）

### 下一步：先量准这 3 s 在哪，再决定要不要继续啃 kernel

新增 `scripts/probe_ttft.py`：**每条请求一个线程**（互不阻塞），分别记录
「真正写出请求的时刻」与「收到首 token 的时刻」，三种场景：

| 场景 | 并发 | 用途 |
|---|---|---|
| A | 1 | 服务空闲 ⇒ 端到端固定开销 + 一次 30720 prefill |
| B | 2 | 一个生产批（2 条）的耗时 |
| C | N | 复现批结构，并给出精确的批间隔 |

如果 A 场景的 TTFT ≈ 4 s（= 1.24 s 的 prefill + ~3 s 常数），那这 3 s 就是
**服务端可改的**（tokenizer manager / detokenizer / 调度），比再啃 kernel（8 ms）划算得多：
直接 C=25 → 27 s、C=26 → 28 s、C=27 → 29.6 s ⇒ **Cmax +2~3**。

## 【2026-12-09 22:45】**纠正**：那 1.4 s 不是「首批一次性开销」，是 **tokenizer 把 HTTP 事件循环堵住了**

### 先纠正 22:20 那条结论

22:20 我从逐请求 TTFT 推断「每轮第一批比稳态多付 ~1.4 s 的一次性开销」，并据此做了
「生产形状暖机」。**这个结论是错的**：暖机当然无效（29.077 vs 29.129，纹丝不动），
但原因不是「GPU 侧一次性成本」，而是**这笔钱每轮都要付**，且它不在 GPU 上。

### 自建探针（`scripts/probe_ttft.py`：每条请求一个线程，互不阻塞）

| 场景 | 结果 |
|---|---|
| n=1，服务空闲（冷） | TTFT **1.462 s** |
| n=1，服务空闲（热） | TTFT **1.382 s** |
| n=2，服务空闲 | TTFT 1.577 / 1.654 s |
| n=24，服务空闲 | TTFT_max **27.82 s**（13 档：1 + 11×2 + 1） |

⇒ **不存在 3 s 的常数**：单请求端到端只有 1.38 s（其中 prefill 约 1.24 s）。
⇒ **同一个服务端、同样的 24 条请求，我的多线程客户端 27.82 s，官方 asyncio 客户端 29.08 s**，
**差的 1.26 s 全在客户端侧**。

### 根因：tokenizer manager 在 HTTP 事件循环里同步分词

`sglang/srt/managers/tokenizer_manager.py::_tokenize_texts`：

```python
use_async_tokenizer = (self.async_dynamic_batch_tokenizer is not None and ...)
if use_async_tokenizer: ...            # 默认 enable_dynamic_batch_tokenizer=False
else:
    encoded = self.tokenizer(tokenizer_input, **tokenizer_kwargs)   # ← 同步，在事件循环里
```

`tokenizer_worker_num=1` ⇒ **HTTP server 与 TokenizerManager 同进程**，
所以这行同步调用把 **uvicorn 的事件循环整个堵住**。

本机实测分词成本（纯 CPU，与 GPU 无关）：

```
30720 token 的 prompt：encode 0.097 s/次，decode 0.016 s/次
⇒ 24 条请求串行分词 = 24 × 0.097 = 2.32 s 的事件循环阻塞
```

后果有两条，都直接打在 TTFT 上：

1. **读不动 socket** ⇒ 官方客户端（asyncio 单线程）写 24 × 146 KB 请求体时被阻塞，
   `started = perf_counter()` 记在写之前，于是「写阻塞」整段被算进 TTFT
   ⇒ **官方比探针多 1.26 s**。
2. **发不出首 token** ⇒ 探针 n=24 的第一档是 2.757 s，而 n=1 只要 1.38 s，
   差的 1.38 s ≈ 分词把事件循环占满的那段时间（首个 token 早已算好，只是发不出去）。

⇒ **服务端可改**（规范允许改服务端实现与启动参数）：
- `--enable-dynamic-batch-tokenizer`：分词搬到工作线程，事件循环不再被堵；
- `--tokenizer-worker-num N`：N 个独立分词进程，并行分词（顺带让请求更早到调度器，
  首批能装 2 条 ⇒ 少一个半批）。

### 修正后的 TTFT 模型

```
TTFT_max(C) ≈ 0.23 + C × 1.16 s     （官方脚本口径，1.16 = 一个请求的 prefill 边际成本）
```

对照：基线 2.98 s/请求 ⇒ Cmax 10；优化到 1.16 ⇒ Cmax ≈ 26。
**过 C=25 需要每请求 ≤ 1.10 s（再削 6.4 ms）；过 C=26 需要 ≤ 1.00 s（再削 16 ms）。**

### 探针还澄清了两件事

- **进批顺序 ≠ request_index 顺序**（首个进批的是 idx=6，之后 7,8 / 0,1 …）：
  客户端 24 条并发写 socket，完成顺序本来就是乱的。
- **末尾两批「几乎不干活」**（forward 1.27 s / 0.09 s）在探针里同样复现，
  且 `#cached-token` 恒为 0 ⇒ 不是 radix cache 命中，**机制仍未查清**（留作待查项，
  但它不影响评分口径：官方脚本量到的就是 TTFT_max 本身）。

## 【2026-12-09 22:55】**再纠正**：那 1.26 s 不是客户端阻塞，是**探针自己撞上了 radix cache**

### 探针的 n=24 那一轮，服务器日志第一行是

```
Prefill batch, #new-seq: 1, #new-token: 64, #cached-token: 30656
```

⇒ **探针的第一个请求命中了 radix cache**（30656/30720 token 命中，��算量只剩 64 token）。
原因：探针的 4 次运行（n=1, n=1, n=2, n=24）**用的是同一组 seed**，
所以 n=24 的第一个 prompt 正是前面 n=1 用过的 ⇒ 缓存命中 ⇒ 这一批几乎不干活
⇒ 探针的 TTFT_max 比官方**少了一整个 F(1) ≈ 1.2 s**。

⇒ **「官方比探针慢 1.26 s」是我的探针造出来的假象**（不是客户端被堵）。
逐批对账：官方与探针的**服务端批时间线完全一致**（各批间隔 2.39 s，首批 2.40 s，
末尾 1.26 s / 0.09 s，一模一样）⇒ 客户端计时没问题。

### 顺带证伪：「tokenizer 把 HTTP 事件循环堵住」不是 TTFT 的杠杆

`--enable-dynamic-batch-tokenizer`（分词搬进工作线程）的实测：

| | 官方 C=24 裁剪均值 |
|---|---|
| 默认（分词在事件循环里） | 29.03 s |
| `--enable-dynamic-batch-tokenizer` | **29.05 s（无差别）** |

原因：请求是**逐条**到达调度器的（前 2.3 s 陆续到），但调度器的等待队列会把它们
攒起来，**TTFT_max 由最后一个批决定**，跟前面几条什么时候到无关。
分词串行只会影响「第一批装 1 条还是 2 条」，而 2×F(1) ≈ F(2)（1.24×2 ≈ 2.39），
所以对总分几乎没影响。

### 最终的 TTFT 账（与服务端日志、逐请求 TTFT 三方对账通过）

```
F(1) = 1.24 s   （一条 30720 的 prefill；探针 n=1 端到端 1.38 s）
F(2) = 2.39 s   （两条 30720 同批，M=61440；服务器日志各批间隔 2.39 s）

TTFT_max(C) = 0.1 + F(1) + ⌊(C−1)/2⌋ × F(2) + [C 为偶数则再加一个 F(1)]
   C=24: 0.1 + 1.24 + 11×2.39 + 1.24 = 28.9  （实测裁剪 29.03 ✓）
   C=25: 0.1 + 1.24 + 12×2.39          = 30.0  （实测裁剪 30.19 ✓）
```

⇒ **过 C=25 只需要把 F(2) 再削 ~14 ms（0.6%）**，过 C=26 需要再削 ~120 ms（5%）。
⇒ 接下来的战场回到 kernel：**M=61440 的 prefill 批，逐 kernel 账单**（`scripts/prof_prefill_batch.py`）。

---

## 【2026-12-09 23:52】conv1d tile 补丁**其实从来没生效过**：修好后 C=25 达标（Cmax 24 → 25）

### 根因：守卫写反了轴

`patch_zz_conv1d_tile.py` 的入口守卫是 `x.stride(1) == 1`（「token 轴连续」）。
但生产里 `gdn_backend.py` 传的是 `mixed_qkv.transpose(0, 1)` ⇒ strides = **(1, dim)**，
`stride(1) == dim != 1` ⇒ **守卫恒假，每次都静默回退上游**。profile 里
96.9 ms 全是上游 `_causal_conv1d_fwd_kernel`，`_conv1d_tile_kernel` 一次都没出现。
和 moe_fuse 第一版「改了没人用的符号」是同一类 bug：**monkey-patch 的守卫条件
也必须用生产真实张量的 stride 验证**。

改正：`x.stride(0) == 1`（通道轴连续 = 上游的 is_channel_last）。独立校验
`check_conv1d_tile.py`：dim∈{5120,4096} × lens∈{[30720,30720],[30720],[30720,30719]}
× has_init∈{False,True} 共 12 组，out 与 conv_state **全部逐位一致**（maxdiff=0），
上游 4.073 → tile 3.496 ms（dim=5120，1.16×）、3.242 → 2.798 ms（dim=4096）。

### 运行期自检还差点误杀它：NaN ≠ 不等

首版自检用 `torch.equal(整张 conv_states)`，报 `identical=False`。
原因是**未初始化的 cache 行里有 12288 个 NaN**，而 `torch.equal` 对 NaN 恒判 False
（`torch.equal(t,t_with_nan)` = False，实测确认）。改成只比本批写过的行 + NaN 感知
（`(a==b) | (a.isnan()&b.isnan())`）后 → `conv_state identical=True`。

### 新的 M=61440 账单（2026-12-09 23:49，TP0）

| | 修前（22:52） | 修后（23:49） |
|---|---|---|
| kernel 总时间 | 2418.8 ms | **2398.1 ms** |
| conv1d | 上游 `_causal_conv1d_fwd_kernel` 96.9 ms ×60 | **`_conv1d_tile_kernel` 83.5 ms ×60** |

⇒ −13.4 ms/batch，与微基准预测一致。

### 官方 5 轮裁剪实测（`run_final.sh` C=24..26）

| C | trimmed TTFT_max | 5 轮原始值 | 结论 |
|---|---|---|---|
| 24 | **28.858 s** | 28.875 / 28.851 / 28.790 / 28.884 / 28.848 | ✅ |
| 25 | **29.959 s** | 30.006 / 29.959 / 29.957 / 29.955 / 29.963 | ✅（余量 41 ms） |
| 26 | **31.174 s** | 31.145 / 31.184 / 31.151 / 31.189 / 31.187 | ❌（复测仍 ❌） |

⇒ **Cmax(30K) = 25**（比修前 24 高一档，达标线 25+）。C=25 的 5 轮全部落在
29.955~30.006，**第 1 轮 30.006 已越线**，靠掐头去尾才过 ⇒ 余量偏薄，
再削 ~20 ms/batch 才能让 5 轮全部 <30 s。

### 下一步：silu·mul 与 int8 激活量化融合

每层 cache2 的 bf16 写 251.7 MB + 读 251.7 MB 是纯过路。融合实现（`moe_quant` 组）：
`fused_moe.fuse_silu_and_mul` 不写 cache2，直接出 (int8, scale) 暂存；
紧随其后的 `per_token_quant_int8(cache2)` 按 data_ptr 命中暂存返回。
口径照抄两步（v=bf16(silu_fp32(a)*b_fp32)，absmax 下限 1e-10，nearbyint）。
集成测试 `check_fuse_quant.py`：K∈{256,512,2048} × M∈{64,1031,4096} 全部
q/scale **逐位一致**、dst 确认未被写。预计 −20~24 ms/batch。
