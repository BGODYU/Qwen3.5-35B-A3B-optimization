# 临界路径模型：Cmax 由「单请求 prefill 耗时」决定

主脑整理，2026-12-08。用于判断各小组优化项的性价比。

## 1. 官方判据与实测对应

达标条件：`trimmed(TTFT_max) < 30s` 且 `trimmed(TPS_min) > 15`，5 轮掐头去尾，全部请求成功。

30K 档优化版实测（官方脚本原样，起点并发 12 步长 1）：

| C | TTFT_max (trimmed) | TPS_min (trimmed) | 通过 |
|---|---|---|---|
| 19 | 27.094 s | 26.198 | ✓ |
| 20 | 28.518 s | 25.530 | ✓ |
| **21** | **29.990 s** | **23.861** | **✓ = Cmax** |
| 22 | 31.409 s | 23.260 | ✗（5 轮复测确认仍失败） |

**C=21 时 TTFT 只差 0.01 s 就越线，而 TPS_min 还有 1.6 倍余量 —— 绑定约束是 TTFT。**

## 2. TTFT 为什么会随并发线性增长

基线 `--chunked-prefill-size -1` 关掉了分块 prefill：一个 30K 请求的 prefill 是一个不可分割的整体，
调度器一次 forward 只处理一个请求的 prefill。于是第 N 个请求要等前 N-1 个 prefill 全部做完：

```
TTFT_max(C) ≈ C × T_prefill        （T_prefill = 单请求 30K prefill 的 GPU 时间）
```

实测校验：基线 T_prefill ≈ 2.98 s（TTFT 随 C 线性 ≈2.98s×C）；优化版 T_prefill ≈ 1.43 s，
C=21 → 21 × 1.43 ≈ 30.0 s，与实测 29.99 s 吻合。

**推论（最重要的杠杆关系）：**

```
Cmax ≈ 30 s / T_prefill
```

| 目标 Cmax | 需要 T_prefill | 相对当前 1.43 s 的削减 |
|---|---|---|
| 25 | ≤ 1.20 s | −16% |
| 30 | ≤ 1.00 s | −30% |
| 40 | ≤ 0.75 s | −48% |

每削掉 100 ms 的 prefill 时间 ≈ Cmax +0.7。官方评分表：11-16 → 10-20 分，16-20 → 20-35 分，
20-25 → 35-50 分，25+ → 50 分。**从 21 推到 25 就是 +15 分。**

## 3. 优化后的 prefill kernel 预算（TP0 视角，合计 ~1340 ms）

| 组件 | 耗时 | 占比 | 负责小组 |
|---|---|---|---|
| Triton fused-MoE（GEMM1+GEMM2，调优后） | ~381 ms | 28% | moe-prefill |
| lightop align / silu / moe_sum（elementwise） | ~150 ms | 11% | moe-prefill |
| prefill 注意力（非 paged bf16 varlen） | ~223 ms | 17% | attn-kernel |
| GDN chunk 系列（30 层） | ~250 ms | 19% | gdn-kernel |
| NCCL AllReduce（TP=2） | ~127 ms | 9% | scheduler |
| hipBLAS GEMM（QKV/O/in_proj/共享专家） | ~160 ms | 12% | moe-prefill |
| 其它 elementwise | ~50 ms | 4% | — |

对账：合计 ≈1340 ms，实测 C=1 TTFT = 1.60 s（含调度与采样开销）。

## 4. MoE 的 FLOP 账（用于判断还有多少空间）

每层每次 prefill（M=30720，topk=8 → 245760 行）：
- GEMM1：`[245760, 2048] × [2048, 512]` = 2×245760×2048×512 = **515.4 GFLOP**
- GEMM2：`[245760, 256] × [256, 2048]` = 2×245760×256×2048 = **257.7 GFLOP**
- 合计 **773 GFLOP / 层**，40 层 = **30.9 TFLOP / 次 30K prefill**

校验（与实测吻合，说明账没错）：默认配置 30.83 ms/层 → GEMM1≈20 TFLOPS、GEMM2≈43 TFLOPS
→ 25.8+6.0 = 31.8 ms ✓。调优后 9.53 ms/层 → **有效 81 TFLOPS**。

**结论：MoE 已经从 25 TFLOPS 拉到 81 TFLOPS，剩下的空间是有限的（大概 1.2~1.5×，
不是 3×）。真正的剩余大头在注意力(223ms) / GDN(250ms) / AllReduce(127ms)。**

## 5.1 口径约定：输入长度（2026-12-08 裁定）

官方规范正文写「30k、60k、128k」，但**规范 2.2.1 的示例命令原文是 `--input-lengths 30720`**，
即 "30k" = 30×1024。而官方脚本 argparse 的默认值是 `[30_000, 60_000, 128_000]`（十进制），两者冲突。

**裁定：以规范示例命令为准，三档统一采用 K=1024 约定。**

| 档位 | token 数 | 依据 |
|---|---|---|
| 30k | 30720 | 规范示例命令；且与已有全部 30K 数据（基线 Cmax=10、优化版 Cmax=21）同口径 |
| 60k | 61440 | 同上 |
| 128k | 131072 | 同上（模型 text_config.max_position_embeddings = 262144，长度无上限问题） |

评分以 30K 档为主（规范 3.1 第 3 条「优先看 30K 并发」），60k/128k 为支撑档位。
稳健性：60K 档额外测一个 60000 token 对照点、128K 档测 128000，用来说明 Cmax 对 ≤3% 的口径差异不敏感。

官方示例命令的完整参数（`bench_sweep.sh` 已显式写死，不靠 argparse 默认值）：
`--output-length 1000 --rounds 5 --ttft-limit 30 --tps-limit 15 --temperature 0 --timeout 1800 --ignore-eos`，
`--input-lengths` 是 nargs="+"，一次调用可同时跑多档。

## 6. 明确否决的路线

- **权重 fp8 量化（W8A8）**：理论上能把 MoE GEMM 时间砍半（+380 ms → Cmax +4），
  但 GSM8K 门槛是 93%，而本机无投机解码基线全量实测 **93.93%（余量仅 0.93 pp）**。
  35B MoE 做 fp8 通常掉 1~3 pp，**必然翻车**。除非能证明掉 <0.5 pp，否则不做。
- **改官方基准脚本参数 / 改模型 / 改数据集 / 改硬件 / 改镜像**：规范明令禁止。
- **只调启停参数就交差**：模块评分把 Triton/TileLang 重写算子、融合算子、源码解读、算子数量列为加分项。

## 6. 允许的偏离（规范允许「改服务端实现与启动参数」）

- 改服务端实现（本项目的全部算子补丁走 env-gated monkey-patch，不改镜像）
- 改启动参数（`--chunked-prefill-size`、`--max-prefill-tokens`、投机解码参数等）—— 需在报告里逐条标注偏离及实测影响
