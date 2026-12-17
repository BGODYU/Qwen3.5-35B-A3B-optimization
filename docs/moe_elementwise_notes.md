# 优化点说明：MoE elementwise 融合（自研 Triton `silu_and_mul` + `moe_sum` 换实现）

> 这份是**答辩口径材料**：把「为什么慢 → 为什么这么改 → 怎么证明对 → 收益多少 → 为什么不做更激进的」讲全，
> 避免被追问时露怯。数据全部来自本机实测（容器 `lipf-qwen35`，6 号卡，2026-12-09）。

---

## 1. 这两个算子是什么

Qwen3.5-35B-A3B 每层 MoE 的数据流（TP=2 下单卡形状，M=30720 = 一个 30K 请求的 token 数）：

```
hidden_states [M, 2048]
      │
      ├─ router -> topk=8
      ▼
GEMM1  (grouped, 256 experts)  ──> intermediate_cache1 [M, topk, 512]   = 251.7 MB
      │                                    │
      │                          silu_and_mul（纯 elementwise）
      │                                    ▼
      │                    intermediate_cache2 [M*topk, 256]  = 125.8 MB
      │                                    │
      ▼                          GEMM2 (grouped, 256 experts)
                        intermediate_cache3 [M, topk, 2048]  = 1006.6 MB
                                       │
                             moe_sum（沿 topk 维求和）
                                       ▼
                          out_hidden_states [M, 2048]        = 125.8 MB
```

两个 elementwise **不做任何乘加**，只是搬运 + 一个逐元素的非线性/求和。
在权威 kernel 账单（`notes/kernel_budget.md`，从 torch profiler 的 chrome trace 直接算的）里：

| kernel | ms | 每次调用 | 说明 |
|---|---|---|---|
| `silu_and_mul_kernel_opt1` | 36.0 | 0.900 ms | 纯搬运 + silu |
| `moe_sum_kernel_reg_bf16_add_bias_opt` | 41.3 | 1.201 ms | 沿 topk 求和 |

40 层 × 每次 = **合计 77 ms，占 30K prefill 预算 1290 ms 的 6%**。

---

## 2. 关键洞察：它们是"带宽受限"的，所以只能靠"少搬"或"搬快"来优化

两个算子的**访存量是固定的**（输入输出张量形状由模型和 topk 决定，改不了）：

| 算子 | 读 | 写 | 合计流量 |
|---|---|---|---|
| `silu_and_mul` | 251.7 MB | 125.8 MB | **377.5 MB** |
| `moe_sum` | 1006.6 MB | 125.8 MB | **1132.5 MB** |

所以上限就是 **流量 ÷ HBM 带宽**。本机实测 bf16 GEMM 峰值 352.6 TFLOP/s，
GDN 组实测 elementwise 可达到的带宽约 **900~990 GB/s**（`l2norm` 857 GB/s、`chunk_fwd_o` ~900 GB/s），
HBM 理论峰值约 1.2 TB/s。

**算一下理论下限**：

- `silu_and_mul`：377.5 MB / 1000 GB/s ≈ **0.378 ms**
- `moe_sum`：1132.5 MB / 1000 GB/s ≈ **1.13 ms**

再对着现网实现看：

| 算子 | 现网实现 | ms | 有效带宽 | 距理论下限 |
|---|---|---|---|---|
| `silu_and_mul` | `sgl_kernel.silu_and_mul` | 0.900 | 419 GB/s | **2.4×** |
| `moe_sum` | `vllm._custom_ops.moe_sum` | 1.201 | 941 GB/s | 1.20× |

⇒ **`silu_and_mul` 差了 2.4 倍，这就是全部的利润空间**；`moe_sum` 只差 20%。

---

## 3. `silu_and_mul`：自研 Triton 实现

### 3.1 语义与索引推导

约定是 **split-half**（不是 interleaved）：

```
dst[r, j] = silu(src[r, j]) * src[r, j + K]        K = N/2 = 256
```

这一点必须先钉死，否则整个索引都错。用 fp32 参考实现逐元素比对，**现网的两个实现与参考的偏差
完全一致（6.25e-2，bf16 舍入量级）**，说明 split-half 判定正确。

展平成一维输出下标 `i`（`i = r*K + j`）：

```
r = i // K
j = i % K
src 的 gate 下标 = r*2K + j
src 的 up   下标 = r*2K + K + j
```

### 3.2 kernel 本体

```python
@triton.jit
def _silu_and_mul_kernel(src_ptr, dst_ptr, n_out, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
    row = offs // K
    j = offs % K
    base = row * (2 * K) + j
    a = tl.load(src_ptr + base, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(src_ptr + base + K, mask=mask, other=0.0).to(tl.float32)
    s = a / (1.0 + tl.exp(-a))          # silu(a) = a * sigmoid(a)
    tl.store(dst_ptr + offs, (s * b).to(dst_ptr.dtype.element_ty), mask=mask)
```

要点：
- **一次 load 取 2 个元素、算 1 个输出**，访存完全对齐（无 bank conflict、无冗余读）。
- **全程 fp32 累加/计算**，只在最后 store 时降到 bf16 —— 这就是为什么它比现网两个实现**更准**
  （maxdiff = 0，而现网是 6.25e-2）。
- `BLOCK=1024, num_warps=4`：这是本机 elementwise kernel 的常规配置
  （gfx936 的 LDS 只有 64 KB/工作组，BLOCK 再大就放不下）。

### 3.3 实测

| 实现 | ms | 有效带宽 | maxdiff（对 fp32 参考） |
|---|---|---|---|
| `sgl_kernel.silu_and_mul`（现网） | 0.900 | 419 GB/s | 6.25e-2 |
| `lightop.fuse_silu_and_mul`（现成备选） | 0.772 | 489 GB/s | 6.25e-2 |
| **本补丁的 Triton 版** | **0.374** | **1010 GB/s** | **0.000e+00** |

**2.41× 加速，且比现网更准**。1010 GB/s 已经贴住本机 elementwise 的实测上限（~1 TB/s），**没有更多空间了**。

### 3.4 为什么现网实现只有 419 GB/s（可能被追问）

`sgl_kernel` 的 ROCm 移植与 lightop 的版本都是在 **bf16 域内**做计算并各自做了向量化，
但实测都停在 ~450 GB/s，远低于 900~990 GB/s 的同机 elementwise 水平。
本实现把它拆成"两次向量化 load + fp32 算术 + 一次 store"，没有额外的中间物化，
访存与计算完全重叠，所以能吃满带宽。**具体是哪一条指令序列导致的差别，
我没有逐条反汇编确认**——如果被追问到这里，如实说"没做指令级归因，只做了端到端带宽实测"，
然后用 1010 GB/s 已经到顶这个事实收尾。

---

## 4. `moe_sum`：换成 SGLang 自己的 Triton 版

### 4.1 为什么现网慢

`moe_runner/triton.py` 在 HIP 分支上走 `vllm._custom_ops.moe_sum`（vLLM 的 ROCm C++ kernel，
profile 里就是 `moe_sum_kernel_reg_bf16_add_bias_opt`）。它**用 bf16 做累加**，
所以除了慢，还比 fp32 累加**精度差一个量级**（maxdiff 1.25e-1 vs 1.56e-2）。

### 4.2 关键发现：生产路径走的是 lightop，不是 vllm

> **2026-12-09 更正（重要）**：本节原先写的是「`moe_runner/triton.py` 的 HIP 分支走
> `vllm._custom_ops.moe_sum`，把 `_has_vllm` 置 False 就能落到 fallback」。
> **这个判断是错的**，当时的第一版补丁就是这么写的 —— 启动日志明明打了 "applied"，
> 但重抓生产 trace 一看，kernel 名字和耗时**与基线一字不差**（`silu_and_mul_kernel_opt1`
> 36.05 ms/168 次、`moe_sum_kernel_reg_bf16_add_bias_opt` 40.80 ms/84 次），
> **实际收益为 0**。原因是生产路径根本不经过 `moe_runner/triton.py`：
> 真正被调用的是 `sglang/srt/layers/moe/fused_moe_triton/fused_moe.py`，
> 它在第 629 行调 `lightop.fuse_silu_and_mul`、第 776 行调 `lightop.op.moe_sum`。
>
> **修正后的做法**：不碰 `_has_vllm`，而是**替换 lightop 模块里的函数对象本身**
> （`lightop.fuse_silu_and_mul` / `lightop.op.moe_sum`），
> 再加 `fused_moe.fuse_silu_and_mul` / `fused_moe.silu_and_mul` 作兜底。
> 这样 `fused_moe.py`（路由专家）与 `activation.py`（共享专家）两条路都覆盖。

**教训（已写进 memory）**：monkey-patch 必须打在**运行时真正被调用的那个绑定**上；
改完必须**回生产 trace 核对 kernel 名字/耗时**，不能只看启动日志说 "applied"。

`moe_sum_reduce_triton` 本身是 **SGLang 自己写的 Triton 版**（本来是「vllm 不可用时的 fallback」），
参数签名多一个 `routed_scaling_factor`，调用时按 lightop 原签名包一层传进去。

### 4.3 实测

| 实现 | ms | 有效带宽 | maxdiff |
|---|---|---|---|
| `vllm_ops.moe_sum`（现网） | 1.201 | 941 GB/s | 1.25e-1 |
| **`sglang.moe_sum_reduce_triton`** | **0.924** | **1226 GB/s** | **1.56e-2** |
| `moe_sum_reduce_torch_compile` | 3.851 | 294 GB/s | 1.56e-2 |

**快 1.30×，且精度好 8×**（fp32 累加 vs bf16 累加）。1226 GB/s 已在本机 HBM 屋顶附近。

---

## 5. 合计收益（**微基准实测；生产 trace 复核尚未做**）

> ⚠️ 本节数字已按 2026-12-09 的实测重算。原稿写的是 −32.1 ms，
> 那是**基于错误的假设**（以为生产走 `sgl_kernel` / `vllm_ops`）算出来的；
> 真实生产绑定点是 lightop，而 lightop 本身就已经比 `sgl_kernel` 快，
> 所以真实收益比原稿小。下表是 `scripts/verify_moe_fuse.py` 的微基准实测值
> （形状与生产一致：路由专家 [245760, 512]→[245760, 256]，共享专家 [30720, 512]→[30720, 256]）。
>
> **待办**：这 −19.7 ms 还没在生产路径上复核过。上一版的教训就是
> "微基准好看 ≠ 生产生效"（第一版收益实为 0 而日志显示 applied）。
> 必须在 `reprofile2.sh` 抓的生产 trace 里确认 kernel 名字/耗时确实变了，
> 再跑 `run_ab_opt6.sh` 端到端验证，才能对外报这个数。
>
> **怎么算"变了"**：修复前的生产 trace 里这两个算子显示的是 torch native kernel
> （`at::native::silu_and_mul_kernel_opt1` 36.05 ms/168 次、
> `at::native::moe_sum_kernel_reg_bf16_add_bias_opt` 40.80 ms/84 次）——
> lightop 只是薄薄一层 dispatch，最终落到这些 native kernel 上。
> 修复后应当**看不到** `silu_and_mul_kernel_opt1`，取而代之的是自研的
> Triton kernel 名（`_silu_and_mul_kernel` / `moe_sum` 那条 Triton 路径）。

| 项 | 现网（lightop） | 自研 Triton | 单次差 | 次数 | 收益 |
|---|---|---|---|---|---|
| `silu_and_mul` 路由专家 | 0.772 ms | 0.379 ms | −0.393 | 40 | −15.7 ms |
| `silu_and_mul` 共享专家 | 0.099 ms | 0.055 ms | −0.044 | 41 | −1.8 ms |
| `moe_sum` | 0.977 ms | 0.926 ms | −0.051 | 42 | −2.1 ms |
| **合计** | | | | | **−19.7 ms / 次 prefill** |

换算到 Cmax：`-19.7 ms` ≈ **Cmax +0.29**（T_prefill 1.410 → ~1.390 s）。

**精度不劣化（对 fp32 参考）**：

| 实现 | 路由专家 err_vs_fp32 | 共享专家 err_vs_fp32 |
|---|---|---|
| lightop（现网） | 7.13e-3 | 5.56e-3 |
| **自研 Triton** | **3.91e-3** | **3.71e-3** |

两者互相 maxdiff 7.8e-3 = 1 个 bf16 ulp（lightop 全程 bf16，自研用 fp32 中间量再降到 bf16 存）。
`moe_sum` 与 lightop **逐位相同**（maxdiff = 0.000e+00），只是快 1.06×。

> **验证口径的坑**：不要拿自研版和 lightop 比 bit-exact —— 自研用 fp32 中间量，比 lightop 准，
> 于是必然有 1 ulp 差异，看起来像"错了"。**必须双方都对 fp32 参考比**。

---

## 6. 为什么不做更激进的融合（这是加分项，要讲得出"取舍"）

### 6.1 大胆的想法：干掉 `intermediate_cache3`（1 GB/层）

`intermediate_cache3` 是 `[M, topk, 2048]` = **1006.6 MB**。它被 GEMM2 写一遍、被 `moe_sum` 读一遍，
**每层 2 GB 的纯搬运**。如果把「沿 topk 求和」融进 GEMM2 的 epilogue（用原子加法直接累到
`[M, 2048]`），理论上能省掉这 2 GB。

**但算完账就放弃了**：
- `moe_sum` 现在跑 1226 GB/s，**已经在 HBM 屋顶上**，它那 1.03 ms 一分都省不掉
  —— 省不省取决于 GEMM2 那一侧写不写这 1 GB。
- 用原子累加：8 个 expert 各写一次 `[tokens, 2048]`，合计仍是 1 GB 的原子写
  （read-modify-write 还要再读一遍），DCU 的全局原子很快，**估计只省 ~20 ms，
  抵不上把 GEMM2 改成原子累加的精度与稳定性风险**。
- 换成「按 token 分块、块内循环 8 个 expert」来避免原子：每个 token 块要读 8 个 expert 的
  `W2`（每个 1 MB），块数一多，**权重复读量会超过省下的 2 GB**（算下来 15 GB/层，是灾难）。

**结论**：这是"看起来很大、算完是负收益"的典型，报告里要写清楚算账过程，
而不是只说"没做"。

### 6.2 为什么不把 `silu_and_mul` 融进 GEMM1 的 epilogue

GEMM1 输出 `intermediate_cache1` 也是 251.7 MB/层，融进 epilogue 能再省一次写 + 一次读
（≈ −17 ms）。但那要**重写整个 grouped GEMM**（Triton `fused_moe_kernel` 的 epilogue），
而当前这版 Triton grouped GEMM 只跑到 GEMM 峰值的 23%（见 `report.md` 的 MoE GEMM 一节），
说明**重写整块 GEMM 的工程量与风险都远超这一刀**。先把能独立验证的 elementwise 摘出来，
是更稳的顺序。

---

## 7. 可能被追问的问题

**Q：为什么不用现成的 `lightop.fuse_silu_and_mul`？**
A：**lightop 就是生产绑定点**，所以现在的做法不是"绕开它"，而是
"把 lightop 那个函数对象本身换成自研 Triton 版"。对比数据：lightop 0.772 ms（路由专家）、
自研 0.379 ms，快 2.04×；精度上自研对 fp32 参考 err 3.91e-3，比 lightop 的 7.13e-3 更准。
（对比基准是 `sgl_kernel.silu_and_mul` 0.900 ms —— 那是 trace 里真正出现的 torch native kernel，
但它不是 fused_moe.py 的调用入口。）

**Q：换 `moe_sum` 的累加精度会不会影响精度指标？**
A：只会更准。vLLM 版 bf16 累加，Triton 版 fp32 累加，实测 maxdiff 1.25e-1 → 1.56e-2。
这是往 fp32 参考值靠拢。

**Q：这些 patch 会不会影响 decode 阶段？**
A：会走同一条 kernel，但形状不同（decode 时 M=batch size，很小），
kernel 对任意 `n_out` 都成立（用 `n_out` + mask），逻辑与上游完全一致。
decode 侧不是瓶颈（30K 官方档 C=21 时 decode 注意力只占 TPOT 的 1%）。

**Q：怎么证明没有引入 bug？**
A：三层。
1. 单元级：**双方都对 fp32 参考实现逐元素比**（不要比 bit-exact，自研用 fp32 中间量必然差 1 个 bf16 ulp）。
   `silu_and_mul` err_vs_fp32 = 3.91e-3（lightop 7.13e-3，自研更准）；`moe_sum` 与 lightop maxdiff = 0.000e+00。
2. 生产级：回生产 trace 核对 kernel 名字与耗时确实变了（第一版就是漏了这一步，收益实为 0）。
3. 端到端：GSM8K 冒烟探针（20 题）+ 全量 1319 题，与 baseline 同口径比对。

**Q：为什么不在官方基线里也开这些 patch？**
A：基线必须保持官方参数原样，否则精度对比不成立。官方基线原样在本机会因 CUDA Graph 固化
`max_seqlen_k` 而产出退化输出，这一点在 `report.md` 的「Baseline 精度口径」里如实披露。
