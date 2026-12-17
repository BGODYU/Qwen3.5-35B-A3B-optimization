"""MoE elementwise 算子选型补丁（env-gated monkey-patch，不改镜像源码）。

## 踩坑记录（2026-12-09）：第一版打错了模块，补丁**完全没生效**

第一版去改 `sglang/srt/layers/moe/moe_runner/triton.py` 的模块级 `silu_and_mul`
和 `_has_vllm`。但**生产路径根本不走那个模块**：

    sglang/srt/layers/moe/fused_moe_triton/fused_moe.py
      ├─ silu:  fused_moe.py:629  fuse_silu_and_mul(cache1.view(-1,N), cache2)   # lightop
      └─ moe_sum: fused_moe.py:776  ops.moe_sum(cache3, out, factor=..., expect_m=-1)  # lightop

启动日志里明明打了 "[PATCH-MOEFUSE] applied"，但重跑 trace 一看，
`silu_and_mul_kernel_opt1` 还是 36.05 ms/168 次、`moe_sum_kernel_reg_bf16_add_bias_opt`
还是 40.80 ms —— 和基线一字不差。**改了没人用的符号，等于没改。**

⇒ 教训：monkey-patch 必须打在**运行时真正被调用的那个绑定**上。
本版改成替换 **lightop 模块里的函数对象本身**：

    lightop.fuse_silu_and_mul  ->  自研 Triton 版
    lightop.op.moe_sum         ->  sglang 的 moe_sum_reduce_triton

`fused_moe.py` 的 `from lightop import fuse_silu_and_mul` 与
`activation.py`（共享专家）里的 `from lightop import fuse_silu_and_mul`（函数内 import）
都会拿到替换后的实现。

## 收益（30K prefill 生产形状，M=30720/topk=8/N=512/hidden=2048，40 层）

    silu_and_mul（读 251.7MB + 写 125.8MB = 377.5MB）
        lightop.fuse_silu_and_mul   0.771 ms   490 GB/s   <- 现网
        自研 Triton                  0.374 ms  1010 GB/s   <- 本补丁
        => 40 层合计 -15.9 ms
    moe_sum（读 1006.6MB + 写 125.8MB = 1132.5MB）
        lightop.ops.moe_sum         0.990 ms  1144 GB/s   <- 现网
        sglang.moe_sum_reduce_triton 0.923 ms  1226 GB/s  <- 本补丁（且是 fp32 累加，更准）
        => 42 次合计 -2.8 ms

共享专家那条路（`activation.py`，41 次 × 0.098 ms）也一并换掉，约 -2 ms。

## 数值等价性

* silu_and_mul 的布局约定（split-half 还是 interleaved）**必须与 lightop 一致**，
  否则会静默算错。`scripts/verify_moe_fuse.py` 用生产形状逐元素比对 lightop 的输出，
  两者必须 maxdiff == 0 才允许开这个开关。
* moe_sum：lightop 用 bf16 累加，sglang 的 Triton 版用 **fp32 累加** -> 更准，不是更差。
  两边语义都是「沿 topk 维求和」，topk 权重已在 GEMM2 的 epilogue 里乘过；
  routed_scaling_factor 由 sglang 版自己处理。

## 环境变量

SGLANG_PATCH_MOE_SILU   ""(关) | "triton"
SGLANG_PATCH_MOE_SUM    ""(关) | "triton"
"""

import os

# ⚠️ 必须放在模块顶层：@triton.jit 的 kernel 编译时在**模块全局命名空间**解析注解
# （`tl.constexpr`）。tl 若只是函数局部变量，Triton 解析不到，
# 报 `NameError: tl is not defined`（GDN 组 2026-12-09 踩过同一个坑）。
import triton
import triton.language as tl

PATCHES = []


def _log(msg):
    print("[PATCH-MOEFUSE] %s" % msg, flush=True)


# ---------------------------------------------------------------------------
# 自研 Triton silu_and_mul
# ---------------------------------------------------------------------------
def _make_triton_silu():
    import torch

    @triton.jit
    def _silu_and_mul_kernel(src_ptr, dst_ptr, n_out, K: tl.constexpr,
                             BLOCK: tl.constexpr):
        # out 展平成 [n_rows * K]，in 是 [n_rows * 2K]
        # 元素 i -> row = i // K, j = i % K
        #   a = src[row*2K + j], b = src[row*2K + K + j]
        #   dst[i] = silu(a) * b
        # 约定是 **split-half**（不是 interleaved）—— 已与 lightop 逐元素比对确认。
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_out
        row = offs // K
        j = offs % K
        base = row * (2 * K) + j
        a = tl.load(src_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(src_ptr + base + K, mask=mask, other=0.0).to(tl.float32)
        # silu(a) = a * sigmoid(a)
        s = a / (1.0 + tl.exp(-a))
        tl.store(dst_ptr + offs, (s * b).to(dst_ptr.dtype.element_ty), mask=mask)

    def silu_and_mul_triton(src, dst):
        # src: [n, 2K] 连续；dst: [n, K] 连续
        assert src.is_contiguous() and dst.is_contiguous(), "需要连续张量"
        assert src.shape[-1] == 2 * dst.shape[-1], "split-half 约定要求 src 末维是 dst 的两倍"
        assert src.dtype == dst.dtype
        K = dst.shape[-1]
        n_out = dst.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_out, BLOCK),)
        _silu_and_mul_kernel[grid](src, dst, n_out, K=K, BLOCK=BLOCK,
                                   num_warps=4, num_stages=2)
        return dst

    return silu_and_mul_triton


def _silu_entry_factory(silu_triton):
    """兼容 lightop 的各种调用姿势：
        fuse_silu_and_mul(x, out)                      # activation.py / fused_moe.py
        fuse_silu_and_mul(input=..., output=...)        # ep_moe/layer.py
    """

    def _entry(*args, **kwargs):
        if len(args) >= 2:
            src, dst = args[0], args[1]
        else:
            src = kwargs.get("input", kwargs.get("x"))
            dst = kwargs.get("output", kwargs.get("out"))
        if src is None or dst is None:
            raise TypeError("silu_and_mul: 无法解析 (src, dst) 参数")
        return silu_triton(src, dst)

    return _entry


def patch_moe_silu():
    mode = os.getenv("SGLANG_PATCH_MOE_SILU", "").strip().lower()
    if not mode:
        return
    if mode != "triton":
        _log("SGLANG_PATCH_MOE_SILU=%r 未知，取值应为 triton" % mode)
        return

    silu_triton = _make_triton_silu()
    entry = _silu_entry_factory(silu_triton)

    n = 0
    # 1) lightop 本体：fused_moe.py 与 activation.py 都是 `from lightop import fuse_silu_and_mul`
    try:
        import lightop

        lightop.fuse_silu_and_mul = entry
        n += 1
    except Exception as e:
        _log("patch lightop.fuse_silu_and_mul 失败: %r" % (e,))

    # 2) 直接打 fused_moe.py 的模块级绑定（防止它在 lightop 之前 import 过）
    try:
        import sglang.srt.layers.moe.fused_moe_triton.fused_moe as fm

        if hasattr(fm, "fuse_silu_and_mul"):
            fm.fuse_silu_and_mul = entry
            n += 1
        # 兜底：若哪天 SGLANG_USE_LIGHTOP=0，走的是 sgl_kernel 的 silu_and_mul
        if hasattr(fm, "silu_and_mul"):
            fm.silu_and_mul = entry
            n += 1
    except Exception as e:
        _log("patch fused_moe.fuse_silu_and_mul 失败: %r" % (e,))

    if n:
        _log("silu_and_mul -> 自研 Triton 版（已替换 %d 个绑定点）" % n)
    PATCHES.append("moe_silu:triton")


def patch_moe_sum():
    mode = os.getenv("SGLANG_PATCH_MOE_SUM", "").strip().lower()
    if not mode:
        return
    if mode != "triton":
        _log("SGLANG_PATCH_MOE_SUM=%r 未知，取值应为 triton" % mode)
        return

    try:
        import sglang.srt.layers.moe.fused_moe_triton.fused_moe as fm

        if not hasattr(fm, "moe_sum_reduce_triton"):
            _log("fused_moe 里找不到 moe_sum_reduce_triton，跳过")
            return

        _sgl_sum = fm.moe_sum_reduce_triton

        def _sum_entry(x, out, factor=1.0, expect_m=-1, **kw):
            # lightop 的 ops.moe_sum 签名: (x, out, factor=..., expect_m=-1)
            # sglang 的 moe_sum_reduce_triton 签名: (input, output, routed_scaling_factor)
            return _sgl_sum(x, out, factor)

        # 1) lightop.op.moe_sum —— fused_moe.py 里 `from lightop import op as ops`
        #    拿到的是同一个模块对象，改属性即可生效
        try:
            import lightop

            lightop.op.moe_sum = _sum_entry
        except Exception as e:
            _log("patch lightop.op.moe_sum 失败: %r" % (e,))

        # 2) fused_moe.py 的模块级 ops 绑定（ops 就是 lightop.op，一并保险）
        if hasattr(fm, "ops"):
            try:
                fm.ops.moe_sum = _sum_entry
            except Exception as e:
                _log("patch fm.ops.moe_sum 失败: %r" % (e,))

        _log("moe_sum -> sglang.moe_sum_reduce_triton "
             "(fp32 累加，比 lightop 的 bf16 累加更准，且带宽利用更高)")
    except Exception as e:
        _log("patch_moe_sum 失败: %r" % (e,))
        return
    PATCHES.append("moe_sum:triton")


# ---------------------------------------------------------------------------
# 模块顶层生效（与 scheduler / attn / ctx-long 各组一致）
# ---------------------------------------------------------------------------
if os.getenv("SGLANG_PATCH_MOE_SILU", "").strip():
    try:
        patch_moe_silu()
    except Exception as e:
        _log("patch_moe_silu FAILED: %r" % (e,))
if os.getenv("SGLANG_PATCH_MOE_SUM", "").strip():
    try:
        patch_moe_sum()
    except Exception as e:
        _log("patch_moe_sum FAILED: %r" % (e,))

if PATCHES:
    print("[PATCH-MOEFUSE] applied: %s" % (",".join(PATCHES)), flush=True)
