"""int8 MoE 路径的激活量化 kernel 替换（env-gated monkey-patch，不改镜像源码）。

## 换的是什么

`sglang/srt/layers/moe/fused_moe_triton/fused_moe_triton_kernels.py` 顶部：

    from lmslim.layers.gemm.int8_utils import per_token_quant_int8

`invoke_fused_moe_kernel` 里（int8 w8a8 分支）：

    elif use_int8_w8a8:
        assert B_scale is not None
        if block_shape is None:
            assert per_channel_quant
            A, A_scale = per_token_quant_int8(A)     # <- 每个 GEMM 前都跑一遍

lmslim 的实现是 **一行一个 program**：

    row_id = tl.program_id(0)
    x = tl.load(x_ptr + row_id*stride_x + cols, mask=cols<N)   # cols = 0..BLOCK-1
    grid = (M,)

生产形状下：
    GEMM1 的 A = [30720, 2048]    -> 30720 个 program
    GEMM2 的 A = [245760, 256]    -> 245760 个 program，每个 **1 warp** 只读 512 B

第二个尤其糟：24.5 万个只干 512 B 的 block，调度开销压倒访存本身。

## 实测（30K prefill 生产形状，40 层）

    A 的形状            原版 lmslim        本补丁            倍数
    [30720, 2048]      0.225 ms 840 GB/s  0.145 ms 1299 GB/s  1.55x
    [245760, 256]      0.776 ms 245 GB/s  0.151 ms 1254 GB/s  5.13x

    每层两次量化 => 40 层合计省 28 ms/prefill。

## 改法

一个 program 处理 ROWS 行 × 整行（2D tile），
A **只读一遍**：absmax 和量化值都在寄存器里算。

选型规则（来自 bench_quant_fast.py 的扫描）：
    ROWS   = max(1, 2048 // next_pow2(N))     每个 program 约 2048 个元素
    warps  = clamp(ROWS*BLOCK_N // 1024, 1, 8)
实测 N=2048 -> ROWS=1/w2 最优，N=256 -> ROWS=8/w2 最优。

## 数值等价

和原版**逐元素完全一致**（torch.equal 校验通过）：
absmax 用同样的 fp32 公式 `max(|x|)` 下限 1e-10、scale = absmax/127、
量化用 `nearbyint(x * (127/absmax))`，取整函数和原版一致（libdevice.nearbyint）。
所以精度不受影响，int8 推理结果与打补丁前逐位相同。

## 开关

    SGLANG_PATCH_GROUPS=moe_quant      # 由启动器加载本文件
    SGLANG_PATCH_MOE_QUANT=0            # 置 0 则不替换（保留原版）
"""

import os

# ⚠️ tl 必须在模块顶层：@triton.jit 在装饰期用模块全局命名空间解析注解
# （GDN 组 2026-12-09 踩过 "NameError: tl is not defined"）。
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_ENABLED = os.getenv("SGLANG_PATCH_MOE_QUANT", "1") == "1"


def _log(msg):
    print("[PATCH:moe-quant] %s" % msg, flush=True)


@triton.jit
def _per_token_quant_int8_tile(
    x_ptr,
    xq_ptr,
    s_ptr,
    stride_x,
    stride_xq,
    M,
    N,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """一次处理 ROWS 行；A 只读一遍，absmax 与量化都在寄存器里做。"""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_N)
    rmask = rows < M
    mask = rmask[:, None] & (cols[None, :] < N)

    x = tl.load(
        x_ptr + rows[:, None] * stride_x + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    xq = libdevice.nearbyint(x * (127.0 / absmax)[:, None])
    xq = tl.where(mask, xq, 0.0).to(tl.int8)
    tl.store(xq_ptr + rows[:, None] * stride_xq + cols[None, :], xq, mask=mask)
    tl.store(s_ptr + rows, absmax / 127.0, mask=rmask)


def fast_per_token_quant_int8(x):
    """与 lmslim.per_token_quant_int8 同签名同语义（数值逐位一致）。"""
    M = x.numel() // x.shape[-1]
    N = x.shape[-1]
    x_q = torch.empty_like(x, device=x.device, dtype=torch.int8)
    scales = torch.empty(
        x.shape[:-1] + (1,), device=x.device, dtype=torch.float32
    )
    BLOCK_N = triton.next_power_of_2(N)
    ROWS = max(1, 2048 // BLOCK_N)
    warps = max(1, min(8, (ROWS * BLOCK_N) // 1024))
    _per_token_quant_int8_tile[(triton.cdiv(M, ROWS),)](
        x,
        x_q,
        scales,
        x.stride(-2),
        x_q.stride(-2),
        M,
        N,
        ROWS=ROWS,
        BLOCK_N=BLOCK_N,
        num_warps=warps,
        num_stages=1,
    )
    return x_q, scales


_STATE = {"checked": False, "ok": True, "orig": None}

# ---------------------------------------------------------------------------
# silu·mul 与 int8 激活量化融合（GEMM2 的 A）
#
# 现状（每层）：_silu_and_mul_kernel 写 cache2(bf16) → _per_token_quant_int8_tile
# 再读一遍 cache2 算 absmax/量化。中间那 251.7 MB/层的写+读纯属过路。
#
# 融合做法：fused_moe.py:629 的 fuse_silu_and_mul 不再写 cache2，而是直接从
# cache1(bf16) 算出 int8 量化结果 + scale 暂存；紧随其后的
# per_token_quant_int8(cache2) 命中暂存直接返回。
#
# 数值口径（必须与两步逐位一致）：
#   v = bf16( silu_fp32(a) * b_fp32 )            # 先舍入到 bf16（原路径写的就是 bf16）
#   absmax = max(|v|, 1e-10);  scale = absmax/127
#   q = nearbyint(v * 127/absmax)  -> int8
# 首次调用用**合成小张量**与两步路径逐位比对，不一致就永久关掉融合（不改 dst 语义）。
# ---------------------------------------------------------------------------
_FUSE_ENABLED = os.getenv("SGLANG_PATCH_MOE_FUSE_QUANT", "1") == "1"
_FUSE = {"checked": False, "ok": False, "stash": None}


@triton.jit
def _silu_quant_kernel(
    src_ptr,      # [M, 2K] 连续（gateup 输出）
    q_ptr,        # [M, K] int8
    s_ptr,        # [M] fp32
    M,
    K,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_N)
    rmask = rows < M
    mask = rmask[:, None] & (cols[None, :] < K)

    base = rows[:, None] * (2 * K)
    a = tl.load(src_ptr + base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    b = tl.load(src_ptr + base + K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    v = (a / (1.0 + tl.exp(-a)) * b).to(src_ptr.dtype.element_ty).to(tl.float32)

    absmax = tl.maximum(tl.max(tl.abs(v), axis=1), 1e-10)
    xq = libdevice.nearbyint(v * (127.0 / absmax)[:, None])
    xq = tl.where(mask, xq, 0.0).to(tl.int8)
    tl.store(q_ptr + rows[:, None] * K + cols[None, :], xq, mask=mask)
    tl.store(s_ptr + rows, absmax / 127.0, mask=rmask)


def _silu_quant(src, K, out_dtype=torch.float32):
    M = src.shape[0]
    q = torch.empty((M, K), device=src.device, dtype=torch.int8)
    s = torch.empty((M,), device=src.device, dtype=out_dtype)
    BLOCK_N = triton.next_power_of_2(K)
    ROWS = max(1, 2048 // BLOCK_N)
    warps = max(1, min(8, (ROWS * BLOCK_N) // 1024))
    _silu_quant_kernel[(triton.cdiv(M, ROWS),)](
        src, q, s, M, K, ROWS=ROWS, BLOCK_N=BLOCK_N, num_warps=warps, num_stages=1
    )
    return q, s


def _two_step(src, K, silu_fn):
    """参考实现：走现有的 silu 内核 + 自研量化内核。"""
    M = src.shape[0]
    tmp = torch.empty((M, K), device=src.device, dtype=src.dtype)
    silu_fn(src, tmp)
    return fast_per_token_quant_int8(tmp)


def _validate_fused(src, silu_fn):
    K = src.shape[1] // 2
    q0, s0 = _two_step(src, K, silu_fn)
    q1, s1 = _silu_quant(src, K, out_dtype=torch.float32)
    ok = torch.equal(q0, q1) and torch.equal(s0.view(-1), s1)
    _FUSE["ok"] = ok
    _log("silu·quant 融合自检：%s（src %s -> K=%d）"
         % ("通过" if ok else "不通过 -> 永久关闭融合", tuple(src.shape), K))
    return ok


def _fused_silu_entry(prev):
    """替换 fused_moe.py 模块级的 fuse_silu_and_mul（只影响 routed expert 那一处）。"""

    def _entry(*args, **kwargs):
        if len(args) >= 2:
            src, dst = args[0], args[1]
        else:
            src = kwargs.get("input", kwargs.get("x"))
            dst = kwargs.get("output", kwargs.get("out"))
        flat = src.view(-1, src.shape[-1])
        K = flat.shape[1] // 2
        try:
            key = dst.data_ptr()
        except Exception:  # FakeTensor / 追踪期：直接走原路径
            return prev(src, dst)
        if not (_FUSE_ENABLED and flat.is_contiguous() and dst is not None):
            return prev(src, dst)

        if not _FUSE["checked"]:
            # CUDA graph 捕获期间不能做 device→host 同步（torch.equal 会报错）。
            # 捕获那一次走两步路径（数值相同），捕获结束后再自检。
            try:
                _cap = torch.cuda.is_current_stream_capturing()
            except Exception:
                _cap = True
            if _cap:
                return prev(src, dst)
            _FUSE["checked"] = True
            try:
                probe = torch.randn(64, 2 * K, device=flat.device, dtype=flat.dtype) / 4
                _validate_fused(probe, prev)
            except Exception as e:
                _FUSE["ok"] = False
                _log("silu·quant 融合自检异常 %r -> 永久关闭融合" % (e,))
        if not _FUSE["ok"]:
            return prev(src, dst)

        q, s = _silu_quant(flat, K)
        _FUSE["stash"] = (key, q, s)
        return dst

    return _entry


def _install_fusion():
    if not _FUSE_ENABLED:
        _log("SGLANG_PATCH_MOE_FUSE_QUANT=0，不融合 silu+quant")
        return
    try:
        import sglang.srt.layers.moe.fused_moe_triton.fused_moe as fm

        prev = fm.fuse_silu_and_mul
        fm.fuse_silu_and_mul = _fused_silu_entry(prev)
        _log("fused_moe.fuse_silu_and_mul -> silu·mul·int8-quant 融合版（首次调用合成张量自检）")
    except Exception as e:
        _log("安装 silu·quant 融合失败: %r" % (e,))


def _patched(x):
    """第一次调用时做等价性自检；不通过就永久回退原版。"""
    if _FUSE_ENABLED and _FUSE["stash"] is not None:
        ptr, q, s = _FUSE["stash"]
        _FUSE["stash"] = None
        try:
            same = (x.data_ptr() == ptr and x.shape[0] == q.shape[0]
                    and x.shape[-1] == q.shape[-1])
        except Exception:  # FakeTensor（torch.compile 追踪）没有 data_ptr
            same = False
        if same:
            return q, s.view(-1, 1)
    if not _STATE["checked"]:
        # CUDA graph 捕获期间不能做 torch.equal（会 device→host 同步，捕获中非法）。
        # 这种情况直接用新版（warmup 一般在捕获之前，自检早就在那里做完了）。
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if capturing:
            return fast_per_token_quant_int8(x)
        _STATE["checked"] = True
        try:
            q0, s0 = _STATE["orig"](x)
            q1, s1 = fast_per_token_quant_int8(x)
            ok = torch.equal(q0, q1) and torch.equal(s0, s1)
            _STATE["ok"] = ok
            _log(
                "等价性自检 %s：%s"
                % (tuple(x.shape), "通过" if ok else "不通过 -> 回退原版")
            )
        except Exception as e:
            _STATE["ok"] = False
            _log("等价性自检异常 %r -> 回退原版" % (e,))
    if not _STATE["ok"]:
        return _STATE["orig"](x)
    return fast_per_token_quant_int8(x)


def main():
    if not _ENABLED:
        _log("SGLANG_PATCH_MOE_QUANT=0，跳过")
        return

    import sglang.srt.layers.moe.fused_moe_triton.fused_moe_triton_kernels as K
    from lmslim.layers.gemm.int8_utils import per_token_quant_int8 as orig

    _STATE["orig"] = orig
    K.per_token_quant_int8 = _patched
    _log("fused_moe_triton_kernels.per_token_quant_int8 -> 自研 2D tile 版（首次调用时自检）")
    _install_fusion()


main()
