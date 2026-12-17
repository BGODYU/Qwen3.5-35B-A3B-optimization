#!/usr/bin/python3
"""GDN（gated delta net / 线性注意力）算子级优化 —— env-gated monkey-patch。

被 sglang_patched.py 导入使用（不要直接改 sglang_patched.py，由主脑合并）。

设计原则（和 patch_attn_max_len / patch_prefill_attn_varlen 一致）：
  * 只 monkey-patch，不改容器镜像里的 site-packages 源码；
  * 补丁在模块顶层生效（sglang 用 spawn 起 scheduler 子进程，子进程会重新 import，
    顶层代码在子进程里同样执行）；
  * 每个子补丁独立 env 开关，默认全关，出问题可以逐项关掉回退。

环境变量
  SGLANG_PATCH_GDN=1              总开关（=cfg mem gating 全部打开）
  SGLANG_PATCH_GDN_CFG=1          kernel launch 参数调优（chunk 系列 7 个 kernel + conv1d + gated norm）
  SGLANG_PATCH_GDN_MEM=1          显存峰值优化（及时释放中间量 + o 与 v_new 原地复用）
  SGLANG_PATCH_GDN_GATING=1       fused_gdn_gating 换 flat-grid 实现（61440 CTA -> 数百 CTA）
  SGLANG_PATCH_GDN_CONFIG=<json>  可选的 launch 参数覆盖（覆盖内置默认值）
  SGLANG_PATCH_GDN_O_ALIAS=0      关掉 o/v_new 原地复用（回退用）

被 patch 的对象：
  * fla/chunk.py 模块命名空间里的 7 个名字
    （chunk.py 在 import 时就把它们绑成了局部引用，改子模块属性不够，必须改 chunk 模块）
  * gdn_backend 模块里的 causal_conv1d_fn / fused_gdn_gating
  （gated RMSNorm 不 patch：上游已到 875 GB/s roofline，实测无可优化空间）
"""

import json
import os

# ⚠️ 必须放在**模块顶层**：@triton.jit 定义的 kernel 在编译时会在**函数所属模块的全局命名空间**
# 里解析注解（`tl.constexpr`）。若 tl 只是某个函数的局部变量，Triton 解析注解时拿不到，
# 报 `NameError: tl is not defined`，服务在起服务的 warmup 前向里直接挂掉。
# （2026-12-09 实测踩到：原文件把 import triton.language as tl 写在 patch_gdn_gating() 内部。）
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# 内置默认配置：DCU(BW1000, 80 CU, 64KB LDS, wavefront=64) 上实测最优（见 REPORT.md）。
# 未列出的 key 用上游默认值。
# ---------------------------------------------------------------------------
DEFAULT_CFG = {
    # fla/chunk_delta_h.py::chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    #   上游: BV=32, num_warps=4, num_stages=2
    #   实测: 上游就是最优（扫了 BV∈{16,32,64} × warps∈{4,8,16} × stages∈{2,3,4}，
    #         BV=32/w=4/s=2 最好，其余都更慢）—— 见 REPORT.md §3.3
    "fwd_h": {"BV": 32, "num_warps": 4, "num_stages": 2},
    # fla/chunk_o.py::chunk_fwd_kernel_o   上游: BK=128, BV=64, warps=4, stages=2
    #   实测最优: BK=128, BV=128, warps=4, stages=2   1.099 -> 0.966 ms
    "chunk_o": {"BK": 128, "BV": 128, "num_warps": 4, "num_stages": 2},
    # fla/chunk_scaled_dot_kkt.py   上游: BK=64, warps=8, stages=3
    #   实测最优: BK=128, warps=4, stages=2            0.315 -> 0.280 ms
    "kkt": {"BK": 128, "num_warps": 4, "num_stages": 2},
    # fla/wy_fast.py::recompute_w_u_fwd_kernel   上游: BK=64, BV=64, warps=4, stages=3
    #   实测最优: BK=128, BV=64, warps=8, stages=3    0.641 -> 0.625 ms
    "wu": {"BK": 128, "BV": 64, "num_warps": 8, "num_stages": 3},
    # fla/solve_tril.py   上游: 16x16 warps=1/stages=4, 64x64 merge warps=4/stages=3
    #   实测: 扫出来的组合反而更慢（0.502 vs 0.487），保持上游不变
    "tril": {"w1": 1, "s1": 4, "w2": 4, "s2": 3},
    # fla/cumsum.py::chunk_local_cumsum_scalar_kernel   上游: warps=8, stages=3
    #   实测最优: warps=1, stages=2                     0.059 -> 0.031 ms
    "cumsum": {"num_warps": 1, "num_stages": 2},
    # fla/l2norm.py::l2norm_fwd_kernel   上游: BT=16, warps=8, stages=3
    "l2norm": {"BT": 16, "num_warps": 8, "num_stages": 3},
    # mamba/causal_conv1d_triton.py::_causal_conv1d_fwd_kernel
    #   上游: BLOCK_M=8, BLOCK_N=256, num_stages=2, num_warps 走默认(4)
    "conv1d": {"BLOCK_M": 8, "BLOCK_N": 256, "num_warps": 4, "num_stages": 2},
    # fla/fused_gdn_gating.py   上游: BLK_HEADS=8, num_warps=1（每 CTA 只算 8 个元素）
    #   换成 flat grid: BLK=512, warps=4, stages=1      0.198 -> 0.013 ms
    "gating": {"BLK": 512, "num_warps": 4, "num_stages": 1},
}


def _load_cfg():
    cfg = json.loads(json.dumps(DEFAULT_CFG))
    path = os.getenv("SGLANG_PATCH_GDN_CONFIG", "").strip()
    if not path:
        return cfg
    try:
        with open(path) as f:
            user = json.load(f)
        for k, v in user.items():
            if k in cfg and isinstance(v, dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        print("[PATCH] gdn config loaded from %s" % path, flush=True)
    except Exception as e:
        print("[PATCH] gdn config load failed: %s: %s" % (type(e).__name__, e), flush=True)
    return cfg


# ---------------------------------------------------------------------------
# 1) kernel launch 参数调优
# ---------------------------------------------------------------------------
def patch_gdn_kernel_cfg():
    import torch
    import triton

    import sglang.srt.layers.attention.fla.chunk as fc
    from sglang.srt.layers.attention.fla.chunk_delta_h import (
        CHUNK_SIZE,
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
    )
    from sglang.srt.layers.attention.fla.chunk_o import chunk_fwd_kernel_o
    from sglang.srt.layers.attention.fla.chunk_scaled_dot_kkt import (
        chunk_scaled_dot_kkt_fwd_kernel,
    )
    from sglang.srt.layers.attention.fla.cumsum import chunk_local_cumsum_scalar_kernel
    from sglang.srt.layers.attention.fla.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )
    from sglang.srt.layers.attention.fla.l2norm import l2norm_fwd_kernel
    from sglang.srt.layers.attention.fla.solve_tril import (
        merge_16x16_to_32x32_inverse_kernel,
        merge_16x16_to_64x64_inverse_kernel,
        solve_tril_16x16_kernel,
    )
    from sglang.srt.layers.attention.fla.wy_fast import recompute_w_u_fwd_kernel

    cfg = _load_cfg()
    c_h, c_o, c_kkt = cfg["fwd_h"], cfg["chunk_o"], cfg["kkt"]
    c_wu, c_tr, c_cs, c_l2 = cfg["wu"], cfg["tril"], cfg["cumsum"], cfg["l2norm"]

    # ---------------- chunk_gated_delta_rule_fwd_h ----------------
    def patched_fwd_h(
        k, w, u, g=None, gk=None, initial_state=None, initial_state_indices=None,
        save_new_value=True, cu_seqlens=None,
    ):
        B, T, Hg, K, V = *k.shape, u.shape[-1]
        H = u.shape[-2]
        BT = CHUNK_SIZE
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
            if cu_seqlens is not None else None
        )
        if cu_seqlens is None:
            N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
        else:
            N, NT, chunk_offsets = (
                len(cu_seqlens) - 1,
                len(chunk_indices),
                prepare_chunk_offsets(cu_seqlens, BT),
            )
        assert K <= 256, "current kernel does not support head dimension larger than 256."

        h = k.new_empty(B, NT, H, V, K)
        v_new = torch.empty_like(u) if save_new_value else None

        def grid(meta):
            return (triton.cdiv(V, meta["BV"]), N * H)

        chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
            k=k, v=u, w=w, v_new=v_new, g=g, gk=gk, h=h,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens, chunk_offsets=chunk_offsets, T=T,
            H=H, Hg=Hg, K=K, V=V, BT=BT, BV=c_h["BV"],
            USE_G=g is not None, USE_GK=gk is not None,
            USE_INITIAL_STATE=initial_state is not None,
            INPLACE_UPDATE=True, SAVE_NEW_VALUE=v_new is not None,
            IS_VARLEN=cu_seqlens is not None,
            num_warps=c_h["num_warps"], num_stages=c_h["num_stages"],
        )
        return h, v_new

    # ---------------- chunk_fwd_o ----------------
    def patched_chunk_o(
        q, k, v, h, g=None, scale=None, cu_seqlens=None, chunk_size: int = 64
    ):
        B, T, Hg, K, V = *q.shape, v.shape[-1]
        H = v.shape[-2]
        BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
        )
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        if scale is None:
            scale = k.shape[-1] ** -0.5

        # o 可以和 v 原地复用：kernel 里每个 program 先把 v 的自己那块读进寄存器
        # (b_v = tl.load(p_v)) 再写回同一块 (tl.store(p_o, ...))，读写的是同一片
        # [BT, BV]，不会互相踩。
        o = v if (_O_ALIAS and v is not None) else torch.empty_like(v)

        def grid(meta):
            return (triton.cdiv(V, meta["BV"]), NT, B * H)

        chunk_fwd_kernel_o[grid](
            q, k, v, h, g, o, cu_seqlens, chunk_indices, scale,
            T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, BK=c_o["BK"], BV=c_o["BV"],
            USE_G=g is not None, IS_VARLEN=cu_seqlens is not None,
            num_warps=c_o["num_warps"], num_stages=c_o["num_stages"],
        )
        return o

    # ---------------- chunk_scaled_dot_kkt_fwd ----------------
    def patched_kkt(
        k, beta, g_cumsum=None, cu_seqlens=None, chunk_size: int = 64,
        output_dtype=torch.float32,
    ):
        B, T, Hg, K = k.shape
        H = beta.shape[-1]
        BT = chunk_size
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
        )
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        A = torch.empty(B, T, H, BT, device=k.device, dtype=output_dtype)
        chunk_scaled_dot_kkt_fwd_kernel[(NT, B * H)](
            k=k, beta=beta, g_cumsum=g_cumsum, A=A,
            cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
            T=T, H=H, Hg=Hg, K=K, BT=BT, BK=c_kkt["BK"],
            IS_VARLEN=cu_seqlens is not None, USE_G=g_cumsum is not None,
            num_warps=c_kkt["num_warps"], num_stages=c_kkt["num_stages"],
        )
        return A

    # ---------------- recompute_w_u_fwd ----------------
    def patched_wu(k, v, beta, g_cumsum, A, cu_seqlens):
        B, T, Hg, K, V = *k.shape, v.shape[-1]
        H = v.shape[-2]
        BT = A.shape[-1]
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
        )
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        u = torch.empty_like(v)
        w = k.new_empty(B, T, H, K)
        recompute_w_u_fwd_kernel[(NT, B * H)](
            k=k, v=v, beta=beta, w=w, u=u, A=A, g=g_cumsum,
            cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, T=T,
            H=H, Hg=Hg, K=K, V=V, BT=BT, BK=c_wu["BK"], BV=c_wu["BV"],
            IS_VARLEN=cu_seqlens is not None,
            num_warps=c_wu["num_warps"], num_stages=c_wu["num_stages"],
        )
        return w, u

    # ---------------- solve_tril ----------------
    def patched_tril(A, cu_seqlens=None, output_dtype=torch.float):
        assert A.shape[-1] in [16, 32, 64]
        B, T, H, BT = A.shape
        Ad = torch.empty(
            B, T, H, 16, device=A.device, dtype=torch.float if BT != 16 else output_dtype
        )
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, 16) if cu_seqlens is not None else None
        )
        NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, 16)
        solve_tril_16x16_kernel[NT, B * H](
            A=A, Ad=Ad, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
            T=T, H=H, BT=BT, IS_VARLEN=cu_seqlens is not None,
            num_warps=c_tr["w1"], num_stages=c_tr["s1"],
        )
        if BT == 16:
            return Ad
        Ai = torch.empty(B, T, H, BT, device=A.device, dtype=output_dtype)
        merge_fn = (
            merge_16x16_to_32x32_inverse_kernel
            if BT == 32 else merge_16x16_to_64x64_inverse_kernel
        )
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
        )
        NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)
        merge_fn[NT, B * H](
            A=A, Ad=Ad, Ai=Ai, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
            T=T, H=H, BT=BT, IS_VARLEN=cu_seqlens is not None,
            num_warps=c_tr["w2"], num_stages=c_tr["s2"],
        )
        return Ai

    # ---------------- chunk_local_cumsum（标量路径） ----------------
    def patched_cumsum(
        g, chunk_size: int, reverse: bool = False, scale: float = None,
        cu_seqlens=None, head_first: bool = False, output_dtype=torch.float, **kwargs
    ):
        if head_first or len(g.shape) != 3:
            return _ORIG_CUMSUM(
                g=g, chunk_size=chunk_size, reverse=reverse, scale=scale,
                cu_seqlens=cu_seqlens, head_first=head_first, output_dtype=output_dtype,
            )
        g = g.contiguous()
        B, T, H = g.shape
        BT = chunk_size
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
        )
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        out = torch.empty_like(g, dtype=output_dtype or g.dtype)
        chunk_local_cumsum_scalar_kernel[(NT, B * H)](
            s=g, o=out, scale=scale, cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices, T=T, B=B, H=H, BT=BT,
            HEAD_FIRST=head_first, REVERSE=reverse, HAS_SCALE=scale is not None,
            IS_VARLEN=cu_seqlens is not None,
            num_warps=c_cs["num_warps"], num_stages=c_cs["num_stages"],
        )
        return out

    # ---------------- l2norm_fwd ----------------
    def patched_l2norm(x, eps: float = 1e-6, output_dtype=None):
        x_shape_og = x.shape
        x = x.reshape(-1, x.shape[-1])
        if x.stride(-1) != 1:
            x = x.contiguous()
        y = torch.empty_like(x) if output_dtype is None else torch.empty_like(
            x, dtype=output_dtype
        )
        T, D = x.shape[0], x.shape[-1]
        MAX_FUSED_SIZE = 65536 // x.element_size()
        BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
        if D > BD:
            raise RuntimeError("This layer doesn't support feature dim >= 64KB.")
        if D <= 512:
            NB = triton.cdiv(T, 2048)

            def grid(meta):
                return (triton.cdiv(T, meta["BT"]),)

            l2norm_fwd_kernel[grid](
                x, y, eps, NB=NB, T=T, D=D, BD=BD, BT=c_l2["BT"],
                num_warps=c_l2["num_warps"], num_stages=c_l2["num_stages"],
            )
        else:
            return _ORIG_L2NORM(x, eps=eps, output_dtype=output_dtype)
        return y.view(x_shape_og)

    _ORIG_CUMSUM = fc.chunk_local_cumsum
    _ORIG_L2NORM = fc.l2norm_fwd
    global _O_ALIAS
    # SUPPRESS_LEVEL>=3 时 v_new 会被返回给调用方，此时不能原地复用
    try:
        from sglang.srt.layers.attention.fla.utils import SUPPRESS_LEVEL

        _suppress = SUPPRESS_LEVEL
    except Exception:
        _suppress = 0
    _O_ALIAS = (
        os.getenv("SGLANG_PATCH_GDN_O_ALIAS", "1") == "1" and _suppress < 3
    )
    if _suppress >= 3:
        print("[PATCH] gdn o-alias disabled (SUPPRESS_LEVEL=%d)" % _suppress, flush=True)

    fc.chunk_gated_delta_rule_fwd_h = patched_fwd_h
    fc.chunk_fwd_o = patched_chunk_o
    fc.chunk_scaled_dot_kkt_fwd = patched_kkt
    fc.recompute_w_u_fwd = patched_wu
    fc.solve_tril = patched_tril
    fc.chunk_local_cumsum = patched_cumsum
    fc.l2norm_fwd = patched_l2norm

    # ------------- conv1d（gdn_backend 里的 causal_conv1d_fn） -------------
    _patch_conv1d(cfg["conv1d"])
    # NOTE: gated RMSNorm（fla/layernorm_gated.py）不 patch ——
    # 实测上游配置（ROWS_PER_BLOCK=4, num_warps=1）已经是 875 GB/s 的带宽屋顶，
    # 扫出来的组合（RPB=8/warps=2）反而略慢（0.431 vs 0.428 ms）。

    print("[PATCH] gdn kernel cfg applied: %s" % (cfg,), flush=True)


def _patch_conv1d(ccfg):
    import torch
    import triton

    from sglang.srt.layers.attention.linear import gdn_backend as gb
    from sglang.srt.layers.attention.mamba.causal_conv1d_triton import (
        PAD_SLOT_ID,
        _causal_conv1d_fwd_kernel,
    )

    def causal_conv1d_fn(
        x, weight, bias=None, conv_states=None, query_start_loc=None,
        seq_lens_cpu=None, cache_indices=None, has_initial_state=None,
        activation="silu", pad_slot_id=PAD_SLOT_ID, validate_data=False, **kwargs
    ):
        if isinstance(activation, bool) and activation:
            activation = "silu"
        out = torch.empty_like(x)
        dim, cu_seqlen = x.shape
        _, width = weight.shape
        np2_statelen = triton.next_power_of_2(width - 1)
        num_cache_lines = conv_states.size(0) if conv_states is not None else 0
        max_seq_len = max(seq_lens_cpu) if seq_lens_cpu else cu_seqlen

        def grid(META):
            return (
                len(seq_lens_cpu) if seq_lens_cpu else 1,
                (max_seq_len + META["BLOCK_M"] - 1) // META["BLOCK_M"],
                triton.cdiv(dim, META["BLOCK_N"]),
            )

        _causal_conv1d_fwd_kernel[grid](
            x, weight, bias, conv_states, cache_indices, has_initial_state,
            query_start_loc, out,
            dim, cu_seqlen, num_cache_lines,
            0, x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            (conv_states.stride(0) if conv_states is not None else 0),
            (conv_states.stride(1) if conv_states is not None else 0),
            (conv_states.stride(2) if conv_states is not None else 0),
            0, out.stride(0), out.stride(1),
            pad_slot_id,
            HAS_BIAS=bias is not None, KERNEL_WIDTH=width,
            SILU_ACTIVATION=activation in ["silu", "swish"],
            HAS_INITIAL_STATES=has_initial_state is not None,
            HAS_CACHE=conv_states is not None,
            IS_CONTINUOUS_BATCHING=cache_indices is not None,
            USE_PAD_SLOT=pad_slot_id is not None,
            NP2_STATELEN=np2_statelen,
            BLOCK_M=ccfg["BLOCK_M"], BLOCK_N=ccfg["BLOCK_N"],
            num_warps=ccfg["num_warps"], num_stages=ccfg["num_stages"],
        )
        return out

    gb.causal_conv1d_fn = causal_conv1d_fn


# ---------------------------------------------------------------------------
# 2) 显存峰值优化
# ---------------------------------------------------------------------------
def patch_gdn_mem():
    """降低 GDN prefill 的激活显存峰值（及时释放中间量）。

    上游 fla/chunk.py::chunk_gated_delta_rule_fwd 把 A / w / u / h / v_new 全当局部
    变量持有到函数返回，峰值时这些 ~T 大小的张量同时活着。这里显式 del：
      * A（solve_tril 的输出）只在 recompute_w_u 里用一次
      * w / u 只被 chunk_gated_delta_rule_fwd_h 消费
    另外 chunk_fwd_o 的输出 o 与 v_new 原地复用（见 patch_gdn_kernel_cfg 里的 _O_ALIAS）。
    """
    import torch

    import sglang.srt.layers.attention.fla.chunk as fc

    def patched_fwd(
        q, k, v, g, beta, scale, initial_state, initial_state_indices, cu_seqlens=None
    ):
        g = fc.chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu_seqlens)
        A = fc.chunk_scaled_dot_kkt_fwd(
            k=k, beta=beta, g_cumsum=g, cu_seqlens=cu_seqlens,
            output_dtype=torch.float32,
        )
        A = fc.solve_tril(A=A, cu_seqlens=cu_seqlens, output_dtype=k.dtype)
        w, u = fc.recompute_w_u_fwd(
            k=k, v=v, beta=beta, A=A, g_cumsum=g, cu_seqlens=cu_seqlens
        )
        del A                      # 只在 recompute_w_u 用过
        h, v_new = fc.chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=g, initial_state=initial_state,
            initial_state_indices=initial_state_indices, cu_seqlens=cu_seqlens,
        )
        del w, u                   # 只被 fwd_h 消费
        o = fc.chunk_fwd_o(
            q=q, k=k, v=v_new, h=h, g=g, scale=scale, cu_seqlens=cu_seqlens
        )
        return g, o, None, None, h, None

    fc.chunk_gated_delta_rule_fwd = patched_fwd
    print("[PATCH] gdn mem (early free) applied", flush=True)


# ---------------------------------------------------------------------------
# 3) fused_gdn_gating：上游每 CTA 只处理 8 个元素 -> flat grid
# ---------------------------------------------------------------------------
def patch_gdn_gating():
    """fla/fused_gdn_gating.py 的 grid 是 (T, 1, cdiv(H,8))，T=30720 时就是
    61440 个 CTA，每个 CTA 用 1 个 wave 只算 8 个元素 —— 纯 launch bound。
    改成 flat grid（一次 BLK 个元素）后 CTA 数降到几百。"""
    import torch

    from sglang.srt.layers.attention.linear import gdn_backend as gb

    cfg = _load_cfg()["gating"]
    BLK = cfg["BLK"]

    @triton.jit
    def _flat_gating_kernel(g, beta_output, A_log, a, b, dt_bias, n_elem,
                            NUM_HEADS: tl.constexpr, BLK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLK + tl.arange(0, BLK)
        mask = offs < n_elem
        h = offs % NUM_HEADS
        blk_A_log = tl.load(A_log + h, mask=mask, other=0.0)
        blk_a = tl.load(a + offs, mask=mask, other=0.0)
        blk_b = tl.load(b + offs, mask=mask, other=0.0)
        blk_bias = tl.load(dt_bias + h, mask=mask, other=0.0)
        x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
        softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
        tl.store(g + offs, blk_g.to(g.dtype.element_ty), mask=mask)
        tl.store(
            beta_output + offs,
            tl.sigmoid(blk_b.to(tl.float32)).to(beta_output.dtype.element_ty),
            mask=mask,
        )

    def fused_gdn_gating(A_log, a, b, dt_bias, beta: float = 1.0, threshold: float = 20.0):
        # 上游: a=[batch, num_heads] -> g/beta 是 [1, batch, num_heads]
        batch, num_heads = a.shape
        n_elem = a.numel()
        g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
        bo = torch.empty(1, batch, num_heads, dtype=torch.float32, device=b.device)
        _flat_gating_kernel[(triton.cdiv(n_elem, BLK),)](
            g.view(-1), bo.view(-1), A_log, a.reshape(-1), b.reshape(-1), dt_bias,
            n_elem, NUM_HEADS=num_heads, BLK=BLK,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        )
        return g, bo

    gb.fused_gdn_gating = fused_gdn_gating
    print("[PATCH] gdn fused_gdn_gating (flat grid) applied", flush=True)


# ---------------------------------------------------------------------------
_O_ALIAS = True


def apply_gdn_patches():
    """主脑在 sglang_patched.py 里调用这个（或逐项调用上面的 patch_*）。"""
    mode = os.getenv("SGLANG_PATCH_GDN", "").strip().lower()
    enabled = set()
    if mode in ("1", "all", "on", "true"):
        enabled = {"cfg", "mem", "gating"}
    elif mode:
        enabled = {x for x in mode.replace(",", " ").split() if x}
    if os.getenv("SGLANG_PATCH_GDN_CFG", "") == "1":
        enabled.add("cfg")
    if os.getenv("SGLANG_PATCH_GDN_MEM", "") == "1":
        enabled.add("mem")
    if os.getenv("SGLANG_PATCH_GDN_GATING", "") == "1":
        enabled.add("gating")

    if "cfg" in enabled:
        patch_gdn_kernel_cfg()
    if "mem" in enabled:
        patch_gdn_mem()
    if "gating" in enabled:
        patch_gdn_gating()
    print("[PATCH] gdn enabled parts: %s" % (sorted(enabled),), flush=True)
    return enabled


if __name__ == "__main__":
    # 单独跑一下，确认补丁能干净地装上（不需要 GPU）
    import sys as _sys

    _sys.argv = [_sys.argv[0]]
    apply_gdn_patches()
    print("[PATCH] gdn patch module OK")
else:
    # 被 sglang_patched.py 的 load_group_patches() 按 group 白名单 import 时，
    # 也必须自己生效 —— 否则「group loaded: gdn」只代表文件被 import 了，
    # 补丁一件都没装上（2026-12-09 实测踩过：日志里只有 group loaded，没有
    # "gdn enabled parts"）。
    # 各子项仍由 SGLANG_PATCH_GDN / _CFG / _MEM / _GATING 控制，默认全关。
    apply_gdn_patches()
