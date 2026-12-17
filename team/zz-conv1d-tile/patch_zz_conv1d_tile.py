"""GDN causal_conv1d 的 tile 版内核（env-gated monkey-patch，不改镜像源码）。

## 为什么

上游 `causal_conv1d_triton.py::_causal_conv1d_fwd_kernel` 的主循环是**逐 token**的：

    for idx_token in range(segment_len):
        for j in tl.static_range(KERNEL_WIDTH):
            x_ptrs_1d = x_base_1d + idx_token * stride_x_token   # [BLOCK_N]
            matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)

x 是 **[dim, cu_seqlen]（通道在前）**，一个 [BLOCK_N] 向量里相邻元素相隔
`stride_x_dim = cu_seqlen`（30720 token → 61440 字节）。于是一次 load 的
BLOCK_N 个 lane 落在 BLOCK_N 个不同的 32B 扇区上，**每个扇区只用 2 字节**；
store 同理。⇒ 访存指令的有效带宽只有扇区的 1/16。

实测（30K prefill 生产形状，dim=4096）：
    上游 1.618 ms/层，503 MB/层 ⇒ **311 GB/s**（elementwise 屋顶约 1200 GB/s）

## 改法

把 tile 换成 **[BLOCK_N 个通道, BLOCK_M 个 token]**，token 维放在**最后一维**
（Triton 把最后一维分给相邻线程 ⇒ 每个通道的一段 BLOCK_M 个 token 连续，
BLOCK_M=32 时 64 字节 = 2 个满扇区）。conv 的 4 个 tap 用 4 张偏移 1 个 token 的
tile 做（同一批扇区，L1 命中）。

覆盖范围：**只处理 prefill 场景**（每条序列长度 >= KERNEL_WIDTH-1）。
- chunk 0 走逐 token 的标量路径（要处理 has_initial_state 的前 3 个 token），
  这段只占 1/(seqlen/BLOCK_M) 的量，效率无关紧要；
- 其余 chunk 走 tile 路径；
- conv_state 的更新（存序列最后 KERNEL_WIDTH-1 个 token）照上游语义做。

短序列（decode / verify 的单 token）走**原函数**，不受影响。

## 加载顺序的注意点

本文件放在 `team/zz-conv1d-tile/`，是为了在 `team/*/patch_*.py` 的**字典序**里
排在最后（sglang_patched.py 的 load_group_patches 按路径排序加载）。
这样它替换掉的是 **GDN 组已经 patch 过的** `gdn_backend.causal_conv1d_fn`
（GDN 组改的是 launch 参数，我们改的是 kernel 本身，两者不冲突）。

## 踩坑记录（2026-12-09）：这个补丁**从来没在生产里跑过**

第一版的守卫写的是 `x.stride(1) == 1`（「token 轴连续」）。但 gdn_backend 传进来的是
`mixed_qkv.transpose(0, 1)`，strides 是 **(1, dim)** ⇒ `stride(1) == dim != 1`，
守卫恒假，**每次都静默回退上游**。profile 里 96.9 ms 全是上游
`_causal_conv1d_fwd_kernel`，自研 kernel 一次都没出现——和 moe_fuse 第一版
「改了没人用的符号」是同一类 bug。

改正为 `x.stride(0) == 1`（通道轴连续，即上游的 is_channel_last），并加运行期自检
`SGLANG_CONV1D_TILE_SELFCHECK=1`：第一次生产调用时用上游重算一遍，逐位比对 out 与
本批写过的 conv_state 行；不一致就**永久回退**（恢复 conv_state 后重算）。
注意自检里不能用 `torch.equal` 比整张 conv_states：未初始化行含 NaN，
`torch.equal` 对 NaN 恒判 False（误报过一次）。

实测（生产 C=25，官方 5 轮裁剪）：TTFT_max 30.19 s → **29.96 s**（余量 41 ms）。

## 环境变量

    SGLANG_PATCH_GROUPS=zz_conv1d_tile   # 由启动器加载本文件
    SGLANG_PATCH_CONV1D_TILE=0            # 置 0 则不替换（回退）
    SGLANG_CONV1D_TILE_BLOCK_N / _BLOCK_M / _WARPS / _STAGES   # 选型（见 bench_conv1d_tile.py）
"""

import os

import torch
import triton
import triton.language as tl

_ENABLED = os.getenv("SGLANG_PATCH_CONV1D_TILE", "1") == "1"
_BN = int(os.getenv("SGLANG_CONV1D_TILE_BLOCK_N", "256"))
_BM = int(os.getenv("SGLANG_CONV1D_TILE_BLOCK_M", "32"))
_W = int(os.getenv("SGLANG_CONV1D_TILE_WARPS", "4"))
_S = int(os.getenv("SGLANG_CONV1D_TILE_STAGES", "1"))


def _log(msg):
    print("[PATCH:conv1d-tile] %s" % msg, flush=True)


@triton.jit
def _conv1d_tile_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    o_ptr,
    conv_states_ptr,
    cache_indices_ptr,
    has_initial_states_ptr,
    query_start_loc_ptr,
    dim,
    cu_seqlen,
    pad_slot_id,
    stride_x_dim,
    stride_x_token,
    stride_w_dim,
    stride_w_width,
    stride_o_dim,
    stride_o_token,
    stride_cs_seq,
    stride_cs_dim,
    stride_cs_tok,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """GDN causal_conv1d 的 tile 版（自研）。

    grid = (n_seq, n_token_chunk, n_dim_block)

    ## 生产里的张量布局（关键）

    gdn_backend 里是 `mixed_qkv.transpose(0, 1)`，所以传进来的 x 是
    **[dim, cu_seqlen] 的转置视图**：stride_x_dim = 1（**通道轴连续**）、
    stride_x_token = dim（token 轴间隔 dim*2 字节）。
    ⇒ 一个 [BLOCK_N] 的通道向量是**连续**的，上游的 load 是完全合并的。

    ## 上游真正的浪费在哪：4× 读放大

    上游主循环是逐 token × 逐 tap 的：

        for idx_token in range(segment_len):
            for j in tl.static_range(KERNEL_WIDTH):
                matrix_x = tl.load(x_base_1d + idx_token * stride_x_token)   # [BLOCK_N]

    每个 tap 读的是**不同 token** 的通道块（相隔 dim*2 = 8192 B ⇒ 不在同一条
    cache line 上），所以同一个 token 的 512 B 会被 4 个 tap 各读一次
    ⇒ **读放大 4×**。读 503 MB 实际搬了 ~2 GB。

    ## 改法

    把 tile 变成 **[BLOCK_M 个 token, BLOCK_N 个通道]**，**通道轴放在最后一维**
    （Triton 把最后一维分给相邻线程 ⇒ 合并访存），4 个 tap 各取一张偏移 1 个
    token 的 tile。这 4 张 tile 的并集只有 BLOCK_M+3 个 token ⇒
    **同一个 token 的数据只从 DRAM 搬一次，其余 3 次命中 L1**
    ⇒ 读放大从 4× 降到 ~1.1×。

    ## 为什么要 token 维这一层 grid

    只按 (seq, dim_block) 开 grid 的话，30K prefill 下只有 2 × (dim/BLOCK_N)
    个 program（几十到几百个），撑不起 80 CU 的并发度。拆成 token chunk 后
    program 数 ≈ 2 × 960 × (dim/BLOCK_N) ≈ 十万量级。

    ## 数值口径

    上游是 acc(fp32) 逐 tap `+= (bf16 * bf16)` ⇒ 乘积在 bf16 上舍入、累加在
    fp32 上。自研版保持同样口径（权重/激活不转 fp32），才能逐位一致。
    """
    idx_seq = tl.program_id(0)
    idx_chunk = tl.program_id(1)
    idx_dblk = tl.program_id(2)

    seq_start = tl.load(query_start_loc_ptr + idx_seq)
    seq_end = tl.load(query_start_loc_ptr + idx_seq + 1)
    seqlen = seq_end - seq_start
    if seqlen <= 0:
        return

    if IS_CONTINUOUS_BATCHING:
        cb = tl.load(cache_indices_ptr + idx_seq).to(tl.int64)
        if cb == pad_slot_id:
            return
    else:
        cb = idx_seq.to(tl.int64)

    t0 = idx_chunk * BLOCK_M
    n = tl.minimum(BLOCK_M, seqlen - t0)
    if n <= 0:
        return

    chans = idx_dblk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_c = chans < dim

    # 权重（per-channel）：保持原 dtype（bf16）⇒ 乘积和上游一样在 bf16 上舍入
    w0 = tl.load(w_ptr + chans * stride_w_dim, mask=mask_c, other=0.0)
    w1 = tl.load(w_ptr + chans * stride_w_dim + 1 * stride_w_width, mask=mask_c, other=0.0)
    w2 = tl.load(w_ptr + chans * stride_w_dim + 2 * stride_w_width, mask=mask_c, other=0.0)
    w3 = tl.load(w_ptr + chans * stride_w_dim + 3 * stride_w_width, mask=mask_c, other=0.0)

    bias = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + chans, mask=mask_c, other=0.0).to(tl.float32)

    x_off = x_ptr + seq_start * stride_x_token
    o_off = o_ptr + seq_start * stride_o_token
    cs_base = conv_states_ptr + cb * stride_cs_seq + chans * stride_cs_dim

    if idx_chunk == 0:
        # ---- chunk 0：逐 token 标量路径（处理 has_initial_state 的前几个 token）----
        has_init = tl.load(has_initial_states_ptr + idx_seq).to(tl.int1)
        p2 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
        p1 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
        p0 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
        if has_init:
            p2 = tl.load(cs_base + 2 * stride_cs_tok, mask=mask_c, other=0.0)
            p1 = tl.load(cs_base + 1 * stride_cs_tok, mask=mask_c, other=0.0)
            p0 = tl.load(cs_base + 0 * stride_cs_tok, mask=mask_c, other=0.0)

        for t in range(0, n):
            xv = tl.load(x_off + t * stride_x_token + chans * stride_x_dim, mask=mask_c, other=0.0)
            acc = (bias + (p0 * w0).to(tl.float32) + (p1 * w1).to(tl.float32)
                   + (p2 * w2).to(tl.float32) + (xv * w3).to(tl.float32))
            if SILU_ACTIVATION:
                acc = acc / (1 + tl.exp(-acc))
            tl.store(o_off + t * stride_o_token + chans * stride_o_dim,
                     acc.to(o_ptr.dtype.element_ty), mask=mask_c)
            p0 = p1
            p1 = p2
            p2 = xv

        # ---- 更新 conv_state（与上游同口径：由 chunk 0 写，初值也由 chunk 0 读）----
        # 上游是「chunk 0 读初值 → chunk 0 写新值」；若改由最后一个 chunk 写，
        # 会和 chunk 0 的读形成跨 program 竞争。
        if HAS_CACHE:
            for k in tl.static_range(KERNEL_WIDTH - 1):
                idx_tok = seqlen - (KERNEL_WIDTH - 1) + k
                if idx_tok >= 0:
                    v = tl.load(x_off + idx_tok * stride_x_token + chans * stride_x_dim,
                                mask=mask_c, other=0.0)
                    tl.store(cs_base + k * stride_cs_tok,
                             v.to(conv_states_ptr.dtype.element_ty), mask=mask_c)
    else:
        # ---- chunk >= 1：tile 路径（[token, channel]，通道在最后一维）----
        toks = tl.arange(0, BLOCK_M)
        mask_x = (toks < n)[:, None] & mask_c[None, :]
        x0 = tl.load(
            x_off + (t0 - 3 + 0 + toks[:, None]) * stride_x_token
            + chans[None, :] * stride_x_dim, mask=mask_x, other=0.0)
        x1 = tl.load(
            x_off + (t0 - 3 + 1 + toks[:, None]) * stride_x_token
            + chans[None, :] * stride_x_dim, mask=mask_x, other=0.0)
        x2 = tl.load(
            x_off + (t0 - 3 + 2 + toks[:, None]) * stride_x_token
            + chans[None, :] * stride_x_dim, mask=mask_x, other=0.0)
        x3 = tl.load(
            x_off + (t0 - 3 + 3 + toks[:, None]) * stride_x_token
            + chans[None, :] * stride_x_dim, mask=mask_x, other=0.0)
        acc = (bias[None, :]
               + (w0[None, :] * x0).to(tl.float32)
               + (w1[None, :] * x1).to(tl.float32)
               + (w2[None, :] * x2).to(tl.float32)
               + (w3[None, :] * x3).to(tl.float32))
        if SILU_ACTIVATION:
            acc = acc / (1 + tl.exp(-acc))
        tl.store(o_off + (t0 + toks[:, None]) * stride_o_token
                 + chans[None, :] * stride_o_dim,
                 acc.to(o_ptr.dtype.element_ty), mask=mask_x)


_ZERO_FLAG = {}
_CHECKED = {"done": False, "bad": False}
_SELFCHECK = os.getenv("SGLANG_CONV1D_TILE_SELFCHECK", "0") == "1"


def main():
    if not _ENABLED:
        _log("SGLANG_PATCH_CONV1D_TILE=0，跳过")
        return

    from sglang.srt.layers.attention.linear import gdn_backend as gb
    from sglang.srt.layers.attention.mamba.causal_conv1d_triton import PAD_SLOT_ID

    orig = gb.causal_conv1d_fn

    def causal_conv1d_fn(
        x, weight, bias=None, conv_states=None, query_start_loc=None,
        seq_lens_cpu=None, cache_indices=None, has_initial_state=None,
        activation="silu", pad_slot_id=PAD_SLOT_ID, validate_data=False, **kwargs
    ):
        # 只在「长序列 prefill」时用 tile kernel，其余一律回退原函数
        ok = (
            x is not None
            and x.dim() == 2
            and weight.shape[0] == x.shape[0]
            # 上游文档：x 是 (dim, cu_seqlen)；gdn_backend 传进来的是
            # mixed_qkv.transpose(0, 1) ⇒ strides = (1, dim) ⇒ **通道轴连续**
            # （上游 is_channel_last 分支）。注意不是 stride(1)==1 —— 那会永远
            # 落回原函数（历史 bug：补丁从未在生产里跑过）。
            and x.stride(0) == 1
            and query_start_loc is not None
            and seq_lens_cpu is not None
            and len(seq_lens_cpu) > 0
            and min(seq_lens_cpu) >= 4
            and conv_states is not None
            and weight.shape[1] == 4
        )
        if not ok:
            return orig(x, weight, bias, conv_states, query_start_loc, seq_lens_cpu,
                        cache_indices, has_initial_state, activation, pad_slot_id,
                        validate_data, **kwargs)

        if isinstance(activation, bool) and activation:
            activation = "silu"
        dim, cu = x.shape
        out = torch.empty_like(x)
        nseq = len(seq_lens_cpu)
        if has_initial_state is None:
            key = ("hif", nseq, x.device)
            if key not in _ZERO_FLAG:
                _ZERO_FLAG[key] = torch.zeros(nseq, device=x.device, dtype=torch.int32)
            has_init = _ZERO_FLAG[key]
        else:
            has_init = has_initial_state

        if cache_indices is None:
            cache_idx = torch.arange(nseq, device=x.device, dtype=torch.int32)
        else:
            cache_idx = cache_indices

        cs_snapshot = None
        if _SELFCHECK and not _CHECKED["done"]:
            cs_snapshot = conv_states.clone()

        max_seq = max(seq_lens_cpu)
        n_chunks = triton.cdiv(max_seq, _BM)
        _conv1d_tile_kernel[(nseq, n_chunks, triton.cdiv(dim, _BN))](
            x, weight, bias if bias is not None else x, out,
            conv_states, cache_idx, has_init, query_start_loc,
            dim, conv_states.size(0) if conv_states is not None else 0,
            pad_slot_id if pad_slot_id is not None else -1,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            conv_states.stride(0) if conv_states is not None else 0,
            conv_states.stride(1) if conv_states is not None else 0,
            conv_states.stride(2) if conv_states is not None else 0,
            HAS_BIAS=bias is not None,
            KERNEL_WIDTH=4,
            SILU_ACTIVATION=activation in ("silu", "swish"),
            HAS_CACHE=conv_states is not None,
            IS_CONTINUOUS_BATCHING=cache_indices is not None,
            BLOCK_N=_BN,
            BLOCK_M=_BM,
            num_warps=_W,
            num_stages=_S,
        )

        if _SELFCHECK and not _CHECKED["bad"] and not _CHECKED["done"]:
            try:
                _cap = torch.cuda.is_current_stream_capturing()
            except Exception:
                _cap = False
            if _cap:  # 捕获期间不能 device→host 同步
                return out
            _CHECKED["done"] = True
            ref_cs = cs_snapshot.clone()
            ref = orig(x, weight, bias, ref_cs, query_start_loc, seq_lens_cpu,
                       cache_indices, has_initial_state, activation, pad_slot_id,
                       False, **kwargs)
            same_out = torch.equal(ref, out)
            # 只比本批真正写过的 cache 行。整张 conv_states 里有大量未初始化行，
            # 其中若含 NaN，torch.equal 会判 False（NaN != NaN）—— 误报。
            idx = torch.unique(cache_idx.long())
            idx = idx[idx >= 0]
            a, b = ref_cs[idx], conv_states[idx]
            same_cs = bool(torch.all((a == b) | (a.isnan() & b.isnan())).item())
            n_nan = int(torch.isnan(conv_states).sum().item())
            _log("selfcheck: out bit-identical=%s (maxdiff=%g)  conv_state identical=%s"
                 "  (batch_lines=%d nan_in_all=%d nseq=%d qsl=%d lens_min/max=%d/%d)"
                 % (same_out, (ref.float() - out.float()).abs().max().item(), same_cs,
                    idx.numel(), n_nan, nseq, query_start_loc.numel() - 1,
                    min(seq_lens_cpu), max(seq_lens_cpu)))
            if not (same_out and same_cs):
                _CHECKED["bad"] = True
                _log("!! 自检不通过，永久回退上游内核（本批已恢复 conv_state 后重算）")
                conv_states.copy_(cs_snapshot)
                return orig(x, weight, bias, conv_states, query_start_loc, seq_lens_cpu,
                            cache_indices, has_initial_state, activation, pad_slot_id,
                            validate_data, **kwargs)
        elif _CHECKED["bad"]:
            return orig(x, weight, bias, conv_states, query_start_loc, seq_lens_cpu,
                        cache_indices, has_initial_state, activation, pad_slot_id,
                        validate_data, **kwargs)
        return out

    gb.causal_conv1d_fn = causal_conv1d_fn
    _log("gdn_backend.causal_conv1d_fn -> tile 版 (BLOCK_N=%d BLOCK_M=%d w=%d s=%d)"
         % (_BN, _BM, _W, _S))


main()
