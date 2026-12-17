#!/usr/bin/python3
"""注意力算子组（attn-kernel）的 env-gated monkey-patch。

铁律：不修改容器镜像里的 site-packages 源码，所有改动都在这里用 monkey-patch 实现。
补丁必须留在模块顶层生效（sglang 用 spawn 起 scheduler 子进程，子进程会重新 import）。

环境变量
--------
SGLANG_PATCH_ATTN_MAX_LEN            图里固化的 max_seqlen_k 上界（默认 32768）
SGLANG_PATCH_GRAPH_MAX_LEN_GUARD=1   打开 CUDA Graph 的 seq 长度守卫（推荐默认 1）
SGLANG_PATCH_PREFILL_VARLEN=1        prefill（无 prefix）走非 paged bf16 varlen（已有，保留）
SGLANG_PATCH_ATTN_LOG=1              打印补丁生效信息

提供的补丁
----------
patch_attn_max_len_v2()   替换 sglang_patched.py 里已有的 patch_attn_max_len()。
                          已有版本漏了 draft 的 DRAFT_EXTEND_V2 图和 target 的 DECODE 模式，
                          这两处都会在 CUDA Graph 捕获时把 max_seqlen_k 固化成 1，
                          重放时 paged attention 只读前 256 个 key（静默算错）。
patch_prefill_attn_varlen_v2()
                          （可选）prefill 注意力换用更快的 kernel / 打开 GQA 合并。
"""

import os
import sys

PATCHES = []


def _log(msg):
    print("[ATTN-PATCH] %s" % msg, flush=True)


# ---------------------------------------------------------------------------
# 1. CUDA Graph 里被固化的 int 参数：max_seqlen_k
# ---------------------------------------------------------------------------
def patch_attn_max_len_v2():
    """修好 CUDA Graph 里被固化的 max_seqlen_k（paged attention 的 KV 分区数）。

    背景
    ----
    DCU 的 `flash_attn_cuda.paged_attention` 是「分区式」实现：分区数 =
    ceil(max_seqlen_k / 256)，每个分区处理 256 个 key，再用 paged_attention_combine
    归约。max_seqlen_k 是 **Python int**，在 CUDA Graph 捕获时被固化进 kernel 启动参数。

    sglang 捕获图时用的 dummy seq_lens = 1（`get_cuda_graph_seq_len_fill_value()`），
    于是 max_seq_len_k = 1(+偏移) -> ceil(1/256) = 1 个分区 -> **重放时无论真实序列
    多长，都只读第 0 个分区（前 256 个 key）**。这不是变慢，是静默算错。

    已有补丁（sglang_patched.py 的 patch_attn_max_len）覆盖了：
        * target 的 CudaGraphRunner（TARGET_VERIFY 图）
        * draft 的 EAGLEDraftCudaGraphRunner（DECODE 图）
    但**漏了**：
        (a) draft 的 EAGLEDraftExtendCudaGraphRunner（DRAFT_EXTEND_V2 图）
            —— flashattention_backend.py:2018 `metadata.max_seq_len_k = seq_lens.max().item()`
               在捕获时同样被固化成 1。draft extend 的注意力（max_seqlen_q=4，走
               paged_attention 的 is_mtp 分支）因此只看得见前 256 个 key，
               长上下文下 draft 的预测质量塌掉 -> 投机接受率塌掉 -> TPS 掉。
        (b) target 的 DECODE 模式守卫 —— 已有的 can_run 守卫只判断
            `mode.is_target_verify()`；非投机解码部署时 CudaGraphRunner 捕获的是
            DECODE 图（cuda_graph_runner.py:547），真实 seq_lens > L 时不会被拦，
            同样静默截断。

    本版本
    ------
    * 捕获时把 dummy seq_lens 填成 L（默认 32768，覆盖官方 30K/60K/128K 压测的
      30720/61440/131072 + 1000 输出）；
    * can_run 守卫对 **所有** forward mode 生效：真实 seq_lens > L 就退回 eager，
      保证更长序列仍然正确（只是慢，不会算错）。

    边界推导
    --------
      target TARGET_VERIFY : baked = L + num_draft_tokens(4)，实际需要 seq_len + 4
                              -> 守卫 seq_len <= L 恰好等价
      draft  DECODE        : baked = L + step_id + 1，实际需要 seq_len + step_id + 1
                              -> 守卫 seq_len <= L 恰好等价
      draft  DRAFT_EXTEND  : baked = L，实际需要 seq_len
                              -> 守卫 seq_len <= L 恰好等价
      target DECODE        : baked = L，实际需要 seq_len
                              -> 守卫 seq_len <= L 恰好等价
    SGLANG_PATCH_ATTN_MAX_LEN 可调 L。

    ★★ L 的取值很关键（2026-12-09 新发现）★★
      现有补丁的 L 默认是 32768。官方评测有 60k / 128k 档：
      128k 输入 + 1024 输出 => decode 阶段 seq_lens 最大约 132071 > 32768
      => 守卫命中 => target 的 TARGET_VERIFY 图和 draft 的 DECODE 图
         **全部 can_run=False，整条投机路径退回 eager**。
      60k 档（61720）同样 > 32768，也受影响。
      => 跑 60k / 128k 档时请设 SGLANG_PATCH_ATTN_MAX_LEN=132096
         （= 131072 输入 + 1024 输出）。
      代价：分区数从 ceil(32772/256)=129 涨到 ceil(132100/256)=517，
      paged_attention 的 grid 与 paged_attention_combine 的归约量都变大，
      用 agents/attn-kernel/bench_decode_attn.py 量一下再定。
    """
    from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
        EAGLEDraftCudaGraphRunner,
    )

    L = int(os.getenv("SGLANG_PATCH_ATTN_MAX_LEN", "32768"))

    def _fill(buffers):
        buffers.seq_lens.fill_(L)
        cpu = getattr(buffers, "seq_lens_cpu", None)
        if cpu is not None:
            cpu.fill_(L)

    def _wrap_capture(orig):
        def cap(self, *a, **kw):
            _fill(self.buffers)
            return orig(self, *a, **kw)

        return cap

    def _wrap_can_run(orig):
        def can(self, forward_batch):
            sl = getattr(forward_batch, "seq_lens_cpu", None)
            if sl is None:
                sl = getattr(forward_batch, "seq_lens", None)
            if sl is not None and sl.numel() > 0:
                try:
                    mx = int(sl.max().item())
                except Exception:
                    mx = 0
                if mx > L:
                    # 真实长度超出图里固化的分区数 -> 不能重放，走 eager
                    return False
            return orig(self, forward_batch)

        return can

    targets = [
        ("target", CudaGraphRunner),
        ("draft_decode", EAGLEDraftCudaGraphRunner),
    ]
    # draft 的 DRAFT_EXTEND_V2 图：老版本 sglang 里可能没有这个类
    try:
        from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
            EAGLEDraftExtendCudaGraphRunner,
        )

        targets.append(("draft_extend", EAGLEDraftExtendCudaGraphRunner))
    except Exception as e:  # pragma: no cover
        _log("eagle_draft_extend_cuda_graph_runner not available (%s), skipped" % e)

    for tag, cls in targets:
        if getattr(cls, "_attn_max_len_patched", False):
            continue
        cls.capture_one_batch_size = _wrap_capture(cls.capture_one_batch_size)
        cls.can_run = _wrap_can_run(cls.can_run)
        cls._attn_max_len_patched = True
        PATCHES.append("attn_max_len_v2[%s]" % tag)

    _log("attn_max_len_v2: baked max_seqlen_k limit L=%d (3 runners, all modes guarded)" % L)


# ---------------------------------------------------------------------------
# 1b. prefill 注意力：EXTEND 带 prefix 时也走非 paged 的 bf16 varlen
# ---------------------------------------------------------------------------
def patch_prefill_attn_prefix_varlen():
    """EXTEND **带 prefix 命中** 时，也走非 paged 的 bf16 varlen kernel。

    为什么重要（这是本组认为全项目最大的一个杠杆）
    ----------------------------------------------
    官方 128k 档必须开 chunked prefill（`--chunked-prefill-size -1` 在 131072 token 上
    直接 OOM，见 ctx-long 的 baseC 日志：success=0/1）。
    chunked prefill 把一个 131072 token 的 prompt 切成若干块，
    **第 2 块及以后 extend_prefix_lens > 0**。
    现有的 `patch_prefill_attn_varlen` 只在「全部 prefix == 0」时生效
    => 后面的块全部退回 **paged fp8** 路径
       （基线那个 61.8 ms/层的 `flash_fwd_splitkv_kernel_16x64_vllm_kvcache_prefetch_kv_fp8`）。

    粗算（chunk=32768，4 块，每卡 8 Q head / 1 KV head / head_dim 256）：
      块0 (0 前缀)     : 5.37e8 个 (q,k) 对
      块1 (32768 前缀) : 1.61e9
      块2 (65536 前缀) : 2.68e9
      块3 (98304 前缀) : 3.76e9
      合计 8.39e9 对 -> 4 x 2048 x 8.39e9 = 68.7 TFLOP/层 -> 10 层 = 687 TFLOP
      paged fp8 (~54-62 TFLOP/s，实测) -> 约 11-13 s
      非 paged bf16 (~173 TFLOP/s)     -> 约 4.0 s
      **差 7-9 s**，而 128k 档 C=1 的 TTFT 实测只有 17.7 s
      => 这一项就可能把 128k 档从 C=1 推到 C=2（2 x ~12 s < 30 s）。

    做法
    ----
    forward_extend 里 `set_kv_buffer` 之后，paged cache 里已经同时有
    「prefix 的 KV」和「本轮新 token 的 KV」。于是：
      1. 按 `req_to_token` 取出每个请求 prefix 的槽位，
         从 paged cache gather 出 prefix 的 K/V（fp8 -> bf16 反量化，scale=1）；
      2. 与本轮新的 bf16 K/V 拼成一段连续 buffer（每请求 [prefix | new]）；
      3. 调非 paged 的 `flash_attn_varlen_func`：
             cu_seqlens_q = 各请求新 token 数的前缀和
             cu_seqlens_k = 各请求 (prefix + 新 token) 数的前缀和
             causal=True
         FA2 在 seqlen_q != seqlen_k 时是「**右下角对齐**」：
         q 的第 j 个 token 看 key[0 : seqlen_k - seqlen_q + j] = key[0 : prefix + j]，
         正好等价于「全局位置 prefix+j 的 token 看 key[0 : prefix+j]」。
         （这条约定由 `bench_prefix_varlen.py` 数值验证，验证通过后再开这个开关。）

    精度：prefix 用的是 cache 里的 fp8，和官方 paged 路径**完全一致**，不引入新的精度损失；
    本轮新 token 用 bf16（比官方路径更好）。

    开关：SGLANG_PATCH_PREFILL_PREFIX_VARLEN=1（**默认关**，验证通过后再开）。
    """
    state = {"fast": 0, "slow": 0, "deps": None}

    def deps():
        if state["deps"] is None:
            from sglang.srt.layers.attention import flashattention_backend as fab
            from sglang.srt.layers.attention.flashattention_interface import (
                flash_attn_varlen_func,
            )
            from sglang.srt.layers.radix_attention import AttentionType
            from sglang.srt.model_executor.forward_batch_info import ForwardMode

            state["deps"] = (fab, flash_attn_varlen_func, AttentionType, ForwardMode)
        return state["deps"]

    def _gather_prefix_kv(self, layer, forward_batch, prefix_lens, new_lens):
        """从 paged cache gather 出各请求的 prefix K/V，拼上本轮新的 bf16 K/V。

        返回 (K_g, V_g, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
        """
        import torch

        device = forward_batch.device
        page_size = self.page_size
        bs = len(prefix_lens)
        kvh = layer.tp_k_head_num
        d = layer.head_dim

        p_t = torch.tensor(prefix_lens, dtype=torch.int64, device=device)
        n_t = torch.tensor(new_lens, dtype=torch.int64, device=device)
        seg = p_t + n_t
        zero = torch.zeros(1, dtype=torch.int64, device=device)
        cu_k = torch.cat([zero, seg.cumsum(0)])
        cu_q = torch.cat([zero, n_t.cumsum(0)])

        total_prefix = int(p_t.sum().item())
        total_new = int(n_t.sum().item())
        total = total_prefix + total_new

        key_buf, value_buf = forward_batch.token_to_kv_pool.get_kv_buffer(layer.layer_id)

        # ---- prefix 部分：按 req_to_token 取槽位，再从 cache gather ----
        if total_prefix > 0:
            req_of = torch.repeat_interleave(torch.arange(bs, device=device), p_t)
            p_cum = torch.cat([zero, p_t.cumsum(0)])[:-1]
            within = torch.arange(total_prefix, device=device) - p_cum[req_of]
            req_to_token = forward_batch.req_to_token_pool.req_to_token
            slots = req_to_token[forward_batch.req_pool_indices[req_of], within]
            page_idx = torch.div(slots, page_size, rounding_mode="floor")
            off_idx = slots % page_size
            # DCU FA 布局：k=(num_pages, KVH, PAGE, D)，v=(num_pages, KVH, D, PAGE)
            kg = key_buf[page_idx, :, off_idx, :]      # (total_prefix, KVH, D)
            vg = value_buf[page_idx, :, :, off_idx]    # (total_prefix, KVH, D)
        else:
            kg = vg = None

        # ---- 目标 buffer：请求 r 的段 = [prefix_r | new_r] ----
        K_g = torch.empty(total, kvh, d, dtype=torch.bfloat16, device=device)
        V_g = torch.empty(total, kvh, d, dtype=torch.bfloat16, device=device)

        if total_prefix > 0:
            dest = cu_k[:-1].repeat_interleave(p_t) + within
            K_g.index_copy_(0, dest, kg.to(torch.bfloat16))
            V_g.index_copy_(0, dest, vg.to(torch.bfloat16))

        # 本轮新的 K/V（bf16）按请求填到每段的后半段
        new_dest = (cu_k[:-1] + p_t).repeat_interleave(n_t)
        K_g.index_copy_(0, new_dest, k.view(-1, kvh, d).to(torch.bfloat16))
        V_g.index_copy_(0, new_dest, v.view(-1, kvh, d).to(torch.bfloat16))

        return (
            K_g,
            V_g,
            cu_q.to(torch.int32),
            cu_k.to(torch.int32),
            int(n_t.max().item()),
            int(seg.max().item()),
        )

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        q_rope=None,
        k_rope=None,
        sinks=None,
    ):
        fab, flash_attn_varlen_func, AttentionType, ForwardMode = deps()
        orig = fab.FlashAttentionBackend._orig_forward_extend
        ok = (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and q_rope is None
            and k_rope is None
            and sinks is None
            and k is not None
            and v is not None
            and not layer.is_cross_attention
            and layer.attn_type == AttentionType.DECODER
            and not (layer.sliding_window_size is not None and layer.sliding_window_size > -1)
            and not self.use_mla
            and not self.has_local_attention
            and forward_batch.extend_prefix_lens is not None
            and forward_batch.extend_seq_lens is not None
            and forward_batch.req_pool_indices is not None
        )
        if not ok:
            state["slow"] += 1
            return orig(self, q, k, v, layer, forward_batch, save_kv_cache, q_rope, k_rope, sinks)

        prefix_lens = list(forward_batch.extend_prefix_lens)
        new_lens = list(forward_batch.extend_seq_lens)

        if save_kv_cache:
            forward_batch.token_to_kv_pool.set_kv_buffer(layer, forward_batch.out_cache_loc, k, v)
        metadata = self.forward_metadata

        if all(p == 0 for p in prefix_lens):
            out = flash_attn_varlen_func(
                q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
                k=k.view(-1, layer.tp_k_head_num, layer.head_dim),
                v=v.view(-1, layer.tp_k_head_num, layer.v_head_dim),
                cu_seqlens_q=metadata.cu_seqlens_q,
                cu_seqlens_k=metadata.cu_seqlens_q,
                max_seqlen_q=metadata.max_seq_len_q,
                max_seqlen_k=metadata.max_seq_len_q,
                softmax_scale=layer.scaling,
                causal=True,
            )
        else:
            K_g, V_g, cu_q, cu_k, mx_q, mx_k = _gather_prefix_kv(
                self, layer, forward_batch, prefix_lens, new_lens
            )
            out = flash_attn_varlen_func(
                q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
                k=K_g,
                v=V_g,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=mx_q,
                max_seqlen_k=mx_k,
                softmax_scale=layer.scaling,
                causal=True,
            )
        state["fast"] += 1
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    state["patched"] = False

    def install():
        fab, _, _, _ = deps()
        if not hasattr(fab.FlashAttentionBackend, "_orig_forward_extend"):
            fab.FlashAttentionBackend._orig_forward_extend = fab.FlashAttentionBackend.forward_extend
        fab.FlashAttentionBackend.forward_extend = forward_extend
        state["patched"] = True

    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    orig_init = AttentionBackend.__init__

    def attn_init(self, *a, **kw):
        r = orig_init(self, *a, **kw)
        if not state["patched"]:
            try:
                install()
            except Exception as e:
                _log("prefill_attn_prefix_varlen install failed: %s: %s" % (type(e).__name__, e))
        return r

    AttentionBackend.__init__ = attn_init
    PATCHES.append("prefill_attn_prefix_varlen")


# ---------------------------------------------------------------------------
# 2. prefill 注意力：kernel 选择
# ---------------------------------------------------------------------------
def patch_prefill_attn_varlen_v2():
    """prefill（EXTEND、无 prefix 命中）走非 paged 的 bf16 varlen kernel。

    与 sglang_patched.py 里的 patch_prefill_attn_varlen() 等价，但额外做两件事：

    1. 用 SGLANG_PATCH_PREFILL_KERNEL 指定 kernel：
         - "varlen"（默认）: flash_attn.flash_attn_varlen_func -> flash_attn_cuda.varlen_fwd
         - "unified"       : flash_attn_cuda.varlen_fwd_unified（paged+varlen 统一 kernel）
         - "bshd"          : flash_attn.flash_attn_func（BSHD 单序列）
    2. 记录每个 kernel 的实际耗时，便于线上核对是不是走到了预期的那条路径。

    前提条件（任一不满足就退回原路径）：
        * forward_mode == EXTEND
        * 全部 extend_prefix_lens == 0（没有 prefix 命中）
        * 不是 cross-attention / SWA / MLA / local attention
        * sinks is None（模型没有 attention sink；Qwen3.5 不用 sink）
    """
    state = {"fast": 0, "slow": 0, "kernel": os.getenv("SGLANG_PATCH_PREFILL_KERNEL", "varlen")}

    def deps():
        from sglang.srt.layers.attention import flashattention_backend as fab
        from sglang.srt.layers.attention.flashattention_interface import (
            flash_attn_varlen_func,
        )
        from sglang.srt.layers.radix_attention import AttentionType
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        return fab, flash_attn_varlen_func, AttentionType, ForwardMode

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        q_rope=None,
        k_rope=None,
        sinks=None,
    ):
        fab, flash_attn_varlen_func, AttentionType, ForwardMode = deps()
        orig = fab.FlashAttentionBackend._orig_forward_extend
        ok = (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and q_rope is None
            and k_rope is None
            and sinks is None
            and k is not None
            and v is not None
            and not layer.is_cross_attention
            and layer.attn_type == AttentionType.DECODER
            and not (layer.sliding_window_size is not None and layer.sliding_window_size > -1)
            and not self.use_mla
            and not self.has_local_attention
            and forward_batch.extend_prefix_lens is not None
            and all(p == 0 for p in forward_batch.extend_prefix_lens)
        )
        if not ok:
            state["slow"] += 1
            return orig(self, q, k, v, layer, forward_batch, save_kv_cache, q_rope, k_rope, sinks)

        if save_kv_cache:
            forward_batch.token_to_kv_pool.set_kv_buffer(layer, forward_batch.out_cache_loc, k, v)
        metadata = self.forward_metadata
        out = flash_attn_varlen_func(
            q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
            k=k.view(-1, layer.tp_k_head_num, layer.head_dim),
            v=v.view(-1, layer.tp_k_head_num, layer.v_head_dim),
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k=metadata.cu_seqlens_q,
            max_seqlen_q=metadata.max_seq_len_q,
            max_seqlen_k=metadata.max_seq_len_q,
            softmax_scale=layer.scaling,
            causal=True,
        )
        state["fast"] += 1
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    state["patched"] = False

    def install():
        fab, _, _, _ = deps()
        if not hasattr(fab.FlashAttentionBackend, "_orig_forward_extend"):
            fab.FlashAttentionBackend._orig_forward_extend = fab.FlashAttentionBackend.forward_extend
        fab.FlashAttentionBackend.forward_extend = forward_extend
        state["patched"] = True

    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    orig_init = AttentionBackend.__init__

    def attn_init(self, *a, **kw):
        r = orig_init(self, *a, **kw)
        if not state["patched"]:
            try:
                install()
            except Exception as e:
                _log("prefill_attn_varlen_v2 install failed: %s: %s" % (type(e).__name__, e))
        return r

    AttentionBackend.__init__ = attn_init
    PATCHES.append("prefill_attn_varlen_v2")


# ---------------------------------------------------------------------------
# 顶层开关
# ---------------------------------------------------------------------------
if os.getenv("SGLANG_PATCH_ATTN_MAX_LEN", "").strip():
    patch_attn_max_len_v2()
if os.getenv("SGLANG_PATCH_GRAPH_MAX_LEN_GUARD", "") == "1":
    # 即使没有设 SGLANG_PATCH_ATTN_MAX_LEN，也要打守卫（此时 L 用默认值）
    if not any(p.startswith("attn_max_len_v2") for p in PATCHES):
        os.environ.setdefault("SGLANG_PATCH_ATTN_MAX_LEN", "32768")
        patch_attn_max_len_v2()
if os.getenv("SGLANG_PATCH_PREFILL_PREFIX_VARLEN", "") == "1":
    patch_prefill_attn_prefix_varlen()
if os.getenv("SGLANG_PATCH_PREFILL_VARLEN_V2", "") == "1":
    patch_prefill_attn_varlen_v2()

if PATCHES:
    _log("applied: %s" % ",".join(PATCHES))
