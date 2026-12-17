#!/usr/bin/python3
"""sglang 启动包装：按环境变量对 CUDA Graph 做 env-gated 补丁（不改动镜像里的源码文件）。

SGLANG_PATCH_NO_VERIFY_GRAPH=1 -> target 的 TARGET_VERIFY 帧不走 CUDA Graph（走 eager）
SGLANG_PATCH_NO_DRAFT_GRAPH=1   -> draft 的 CUDA Graph 不捕获

补丁必须留在模块顶层：sglang 用 spawn 起 scheduler 子进程，子进程会重新 import 本文件，
因此顶层代码会在子进程里执行，补丁对子进程同样生效；而 main() 只能在 __main__ 下调用。
"""
import os
import sys

PATCHES = []


def patch_no_verify_graph():
    from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner

    orig = CudaGraphRunner.can_run

    def can_run(self, forward_batch):
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is not None and getattr(mode, "is_target_verify", lambda: False)():
            return False
        return orig(self, forward_batch)

    CudaGraphRunner.can_run = can_run
    PATCHES.append("no_target_verify_graph")


def patch_no_draft_graph():
    from sglang.srt.speculative import eagle_worker_v2

    def init_cuda_graphs(self, *a, **kw):
        # 与原实现一致：只置空，不捕获。
        self.cuda_graph_runner = None
        self.cuda_graph_runner_for_draft_extend = None
        print("[PATCH] draft CUDA Graph capture skipped", flush=True)

    eagle_worker_v2.EagleDraftWorker.init_cuda_graphs = init_cuda_graphs
    PATCHES.append("no_draft_graph")


def patch_attn_max_len():
    """修复：CUDA Graph 里固化的 max_seqlen_k 太小，导致 paged attention 只算 1 个分区。

    根因（DCU 适配层）：
      flashattention_backend.forward_extend 在 TARGET_VERIFY / DECODE 路径上调用
      vllm_flash_attn_varlen_func -> flash_attn_cuda.paged_attention(...)，其中
      max_seqlen_k 是 Python int。CUDA Graph 捕获时 seq_lens 的 dummy 值是 1，于是
      图里固化的 max_seqlen_k = 1 + 4 = 5。该 kernel 按
      ceil(max_seqlen_k / 256) 划分 KV 分区（paged_attention_kernel 的
      partition_size=256 + paged_attention_combine 归约），固化为 5 时只有 1 个分区，
      重放时无论真实长度多长都只读到前 256 个 key。
      - target 的 TARGET_VERIFY 图：序列超过 ~252 后注意力被截断 -> 输出退化；
      - draft 的 DECODE 图：draft 只能看到前 256 个 token -> 长上下文下接受率塌掉。

    修法：捕获时把 dummy seq_lens 填成 L（默认 32768，覆盖官方压测 30720+1000），
    并在重放前判断：真实长度超过 L 就退回 eager（保证更长序列仍然正确）。
    SGLANG_PATCH_ATTN_MAX_LEN=<L> 可调。
    """
    from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
        EAGLEDraftCudaGraphRunner,
    )

    L = int(os.getenv("SGLANG_PATCH_ATTN_MAX_LEN", "32768"))

    # ---- target：TARGET_VERIFY 图 ----
    t_cap = CudaGraphRunner.capture_one_batch_size

    def target_capture(self, bs, forward, stream_idx=None):
        buffers = self.buffers
        buffers.seq_lens.fill_(L)
        buffers.seq_lens_cpu.fill_(L)
        return t_cap(self, bs, forward, stream_idx)

    CudaGraphRunner.capture_one_batch_size = target_capture

    t_can = CudaGraphRunner.can_run

    def target_can_run(self, forward_batch):
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is not None and mode.is_target_verify():
            sl = getattr(forward_batch, "seq_lens_cpu", None)
            # 捕获时固化 max_seqlen_k = L + 4；重放时实际需要 seq_lens_cpu.max() + 4
            if sl is not None and sl.numel() > 0 and int(sl.max().item()) > L:
                return False
        return t_can(self, forward_batch)

    CudaGraphRunner.can_run = target_can_run

    # ---- draft：DECODE 图 ----
    d_cap = EAGLEDraftCudaGraphRunner.capture_one_batch_size

    def draft_capture(self, num_seqs, forward, stream_idx=0):
        buffers = self.buffers
        buffers.seq_lens.fill_(L)
        buffers.seq_lens_cpu.fill_(L)
        return d_cap(self, num_seqs, forward, stream_idx)

    EAGLEDraftCudaGraphRunner.capture_one_batch_size = draft_capture

    d_can = EAGLEDraftCudaGraphRunner.can_run

    def draft_can_run(self, forward_batch):
        sl = getattr(forward_batch, "seq_lens_cpu", None)
        # 捕获时固化 max_seqlen_k = L + step_id + 1；重放时需要 max_len + step_id + 1
        if sl is not None and sl.numel() > 0 and int(sl.max().item()) > L:
            return False
        return d_can(self, forward_batch)

    EAGLEDraftCudaGraphRunner.can_run = draft_can_run
    PATCHES.append("attn_max_len=%d" % L)


def patch_diff_verify():
    """图 vs eager 的 verify 逐步差分（bs=1）。

    每个 TARGET_VERIFY 图重放后：恢复该步前的 mamba 状态，再用 eager 跑同一批输入，
    比较 logits / 新写入的 KV / GDN 中间状态，然后恢复图路径的结果（保证后续流程
    看到的仍是图路径的状态）。日志默认写 /data/lipf/qwen35/logs/diff_verify.log。

    SGLANG_PATCH_DIFF_VERIFY=1 开启；SGLANG_PATCH_DIFF_MAX 限制步数。
    """
    import torch
    from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner

    max_lines = int(os.getenv("SGLANG_PATCH_DIFF_MAX", "2000"))
    path = os.getenv("SGLANG_PATCH_DIFF_FILE", "/data/lipf/qwen35/logs/diff_verify.log")
    orig = CudaGraphRunner.replay
    st = {"n": 0, "fh": None}

    def fh():
        if st["fh"] is None:
            try:
                rank = torch.distributed.get_rank()
            except Exception:
                rank = 0
            st["fh"] = open("%s.%d" % (path, rank), "a", buffering=1)
        return st["fh"]

    def snap_mamba(mr, slots, n):
        mb = mr.req_to_token_pool.mamba_pool.mamba_cache
        out = [t[:, slots].clone() for t in mb.conv]
        out.append(mb.temporal[:, slots].clone())
        n_main = len(out)
        if hasattr(mb, "intermediate_ssm"):
            out.append(mb.intermediate_ssm[:, :n].clone())
            for t in mb.intermediate_conv_window:
                out.append(t[:, :n].clone())
        return out, n_main

    def restore_mamba(mr, slots, n, snap):
        mb = mr.req_to_token_pool.mamba_pool.mamba_cache
        i = 0
        for t in mb.conv:
            t[:, slots] = snap[i]
            i += 1
        mb.temporal[:, slots] = snap[i]
        i += 1
        if hasattr(mb, "intermediate_ssm"):
            mb.intermediate_ssm[:, :n] = snap[i]
            i += 1
            for t in mb.intermediate_conv_window:
                t[:, :n] = snap[i]
                i += 1

    def snap_kv(mr, locs, layers):
        pool = mr.token_to_kv_pool
        return [
            (
                pool.get_key_buffer(lid)[locs].clone(),
                pool.get_value_buffer(lid)[locs].clone(),
            )
            for lid in layers
        ]

    def restore_kv(mr, locs, layers, snap):
        pool = mr.token_to_kv_pool
        for (k, v), lid in zip(snap, layers):
            pool.get_key_buffer(lid)[locs] = k
            pool.get_value_buffer(lid)[locs] = v

    def replay(self, forward_batch, skip_attn_backend_init=False, pp_proxy_tensors=None):
        mode = forward_batch.forward_mode
        n = forward_batch.batch_size
        if st["n"] >= max_lines or not mode.is_target_verify() or n != 1:
            return orig(self, forward_batch, skip_attn_backend_init, pp_proxy_tensors)

        mr = self.model_runner
        lin = mr.attn_backend.linear_attn_backend
        slots = lin.forward_metadata.mamba_cache_indices[:n]
        pre, _ = snap_mamba(mr, slots, n)
        ret = orig(self, forward_batch, skip_attn_backend_init, pp_proxy_tensors)
        try:
            layers = mr.attn_backend.full_attn_layers
            locs = forward_batch.out_cache_loc
            kv_g = snap_kv(mr, locs, layers)
            post, n_main = snap_mamba(mr, slots, n)
            lg = ret.next_token_logits.clone()

            restore_mamba(mr, slots, n, pre)
            mr.attn_backend.init_forward_metadata(forward_batch)
            if forward_batch.global_num_tokens_cpu is not None:
                forward_batch.prepare_mlp_sync_batch(mr)
            else:
                forward_batch.prepare_attn_tp_scatter_input(mr)
            ref, _ = mr.forward_extend(
                forward_batch, skip_attn_backend_init=True, pp_proxy_tensors=pp_proxy_tensors
            )
            kv_e = snap_kv(mr, locs, layers)
            le = ref.next_token_logits.clone()
            mid_e, _ = snap_mamba(mr, slots, n)

            # 恢复图路径的结果
            restore_mamba(mr, slots, n, post)
            restore_kv(mr, locs, layers, kv_g)
            self.replay_prepare(forward_batch)

            d = (lg.float() - le.float()).abs()
            am = (lg.argmax(-1) != le.argmax(-1)).nonzero().flatten().tolist()
            kv_bad = []
            for (kg, vg), (ke, ve), lid in zip(kv_g, kv_e, layers):
                dk = (kg.float() - ke.float()).abs().max().item()
                dv = (vg.float() - ve.float()).abs().max().item()
                if dk > 0 or dv > 0:
                    kv_bad.append((lid, round(dk, 6), round(dv, 6)))
            inter_bad = []
            for i in range(n_main, len(post)):
                di = (post[i].float() - mid_e[i].float()).abs().max().item()
                if di > 0:
                    inter_bad.append((i - n_main, round(di, 6)))
            st["n"] += 1
            fh().write(
                "step=%d len=%d logits_maxabs=%.6f argmax_mismatch=%s kv_bad=%s inter_bad=%s "
                "g=%s e=%s\n"
                % (
                    st["n"],
                    int(forward_batch.seq_lens[0].item()) - 4,
                    d.max().item(),
                    am,
                    kv_bad[:3],
                    inter_bad[:3],
                    lg.argmax(-1).tolist(),
                    le.argmax(-1).tolist(),
                )
            )
        except Exception as e:
            import traceback

            print("[PATCH] diff error: %s: %s" % (type(e).__name__, e), flush=True)
            traceback.print_exc()
            st["n"] += 1
        return ret

    CudaGraphRunner.replay = replay
    PATCHES.append("diff_verify")


def patch_prefill_attn_varlen():
    """prefill（无 prefix 命中）改用非 paged 的 bf16 varlen FA kernel。

    背景（30K prefill profile + 微基准，30720 token / 每卡 8 Q head、1 KV head、head_dim 256）：
        paged fp8  （现用，vllm_flash_attn_varlen_func + block_table）  61.8 ms/层
        paged bf16                                                   47.2 ms/层
        非 paged bf16 varlen（flash_attn_varlen_func）                 22.3 ms/层
    现用路径为了读 paged KV cache，把刚算出来的 K/V 先量化成 fp8_e5m2 再做 prefill 注意力；
    在没有 prefix cache 命中的情况下完全没必要：K/V 就在手边（bf16），直接用非 paged
    kernel 既快 2.8 倍，精度也更高（不经过 fp8 量化）。

    只在 EXTEND 模式、全部请求 extend_prefix_lens == 0、非 cross-attention / SWA / MLA 时生效；
    KV 仍然照常写进 paged cache，后续 decode 不受影响。SGLANG_PATCH_PREFILL_VARLEN=0 可关闭。

    注意：相关模块（flashattention_backend / flashattention_interface）在 import 时就会读
    global server args，所以全部 import 必须推迟到第一次 forward_extend 调用时再做。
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

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, q_rope=None, k_rope=None, sinks=None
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
        # 可选：把第一次 prefill 的真实 q/k/v 落盘，供离线复测注意力 kernel
        # （flash_attn_func_blasst 的数值问题只能用真实分布判断，随机数据说明不了）
        dump_dir = os.getenv("SGLANG_PATCH_ATTN_DUMP", "").strip()
        if dump_dir and state.get("dumped", 0) < 1:
            try:
                import torch

                os.makedirs(dump_dir, exist_ok=True)
                qv = q.view(-1, layer.tp_q_head_num, layer.head_dim)
                kv = k.view(-1, layer.tp_k_head_num, layer.head_dim)
                vv = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
                rank = 0
                try:
                    import torch.distributed as _dist

                    rank = _dist.get_rank()
                except Exception:
                    pass
                torch.save(
                    {
                        "q": qv.detach().cpu(),
                        "k": kv.detach().cpu(),
                        "v": vv.detach().cpu(),
                        "cu": metadata.cu_seqlens_q.detach().cpu(),
                        "scale": float(layer.scaling),
                        "layer_id": int(getattr(layer, "layer_id", -1)),
                    },
                    os.path.join(dump_dir, "attn_rank%d.pt" % rank),
                )
                state["dumped"] = 1
                print("[PATCH] attention q/k/v dumped -> %s (rank %d)" % (dump_dir, rank), flush=True)
            except Exception as e:
                print("[PATCH] attention dump failed: %r" % (e,), flush=True)
        out = flash_attn_varlen_func(
            q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
            k=k.view(-1, layer.tp_k_head_num, layer.head_dim),
            v=v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k=metadata.cu_seqlens_q,
            max_seqlen_q=metadata.max_seq_len_q,
            max_seqlen_k=metadata.max_seq_len_q,
            softmax_scale=layer.scaling,
            causal=True,
        )
        state["fast"] += 1
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    # 只记录原始方法并打标记，真正的替换推迟到第一次调用（见 forward_extend 里的 deps()）
    state["patched"] = False

    def install():
        fab, _, _, _ = deps()
        fab.FlashAttentionBackend._orig_forward_extend = fab.FlashAttentionBackend.forward_extend
        fab.FlashAttentionBackend.forward_extend = forward_extend
        state["patched"] = True

    # install 需要 global server args，所以挂在 attention backend 的初始化上：
    # HybridLinearAttnBackend.__init__ 时 server args 已经就绪。
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    orig_init = AttentionBackend.__init__

    def attn_init(self, *a, **kw):
        r = orig_init(self, *a, **kw)
        if not state["patched"]:
            try:
                install()
            except Exception as e:
                print("[PATCH] prefill_attn_varlen install failed: %s: %s" % (type(e).__name__, e), flush=True)
        return r

    AttentionBackend.__init__ = attn_init
    PATCHES.append("prefill_attn_varlen")


def patch_trace_verify():
    """每个 verify 步打一行：pre_seq_len / accept_len / 本步产出的 token id。

    用法：SGLANG_PATCH_TRACE_VERIFY=1，日志写到 SGLANG_PATCH_TRACE_FILE（默认
    /data/lipf/qwen35/logs/verify_trace_<rank>.log）。
    """
    import torch
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    orig = EAGLEWorkerV2.verify
    path = os.getenv(
        "SGLANG_PATCH_TRACE_FILE", "/data/lipf/qwen35/logs/verify_trace.log"
    )
    state = {"fh": None, "rank": None}

    def _fh():
        if state["fh"] is None:
            try:
                rank = torch.distributed.get_rank()
            except Exception:
                rank = 0
            state["rank"] = rank
            state["fh"] = open("%s.%d" % (path, rank), "a", buffering=1)
        return state["fh"]

    def verify(self, batch):
        try:
            pre = batch.seq_lens.detach().cpu().tolist()
        except Exception:
            pre = []
        out = orig(self, batch)
        try:
            if not batch.forward_mode.is_idle():
                al = out.accept_lens.detach().cpu().tolist()
                n = out.next_token_ids.numel()
                ids = out.next_token_ids.detach().reshape(-1)[:n].cpu().tolist()
                _fh().write(
                    "pre=%s acc=%s pred=%s\n" % (pre, al, ids)
                )
        except Exception as e:  # 诊断用，失败不影响推理
            print("[PATCH] trace error: %s: %s" % (type(e).__name__, e), flush=True)
        return out

    EAGLEWorkerV2.verify = verify
    PATCHES.append("trace_verify")


def patch_extend_probe():
    """每个 extend(prefill) forward 打一行：批内序列数 / 每条序列长度 / 耗时。

    用来验证「批量化 prefill」是否真的发生：max_prefill_tokens 抬到 65536 后，
    PrefillAdder 的 rem_input_tokens 预算够放两条 30K 请求进同一次 forward。
    只观测，不改变任何数值行为。

    用法：SGLANG_PATCH_EXTEND_PROBE=1，日志写到 SGLANG_PATCH_EXTEND_PROBE_FILE
    （默认 /data/lipf/qwen35/logs/extend_probe.log）。
    """
    import time

    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner

    orig = ModelRunner.forward_extend
    path = os.getenv(
        "SGLANG_PATCH_EXTEND_PROBE_FILE", "/data/lipf/qwen35/logs/extend_probe.log"
    )
    state = {"fh": None, "rank": None, "n": 0}

    def _fh():
        if state["fh"] is None:
            try:
                rank = torch.distributed.get_rank()
            except Exception:
                rank = 0
            state["rank"] = rank
            state["fh"] = open("%s.%d" % (path, rank), "a", buffering=1)
        return state["fh"]

    def forward_extend(self, forward_batch, *a, **kw):
        t0 = time.time()
        try:
            lens = forward_batch.extend_seq_lens.detach().cpu().tolist()
        except Exception:
            lens = []
        ret = orig(self, forward_batch, *a, **kw)
        dt = (time.time() - t0) * 1000.0
        state["n"] += 1
        try:
            _fh().write(
                "n=%d bs=%d tokens=%d lens=%s ms=%.1f\n"
                % (state["n"], len(lens), sum(lens), lens[:4], dt)
            )
        except Exception as e:  # 诊断用，失败不影响推理
            print("[PATCH] extend probe error: %s: %s" % (type(e).__name__, e), flush=True)
        return ret

    ModelRunner.forward_extend = forward_extend
    PATCHES.append("extend_probe")


if os.getenv("SGLANG_PATCH_NO_VERIFY_GRAPH") == "1":
    patch_no_verify_graph()
if os.getenv("SGLANG_PATCH_NO_DRAFT_GRAPH") == "1":
    patch_no_draft_graph()
if os.getenv("SGLANG_PATCH_TRACE_VERIFY") == "1":
    patch_trace_verify()
if os.getenv("SGLANG_PATCH_ATTN_MAX_LEN", "").strip():
    patch_attn_max_len()
if os.getenv("SGLANG_PATCH_DIFF_VERIFY") == "1":
    patch_diff_verify()
if os.getenv("SGLANG_PATCH_PREFILL_VARLEN", "") == "1":
    patch_prefill_attn_varlen()
if os.getenv("SGLANG_PATCH_EXTEND_PROBE", "") == "1":
    patch_extend_probe()


# ---------------------------------------------------------------------------
# 可插拔小组补丁
#
# 各优化组把成果交付成一个自包含的 patch_<组名>.py（env-gated monkey-patch，
# 同样不改镜像源码）。本函数按文件路径扫描并 import 它们，因此：
#   - 各组目录怎么命名都行（用 /team/*/patch_*.py 通配）
#   - 某个组交付失败只影响它自己，不影响服务启动
#   - 新增一组只要把文件丢进 /data/lipf/qwen35/team/<任意目录>/ 即可，不用改本文件
#
#   SGLANG_PATCH_GROUPS=<逗号分隔>  加载指定组（按文件名或目录名匹配）
#   SGLANG_PATCH_GROUPS=all         加载全部
#   SGLANG_PATCH_GROUPS=none        不加载任何小组补丁
#   不设置 = 不加载（默认行为）
#
# 为什么默认不加载：各组交付的补丁在主脑逐个审阅、A/B 复测之前，
# 不应该改变线上服务的数值行为。审完一组就往白名单里加一个。
#
# 注意：必须在模块顶层调用，这样 sglang spawn 起的 scheduler 子进程也会执行到。
# ---------------------------------------------------------------------------
def load_group_patches():
    import glob
    import importlib.util

    roots = ["/data/lipf/qwen35/team", "/data/lipf/qwen35/patches"]
    only = os.getenv("SGLANG_PATCH_GROUPS", "").strip()
    if not only:
        return
    allow = set(x.strip() for x in only.split(",") if x.strip())

    if "none" in allow:
        print("[PATCH] group patches disabled by SGLANG_PATCH_GROUPS=none", flush=True)
        return

    paths = []
    for root in roots:
        paths += sorted(glob.glob(os.path.join(root, "*", "patch_*.py")))
        paths += sorted(glob.glob(os.path.join(root, "patch_*.py")))

    done = set()
    for path in paths:
        fname = os.path.basename(path)
        group = fname[len("patch_"):-3]
        dname = os.path.basename(os.path.dirname(path))
        if group in done:
            continue
        if allow != {"all"} and group not in allow and dname not in allow:
            continue
        done.add(group)
        d = os.path.dirname(os.path.abspath(path))
        if d not in sys.path:
            sys.path.insert(0, d)
        mod_name = "sglang_patch_group_%s" % group
        try:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            PATCHES.append("group:" + group)
            print("[PATCH] group loaded: %s <- %s" % (group, path), flush=True)
        except Exception as e:
            print("[PATCH] group FAILED: %s <- %s : %r" % (group, path, e), flush=True)


load_group_patches()

if PATCHES:
    print("[PATCH] applied: %s" % ",".join(PATCHES), flush=True)


if __name__ == "__main__":
    from sglang.cli.main import main  # noqa: E402

    sys.exit(main())
