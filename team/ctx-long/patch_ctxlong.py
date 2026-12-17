#!/usr/bin/python3
"""长上下文（60K/128K）运行时补丁集，供 sglang_patched.py 导入。

原则
----
  * 只 monkey-patch，**不改动容器镜像里的 site-packages 源码**；
  * 全部 env-gated，不设 env 时完全不生效；
  * 补丁写在模块顶层：sglang 用 spawn 起 scheduler 子进程，子进程会重新 import
    本文件，顶层代码在子进程里同样生效（`main()` 只能在 __main__ 下调用）。

环境变量
--------
SGLANG_PATCH_PREFILL_CHUNK=<int>
    **128K OOM 的主修法**。把 `ServerArgs.chunked_prefill_size` 强制改成 <int>，
    即使启动命令行里写着 `--chunked-prefill-size -1`（官方基线原样）也会被覆盖。
    效果与 `--chunked-prefill-size <int>` 完全等价，但**启动命令行保持官方基线原文**。

    取 65536（本项目推荐值）：
      - 30K(30720)  → 30720 ≤ 65536 → 仍是一段式 prefill，对 30K 档零影响；
      - 60K(61440)  → 61440 ≤ 65536 → 仍是一段式 prefill，与不开分块完全一致；
      - 128K(131072)→ 切成 2 段 × 65536，单次 forward 激活峰值从 7.6 GiB 降到 3.8 GiB，
                      低于 TP0 仅剩的 6.90 GiB 余量 → 从 HIP OOM 变成可跑。
    取 32768 也可以（128K 切 4 段，峰值更低），但 60K 会被切成 32768+28672 两段，
    第 2 段走 paged fp8 注意力，60K 的 C=1 TTFT 会从 3.75 s 涨到 5.02 s（+34 %）。

    取值必须是 `page_size`（本项目 64）的整数倍，否则 sglang 的 ServerArgs 校验会报错。
    取 0 / 不设置 → 不生效。

SGLANG_PATCH_MEM_TRACE=<path>
    每次 forward 打印 batch 的 token 数与进程显存峰值（诊断用，默认写
    /data/lipf/qwen35/logs/mem_trace.log）。
"""

import os

PATCHES = []


def patch_prefill_chunk():
    """把 ServerArgs.chunked_prefill_size 强制改成正值，等价于 --chunked-prefill-size N。

    根因（128K HIP OOM，详见 agents/ctx-long/REPORT.md §1.2）：
      官方基线用 `--chunked-prefill-size -1`（关闭分块）+ `--max-prefill-tokens 32768`。
      sglang 的 `PrefillAdder.add_one_req` 里，当 chunked prefill 关闭时
      （`rem_chunk_tokens is None`），长度超过 max_prefill_tokens 的请求**不会被截断**：

          if real_input_tokens >= self.rem_input_tokens and len(self.can_run_list) != 0:
              return AddReqResult.OTHER      # 只有队列里已经有请求时才拦

      队列里只有一条超长请求时 `can_run_list` 是空的，护栏不生效 → 131072 个 token
      被塞进**一次** forward；GDN 线性注意力每 token ~48 KiB 的 prefill 中间量
      （h 8 KiB + A 4 KiB + u/v_new/o 各 4 KiB + mixed_qkv 及其 conv 输出 16 KiB …）
      把 TP0 仅剩的 6.90 GiB 激活余量打爆 → `torch.OutOfMemoryError: HIP out of memory`
      （崩在 gdn_backend.py:465 forward_extend → fla chunk_scaled_dot_kkt_fwd 申请 512 MiB 的 A）。

    修法：打开 chunked prefill，把一次 forward 的 token 数封顶在 chunk 大小。
    GDN 的状态在分块之间正确传递：
      - conv_state：`causal_conv1d_fn` 原地更新 `conv_states[cache_indices]`，下一段
        以 `has_initial_state=True`（由 `extend_prefix_lens > 0` 推出）读回；
      - ssm_state（递归状态）：fla 的 `chunk_gated_delta_rule_fwd_kernel_h` 以
        `INPLACE_UPDATE=True` 把最后一块的递归状态原地写回 `ssm_states[cache_indices]`，
        下一段通过 `initial_state=ssm_states` + `initial_state_indices=cache_indices` 读回；
      - chunk 大小取 64（FLA_CHUNK_SIZE=page_size）的整数倍，状态落在 chunk 边界上，
        `_init_track_ssm_indices` 走 `last_recurrent_state` 分支，结果与不分块一致。
    实测：131072 token 分 2 段后输出内容正确（1..100 全对）、MTP accept rate 1.00、
    官方基准 5 轮 success=1/1，trimmed TTFT_max 17.69 s / TPS_min 32.75。
    """
    from sglang.srt.server_args import ServerArgs

    raw = os.getenv("SGLANG_PATCH_PREFILL_CHUNK", "").strip()
    if not raw:
        return
    cap = int(raw)
    if cap <= 0:
        return

    orig_post_init = ServerArgs.__post_init__

    def post_init(self, *a, **kw):
        # 必须在 orig_post_init 之前改：ServerArgs 的校验与派生量
        # （piecewise_cuda_graph_max_tokens 等）都要看到新的值。
        cur = getattr(self, "chunked_prefill_size", None)
        if cur is None or cur <= 0 or cur > cap:
            self.chunked_prefill_size = cap
        return orig_post_init(self, *a, **kw)

    ServerArgs.__post_init__ = post_init
    PATCHES.append("prefill_chunk=%d" % cap)


def patch_mem_trace():
    """每次 forward 打印 batch token 数与进程显存峰值（诊断用）。"""
    import torch

    path = os.getenv("SGLANG_PATCH_MEM_TRACE", "/data/lipf/qwen35/logs/mem_trace.log")
    state = {"fh": None}

    def _rank():
        try:
            import torch.distributed as dist

            return dist.get_rank()
        except Exception:
            return 0

    def fh():
        if state["fh"] is None:
            state["fh"] = open("%s.%d" % (path, _rank()), "a", buffering=1)
        return state["fh"]

    from sglang.srt.model_executor.model_runner import ModelRunner

    orig = ModelRunner.forward

    def forward(self, forward_batch, *a, **kw):
        try:
            n = forward_batch.input_ids.shape[0]
            fh().write(
                "mode=%s tokens=%d bs=%d peak_alloc=%.2fGB reserved=%.2fGB\n"
                % (
                    getattr(forward_batch.forward_mode, "name", lambda: "?")(),
                    n,
                    forward_batch.batch_size,
                    torch.cuda.max_memory_allocated() / (1 << 30),
                    torch.cuda.max_memory_reserved() / (1 << 30),
                )
            )
        except Exception:
            pass
        return orig(self, forward_batch, *a, **kw)

    ModelRunner.forward = forward
    PATCHES.append("mem_trace")


if os.getenv("SGLANG_PATCH_PREFILL_CHUNK", "").strip():
    patch_prefill_chunk()
if os.getenv("SGLANG_PATCH_MEM_TRACE", "").strip():
    patch_mem_trace()
if PATCHES:
    print("[PATCH-CTXLONG] applied: %s" % ",".join(PATCHES), flush=True)
