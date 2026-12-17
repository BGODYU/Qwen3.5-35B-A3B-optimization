"""调度 / 集合通信组的 monkey-patch 集合。

用法（由主脑在 sglang_patched.py 里合并）::

    import patch_sched  # 放在 sglang_patched.py 顶部，import 即生效

设计约束（与项目铁律一致）：
  * 只改运行时对象，不写容器镜像里的 site-packages 源码；
  * 每个 patch 由独立环境变量开关，默认全部关闭，打开即生效；
  * 任何 patch 失败都必须 try/except 兜住，不能让服务起不来。

环境变量一览
------------
SGLANG_SCHED_NCCL_ENV   "K=V,K2=V2"
    在通信组初始化之前注入 RCCL/NCCL 环境变量（必须在 import torch.distributed 之前，
    因此这里只是写 os.environ，真正的读取发生在 sglang 初始化 PG 时）。
    例：SGLANG_SCHED_NCCL_ENV="NCCL_MIN_NCHANNELS=8,NCCL_P2P_PCI_CHUNKSIZE=1048576"

SGLANG_SCHED_MOE_CFG    <json 路径>
    强制 Triton fused-MoE kernel 配置，绕过 sglang 自带的 "按 M 最近邻查表"。
    json 格式：{"cfg1": {...}, "cfg2": {...}}，cfg2 可选（缺省与 cfg1 相同）。
    用途：M=61440（两个 30K 请求合批）时表里没有对应项，想强行用某个配置时。

SGLANG_SCHED_ALT_STREAM  1
    在 ROCm/DCU 上也创建 qwen3_5 的 alt_stream。
    上游 sglang 在 models/qwen3_5.py 里写死 `alt_stream = torch.cuda.Stream() if _is_cuda else None`，
    ROCm 上 _is_cuda=False -> alt_stream=None -> Q/K 归一化与 in_proj 的双流交叠被关闭
    （只影响 CUDA Graph 捕获路径，也就是 decode 侧，对 prefill/TTFT 无影响）。
    本 patch 只打开 decode 侧的流交叠，属于可选项，默认关闭。

SGLANG_SCHED_AR_SPLIT   <n，默认 2>
    把 "MLP/MoE 输出 AllReduce" 沿 token 维切成 n 段，第 1 段的 AllReduce 放到侧流上，
    与第 2 段的计算交叠（详见 _patch_ar_split 的注释）。这是 TBO 不可用时的替代方案：
    sglang 的 TBO 只对 EP 的 AllToAll(dispatch/combine) 生效，TP=2 的 AllReduce 不在其列，
    只能自己写通信-计算交叠。
    实验性开关，默认关闭。

SGLANG_SCHED_TBO_PROBE  1
    只打印诊断信息：TBO 在本机能不能用、卡在哪一环。不改变任何行为。

SGLANG_SCHED_MAMBA_NOSYNC  1
    消掉 GDN 混合调度里每层一次的 device→host 同步（见 patch_mamba_nosync 的注释）。
    一次 30K prefill 的 profiler trace 里能看到 63 次 `aten::is_nonzero`→`aten::item`
    （全部来自 `forward_batch.mamba_track_mask.any()`），单次阻塞 0.14ms ~ 147ms、
    合计约 2.3s 的 host 停顿；host 被钉在等 GPU，GPU 反复断粮。
    本 patch 把这个 bool 缓存下来，63 次同步变成 1 次。
    风险：低（mask 在一次 forward 内不变，缓存值与每次现算完全等价）。
    只影响 prefill/extend 路径（GDN 的 conv/ssm track 逻辑），不改任何数值计算。
"""

import json
import os
import traceback

PATCHES = []


def _log(msg):
    print("[PATCH-SCHED] %s" % msg, flush=True)


def _safe(name, fn):
    try:
        fn()
        PATCHES.append(name)
    except Exception as e:  # 任何 patch 失败都不能影响服务启动
        _log("patch %s FAILED: %s: %s" % (name, type(e).__name__, e))
        traceback.print_exc()


# ---------------------------------------------------------------------------
# P1: 注入 RCCL / NCCL 环境变量
# ---------------------------------------------------------------------------
def patch_nccl_env():
    """在通信组初始化前写入 NCCL_* 环境变量。

    RCCL 只在 ProcessGroup 初始化时读一次这些变量，所以必须早于 sglang 建 PG。
    本函数在 import 时执行（patch_sched 被 import 的时刻早于 sglang 的任何初始化）。
    """
    raw = os.getenv("SGLANG_SCHED_NCCL_ENV", "").strip()
    if not raw:
        return
    applied = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        v = v.strip()
        os.environ[k] = v
        applied[k] = v
    _log("NCCL env applied: %s" % json.dumps(applied))


# ---------------------------------------------------------------------------
# P2: 强制 Triton fused-MoE kernel 配置
# ---------------------------------------------------------------------------
def patch_moe_cfg():
    """覆盖 sglang 的 MoE kernel 配置查表。

    sglang 的 try_get_optimal_moe_config() 会按 |M - key| 取最近邻
    (fused_moe_triton_config.py: `config = configs[min(configs.keys(), key=lambda x: abs(x - M))]`)，
    所以 M=61440 会自动落到 M=30720 那份配置上（一般可用），但没法指定别的配置。
    这里直接替换成固定配置。
    """
    path = os.getenv("SGLANG_SCHED_MOE_CFG", "").strip()
    if not path:
        return
    with open(path) as f:
        spec = json.load(f)
    cfg1 = dict(spec["cfg1"])
    cfg2 = dict(spec.get("cfg2") or cfg1)

    def _patched(*args, **kwargs):
        want_down = bool(kwargs.get("return_down_config"))
        if want_down:
            return dict(cfg1), (dict(cfg2), cfg2["BLOCK_SIZE_M"])
        return dict(cfg1)

    # fused_moe.py 与 moe_runner/triton.py 都是 by-name import，要分别打
    import sglang.srt.layers.moe.fused_moe_triton.fused_moe as fm
    import sglang.srt.layers.moe.moe_runner.triton as tr

    fm.try_get_optimal_moe_config = _patched
    if hasattr(tr, "try_get_optimal_moe_config"):
        tr.try_get_optimal_moe_config = _patched
    _log("MoE cfg forced: cfg1=%s cfg2=%s" % (json.dumps(cfg1), json.dumps(cfg2)))


# ---------------------------------------------------------------------------
# P3: 在 ROCm 上也建 qwen3_5 的 alt_stream（decode 侧双流交叠）
# ---------------------------------------------------------------------------
def patch_alt_stream():
    """models/qwen3_5.py: `alt_stream = torch.cuda.Stream() if _is_cuda else None`。

    ROCm 上 _is_cuda 为 False，于是：
      - Qwen3_5GatedDeltaNet._forward_input_proj 的 in_proj_qkvz / in_proj_ba 双流交叠关闭；
      - RadixAttention._apply_qk_norm 的 q_norm / k_norm 双流交叠关闭。
    两处都只在 `get_is_capture_mode()` 为真时生效，即只在 CUDA Graph 捕获的
    DECODE / TARGET_VERIFY 形状里生效 -> 影响 decode 吞吐，不影响 prefill/TTFT。
    打开前请确认捕获多流在本机 ROCm 上稳定（默认关闭）。
    """
    import torch

    from sglang.srt.models.qwen3_5 import (
        Qwen3_5AttentionDecoderLayer,
        Qwen3_5LinearDecoderLayer,
    )

    holder = {}

    def _stream():
        if "s" not in holder:
            holder["s"] = torch.cuda.Stream()
        return holder["s"]

    def _wrap(cls):
        orig = cls.__init__

        def __init__(self, *args, **kwargs):
            if kwargs.get("alt_stream") is None:
                kwargs["alt_stream"] = _stream()
            return orig(self, *args, **kwargs)

        cls.__init__ = __init__

    _wrap(Qwen3_5LinearDecoderLayer)
    _wrap(Qwen3_5AttentionDecoderLayer)
    _log("qwen3_5 alt_stream enabled on %s" % torch.cuda.get_device_name(0))


# ---------------------------------------------------------------------------
# P4: TBO 可用性诊断（只读，不改行为）
# ---------------------------------------------------------------------------
def patch_tbo_probe():
    """打印 sglang 的 two-batch-overlap 在本机能不能用，以及卡在哪一环。

    结论（写在这里便于复核，细节见 REPORT.md）：
      1) server_args.py: enable_two_batch_overlap 要求 moe_a2a_backend != 'none'；
         可选值只有 deepep/mooncake/nixl/mori/ascend_fuseep/flashinfer，
         全是 EP(专家并行) 的 AllToAll 后端，TP=2 无 EP 的场景用不上；
      2) batch_overlap/operations_strategy.py: OperationsStrategy.init_new_tbo 只认
         DeepseekV2DecoderLayer / Qwen3MoeDecoderLayer / MiMoV2DecoderLayer，
         本模型是 Qwen3_5LinearDecoderLayer / Qwen3_5AttentionDecoderLayer -> NotImplementedError；
      3) models/qwen3_5.py 根本没有 import model_forward_maybe_tbo -> 即使过了前两关也是空转；
      4) 更根本的：models/qwen3_moe.py 的 op_dispatch_a/b、op_combine_a/b 在
         `if self.ep_size > 1:` 里，TP=2 无 EP 时它们是空函数 —— TBO 能交叠的是
         EP 的 AllToAll，不是我们这 127ms 的 TP AllReduce。
    """
    import torch

    info = {"is_hip": False, "tbo_enabled": False}
    try:
        from sglang.srt.utils import is_hip

        info["is_hip"] = bool(is_hip())
    except Exception as e:
        info["is_hip_err"] = str(e)
    try:
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend, is_tbo_enabled

        info["tbo_enabled"] = bool(is_tbo_enabled())
        info["moe_a2a_backend"] = str(get_moe_a2a_backend())
    except Exception as e:
        info["moe_a2a_err"] = str(e)
    try:
        import sglang.srt.models.qwen3_5 as q35

        info["model_has_op_dispatch_a"] = hasattr(
            q35.Qwen3_5LinearDecoderLayer, "op_dispatch_a"
        )
        src = open(q35.__file__).read()
        info["model_calls_model_forward_maybe_tbo"] = (
            "model_forward_maybe_tbo" in src
        )
    except Exception as e:
        info["model_err"] = str(e)
    try:
        from sglang.srt.batch_overlap.operations_strategy import OperationsStrategy

        info["tbo_layer_classes"] = ["DeepseekV2DecoderLayer", "Qwen3MoeDecoderLayer", "MiMoV2DecoderLayer"]
        info["our_layer_classes"] = ["Qwen3_5LinearDecoderLayer", "Qwen3_5AttentionDecoderLayer"]
    except Exception as e:
        info["strategy_err"] = str(e)
    _log("TBO probe: %s" % json.dumps(info, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# P5: 消掉 GDN 混合调度里每层一次的 device→host 同步
# ---------------------------------------------------------------------------
def patch_mamba_nosync():
    """把 `forward_batch.mamba_track_mask.any()` 的 D2H 同步从「每层一次」降到「每次 forward 一次」。

    根因（3 个调用点，全部是 `mask.any()` 这种 0 维 bool 取值的同步）：
      * srt/layers/attention/linear/gdn_backend.py:414
            if (forward_batch.mamba_track_mask is not None
                and forward_batch.mamba_track_mask.any()):
        —— GDN 层每层一次（30 层）
      * srt/layers/attention/hybrid_linear_attn_backend.py:205
        —— init_forward_metadata 每次 forward 一次
      * srt/layers/attention/hybrid_linear_attn_backend.py:618
        —— GDN 层每层一次（30 层）

    代价：trace（container /data/lipf/qwen35/logs/prof/prefill-*.trace.json.gz）里
      一次 30K prefill 出现 63 次 `aten::is_nonzero -> aten::item`，
      单次阻塞 0.14ms / 4.3ms / 5.9ms / 7.1ms / **147ms** …… 合计约 2.3s 的 host 停顿。
      host 被钉在等 GPU，GPU 反复断粮（GPU 空闲 2.9% ≈ 82ms，空洞集中在这些同步点之后）。

    为什么可以缓存：`mamba_track_mask` 在一次 forward 内**不会变**，
    它在 srt/managers/schedule_batch.py:1710 / :2111 由 CPU 侧数据构造
    （extend 路径来自 `mamba_track_mask_cpu` 这个 python list；decode 路径来自
    `seq_lens_cpu % mamba_track_interval == 0`，同样是 CPU 张量运算）。
    所以 `bool(mask.any())` 在一次 forward 内是常量，缓存它完全等价。

    做法：把 mask 换成一个 torch.Tensor 子类，覆写 `.any()`：
      第一次调用照常同步并把结果存下来，之后直接返回缓存的 Python bool（不再同步）。
      子类用 `as_subclass` 从原 tensor 派生，storage/数值完全不变。
      万一某处把 mask 换成了普通 tensor（例如 forward_batch_info.py:1019 的
      `_pad_tensor_to_size`），子类丢失，最坏情况退回成原来的同步，行为仍然正确。
    """
    import torch

    class _CachedAnyTensor(torch.Tensor):
        _cached_any = None

        def any(self, *args, **kwargs):
            if self._cached_any is None:
                self._cached_any = bool(torch.Tensor.any(self, *args, **kwargs))
            return self._cached_any

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    orig_init_new = ForwardBatch.init_new.__func__

    def init_new(cls, batch, model_runner):
        ret = orig_init_new(cls, batch, model_runner)
        try:
            m = getattr(ret, "mamba_track_mask", None)
            if m is not None and not isinstance(m, _CachedAnyTensor):
                w = m.as_subclass(_CachedAnyTensor)
                ret.mamba_track_mask = w
        except Exception as e:
            _log("mamba mask wrap failed (kept original): %s" % e)
        return ret

    ForwardBatch.init_new = classmethod(init_new)
    _log("mamba_track_mask.any() sync cached (1 sync per forward instead of ~63)")


# ---------------------------------------------------------------------------
# P6: AllReduce 与计算交叠（TP=2，替代 TBO 的自研方案）
# ---------------------------------------------------------------------------
def patch_ar_split():
    """（设计已定，见 REPORT.md「备选方案 A」；本函数暂不实现，避免半成品 patch 上线）

    把 MoE/MLP 输出的 TP AllReduce 沿 token 维切成 n 段，侧流交叠。

    动机：profile 显示一次 30K prefill 有 79 次 ncclDevKernel_AllReduce_Ring_Simple_Sum_b16，
    共 127.5ms（单次 p50 1.506ms），占 prefill kernel 总时间的 4.6%（占优化后 1340ms 预算的 9.5%）。
    sglang 自带的 TBO 对这个 AllReduce 无效（它只交叠 EP 的 AllToAll）。

    设计（在 MoE 层的 forward_impl 上）：
      * 把 hidden_states 沿 token 维切成 n 段；
      * 第 i 段的 MoE 计算在主流上做；第 i 段的 AllReduce 交给通信流；
      * 第 i 段的 AllReduce 与第 i+1 段的 MoE 计算交叠；
      * 最后一段的 AllReduce 暴露在关键路径上。
    理论上可隐藏 (n-1)/n 的 AllReduce。

    已知风险（务必先跑 agents/scheduler/run_variant.sh 做 A/B + 输出一致性校验）：
      * topk_output 是 TopKOutput 的多种格式（StandardTopKOutput / bypassed），
        切分时要保证 router_logits / topk_weights / topk_ids 一起按行切；
      * GDN 层不能切（GDN 是递归的，跨 chunk 依赖状态），只切 MoE 之后的 MLP 部分；
      * 与 CUDA Graph 的交互：prefill 不走 CUDA Graph（piecewise 在 ROCm 上被关掉），所以安全；
      * 与 MTP/投机解码的交互：MTP 只在 decode 侧，prefill 路径不受影响。
    """
    raise NotImplementedError(
        "SGLANG_SCHED_AR_SPLIT 尚未实现，见 agents/scheduler/REPORT.md 的"
        "「备选方案 A：AllReduce 与计算交叠」小节里的改动点清单。"
    )


# ---------------------------------------------------------------------------
# 模块顶层生效
# ---------------------------------------------------------------------------
if os.getenv("SGLANG_SCHED_NCCL_ENV", "").strip():
    _safe("nccl_env", patch_nccl_env)
if os.getenv("SGLANG_SCHED_MOE_CFG", "").strip():
    _safe("moe_cfg", patch_moe_cfg)
if os.getenv("SGLANG_SCHED_ALT_STREAM", "") == "1":
    _safe("alt_stream", patch_alt_stream)
if os.getenv("SGLANG_SCHED_TBO_PROBE", "") == "1":
    _safe("tbo_probe", patch_tbo_probe)
if os.getenv("SGLANG_SCHED_MAMBA_NOSYNC", "") == "1":
    _safe("mamba_nosync", patch_mamba_nosync)
if os.getenv("SGLANG_SCHED_AR_SPLIT", "").strip():
    _safe("ar_split", patch_ar_split)

if PATCHES:
    print("[PATCH-SCHED] applied: %s" % ",".join(PATCHES), flush=True)
