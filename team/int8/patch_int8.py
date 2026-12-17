"""int8 (W8A8) 混合量化补丁 —— 路线②：加载 BF16 权重后在加载时量化。

## 做什么

1. **内核**：把 `fused_moe_kernel` 换成 int32 累加版。
   上游 int8 分支写的是 `accumulator += tl.dot(a, b)`（fp32 累加），
   在 DCU 上这会让 int8 的 tl.dot 走 int8→int32→fp32 的慢路径，
   实测比 out_dtype=int32 慢 8 倍（GEMM1 形状 19.99 ms vs 2.46 ms）。
   改成 int32 累加后，int8 GEMM 是 bf16 的 2.6 倍（209 vs 134 TFLOPS）。

2. **加载时量化**：`UnquantizedFusedMoEMethod.process_weights_after_loading` 之后，
   把每个 FusedMoE 层的 w13/w2 从 BF16 就地量化成 per-output-channel 对称 int8，
   并挂上 fp32 scale。**只动 routed expert 的两个 GEMM**，
   共享专家 / attention / GDN / lm_head 全部保持 BF16（混合量化，伤害面最小）。

3. **前向**：`apply` 里把 `TritonMoeQuantInfo(use_int8_w8a8=True, per_channel_quant=True,
   w13_scale=..., w2_scale=...)` 传给 runner —— 这就是 SGLang 自己的
   `W8A8Int8MoEMethod` 走的那条路，激活侧是 per-token 动态量化。

不改镜像里的任何文件：内核源码在 import 时就地改、就地 exec。

## 开关

    SGLANG_PATCH_GROUPS=int8          # 由启动器加载本文件
    SGLANG_INT8_MOE=1                 # 默认 1，置 0 等于关掉（只留内核补丁也没意义）
    SGLANG_INT8_SKIP_LAYERS=          # 逗号分隔的层号，跳过量化（调试用）
"""

import os
import sys
import types

import torch

_ENABLED = os.getenv("SGLANG_INT8_MOE", "1") == "1"
_SKIP = set()


def _log(msg):
    print("[PATCH:int8] %s" % msg, flush=True)


# ---------------------------------------------------------------------------
# 1) 内核：int8 分支改用 int32 累加
# ---------------------------------------------------------------------------
_KERNEL_EDITS = [
    # A) 累加器 dtype
    (
        """    if swap_ab:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
""",
        """    if use_int8_w8a8:
        if swap_ab:
            accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.int32)
        else:
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
    elif swap_ab:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
""",
    ),
    # B) int8 的 dot 指定 out_dtype=int32
    (
        """                else:
                    accumulator += tl.dot(a, b)
        else:
            accumulator += tl.dot(a, b)
""",
        """                else:
                    accumulator += tl.dot(a, b, out_dtype=tl.int32)
        else:
            accumulator += tl.dot(a, b)
""",
    ),
    # C) 反量化
    (
        """    elif use_fp8_w8a8 or use_int8_w8a8:
        if group_k == 0 or group_n == 0:
            accumulator *= a_scale * b_scale
""",
        """    elif use_fp8_w8a8 or use_int8_w8a8:
        if group_k == 0 or group_n == 0:
            accumulator = accumulator.to(tl.float32) * a_scale * b_scale
""",
    ),
]


def patch_kernel():
    import importlib.util

    from sglang.srt.layers.moe.fused_moe_triton import fused_moe_triton_kernels as K

    with open(K.__file__) as f:
        src = f.read()
    for i, (old, new) in enumerate(_KERNEL_EDITS):
        n = src.count(old)
        if n != 1:
            raise RuntimeError("kernel 替换 #%d 命中 %d 次（应为 1）" % (i, n))
        src = src.replace(old, new)

    # 必须落成真实文件：triton 的 @triton.jit 在装饰期会用 inspect.getsource
    # 读函数源码，exec 一个字符串会报 OSError('source code not available')。
    path = "/tmp/sglang_int8_kernels_%d.py" % os.getpid()
    with open(path, "w") as f:
        f.write(src)

    name = "sglang_int8_moe_kernels_%d" % os.getpid()
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    K.fused_moe_kernel = mod.fused_moe_kernel
    _log("fused_moe_kernel -> int32 累加版 (%s)" % path)


# ---------------------------------------------------------------------------
# 2) 加载时量化
# ---------------------------------------------------------------------------
def _quantize_weight(w, name):
    """w: [E, N_out, K_in] (bf16/fp16) -> (int8, fp32 scale [E,N_out,1])"""
    E = w.shape[0]
    out = torch.empty(w.shape, dtype=torch.int8, device=w.device)
    scales = torch.empty((E, w.shape[1], 1), dtype=torch.float32, device=w.device)
    for e in range(E):
        we = w[e]                                     # [N_out, K_in]
        amax = we.abs().amax(dim=-1, keepdim=True).float()
        s = (amax / 127.0).clamp(min=1e-8)
        out[e] = torch.round(we.float() / s).clamp(-127, 127).to(torch.int8)
        scales[e] = s
    return out, scales


def quantize_layer(layer):
    from sglang.srt.layers.moe.utils import get_moe_runner_backend

    if getattr(layer, "_int8_quantized", False):
        return
    if not get_moe_runner_backend().is_auto() and not get_moe_runner_backend().is_triton():
        _log("layer %s 后端不是 triton，跳过" % getattr(layer, "layer_id", "?"))
        return
    if getattr(layer, "w13_weight_bias", None) is not None:
        _log("layer %s 带 bias，跳过" % getattr(layer, "layer_id", "?"))
        return
    w13 = layer.w13_weight.data
    w2 = layer.w2_weight.data
    if w13.dtype not in (torch.bfloat16, torch.float16):
        _log("layer %s 权重已是 %s，跳过" % (getattr(layer, "layer_id", "?"), w13.dtype))
        return

    q13, s13 = _quantize_weight(w13, "w13")
    q2, s2 = _quantize_weight(w2, "w2")
    layer.w13_weight = torch.nn.Parameter(q13, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(q2, requires_grad=False)
    layer.w13_weight_scale = torch.nn.Parameter(s13, requires_grad=False)
    layer.w2_weight_scale = torch.nn.Parameter(s2, requires_grad=False)
    layer._int8_quantized = True
    _log("layer %s -> int8  (w13 %s, w2 %s)"
         % (getattr(layer, "layer_id", "?"), tuple(q13.shape), tuple(q2.shape)))
    del w13, w2
    torch.cuda.empty_cache()


def patch_process_weights():
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

    orig = UnquantizedFusedMoEMethod.process_weights_after_loading

    def process_weights_after_loading(self, layer):
        # 先保持上游行为（CPU/AMX 等），再量化；量化成功就不再走 marlin 打包
        try:
            lid = getattr(layer, "layer_id", None)
            if _ENABLED and lid not in _SKIP:
                quantize_layer(layer)
                if getattr(layer, "_int8_quantized", False):
                    return
        except Exception as e:
            _log("量化失败（退回 bf16）: %r" % (e,))
        return orig(self, layer)

    UnquantizedFusedMoEMethod.process_weights_after_loading = process_weights_after_loading
    _log("UnquantizedFusedMoEMethod.process_weights_after_loading 已挂钩")


# ---------------------------------------------------------------------------
# 3) 前向：int8 quant info
# ---------------------------------------------------------------------------
def patch_apply():
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

    orig = UnquantizedFusedMoEMethod.apply

    def apply(self, layer, dispatch_output, **kwargs):
        if getattr(layer, "_int8_quantized", False):
            from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo

            quant_info = TritonMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                use_int8_w8a8=True,
                per_channel_quant=True,
                w13_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
            )
            return self.runner.run(dispatch_output, quant_info)
        return orig(self, layer, dispatch_output)

    UnquantizedFusedMoEMethod.apply = apply
    _log("UnquantizedFusedMoEMethod.apply 已挂钩")


def main():
    if not _ENABLED:
        _log("SGLANG_INT8_MOE=0，跳过")
        return
    skip = os.getenv("SGLANG_INT8_SKIP_LAYERS", "").strip()
    if skip:
        for x in skip.split(","):
            x = x.strip()
            if x:
                _SKIP.add(int(x))
        _log("跳过层: %s" % sorted(_SKIP))
    if os.getenv("SGLANG_INT8_KERNEL", "1") == "1":
        patch_kernel()
    else:
        _log("SGLANG_INT8_KERNEL=0，保留上游 fp32 累加内核")
    patch_process_weights()
    patch_apply()
    _log("就绪")


main()
