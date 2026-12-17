"""flash_attn paged_attention 固定 110MB 工作区越界 —— 进程内常量改写补丁。

## 根因

镜像里的 ``flash_attn_2_cuda``（Hygon DAS 版）在 pybind 入口 ``paged_attention`` 里用一个
**进程级、一次性分配、固定 110,000,000 字节（0x068E7780）** 的工作区：

.. code-block:: cpp

    static float* tmp_out_ptr = nullptr;
    constexpr int temp_out_size = 110000000;      // 110 MB
    if (tmp_out_ptr == nullptr) {
        hipMalloc(&tmp_out_ptr, temp_out_size);
        hipMemset(tmp_out_ptr, 0, temp_out_size);
    }

**没有任何容量检查**。所需大小随
``num_seqs × num_heads × max_num_partitions × HEAD_SIZE`` 线性增长
（EAGLE/MTP 投机解码的 verify 路径 + 长上下文 ⇒ 分区数随长度增长）。
超过 110 MB 就写越界 → HSA VMFault（write violation, Error code 3）→ TP 两个 rank 一起
abort，服务直接死。我们 48 并发 × 31K 上下文时实测崩过一次（2026-12-10 00:22）。

## 为什么本补丁等价于「改常量重新编译」

改源码 ``constexpr int temp_out_size`` 后重编，产物与本补丁**逐位等价**，因为：

1. 该常量在整个 563 MB 的 ``.so`` 里**只出现 2 次**，就是下面两处立即数，没有第三处引用、
   也没有任何基于它的容量判断：

   .. code-block:: text

     fileoff 0x218022fa:  48 8d 3d <disp32> | be 80 78 8e 06 | e8 ...   mov $0x68e7780,%esi  -> hipMalloc(&ptr, size)
     fileoff 0x2180230b:  48 8b 3d <disp32> | ba 80 78 8e 06 | 31 f6     mov $0x68e7780,%edx  -> hipMemset(ptr, 0, size)

2. 工作区内部的布局（``exp_sums`` / ``max_logits`` / ``out_tmp``）是**运行时**按
   ``num_seqs / num_heads / max_num_partitions`` 算出来的偏移，kernel 只做指针加法、
   并不知道总大小 ⇒ 把缓冲区变大不改变任何数值行为，只会让原来越界的写变成合法写。

## 本补丁做什么

在**当前进程内**把这两处立即数改写为目标值：

* 不改镜像里的任何文件（磁盘上的 ``.so`` 一个字节都不动）；
* 不落盘、不需要拷贝 ``.so``（``/data`` 已 100% 满）；
* 通过 ``mprotect`` 把进程私有映射（MAP_PRIVATE）的代码页临时置为可写后改写，
  写回 COW 页 —— 磁盘文件和其它进程完全不受影响；
* 等价于「把 ``constexpr int temp_out_size`` 改成目标值后重新编译 flash-attn」。

## 开关

.. code-block:: bash

    SGLANG_PATCH_GROUPS=pa_ws              # 由启动器加载本文件
    SGLANG_PATCH_PA_WS_BYTES=1073741824    # 目标工作区大小（1 GiB）；0 = 不打补丁

目标值必须 ``<= 0x7FFFFFFF``：源码里它是 ``constexpr int``，超过 2^31-1 编译器
会报溢出。上限 2 GiB-1，本补丁实际取 1 GiB。

## 容量口径

所需字节数（与内部《DCU深度优化案例总结》案例二同口径）::

    need = num_seqs × num_heads × max_num_partitions × HEAD_SIZE × 2
         + num_seqs × num_heads × max_num_partitions × 4 × 2
         + out_tmp_offset

以我们 48 并发 × 31K 上下文（分区数 122~182）估算为 379~562 MB，1 GiB 有 1.8~2.8 倍余量。
"""

import ctypes
import mmap
import os
import sys

_OLD_SIZE = 110000000  # 镜像 .so 里编译进去的常量 0x068E7780
_ENV = "SGLANG_PATCH_PA_WS_BYTES"
_TARGET = int(os.getenv(_ENV, "1073741824") or "0")

# ---- x86-64 指令编码 ----
_LEA_RDI_RIP = b"\x48\x8d\x3d"      # lea rdi,[rip+disp32]
_MOV_RDI_RIP = b"\x48\x8b\x3d"      # mov rdi,[rip+disp32]
_MOV_ESI_IMM = b"\xbe"              # mov esi,imm32
_MOV_EDX_IMM = b"\xba"              # mov edx,imm32
_CALL = b"\xe8"
_XOR_ESI_ESI = b"\x31\xf6"

_PROT_READ, _PROT_WRITE, _PROT_EXEC = 0x1, 0x2, 0x4
_PAGE = 4096


def _log(msg):
    print("[PATCH:pa_ws] %s" % msg, flush=True)


def _prot_from_perms(perms):
    p = 0
    if "r" in perms:
        p |= _PROT_READ
    if "w" in perms:
        p |= _PROT_WRITE
    if "x" in perms:
        p |= _PROT_EXEC
    return p


def _find_sites(data):
    """定位两处「分配工作区」的立即数位置。

    只认指令形态，不认常数值 —— 这样即使上游把 110MB 换成了别的值也能定位到。
    形态 A（hipMalloc）: lea rdi,[rip+d] ; mov esi,imm32 ; call
    形态 B（hipMemset）: mov rdi,[rip+d] ; mov edx,imm32 ; xor esi,esi ; call
    """
    sites = []

    idx = 0
    while True:
        i = data.find(_LEA_RDI_RIP, idx)
        if i < 0:
            break
        idx = i + 1
        j = i + 7
        if data[j:j + 1] == _MOV_ESI_IMM and data[j + 5:j + 6] == _CALL:
            sites.append(("hipMalloc", j + 1))

    idx = 0
    while True:
        i = data.find(_MOV_RDI_RIP, idx)
        if i < 0:
            break
        idx = i + 1
        j = i + 7
        if (data[j:j + 1] == _MOV_EDX_IMM
                and data[j + 5:j + 7] == _XOR_ESI_ESI
                and data[j + 7:j + 8] == _CALL):
            sites.append(("hipMemset", j + 1))

    sites.sort(key=lambda s: s[1])
    return sites


def _maps_for(path):
    real = os.path.realpath(path)
    out = []
    with open("/proc/self/maps", "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            p = parts[5]
            if p.endswith(" (deleted)"):
                p = p[: -len(" (deleted)")]
            try:
                if os.path.realpath(p) != real:
                    continue
            except OSError:
                continue
            s, e = (int(x, 16) for x in parts[0].split("-"))
            out.append((s, e, parts[1], int(parts[2], 16)))
    return out


def _addr_of(maps, file_off):
    for s, e, perms, off in maps:
        if off <= file_off < off + (e - s):
            return s + (file_off - off), perms
    return None, None


def _poke(addr, payload, old_prot):
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    page = addr & ~(_PAGE - 1)
    span = (addr - page) + len(payload)
    if libc.mprotect(ctypes.c_void_p(page), ctypes.c_size_t(span),
                     _PROT_READ | _PROT_WRITE) != 0:
        raise OSError(ctypes.get_errno(), "mprotect(RW) failed at 0x%x" % page)
    try:
        ctypes.memmove(ctypes.c_void_p(addr), payload, len(payload))
    finally:
        libc.mprotect(ctypes.c_void_p(page), ctypes.c_size_t(span), old_prot)


def _patch_module(mod):
    path = getattr(mod, "__file__", None)
    if not path or not path.endswith(".so"):
        raise RuntimeError("unexpected module file: %r" % (path,))

    fd = os.open(path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
    finally:
        os.close(fd)
    try:
        sites = _find_sites(mm)
    finally:
        mm.close()

    if len(sites) != 2:
        raise RuntimeError(
            "expected exactly 2 workspace-allocation sites in %s, found %d %r "
            "(镜像里的 flash_attn 版本可能变了，需重新核对后再打补丁)" % (path, len(sites), sites))

    maps = _maps_for(path)
    new = _TARGET.to_bytes(4, "little")
    done = []
    for kind, off in sites:
        addr, perms = _addr_of(maps, off)
        if addr is None:
            raise RuntimeError("no mapping covers file offset 0x%x" % off)
        cur = int.from_bytes(ctypes.string_at(addr, 4), "little")
        if cur >= _TARGET:
            _log("%s site @0x%x 已是 %d 字节(>= 目标 %d)，无需改动"
                 % (kind, addr, cur, _TARGET))
            done.append((kind, addr, cur))
            continue
        if cur != _OLD_SIZE and cur != 0:
            _log("%s site @0x%x 当前值 %d 不是预期的 %d，仍按目标值改写"
                 % (kind, addr, cur, _OLD_SIZE))
        _poke(addr, new, _prot_from_perms(perms))
        got = int.from_bytes(ctypes.string_at(addr, 4), "little")
        if got != _TARGET:
            raise RuntimeError("写回校验失败 @0x%x: 期望 %d 实得 %d"
                               % (addr, _TARGET, got))
        done.append((kind, addr, got))

    for kind, addr, val in done:
        _log("%s site @0x%x: 工作区大小 -> %d 字节 (%.0f MB)"
             % (kind, addr, val, val / 1048576.0))
    _log("paged_attention 工作区越界修复已生效（等价于把 constexpr int temp_out_size "
         "改成 %d 后重新编译 flash-attn）" % _TARGET)
    return done


def _install():
    if _TARGET <= 0:
        _log("未启用（SGLANG_PATCH_PA_WS_BYTES=0），保持镜像原始的 110MB 工作区")
        return
    if _TARGET > 0x7FFFFFFF:
        raise RuntimeError("SGLANG_PATCH_PA_WS_BYTES=%d 超过源码 constexpr int 的上限 "
                           "0x7FFFFFFF" % _TARGET)

    import builtins
    if getattr(builtins, "_pa_ws_hook_installed", False):
        return
    orig_import = builtins.__import__

    def _hook(name, *args, **kwargs):
        mod = orig_import(name, *args, **kwargs)
        if name == "flash_attn_2_cuda":
            try:
                _patch_module(mod)
            except Exception as exc:
                _log("!! 打补丁失败（服务将无法保证不越界，直接失败以免静默跑错配置）: %r" % (exc,))
                raise
        return mod

    builtins.__import__ = _hook
    builtins._pa_ws_hook_installed = True
    _log("import hook 已安装，目标工作区 = %d 字节 (%.0f MB)"
         % (_TARGET, _TARGET / 1048576.0))

    mod = sys.modules.get("flash_attn_2_cuda")
    if mod is not None:
        _patch_module(mod)


try:
    _install()
except Exception as _exc:  # 顶层不吞异常：宁可起不来，也不要静默跑一个会崩的配置
    _log("!! 初始化异常: %r" % (_exc,))
    raise
