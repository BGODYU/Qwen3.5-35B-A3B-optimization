#!/usr/bin/python3
"""只清理指定端口上的 sglang 服务及其子进程树，不碰其它端口的服务。

用法: stop_ports.py 30000 30101
"""
import os
import signal
import sys
import time

PORTS = set(sys.argv[1:])
ME = os.getpid()


def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")
    except Exception:
        return ""


def ppid(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            data = f.read()
        return int(data[data.rindex(")") + 2 :].split()[1])
    except Exception:
        return 0


def all_pids():
    return [int(p) for p in os.listdir("/proc") if p.isdigit()]


def main():
    # 1) 找端口匹配的目标进程
    targets = set()
    for pid in all_pids():
        if pid == ME:
            continue
        cl = cmdline(pid)
        if not cl:
            continue
        if "sglang" not in cl and "start_variant" not in cl and "start_official" not in cl:
            continue
        for p in PORTS:
            if f"--port {p}" in cl or f" {p} " in cl.split("serve")[-1][:40]:
                targets.add(pid)
                break

    if not targets:
        print("no matching process")
        return

    # 2) 收集所有子孙
    children = {}
    for pid in all_pids():
        p = ppid(pid)
        if p:
            children.setdefault(p, []).append(pid)

    def collect(pid):
        for c in children.get(pid, []):
            if c not in targets:
                targets.add(c)
                collect(c)

    for t in list(targets):
        collect(t)

    # 3) 杀（先父后子，SIGTERM -> SIGKILL）
    ordered = sorted(targets, key=lambda p: -p)
    print("killing:", ordered)
    for pid in ordered:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    time.sleep(5)
    for pid in ordered:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(2)
    alive = [p for p in ordered if os.path.exists(f"/proc/{p}")]
    print("still alive:", alive)


if __name__ == "__main__":
    main()
